#include "ggml.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include "build-info.h"
#include "common.h"
#include "decensor.h"

#include "../src/llama-batch.h"

#include "fit.h"
#include "log.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "../src/llama-sha256.h"
#include "sampling.h"
#include "speculative.h"
#include "unicode.h"

#include <algorithm>
#include <cinttypes>
#include <climits>
#include <cmath>
#include <chrono>
#include <cstdarg>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <regex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#if defined(__APPLE__) && defined(__MACH__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <locale>
#include <windows.h>
#include <string.h>
#include <fcntl.h>
#include <io.h>
#else
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#endif
#if !defined(_WIN32)
#include <sys/types.h>
#include <pwd.h>
#endif

#if defined(_AIX)
#include <sys/systemcfg.h>
#endif

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

common_time_meas::common_time_meas(int64_t & t_acc, bool disable) : t_start_us(disable ? -1 : ggml_time_us()), t_acc(t_acc) {}

common_time_meas::~common_time_meas() {
    if (t_start_us >= 0) {
        t_acc += ggml_time_us() - t_start_us;
    }
}

//
// CPU utils
//

int32_t common_cpu_get_num_physical_cores() {
#if defined(_AIX)
    int32_t logical_cpus = _system_configuration.ncpus;
    int32_t smt_threads = _system_configuration.smt_threads;
    if (smt_threads > 0) {
        return static_cast<int32_t>(logical_cpus / smt_threads);
    }
    if (logical_cpus > 0) {
        return static_cast<int32_t>(logical_cpus);
    }
#elif defined(__linux__)
    // enumerate the set of thread siblings, num entries is num cores
    cpu_set_t affinity;
    const bool affinity_known = sched_getaffinity(0, sizeof(affinity), &affinity) == 0;
    std::unordered_set<std::string> siblings;
    for (uint32_t cpu=0; cpu < UINT32_MAX; ++cpu) {
        std::ifstream thread_siblings("/sys/devices/system/cpu/cpu"
            + std::to_string(cpu) + "/topology/thread_siblings");
        if (!thread_siblings.is_open()) {
            break; // no more cpus
        }
        if (affinity_known && (cpu >= CPU_SETSIZE || !CPU_ISSET(cpu, &affinity))) {
            continue;
        }
        std::string line;
        if (std::getline(thread_siblings, line)) {
            siblings.insert(line);
        }
    }
    if (!siblings.empty()) {
        return static_cast<int32_t>(siblings.size());
    }
#elif defined(__APPLE__) && defined(__MACH__)
    int32_t num_physical_cores;
    size_t len = sizeof(num_physical_cores);
    int result = sysctlbyname("hw.perflevel0.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
    result = sysctlbyname("hw.physicalcpu", &num_physical_cores, &len, NULL, 0);
    if (result == 0) {
        return num_physical_cores;
    }
#elif defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    unsigned int n_threads_win = std::thread::hardware_concurrency();
    unsigned int default_threads = n_threads_win > 0 ? (n_threads_win <= 4 ? n_threads_win : n_threads_win / 2) : 4;

    DWORD buffer_size = 0;
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &buffer_size)) {
        if (GetLastError() != ERROR_INSUFFICIENT_BUFFER) {
            return default_threads;
        }
    }

    std::vector<char> buffer(buffer_size);
    if (!GetLogicalProcessorInformationEx(RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &buffer_size)) {
        return default_threads;
    }

    int32_t num_physical_cores = 0;
    PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    while (buffer_size > 0) {
        if (info->Relationship == RelationProcessorCore) {
            num_physical_cores += info->Processor.GroupCount;
        }
        buffer_size -= info->Size;
        info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(reinterpret_cast<char*>(info) + info->Size);
    }

    return num_physical_cores > 0 ? num_physical_cores : default_threads;
#endif
    unsigned int n_threads = std::thread::hardware_concurrency();
    return n_threads > 0 ? (n_threads <= 4 ? n_threads : n_threads / 2) : 4;
}

#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
#include <pthread.h>

static void cpuid(unsigned leaf, unsigned subleaf,
                  unsigned *eax, unsigned *ebx, unsigned *ecx, unsigned *edx) {
    __asm__("movq\t%%rbx,%%rsi\n\t"
            "cpuid\n\t"
            "xchgq\t%%rbx,%%rsi"
            : "=a"(*eax), "=S"(*ebx), "=c"(*ecx), "=d"(*edx)
            : "0"(leaf), "2"(subleaf));
}

static int pin_cpu(int cpu) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu, &mask);
    return pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
}

static bool is_hybrid_cpu(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(7, 0, &eax, &ebx, &ecx, &edx);
    return !!(edx & (1u << 15));
}

static bool is_running_on_efficiency_core(void) {
    unsigned eax, ebx, ecx, edx;
    cpuid(0x1a, 0, &eax, &ebx, &ecx, &edx);
    int intel_atom = 0x20;
    int core_type = (eax & 0xff000000u) >> 24;
    return core_type == intel_atom;
}

static int cpu_count_math_cpus(int n_cpu) {
    int result = 0;
    for (int cpu = 0; cpu < n_cpu; ++cpu) {
        if (pin_cpu(cpu)) {
            return -1;
        }
        if (is_running_on_efficiency_core()) {
            continue; // efficiency cores harm lockstep threading
        }
        ++cpu; // hyperthreading isn't useful for linear algebra
        ++result;
    }
    return result;
}

#endif // __x86_64__ && __linux__

/**
 * Returns number of CPUs on system that are useful for math.
 */
int32_t common_cpu_get_num_math() {
#if defined(__x86_64__) && defined(__linux__) && !defined(__ANDROID__)
    int n_cpu = sysconf(_SC_NPROCESSORS_ONLN);
    if (n_cpu < 1) {
        return common_cpu_get_num_physical_cores();
    }
    if (is_hybrid_cpu()) {
        cpu_set_t affinity;
        if (!pthread_getaffinity_np(pthread_self(), sizeof(affinity), &affinity)) {
            int result = cpu_count_math_cpus(n_cpu);
            pthread_setaffinity_np(pthread_self(), sizeof(affinity), &affinity);
            if (result > 0) {
                return result;
            }
        }
    }
#elif defined(__powerpc64__) || defined(__powerpc__)
    int32_t smt_factor = 1;
    int phy_cpus = common_cpu_get_num_physical_cores();
    int logical_cpus = sysconf(_SC_NPROCESSORS_ONLN);
    if (phy_cpus > 0 && logical_cpus > phy_cpus) {
        smt_factor = logical_cpus / phy_cpus;
    }
    return phy_cpus * std::min(smt_factor, 2);
#endif
    return common_cpu_get_num_physical_cores();
}

int32_t common_cpu_resolve_moe_threads(int32_t physical_cores) {
    // Host-routed expert gathering is predominantly memory-bound. Beyond a
    // modest physical-core count, additional lockstep workers add scheduling
    // and cache pressure without increasing memory throughput. This cap keeps
    // small/hybrid CPUs fully occupied while avoiding large-server oversubscription.
    return std::max<int32_t>(1, std::min<int32_t>(physical_cores, 12));
}

int32_t common_cpu_get_num_moe_threads() {
    return common_cpu_resolve_moe_threads(common_cpu_get_num_physical_cores());
}

int32_t common_cpu_get_num_numa_nodes() {
#if defined(__linux__)
    // count the nodes holding a CPU this process may run on, so numactl/cpuset binds count as one node
    cpu_set_t affinity;
    if (sched_getaffinity(0, sizeof(affinity), &affinity) != 0) {
        return 1;
    }
    int32_t n_nodes = 0;
    for (int node = 0; ; ++node) {
        const std::string dir = "/sys/devices/system/node/node" + std::to_string(node);
        if (!std::filesystem::is_directory(dir)) {
            break;
        }
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &affinity) && std::filesystem::exists(dir + "/cpu" + std::to_string(cpu))) {
                ++n_nodes;
                break;
            }
        }
    }
    return std::max<int32_t>(n_nodes, 1);
#else
    return 1;
#endif
}

ggml_numa_strategy common_numa_auto_strategy() {
    return common_cpu_get_num_numa_nodes() > 1 ? GGML_NUMA_STRATEGY_EXPERTS : GGML_NUMA_STRATEGY_DISABLED;
}

bool common_numa_strategy_from_str(const std::string & value, ggml_numa_strategy & numa) {
    /**/ if (value == "auto") { numa = common_numa_auto_strategy(); }
    else if (value == "disabled") { numa = GGML_NUMA_STRATEGY_DISABLED; }
    else if (value == "distribute" || value == "") { numa = GGML_NUMA_STRATEGY_DISTRIBUTE; }
    else if (value == "isolate") { numa = GGML_NUMA_STRATEGY_ISOLATE; }
    else if (value == "numactl") { numa = GGML_NUMA_STRATEGY_NUMACTL; }
    else if (value == "experts") { numa = GGML_NUMA_STRATEGY_EXPERTS; }
    else { return false; }
    return true;
}

// Helper for setting process priority

#if defined(_WIN32)

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    DWORD p = NORMAL_PRIORITY_CLASS;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = BELOW_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_NORMAL:   p = NORMAL_PRIORITY_CLASS;       break;
        case GGML_SCHED_PRIO_MEDIUM:   p = ABOVE_NORMAL_PRIORITY_CLASS; break;
        case GGML_SCHED_PRIO_HIGH:     p = HIGH_PRIORITY_CLASS;         break;
        case GGML_SCHED_PRIO_REALTIME: p = REALTIME_PRIORITY_CLASS;     break;
    }

    if (!SetPriorityClass(GetCurrentProcess(), p)) {
        COM_WRN("failed to set process priority class %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#else // MacOS and POSIX
#include <sys/types.h>
#include <sys/resource.h>

bool set_process_priority(enum ggml_sched_priority prio) {
    if (prio == GGML_SCHED_PRIO_NORMAL) {
        return true;
    }

    int p = 0;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p =  5;  break;
        case GGML_SCHED_PRIO_NORMAL:   p =  0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   p = -5;  break;
        case GGML_SCHED_PRIO_HIGH:     p = -10; break;
        case GGML_SCHED_PRIO_REALTIME: p = -20; break;
    }

    if (setpriority(PRIO_PROCESS, 0, p) != 0) {
        COM_WRN("failed to set process priority %d : %s (%d)\n", prio, strerror(errno), errno);
        return false;
    }
    return true;
}

#endif

//
// CLI argument parsing
//


void postprocess_cpu_params(common_cpu_params & cpuparams, const common_cpu_params * role_model) {
    int32_t n_set = 0;

    if (cpuparams.n_threads < 0) {
        // Assuming everything about cpuparams is invalid
        if (role_model != nullptr) {
            cpuparams = *role_model;
        } else {
            cpuparams.n_threads = common_cpu_get_num_math();
        }
    }

    for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (cpuparams.cpumask[i]) {
            n_set++;
        }
    }

    if (n_set && n_set < cpuparams.n_threads) {
        // Not enough set bits, may experience performance issues.
        COM_WRN("Not enough set bits in CPU mask (%d) to satisfy requested thread count: %d\n", n_set, cpuparams.n_threads);
    }
}

bool parse_cpu_range(const std::string & range, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    size_t dash_loc = range.find('-');
    if (dash_loc == std::string::npos) {
        COM_ERR("%s", "Format of CPU range is invalid! Expected [<start>]-[<end>].\n");
        return false;
    }

    size_t start_i;
    size_t end_i;

    if (dash_loc == 0) {
        start_i = 0;
    } else {
        start_i = std::stoull(range.substr(0, dash_loc));
        if (start_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "Start index out of bounds!\n");
            return false;
        }
    }

    if (dash_loc == range.length() - 1) {
        end_i = GGML_MAX_N_THREADS - 1;
    } else {
        end_i = std::stoull(range.substr(dash_loc + 1));
        if (end_i >= GGML_MAX_N_THREADS) {
            COM_ERR("%s", "End index out of bounds!\n");
            return false;
        }
    }

    for (size_t i = start_i; i <= end_i; i++) {
        boolmask[i] = true;
    }

    return true;
}

bool parse_cpu_mask(const std::string & mask, bool (&boolmask)[GGML_MAX_N_THREADS]) {
    // Discard potential 0x prefix
    size_t start_i = 0;
    if (mask.length() >= 2 && mask.substr(0, 2) == "0x") {
        start_i = 2;
    }

    size_t num_digits = mask.length() - start_i;
    num_digits = std::min<size_t>(num_digits, 128);

    size_t end_i = num_digits + start_i;

    for (size_t i = start_i, n = (num_digits*4 - 1); i < end_i; i++, n-=4) {
        char c = mask.at(i);
        int8_t id = c;

        if ((c >= '0' && c <= '9')) {
            id -= '0';
        } else if (c >= 'a' && c <= 'f') {
            id -= 'a' - 10;
        } else if (c >= 'A' && c <= 'F') {
            id -= 'A' - 10;
        } else {
            COM_ERR("Invalid hex character '%c' at position %d\n", c, int32_t(i));
            return false;
        }

        boolmask[  n  ] = boolmask[  n  ] || ((id & 8) != 0);
        boolmask[n - 1] = boolmask[n - 1] || ((id & 4) != 0);
        boolmask[n - 2] = boolmask[n - 2] || ((id & 2) != 0);
        boolmask[n - 3] = boolmask[n - 3] || ((id & 1) != 0);
    }

    return true;
}

void common_init() {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);
#endif

    common_log_set_prefix(common_log_main(), true);
    common_log_set_timestamps(common_log_main(), true);

    llama_log_set(common_log_default_callback, NULL);
}

common_vbr_cpu_fallback_result common_params_apply_vbr_cpu_fallback(
        common_params & params, bool has_gpu) {
    if (!params.vbr_enabled() ||
        (has_gpu && params.n_gpu_layers != 0 && !params.no_kv_offload)) {
        return common_vbr_cpu_fallback_result::not_needed;
    }

    // Only the untouched common default may fall back. Every explicit VBR
    // selector remains armed so the core emits its existing hard refusal.
    if (params.vbr_explicitly_selected()) {
        return common_vbr_cpu_fallback_result::explicit_vbr;
    }

    // Reset ONLY the sides the implicit vbr alias holds. A side the user set to
    // an explicit non-VBR type (e.g. -ctk q8_0) carries no vbr flag and must
    // keep its type — arg.cpp's intent-preservation rule.
    if (params.vbr_cache_type_k) {
        params.vbr_cache_type_k = false;
        params.cache_type_k = GGML_TYPE_F16;
    }
    if (params.vbr_cache_type_v) {
        params.vbr_cache_type_v = false;
        params.cache_type_v = GGML_TYPE_F16;
    }
    // Drop the derived t4 floor that was attached to the implicit aliases.
    // It is not marked explicit, but common_context_params_to_llama transports
    // the scalar independently and would otherwise re-arm VBR.
    params.reset_vbr_runtime_state();
    return common_vbr_cpu_fallback_result::applied;
}

bool common_vbr_resolve_coupled_cache_types(common_params & params, llama_context_params & cparams) {
    const bool k_authoritative = params.cache_type_k_explicit && !params.vbr_cache_type_k;
    const bool v_authoritative = params.cache_type_v_explicit && !params.vbr_cache_type_v;
    const bool k_vbr_explicit = params.vbr_cache_type_k_explicit;
    const bool v_vbr_explicit = params.vbr_cache_type_v_explicit;
    if ((k_authoritative && v_vbr_explicit) || (v_authoritative && k_vbr_explicit)) {
        throw std::invalid_argument(
            "coupled-KV models cannot combine an explicit static cache side with an explicit VBR peer");
    }
    if (k_authoritative == v_authoritative) {
        return false; // neither static side, or two static sides whose equality core validates
    }
    if (params.vbr_explicitly_selected()) {
        throw std::invalid_argument(
            "explicit VBR controls cannot be combined with a single static K/V type on a coupled-KV model");
    }

    const ggml_type t = k_authoritative ? cparams.type_k : cparams.type_v;
    cparams.type_k = t;
    cparams.type_v = t;
    params.cache_type_k = t;
    params.cache_type_v = t;
    params.reset_vbr_runtime_state();
    cparams.vbr_dynamic = false;
    cparams.vbr_codec = LLAMA_VBR_CODEC_TURBO;
    cparams.vbr_min_bits = 0.0;
    cparams.vbr_vram_budget_bytes = 0;
    cparams.vbr_growth_headroom_bytes = 0;
    cparams.vbr_min_bits_explicit = false;
    cparams.vbr_budget_explicit = false;
    cparams.vbr_pin_k = false;
    cparams.vbr_pin_v = false;
    return true;
}

common_vbr_prompt_cache_mode common_vbr_prompt_cache_mode_for(
        const common_params & params) {
    if (params.cache_ram_mib == 0) {
        return common_vbr_prompt_cache_mode::disabled_cache_ram;
    }
    if (params.vbr_prompt_cache_explicit) {
        return params.vbr_prompt_cache
            ? common_vbr_prompt_cache_mode::enabled_explicit
            : common_vbr_prompt_cache_mode::disabled_explicit;
    }
    return params.vbr_dynamic()
        ? common_vbr_prompt_cache_mode::enabled_automatic
        : common_vbr_prompt_cache_mode::disabled_static;
}

void common_params_print_info(const common_params & params, bool print_devices) {
#ifdef NDEBUG
    const char * build_type = "";
#else
    const char * build_type = " (debug)";
#endif
    COM_TRC("%s: build %d (%s) with %s for %s%s\n", __func__, llama_build_number(), llama_commit(), llama_compiler(), llama_build_target(), build_type);

    const int verbosity = common_log_get_verbosity_thold();
    COM_INF("%s: verbosity = %d (adjust with the `-lv N` CLI arg)\n", __func__, verbosity);

    // device enumeration creates a primary context on CUDA backends, skip it when the caller does not own any device
    if (print_devices && verbosity >= LOG_LEVEL_TRACE) {
        COM_TRC("%s", "device_info:\n");
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto * dev = ggml_backend_dev_get(i);
            size_t free, total;
            ggml_backend_dev_memory(dev, &free, &total);
            COM_TRC("  - %-8s: %s (%zu MiB, %zu MiB free)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), total / 1024 / 1024, free / 1024 / 1024);
        }
    }
    COM_TRC("%s\n", common_params_get_system_info(params).c_str());
}

std::string common_params_get_system_info(const common_params & params) {
    std::ostringstream os;

    os << "system_info: n_threads = " << params.cpuparams.n_threads;
    if (params.cpuparams_batch.n_threads != -1) {
        os << " (n_threads_batch = " << params.cpuparams_batch.n_threads << ")";
    }
#if defined(_WIN32) && (_WIN32_WINNT >= 0x0601) && !defined(__MINGW64__) // windows 7 and later
    // TODO: windows + arm64 + mingw64
    DWORD logicalProcessorCount = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    os << " / " << logicalProcessorCount << " | " << llama_print_system_info();
#else
    os << " / " << std::thread::hardware_concurrency() << " | " << llama_print_system_info();
#endif

    return os.str();
}

//
// String utils
//

std::string string_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

std::string string_strip(const std::string & str) {
    size_t start = 0;
    size_t end = str.size();
    while (start < end && std::isspace(str[start])) {
        start++;
    }
    while (end > start && std::isspace(str[end - 1])) {
        end--;
    }
    return str.substr(start, end - start);
}

std::string string_lcs(std::string_view a, std::string_view b) {
    if (a.empty() || b.empty()) return {};

    std::vector<std::vector<size_t>> dp(a.size() + 1, std::vector<size_t>(b.size() + 1, 0));
    size_t best_len = 0;
    size_t best_end_a = 0;

    for (size_t i = 1; i <= a.size(); ++i) {
        for (size_t j = 1; j <= b.size(); ++j) {
            if (a[i - 1] == b[j - 1]) {
                dp[i][j] = dp[i - 1][j - 1] + 1;
                if (dp[i][j] > best_len) {
                    best_len = dp[i][j];
                    best_end_a = i;
                }
            }
        }
    }
    return std::string(a.substr(best_end_a - best_len, best_len));
}

std::string string_get_sortable_timestamp() {
    using clock = std::chrono::system_clock;

    const clock::time_point current_time = clock::now();
    const time_t as_time_t = clock::to_time_t(current_time);
    char timestamp_no_ns[100];
    std::strftime(timestamp_no_ns, 100, "%Y_%m_%d-%H_%M_%S", std::localtime(&as_time_t));

    const int64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        current_time.time_since_epoch() % 1000000000).count();
    char timestamp_ns[11];
    snprintf(timestamp_ns, 11, "%09" PRId64, ns);

    return std::string(timestamp_no_ns) + "." + std::string(timestamp_ns);
}

void string_replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    std::string builder;
    builder.reserve(s.length());
    size_t pos = 0;
    size_t last_pos = 0;
    while ((pos = s.find(search, last_pos)) != std::string::npos) {
        builder.append(s, last_pos, pos - last_pos);
        builder.append(replace);
        last_pos = pos + search.length();
    }
    builder.append(s, last_pos, std::string::npos);
    s = std::move(builder);
}

std::string regex_escape(const std::string & s) {
    static const std::regex special_chars("[.^$|()*+?\\[\\]{}\\\\]");
    return std::regex_replace(s, special_chars, "\\$&");
}

std::string string_join(const std::vector<std::string> & values, const std::string & separator) {
    std::ostringstream result;
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            result << separator;
        }
        result << values[i];
    }
    return result.str();
}

std::vector<std::string> string_split(const std::string & str, const std::string & delimiter) {
    std::vector<std::string> parts;
    size_t start = 0;
    size_t end = str.find(delimiter);

    while (end != std::string::npos) {
        parts.push_back(str.substr(start, end - start));
        start = end + delimiter.length();
        end = str.find(delimiter, start);
    }

    parts.push_back(str.substr(start));

    return parts;
}

std::string string_repeat(const std::string & str, size_t n) {
    if (n == 0) {
        return "";
    }

    std::string result;
    result.reserve(str.length() * n);

    for (size_t i = 0; i < n; ++i) {
        result += str;
    }

    return result;
}

std::string string_from(bool value) {
    return value ? "true" : "false";
}

std::string string_from(const std::vector<int> & values) {
    std::stringstream buf;

    buf << "[ ";
    bool first = true;
    for (auto e : values) {
        if (first) {
            first = false;
        } else {
            buf << ", ";
        }
        buf << std::to_string(e);
    }
    buf << " ]";

    return buf.str();
}

std::string string_from(const struct llama_context * ctx, const std::vector<llama_token> & tokens) {
    std::stringstream buf;

    buf << "[ ";

    bool first = true;
    for (const auto & token : tokens) {
        if (!first) {
            buf << ", ";
        } else {
            first = false;
        }

        auto detokenized = common_token_to_piece(ctx, token);

        buf << "'" << detokenized << "'"
            << ":" << std::to_string(token);
    }

    buf << " ]";

    return buf.str();
}

void string_process_escapes(std::string & input) {
    std::size_t input_len = input.length();
    std::size_t output_idx = 0;

    for (std::size_t input_idx = 0; input_idx < input_len; ++input_idx) {
        if (input[input_idx] == '\\' && input_idx + 1 < input_len) {
            switch (input[++input_idx]) {
                case 'n':  input[output_idx++] = '\n'; break;
                case 'r':  input[output_idx++] = '\r'; break;
                case 't':  input[output_idx++] = '\t'; break;
                case '\'': input[output_idx++] = '\''; break;
                case '\"': input[output_idx++] = '\"'; break;
                case '\\': input[output_idx++] = '\\'; break;
                case 'x':
                    // Handle \x12, etc
                    if (input_idx + 2 < input_len) {
                        const char x[3] = { input[input_idx + 1], input[input_idx + 2], 0 };
                        char *err_p = nullptr;
                        const long val = std::strtol(x, &err_p, 16);
                        if (err_p == x + 2) {
                            input_idx += 2;
                            input[output_idx++] = char(val);
                            break;
                        }
                    }
                    // fall through
                default:   input[output_idx++] = '\\';
                           input[output_idx++] = input[input_idx]; break;
            }
        } else {
            input[output_idx++] = input[input_idx];
        }
    }

    input.resize(output_idx);
}

bool string_parse_kv_override(const char * data, std::vector<llama_model_kv_override> & overrides) {
    const char * sep = strchr(data, '=');
    if (sep == nullptr || sep - data >= 128) {
        COM_ERR("%s: malformed KV override '%s'\n", __func__, data);
        return false;
    }
    llama_model_kv_override kvo;
    std::strncpy(kvo.key, data, sep - data);
    kvo.key[sep - data] = 0;
    sep++;
    if (strncmp(sep, "int:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kvo.val_i64 = std::atol(sep);
    } else if (strncmp(sep, "float:", 6) == 0) {
        sep += 6;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_FLOAT;
        kvo.val_f64 = std::atof(sep);
    } else if (strncmp(sep, "bool:", 5) == 0) {
        sep += 5;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
        if (std::strcmp(sep, "true") == 0) {
            kvo.val_bool = true;
        } else if (std::strcmp(sep, "false") == 0) {
            kvo.val_bool = false;
        } else {
            COM_ERR("%s: invalid boolean value for KV override '%s'\n", __func__, data);
            return false;
        }
    } else if (strncmp(sep, "str:", 4) == 0) {
        sep += 4;
        kvo.tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        if (strlen(sep) > 127) {
            COM_ERR("%s: malformed KV override '%s', value cannot exceed 127 chars\n", __func__, data);
            return false;
        }
        strncpy(kvo.val_str, sep, 127);
        kvo.val_str[127] = '\0';
    } else {
        COM_ERR("%s: invalid type for KV override '%s'\n", __func__, data);
        return false;
    }
    overrides.emplace_back(std::move(kvo));
    return true;
}

static inline bool glob_class_match(const char c, const char * pattern, const char * class_end) {
    const char * class_start = pattern;
    bool negated = false;

    if (*class_start == '!') {
        negated = true;
        class_start++;
    }

    // If first character after negation is ']' or '-', treat it as literal
    if (*class_start == ']' || *class_start == '-') {
        if (class_start < class_end && *class_start == c) {
            return !negated;
        }
        class_start++;
    }

    bool matched = false;

    while (class_start < class_end) {
        if (class_start + 2 < class_end && class_start[1] == '-' && class_start[2] != ']') {
            char start_char = *class_start;
            char end_char = class_start[2];
            if (c >= start_char && c <= end_char) {
                matched = true;
                break;
            }
            class_start += 3;
        } else {
            if (*class_start == c) {
                matched = true;
                break;
            }
            class_start++;
        }
    }

    return negated ? !matched : matched;
}

// simple glob: * matches non-/ chars, ** matches anything including /, [] matches character class
static inline bool glob_match(const char * pattern, const char * str) {
    if (*pattern == '\0') {
        return *str == '\0';
    }
    if (pattern[0] == '*' && pattern[1] == '*') {
        const char * p = pattern + 2;
        if (glob_match(p, str)) return true;
        if (*str != '\0') return glob_match(pattern, str + 1);
        return false;
    }
    if (*pattern == '*') {
        const char * p = pattern + 1;
        for (; *str != '\0' && *str != '/'; str++) {
            if (glob_match(p, str)) return true;
        }
        return glob_match(p, str);
    }
    if (*pattern == '?' && *str != '\0' && *str != '/') {
        return glob_match(pattern + 1, str + 1);
    }
    if (*pattern == '[') {
        const char * class_end = pattern + 1;
        // If first character after '[' is ']' or '-', treat it as literal
        if (*class_end == ']' || *class_end == '-') {
            class_end++;
        }
        while (*class_end != '\0' && *class_end != ']') {
            class_end++;
        }
        if (*class_end == ']') {
            if (*str == '\0') return false;
            bool matched = glob_class_match(*str, pattern + 1, class_end);
            return matched && glob_match(class_end + 1, str + 1);
        } else {
            if (*str == '[') {
                return glob_match(pattern + 1, str + 1);
            }
            return false;
        }
    }
    if (*pattern == *str) {
        return glob_match(pattern + 1, str + 1);
    }
    return false;
}

bool glob_match(const std::string & pattern, const std::string & str) {
    return glob_match(pattern.c_str(), str.c_str());
}

//
// Filesystem utils
//

// Validate if a filename is safe to use
// To validate a full path, split the path by the OS-specific path separator, and validate each part with this function
bool fs_validate_filename(const std::string & filename, bool allow_subdirs) {
    if (!filename.length()) {
        // Empty filename invalid
        return false;
    }
    if (filename.length() > 255) {
        // Limit at common largest possible filename on Linux filesystems
        // to avoid unnecessary further validation
        // (On systems with smaller limits it will be caught by the OS)
        return false;
    }

    size_t offset = 0;
    while (offset < filename.size()) {
        utf8_parse_result result = common_parse_utf8_codepoint(filename, offset);

        if (result.status != utf8_parse_result::SUCCESS) {
            return false;
        }
        uint32_t c = result.codepoint;

        if ((result.bytes_consumed == 2 && c < 0x80) ||
            (result.bytes_consumed == 3 && c < 0x800) ||
            (result.bytes_consumed == 4 && c < 0x10000)) {
            return false;
        }

        // Check for forbidden codepoints:
        // - Control characters
        // - Unicode equivalents of illegal characters
        // - UTF-16 surrogate pairs
        // - UTF-8 replacement character
        // - Byte order mark (BOM)
        // - Illegal characters: / \ : * ? " < > |
        if (c <= 0x1F // Control characters (C0)
            || c == 0x7F // Control characters (DEL)
            || (c >= 0x80 && c <= 0x9F) // Control characters (C1)
            || c == 0xFF0E // Fullwidth Full Stop (period equivalent)
            || c == 0x2215 // Division Slash (forward slash equivalent)
            || c == 0x2216 // Set Minus (backslash equivalent)
            || (c >= 0xD800 && c <= 0xDFFF) // UTF-16 surrogate pairs
            || c > 0x10FFFF // Max Unicode limit
            || c == 0xFFFD // Replacement Character (UTF-8)
            || c == 0xFEFF // Byte Order Mark (BOM)
            || c == ':' || c == '*' // Illegal characters
            || c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
            return false;
        }
        if (!allow_subdirs && (c == '/' || c == '\\')) {
            // Subdirectories not allowed, reject path separators
            return false;
        }
        offset += result.bytes_consumed;
    }

    // Reject any leading or trailing ' ', or any trailing '.', these are stripped on Windows and will cause a different filename
    // Unicode and other whitespace is not affected, only 0x20 space
    if (filename.front() == ' ' || filename.back() == ' ' || filename.back() == '.') {
        return false;
    }

    // Reject any ".." (currently stricter than necessary, it should be fine to just check for == ".." instead)
    if (filename.find("..") != std::string::npos) {
        return false;
    }

    // Reject "."
    if (filename == ".") {
        return false;
    }

    return true;
}

#include <iostream>


#ifdef _WIN32
std::wstring utf8_to_wstring(const std::string & str) {
    if (str.empty()) {
        return std::wstring();
    }

    int size = MultiByteToWideChar(CP_UTF8, 0, str.c_str(), (int)str.size(), NULL, 0);

    if (size <= 0) {
        return std::wstring();
    }

    std::wstring wstr(size, 0);
    MultiByteToWideChar(CP_UTF8, 0, str.c_str(), (int)str.size(), &wstr[0], size);

    return wstr;
}

std::string wstring_to_utf8(const std::wstring & str) {
    if (str.empty()) {
        return std::string();
    }

    int size = WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), NULL, 0, NULL, NULL);

    if (size <= 0) {
        return std::string();
    }

    std::string utf8(size, 0);
    WideCharToMultiByte(CP_UTF8, 0, str.c_str(), (int)str.size(), &utf8[0], size, NULL, NULL);

    return utf8;
}
#endif

// returns the path as a UTF-8 string, preserving its separators
std::string fs_path_to_utf8(const std::filesystem::path & path) {
    const auto value = path.u8string();
    return std::string(value.begin(), value.end());
}

void fs_write_atomic(const std::filesystem::path & path, const std::string & data) {
    std::error_code ec;
    std::filesystem::path path_tmp = path;
    path_tmp += ".tmp";

    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }

    std::ofstream file(path_tmp, std::ios::binary);
    file << data;
    file.close();

    if (!file.fail()) {
        std::filesystem::rename(path_tmp, path, ec);
    }

    if (file.fail() || ec) {
        std::filesystem::remove(path_tmp, ec);
        throw std::runtime_error("failed to write file: " + fs_path_to_utf8(path));
    }
}

bool fs_is_directory(const std::string & path) {
    const auto dir = std::filesystem::u8path(path);
    return std::filesystem::exists(dir) && std::filesystem::is_directory(dir);
}

std::string common_get_env(const std::string & name) {
    const char * value = std::getenv(name.c_str());
    return value == nullptr ? "" : value;
}

void common_set_env(const std::string & name, const std::string & value) {
#if defined(_WIN32)
    _putenv_s(name.c_str(), value.c_str());
#else
    if (value.empty()) {
        unsetenv(name.c_str());
    } else {
        setenv(name.c_str(), value.c_str(), 1);
    }
#endif
}

std::filesystem::path common_get_path_from_env(const std::string & name) {
#if defined(_WIN32)
    const std::wstring wname = utf8_to_wstring(name);
    const wchar_t * wvalue = _wgetenv(wname.c_str());
    return wvalue ? std::filesystem::path(wvalue) : std::filesystem::path();
#else
    const char * value = std::getenv(name.c_str());
    return value ? std::filesystem::path(value) : std::filesystem::path();
#endif
}

#if !defined(_WIN32)
static std::filesystem::path get_home_directory() {
    std::filesystem::path home = common_get_path_from_env("HOME");
    if (!home.empty()) {
        return home;
    }
    const struct passwd * pw = getpwuid(getuid());
    if (!pw || !pw->pw_dir || !*pw->pw_dir) {
        throw std::runtime_error("Failed to find $HOME directory");
    }
    return pw->pw_dir;
}
#endif

std::filesystem::path fs_get_cache_directory() {
    std::filesystem::path cache_directory = common_get_path_from_env("LLAMA_CACHE");
    if (!cache_directory.empty()) {
        return cache_directory;
    }
#if defined(_WIN32)
    cache_directory = common_get_path_from_env("LOCALAPPDATA");
    if (cache_directory.empty()) {
        throw std::runtime_error("Failed to find %LOCALAPPDATA% directory");
    }
#elif defined(__APPLE__)
    cache_directory = get_home_directory() / "Library/Caches";
#else
    cache_directory = common_get_path_from_env("XDG_CACHE_HOME");
    if (cache_directory.empty()) {
        cache_directory = get_home_directory() / ".cache";
    }
#endif
    return cache_directory / "llama.cpp";
}

std::filesystem::path fs_get_config_directory() {
    std::filesystem::path config_directory;
#if defined(_WIN32)
    config_directory = common_get_path_from_env("APPDATA");
    if (config_directory.empty()) {
        throw std::runtime_error("Failed to find %APPDATA% directory");
    }
#else
    config_directory = common_get_path_from_env("XDG_CONFIG_HOME");
    if (config_directory.empty()) {
        config_directory = get_home_directory() / ".config";
    }
#endif
    return config_directory / "llama.cpp";
}

std::filesystem::path fs_get_cache_file(const std::string & filename) {
    GGML_ASSERT(filename.find(DIRECTORY_SEPARATOR) == std::string::npos);
    const std::filesystem::path cache_directory = fs_get_cache_directory();
    std::error_code ec;
    common_create_directories(cache_directory, ec);
    if (ec) {
        throw std::runtime_error("failed to create cache directory: " + fs_path_to_utf8(cache_directory));
    }
    return cache_directory / std::filesystem::u8path(filename);
}

//
// TTY utils
//

bool common_is_tty(FILE * file) {
#if defined(_WIN32)
    return _isatty(_fileno(file));
#else
    return isatty(fileno(file));
#endif
}

bool tty_can_use_colors() {
    // Check NO_COLOR environment variable (https://no-color.org/)
    if (const char * no_color = std::getenv("NO_COLOR")) {
        if (no_color[0] != '\0') {
            return false;
        }
    }

    // Check TERM environment variable
    if (const char * term = std::getenv("TERM")) {
        if (std::strcmp(term, "dumb") == 0) {
            return false;
        }
    }

    // Check if stdout and stderr are connected to a terminal
    // We check both because log messages can go to either
    return common_is_tty(stdout) || common_is_tty(stderr);
}

bool tty_enable_ansi() {
#if defined(_WIN32)
    // a Windows console renders ANSI sequences only in virtual terminal mode, pipes and files take them as is
    for (DWORD id : { STD_OUTPUT_HANDLE, STD_ERROR_HANDLE }) {
        HANDLE h    = GetStdHandle(id);
        DWORD  mode = 0;
        if (GetConsoleMode(h, &mode) && !SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
            return false;
        }
    }
#endif
    return true;
}

//
// Model utils
//

// TODO: move to common/sampling
static void common_init_sampler_from_model(
    const llama_model * model,
    common_params_sampling & sparams) {

    const uint64_t config = sparams.user_sampling_config;

    auto get_int32 = [&](const char * key, int32_t & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[64] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            int32_t v = strtol(buf, &end, 10);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    auto get_float = [&](const char * key, float & dst, uint64_t user_config) {
        if (config & user_config) {
            return;
        }

        char buf[128] = {0};
        if (llama_model_meta_val_str(model, key, buf, sizeof(buf)) > 0) {
            char * end = nullptr;
            float v = strtof(buf, &end);
            if (end && end != buf) {
                dst = v;
            }
        }
    };

    // Sampling sequence
    if (!(config & common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_SAMPLERS)) {
        char buf[512] = {0};
        if (llama_model_meta_val_str(model, llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE), buf, sizeof(buf)) > 0) {
            const std::vector<std::string> sampler_names = string_split<std::string>(std::string(buf), ';');
            if (!sampler_names.empty()) {
                sparams.samplers = common_sampler_types_from_names(sampler_names);
            }
        }
    }

    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_K),           sparams.top_k,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_K);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TOP_P),           sparams.top_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TOP_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIN_P),           sparams.min_p,           common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIN_P);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY), sparams.xtc_probability, common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_PROBABILITY);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD),   sparams.xtc_threshold,   common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_XTC_THRESHOLD);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_TEMP),            sparams.temp,            common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_TEMP);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N),  sparams.penalty_last_n,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_LAST_N);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT),  sparams.penalty_repeat,  common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_PENALTY_REPEAT);
    get_int32(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT),        sparams.mirostat,        common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU),    sparams.mirostat_tau,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_TAU);
    get_float(llama_model_meta_key_str(LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA),    sparams.mirostat_eta,    common_params_sampling_config::COMMON_PARAMS_SAMPLING_CONFIG_MIROSTAT_ETA);
}

struct common_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top

    common_threadpools threadpools;

    llama_model_ptr   model;
    llama_context_ptr context;

    std::vector<llama_adapter_lora_ptr> lora;

    std::vector<common_sampler_ptr> samplers;
    std::vector<llama_sampler_seq_config> samplers_seq_config;
};

static const std::map<common_decision_type, std::string> COMMON_DECISION_TYPE_NAMES = {
    { COMMON_DECISION_TYPE_OPENJEV,        "openjev"       },
    { COMMON_DECISION_TYPE_LEV,            "lev"           },
    { COMMON_DECISION_TYPE_KEV,            "kev"           },
    { COMMON_DECISION_TYPE_NIMBLE,         "nimble"        },
    { COMMON_DECISION_TYPE_LAYA,           "laya"          },
    { COMMON_DECISION_TYPE_CLEF,           "clef"          },
    { COMMON_DECISION_TYPE_PPLX_DECIDER,   "pplx-decider"  },
};

static common_decision_type common_decision_type_from_string(const std::string & str) {
    for (const auto & pair : COMMON_DECISION_TYPE_NAMES) {
        if (pair.second == str) {
            return pair.first;
        }
    }
    return COMMON_DECISION_TYPE_UNKNOWN;
}

common_decision_type common_get_decision_type(const struct llama_model * model) {
    char buf[64];
    if (llama_model_meta_val_str(model, "general.architecture", buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    const std::string key = std::string(buf) + ".decision.type";
    if (llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    return common_decision_type_from_string(buf);
}

common_decision_type common_get_decision_type(const std::string & fname) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(fname.c_str(), gguf_params));
    if (!gguf_ctx) {
        return COMMON_DECISION_TYPE_UNKNOWN; // missing or unreadable file
    }

    std::string arch;
    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0) {
        return COMMON_DECISION_TYPE_UNKNOWN; // no architecture in the metadata
    }
    if (gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return COMMON_DECISION_TYPE_UNKNOWN; // malformed metadata
    }
    arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch.empty()) {
        return COMMON_DECISION_TYPE_UNKNOWN;
    }

    const std::string key = arch + ".decision.type";
    const int64_t type_id = gguf_find_key(gguf_ctx.get(), key.c_str());
    if (type_id < 0) {
        return COMMON_DECISION_TYPE_NONE;
    }
    if (gguf_get_kv_type(gguf_ctx.get(), type_id) != GGUF_TYPE_STRING) {
        return COMMON_DECISION_TYPE_UNKNOWN; // malformed metadata
    }
    return common_decision_type_from_string(gguf_get_val_str(gguf_ctx.get(), type_id));
}

std::string common_moe_cache_profile_file(const uint8_t semantic_digest[32]) {
    if (!semantic_digest) {
        throw std::invalid_argument("missing model semantic digest");
    }
    char hex[65];
    for (size_t i = 0; i < 32; ++i) {
        snprintf(hex + 2*i, 3, "%02x", semantic_digest[i]);
    }
    hex[64] = '\0';
    return fs_path_to_utf8(fs_get_cache_file(string_format("moe-experts-%s.v1", hex)));
}

static void common_params_resolve_vbr_codec_auto_from_model(
        common_params & params, const llama_model * model) {
    if (!params.vbr_dynamic() || !params.vbr_codec_auto) {
        return;
    }

    llama_vbr_codec resolved;
    if (llama_model_supports_vbr_codec(model, LLAMA_VBR_CODEC_TURBO)) {
        resolved = LLAMA_VBR_CODEC_TURBO;
    } else if (llama_model_supports_vbr_codec(model, LLAMA_VBR_CODEC_CLASSIC)) {
        resolved = LLAMA_VBR_CODEC_CLASSIC;
    } else {
        if (params.vbr_explicitly_selected()) {
            throw std::runtime_error(
                "model supports neither the Turbo nor classic dynamic VBR codec; "
                "select a static KV cache type");
        }
        COM_WRN("%s", "VBR codec auto: model has no supported dynamic codec; using static f16 KV cache\n");
        if (params.vbr_cache_type_k) {
            params.cache_type_k = GGML_TYPE_F16;
        }
        if (params.vbr_cache_type_v) {
            params.cache_type_v = GGML_TYPE_F16;
        }
        params.reset_vbr_runtime_state();
        params.vbr_codec_auto = false;
        return;
    }

    params.vbr_codec = resolved;
    params.vbr_codec_auto = false;
    // Re-resolve entry/floor/telemetry from the chosen ladder. This also emits the sole
    // controller summary now that the parser-time placeholder is no longer provisional.
    common_params_postprocess_vbr(params);
    COM_INF("VBR codec auto: selected %s from model KV geometry\n",
            resolved == LLAMA_VBR_CODEC_TURBO ? "turbo" : "classic");
}

void common_params_resolve_vbr_codec_auto(common_params & params) {
    if (!params.vbr_dynamic() || !params.vbr_codec_auto) {
        return;
    }

    llama_model_params probe_params = common_model_params_to_llama(params);
    probe_params.no_alloc = true;
    probe_params.load_mode = LLAMA_LOAD_MODE_NONE;
    probe_params.progress_callback = nullptr;
    probe_params.progress_callback_user_data = nullptr;

    llama_model_ptr probe(llama_model_load_from_file(params.model.path.c_str(), probe_params));
    if (!probe) {
        throw std::runtime_error("failed to inspect model for automatic VBR codec selection");
    }
    common_params_resolve_vbr_codec_auto_from_model(params, probe.get());
}

common_init_result::common_init_result(common_params & params, bool model_only) :
    pimpl(new impl{}) {
    auto mparams = common_model_params_to_llama(params);
    if (params.fit_params) {
        common_params_resolve_vbr_codec_auto(params);
    }
    auto cparams = common_context_params_to_llama(params);

    if (params.fit_params) {
        COM_TRC("%s", "fitting params to device memory ...\n");
        COM_TRC("%s", "(for bugs during this step try to reproduce them with -fit off, or provide --verbose logs if the bug only occurs with -fit on)\n");
        // Snapshot the pre-fit state so a failed fit can be rolled back to a
        // documented fallback instead of continuing with an unproven placement.
        const llama_model_params mparams_before = mparams;
        const llama_context_params cparams_before = cparams;
        const std::vector<float> tensor_split_before(
                params.tensor_split, params.tensor_split + llama_max_devices());
        const std::vector<llama_model_tensor_buft_override> tbo_before =
            params.tensor_buft_overrides;
        const common_moe_cache_params moe_cache_before = params.moe_cache;

        // the draft context is created from the same base params and follows the main context, fit both together
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = params.speculative.has_type(COMMON_SPECULATIVE_TYPE_DRAFT_MTP)
                            || params.speculative.has_type(COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE);

        common_params params_dft = common_base_params_to_speculative(params);

        auto mparams_dft = common_model_params_to_llama(params_dft);
        auto cparams_dft = common_context_params_to_llama(params_dft);
        const bool extra_is_mtp = params.speculative.uses_mtp_as_primary_drafter();
        if (extra_is_mtp) {
            const auto mtp_context = common_speculative_mtp_context_params_resolve(
                0, params.speculative.draft.n_ctx,
                cparams_dft.n_seq_max, cparams_dft.kv_unified);
            cparams_dft.n_ctx      = mtp_context.n_ctx;
            cparams_dft.n_seq_max  = mtp_context.n_seq_max;
            cparams_dft.kv_unified = mtp_context.kv_unified;
            cparams_dft.ctx_type   = LLAMA_CONTEXT_TYPE_MTP;
            common_speculative_mtp_apply_caps(cparams_dft, params.speculative.draft);
        }
        cparams_dft.n_rs_seq = 0;

        llama_model_params mparams_mtp = mparams;
        mparams_mtp.load_mtp = true;
        llama_context_params cparams_mtp = cparams_dft;
        const auto mtp_context = common_speculative_mtp_context_params_resolve(
            0, params.speculative.draft.n_ctx,
            cparams_mtp.n_seq_max, cparams_mtp.kv_unified);
        cparams_mtp.n_ctx      = mtp_context.n_ctx;
        cparams_mtp.n_seq_max  = mtp_context.n_seq_max;
        cparams_mtp.kv_unified = mtp_context.kv_unified;
        cparams_mtp.ctx_type   = LLAMA_CONTEXT_TYPE_MTP;
        common_speculative_mtp_apply_caps(cparams_mtp, params.speculative.draft);

        const common_fit_extra_model extra_mtp = {
            /*.path_model   =*/ params.model.path.c_str(),
            /*.mparams      =*/ &mparams_mtp,
            /*.cparams      =*/ &cparams_mtp,
            /*.shares_model =*/ true,
            /*.follows_target_capacity =*/ params.speculative.draft.n_ctx <= 0,
            /*.fixed_n_ctx  =*/ params.speculative.draft.n_ctx > 0
                ? (uint32_t) params.speculative.draft.n_ctx : 0,
            /*.next         =*/ nullptr,
            /*.optional_if_no_mtp =*/ true,
            /*.borrows_target_tensors =*/ false,
            /*.target_n_rs_seq_tensor =*/ UINT32_MAX,
            /*.max_n_ctx =*/ uint32_t(params.speculative.draft.max_ctx),
        };

        const common_fit_extra_model extra_dft = {
            /*.path_model   =*/ params_dft.model.path.c_str(),
            /*.mparams      =*/ &mparams_dft,
            /*.cparams      =*/ &cparams_dft,
            /*.shares_model =*/ !has_draft, // an MTP context runs on the weights of the main model
            /*.follows_target_capacity =*/ extra_is_mtp && params.speculative.draft.n_ctx <= 0,
            /*.fixed_n_ctx  =*/ extra_is_mtp && params.speculative.draft.n_ctx > 0
                ? (uint32_t) params.speculative.draft.n_ctx : 0,
            /*.next         =*/ spec_mtp && !extra_is_mtp ? &extra_mtp : nullptr,
            /*.optional_if_no_mtp =*/ false,
            // EAGLE3/DFlash/DSpark sidecars may omit the embedding and output and need the target to build a context
            /*.borrows_target_tensors =*/ has_draft && (extra_is_mtp || params.speculative.has_target_feature_drafter()),
            /*.target_n_rs_seq_tensor =*/ params.speculative.need_n_rs_seq_tensor(),
            /*.max_n_ctx =*/ extra_is_mtp ? uint32_t(params.speculative.draft.max_ctx) : 0,
        };

        // LoRA adapters load after the fit and have no tensor split rules, so they keep the split mode
        const common_params_fit_status fit_status = common_fit_params(
            params.model.path.c_str(), &mparams, &cparams,
            params.tensor_split,
            params.tensor_buft_overrides.data(),
            &params.moe_cache,
            params.fit_params_target.data(),
            params.fit_params_min_ctx,
            has_draft || spec_mtp ? &extra_dft : nullptr,
            params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR,
            !params.n_ubatch_auto ? 0 : params.n_batch_explicit ? params.n_batch : UINT32_MAX,
            !params.split_mode_explicit && params.lora_adapters.empty());
        if (fit_status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
            COM_ERR("%s", "fit could not prove a viable placement; restoring the pre-fit parameters\n");
            mparams = mparams_before;
            cparams = cparams_before;
            std::copy(tensor_split_before.begin(), tensor_split_before.end(), params.tensor_split);
            params.tensor_buft_overrides = tbo_before;
            params.moe_cache = moe_cache_before;
            // Re-point at the restored arrays (the override vector may have moved).
            mparams.tensor_split = params.tensor_split;
            mparams.tensor_buft_overrides = params.tensor_buft_overrides.empty()
                ? nullptr : params.tensor_buft_overrides.data();

            if (fit_status == COMMON_PARAMS_FIT_STATUS_ERROR) {
                throw std::runtime_error(
                    "failed to fit parameters to device memory (hard error); retry with -fit off");
            }
        } else {
            // surface the RESOLVED placement: auto-fit decided the real offload count in
            // mparams, and callers (e.g. the cache-plan calibration profile) must key on the
            // effective value, never the unresolved -1 sentinel
            params.n_gpu_layers = mparams.n_gpu_layers;
            params.split_mode   = mparams.split_mode;
            params.n_ubatch     = cparams.n_ubatch;
            params.n_batch      = cparams.n_batch;
            if (common_params_apply_vbr_cpu_fallback(params, true) ==
                    common_vbr_cpu_fallback_result::applied) {
                COM_WRN("%s", "implicit VBR auto-fit resolved to CPU KV placement; using static f16 KV cache\n");
                cparams = common_context_params_to_llama(params);
            }
            if (cparams.vbr_dynamic && params.fit_params_vbr_growth_headroom_bytes != 0) {
                cparams.vbr_growth_headroom_bytes = params.fit_params_vbr_growth_headroom_bytes;
            }
        }
    }

    if (params.moe_cache.mode_explicit || params.moe_cache.fit_selected) {
        const char * mode = params.moe_cache.mode == COMMON_MOE_CACHE_MODE_OFF ? "off" :
            params.moe_cache.mode == COMMON_MOE_CACHE_MODE_AUTO ? "auto" :
            params.moe_cache.mode == COMMON_MOE_CACHE_MODE_SOFT ? "soft" : "budget";
        const char * placement = params.moe_cache.fit_selected ? " placement=cache-aware-fit" : "";
        if (params.moe_cache.mode == COMMON_MOE_CACHE_MODE_OFF) {
            COM_INF("%s", "MoE cache: mode=off\n");
        } else if (params.moe_cache.budget_mib > 0) {
            COM_INF("MoE cache: mode=%s budget=%zu MiB/device%s; use -lv 4 for resolved backend state, actual pools, and statistics\n", mode, params.moe_cache.budget_mib, placement);
        } else {
            COM_INF("MoE cache: mode=%s budget=free-minus-reserve%s; use -lv 4 for resolved backend state, actual pools, and statistics\n", mode, placement);
        }
    }

    if (!params.repack_cache.empty()) {
        COM_INF("Prepared-weight cache: %s; retained files survive shutdown and may use tens of GiB. Use -lv 4 for entry sizes.\n",
                params.repack_cache.c_str());
    }
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (model == NULL) {
        return;
    }

    pimpl->model.reset(model);

    if (model_only) {
        return;
    }

    // Without fit, reuse the fully loaded model for codec selection instead of doing a
    // second metadata-only load. Fit needs the answer earlier because it prices the floor.
    if (!params.fit_params) {
        common_params_resolve_vbr_codec_auto_from_model(params, model);
        cparams = common_context_params_to_llama(params);
    }
    if (llama_model_split_mode(model) == LLAMA_SPLIT_MODE_TENSOR) {
        cparams.n_rs_seq = std::min(cparams.n_rs_seq, params.speculative.need_n_rs_seq_tensor());
    }

    if (params.moe_cache.profile && params.moe_cache.profile_path.empty() &&
            params.moe_cache.mode != COMMON_MOE_CACHE_MODE_OFF) {
        uint8_t digest[32];
        if (llama_model_semantic_family_digest(model, digest)) {
            try {
                params.moe_cache.profile_path = common_moe_cache_profile_file(digest);
            } catch (const std::exception & e) {
                COM_WRN("MoE cache profile disabled: %s\n", e.what());
            }
        } else {
            COM_WRN("%s", "MoE cache profile disabled: model has no semantic identity\n");
        }
    }

    if (!params.cpuparams.n_threads_explicit && !params.cpuparams.mask_valid &&
            llama_model_has_host_moe_weights(model)) {
        const int resolved = common_cpu_get_num_moe_threads();
        if (resolved != params.cpuparams.n_threads) {
            COM_INF("CPU threads: routed experts are host-resident; auto-resolved generation threads %d -> %d\n",
                    params.cpuparams.n_threads, resolved);
            params.cpuparams.n_threads = resolved;
            cparams.n_threads = resolved;
        }
        if (!params.cpuparams_batch.n_threads_explicit &&
                !params.cpuparams_batch.mask_valid &&
                resolved != params.cpuparams_batch.n_threads) {
            params.cpuparams_batch.n_threads = resolved;
            cparams.n_threads_batch = resolved;
        }
    }

    // Coupled-KV models (MLA family: V is a view of the K latent) require matching K/V cache
    // types — llama_init_from_model hard-errors on a mismatch. When exactly one side was set
    // explicitly, mirror it to the other instead of failing; two conflicting explicit types
    // still error at init. When the mirror leaves both sides explicit-static and no --vbr-*
    // knob was given, dynamic VBR is disarmed (a fully pinned cache has nothing to degrade).
    if (llama_model_kv_cache_types_coupled(model) &&
            common_vbr_resolve_coupled_cache_types(params, cparams)) {
        COM_WRN("model requires matching K/V cache types: mirrored %s to both sides and disabled implicit VBR\n",
                ggml_type_name(cparams.type_k));
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    // these decision models return a score for each token via the embeddings output
    // TODO: maybe improve this in the future
    const auto decision_type = common_get_decision_type(model);
    if (decision_type == COMMON_DECISION_TYPE_LAYA || decision_type == COMMON_DECISION_TYPE_KEV || decision_type == COMMON_DECISION_TYPE_CLEF) {
        params.embedding    = true;
        params.pooling_type = LLAMA_POOLING_TYPE_NONE;

        cparams.embeddings            = true;
        cparams.pooling_type          = LLAMA_POOLING_TYPE_NONE;
        cparams.n_outputs_max         = cparams.n_batch;
        cparams.n_outputs_max_per_seq = 1;

        LOG_INF("%s", "decision model reads the embeddings output, enabling embedding mode\n");
    }

    // embeddings need the whole batch in one ubatch, so n_batch must not be larger than n_ubatch
    // (server.cpp does this check for --embedding, but before the model is loaded)
    if (cparams.embeddings && cparams.n_batch > cparams.n_ubatch) {
        LOG_WRN("embeddings enabled: setting n_batch = n_ubatch = %u\n", cparams.n_ubatch);
        cparams.n_batch = cparams.n_ubatch;
        params.n_batch  = params.n_ubatch;
    }

    // load and optionally apply lora adapters
    for (auto & la : params.lora_adapters) {
        llama_adapter_lora_ptr lora;
        lora.reset(llama_adapter_lora_init(model, la.path.c_str()));
        if (lora == nullptr) {
            COM_ERR("failed to load lora adapter '%s'\n", la.path.c_str());
            pimpl->model.reset();
            return;
        }

        char buf[1024];
        la.ptr = lora.get();
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.task_name", buf, sizeof(buf));
        la.task_name = buf;
        llama_adapter_meta_val_str(la.ptr, "adapter.lora.prompt_prefix", buf, sizeof(buf));
        la.prompt_prefix = buf;
        pimpl->lora.emplace_back(std::move(lora)); // copy to list of loaded adapters
    }

    // updates params.sampling
    // TODO: fix naming
    common_init_sampler_from_model(model, params.sampling);

    if (params.sampling.ignore_eos && llama_vocab_eos(vocab) == LLAMA_TOKEN_NULL) {
        COM_WRN("%s", "vocab does not have an EOS token, ignoring --ignore-eos\n");
        params.sampling.ignore_eos = false;
    }

    // initialize once
    for (llama_token i = 0; i < llama_vocab_n_tokens(vocab); i++) {
        if (llama_vocab_is_eog(vocab, i)) {
            COM_TRC("added %s logit bias = %f\n", common_token_to_piece(vocab, i).c_str(), -INFINITY);
            params.sampling.logit_bias_eog.push_back({i, -INFINITY});
        }
    }

    if (params.sampling.ignore_eos) {
        // add EOG biases to the active set of logit biases
        params.sampling.logit_bias.insert(
                params.sampling.logit_bias.end(),
                params.sampling.logit_bias_eog.begin(), params.sampling.logit_bias_eog.end());
    }

    // init the backend samplers as part of the context creation
    pimpl->samplers.resize(cparams.n_seq_max);
    pimpl->samplers_seq_config.resize(cparams.n_seq_max);

    for (int i = 0; i < (int) cparams.n_seq_max; ++i) {
        pimpl->samplers[i].reset(common_sampler_init(model, params.sampling));
        pimpl->samplers_seq_config[i] = { i, common_sampler_get(pimpl->samplers[i].get()) };
    }

    if (params.sampling.backend_sampling) {
        cparams.samplers   = pimpl->samplers_seq_config.data();
        cparams.n_samplers = pimpl->samplers_seq_config.size();
    }

    // Fitting may replace params.moe_cache while restoring a recoverable
    // fallback. Rebind the borrowed C pointer after the final policy decision.
    cparams.moe_cache_profile_path = params.moe_cache.profile_path.empty()
        ? nullptr : params.moe_cache.profile_path.c_str();
    llama_context * lctx = llama_init_from_model(model, cparams);
    if (lctx == NULL) {
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        // drop the model too: most callers only check model() and would deref the
        // missing context — any failure past model load must yield an empty result
        pimpl->samplers.clear();
        pimpl->samplers_seq_config.clear();
        pimpl->model.reset();
        return;
    }

    pimpl->context.reset(lctx);

    set_process_priority(params.cpuparams.priority);

    pimpl->threadpools.init(lctx, params);
}

llama_model * common_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_init_result::context() {
    return pimpl->context.get();
}

common_sampler * common_init_result::sampler(llama_seq_id seq_id) {
    if (seq_id < 0 || seq_id >= (int) pimpl->samplers.size()) {
        return nullptr;
    }
    return pimpl->samplers[seq_id].get();
}

void common_init_result::reset_samplers() {
    for (int i = 0; i < (int) pimpl->samplers.size(); ++i) {
        llama_sampler_reset(common_sampler_get(pimpl->samplers[i].get()));
    }
}

std::vector<llama_adapter_lora_ptr> & common_init_result::lora() {
    return pimpl->lora;
}

common_init_result_ptr common_init_from_params(common_params & params, bool model_only) {
    bool has_gpu = false;
    if (!params.devices.empty()) {
        for (ggml_backend_dev_t dev : params.devices) {
            has_gpu = has_gpu || (dev != nullptr &&
                ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU);
        }
    } else {
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            has_gpu = has_gpu || (dev != nullptr &&
                ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU);
        }
    }
    const auto vbr_fallback = model_only
        ? common_vbr_cpu_fallback_result::not_needed
        : common_params_apply_vbr_cpu_fallback(params, has_gpu);
    if (vbr_fallback == common_vbr_cpu_fallback_result::applied) {
        COM_WRN("%s", "implicit VBR requires GPU KV placement; using static f16 KV cache\n");
    }
    llama_vram_load_begin(false);
    bool load_succeeded = false;
    struct load_scope {
        bool & succeeded;
        bool complete_without_decode;
        ~load_scope() {
            llama_vram_load_end(succeeded);
            if (succeeded && complete_without_decode) {
                llama_vram_load_complete();
            }
        }
    } load_guard { load_succeeded, model_only };

    common_init_result_ptr res(new common_init_result(params, model_only));

    llama_model * model = res->model();
    if (model == NULL) {
        COM_ERR("failed to load model '%s'\n", params.model.path.c_str());
        return res;
    }

    if (model_only) {
        load_succeeded = true;
        return res;
    }

    llama_context * lctx = res->context();
    if (lctx == NULL) {
        COM_ERR("failed to create context with model '%s'\n", params.model.path.c_str());
        return res;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);

    if (params.ctx_shift && !llama_memory_can_shift(llama_get_memory(lctx))) {
        COM_WRN("%s", "KV cache shifting is not supported for this context, disabling KV cache shifting\n");
        params.ctx_shift = false;
    }

    if (!params.control_vectors.empty()) {
        if (params.control_vector_layer_start <= 0) params.control_vector_layer_start = 1;
        if (params.control_vector_layer_end   <= 0) params.control_vector_layer_end   = llama_model_n_layer(model);

        const auto cvec = common_control_vector_load(params.control_vectors, llama_model_n_layer(model), params.control_vector_mode);
        if (cvec.n_embd == -1) {
            return res;
        }

        int err = llama_set_adapter_cvec_ex(
                lctx,
                cvec.data.data(),
                cvec.data.size(),
                cvec.n_embd,
                cvec.n_dir,
                params.control_vector_layer_start,
                params.control_vector_layer_end,
                params.control_vector_mode,
                cvec.scale);
        if (err) {
            return res;
        }
        params.control_vector_applied_digest = cvec.applied_digest;
        params.control_vector_applied_digest_valid = cvec.applied_digest_valid;
        if (!params.decensor_spec.empty()) {
            COM_WRN("%s", "decensor: explicit --control-vector supplied; skipping --decensor\n");
        }
    } else if (!params.decensor_spec.empty() && params.decensor_strength != 0.0f) {
        common_decensor_params dp;
        dp.spec          = params.decensor_spec;
        dp.cache_dir     = params.decensor_dir;
        dp.hf_repo       = params.decensor_repo;
        dp.hf_token      = params.hf_token;
        dp.chat_template = params.chat_template;
        dp.strength      = params.decensor_strength;
        dp.layer_start   = params.control_vector_layer_start;
        dp.layer_end     = params.control_vector_layer_end;
        dp.offline       = params.offline;
        dp.is_embedding  = params.embedding;
        dp.digest = &params.control_vector_applied_digest;
        params.control_vector_applied_digest_valid = common_decensor_apply(model, lctx, params.model.path, dp);
        if (!params.control_vector_applied_digest_valid) {
            COM_WRN("%s", "decensor: failed to apply runtime decensoring map; continuing without it\n");
        }
    }

    if (llama_pooling_type(lctx) == LLAMA_POOLING_TYPE_RANK) {
        bool ok = true;

        if (llama_vocab_bos(vocab) == LLAMA_TOKEN_NULL) {
            COM_WRN("%s", "vocab does not have a  BOS token, reranking will not work\n");
            ok = false;
        }

        bool has_eos = llama_vocab_eos(vocab) != LLAMA_TOKEN_NULL;
        bool has_sep = llama_vocab_sep(vocab) != LLAMA_TOKEN_NULL;
        bool has_rerank_prompt = llama_model_chat_template(model, "rerank") != NULL;

        if (!has_eos && !has_sep && !has_rerank_prompt) {
            COM_WRN("%s", "vocab does not have an EOS token, SEP token, or rerank prompt. Reranking will not work\n");
            ok = false;
        } else if (!has_eos) {
            COM_WRN("%s", "vocab does not have an EOS token, using SEP token as fallback\n");
        }

        if (!ok) {
            return res;
        }
    }

    if (!params.lora_init_without_apply) {
        common_set_adapter_lora(lctx, params.lora_adapters);
    }

    if (params.warmup) {
        COM_TRC("%s", "warming up the model with an empty run - please wait ... (--no-warmup to disable)\n");

        // mark the context: warmup decodes are not real requests (the co-tenancy
        // claim-complete hook and other warmup-sensitive logic key off this)
        llama_set_warmup(lctx, true);

        std::vector<llama_token> tmp;
        llama_token bos = llama_vocab_bos(vocab);
        llama_token eos = llama_vocab_eos(vocab);

        // some models (e.g. T5) don't have a BOS token
        if (bos != LLAMA_TOKEN_NULL) {
            tmp.push_back(bos);
        }
        if (eos != LLAMA_TOKEN_NULL) {
            tmp.push_back(eos);
        }
        if (tmp.empty()) {
            tmp.push_back(0);
        }

        if (llama_model_has_encoder(model)) {
            common_batch batch = common_batch_get_one(lctx, tmp);
            llama_process(lctx, LLAMA_PROCESS_TYPE_ENCODE, batch.get());
            llama_token decoder_start_token_id = llama_model_decoder_start_token(model);
            if (decoder_start_token_id == LLAMA_TOKEN_NULL) {
                decoder_start_token_id = bos;
            }
            tmp.clear();
            tmp.push_back(decoder_start_token_id);
        }
        if (llama_model_has_decoder(model)) {
            tmp.resize(std::min(tmp.size(), (size_t) params.n_batch));
            common_batch batch = common_batch_get_one(lctx, tmp);
            llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        }
        llama_memory_clear(llama_get_memory(lctx), true);
        llama_synchronize(lctx);
        llama_perf_context_reset(lctx);
        llama_set_warmup(lctx, false);

        // reset samplers to reset RNG state after warmup to the seeded state
        res->reset_samplers();
    }

    load_succeeded = true;
    return res;
}

common_init_result::~common_init_result() = default;

std::string common_get_model_endpoint() {
    std::string endpoint = common_get_env("MODEL_ENDPOINT");
    if (endpoint.empty()) {
        // the HF_ENDPOINT variable is respected for backward compatibility
        endpoint = common_get_env("HF_ENDPOINT");
    }
    if (endpoint.empty()) {
        return "https://huggingface.co/";
    }
    if (endpoint.back() != '/') {
        endpoint += '/';
    }
    return endpoint;
}

char * common_get_model_or_exit(int argc, char * argv[]) {
    if (argc > 1) {
        return argv[1];
    }

    char * path = getenv("LLAMACPP_TEST_MODELFILE");
    if (!path || strlen(path) == 0) {
        fprintf(stderr, "\033[33mWARNING: No model file provided. Skipping this test. Set LLAMACPP_TEST_MODELFILE=<gguf_model_path> to silence this warning and run this test.\n\033[0m");
        exit(EXIT_SUCCESS);
    }

    return path;
}

common_context_seq_rm_type common_context_can_seq_rm(llama_context * ctx) {
    auto * mem = llama_get_memory(ctx);
    if (mem == nullptr) {
        return COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    }

    if (llama_n_rs_seq(ctx) > 0) {
        COM_TRC("%s", "the context supports bounded partial sequence removal\n");
        return COMMON_CONTEXT_SEQ_RM_TYPE_RS;
    }

    if (!llama_memory_can_seq_rm_partial(mem)) {
        COM_TRC("%s", "the context does not support partial sequence removal\n");
        return COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    }

    return COMMON_CONTEXT_SEQ_RM_TYPE_PART;
}

// fork: external linkage — the server's censused destruction doors call these
// directly (upstream made them static when its slot.mem wrapper became the
// only caller; the fork kept its own door architecture in the 2026-08-09 sync)
void common_context_seq_rm(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    if (!llama_memory_seq_rm(mem, seq_id, p0, p1)) {
        GGML_ABORT("%s", string_format("failed to remove sequence %d with p0=%d, p1=%d\n", seq_id, p0, p1).c_str());
    }
}

void common_context_seq_cp(llama_context * ctx, llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_cp(mem, seq_id_src, seq_id_dst, p0, p1);
}

void common_context_seq_add(llama_context * ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    auto * mem = llama_get_memory(ctx);
    llama_memory_seq_add(mem, seq_id, p0, p1, delta);
}

void common_memory::init(llama_context * ctx_tgt, llama_context * ctx_dft) {
    this->ctx_tgt = ctx_tgt;
    this->ctx_dft = ctx_dft;
}

void common_memory::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    common_context_seq_rm(ctx_tgt, seq_id, p0, p1);
    if (ctx_dft) {
        common_context_seq_rm(ctx_dft, seq_id, p0, p1);
    }
}

void common_memory::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) const {
    common_context_seq_cp(ctx_tgt, seq_id_src, seq_id_dst, p0, p1);
    if (ctx_dft) {
        common_context_seq_cp(ctx_dft, seq_id_src, seq_id_dst, p0, p1);
    }
}

void common_memory::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) const {
    common_context_seq_add(ctx_tgt, seq_id, p0, p1, delta);
    if (ctx_dft) {
        common_context_seq_add(ctx_dft, seq_id, p0, p1, delta);
    }
}

void common_set_adapter_lora(struct llama_context * ctx, std::vector<common_adapter_lora_info> & lora) {
    std::vector<llama_adapter_lora *> loras;
    std::vector<float> scales;

    for (auto & la: lora) {
        loras.push_back(la.ptr);
        scales.push_back(la.scale);
    }

    llama_set_adapters_lora(ctx, loras.data(), loras.size(), scales.data());
}

struct llama_model_params common_model_params_to_llama(common_params & params) {
    auto mparams = llama_model_default_params();

    if (!params.devices.empty()) {
        mparams.devices = params.devices.data();
    }

    mparams.n_gpu_layers    = params.n_gpu_layers;
    mparams.main_gpu        = params.main_gpu;
    mparams.n_attn_owned    = params.n_attn_owned;
    mparams.split_mode      = params.split_mode;
    mparams.load_mode       = params.load_mode;
    mparams.lazy_mode = params.lazy_mode;
    mparams.mmap_prefetch = params.mmap_prefetch;
    mparams.repack_cache = params.repack_cache.empty() ? nullptr : params.repack_cache.c_str();
    mparams.tensor_split    = params.tensor_split;
    mparams.check_tensors   = params.check_tensors;
    mparams.use_extra_bufts = !params.no_extra_bufts;
    mparams.no_host         = params.no_host;

    if (params.kv_overrides.empty()) {
        mparams.kv_overrides = NULL;
    } else {
        GGML_ASSERT(params.kv_overrides.back().key[0] == 0 && "KV overrides not terminated with empty key");
        mparams.kv_overrides = params.kv_overrides.data();
    }

    if (params.tensor_buft_overrides.empty()) {
        mparams.tensor_buft_overrides = NULL;
    } else {
        GGML_ASSERT(params.tensor_buft_overrides.back().pattern == nullptr && "Tensor buffer overrides not terminated with empty pattern");
        mparams.tensor_buft_overrides = params.tensor_buft_overrides.data();
    }

    mparams.progress_callback           = params.load_progress_callback;
    mparams.progress_callback_user_data = params.load_progress_callback_user_data;
    mparams.no_alloc                    = params.no_alloc;
    mparams.load_mtp                    = params.load_mtp
                                        || params.speculative.has_type(COMMON_SPECULATIVE_TYPE_DRAFT_MTP)
                                        || params.speculative.has_type(COMMON_SPECULATIVE_TYPE_DRAFT_MTP_ADAPTIVE);

    return mparams;
}

struct llama_context_params common_context_params_to_llama(const common_params & params) {
    auto cparams = llama_context_default_params();

    cparams.n_ctx             = params.n_ctx;
    cparams.n_seq_max         = params.n_parallel;
    cparams.n_rs_seq          = params.speculative.need_n_rs_seq();
    cparams.n_outputs_max     = std::max(params.n_outputs_max, 0);
    cparams.n_outputs_max_per_seq = std::max(params.n_outputs_max_per_seq, 0);
    cparams.n_batch           = params.n_batch;
    cparams.n_ubatch          = params.n_ubatch;
    cparams.n_threads         = params.cpuparams.n_threads;
    cparams.n_threads_batch   = params.cpuparams_batch.n_threads == -1 ?
                                params.cpuparams.n_threads : params.cpuparams_batch.n_threads;
    cparams.embeddings        = params.embedding;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.rope_freq_base    = params.rope_freq_base;
    cparams.rope_freq_scale   = params.rope_freq_scale;
    cparams.yarn_ext_factor   = params.yarn_ext_factor;
    cparams.yarn_attn_factor  = params.yarn_attn_factor;
    cparams.yarn_beta_fast    = params.yarn_beta_fast;
    cparams.yarn_beta_slow    = params.yarn_beta_slow;
    cparams.yarn_orig_ctx     = params.yarn_orig_ctx;
    cparams.pooling_type      = params.pooling_type;
    cparams.attention_type    = params.attention_type;
    cparams.flash_attn_type   = params.flash_attn_type;
    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;
    cparams.offload_kqv       = !params.no_kv_offload;
    cparams.no_perf           = params.no_perf;
    cparams.op_offload        = !params.no_op_offload;
    cparams.swa_full          = params.swa_full;
    cparams.kv_unified        = params.kv_unified;
    cparams.no_fused_gdn      = params.no_fused_gdn;
    cparams.logits_all        = params.logits_all;

    cparams.type_k = params.cache_type_k;
    cparams.type_v = params.cache_type_v;
    cparams.type_idx = params.cache_type_idx;
    cparams.vbr_min_bits          = params.vbr_min_bits_value;
    cparams.vbr_min_bits_explicit = params.vbr_min_bits_explicit;
    cparams.vbr_vram_budget_bytes = params.vbr_vram_budget_bytes;
    cparams.vbr_dynamic           = params.vbr_dynamic();
    cparams.vbr_codec             = params.vbr_codec;
    cparams.vbr_budget_explicit   = params.vbr_vram_budget_explicit;
    cparams.vbr_pin_k = params.vbr_pin_k();
    cparams.vbr_pin_v = params.vbr_pin_v();

    if (params.moe_cache.mode_explicit) {
        switch (params.moe_cache.mode) {
            case COMMON_MOE_CACHE_MODE_OFF:
                cparams.moe_cache_mode = LLAMA_MOE_CACHE_MODE_OFF;
                break;
            case COMMON_MOE_CACHE_MODE_AUTO:
                cparams.moe_cache_mode = LLAMA_MOE_CACHE_MODE_AUTO;
                break;
            case COMMON_MOE_CACHE_MODE_ON:
            case COMMON_MOE_CACHE_MODE_SOFT:
                cparams.moe_cache_mode = LLAMA_MOE_CACHE_MODE_ON;
                break;
        }
    }
    cparams.moe_cache_budget_mib = params.moe_cache.budget_mib;
    cparams.moe_cache_expert_parallel = params.moe_cache.expert_parallel;
    cparams.moe_cache_cpu_overlap = params.moe_cache.cpu_overlap;
    cparams.moe_cache_profile_path = params.moe_cache.profile_path.empty()
        ? nullptr : params.moe_cache.profile_path.c_str();

    return cparams;
}

//
// Threadpool utils
//

struct ggml_threadpool_params ggml_threadpool_params_from_cpu_params(const common_cpu_params & params) {
    struct ggml_threadpool_params tpp;

    ggml_threadpool_params_init(&tpp, params.n_threads); // setup the defaults

    if (params.mask_valid) {
        std::memcpy(&tpp.cpumask, &params.cpumask, GGML_MAX_N_THREADS);
    }

    tpp.prio       = params.priority;
    tpp.poll       = params.poll;
    tpp.strict_cpu = params.strict_cpu;

    return tpp;
}

common_threadpools::~common_threadpools() {
    if (!free_fn) {
        return;
    }
    free_fn(threadpool);
    free_fn(threadpool_batch);
}

void common_threadpools::init(llama_context * ctx, const common_params & params) {
    GGML_ASSERT(!threadpool);
    GGML_ASSERT(!threadpool_batch);

    COM_INF("llama threadpool init, n_threads = %d\n", (int) params.cpuparams.n_threads);

    auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!cpu_dev) {
        COM_WRN("%s", "no CPU backend found\n");
        return;
    }
    auto * reg = ggml_backend_dev_backend_reg(cpu_dev);
    auto * ggml_threadpool_new_fn = (decltype(ggml_threadpool_new) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
    free_fn = (decltype(ggml_threadpool_free) *) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");

    struct ggml_threadpool_params tpp_batch =
            ggml_threadpool_params_from_cpu_params(params.cpuparams_batch);
    struct ggml_threadpool_params tpp =
            ggml_threadpool_params_from_cpu_params(params.cpuparams);

    // each pool needs to match the respective n_threads exactly
    // see: https://github.com/ggml-org/llama.cpp/pull/27138#issuecomment-5332307332
    if (!ggml_threadpool_params_match(&tpp, &tpp_batch)) {
        threadpool_batch = ggml_threadpool_new_fn(&tpp_batch);
        if (!threadpool_batch) {
            COM_WRN("batch threadpool create failed : n_threads %d\n", tpp_batch.n_threads);
            return;
        }

        // start the non-batch threadpool in the paused state
        tpp.paused = true;
    }

    threadpool = ggml_threadpool_new_fn(&tpp);
    if (!threadpool) {
        COM_WRN("threadpool create failed : n_threads %d\n", tpp.n_threads);
        free_fn(threadpool_batch);
        threadpool_batch = nullptr;
        return;
    }

    llama_attach_threadpool(ctx, threadpool, threadpool_batch);
}

//
// Vocab utils
//

std::vector<llama_token> common_tokenize(
  const struct llama_context * ctx,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_tokenize(vocab, text, add_special, parse_special);
}

std::vector<llama_token> common_tokenize(
    const struct llama_vocab * vocab,
           const std::string & text,
                        bool   add_special,
                        bool   parse_special) {
    // upper limit for the number of tokens
    int n_tokens = text.length() + 2 * add_special;
    std::vector<llama_token> result(n_tokens);
    n_tokens = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
    if (n_tokens == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
    }
    if (n_tokens < 0) {
        result.resize(-n_tokens);
        int check = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
        GGML_ASSERT(check == -n_tokens);
    } else {
        result.resize(n_tokens);
    }
    return result;
}

std::string common_token_to_piece(const struct llama_context * ctx, llama_token token, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_token_to_piece(vocab, token, special);
}

std::string common_token_to_piece(const struct llama_vocab * vocab, llama_token token, bool special) {
    std::string piece;
    piece.resize(piece.capacity());  // using string internal cache, 15 bytes + '\n'
    const int n_chars = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
    if (n_chars < 0) {
        piece.resize(-n_chars);
        int check = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
        GGML_ASSERT(check == -n_chars);
    }
    else {
        piece.resize(n_chars);
    }

    return piece;
}

std::string common_detokenize(const struct llama_context * ctx, const std::vector<llama_token> & tokens, bool special) {
    const llama_model * model = llama_get_model(ctx);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    return common_detokenize(vocab, tokens, special);
}

std::string common_detokenize(const struct llama_vocab * vocab, const std::vector<llama_token> & tokens, bool special) {
    std::string text;
    text.resize(std::max(text.capacity(), tokens.size()));
    int32_t n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
    if (n_chars < 0) {
        text.resize(-n_chars);
        n_chars = llama_detokenize(vocab, tokens.data(), (int32_t)tokens.size(), &text[0], (int32_t)text.size(), false, special);
        GGML_ASSERT(n_chars <= (int32_t)text.size());  // whitespace trimming is performed after per-token detokenization
    }

    text.resize(n_chars);

    // NOTE: the original tokenizer decodes bytes after collecting the pieces.
    return text;
}

//
// Embedding utils
//

void common_embd_normalize(const float * inp, float * out, int n, int embd_norm) {
    double sum = 0.0;

    switch (embd_norm) {
        case -1: // no normalisation
            sum = 1.0;
            break;
        case 0: // max absolute
            for (int i = 0; i < n; i++) {
                if (sum < std::abs(inp[i])) {
                    sum = std::abs(inp[i]);
                }
            }
            sum /= 32760.0; // make an int16 range
            break;
        case 2: // euclidean
            for (int i = 0; i < n; i++) {
                sum += inp[i] * inp[i];
            }
            sum = std::sqrt(sum);
            break;
        default: // p-norm (euclidean is p-norm p=2)
            for (int i = 0; i < n; i++) {
                sum += std::pow(std::abs(inp[i]), embd_norm);
            }
            sum = std::pow(sum, 1.0 / embd_norm);
            break;
    }

    const float norm = sum > 0.0 ? 1.0 / sum : 0.0f;

    for (int i = 0; i < n; i++) {
        out[i] = inp[i] * norm;
    }
}

float common_embd_similarity_cos(const float * embd1, const float * embd2, int n){
    double sum  = 0.0;
    double sum1 = 0.0;
    double sum2 = 0.0;

    for (int i = 0; i < n; i++) {
        sum  += embd1[i] * embd2[i];
        sum1 += embd1[i] * embd1[i];
        sum2 += embd2[i] * embd2[i];
    }

    // Handle the case where one or both vectors are zero vectors
    if (sum1 == 0.0 || sum2 == 0.0) {
        if (sum1 == 0.0 && sum2 == 0.0) {
            return 1.0f; // two zero vectors are similar
        }
        return 0.0f;
    }

    return sum / (sqrt(sum1) * sqrt(sum2));
}

//
// Control vector utils
//

static common_control_vector_data common_control_vector_load_one(
        const common_control_vector_load_info & load_info,
        int32_t n_layer,
        enum llama_cvec_mode mode) {
    common_control_vector_data result = { -1, 1, 1.0f, {} };

    ggml_context * ctx = nullptr;
    struct gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &ctx,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(load_info.fname.c_str(), meta_gguf_params);
    if (!ctx_gguf) {
        COM_ERR("failed to load control vector file from %s\n", load_info.fname.c_str());
        return result;
    }

    int32_t n_tensors = gguf_get_n_tensors(ctx_gguf);
    if (n_tensors == 0) {
        COM_WRN("no direction tensors found in %s\n", load_info.fname.c_str());
    }

    const bool is_project = (mode != LLAMA_CVEC_MODE_ADD);
    int32_t max_layer = 0;
    int32_t max_dir   = 1;
    struct parsed_dir {
        int32_t layer_idx;
        const ggml_tensor * tensor;
    };
    std::vector<parsed_dir> parsed;
    parsed.reserve(n_tensors);

    for (int i = 0; i < n_tensors; i++) {
        std::string name = gguf_get_tensor_name(ctx_gguf, i);

        int layer_idx = -1;

        // split on '.'
        size_t dotpos = name.find('.');
        if (dotpos != std::string::npos && name.substr(0, dotpos) == "direction") {
            try {
                layer_idx = std::stoi(name.substr(dotpos + 1));
            } catch (...) {
                layer_idx = -1;
            }
        }
        if (layer_idx < 0) {
            COM_ERR("invalid/unparsable direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (layer_idx == 0) {
            COM_ERR("invalid (zero) direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        } else if (n_layer > 0 && layer_idx > n_layer) {
            COM_ERR("invalid (out-of-range) direction tensor layer index in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        struct ggml_tensor * tensor = ggml_get_tensor(ctx, name.c_str());
        if (tensor->type != GGML_TYPE_F32) {
            COM_ERR("invalid (non-F32) direction tensor type in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }
        const int n_dims = ggml_n_dims(tensor);
        if (is_project) {
            if (n_dims != 1 && n_dims != 2) {
                COM_ERR("invalid (non-1D/2D) direction tensor shape in %s\n", load_info.fname.c_str());
                result.n_embd = -1;
                break;
            }
        } else if (n_dims != 1) {
            COM_ERR("invalid (non-1D) direction tensor shape in %s\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        const int32_t t_embd = (int32_t) tensor->ne[0];
        const int32_t t_dir  = is_project ? (int32_t) tensor->ne[1] : 1;
        if (result.n_embd == -1) {
            result.n_embd = t_embd;
        } else if (t_embd != result.n_embd) {
            COM_ERR("direction tensor in %s does not match previous dimensions\n", load_info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        max_layer = std::max(max_layer, layer_idx);
        max_dir   = std::max(max_dir, t_dir);
        parsed.push_back({ layer_idx, tensor });
    }

    if (result.n_embd != -1 && max_layer > 0) {
        result.n_dir = is_project ? max_dir : 1;
        result.scale = is_project ? load_info.strength : 1.0f;
        const size_t layer_stride = (size_t) result.n_embd * (size_t) result.n_dir;
        result.data.assign((size_t) max_layer * layer_stride, 0.0f);

        for (const auto & item : parsed) {
            const float * src = (const float *) item.tensor->data;
            float * dst = result.data.data() + (size_t) (item.layer_idx - 1) * layer_stride;
            if (is_project) {
                const size_t n_copy = (size_t) result.n_embd * (size_t) item.tensor->ne[1];
                std::memcpy(dst, src, n_copy * sizeof(float));
            } else {
                for (int j = 0; j < result.n_embd; j++) {
                    dst[j] += src[j] * load_info.strength;  // allows multiple directions for same layer in same file
                }
            }
        }
    }

    if (result.n_embd == -1) {
        COM_WRN("skipping %s due to invalid direction tensors\n", load_info.fname.c_str());
        result.data.clear();
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx);

    return result;
}

common_control_vector_data common_control_vector_load(
        const std::vector<common_control_vector_load_info> & load_infos,
        int32_t n_layer,
        enum llama_cvec_mode mode) {
    common_control_vector_data result = { -1, 1, 1.0f, {} };
    const bool is_project = (mode != LLAMA_CVEC_MODE_ADD);

    for (const auto & info : load_infos) {
        auto cur = common_control_vector_load_one(info, n_layer, mode);

        if (cur.n_embd == -1) {
            result.n_embd = -1;
            break;
        }
        if (result.n_embd != -1 && result.n_embd != cur.n_embd) {
            COM_ERR("control vectors in %s does not match previous dimensions\n", info.fname.c_str());
            result.n_embd = -1;
            break;
        }

        if (result.n_embd == -1) {
            result = std::move(cur);
        } else if (!is_project) {
            result.data.resize(std::max(result.data.size(), cur.data.size()), 0.0f);  // extend if necessary
            for (size_t i = 0; i < cur.data.size(); i++) {
                result.data[i] += cur.data[i];
            }
        } else {
            if (cur.scale != result.scale) {
                COM_WRN("control vector projection mode uses a uniform scale (%.3f); ignoring differing scale %.3f for %s\n",
                        result.scale, cur.scale, info.fname.c_str());
            }
            const size_t res_stride = (size_t) result.n_embd * (size_t) result.n_dir;
            const size_t cur_stride = (size_t) cur.n_embd * (size_t) cur.n_dir;
            const size_t res_layers = res_stride ? result.data.size() / res_stride : 0;
            const size_t cur_layers = cur_stride ? cur.data.size() / cur_stride : 0;
            const size_t out_layers = std::max(res_layers, cur_layers);
            const int32_t out_dir   = result.n_dir + cur.n_dir;
            const size_t out_stride = (size_t) result.n_embd * (size_t) out_dir;

            std::vector<float> merged(out_layers * out_stride, 0.0f);
            for (size_t l = 0; l < out_layers; ++l) {
                float * dst = merged.data() + l * out_stride;
                if (l < res_layers) {
                    std::memcpy(dst, result.data.data() + l * res_stride, res_stride * sizeof(float));
                }
                if (l < cur_layers) {
                    std::memcpy(dst + res_stride, cur.data.data() + l * cur_stride, cur_stride * sizeof(float));
                }
            }
            result.n_dir = out_dir;
            result.data  = std::move(merged);
        }
    }

    if (result.n_embd == -1) {
        COM_ERR("%s", "no valid control vector files passed\n");
        result.data.clear();
    } else if (is_project) {
        result.applied_digest = common_projection_digest(mode, result.n_embd, result.n_dir, result.scale, result.data);
        result.applied_digest_valid = true;
    } else {
        llama_sha256_writer writer;
        static constexpr char domain[] = "llama.control-vector.applied-data/v1";
        writer.string(domain, sizeof(domain) - 1);
        writer.u32(uint32_t(result.n_embd));
        writer.u64(uint64_t(result.data.size()));
        writer.bytes(result.data.data(), result.data.size()*sizeof(float));
        result.applied_digest = writer.finish();
        result.applied_digest_valid = true;
    }

    return result;
}

std::array<uint8_t, 32> common_projection_digest(llama_cvec_mode mode, int32_t n_embd, int32_t n_dir,
        float scale, const std::vector<float> & data) {
    llama_sha256_writer writer;
    static constexpr char domain[] = "llama.control-vector.applied-data/v2";
    writer.string(domain, sizeof(domain) - 1);
    writer.u32(uint32_t(mode));
    writer.u32(uint32_t(n_embd));
    writer.u32(uint32_t(n_dir));
    uint32_t bits;
    static_assert(sizeof(bits) == sizeof(scale));
    std::memcpy(&bits, &scale, sizeof(bits));
    writer.u32(bits);
    writer.u64(data.size());
    writer.bytes(data.data(), data.size() * sizeof(float));
    return writer.finish();
}

ggml_opt_dataset_t common_opt_dataset_init(struct llama_context * ctx, const std::vector<llama_token> & tokens, int64_t stride) {
    const int64_t ne_datapoint = llama_n_ctx(ctx);
    const int64_t ndata        = (tokens.size() - ne_datapoint - 1) / stride;
    ggml_opt_dataset_t result = ggml_opt_dataset_init(
        GGML_TYPE_I32, GGML_TYPE_I32, ne_datapoint, ne_datapoint, ndata, /*ndata_shard =*/ 1);

    llama_token * data   = (llama_token *) ggml_opt_dataset_data(result)->data;
    llama_token * labels = (llama_token *) ggml_opt_dataset_labels(result)->data;

    for (int64_t idata = 0; idata < ndata; ++idata) {
        memcpy(data   + idata*ne_datapoint, tokens.data() + idata*stride + 0, ne_datapoint*sizeof(llama_token));
        memcpy(labels + idata*ne_datapoint, tokens.data() + idata*stride + 1, ne_datapoint*sizeof(llama_token));
    }

    return result;
}

ggml_opt_optimizer_params common_opt_lr_pars(void * userdata) {
    ggml_opt_optimizer_params result = ggml_opt_get_default_optimizer_params(nullptr);
    const lr_opt &            d      = *(lr_opt *) userdata;
    result.adamw.alpha = result.sgd.alpha = d.get_lr(d.epoch);
    result.sgd.wd = result.adamw.wd = d.wd;
    return result;
}

// TODO make all command line args case-insensitive
static inline bool eq_case_insensitive(char const* a, char const* b) {
    return !
#if defined(_MSC_VER)
        _stricmp
#else
        strcasecmp
#endif // defined(_MSC_VER)
        (a, b);
}

enum ggml_opt_optimizer_type common_opt_get_optimizer(const char * n) {
    if (eq_case_insensitive("adamw", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    }
    if (eq_case_insensitive("sgd", n)) {
        return GGML_OPT_OPTIMIZER_TYPE_SGD;
    }
    return GGML_OPT_OPTIMIZER_TYPE_COUNT;
}

// TODO simplify to use just log and exp
static float const k_log_2 = std::log(2.f);

void lr_opt::init() {
    if (lr_min > 0 && lr_min < lr0) {
        float nhalf = std::log(lr0 / lr_min) / k_log_2;
        float e     = epochs;
        if (decay_epochs > 0 && decay_epochs < e) {
            e = decay_epochs;
        } else {
            decay_epochs = e;
        }
        scale_epoch = nhalf / e;
    }
}

float lr_opt::get_lr(float epoch) const {
    float r = lr_min <= 0 ? lr0 :
        epoch >= decay_epochs ? lr_min :
        lr0 * std::pow(0.5f, epoch * scale_epoch);
    LOG_INF("epoch %.2g lr=%.2g\n", epoch, r);
    return r;
}

bool common_replay_last_token(struct llama_context * ctx, llama_token last_token, int32_t pos) {
    common_batch batch(ctx);
    batch.add(last_token, pos, 0, true);

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
        LOG_ERR("%s: failed to replay last token\n", __func__);
        return false;
    }
    return true;
}

void common_batch_clear(struct llama_batch & batch) {
    batch.n_tokens = 0;
}

void common_batch_add(
                 struct llama_batch & batch,
                        llama_token   id,
                          llama_pos   pos,
    const std::vector<llama_seq_id> & seq_ids,
                               bool   logits) {
    GGML_ASSERT(batch.seq_id[batch.n_tokens] && "llama_batch size exceeded");

    batch.token   [batch.n_tokens] = id;
    batch.pos     [batch.n_tokens] = pos;
    batch.n_seq_id[batch.n_tokens] = seq_ids.size();
    for (size_t i = 0; i < seq_ids.size(); ++i) {
        batch.seq_id[batch.n_tokens][i] = seq_ids[i];
    }
    batch.logits  [batch.n_tokens] = logits;

    batch.n_tokens++;
}

common_batch::common_batch(llama_context * ctx) : batch(llama_batch_ext_init(ctx)) {
    const auto rope_type = llama_model_rope_type(llama_get_model(ctx));
    n_pos = rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE ? GGML_MROPE_SECTIONS : 1;
    seq_id_limit = batch->n_seq_max;
}

void common_batch::clear() {
    tokens.clear();
    if (batch) {
        llama_batch_ext_clear(batch.get());
    }
}

int32_t common_batch::add(llama_token id, llama_pos pos, llama_seq_id seq_id, bool output) {
    GGML_ASSERT(batch && seq_id >= 0 && (uint32_t) seq_id < seq_id_limit);
    GGML_ASSERT(id >= 0 && id < batch->n_vocab);
    tokens.push_back({ id, { pos, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { seq_id } });
    return size() - 1;
}

int32_t common_batch::add(llama_token id, llama_pos pos, const std::vector<llama_seq_id> & seq_ids, bool output) {
    GGML_ASSERT(!seq_ids.empty());
    const int32_t idx = add(id, pos, seq_ids[0], output);
    for (size_t s = 1; s < seq_ids.size(); ++s) {
        GGML_ASSERT(add_seq(idx, seq_ids[s]));
    }
    return idx;
}

bool common_batch::add_seq(int32_t idx, llama_seq_id seq_id) {
    if (idx < 0 || idx >= size() || seq_id < 0 || (uint32_t) seq_id >= seq_id_limit) {
        return false;
    }
    auto & ids = tokens[idx].seq_ids;
    if (std::find(ids.begin(), ids.end(), seq_id) == ids.end()) {
        ids.push_back(seq_id);
    }
    return true;
}

bool common_batch::set_output(int32_t idx, bool value) {
    if (idx < 0 || idx >= size()) {
        return false;
    }
    tokens[idx].output = value;
    return true;
}

bool common_batch::set_embd(int32_t idx, llama_embd embd) {
    if (idx < 0 || idx >= size() || tokens[idx].embd.data || !embd.data ||
            embd.n_rows == 0 || embd.n_embd == 0 || embd.n_rows > SIZE_MAX / embd.n_embd) {
        return false;
    }
    const size_t width = embd.n_rows * embd.n_embd;
    if (width != batch->n_embd_inp && width != batch->n_embd_inp_enc) {
        return false;
    }
    tokens[idx].embd = embd;
    return true;
}

int32_t common_batch::add_embd(llama_embd embd, const llama_pos * pos, llama_seq_id seq_id, bool output) {
    GGML_ASSERT(batch && pos && seq_id >= 0 && (uint32_t) seq_id < seq_id_limit);
    token t = { LLAMA_TOKEN_NULL, { 0, 0, 0, 0 }, seq_id, output, { nullptr, 0, 0 }, { seq_id } };
    for (int32_t j = 0; j < n_pos; ++j) {
        t.pos[j] = pos[j];
    }
    tokens.push_back(t);
    const int32_t idx = size() - 1;
    GGML_ASSERT(set_embd(idx, embd));
    return idx;
}

llama_batch_ext * common_batch::get_sub_batch(int32_t off, int32_t n) {
    GGML_ASSERT(batch && "common_batch was not initialized with a context");
    GGML_ASSERT(off >= 0 && n >= 0 && off <= size() && n <= size() - off);
    llama_batch_ext * res = batch.get();
    llama_batch_ext_clear(res);
    for (int32_t i = off; i < off + n; ++i) {
        const token & t = tokens[i];
        const int32_t idx = t.id != LLAMA_TOKEN_NULL
            ? llama_batch_ext_add_token(res, t.seq_id, t.id)
            : llama_batch_ext_add_embd(res, t.seq_id, t.embd);
        if (idx < 0) {
            GGML_ABORT("%s: invalid staged entry %d (error %d)\n", __func__, i, idx);
        }
        GGML_ASSERT(idx == i - off);
        if (t.id != LLAMA_TOKEN_NULL && t.embd.data) {
            GGML_ASSERT(llama_batch_ext_set_embd_token(res, idx, t.embd));
        }
        GGML_ASSERT(llama_batch_ext_set_pos(res, idx, t.pos.data()));
        for (llama_seq_id seq_id : t.seq_ids) {
            if (seq_id != t.seq_id) {
                GGML_ASSERT(llama_batch_ext_add_seq(res, idx, seq_id));
            }
        }
        GGML_ASSERT(llama_batch_ext_set_output_logits(res, idx, t.output));
        if (t.decision_order != 0) {
            GGML_ASSERT(llama_batch_ext_set_decision_order(res, idx, (llama_decision_order) t.decision_order));
        }
    }
    return res;
}

common_batch common_batch_from_llama_batch(llama_context * ctx, const llama_batch & batch) {
    common_batch res(ctx);

    const bool has_token = batch.token != nullptr;
    const bool has_embd  = batch.embd  != nullptr;

    const size_t n_embd = llama_model_n_embd_inp(llama_get_model(ctx));

    // positions continue from the memory when none are given
    auto * mem = llama_get_memory(ctx);
    std::map<llama_seq_id, llama_pos> pos_next;

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        const int32_t      n_sid  = batch.seq_id && batch.n_seq_id ? batch.n_seq_id[i] : 1;
        if (n_sid <= 0 || (batch.seq_id && !batch.seq_id[i])) {
            GGML_ABORT("%s: invalid sequence set at token %d\n", __func__, i);
        }
        const llama_seq_id seq_id = batch.seq_id   ? batch.seq_id[i][0] : 0;

        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
        if (batch.pos && has_token) {
            pos[0] = batch.pos[i];
        } else if (batch.pos) {
            // embedding batch: section-major layout pos[j*n_tokens + i]
            for (int32_t j = 0; j < res.n_pos; ++j) {
                pos[j] = batch.pos[j * batch.n_tokens + i];
            }
        }

        const bool output = batch.logits ? batch.logits[i] != 0 : i == batch.n_tokens - 1;

        const llama_embd embd = { has_embd ? batch.embd + (size_t) i * n_embd : nullptr, 1, n_embd };

        int32_t idx;
        if (has_token) {
            idx = res.add(batch.token[i], pos[0], seq_id, output);
            if (has_embd) {
                if (!res.set_embd(idx, embd)) {
                    GGML_ABORT("%s: incompatible embedding at token %d\n", __func__, i);
                }
            }
        } else {
            idx = res.add_embd(embd, pos, seq_id, output);
        }

        for (int32_t s = 1; s < n_sid; ++s) {
            if (!res.add_seq(idx, batch.seq_id[i][s])) {
                GGML_ABORT("%s: invalid secondary sequence at token %d\n", __func__, i);
            }
        }
        if (!batch.pos) {
            // Query memory only after the batch API has validated the IDs. The
            // ID domain can exceed llama_n_seq_max() when KV is unified.
            auto found = pos_next.find(seq_id);
            pos[0] = found == pos_next.end() ? llama_memory_seq_pos_max(mem, seq_id) + 1 : found->second;
            for (llama_seq_id id : res.tokens[idx].seq_ids) {
                pos_next[id] = pos[0] + 1;
            }
            res.tokens[idx].pos[0] = pos[0];
            // get_sub_batch() renders the staged position on demand.
        }
    }

    return res;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_token * tokens, int32_t n_tokens) {
    common_batch batch(ctx);

    auto mem = llama_get_memory(ctx);
    llama_pos pos = llama_memory_seq_pos_max(mem, 0) + 1; // -1 + 1 == 0 when the memory is empty

    for (int32_t i = 0; i < n_tokens; ++i) {
        const bool output = i == n_tokens - 1;
        batch.add(tokens[i], pos, 0, output);
        pos++;
    }

    return batch;
}

common_batch common_batch_get_one(llama_context * ctx, const llama_tokens & tokens) {
    return common_batch_get_one(ctx, tokens.data(), (int32_t) tokens.size());
}

bool common_prompt_batch_decode(
              struct llama_context * ctx,
                const llama_tokens & all_tokens,
                               int   n_new,
                               int & n_past,
                               int   n_batch,
                  std::string_view   state_path,
                              bool   save_state) {
    if (n_new == 0) {
        return true;
    }
    const int offset = all_tokens.size() - n_new;

    if (save_state && n_new > 1) {
        const int n_tokens_before_last = n_new - 1;

        GGML_ASSERT(n_new <= n_batch);

        // Decode all but the last token so we can save the memory state before decoding the last token.
        // This is done so we can restore the session state later and replay the last token.
        // Memory implementations in recurrent/hybrid models don't support removing tokens from their
        // memory, so we can't just remove the last token from the memory and replay the last token which
        // is the reason for this logic.
        llama_tokens prefix_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_tokens_before_last);
        common_batch batch_prefix = common_batch_get_one(ctx, prefix_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_prefix.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_tokens_before_last;

        llama_state_save_file(ctx, state_path.data(), all_tokens.data(), all_tokens.size());
        COM_INF("saved session before last token to %s, n_new = %zu\n", state_path.data(), all_tokens.size());

        common_batch batch_last(ctx);
        batch_last.add(all_tokens.back(), n_past, 0, true);

        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch_last.get())) {
            COM_ERR("%s", "failed to eval last token\n");
            return false;
        }
        n_past++;
    } else {
        llama_tokens new_tokens(all_tokens.begin() + offset, all_tokens.begin() + offset + n_new);
        common_batch batch = common_batch_get_one(ctx, new_tokens);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            COM_ERR("%s", "failed to eval\n");
            return false;
        }
        n_past += n_new;
    }

    return true;
}

void common_byte_vector_resize_thp(std::vector<uint8_t> & v, size_t size) {
    if (size == 0) {
        v.clear();
        return;
    }
    const bool fresh_large = size >= (2u << 20) && v.capacity() < size;
    v.reserve(size);
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    if (fresh_large) {
        static const bool thp_enabled = []() {
            const char * env = std::getenv("LLAMA_HOST_THP");
            return env == nullptr || std::atoi(env) != 0;
        }();
        if (thp_enabled) {
            static const size_t page_sz = []() {
                long ps = sysconf(_SC_PAGESIZE);
                return ps > 0 ? static_cast<size_t>(ps) : size_t(4096);
            }();
            const uintptr_t p0 = reinterpret_cast<uintptr_t>(v.data());
            const uintptr_t p1 = p0 + size;
            const uintptr_t a0 = (p0 + page_sz - 1) & ~(page_sz - 1);
            const uintptr_t a1 = p1 & ~(page_sz - 1);
            if (a1 > a0) {
                (void) madvise(reinterpret_cast<void *>(a0), a1 - a0, MADV_HUGEPAGE);
            }
        }
    }
#else
    (void) fresh_large;
#endif
    v.resize(size);
}

common_shared_byte_buffer::common_shared_byte_buffer(
        const common_shared_byte_buffer & other) {
    bytes_ = other.bytes_;
    // A copied handle has not acquired its own ledger reference. The shared
    // storage retains the immutable allocation identity for later admission.
    accounting_owned_ = false;
}

common_shared_byte_buffer & common_shared_byte_buffer::operator=(
        const common_shared_byte_buffer & other) {
    if (this == &other) {
        return *this;
    }
    if (accounting_owned_) {
        throw std::logic_error(
            "cannot replace an accounted checkpoint allocation");
    }
    common_shared_byte_buffer replacement(other);
    bytes_ = std::move(replacement.bytes_);
    accounting_owned_ = false;
    return *this;
}

common_shared_byte_buffer::common_shared_byte_buffer(
        common_shared_byte_buffer && other) noexcept
    : bytes_(std::move(other.bytes_)),
      accounting_owned_(other.accounting_owned_) {
    other.accounting_owned_ = false;
}

common_shared_byte_buffer & common_shared_byte_buffer::operator=(
        common_shared_byte_buffer && other) noexcept {
    if (this == &other) {
        return *this;
    }
    GGML_ASSERT(!accounting_owned_);
    bytes_ = std::move(other.bytes_);
    accounting_owned_ = other.accounting_owned_;
    other.accounting_owned_ = false;
    return *this;
}

size_t common_shared_byte_buffer::size() const noexcept {
    return bytes_ ? bytes_->bytes.size() : 0;
}

bool common_shared_byte_buffer::empty() const noexcept {
    return !bytes_ || bytes_->bytes.empty();
}

const uint8_t * common_shared_byte_buffer::data() const noexcept {
    return bytes_ ? bytes_->bytes.data() : nullptr;
}

void common_shared_byte_buffer::clear() noexcept {
    bytes_.reset();
    accounting_owned_ = false;
}

const uint8_t & common_shared_byte_buffer::operator[](
        size_t index) const noexcept {
    return bytes_->bytes[index];
}

const std::vector<uint8_t> & common_shared_byte_buffer::view()
        const noexcept {
    static const std::vector<uint8_t> empty;
    return bytes_ ? bytes_->bytes : empty;
}

bool common_shared_byte_buffer::shares_storage_with(
        const common_shared_byte_buffer & other) const noexcept {
    return bytes_ && bytes_ == other.bytes_;
}

const void * common_shared_byte_buffer::storage_identity() const noexcept {
    return bytes_.get();
}

long common_shared_byte_buffer::storage_use_count() const noexcept {
    return bytes_ ? bytes_.use_count() : 0;
}

bool common_shared_byte_buffer::accounting_binding(
        const void *& owner, uint64_t & allocation) const noexcept {
    owner = nullptr;
    allocation = 0;
    if (!bytes_ || bytes_->accounting_owner == nullptr ||
        bytes_->accounting_allocation == 0) {
        return false;
    }
    owner = bytes_->accounting_owner;
    allocation = bytes_->accounting_allocation;
    return true;
}

bool common_shared_byte_buffer::owns_accounting_binding(
        const void * owner, uint64_t allocation) const noexcept {
    return accounting_owned_ && bytes_ &&
           bytes_->accounting_owner == owner &&
           bytes_->accounting_allocation == allocation;
}

bool common_shared_byte_buffer::bind_accounting(
        const void * owner, uint64_t allocation) const noexcept {
    if (!bytes_ || bytes_->bytes.empty() || owner == nullptr ||
        allocation == 0) {
        return false;
    }
    if (bytes_->accounting_owner != nullptr ||
        bytes_->accounting_allocation != 0) {
        const bool same = bytes_->accounting_owner == owner &&
                          bytes_->accounting_allocation == allocation;
        accounting_owned_ |= same;
        return same;
    }
    bytes_->accounting_owner = owner;
    bytes_->accounting_allocation = allocation;
    accounting_owned_ = true;
    return true;
}

bool common_shared_byte_buffer::unbind_accounting(
        const void * owner, uint64_t allocation,
        bool clear_storage_binding) const noexcept {
    if (!bytes_ || bytes_->accounting_owner != owner ||
        bytes_->accounting_allocation != allocation) {
        return false;
    }
    accounting_owned_ = false;
    if (clear_storage_binding) {
        bytes_->accounting_owner = nullptr;
        bytes_->accounting_allocation = 0;
    }
    return true;
}

bool operator==(
        const common_shared_byte_buffer & a,
        const common_shared_byte_buffer & b) noexcept {
    return a.view() == b.view();
}

bool common_prompt_checkpoint::empty() const {
    return data_tgt.empty();
}

size_t common_prompt_checkpoint::size() const {
    return data_tgt.size() + data_dft.size() + data_qsa.size() + accel.size();
}

void common_prompt_checkpoint::clear() {
    clear_vbr_host_stem();
    n_tokens = 0;
    id_task  = -1;

    pos_min = 0;
    pos_max = 0;

    checkpoint_epoch     = 0;
    checkpoint_epoch_swa = 0;

    computation_frontier.clear();
    cache_family = {};

    data_tgt.clear();
    data_dft.clear();
    data_qsa.clear();
    data_dft_full_sequence = false;
    accel.clear();
}

void common_prompt_checkpoint::update_pos(
        int64_t n_tokens,
        llama_pos pos_min,
        llama_pos pos_max) {
    clear_vbr_host_stem();
    this->n_tokens = n_tokens;
    this->pos_min  = pos_min;
    this->pos_max  = pos_max;
}

void common_prompt_checkpoint::update_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    clear_vbr_host_stem();
    if (ctx == nullptr) {
        return;
    }

    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    size_t n = 0;
    data_tgt.overwrite(ckpt_size, [&](uint8_t * data, size_t size) {
        n = llama_state_seq_get_data_ext(
            ctx, data, size, seq_id, flags);
    });
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
}

void common_prompt_checkpoint::update_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) {
    clear_vbr_host_stem();
    if (ctx == nullptr) {
        return;
    }

    data_dft_full_sequence = flags == LLAMA_STATE_SEQ_FLAGS_NONE;

    const size_t ckpt_size = llama_state_seq_get_size_ext(ctx, seq_id, flags);

    size_t n = 0;
    data_dft.overwrite(ckpt_size, [&](uint8_t * data, size_t size) {
        n = llama_state_seq_get_data_ext(
            ctx, data, size, seq_id, flags);
    });
    if (n != ckpt_size) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", ckpt_size, n);
    }
}

void common_prompt_checkpoint::load_tgt(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (ctx == nullptr) {
        return;
    }

    if (data_tgt.empty()) {
        return;
    }

    const size_t n = llama_state_seq_set_data_ext(ctx, data_tgt.data(), data_tgt.size(), seq_id, flags);
    if (n != data_tgt.size()) {
        GGML_ABORT("checkpoint size mismatch: expected %zu, got %zu\n", data_tgt.size(), n);
    }
}

void common_prompt_checkpoint::load_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (!try_load_dft(ctx, seq_id, flags)) {
        GGML_ABORT("checkpoint restore rejected: expected %zu bytes\n", data_dft.size());
    }
}

bool common_prompt_checkpoint::try_load_dft(
        llama_context * ctx,
        llama_seq_id seq_id,
        llama_state_seq_flags flags) const {
    if (data_dft.empty()) {
        return true;
    }

    if (ctx == nullptr) {
        return false;
    }

    const auto restore_flags = data_dft_full_sequence
        ? LLAMA_STATE_SEQ_FLAGS_NONE : flags;
    return llama_state_seq_set_data_ext(
        ctx, data_dft.data(), data_dft.size(), seq_id, restore_flags) == data_dft.size();
}

void common_prompt_checkpoint::clear_tgt() {
    clear_vbr_host_stem();
    data_tgt.clear();
    data_qsa.clear();
}

void common_prompt_checkpoint::clear_dft() {
    clear_vbr_host_stem();
    data_dft.clear();
    data_dft_full_sequence = false;
    accel.spec.clear();
}
