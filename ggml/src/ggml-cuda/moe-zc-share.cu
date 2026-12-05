#include "common.cuh"
#include "moe-zc-share.cuh"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <mutex>
#include <shared_mutex>
#include <vector>

#if defined(_WIN32)
#  define WIN32_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
#else
#  include <unistd.h>
#endif

struct moe_zc_state {
    bool init = false;
    size_t budget = 0;
    size_t registered = 0;
    std::map<uintptr_t, uintptr_t> ranges;
    std::map<uintptr_t, uintptr_t> skipped;  // fill sources not to register: already pinned, or failed to
    // exclusive across a registration change and its map update, shared across a copy's edge lookup and
    // submission: a copy split by the map must not reach CUDA while the map and the registrations disagree
    std::shared_mutex ranges_mu;
    std::mutex register_mu;  // held by every map writer: lookups under it need no ranges_mu, and it alone guards skipped
};

static moe_zc_state g_zc;

// Physical RAM, queried directly: libggml-cuda links only ggml-base, not the backend registry.
static size_t moe_zc_host_ram() {
#if defined(_WIN32)
    MEMORYSTATUSEX status;
    status.dwLength = sizeof(status);
    return GlobalMemoryStatusEx(&status) ? (size_t) status.ullTotalPhys : 0;
#else
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long page_size = sysconf(_SC_PAGE_SIZE);
    return pages > 0 && page_size > 0 ? (size_t) pages * (size_t) page_size : 0;
#endif
}

static void moe_zc_init() {
    if (g_zc.init) {
        return;
    }
    g_zc.init = true;
    const char * gb = getenv("GGML_MOE_ZC_SHARE_GB");
    g_zc.budget = (size_t) ((gb ? atof(gb) : 64.0) * (1ull << 30));
    if (!gb) {
        // registered pages stay locked in RAM: default to half of it, so fill registration covers big MoEs
        g_zc.budget = std::max(g_zc.budget, moe_zc_host_ram() / 2);
    }
}

// Registers the whole pages inside the tensor, in place: no copy, the page cache stays the only one.
static bool moe_zc_register(const void * data, size_t bytes) {
    const uintptr_t page = 4096;
    const uintptr_t begin = ((uintptr_t) data + page - 1) & ~(page - 1);
    const uintptr_t end = ((uintptr_t) data + bytes) & ~(page - 1);
    if (end <= begin || g_zc.registered + (end - begin) > g_zc.budget) {
        return false;
    }
    cudaError_t err;
    {
        // the warning below runs after the lock: a log callback may itself upload
        std::lock_guard<std::shared_mutex> lock(g_zc.ranges_mu);
        err = cudaHostRegister((void *) begin, end - begin,
                cudaHostRegisterPortable | cudaHostRegisterMapped | cudaHostRegisterReadOnly);
        void * device = nullptr;
        if (err == cudaSuccess) {
            err = cudaHostGetDevicePointer(&device, (void *) begin, 0);
            if (err != cudaSuccess || device != (void *) begin) {
                cudaHostUnregister((void *) begin);
                err = err != cudaSuccess ? err : cudaErrorNotSupported;
            }
        }
        if (err == cudaSuccess) {
            g_zc.ranges[begin] = end;
            g_zc.registered += end - begin;
            return true;
        }
        (void) cudaGetLastError();
    }
    GGML_LOG_WARN("moe zc share: registering %.1f MiB failed: %s\n", (end - begin) / 1048576.0, cudaGetErrorString(err));
    return false;
}

// Whether one range of ranges holds [begin, end).
static bool moe_zc_covered(const std::map<uintptr_t, uintptr_t> & ranges, const char * begin, const char * end) {
    auto it = ranges.upper_bound((uintptr_t) begin);
    if (it == ranges.begin()) {
        return false;
    }
    --it;
    return (uintptr_t) end <= it->second;
}

// A host copy must not straddle a registration edge (invalid argument, or a copy fault that kills the
// context), and registrations end inside tensors, so a copy from host weights is split at every edge it crosses.
cudaError_t moe_zc_memcpy_h2d_async(void * dst, const void * src, size_t bytes, cudaStream_t stream) {
    std::shared_lock<std::shared_mutex> lock(g_zc.ranges_mu);
    static thread_local std::vector<size_t> cuts;
    cuts.clear();
    const uintptr_t begin = (uintptr_t) src, end = begin + bytes;
    auto it = g_zc.ranges.upper_bound(begin);
    if (it != g_zc.ranges.begin()) {
        --it;
    }
    for (; it != g_zc.ranges.end() && it->first < end; ++it) {
        for (const uintptr_t edge : { it->first, it->second }) {
            if (edge > begin && edge < end) {
                cuts.push_back(edge - begin);
            }
        }
    }
    cuts.push_back(bytes);
    size_t off = 0;
    cudaError_t err = cudaSuccess;
    for (size_t i = 0; i < cuts.size() && err == cudaSuccess; i++) {
        err = cudaMemcpyAsync((char *) dst + off, (const char *) src + off, cuts[i] - off, cudaMemcpyHostToDevice, stream);
        off = cuts[i];
    }
    return err;
}

void moe_zc_register_fill_source(const void * src, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_zc.register_mu);
    moe_zc_init();
    const uintptr_t page = 4096;
    const char * begin = (const char *) (((uintptr_t) src + page - 1) & ~(page - 1));
    const char * end = (const char *) (((uintptr_t) src + bytes) & ~(page - 1));
    if (end <= begin || moe_zc_covered(g_zc.ranges, begin, end) || moe_zc_covered(g_zc.skipped, begin, end)) {
        return;
    }
    cudaPointerAttributes attributes{};
    const bool pinned = cudaPointerGetAttributes(&attributes, begin) == cudaSuccess && attributes.type == cudaMemoryTypeHost;
    (void) cudaGetLastError();
    if (pinned || !moe_zc_register(src, bytes)) {
        g_zc.skipped[(uintptr_t) begin] = (uintptr_t) end;
    }
}

void moe_zc_forget(const void * src, size_t bytes) {
    std::lock_guard<std::mutex> lock(g_zc.register_mu);
    if (!g_zc.init) {
        return;
    }
    const uintptr_t begin = (uintptr_t) src, end = begin + bytes;
    std::lock_guard<std::shared_mutex> ranges_lock(g_zc.ranges_mu);
    for (auto * ranges : { &g_zc.ranges, &g_zc.skipped }) {
        auto it = ranges->upper_bound(begin);
        if (it != ranges->begin() && std::prev(it)->second > begin) {
            --it;
        }
        while (it != ranges->end() && it->first < end) {
            if (ranges == &g_zc.ranges) {
                cudaHostUnregister((void *) it->first);
                g_zc.registered -= it->second - it->first;
            }
            it = ranges->erase(it);
        }
    }
    (void) cudaGetLastError();
}
