#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/allreduce-oneshot.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/moe-cache.cuh"
#include "ggml-cuda/moe-tier.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/chain.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/cuda-graph-key.h"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fattn-mma-f16-rel.cuh"
#include "ggml-cuda/fp8-channel.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/inkling2.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/exl3.cuh"
#include "ggml-cuda/mmvq-post-silu-match.h"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/moe-cpu-share.cuh"
#include "ggml-cuda/dsa-topk.cuh"
#include "ggml-cuda/kpool-pool.cuh"
#include "ggml-cuda/sel-mask.cuh"
#include "ggml-cuda/set-rows-concat.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/vbr-transcode.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/gated_delta_net_fla_ptx.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/hc-combine-match.h"
#include "ggml-cuda/hc-stream-mean.cuh"
#include "ggml-cuda/hc-stream-mean-match.h"
#include "ggml-cuda/hc-grouped-rms-match.h"
#include "ggml-cuda/dflash2-conv.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/turbo-wht.cuh"
#include "ggml-cuda/host-feed.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/humming-fp8.cuh"
#include "ggml-cuda/humming-fp8-block.cuh"
#include "ggml-cuda/int8-channel.cuh"
#include "ggml-cuda/fp8-channel-bf16.cuh"
#include "ggml-cuda/marlin-q4-a32.cuh"
#include "ggml-cuda/marlin-q8-g128.cuh"
#include "ggml-cuda/moe-zc-share.cuh"
#include "ggml.h"


#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#endif

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    // A fatal callback/abort can interrupt buffered logging. Preserve one
    // complete origin record directly on stderr before entering the common
    // logger and stack-trace terminal.
    fprintf(stderr, "%s error: %s; device=%d; function=%s; source=%s:%d; statement=%s\n",
            GGML_CUDA_NAME, msg, id, func, file, line, stmt);
    fflush(stderr);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

// Graph buffers and the pool grow after the MoE cache has taken free-minus-reserve, and each growth would eat the
// free memory that lazily loaded kernel modules need: a load that fails for memory leaves its kernel unlaunchable
// even after a trim. Surrender cache storage first so growth leaves a floor free.
static void ggml_cuda_keep_free_floor(int device, size_t size) {
    constexpr size_t floor_bytes = 4 * ggml_cuda_compute_vmm_chunk;
    size_t free_bytes = 0, total_bytes = 0;
    if (ggml_cuda_device_memory_info(device, &free_bytes, &total_bytes) == cudaSuccess && free_bytes < size + floor_bytes) {
        // the trim frees the same floor beyond what it is asked for
        ggml_moe_cache_trim(device, size > free_bytes ? size - free_bytes : 0);
    }
}

static cudaError_t ggml_cuda_device_malloc_trim(void ** ptr, size_t size, int device) {
    ggml_cuda_keep_free_floor(device, size);
    cudaError_t err = ggml_cuda_device_malloc(ptr, size, device);
    while (err == cudaErrorMemoryAllocation && ggml_moe_cache_trim(device, size) > 0) {
        (void)cudaGetLastError();
        err = ggml_cuda_device_malloc(ptr, size, device);
    }
    return err;
}

void ggml_cuda_set_max_dynamic_smem_impl(const void * kernel, int nbytes) {
    cudaError_t err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes);
    while (err == cudaErrorMemoryAllocation && ggml_moe_cache_trim(ggml_cuda_get_device(), ggml_cuda_compute_vmm_chunk) > 0) {
        (void)cudaGetLastError();
        err = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, nbytes);
    }
    CUDA_CHECK(err);
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;
    return archNum;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);
        info.devices[id].total_vram = device_vram;

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].l2_size    = prop.l2CacheSize;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (getenv("GGML_CUDA_P2P") != nullptr) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                }
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_cuda_pool_leg(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc_trim(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            err = ggml_cuda_device_malloc_trim(&ptr, look_ahead_size, device);
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        if (err != cudaSuccess) {
            // The caller converts a null pool allocation into GGML_STATUS_ALLOC_FAILED.
            // Clear the runtime's sticky allocation error before returning control.
            (void) cudaGetLastError();
            return nullptr;
        }
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
// Devices granted access to a VMM mapping on physical_device. NCCL implicitly enables peer
// access (cudaDeviceEnablePeerAccess), and GGML_CUDA_P2P enables it explicitly. Unlike
// cudaMalloc buffers, VMM allocations do not become peer-accessible from that alone, so
// peers must be granted explicitly. With virtual devices, grant access on the backing
// *physical* devices (deduplicated, since several virtual devices can map to the same GPU).
static std::vector<CUmemAccessDesc> ggml_cuda_vmm_access_descs(int physical_device) {
    bool use_peer_access = getenv("GGML_CUDA_P2P") != nullptr;
#if defined(GGML_USE_NCCL)
    use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

    std::vector<CUmemAccessDesc> access_descs;
    bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
    const int device_count = use_peer_access ? ggml_cuda_info().device_count : 0;
    for (int id = 0; id < device_count; ++id) {
        const int id_physical = ggml_cuda_get_physical_device(id);
        if (id_physical != physical_device) {
            int can_access_peer = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
            if (!can_access_peer) {
                continue;
            }
        }
        if (physical_seen[id_physical]) {
            continue;
        }
        physical_seen[id_physical] = true;
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = id_physical;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access_descs.push_back(access);
    }
    if (access_descs.empty()) {
        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = physical_device;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access_descs.push_back(access);
    }
    return access_descs;
}

struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    bool is_vmm() const override { return true; }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        if (size > SIZE_MAX - alignment) {
            return nullptr;
        }
        size = alignment * ((size + alignment - 1) / alignment);
#if defined(GGML_USE_HIP)
        // RDNA4 kernels can issue a vector access immediately past the logical compute workspace.
        // Unlike the legacy pool's 5% look-ahead allocation, the VMM pool otherwise maps exactly
        // to the requested high-water. Keep one physical granule as part of each live allocation
        // so the access cannot cross into an unmapped page or an adjacent workspace.
        if (GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[device].cc)) {
            if (size > SIZE_MAX - granularity) {
                return nullptr;
            }
            size += granularity;
        }
#endif

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            if (reserve_size > SIZE_MAX - granularity) {
                return nullptr;
            }
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            if (reserve_size > CUDA_POOL_VMM_MAX_SIZE || pool_size > CUDA_POOL_VMM_MAX_SIZE - reserve_size) {
                return nullptr;
            }

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            // On OOM, surrender MoE cache storage while that frees any. Each vendor
            // returns its own error enum from cuMemCreate (CUresult on CUDA,
            // hipError_t on HIP, MUresult on MUSA).
            const auto out_of_memory =
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                cudaErrorMemoryAllocation;
#else
                CUDA_ERROR_OUT_OF_MEMORY;
#endif
            ggml_cuda_keep_free_floor(device, reserve_size);
            auto create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
            if (create_result == out_of_memory) {
                GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: growing %.2f MiB to %.2f MiB failed\n",
                              device, reserve_size/1024.0/1024.0, (pool_size + reserve_size)/1024.0/1024.0);
                while (create_result == out_of_memory && ggml_moe_cache_trim(device, reserve_size) > 0) {
                    create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
                }
            }
            if (create_result != CUDA_SUCCESS) {
                return nullptr;
            }

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // set access
            // ROCm workaround (buun-llama-cpp#69): hipMemSetAccess only succeeds on a
            // range starting at the pool base — per-offset grants on later mappings return
            // hipErrorInvalidValue. Granting the whole contiguous [base, base+size+new) range
            // is safe because this pool only ever grows and has no unmapped holes. This behavior
            // has been observed on both gfx1100 and gfx1201.
            // NOTE for VBR-on-ROCm: vbr-vmm.cu grants per-chunk AND unmaps (holes) — this
            // whole-range trick cannot transfer there; needs its own design.
            const std::vector<CUmemAccessDesc> access_descs = ggml_cuda_vmm_access_descs(physical_device);
            CU_CHECK(cuMemSetAccess(pool_addr, pool_size + reserve_size, access_descs.data(), access_descs.size()));

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int                  device,
                                                                               [[maybe_unused]] int stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

unsigned int * ggml_cuda_ticket_counter(ggml_backend_cuda_context & ctx, ggml_cuda_ticket_slot slot) {
    unsigned int * & counters = ctx.ticket_counter_storage[ctx.curr_stream_no];
    bool & inited = ctx.ticket_counter_init[ctx.curr_stream_no];
    if (counters == nullptr || !inited) {
        ggml_cuda_set_device(ctx.device);
        const size_t bytes = GGML_CUDA_TICKET_COUNT * sizeof(unsigned int);
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &cap_status));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (cap_status != cudaStreamCaptureStatusNone) {
            // Initialize outside the active capture on a dedicated non-blocking stream so
            // an aborted graph capture can never leave the published counter block unzeroed.
            cudaStreamCaptureMode mode = cudaStreamCaptureModeRelaxed;
            CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
            unsigned int * ptr = counters;
            if (ptr == nullptr) {
                CUDA_CHECK(cudaMalloc(&ptr, bytes));
            }
            cudaStream_t init_stream = nullptr;
            CUDA_CHECK(cudaStreamCreateWithFlags(&init_stream, cudaStreamNonBlocking));
            CUDA_CHECK(cudaMemsetAsync(ptr, 0, bytes, init_stream));
            CUDA_CHECK(cudaStreamSynchronize(init_stream));
            CUDA_CHECK(cudaStreamDestroy(init_stream));
            CUDA_CHECK(cudaThreadExchangeStreamCaptureMode(&mode));
            counters = ptr;
            inited   = true;
            return counters + slot;
        }
#endif
        if (counters == nullptr) {
            CUDA_CHECK(cudaMalloc(&counters, bytes));
        }
        CUDA_CHECK(cudaMemsetAsync(counters, 0, bytes, ctx.stream()));
        // On HIP/MUSA, if first init happens during capture, leave inited=false so an aborted
        // capture still re-initializes the counter block on the next retry.
        inited = (cap_status == cudaStreamCaptureStatusNone);
    }
    return counters + slot;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
std::atomic<uint64_t> & ggml_cuda_weight_buffer_epoch() {
    static std::atomic<uint64_t> epoch{1};
    return epoch;
}

static inline void ggml_cuda_bump_weight_epoch(ggml_backend_buffer_t buffer) {
    if (buffer != nullptr && ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        ggml_cuda_weight_buffer_epoch().fetch_add(1, std::memory_order_relaxed);
    }
}

static inline void ggml_cuda_bump_layout_epoch() {
    ggml_cuda_weight_buffer_epoch().fetch_add(1, std::memory_order_relaxed);
}

void ggml_backend_cuda_context::reclaim_retired_weight_caches(bool force_all) {
    if (retired_weight_resources.empty()) {
        return;
    }
    bool any_reclaimable = force_all;
    if (!any_reclaimable) {
        for (const auto & r : retired_weight_resources) {
            if (step_graph_epoch_refs.count(r.epoch) == 0) {
                any_reclaimable = true;
                break;
            }
        }
    }
    if (!any_reclaimable) {
        return;
    }
    ggml_cuda_set_device(device);
    for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
        if (streams[device][j] != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(streams[device][j]));
        }
    }
    std::vector<retired_weight_resource> keep;
    keep.reserve(retired_weight_resources.size());
    for (auto & r : retired_weight_resources) {
        if (!force_all && step_graph_epoch_refs.count(r.epoch) != 0) {
            keep.push_back(r);
            continue;
        }
        if (r.event != nullptr) {
            CUDA_CHECK(cudaEventDestroy(r.event));
        }
        if (r.ptr != nullptr) {
            CUDA_CHECK(cudaFree(r.ptr));
        }
    }
    retired_weight_resources.swap(keep);
}

void ggml_backend_cuda_context::clear_weight_caches() {
    const bool has_derived =
        !bf16_packed_weights.empty() || !loop_ctrl_wd_f16_cache.empty() || !humming_fp8_cache.empty();
#ifdef USE_CUDA_GRAPH
    const bool has_graphs = !cuda_graphs.empty();
#else
    const bool has_graphs = false;
#endif
    if (!has_derived && !has_graphs) {
        return;
    }
    ggml_cuda_set_device(device);
    for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
        if (streams[device][j] != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(streams[device][j]));
        }
    }
#ifdef USE_CUDA_GRAPH
    // Invalidate all live captured executables before retiring cached weight pointers
    // so no graph can replay stale or freed device allocations.
    cuda_graphs.clear();
#endif
    const uint64_t pack_epoch = cached_weight_epoch;
    const bool defer_free = (step_graph_epoch_refs.count(pack_epoch) != 0);
    for (auto & e : bf16_packed_weights) {
        if (defer_free) {
            if (e.dev_ptr != nullptr || e.ready_event != nullptr) {
                retired_weight_resources.push_back(retired_weight_resource{pack_epoch, e.dev_ptr, e.ready_event});
            }
        } else {
            if (e.ready_event != nullptr) {
                CUDA_CHECK(cudaEventDestroy(e.ready_event));
            }
            if (e.dev_ptr != nullptr) {
                CUDA_CHECK(cudaFree(e.dev_ptr));
            }
        }
        e.ready_event = nullptr;
        e.dev_ptr = nullptr;
    }
    bf16_packed_weights.clear();
    bf16_packed_weights_bytes = 0;
    for (auto & kv : loop_ctrl_wd_f16_cache) {
        if (defer_free) {
            if (kv.second.dev_ptr != nullptr || kv.second.ready_event != nullptr) {
                retired_weight_resources.push_back(retired_weight_resource{pack_epoch, kv.second.dev_ptr, kv.second.ready_event});
            }
        } else {
            if (kv.second.ready_event != nullptr) {
                CUDA_CHECK(cudaEventDestroy(kv.second.ready_event));
            }
            if (kv.second.dev_ptr != nullptr) {
                CUDA_CHECK(cudaFree(kv.second.dev_ptr));
            }
        }
        kv.second.ready_event = nullptr;
        kv.second.dev_ptr = nullptr;
    }
    loop_ctrl_wd_f16_cache.clear();
    for (auto & kv : humming_fp8_cache) {
        if (defer_free) {
            if (kv.second.scale != nullptr) {
                retired_weight_resources.push_back(retired_weight_resource{pack_epoch, kv.second.scale, nullptr});
            }
        } else {
            if (kv.second.scale != nullptr) {
                CUDA_CHECK(cudaFree(kv.second.scale));
            }
        }
        kv.second.scale = nullptr;
    }
    humming_fp8_cache.clear();
}
#endif

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    // Persistent backend workspaces are context-owned and can be referenced by queued kernels
    // without appearing in a graph node's src[]. Drain every live stream before releasing them.
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                ggml_cuda_set_device(i);
                CUDA_CHECK(cudaStreamSynchronize(streams[i][j]));
            }
        }
    }
    ggml_cuda_fattn_scratch_free(*this);
    ggml_cuda_vbr_transcode_workspace_free(*this);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    step_graph_epoch_refs.clear();
    clear_weight_caches();
    reclaim_retired_weight_caches(/*force_all=*/true);
#endif

    // Shared-quantize cache buffers are raw device allocations, not pool memory: the pool frees
    // strict LIFO and these are taken while transient pool allocations sit below them, so free
    // order here does not matter.
    for (const auto & e : q8_cache.entries) {
        if (e.ptr != nullptr) {
            ggml_cuda_set_device(e.dev);
            CUDA_CHECK(cudaFree(e.ptr));
        }
    }
    for (char * ptr : q8_cache.retired) {
        if (ptr != nullptr) {
            CUDA_CHECK(cudaFree(ptr));
        }
    }
    q8_cache.retired.clear();

#if !defined(GGML_USE_HIP)
    ggml_cuda_set_device(device);
    if (hc_bf16_sidecar.ptr != nullptr) {
        CUDA_CHECK(cudaFree(hc_bf16_sidecar.ptr));
        hc_bf16_sidecar.ptr = nullptr;
        hc_bf16_sidecar.cap = 0;
    }
    for (void * ptr : hc_bf16_sidecar.retired) {
        if (ptr != nullptr) {
            CUDA_CHECK(cudaFree(ptr));
        }
    }
    hc_bf16_sidecar.retired.clear();
#endif

    ggml_cuda_set_device(device);
    for (int * ptr : exl3_int8_counter_storage) {
        if (ptr != nullptr) {
            CUDA_CHECK(cudaFree(ptr));
        }
    }
    for (unsigned int * ptr : ticket_counter_storage) {
        if (ptr != nullptr) {
            CUDA_CHECK(cudaFree(ptr));
        }
    }
#if !defined(GGML_USE_HIP)
    for (auto & item : humming_fp8_cache) {
        CUDA_CHECK(cudaFree(item.second.scale));
    }
    for (auto & item : humming_prepared_activations) {
        CUDA_CHECK(cudaFree(item.second.ptr));
        for (nv_bfloat16 * ptr : item.second.retired) {
            CUDA_CHECK(cudaFree(ptr));
        }
    }
    for (int i = 0; i < GGML_CUDA_MAX_STREAMS; ++i) {
        auto & storage = humming_fp8_locks[i];
        if (storage.ptr != nullptr) {
            CUDA_CHECK(cudaFree(storage.ptr));
        }
        for (int32_t * ptr : storage.retired) {
            CUDA_CHECK(cudaFree(ptr));
        }
        auto & input = humming_inputs[i];
        if (input.ptr != nullptr) {
            CUDA_CHECK(cudaFree(input.ptr));
        }
        for (nv_bfloat16 * ptr : input.retired) {
            CUDA_CHECK(cudaFree(ptr));
        }
        auto & output = humming_outputs[i];
        if (output.ptr != nullptr) {
            CUDA_CHECK(cudaFree(output.ptr));
        }
        for (nv_bfloat16 * ptr : output.retired) {
            CUDA_CHECK(cudaFree(ptr));
        }
        auto & q8 = mmq_q8_activations[i];
        if (q8.ptr != nullptr) {
            CUDA_CHECK(cudaFree(q8.ptr));
        }
        for (char * ptr : q8.retired) {
            CUDA_CHECK(cudaFree(ptr));
        }
    }
#endif

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
            if (cublas_handles[i][j] != nullptr) {
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
            }
            if (cublas_workspaces[i][j] != nullptr) {
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
            }
        }
    }
}


// cuda buffer

#if !defined(GGML_USE_HIP)
// Set once any weight is uploaded in a private repacked layout; until then no graph can need canonicalizing.
static std::atomic<bool> ggml_cuda_marlin_any_repacked{false};
static std::atomic<bool> ggml_cuda_humming_fp8_any_repacked{false};
#endif

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    bool owned = true; // false for buffers wrapping externally-managed memory (VBR VMM pool)
    std::string name;
#if !defined(GGML_USE_HIP)
    // Immutable weights stored in a backend-private layout, keyed by data pointer.
    std::unordered_set<const void *> humming_fp8_repacked;
    std::unordered_set<const void *> marlin_q4_a32_repacked;
    std::unordered_set<const void *> marlin_q8_g128_repacked;

    bool repacked(const void * data) const {
        return humming_fp8_repacked.count(data) != 0 || marlin_q4_a32_repacked.count(data) != 0 ||
            marlin_q8_g128_repacked.count(data) != 0;
    }
    void mark_repacked(std::unordered_set<const void *> & set, const void * data) {
        if (set.insert(data).second) {
#if !defined(GGML_USE_MUSA)
            ggml_cuda_bump_layout_epoch();
#endif
        }
    }
    void forget_repacked(const void * data) {
        const size_t n = humming_fp8_repacked.erase(data) +
            marlin_q4_a32_repacked.erase(data) +
            marlin_q8_g128_repacked.erase(data);
        if (n != 0) {
#if !defined(GGML_USE_MUSA)
            ggml_cuda_bump_layout_epoch();
#endif
        }
    }
    void clear_repacked() {
        const bool had_any = !humming_fp8_repacked.empty() ||
            !marlin_q4_a32_repacked.empty() || !marlin_q8_g128_repacked.empty();
        humming_fp8_repacked.clear();
        marlin_q4_a32_repacked.clear();
        marlin_q8_g128_repacked.clear();
        if (had_any) {
#if !defined(GGML_USE_MUSA)
            ggml_cuda_bump_layout_epoch();
#endif
        }
    }
#endif

    size_t vmm_size = 0; // nonzero for a VMM mapping (see ggml_cuda_compute_vmm_scope)

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr, bool owned = true) :
        device(device), dev_ptr(dev_ptr), owned(owned),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
#if !defined(GGML_USE_HIP)
        clear_repacked();
#endif
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
        if (vmm_size) {
            // The physical memory lives on while the MoE cache still maps it.
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaDeviceSynchronize());
            CU_CHECK(cuMemUnmap((CUdeviceptr)dev_ptr, vmm_size));
            CU_CHECK(cuMemAddressFree((CUdeviceptr)dev_ptr, vmm_size));
            return;
        }
#endif
        if (owned) {
            CUDA_CHECK(cudaFree(dev_ptr));
        }
    }
};

static bool ggml_cuda_land_uploads(int device, const void * ptr, size_t size);

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_bump_weight_epoch(buffer);
#endif
    ggml_cuda_land_uploads(ctx->device, ctx->dev_ptr, ggml_backend_buffer_get_size(buffer));
    if (ggml_moe_tier_enabled()) {
        ggml_moe_tier_forget(ctx->dev_ptr, ggml_backend_buffer_get_size(buffer));
    }
    delete ctx;
}

bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

#if !defined(GGML_USE_HIP)
bool ggml_cuda_humming_fp8_is_repacked(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_cuda(tensor->buffer)) {
        return false;
    }
    const auto * ctx = static_cast<const ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
    return ctx->humming_fp8_repacked.find(tensor->data) != ctx->humming_fp8_repacked.end();
}

bool ggml_cuda_marlin_q4_a32_is_repacked(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_cuda(tensor->buffer)) {
        return false;
    }
    const auto * ctx = static_cast<const ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
    return ctx->marlin_q4_a32_repacked.count(tensor->data) != 0;
}

bool ggml_cuda_marlin_q8_g128_is_repacked(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_cuda(tensor->buffer)) {
        return false;
    }
    const auto * ctx = static_cast<const ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
    return ctx->marlin_q8_g128_repacked.count(tensor->data) != 0;
}

static ggml_tensor * ggml_cuda_tensor_owner(ggml_tensor * tensor) {
    while (tensor->view_src != nullptr) {
        tensor = tensor->view_src;
    }
    return tensor;
}

static const ggml_tensor * ggml_cuda_tensor_owner(const ggml_tensor * tensor) {
    while (tensor->view_src != nullptr) {
        tensor = tensor->view_src;
    }
    return tensor;
}

// Humming stores immutable model weights in a backend-private layout. Restore
// the canonical layout before a legal partial or view mutation.
static void ggml_cuda_canonicalize_repacked(
        ggml_backend_cuda_buffer_context * ctx, ggml_tensor * tensor) {
    ggml_tensor * owner = ggml_cuda_tensor_owner(tensor);
    const size_t size = ggml_nbytes(owner);
    bool transitioned = false;

    if (ctx->humming_fp8_repacked.erase(owner->data) != 0) {
        transitioned = true;
        // Wait for any queued async weight copies or readers on non-blocking backend streams.
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> repacked(size);
        std::vector<uint8_t> canonical(size);
        CUDA_CHECK(cudaMemcpyAsync(
            repacked.data(), owner->data, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        ggml_cuda_humming_fp8_unrepack_host(
            repacked.data(), canonical.data(), owner->ne[1], owner->ne[0]);
        CUDA_CHECK(cudaMemcpyAsync(
            owner->data, canonical.data(), size, cudaMemcpyHostToDevice, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }

    if (ctx->marlin_q4_a32_repacked.erase(owner->data) != 0) {
        transitioned = true;
        void * canonical = nullptr;
        CUDA_CHECK(cudaMalloc(&canonical, size));
        ggml_cuda_marlin_q4_a32_unrepack(
            owner->data, canonical, owner->ne[1], owner->ne[0], cudaStreamPerThread);
        CUDA_CHECK(cudaMemcpyAsync(
            owner->data, canonical, size, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        CUDA_CHECK(cudaFree(canonical));
    }

    if (ctx->marlin_q8_g128_repacked.erase(owner->data) != 0) {
        transitioned = true;
        void * canonical = nullptr;
        CUDA_CHECK(cudaMalloc(&canonical, size));
        ggml_cuda_marlin_q8_g128_unrepack(
            owner->data, canonical, owner->ne[1], owner->ne[0], cudaStreamPerThread);
        CUDA_CHECK(cudaMemcpyAsync(
            owner->data, canonical, size, cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        CUDA_CHECK(cudaFree(canonical));
    }

    if (transitioned) {
#if !defined(GGML_USE_MUSA)
        ggml_cuda_bump_layout_epoch();
#endif
    }
}

// Whether the storage behind a tensor (or the tensor it views) holds a private
// Marlin layout; returns the matching canonical type or GGML_TYPE_COUNT.
static ggml_type ggml_cuda_marlin_repacked_type(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_cuda(tensor->buffer)) {
        return GGML_TYPE_COUNT;
    }
    const auto * ctx = static_cast<const ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
    const ggml_tensor * owner = ggml_cuda_tensor_owner(tensor);
    if (ctx->marlin_q4_a32_repacked.count(owner->data) != 0) {
        return GGML_TYPE_Q4_A32;
    }
    if (ctx->marlin_q8_g128_repacked.count(owner->data) != 0) {
        return GGML_TYPE_Q8_0_G128;
    }
    return GGML_TYPE_COUNT;
}

static bool ggml_cuda_marlin_owner_is_repacked(const ggml_tensor * tensor) {
    return ggml_cuda_marlin_repacked_type(tensor) != GGML_TYPE_COUNT;
}

// A Marlin-repacked weight is only readable by the Marlin executors. Any other
// consumer in this graph (a MUL_MAT contract they decline, a view, a copy, ...)
// would interpret the private bytes as canonical blocks, so restore the
// canonical layout once, before graph capture, and say so.
static void ggml_cuda_canonicalize_unserved_marlin_weights(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph) {
    if (!ggml_cuda_marlin_any_repacked.load(std::memory_order_relaxed)) {
        return;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    bool restored = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        // No-output prefill can include an empty output projection. It does
        // not read its weight; let the next nonempty consumer decide layout.
        if (ggml_is_empty(node)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src == nullptr || (src->type != GGML_TYPE_Q4_A32 && src->type != GGML_TYPE_Q8_0_G128)) {
                continue;
            }
            const ggml_type repacked = ggml_cuda_marlin_repacked_type(src);
            if (repacked == GGML_TYPE_COUNT) {
                continue;
            }
            ggml_tensor * owner = ggml_cuda_tensor_owner(src);
            const bool served = node->op == GGML_OP_MUL_MAT && s == 0 && src == owner && (
                repacked == GGML_TYPE_Q4_A32 ?
                    ggml_cuda_marlin_q4_a32_accepts_mul_mat(src, node->src[1], node->src[2], node, cc) :
                    ggml_cuda_marlin_q8_g128_accepts_mul_mat(src, node->src[1], node->src[2], node, cc));
            if (served) {
                continue;
            }
            GGML_LOG_WARN("%s: restoring canonical %s layout of '%s' for %s '%s' (src%d)\n",
                __func__, ggml_type_name(repacked), owner->name, ggml_op_name(node->op), node->name, s);
            auto * buf_ctx = static_cast<ggml_backend_cuda_buffer_context *>(src->buffer->context);
            ggml_cuda_set_device(buf_ctx->device);
            ggml_cuda_canonicalize_repacked(buf_ctx, owner);
            restored = true;
        }
    }
    if (restored) {
        ggml_cuda_set_device(cuda_ctx->device);
    }
}

static bool ggml_cuda_humming_fp8_owner_is_repacked(const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_cuda(tensor->buffer)) {
        return false;
    }
    const auto * ctx = static_cast<const ggml_backend_cuda_buffer_context *>(tensor->buffer->context);
    const ggml_tensor * owner = ggml_cuda_tensor_owner(tensor);
    return ctx->humming_fp8_repacked.count(owner->data) != 0;
}

// A Humming-repacked E4M3 weight is only readable by the Humming FP8 executors.
// Any other consumer in this graph (src[3] != nullptr static/channel/grouped/MXFP8,
// unfused MUL_MAT, unsupported shape, view, copy, ...) would abort or misread private
// bytes, so restore the canonical layout once before capture and execution.
static void ggml_cuda_canonicalize_unserved_humming_fp8_weights(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph) {
    if (!ggml_cuda_humming_fp8_any_repacked.load(std::memory_order_relaxed)) {
        return;
    }
    static const bool disable_fusion =
        getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION")) != 0;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool humming_enabled = ggml_cuda_humming_fp8_enabled();
    bool restored = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_empty(node)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src == nullptr || src->type != GGML_TYPE_F8_E4M3) {
                continue;
            }
            if (!ggml_cuda_humming_fp8_owner_is_repacked(src)) {
                continue;
            }
            ggml_tensor * owner = ggml_cuda_tensor_owner(src);
            bool served = false;
            if (humming_enabled && node->op == GGML_OP_MUL_MAT && s == 0 && src == owner &&
                    node->src[3] == nullptr && node->src[1] != nullptr &&
                    node->src[1]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                    src->ne[2] == 1 && src->ne[3] == 1 &&
                    node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
                    node->ne[2] == 1 && node->ne[3] == 1 &&
                    ggml_is_contiguous(src) && ggml_is_contiguous(node->src[1]) && ggml_is_contiguous(node) &&
                    node->src[1]->ne[0] == src->ne[0] &&
                    node->ne[0] == src->ne[1] && node->ne[1] == node->src[1]->ne[1]) {
                const int64_t k = src->ne[0];
                const int64_t n = src->ne[1];
                const int64_t m = node->src[1]->ne[1];
                if (node->src[2] != nullptr) {
                    const ggml_tensor * scale = node->src[2];
                    served = scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                        k % 128 == 0 && n % 128 == 0 &&
                        scale->ne[0] == n / 128 && scale->ne[1] == k / 128 &&
                        scale->ne[2] == 1 && scale->ne[3] == 1 &&
                        ggml_cuda_humming_fp8_block_supports_shape(n, k, m, cc);
                } else if (!disable_fusion && (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_cuda_humming_fp8_supports_shape(n, k, m, cc) &&
                        i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL) {
                    const ggml_op ops[2] = { GGML_OP_MUL_MAT, GGML_OP_MUL };
                    const int outs[1] = { i + 1 };
                    const ggml_tensor * mul = cgraph->nodes[i + 1];
                    const ggml_tensor * sc = (mul->src[0] == node) ? mul->src[1] : nullptr;
                    served = mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) &&
                        ggml_are_same_shape(mul, node) &&
                        sc != nullptr && sc->type == GGML_TYPE_BF16 && ggml_is_contiguous(sc) &&
                        sc->ne[0] == n && sc->ne[1] == 1 && sc->ne[2] == 1 && sc->ne[3] == 1 &&
                        ggml_can_fuse_subgraph(cgraph, i, 2, ops, outs, 1);
                    if (served) {
                        // If a downstream paired GLU consumes this scaled projection, Humming only
                        // supports paired SwiGLU where both weights are repacked E4M3 with BF16 scales.
                        for (int j = i + 2; j < cgraph->n_nodes && j <= i + 4; ++j) {
                            const ggml_tensor * gn = cgraph->nodes[j];
                            if (gn->op == GGML_OP_GLU && (gn->src[0] == mul || gn->src[1] == mul)) {
                                if (ggml_get_glu_op(gn) != GGML_GLU_OP_SWIGLU) {
                                    served = false;
                                } else {
                                    const ggml_tensor * peer = (gn->src[0] == mul) ? gn->src[1] : gn->src[0];
                                    const ggml_tensor * peer_mm = (peer && peer->op == GGML_OP_MUL) ? peer->src[0] : nullptr;
                                    const ggml_tensor * peer_sc = (peer && peer->op == GGML_OP_MUL) ? peer->src[1] : nullptr;
                                    if (!peer_mm || peer_mm->op != GGML_OP_MUL_MAT || !peer_mm->src[0] ||
                                            peer_mm->src[0]->type != GGML_TYPE_F8_E4M3 ||
                                            !ggml_cuda_humming_fp8_owner_is_repacked(peer_mm->src[0]) ||
                                            !ggml_are_same_shape(peer_mm->src[0], src) ||
                                            !ggml_are_same_stride(peer_mm->src[0], src) ||
                                            !peer_sc || peer_sc->type != GGML_TYPE_BF16) {
                                        served = false;
                                    }
                                }
                                break;
                            }
                        }
                    }
                }
            }
            if (served) {
                continue;
            }
            GGML_LOG_WARN("%s: restoring canonical F8_E4M3 layout of '%s' for %s '%s' (src%d)\n",
                __func__, owner->name, ggml_op_name(node->op), node->name, s);
            auto * buf_ctx = static_cast<ggml_backend_cuda_buffer_context *>(src->buffer->context);
            ggml_cuda_set_device(buf_ctx->device);
            ggml_cuda_canonicalize_repacked(buf_ctx, owner);
            restored = true;
        }
    }
    if (restored) {
        ggml_cuda_set_device(cuda_ctx->device);
    }
}
#else
bool ggml_cuda_marlin_q8_g128_is_repacked(const ggml_tensor *) {
    return false;
}
#endif

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
#if !defined(GGML_USE_HIP)
        ggml_cuda_set_device(ctx->device);
        ggml_cuda_canonicalize_repacked(ctx, tensor);
#endif
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_bump_weight_epoch(buffer);
#endif

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_land_uploads(ctx->device, (char *) tensor->data + offset, size);
#if !defined(GGML_USE_HIP)
    ggml_tensor * owner = ggml_cuda_tensor_owner(tensor);
    if (tensor == owner && offset == 0 && size == ggml_nbytes(owner)) {
        ctx->forget_repacked(owner->data);
    } else {
        ggml_cuda_canonicalize_repacked(ctx, tensor);
    }
#endif
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// Small host->device uploads (graph inputs: tokens, positions, masks, state
// copies) are staged through a per-thread pinned ring and issued without a
// synchronize; graph compute waits once on the thread's upload stream.  At
// decode this replaces ~13 synchronizing copies per token with one event.
// The copies are deferred and land together: one kernel reads the ring in
// place and scatters every pending chunk (a tensor split mirrors each of a
// decode's ~45 inputs to every device, one copy call apiece otherwise).
namespace {
struct ggml_cuda_upload_chunk {
    char *   dst;
    uint32_t src; // ring offset
    uint32_t size;
};
struct ggml_cuda_upload_ring {
    static constexpr size_t size       = size_t(8) << 20;
    static constexpr size_t max_upload = size_t(1) << 20;
    static constexpr size_t chunk      = 4096; // one 256-thread block, 16 B per thread
    static constexpr size_t max_chunks = 2048;
    char *      host     = nullptr;
    char *      dev_host = nullptr; // the ring as kernels see it; null = copy each upload
    size_t      offset   = 0;
    bool        disabled = false;
    cudaEvent_t event    = nullptr;
    uint64_t    n_uploads = 0;
    std::vector<ggml_cuda_upload_chunk> pending; // its table lands after the data: ring space is reserved for it
    std::vector<std::pair<cudaStream_t, uint64_t>> waited; // stream -> n_uploads it is ordered after
};
// One ring per (thread, device): cudaStreamPerThread and the event belong to the current device's
// context, and a shared host ring would let a wrap-around sync on one device race pending copies
// issued from another.
thread_local ggml_cuda_upload_ring ggml_cuda_uploads[GGML_CUDA_MAX_DEVICES];
}

static __global__ void k_upload_scatter(const char * __restrict__ ring, const ggml_cuda_upload_chunk * __restrict__ chunks) {
    const ggml_cuda_upload_chunk c = chunks[blockIdx.x];
    const uint32_t i = threadIdx.x * 16;
    if (i >= c.size) {
        return;
    }
    const char * __restrict__ src = ring + c.src + i; // 16 B aligned
    char * __restrict__ dst = c.dst + i;
    if (i + 16 <= c.size && ((uintptr_t) dst & 15) == 0) {
        *(uint4 *) dst = *(const uint4 *) src;
        return;
    }
    for (uint32_t k = 0; k < 16 && i + k < c.size; k++) {
        dst[k] = src[k];
    }
}

static bool ggml_cuda_upload_coalesce() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_UPLOAD_COALESCE");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// Issue the current device's deferred uploads on cudaStreamPerThread.
static void ggml_cuda_flush_uploads(ggml_cuda_upload_ring & ring) {
    if (ring.pending.empty()) {
        return;
    }
    const size_t bytes = ring.pending.size() * sizeof(ggml_cuda_upload_chunk);
    memcpy(ring.host + ring.offset, ring.pending.data(), bytes);
    k_upload_scatter<<<(unsigned) ring.pending.size(), (unsigned) (ring.chunk / 16), 0, cudaStreamPerThread>>>(
        ring.dev_host, (const ggml_cuda_upload_chunk *) (ring.dev_host + ring.offset));
    CUDA_CHECK(cudaGetLastError());
    ring.offset += GGML_PAD(bytes, 16);
    ring.pending.clear();
}

// Issue this thread's deferred uploads to a device before an op touches [ptr, ptr + size) there.
// Returns whether it did: the device is then current, its cudaStreamPerThread ordered after them.
static bool ggml_cuda_land_uploads(int device, const void * ptr, size_t size) {
    auto & ring = ggml_cuda_uploads[ggml_cuda_get_physical_device(device)];
    const char * p = (const char *) ptr;
    for (const auto & c : ring.pending) {
        if (c.dst < p + size && p < c.dst + c.size) {
            ggml_cuda_set_device(device);
            ggml_cuda_flush_uploads(ring);
            return true;
        }
    }
    return false;
}

// defer: only graph inputs (compute buffers), which a compute on this thread lands before reading;
// a deferred weight upload from a loader thread could otherwise never land.
static bool ggml_cuda_upload_async(void * dst, const void * data, size_t size, bool defer) {
    auto & ring = ggml_cuda_uploads[ggml_cuda_get_device()];
    if (ring.disabled || size > ring.max_upload) {
        return false;
    }
    if (ring.host == nullptr) {
        if (cudaHostAlloc(&ring.host, ring.size, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess) {
            (void) cudaGetLastError();
            ring.host = nullptr;
            ring.disabled = true;
            return false;
        }
        if (ggml_cuda_upload_coalesce() && cudaHostGetDevicePointer((void **) &ring.dev_host, ring.host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            ring.dev_host = nullptr;
        }
    }
    const size_t n_chunks = defer && ring.dev_host != nullptr ? (size + ring.chunk - 1) / ring.chunk : 0;
    if (ring.pending.size() + n_chunks > ring.max_chunks) {
        ggml_cuda_flush_uploads(ring);
    }
    if (ring.offset + GGML_PAD(size, 16) + (ring.pending.size() + n_chunks) * sizeof(ggml_cuda_upload_chunk) > ring.size) {
        ggml_cuda_flush_uploads(ring);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        ring.offset = 0;
    }
    memcpy(ring.host + ring.offset, data, size);
    if (n_chunks > 0) {
        for (size_t i = 0; i < size; i += ring.chunk) {
            ring.pending.push_back({ (char *) dst + i, uint32_t(ring.offset + i), uint32_t(std::min(ring.chunk, size - i)) });
        }
    } else {
        CUDA_CHECK(cudaMemcpyAsync(dst, ring.host + ring.offset, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    }
    ring.offset += GGML_PAD(size, 16);
    ring.n_uploads++;
    return true;
}

// Order a compute stream after every upload this thread has issued.
static void ggml_cuda_wait_uploads(cudaStream_t stream) {
    auto & ring = ggml_cuda_uploads[ggml_cuda_get_device()];
    if (ring.host == nullptr) {
        return;
    }
    ggml_cuda_flush_uploads(ring);
    // a wait captured into a graph does not order the live stream: never consult or record it
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    auto waited = capture == cudaStreamCaptureStatusNone ?
        std::find_if(ring.waited.begin(), ring.waited.end(), [&](const auto & w) { return w.first == stream; }) : ring.waited.end();
    if (waited != ring.waited.end() && waited->second == ring.n_uploads) {
        return;
    }
    if (ring.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ring.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(ring.event, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamWaitEvent(stream, ring.event, 0));
    if (capture != cudaStreamCaptureStatusNone) {
        return;
    }
    if (waited != ring.waited.end()) {
        waited->second = ring.n_uploads;
    } else {
        ring.waited.emplace_back(stream, ring.n_uploads);
    }
}

// Order a backend's stream after this thread's deferred uploads to [ptr, ptr + size).
static void ggml_cuda_land_uploads(ggml_backend_cuda_context * cuda_ctx, const void * ptr, size_t size) {
    if (ggml_cuda_land_uploads(cuda_ctx->device, ptr, size)) {
        ggml_cuda_wait_uploads(cuda_ctx->stream());
    }
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_bump_weight_epoch(buffer);
#endif

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_land_uploads(ctx->device, (char *) tensor->data + offset, size);
#if !defined(GGML_USE_HIP)
    ggml_tensor * owner = ggml_cuda_tensor_owner(tensor);
    const bool full_owner = tensor == owner && offset == 0 && size == ggml_nbytes(owner);
    if (full_owner) {
        ctx->forget_repacked(owner->data);
    } else {
        ggml_cuda_canonicalize_repacked(ctx, tensor);
    }
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    const bool full_tensor = offset == 0 && size == ggml_nbytes(tensor);
    if (ggml_cuda_humming_fp8_enabled() && full_tensor && tensor->type == GGML_TYPE_F8_E4M3 &&
        (tensor->flags & GGML_TENSOR_FLAG_BLOCK_FP8) != 0 &&
        tensor->view_src == nullptr && ggml_is_contiguous(tensor) &&
        ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
        ggml_cuda_humming_fp8_block_supports_shape(tensor->ne[1], tensor->ne[0], 1, cc)) {
        std::vector<uint8_t> repacked(size);
        ggml_cuda_humming_fp8_repack_host(data, repacked.data(), tensor->ne[1], tensor->ne[0]);
        CUDA_CHECK(cudaMemcpyAsync(tensor->data, repacked.data(), size, cudaMemcpyHostToDevice, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        ctx->mark_repacked(ctx->humming_fp8_repacked, tensor->data);
        ggml_cuda_humming_fp8_any_repacked.store(true, std::memory_order_relaxed);
        return;
    }
    if (ggml_cuda_marlin_q4_a32_enabled() && full_tensor && tensor->type == GGML_TYPE_Q4_A32 &&
        tensor->view_src == nullptr && ggml_is_contiguous(tensor) &&
        ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
        ggml_cuda_marlin_q4_a32_supports_shape(tensor->ne[1], tensor->ne[0], 1, cc)) {
        ggml_cuda_marlin_q4_a32_repack_upload(
            data, tensor->data, tensor->ne[1], tensor->ne[0],
            int(ggml_cuda_info().devices[ctx->device].smpbo),
            ggml_cuda_info().devices[ctx->device].nsm, cudaStreamPerThread);
        ctx->mark_repacked(ctx->marlin_q4_a32_repacked, tensor->data);
        ggml_cuda_marlin_any_repacked.store(true, std::memory_order_relaxed);
        return;
    }
    if (ggml_cuda_marlin_q8_g128_enabled() && full_tensor && tensor->type == GGML_TYPE_Q8_0_G128 &&
        tensor->view_src == nullptr && ggml_is_contiguous(tensor) &&
        ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
        ggml_cuda_marlin_q8_g128_supports_shape(tensor->ne[1], tensor->ne[0], 1, cc)) {
        ggml_cuda_marlin_q8_g128_repack_upload(
            data, tensor->data, tensor->ne[1], tensor->ne[0],
            int(ggml_cuda_info().devices[ctx->device].smpbo),
            ggml_cuda_info().devices[ctx->device].nsm, cudaStreamPerThread);
        ctx->mark_repacked(ctx->marlin_q8_g128_repacked, tensor->data);
        ggml_cuda_marlin_any_repacked.store(true, std::memory_order_relaxed);
        return;
    }
#endif
    if (ggml_cuda_upload_async((char *) tensor->data + offset, data, size,
            ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE)) {
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_land_uploads(ctx->device, (const char *) tensor->data + offset, size);
#if !defined(GGML_USE_HIP)
    const ggml_tensor * owner = ggml_cuda_tensor_owner(tensor);
    if (owner != tensor &&
        ctx->repacked(owner->data)) {
        ggml_cuda_canonicalize_repacked(ctx, const_cast<ggml_tensor *>(tensor));
    }
    if (ctx->humming_fp8_repacked.find(tensor->data) != ctx->humming_fp8_repacked.end()) {
        const size_t tensor_size = ggml_nbytes(tensor);
        std::vector<uint8_t> repacked(tensor_size);
        std::vector<uint8_t> canonical(tensor_size);
        CUDA_CHECK(cudaMemcpyAsync(repacked.data(), tensor->data, tensor_size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        ggml_cuda_humming_fp8_unrepack_host(repacked.data(), canonical.data(), tensor->ne[1], tensor->ne[0]);
        memcpy(data, canonical.data() + offset, size);
        return;
    }
    if (ctx->repacked(tensor->data)) {
        const size_t tensor_size = ggml_nbytes(tensor);
        void * canonical_device = nullptr;
        CUDA_CHECK(cudaMalloc(&canonical_device, tensor_size));
        (ctx->marlin_q4_a32_repacked.count(tensor->data) != 0 ?
            ggml_cuda_marlin_q4_a32_unrepack : ggml_cuda_marlin_q8_g128_unrepack)(
            tensor->data, canonical_device, tensor->ne[1], tensor->ne[0], cudaStreamPerThread);
        CUDA_CHECK(cudaMemcpyAsync(
            data, static_cast<const char *>(canonical_device) + offset, size,
            cudaMemcpyDeviceToHost, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        CUDA_CHECK(cudaFree(canonical_device));
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_bump_weight_epoch(buffer);
#endif

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_land_uploads(ctx->device, (char *) tensor->data + offset, n_copies * std::max(size, stride_tensor));
#if !defined(GGML_USE_HIP)
    ggml_cuda_canonicalize_repacked(ctx, tensor);
#endif
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_land_uploads(ctx->device, (const char *) tensor->data + offset, n_copies * std::max(size, stride_tensor));
#if !defined(GGML_USE_HIP)
    const ggml_tensor * owner = ggml_cuda_tensor_owner(tensor);
    if (owner != tensor &&
        ctx->repacked(owner->data)) {
        ggml_cuda_canonicalize_repacked(ctx, const_cast<ggml_tensor *>(tensor));
    }
    if (ctx->repacked(tensor->data)) {
        const size_t tensor_size = ggml_nbytes(tensor);
        std::vector<uint8_t> canonical(tensor_size);
        ggml_backend_cuda_buffer_get_tensor(buffer, tensor, canonical.data(), 0, tensor_size);
        for (size_t i = 0; i < n_copies; ++i) {
            memcpy(static_cast<char *>(data) + i * stride_data,
                   canonical.data() + offset + i * stride_tensor, size);
        }
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // the copy runs on whichever device ends up current: complete deferred uploads to either side
        if (ggml_cuda_land_uploads(src_ctx->device, src->data, ggml_nbytes(src))) {
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
        if (ggml_cuda_land_uploads(dst_ctx->device, dst->data, ggml_nbytes(dst))) {
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
#if !defined(GGML_USE_HIP)
        const ggml_tensor * src_owner = ggml_cuda_tensor_owner(src);
        ggml_tensor * dst_owner = ggml_cuda_tensor_owner(dst);
        if (src_owner != src &&
            src_ctx->repacked(src_owner->data)) {
            ggml_cuda_set_device(src_ctx->device);
            ggml_cuda_canonicalize_repacked(src_ctx, const_cast<ggml_tensor *>(src));
        }
        if (dst_owner != dst || !ggml_are_same_shape(src, dst)) {
            ggml_cuda_set_device(dst_ctx->device);
            ggml_cuda_canonicalize_repacked(dst_ctx, dst);
        }
        const bool src_repacked = src_ctx->humming_fp8_repacked.find(src->data) != src_ctx->humming_fp8_repacked.end();
        const bool src_marlin_q4_repacked = src_ctx->marlin_q4_a32_repacked.count(src->data) != 0;
        const bool src_marlin_q8_repacked = src_ctx->marlin_q8_g128_repacked.count(src->data) != 0;
        const int dst_cc = ggml_cuda_info().devices[dst_ctx->device].cc;
        if (src_marlin_q4_repacked &&
            !ggml_cuda_marlin_q4_a32_supports_shape(dst->ne[1], dst->ne[0], 1, dst_cc)) {
            return false;
        }
        if (src_marlin_q8_repacked &&
            !ggml_cuda_marlin_q8_g128_supports_shape(dst->ne[1], dst->ne[0], 1, dst_cc)) {
            return false;
        }
        if ((src_repacked || src_marlin_q4_repacked || src_marlin_q8_repacked) &&
            (dst_owner != dst || src->type != dst->type || !ggml_are_same_shape(src, dst))) {
            return false;
        }
        dst_ctx->forget_repacked(dst->data);
#endif
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        ggml_cuda_bump_weight_epoch(dst->buffer);
#endif
#if !defined(GGML_USE_HIP)
        if (src_repacked) {
            dst_ctx->mark_repacked(dst_ctx->humming_fp8_repacked, dst->data);
            ggml_cuda_humming_fp8_any_repacked.store(true, std::memory_order_relaxed);
        }
        if (src_marlin_q4_repacked) {
            dst_ctx->mark_repacked(dst_ctx->marlin_q4_a32_repacked, dst->data);
        }
        if (src_marlin_q8_repacked) {
            dst_ctx->mark_repacked(dst_ctx->marlin_q8_g128_repacked, dst->data);
        }
#endif
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_bump_weight_epoch(buffer);
#endif

#if !defined(GGML_USE_HIP)
    ctx->clear_repacked();
#endif
    ggml_cuda_set_device(ctx->device);
    ggml_cuda_land_uploads(ctx->device, ctx->dev_ptr, buffer->size);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
static thread_local int g_compute_vmm_depth = 0;

void ggml_cuda_compute_vmm_scope(bool enter) {
    g_compute_vmm_depth += enter ? 1 : -1;
}

static void * ggml_cuda_vmm_malloc(int device, size_t * size) {
    const int physical = ggml_cuda_get_physical_device(device);
    const size_t granularity = ggml_cuda_info().devices[device].vmm_granularity;
    const size_t mapped = granularity * ((*size + granularity - 1) / granularity);

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = physical;
    CUdeviceptr addr = 0;
    if (cuMemAddressReserve(&addr, mapped, 0, 0, 0) != CUDA_SUCCESS) {
        return nullptr;
    }
    size_t done = 0;
    while (done < mapped) {
        const size_t chunk = std::min(ggml_cuda_compute_vmm_chunk, mapped - done);
        CUmemGenericAllocationHandle handle;
        if (cuMemCreate(&handle, chunk, &prop, 0) != CUDA_SUCCESS) {
            break;
        }
        const bool chunk_ok = cuMemMap(addr + done, chunk, 0, handle, 0) == CUDA_SUCCESS;
        cuMemRelease(handle);
        if (!chunk_ok) {
            break;
        }
        done += chunk;
    }
    if (done == mapped) {
        // peers copy graph inputs and outputs across split boundaries
        const std::vector<CUmemAccessDesc> access_descs = ggml_cuda_vmm_access_descs(physical);
        if (cuMemSetAccess(addr, mapped, access_descs.data(), access_descs.size()) == CUDA_SUCCESS) {
            *size = mapped;
            return (void *)addr;
        }
    }
    if (done) {
        cuMemUnmap(addr, done);
    }
    cuMemAddressFree(addr, mapped);
    return nullptr;
}
#else
void ggml_cuda_compute_vmm_scope(bool enter) {
    GGML_UNUSED(enter);
}
#endif

size_t ggml_cuda_compute_vmm_size(ggml_backend_buffer_t buffer) {
    if (!ggml_backend_buft_is_cuda(buffer->buft)) {
        return 0;
    }
    return ((ggml_backend_cuda_buffer_context *)buffer->context)->vmm_size;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP)
    if (g_compute_vmm_depth > 0 && ggml_cuda_info().devices[buft_ctx->device].vmm) {
        size_t mapped = size;
        if (void * vmm_ptr = ggml_cuda_vmm_malloc(buft_ctx->device, &mapped)) {
            ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, vmm_ptr);
            ctx->vmm_size = mapped;
            return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
        }
    }
#endif

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc_trim(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *) buft->context;

    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(buft_ctx->device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// Dynamic VBR (S2): wrap externally-managed device memory (a VMM VA range) as a first-class CUDA
// buffer. Uses the standard interface + buft so ggml_backend_buffer_is_cuda / buft_is_cuda checks
// hold; the non-owning context means freeing the buffer never cudaFree's the VA.
ggml_backend_buffer_t ggml_backend_cuda_buffer_from_ptr(int device, void * ptr, size_t size) {
    ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(device);
    if (buft == nullptr || ptr == nullptr) {
        return nullptr;
    }
    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(device, ptr, /*owned=*/false);
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;
    // latency path for small F32 tensors (decode activations), any rank count, graph-capturable
    ggml_cuda_ar_oneshot *      oneshot = nullptr;

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
        ggml_cuda_ar_oneshot_free(oneshot);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    // the host-bounce pipeline runs on its own streams/events and synchronizes on the host:
    // not recordable into a step graph, so decline while the caller is capturing
    for (ggml_backend_t backend : comm_ctx->backends) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cuda_ctx->stream(), &st) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (st != cudaStreamCaptureStatusNone) {
            return false;
        }
    }
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }
    // Reduce activations through pinned host memory in one shot: small decode messages are latency-bound
    // (single-block kernel), prompt-chunk messages up to the window go through a copy-engine publish and a
    // multi-block reduce-scatter, which beats a host-staged NCCL ring on boxes without PCIe P2P and sums in
    // F32 where NCCL rounds large tensors to BF16. GGML_CUDA_ALLREDUCE_ONESHOT=0 disables; the value sets
    // the byte limit, default 32 MiB (pinned memory: 5 slots x limit per rank), which keeps 2048-token
    // prompt ubatches of a 2560-wide model on this path (-ub 2048 is the fastest prefill setting).
    // An explicit backend selection takes precedence over the automatic fast path.
    if (env == nullptr) {
        const char * env_os = getenv("GGML_CUDA_ALLREDUCE_ONESHOT");
        const size_t limit = env_os == nullptr ? (size_t) 32 * 1024 * 1024 : (size_t) atoll(env_os);
        if (limit > 0 && n_backends >= 2) {
            ret->oneshot = ggml_cuda_ar_oneshot_init(ret->dev_ids.data(), n_backends, limit);
        }
    }

    return ret;
}

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// ---------------------------------------------------------------------------
// Whole-step capture for the meta backend (tensor parallelism). The meta backend drives
// one stream capture per device around a complete graph compute — every subgraph launch and
// the all-reduces between them — and replays it with a single cudaGraphLaunch per device.
// ---------------------------------------------------------------------------
struct ggml_cuda_step_graph {
    cudaGraph_t     graph        = nullptr;
    cudaGraphExec_t instance     = nullptr;
    uint64_t        weight_epoch = 0;
};

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph, int device, int64_t * n_tokens);
static bool ggml_cuda_mmvf_layout_supported(
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
    const ggml_tensor * dst, const ggml_tensor * gate);

// On legacy non-VMM CUDA/HIP pools, temporary pool scratch recorded by Humming/Marlin or
// expert-windowed kernels can be freed under later OOM pressure without invalidating a captured
// executable. Decline graph capture before recording starts when a non-VMM pool evaluates such a graph.
static bool ggml_cuda_graph_has_legacy_pool_humming(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph) {
    if (cuda_ctx->pool().is_vmm()) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        // On legacy non-VMM pools, expert-parallel windowed MUL_MAT_ID (both generic ID-remap
        // and routed EXL3 MoE staging) allocates temporary pool scratch that can be evicted
        // under later OOM before graph replay.
        if (node->op == GGML_OP_MUL_MAT_ID && ggml_mmid_window_n_local(node) != 0) {
            return true;
        }
    }
#if !defined(GGML_USE_HIP)
    const auto & dev_info = ggml_cuda_info().devices[cuda_ctx->device];
    const int cc = dev_info.cc;
    const int warp_size = dev_info.warp_size;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        const ggml_tensor * x = node->src[1];
        if (!w) {
            continue;
        }
        if (w->type == GGML_TYPE_Q4_A32 || w->type == GGML_TYPE_Q8_0_G128 || w->type == GGML_TYPE_F8_E4M3 ||
                (node->op == GGML_OP_MUL_MAT_ID && w->type == GGML_TYPE_NVFP4)) {
            return true;
        }
        ggml_backend_buffer_t buf = w->view_src ? w->view_src->buffer : w->buffer;
        if (buf && ggml_backend_buft_is_cuda(buf->buft)) {
            auto * buf_ctx = static_cast<ggml_backend_cuda_buffer_context *>(buf->context);
            if (buf_ctx && buf_ctx->repacked(w->data)) {
                return true;
            }
        }
        // On legacy non-VMM pools, cuBLAS BF16/F32 conversion and grouped BF16 cuBLAS allocate
        // temporary pool scratch that can be evicted under later OOM before graph replay.
        if (node->op == GGML_OP_MUL_MAT && w->type == GGML_TYPE_BF16 && x && x->type == GGML_TYPE_F32 &&
                node->type == GGML_TYPE_F32) {
            const int64_t ne00 = w->ne[0], ne01 = w->ne[1], ne02 = w->ne[2], ne03 = w->ne[3];
            const int64_t ne11 = x->ne[1], ne12 = x->ne[2], ne13 = x->ne[3];
            const enum ggml_prec prec = ggml_prec(node->op_params[0]);
            const bool blackwell_mma =
#if !defined(GGML_USE_MUSA)
                cc == GGML_CUDA_CC_BLACKWELL && w->op == GGML_OP_NONE && prec != GGML_PREC_F32 &&
                ne11 >= 2 && ne11 <= 16 && ne01 >= 256 && ne01 < 32768 && (ne00 % 64) == 0 && ne00 >= 256 &&
                ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
                ((uintptr_t) w->data & 15) == 0 && ((uintptr_t) x->data & 15) == 0 &&
                ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(node);
#else
                false;
#endif
            const bool early_cublas = prec != GGML_PREC_F32 && GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc) &&
                ((ne01 >= 32768 && ne11 <= 4) ||
                 (cc == GGML_CUDA_CC_BLACKWELL && ne11 >= 4 && ne11 <= 16 &&
                  ne01 >= 1024 && ne00 >= 1024 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1));
            const bool uses_mmvf = !early_cublas &&
                ggml_cuda_mmvf_layout_supported(w, x, nullptr, node, nullptr) &&
                ggml_cuda_should_use_mmvf(w->type, cc, warp_size, w->ne, w->nb, ne11);
            const bool mmf_base_aligned =
                ggml_cuda_ptr_aligned_plan(w, 4) &&
                ggml_cuda_ptr_aligned_plan(x, 8) &&
                (x->ne[1] == 1 || (x->nb[1] & 7) == 0) &&
                (x->ne[2] == 1 || (x->nb[2] & 7) == 0) &&
                (x->ne[3] == 1 || (x->nb[3] & 7) == 0);
            const bool uses_mmf = !early_cublas && !uses_mmvf &&
                mmf_base_aligned &&
                ggml_cuda_should_use_mmf(w->type, cc, warp_size, w->ne, w->nb, ne11, false);
            if (!blackwell_mma && !uses_mmvf && !uses_mmf) {
                return true;
            }
        }
    }
#else
    GGML_UNUSED(cgraph);
#endif
    return false;
}

// Provision Humming/Marlin lock buffers across all streams outside capture, and return true only
// when a repacked F8_E4M3 channelwise-scale node still requires cold GPU scale-reorder caching
// before single-rank or multi-rank capture.
static bool ggml_cuda_graph_needs_humming_init(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool disable_fusion =
        getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION")) != 0;
    const bool epoch_stale =
        cuda_ctx->cached_weight_epoch != ggml_cuda_weight_buffer_epoch().load(std::memory_order_relaxed);
    size_t max_req_locks = 0;
    bool needs_scale_cache = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        const ggml_tensor * x = node->src[1];
        if (!w || !x) {
            continue;
        }
        bool is_repacked = false;
        ggml_backend_buffer_t buf = w->view_src ? w->view_src->buffer : w->buffer;
        if (buf && ggml_backend_buft_is_cuda(buf->buft)) {
            auto * buf_ctx = static_cast<ggml_backend_cuda_buffer_context *>(buf->context);
            if (buf_ctx && buf_ctx->repacked(w->data)) {
                is_repacked = true;
            }
        }
        // Only repacked weights enter Humming/Marlin kernels; canonical Q4_A32/Q8_0_G128/F8_E4M3 do not touch locks.
        if (!is_repacked) {
            continue;
        }
        const size_t n = (size_t) w->ne[1];
        const size_t m = (size_t) x->ne[1];
        size_t req_locks = 0;
        if (w->type == GGML_TYPE_F8_E4M3) {
            const size_t block_m = m <= 16 ? 16 : 128;
            req_locks = ((m + block_m - 1) / block_m) * ((n + 63) / 64);
        } else {
            const bool pair_launch = !disable_fusion && m <= 8 && i + 2 < cgraph->n_nodes &&
                cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
                cgraph->nodes[i + 1]->src[0] && cgraph->nodes[i + 1]->src[0]->type == w->type &&
                cgraph->nodes[i + 1]->src[0]->ne[1] == w->ne[1] &&
                cgraph->nodes[i + 2]->op == GGML_OP_GLU;
            req_locks = ((m + 15) / 16) * (((pair_launch ? 2 : 1) * n + 63) / 64);
        }
        if (req_locks > max_req_locks) {
            max_req_locks = req_locks;
        }
        if (!disable_fusion && node->op == GGML_OP_MUL_MAT && w->type == GGML_TYPE_F8_E4M3 &&
                node->src[2] == nullptr && node->src[3] == nullptr &&
                (node->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                x->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                w->ne[2] == 1 && w->ne[3] == 1 && x->ne[2] == 1 && x->ne[3] == 1 &&
                i + 1 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_MUL) {
            const ggml_tensor * mul = cgraph->nodes[i + 1];
            const ggml_tensor * sc = (mul->src[0] == node) ? mul->src[1]
                                   : (mul->src[1] == node) ? mul->src[0] : nullptr;
            if (sc && sc->type == GGML_TYPE_BF16 && ggml_is_contiguous(sc) &&
                    sc->ne[0] == w->ne[1] && sc->ne[1] == 1 && sc->ne[2] == 1 && sc->ne[3] == 1 &&
                    ggml_cuda_tensor_is_immutable_weights(sc) &&
                    (epoch_stale || cuda_ctx->humming_fp8_cache.count(w->data) == 0)) {
                needs_scale_cache = true;
            }
        }
    }
    // A cold scale cache already rules out graph capture for this step; skip
    // optional multi-stream lock pre-provisioning so eager execution keeps VRAM.
    if (needs_scale_cache) {
        return true;
    }
    if (max_req_locks > 0) {
        static const int n_prov_streams = [] {
            const char * env = getenv("GGML_CUDA_GRAPH_OPT");
            return (env != nullptr && std::atoi(env) == 1) ? GGML_CUDA_MAX_STREAMS : 1;
        }();
        // Stage optional lock allocations first and roll them all back on OOM so a capture veto
        // never retains partial sibling-stream VRAM that an eager fallback might need.
        int32_t * staged[GGML_CUDA_MAX_STREAMS] = {};
        bool grew_any = false;
        ggml_cuda_set_device(cuda_ctx->device);
        for (int s = 0; s < n_prov_streams; ++s) {
            if (cuda_ctx->humming_fp8_locks[s].count < max_req_locks) {
                const cudaError_t alloc_err = cudaMalloc(&staged[s], max_req_locks * sizeof(int32_t));
                if (alloc_err != cudaSuccess) {
                    for (int k = 0; k < s; ++k) {
                        if (staged[k] != nullptr) {
                            CUDA_CHECK(cudaFree(staged[k]));
                        }
                    }
                    if (alloc_err != cudaErrorMemoryAllocation) {
                        CUDA_CHECK(alloc_err);
                    }
                    (void) cudaGetLastError();
                    return true; // decline optional graph capture cleanly under VRAM pressure
                }
                grew_any = true;
            }
        }
        if (grew_any) {
            cudaStream_t init_stream = cuda_ctx->stream();
            for (int s = 0; s < n_prov_streams; ++s) {
                if (staged[s] != nullptr) {
                    auto & ls = cuda_ctx->humming_fp8_locks[s];
                    CUDA_CHECK(cudaMemsetAsync(staged[s], 0, max_req_locks * sizeof(int32_t), init_stream));
                    if (ls.ptr != nullptr) {
                        ls.retired.push_back(ls.ptr);
                    }
                    ls.ptr   = staged[s];
                    ls.count = max_req_locks;
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(init_stream));
        }
    }
    return needs_scale_cache;
#else
    GGML_UNUSED_VARS(cuda_ctx, cgraph);
    return false;
#endif
}

// Prefill-width splits are compute bound, so replay saves little, while each executable pins VRAM
// per split. Graphs are kept for decode, verify and draft widths, and for pipelined prefill.
static constexpr int64_t ggml_cuda_graph_max_tokens = 128;

static bool ggml_backend_cuda_step_capturable(ggml_backend_t backend, ggml_cgraph * cgraph) {
#ifdef USE_CUDA_GRAPH
    static const bool disabled = getenv("GGML_CUDA_DISABLE_GRAPHS") != nullptr || getenv("GGML_CUDA_DISABLE_STEP_GRAPHS") != nullptr;
    if (disabled) {
        return false;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    if (ggml_cuda_graph_has_legacy_pool_humming(cuda_ctx, cgraph)) {
        return false;
    }
    int64_t n_tokens = 0;
    if (!ggml_cuda_graph_check_compability(cgraph, cuda_ctx->device, &n_tokens) || n_tokens > ggml_cuda_graph_max_tokens) {
        return false;
    }
    return !ggml_cuda_graph_needs_humming_init(cuda_ctx, cgraph);
#else
    GGML_UNUSED(backend); GGML_UNUSED(cgraph);
    return false;
#endif
}

static uint64_t ggml_backend_cuda_step_epoch(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    // buffers a replay could reference that move without a graph change
    uint64_t e = (uint64_t) cuda_ctx->fattn_scratch.epoch;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    e ^= ggml_cuda_weight_buffer_epoch().load(std::memory_order_relaxed) * 0x9e3779b97f4a7c15ULL;
#endif
    return e;
}

static void ggml_backend_cuda_step_wait_uploads(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_wait_uploads(cuda_ctx->stream());
}

static bool ggml_backend_cuda_step_capture_begin(ggml_backend_t backend) {
#ifdef USE_CUDA_GRAPH
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(!cuda_ctx->external_capture);
    ggml_cuda_set_device(cuda_ctx->device);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!cuda_ctx->external_capture) {
        const uint64_t cur_epoch = ggml_cuda_weight_buffer_epoch().load(std::memory_order_relaxed);
        if (cuda_ctx->cached_weight_epoch != cur_epoch) {
            cuda_ctx->clear_weight_caches();
            cuda_ctx->cached_weight_epoch = cur_epoch;
        }
    }
#endif
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
    }
    const cudaError_t err = cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
        return false;
    }
    cuda_ctx->external_capture = true;
    return true;
#else
    GGML_UNUSED(backend);
    return false;
#endif
}

static void * ggml_backend_cuda_step_capture_end(ggml_backend_t backend) {
#ifdef USE_CUDA_GRAPH
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    GGML_ASSERT(cuda_ctx->external_capture);
    ggml_cuda_set_device(cuda_ctx->device);
    cuda_ctx->external_capture = false;
    cudaGraph_t graph = nullptr;
    const cudaError_t err = cudaStreamEndCapture(cuda_ctx->stream(), &graph);
    {
        std::lock_guard<std::mutex> lock(ggml_cuda_lock);
        if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
            ggml_cuda_lock_cv.notify_all();
        }
    }
    if (err != cudaSuccess || graph == nullptr) {
        (void) cudaGetLastError();
        if (graph != nullptr) {
            (void) cudaGraphDestroy(graph);
        }
        return nullptr;
    }
    cudaGraphExec_t instance = nullptr;
    if (cudaGraphInstantiate(&instance, graph, NULL, NULL, 0) != cudaSuccess || instance == nullptr) {
        (void) cudaGetLastError();
        (void) cudaGraphDestroy(graph);
        return nullptr;
    }
    // upload now so the first launch is as cheap as a replay: a lazy first-launch upload was observed to
    // block the host until the previously launched device's stream drained, which serializes the devices
    // and deadlocks in-graph collectives that need every rank in flight
    if (cudaGraphUpload(instance, cuda_ctx->stream()) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    ggml_cuda_step_graph * step = new ggml_cuda_step_graph;
    step->graph    = graph;
    step->instance = instance;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    step->weight_epoch = cuda_ctx->cached_weight_epoch;
    ++cuda_ctx->step_graph_epoch_refs[step->weight_epoch];
#endif
    return step;
#else
    GGML_UNUSED(backend);
    return nullptr;
#endif
}

static bool ggml_backend_cuda_step_launch(ggml_backend_t backend, void * step_v) {
#ifdef USE_CUDA_GRAPH
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_step_graph * step = (ggml_cuda_step_graph *) step_v;
    // Epoch freshness is decided atomically across all ranks by the meta backend before any rank
    // submits, and step_graph_epoch_refs pins this step's weight_epoch allocations until step_free.
    ggml_cuda_set_device(cuda_ctx->device);
    const cudaError_t err = cudaGraphLaunch(step->instance, cuda_ctx->stream());
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#else
    GGML_UNUSED(backend); GGML_UNUSED(step_v);
    return false;
#endif
}

static void ggml_backend_cuda_step_free(ggml_backend_t backend, void * step_v) {
#ifdef USE_CUDA_GRAPH
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_step_graph * step = (ggml_cuda_step_graph *) step_v;
    if (step == nullptr) {
        return;
    }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const uint64_t step_epoch = step->weight_epoch;
#endif
    ggml_cuda_set_device(cuda_ctx->device);
    if (step->instance != nullptr) {
        (void) cudaGraphExecDestroy(step->instance);
    }
    if (step->graph != nullptr) {
        (void) cudaGraphDestroy(step->graph);
    }
    delete step;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    auto it = cuda_ctx->step_graph_epoch_refs.find(step_epoch);
    if (it != cuda_ctx->step_graph_epoch_refs.end() && --it->second <= 0) {
        cuda_ctx->step_graph_epoch_refs.erase(it);
        cuda_ctx->reclaim_retired_weight_caches(/*force_all=*/false);
    }
#endif
#else
    GGML_UNUSED(backend); GGML_UNUSED(step_v);
#endif
}

// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->oneshot != nullptr && ggml_cuda_ar_oneshot_eligible(comm_ctx->oneshot, tensors)) {
        return ggml_cuda_ar_oneshot_allreduce(comm_ctx->oneshot, comm_ctx->backends.data(), tensors);
    }
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// Per-rank enqueue of the one-shot all-reduce for concurrent issuer threads; false when this message needs a
// collective (NCCL fallback), which the caller then issues from one thread for all ranks.
static bool ggml_backend_cuda_comm_allreduce_tensor_rank(void * comm_ctx_v, struct ggml_tensor ** tensors, int rank,
        const struct ggml_cgraph * next) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    if (comm_ctx->oneshot == nullptr || !ggml_cuda_ar_oneshot_eligible(comm_ctx->oneshot, tensors)) {
        return false;
    }
    return ggml_cuda_ar_oneshot_allreduce_rank(comm_ctx->oneshot, comm_ctx->backends[rank], tensors, rank, next);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

#ifdef __linux__
// On hosts with 2+ NUMA nodes, large pinned buffers are first-touched in 2 MiB stripes by one
// thread per node, so CPU reads of them (moe cpu share) draw on every node's memory channels
// instead of the one node the allocating thread ran on. GGML_CUDA_HOST_NUMA_SPREAD=0 disables it.
static std::mutex g_numa_spread_mu;
static std::unordered_map<void *, size_t> g_numa_spread;

// Logs where the kernel actually placed [ptr, ptr + size): a stripe only helps if first touch
// was honoured (a node short on free memory takes less, the rest falls to its neighbours).
static void ggml_cuda_host_log_numa_placement(const void * ptr, size_t size, size_t n_nodes) {
    FILE * f = fopen("/proc/self/numa_maps", "r");
    if (!f) {
        return;
    }
    std::vector<double> mib(n_nodes, 0.0);
    char line[4096];
    while (fgets(line, sizeof(line), f)) {
        if (strtoull(line, nullptr, 16) != (uintptr_t) ptr) {
            continue;
        }
        double page_kib = 4.0;
        if (const char * kp = strstr(line, "kernelpagesize_kB=")) {
            page_kib = atof(kp + strlen("kernelpagesize_kB="));
        }
        for (const char * t = strstr(line, " N"); t; t = strstr(t + 1, " N")) {
            size_t node, pages;
            if (sscanf(t, " N%zu=%zu", &node, &pages) == 2 && node < n_nodes) {
                mib[node] = pages*page_kib/1024.0;
            }
        }
        break;
    }
    fclose(f);
    std::string msg;
    double total = 0.0, most = 0.0;
    for (size_t n = 0; n < n_nodes; ++n) {
        char part[64];
        snprintf(part, sizeof(part), " N%zu=%.0f", n, mib[n]);
        msg += part;
        total += mib[n];
        most = std::max(most, mib[n]);
    }
    if (total > 0.0 && most > 1.5*total/n_nodes) {
        GGML_LOG_WARN("%s: %.2f MiB pinned, NUMA stripe skewed (MiB per node:%s); free page cache on the full nodes\n",
            __func__, size/1024.0/1024.0, msg.c_str());
    } else {
        GGML_LOG_INFO("%s: %.2f MiB pinned, striped over NUMA nodes (MiB per node:%s)\n", __func__, size/1024.0/1024.0, msg.c_str());
    }
}

static void * ggml_cuda_host_malloc_numa_spread(size_t size) {
    static const bool enabled = !getenv("GGML_CUDA_HOST_NUMA_SPREAD") || atoi(getenv("GGML_CUDA_HOST_NUMA_SPREAD")) != 0;
    if (!enabled || size < ((size_t) 1 << 30)) {
        return nullptr;
    }
    std::vector<cpu_set_t> nodes;
    for (int n = 0; ; ++n) {
        FILE * f = fopen(("/sys/devices/system/node/node" + std::to_string(n) + "/cpulist").c_str(), "r");
        if (!f) {
            break;
        }
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int lo, hi; fscanf(f, "%d", &lo) == 1; ) {
            hi = lo;
            if (fscanf(f, "-%d", &hi) != 1) {
                hi = lo;
            }
            for (int c = lo; c <= hi; ++c) {
                CPU_SET(c, &set);
            }
            if (fgetc(f) != ',') {
                break;
            }
        }
        fclose(f);
        nodes.push_back(set);
    }
    if (nodes.size() < 2) {
        return nullptr;
    }
    void * ptr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return nullptr;
    }
    const size_t stripe = (size_t) 2 << 20;
    std::vector<std::thread> touch;
    for (size_t n = 0; n < nodes.size(); ++n) {
        touch.emplace_back([&, n] {
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &nodes[n]);
            for (size_t off = n*stripe; off < size; off += nodes.size()*stripe) {
                memset((char *) ptr + off, 0, std::min(stripe, size - off));
            }
        });
    }
    for (auto & t : touch) {
        t.join();
    }
    if (cudaHostRegister(ptr, size, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
        (void) cudaGetLastError();
        munmap(ptr, size);
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_numa_spread_mu);
    g_numa_spread[ptr] = size;
    ggml_cuda_host_log_numa_placement(ptr, size, nodes.size());
    return ptr;
}

static bool ggml_cuda_host_free_numa_spread(void * ptr) {
    size_t size;
    {
        std::lock_guard<std::mutex> lock(g_numa_spread_mu);
        auto it = g_numa_spread.find(ptr);
        if (it == g_numa_spread.end()) {
            return false;
        }
        size = it->second;
        g_numa_spread.erase(it);
    }
    CUDA_CHECK(cudaHostUnregister(ptr));
    munmap(ptr, size);
    return true;
}
#else
static void * ggml_cuda_host_malloc_numa_spread(size_t) { return nullptr; }
static bool ggml_cuda_host_free_numa_spread(void *) { return false; }
#endif

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    if (!ggml_cuda_host_free_numa_spread(buffer->context)) {
        CUDA_CHECK(cudaFreeHost(buffer->context));
    }
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }
    if (void * spread = ggml_cuda_host_malloc_numa_spread(size)) {
        return spread;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst,
        bool retain_bf16_output = false,
        nv_bfloat16 * retained_bf16_dst = nullptr) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    // Guard: cuBLAS requires m >= 1, n >= 1, k >= 1 for Sgemm/GemmEx.
    // During speculative decoding (DFlash/copyspec), draft verification can
    // produce non-consecutive token positions which result in zero-size
    // sub-matrices. cuBLAS treats these as invalid parameters and aborts
    // with CUBLAS_STATUS_INVALID_VALUE. Zero-size GEMMs are defined as
    // no-ops (no output written), matching OpenBLAS and MKL behavior.
    if (ne01 == 0 || ne11 == 0 || ne10 == 0 || ne00 == 0) {
        return;
    }

    const int64_t ne_dst = ggml_nelements(dst);
    const int64_t ldc = nb1 / sizeof(float);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    bool reused_bf16_src1 = false;
#if !defined(GGML_USE_HIP)
    if constexpr (compute_type == GGML_TYPE_BF16) {
        const void * retained_src1 = ctx.retained_bf16_activation_data(src1);
        if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 &&
                ctx.consume_bf16_activation(src1)) {
            src1_ptr = static_cast<const cuda_t *>(retained_src1);
            reused_bf16_src1 = true;
        } else if (src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 &&
                src1->ne[1] > 16 && ggml_is_contiguously_allocated(src1)) {
            const size_t input_count = ggml_nelements(src1);
            nv_bfloat16 * prepared = ggml_cuda_prepare_bf16_input(ctx, src1, input_count, main_stream);
            if (prepared != nullptr) {
                src1_ptr = prepared;
                reused_bf16_src1 = true;
            }
        }
    }
#endif

    if (reused_bf16_src1) {
        // Physical-order BF16 conversion preserves the original src1 strides and is_src1_cont_2 classification.
    } else if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (retain_bf16_output) {
        GGML_ASSERT(compute_type == GGML_TYPE_BF16 && dst->type == GGML_TYPE_F32);
        dst_ptr = reinterpret_cast<char *>(retained_bf16_dst != nullptr ? retained_bf16_dst :
                                           reinterpret_cast<nv_bfloat16 *>(dst_ddf));
        prefer_f32_output = false;
        nbd2 /= sizeof(float) / sizeof(cuda_t);
        nbd3 /= sizeof(float) / sizeof(cuda_t);
    } else if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F && !retain_bf16_output) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

#if !defined(GGML_USE_HIP)
static bool ggml_cuda_mul_mat_bf16_residual_rms(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * mm,
        const ggml_tensor * residual,
        ggml_tensor * residual_out,
        const ggml_tensor * norm_weight,
        ggml_tensor * norm_out,
        bool materialize_norm_out,
        float eps) {
    const ggml_tensor * weight = mm->src[0];
    const ggml_tensor * input  = mm->src[1];
    if (mm->op != GGML_OP_MUL_MAT || weight->type != GGML_TYPE_BF16 ||
            input->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            residual->type != GGML_TYPE_F32 || residual_out->type != GGML_TYPE_F32 ||
            norm_weight->type != GGML_TYPE_F32 || norm_out->type != GGML_TYPE_F32 ||
            input->ne[1] <= 16 || weight->ne[2] != 1 || weight->ne[3] != 1 ||
            input->ne[2] != 1 || input->ne[3] != 1 ||
            !ggml_is_contiguous(weight) || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(mm) || !ggml_is_contiguous(residual) ||
            !ggml_is_contiguous(residual_out) || !ggml_is_contiguous(norm_weight) ||
            !ggml_is_contiguous(norm_out) ||
            input->ne[0] != weight->ne[0] || mm->ne[0] != weight->ne[1] ||
            mm->ne[1] != input->ne[1] || ggml_nelements(norm_weight) != weight->ne[1] ||
            ggml_nelements(residual) != ggml_nelements(mm) ||
            ggml_nelements(residual_out) != ggml_nelements(mm) ||
            ggml_nelements(norm_out) != ggml_nelements(mm)) {
        return false;
    }

    const size_t output_count = ggml_nelements(mm);
    auto & output = ctx.humming_outputs[ctx.curr_stream_no];
    if (output.count < output_count) {
        if (output.ptr != nullptr) {
            output.retired.push_back(output.ptr);
        }
        CUDA_CHECK(cudaMalloc(&output.ptr, output_count * sizeof(nv_bfloat16)));
        output.count = output_count;
    }
    ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(
        ctx, weight, input, mm, true, output.ptr);

    ggml_cuda_mm_fusion_args_host fusion{};
    fusion.residual               = residual;
    fusion.residual_out           = residual_out;
    fusion.rms_weight             = norm_weight;
    fusion.materialize_rms_output = materialize_norm_out;
    fusion.rms_eps                = eps;
    return ggml_cuda_humming_finish_residual_rms(
        ctx, &fusion, output.ptr, norm_out, weight->ne[1], input->ne[1], ctx.stream());
}

#endif

static ggml_type ggml_cuda_select_cublas_compute_type(int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const ggml_prec prec = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    ggml_type compute_type = src0->type;
    if (compute_type == GGML_TYPE_F8_E4M3) {
        // Channel-scaled E4M3 stores large unscaled values and applies its
        // per-output-channel scale after the matrix product. FP16 accumulation
        // can overflow before that scale is applied, so retain the FP32-range
        // exponent of BF16 where available.
        compute_type = bf16_mma_hardware_available(cc)
            ? GGML_TYPE_BF16
            : GGML_TYPE_F32;
    } else if (ggml_is_quantized(compute_type)) {
        // BF16 inputs with F32 accumulation beat the F16 path on both speed
        // and fidelity where BF16 MMA exists (GPTQ Q4_1: 3340 vs 3134 PP2048,
        // KLD 0.0102 vs 0.0103).
        compute_type = bf16_mma_hardware_available(cc) ? GGML_TYPE_BF16 :
                       fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if ((GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) ||
            (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128))) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            if (src0->type == GGML_TYPE_F8_E4M3) {
                static std::once_flag warned_f8_fp16;
                std::call_once(warned_f8_fp16, [&]() {
                    GGML_LOG_WARN("%s: ignoring FP16 compute override for channel-scaled F8 weights; "
                                  "the unscaled accumulation can overflow\n", __func__);
                });
            } else {
                compute_type = GGML_TYPE_F16;
            }
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }
    return compute_type;
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_type compute_type = ggml_cuda_select_cublas_compute_type(cc, src0, src1, dst);

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("unsupported cuBLAS MUL_MAT type %s for '%s' (scale=%s)",
                ggml_type_name(compute_type), src0->name,
                dst->src[2] ? ggml_type_name(dst->src[2]->type) : "none");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;
    if (is_mul_mat_id && (ggml_mmid_window_n_local(ffn_up) != 0 || ggml_mmid_window_n_local(ffn_gate) != 0)) {
        return false; // expert-parallel windows are applied by the per-node executor only
    }

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }
    if (is_mul_mat && (ffn_up->src[2] != nullptr || ffn_gate->src[2] != nullptr ||
            ffn_up->src[3] != nullptr || ffn_gate->src[3] != nullptr)) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_f8_mmvq_layout_supported(const ggml_tensor * weight) {
    return weight->type != GGML_TYPE_F8_E4M3 ||
           (weight->nb[0] == 1 && ggml_cuda_ptr_aligned_plan(weight, 16) &&
            weight->ne[0] % QK8_1 == 0 && weight->nb[1] % QK8_1 == 0 &&
            weight->nb[2] % QK8_1 == 0 && weight->nb[3] % QK8_1 == 0);
}

// Shared layout-safety predicate for ordinary, indexed, and fused MMVF (half2/nv_bfloat162/float2 loads).
static bool ggml_cuda_mmvf_layout_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const ggml_tensor * dst, const ggml_tensor * gate = nullptr) {
    if (src0 == nullptr || src1 == nullptr || dst == nullptr) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) {
        return false;
    }
    const size_t ts0 = ggml_type_size(src0->type);
    const size_t vec_align_x = 2 * ts0; // half2/nv_bfloat162 = 4B, float2 = 8B
    if (src0->ne[0] % 2 != 0 || src0->nb[0] != ts0 || !ggml_cuda_ptr_aligned_plan(src0, vec_align_x)) {
        return false;
    }
    for (size_t d = 1; d < GGML_MAX_DIMS; ++d) {
        if (src0->nb[d] % vec_align_x != 0) {
            return false;
        }
    }
    if (gate != nullptr) {
        if (gate->type != src0->type || gate->nb[0] != ts0 || !ggml_cuda_ptr_aligned_plan(gate, vec_align_x)) {
            return false;
        }
        for (size_t d = 1; d < GGML_MAX_DIMS; ++d) {
            if (gate->nb[d] % vec_align_x != 0) {
                return false;
            }
        }
    }
    // Activations are read as float2 (8B aligned) with even element row/channel/sample strides.
    // For MUL_MAT_ID, stride_col_y = src1->nb[2] / sizeof(float), which mmvf asserts even even for ne[2] == 1.
    if (src1->type != GGML_TYPE_F32 || src1->nb[0] != sizeof(float) ||
            !ggml_cuda_ptr_aligned_plan(src1, 2 * sizeof(float)) ||
            (src1->nb[1] & 7) != 0 ||
            ((ids != nullptr || src1->ne[2] > 1) && (src1->nb[2] & 7) != 0) ||
            (src1->ne[3] > 1 && (src1->nb[3] & 7) != 0)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (ids != nullptr && (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t))) {
        return false;
    }
    return true;
}

// Returns the effective activation precision type (GGML_TYPE_F32, GGML_TYPE_BF16, or GGML_TYPE_F16)
// that ordinary standalone ggml_cuda_mul_mat would use for a BF16-weight, F32-activation projection,
// mirroring the exact dispatch order (Blackwell MMA -> early cuBLAS -> MMVF -> MMF -> fallback cuBLAS)
// and GGML_CUDA_CUBLAS_COMPUTE_TYPE overrides.
static ggml_type ggml_cuda_bf16_standalone_act_type(int cc, int warp_size, const ggml_tensor * mm) {
    if (!mm || !mm->src[0] || !mm->src[1] || mm->src[0]->type != GGML_TYPE_BF16 ||
            mm->src[1]->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) {
        return GGML_TYPE_F32;
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int64_t ne00 = src0->ne[0], ne01 = src0->ne[1], ne02 = src0->ne[2], ne03 = src0->ne[3];
    const int64_t ne11 = src1->ne[1], ne12 = src1->ne[2], ne13 = src1->ne[3];
    const enum ggml_prec prec = ggml_prec(mm->op_params[0]);

    auto cublas_bf16_compute_type = [&]() -> ggml_type {
        ggml_type ct = GGML_TYPE_BF16;
        if (!fast_bf16_hardware_available(cc)) {
            if ((GGML_CUDA_CC_IS_AMD(cc) && ne11 > 32) ||
                (GGML_CUDA_CC_IS_NVIDIA(cc) && ne11 > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128))) {
                ct = GGML_TYPE_F32;
            }
        }
        if (prec == GGML_PREC_F32) {
            ct = GGML_TYPE_F32;
        }
        const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
        if (env_c != nullptr) {
            auto eq_icase = [](const char * a, const char * b) -> bool {
                while (*a && *b) {
                    if (std::tolower((unsigned char) *a++) != *b++) {
                        return false;
                    }
                }
                return *a == '\0' && *b == '\0';
            };
            if (eq_icase(env_c, "f32") || eq_icase(env_c, "fp32")) {
                ct = GGML_TYPE_F32;
            } else if (eq_icase(env_c, "f16") || eq_icase(env_c, "fp16")) {
                ct = GGML_TYPE_F16;
            } else if (eq_icase(env_c, "bf16")) {
                ct = GGML_TYPE_BF16;
            }
        }
        return ct;
    };

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (cc == GGML_CUDA_CC_BLACKWELL && src0->op == GGML_OP_NONE && prec != GGML_PREC_F32 &&
            ne11 >= 2 && ne11 <= 16 && ne01 >= 256 && ne01 < 32768 && (ne00 % 64) == 0 && ne00 >= 256 &&
            ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            ((uintptr_t) src0->data & 15) == 0 && ((uintptr_t) src1->data & 15) == 0 &&
            ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(mm)) {
        return GGML_TYPE_BF16;
    }
#endif
    if (prec != GGML_PREC_F32 && GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc) &&
            ((ne01 >= 32768 && ne11 <= 4) ||
             (cc == GGML_CUDA_CC_BLACKWELL && ne11 >= 4 && ne11 <= 16 &&
              ne01 >= 1024 && ne00 >= 1024 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1))) {
        return cublas_bf16_compute_type();
    }
    if (ggml_cuda_mmvf_layout_supported(src0, src1, nullptr, mm) &&
            ggml_cuda_should_use_mmvf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11)) {
        return GGML_TYPE_F32;
    }
    const bool mmf_base_aligned =
        ggml_cuda_ptr_aligned_plan(src0, 4) &&
        ggml_cuda_ptr_aligned_plan(src1, 8) &&
        (src1->ne[1] == 1 || (src1->nb[1] & 7) == 0) &&
        (src1->ne[2] == 1 || (src1->nb[2] & 7) == 0) &&
        (src1->ne[3] == 1 || (src1->nb[3] & 7) == 0);
    if (mmf_base_aligned &&
            ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        return GGML_TYPE_BF16;
    }
    return cublas_bf16_compute_type();
}

enum class ggml_cuda_mmid_dispatch {
    EXL3_FAST,
    MMVQ,
    MMVF,
    MMQ,
    MMF,
    SORTED,
};

static ggml_cuda_mmid_dispatch ggml_cuda_select_mmid_dispatch(const ggml_tensor * dst, const int cc);

static ggml_type ggml_cuda_bf16_mmid_standalone_act_type(const int cc, const ggml_tensor * mm) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (!src0 || !src1 || mm->op != GGML_OP_MUL_MAT_ID ||
            src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32) {
        return GGML_TYPE_F32;
    }
    // Direct MMF rounds X to BF16, and SORTED gathers src1 into type_src1_sorted == GGML_TYPE_BF16
    // before per-expert matmuls; only direct MMVF (AMD) consumes F32 activations.
    return ggml_cuda_select_mmid_dispatch(mm, cc) == ggml_cuda_mmid_dispatch::MMVF ? GGML_TYPE_F32 : GGML_TYPE_BF16;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_backend_cuda_context & ctx, const ggml_tensor * tensor, const ggml_tensor * gate = nullptr, const ggml_tensor * gate_node = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    if (ctx.is_retained_bf16_activation(src1)) {
        return false;
    }

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;
    if (is_mul_mat_id && ggml_mmid_window_n_local(tensor) != 0) {
        return false; // expert-parallel windows are applied by the per-node executor only
    }

    if (!is_mul_mat_id && tensor->src[3] != nullptr) {
        return false;
    }

    if (!ggml_cuda_mmvf_layout_supported(src0, src1, is_mul_mat_id ? tensor->src[2] : nullptr, dst, gate)) {
        return false;
    }

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    auto standalone_bf16_act = [&](const ggml_tensor * node) {
        return node->op == GGML_OP_MUL_MAT_ID
            ? ggml_cuda_bf16_mmid_standalone_act_type(cc, node)
            : ggml_cuda_bf16_standalone_act_type(cc, warp_size, node);
    };
    if (src0->type == GGML_TYPE_BF16 && standalone_bf16_act(tensor) != GGML_TYPE_F32) {
        return false;
    }
    if (gate_node != nullptr && gate_node->src[0] &&
            gate_node->src[0]->type == GGML_TYPE_BF16 &&
            standalone_bf16_act(gate_node) != GGML_TYPE_F32) {
        return false;
    }
    bool use_mul_mat_vec_f = ggml_cuda_should_use_mmvf(
        src0->type, cc, warp_size, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr);

static bool ggml_cuda_should_fuse_mmvq_post_silu(const ggml_tensor * mm) {
    if (!ggml_cuda_should_fuse_mul_mat_vec_q(mm) ||
            mm->src[0]->type != GGML_TYPE_Q8_0 || mm->src[1]->type != GGML_TYPE_F32 ||
            mm->type != GGML_TYPE_F32 || mm->src[1]->ne[1] != 1 ||
            ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    return ggml_cuda_should_use_mmvq(mm->src[0]->type, cc, 1) &&
        ggml_cuda_q8_0_mmv_post_silu_supported(cc, mm->src[0]->ne[0]);
}

// Host experts the moe cache routes are only readable through its table, which MMVQ reads at any batch.
static bool ggml_cuda_mmid_host_routed(const ggml_tensor * src0) {
    ggml_moe_cache_route_table route;
    return ggml_is_quantized(src0->type) && src0->buffer && ggml_backend_buffer_is_host(src0->buffer) &&
        ggml_moe_cache_route_find(src0->data, route);
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, const ggml_tensor * gate) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
#if !defined(GGML_USE_HIP)
    if (ggml_cuda_humming_fp8_is_repacked(src0) || (gate != nullptr && ggml_cuda_humming_fp8_is_repacked(gate))) {
        return false;
    }
#endif
    if (tensor->op == GGML_OP_MUL_MAT_ID) {
        if (ggml_mmid_window_n_local(tensor) != 0 || !ggml_cuda_mul_mat_id_uses_mmvq(tensor, cc)) {
            return false; // expert-parallel windows and non-MMVQ layouts must match the underlying executor
        }
    }

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    if (tensor->op == GGML_OP_MUL_MAT &&
            (tensor->src[2] != nullptr || tensor->src[3] != nullptr)) {
        return false;
    }

    const int64_t mmvq_batch = tensor->op == GGML_OP_MUL_MAT_ID ? dst->ne[2] : src1->ne[1];
    bool use_mul_mat_vec_q = (ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_F8_E4M3) &&
                             ggml_cuda_quantized_layout_aligned(src0) &&
                             (gate == nullptr || ggml_cuda_quantized_layout_aligned(gate)) &&
                             ggml_cuda_f8_mmvq_layout_supported(src0) &&
                             (gate == nullptr || ggml_cuda_f8_mmvq_layout_supported(gate)) &&
                             !bad_padding_clear && src1->type == GGML_TYPE_F32 &&
#if !defined(GGML_USE_HIP)
                             !ggml_cuda_marlin_owner_is_repacked(src0) &&
#endif
                             dst->type == GGML_TYPE_F32 && mmvq_batch <= MMVQ_MAX_BATCH_SIZE &&
                             ggml_cuda_should_use_mmvq(src0->type, cc, mmvq_batch);

    // fusion is not universally faster on Pascal
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc) &&
            !ggml_cuda_mmid_host_routed(src0)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    // Native auxiliary operands and expert-parallel windows keep their fork executors.
    if (up->src[3] || gate->src[3]) {
        return false;
    }
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

static bool ggml_cuda_can_prepare_dynamic_fp8_mmv(
        const ggml_backend_cuda_context & ctx, const ggml_tensor * mm) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED(ctx);
    GGML_UNUSED(mm);
    return false;
#else
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    const ggml_tensor * marker = mm->src[3];
    if (!w || !x || !marker || mm->op != GGML_OP_MUL_MAT ||
            w->type != GGML_TYPE_F8_E4M3 || x->type != GGML_TYPE_F32 ||
            marker->type != GGML_TYPE_I32 || ggml_nelements(marker) != 1 ||
            !ggml_is_contiguous(marker) || !ggml_is_contiguous(x) || x->ne[1] != 1 ||
            w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_BLACKWELL ||
            ggml_cuda_humming_fp8_is_repacked(w)) {
        return false;
    }
    ggml_tensor ordinary = *mm;
    ordinary.src[2] = nullptr;
    ordinary.src[3] = nullptr;
    return ggml_cuda_should_fuse_mul_mat_vec_q(&ordinary);
#endif
}

#if !defined(GGML_USE_HIP)
__global__ void dequantize_quanto_q4_1_bf16(
        const block_q4_1 * weight, nv_bfloat16 * output, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const block_q4_1 & block = weight[index / QK4_1];
    const int local = index % QK4_1;
    const uint8_t packed = block.qs[local % (QK4_1 / 2)];
    const uint8_t code = local < QK4_1 / 2 ? packed & 0x0f : packed >> 4;
    const float2 affine = __half22float2(block.dm);
    // Quanto dequantizes its BF16 affine groups as two BF16 operations:
    // code*scale, then subtract shift. Preserve both rounding points rather
    // than collapsing the expression to the ordinary Q4_1 FMA.
    const nv_bfloat16 product = __float2bfloat16_rn(float(code) * affine.x);
    output[index] = __float2bfloat16_rn(__bfloat162float(product) + affine.y);
}

__global__ void dequantize_quanto_i8_bf16(
        const int8_t * weight, const ggml_w8a16_scale_header * header, nv_bfloat16 * output,
        int64_t cols, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const nv_bfloat16 * scale = reinterpret_cast<const nv_bfloat16 *>(
        reinterpret_cast<const uint8_t *>(header) + header->values_offset);
    output[index] = __float2bfloat16_rn(float(weight[index]) * __bfloat162float(scale[index / cols]));
}

__global__ void dequantize_quanto_f8_bf16(
        const uint8_t * weight, const ggml_w8a16_scale_header * header, nv_bfloat16 * output,
        int64_t cols, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) {
        return;
    }
    const nv_bfloat16 * scale = reinterpret_cast<const nv_bfloat16 *>(
        reinterpret_cast<const uint8_t *>(header) + header->values_offset);
    output[index] = __float2bfloat16_rn(
        ggml_cuda_e4m3_to_fp32(weight[index]) * __bfloat162float(scale[index / cols]));
}

#endif

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS

    if (ggml_cuda_is_exl3(src0->type)) {
        ggml_cuda_mul_mat_exl3(ctx, src0, src1, dst);
        return;
    }

    if (src0->type == GGML_TYPE_BNB_NF4 || src0->type == GGML_TYPE_BNB_FP4) {
        GGML_ASSERT(ggml_cuda_mul_mat_bnb4(ctx, src0, src1, dst));
        return;
    }
    if (src0->type == GGML_TYPE_GPTQ_AO) {
        GGML_ASSERT(ggml_cuda_mul_mat_gptq_ao(ctx, src0, src1, dst));
        return;
    }

    if (dst->src[3] != nullptr) {
#if defined(GGML_USE_HIP)
        GGML_ABORT("static quantized activation scaling is not implemented for HIP");
#else
        if (ggml_cuda_mul_mat_fp8_channel_bf16(ctx, dst) ||
                ggml_cuda_mul_mat_fp8_channel_lt(ctx, dst)) {
            return;
        }
        if (ggml_cuda_mul_mat_mxfp8(ctx, src0, src1, dst)) {
            return;
        }
        const ggml_tensor * input_scale = dst->src[3];
        GGML_ASSERT(src1->type == GGML_TYPE_F32 && ggml_is_contiguous(src1));
        GGML_ASSERT((input_scale->type == GGML_TYPE_F32 || input_scale->type == GGML_TYPE_I32 ||
                     input_scale->type == GGML_TYPE_I16 || input_scale->type == GGML_TYPE_I64) &&
                    ggml_is_contiguous(input_scale));
        GGML_ASSERT(ggml_nelements(input_scale) == 1);

        if (src0->type == GGML_TYPE_I8 && dst->src[2] != nullptr &&
            ggml_cuda_mul_mat_int8_channel(ctx, src0, src1, dst)) {
            return;
        }

        ggml_tensor ordinary = *dst;
        ordinary.src[2] = nullptr;
        ordinary.src[3] = nullptr;
        const bool fused_fp8_prepare = ggml_cuda_can_prepare_dynamic_fp8_mmv(ctx, dst);
        ggml_cuda_pool_alloc<float> rounded_input(ctx.pool());
        if (!fused_fp8_prepare) {
            rounded_input.alloc(ggml_nelements(src1));
        }
        if (src0->type == GGML_TYPE_Q4_A32 && dst->src[2] == nullptr) {
            if (input_scale->type == GGML_TYPE_I16) {
                // I16 selects dynamic FP8; it carries no I32 upper-bound payload.
                ggml_cuda_fp8_dynamic_fake_quant(ctx, src1, nullptr, rounded_input.get());
            } else if (input_scale->type == GGML_TYPE_I32) {
                ggml_cuda_int8_dynamic_fake_quant(ctx, src1, rounded_input.get());
            } else {
                ggml_cuda_int8_static_fake_quant(ctx, src1, input_scale, rounded_input.get());
            }
        } else if (src0->type == GGML_TYPE_MXFP4 && dst->src[2] == nullptr) {
            GGML_ASSERT(input_scale->type == GGML_TYPE_I32);
            ggml_cuda_mxfp4_dynamic_fake_quant(ctx, src1, rounded_input.get());
        } else {
            const ggml_tensor * weight_scale = dst->src[2];
            const bool fp8_channel_scale = weight_scale != nullptr &&
                (weight_scale->type == GGML_TYPE_BF16 || weight_scale->type == GGML_TYPE_F32) &&
                weight_scale->ne[0] == src0->ne[1] &&
                weight_scale->ne[1] == 1 && weight_scale->ne[2] == 1 && weight_scale->ne[3] == 1 &&
                ggml_is_contiguous(weight_scale);
            GGML_ASSERT(src0->type == GGML_TYPE_F8_E4M3 &&
                (dst->src[2] == nullptr || fp8_channel_scale));
            if (!fused_fp8_prepare) {
                if (input_scale->type == GGML_TYPE_I32) {
                    ggml_cuda_fp8_dynamic_fake_quant(ctx, src1, input_scale, rounded_input.get());
                } else {
                    ggml_cuda_fp8_static_fake_quant(ctx, src1, input_scale, rounded_input.get());
                }
            }
        }

        ggml_tensor rounded = *src1;
        rounded.buffer = nullptr; // transient stack descriptor: never cache in q8_cache
        rounded.data = fused_fp8_prepare ? src1->data : rounded_input.get();
        ordinary.src[1] = &rounded;
        ordinary.src[2] = dst->src[2];
        const auto run_ordinary = [&] {
            if (fused_fp8_prepare) {
                ggml_cuda_mul_mat_vec_q(ctx, src0, &rounded, nullptr, &ordinary,
                    nullptr, 1.0f, false, input_scale);
            } else {
                ggml_cuda_mul_mat(ctx, src0, &rounded, &ordinary);
            }
        };
        if (src0->type == GGML_TYPE_F8_E4M3 && dst->src[2] != nullptr) {
            if (fused_fp8_prepare) {
                // Apply the existing row scale at the final F32 writer, preserving
                // the dot-product and scale-multiply rounding boundaries.
                ggml_cuda_mm_fusion_args_host fusion{};
                fusion.x_scale = dst->src[2];
                ggml_cuda_mul_mat_vec_q(ctx, src0, &rounded, nullptr, dst,
                    &fusion, 1.0f, false, input_scale);
                return;
            }
            ggml_cuda_pool_alloc<float> unscaled(ctx.pool(), ggml_nelements(dst));
            ordinary.data = unscaled.get();
            ordinary.src[2] = nullptr;
            run_ordinary();

            ggml_tensor unscaled_tensor = *dst;
            unscaled_tensor.data = unscaled.get();
            unscaled_tensor.src[2] = nullptr;
            unscaled_tensor.src[3] = nullptr;
            ggml_tensor scaled = *dst;
            scaled.src[0] = &unscaled_tensor;
            scaled.src[1] = dst->src[2];
            scaled.src[2] = nullptr;
            scaled.src[3] = nullptr;
            ggml_cuda_op_mul(ctx, &scaled);
        } else {
            run_ordinary();
        }
        return;
#endif
    }

    if (dst->src[2] != nullptr) {
        if ((src0->type == GGML_TYPE_I8 || src0->type == GGML_TYPE_F8_E4M3) &&
                dst->src[2]->type == GGML_TYPE_I8 &&
                dst->src[2]->ne[0] >= static_cast<int64_t>(sizeof(ggml_w8a16_scale_header))) {
#if defined(GGML_USE_HIP)
            GGML_ABORT("W8A16 execution is not implemented for HIP");
#else
            ggml_cuda_pool_alloc<nv_bfloat16> weight_bf16(ctx.pool(), ggml_nelements(src0));
            constexpr int threads = 256;
            const int64_t count = ggml_nelements(src0);
            if (src0->type == GGML_TYPE_I8) {
                dequantize_quanto_i8_bf16<<<(count + threads - 1) / threads, threads, 0, ctx.stream()>>>(
                    static_cast<const int8_t *>(src0->data),
                    static_cast<const ggml_w8a16_scale_header *>(dst->src[2]->data),
                    weight_bf16.get(), src0->ne[0], count);
            } else {
                dequantize_quanto_f8_bf16<<<(count + threads - 1) / threads, threads, 0, ctx.stream()>>>(
                    static_cast<const uint8_t *>(src0->data),
                    static_cast<const ggml_w8a16_scale_header *>(dst->src[2]->data),
                    weight_bf16.get(), src0->ne[0], count);
            }
            ggml_tensor ordinary_weight = *src0;
            ordinary_weight.type = GGML_TYPE_BF16;
            ordinary_weight.data = weight_bf16.get();
            ordinary_weight.nb[0] = sizeof(nv_bfloat16);
            for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
                ordinary_weight.nb[dim] = ordinary_weight.nb[dim - 1] * ordinary_weight.ne[dim - 1];
            }
            ggml_tensor ordinary = *dst;
            ordinary.src[0] = &ordinary_weight;
            ordinary.src[2] = nullptr;
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, &ordinary_weight, src1, &ordinary);
#endif
            return;
        }
        if (src0->type == GGML_TYPE_Q4_1 && dst->src[2]->type == GGML_TYPE_I8 &&
                ggml_nelements(dst->src[2]) == 1) {
#if defined(GGML_USE_HIP)
            ggml_tensor ordinary = *dst;
            ordinary.src[2] = nullptr;
            ggml_cuda_mul_mat(ctx, src0, src1, &ordinary);
#else
            ggml_cuda_pool_alloc<nv_bfloat16> weight_bf16(ctx.pool(), ggml_nelements(src0));
            constexpr int threads = 256;
            const int64_t count = ggml_nelements(src0);
            dequantize_quanto_q4_1_bf16<<<(count + threads - 1) / threads, threads, 0, ctx.stream()>>>(
                static_cast<const block_q4_1 *>(src0->data), weight_bf16.get(), count);
            ggml_tensor ordinary_weight = *src0;
            ordinary_weight.type = GGML_TYPE_BF16;
            ordinary_weight.data = weight_bf16.get();
            ordinary_weight.nb[0] = sizeof(nv_bfloat16);
            for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
                ordinary_weight.nb[dim] = ordinary_weight.nb[dim - 1] * ordinary_weight.ne[dim - 1];
            }
            ggml_tensor ordinary = *dst;
            ordinary.src[0] = &ordinary_weight;
            ordinary.src[2] = nullptr;
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, &ordinary_weight, src1, &ordinary);
#endif
            return;
        }
#if !defined(GGML_USE_HIP)
        if (ggml_cuda_mul_mat_int8_channel(ctx, src0, src1, dst)) {
            return;
        }
        if (ggml_cuda_mul_mat_humming_fp8_block(ctx, src0, src1, dst)) {
            return;
        }
        const ggml_tensor * scale = dst->src[2];
        const bool generic_fp8_channel = src0->type == GGML_TYPE_F8_E4M3 &&
            !ggml_cuda_humming_fp8_is_repacked(src0) && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && (scale->type == GGML_TYPE_BF16 || scale->type == GGML_TYPE_F32) &&
            scale->ne[0] == src0->ne[1] && scale->ne[1] == 1 &&
            scale->ne[2] == 1 && scale->ne[3] == 1 &&
            src1->ne[0] == src0->ne[0] && dst->ne[0] == src0->ne[1] &&
            ggml_is_contiguous(src0) && ggml_is_contiguous(scale) && ggml_is_contiguous(dst);
        if (generic_fp8_channel) {
            ggml_cuda_pool_alloc<float> unscaled(ctx.pool(), ggml_nelements(dst));
            ggml_tensor ordinary = *dst;
            ordinary.data = unscaled.get();
            ordinary.src[2] = nullptr;
            ggml_cuda_mul_mat(ctx, src0, src1, &ordinary);

            ggml_tensor unscaled_tensor = *dst;
            unscaled_tensor.data = unscaled.get();
            unscaled_tensor.src[2] = nullptr;
            ggml_tensor scaled = *dst;
            scaled.src[0] = &unscaled_tensor;
            scaled.src[1] = dst->src[2];
            scaled.src[2] = nullptr;
            scaled.src[3] = nullptr;
            ggml_cuda_op_mul(ctx, &scaled);
            return;
        }
        const bool generic_fp8_block = src0->type == GGML_TYPE_F8_E4M3 &&
            !ggml_cuda_humming_fp8_is_repacked(src0) && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 &&
            src0->ne[3] == 1 && src1->ne[3] == 1 && src1->ne[2] == src0->ne[2] &&
            src0->ne[0] % 128 == 0 && src0->ne[1] % 128 == 0 &&
            scale->ne[0] == src0->ne[1] * src0->ne[2] / 128 && scale->ne[1] == src0->ne[0] / 128 &&
            scale->ne[2] == 1 && scale->ne[3] == 1 && src1->ne[0] == src0->ne[0] &&
            dst->ne[0] == src0->ne[1] && dst->ne[1] == src1->ne[1] &&
            ggml_is_contiguous(src0) && src1->nb[0] == sizeof(float) &&
            ggml_is_contiguous(scale) && ggml_is_contiguous(dst);
        if (generic_fp8_block) {
            ggml_cuda_pool_alloc<nv_bfloat16> weight_bf16(ctx.pool(), ggml_nelements(src0));
            ggml_cuda_dequantize_fp8_block_bf16(src0, scale, weight_bf16.get(), ctx.stream());
            ggml_tensor ordinary_weight = *src0;
            ordinary_weight.type = GGML_TYPE_BF16;
            ordinary_weight.data = weight_bf16.get();
            ordinary_weight.nb[0] = sizeof(nv_bfloat16);
            for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
                ordinary_weight.nb[dim] = ordinary_weight.nb[dim - 1] * ordinary_weight.ne[dim - 1];
            }
            ggml_tensor ordinary = *dst;
            ordinary.src[0] = &ordinary_weight;
            ordinary.src[2] = nullptr;
            ggml_cuda_mul_mat_cublas(ctx, &ordinary_weight, src1, &ordinary);
            return;
        }
        GGML_LOG_ERROR("unsupported block-FP8 MUL_MAT %s [n=%lld k=%lld m=%lld], scale=[%lld,%lld], src1=%s\n",
            src0->name, (long long) src0->ne[1], (long long) src0->ne[0], (long long) src1->ne[1],
            (long long) dst->src[2]->ne[0], (long long) dst->src[2]->ne[1], ggml_type_name(src1->type));
#endif
        GGML_ABORT("unsupported scale-aware MUL_MAT reached the CUDA backend");
    }

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }

#if !defined(GGML_USE_HIP)
    if (ggml_cuda_humming_fp8_is_repacked(src0)) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool capturing = ctx.external_capture ||
            (cudaStreamIsCapturing(ctx.stream(), &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone);
        if (capturing) {
            GGML_ABORT("repacked E4M3 tensor reached an unfused MUL_MAT during graph capture");
        }
        auto * buf_ctx = static_cast<ggml_backend_cuda_buffer_context *>(src0->buffer->context);
        ggml_cuda_set_device(buf_ctx->device);
        ggml_cuda_canonicalize_repacked(buf_ctx, const_cast<ggml_tensor *>(src0));
        ggml_cuda_set_device(ctx.device);
    }
#endif

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

#if !defined(GGML_USE_HIP)
    if (ggml_cuda_mul_mat_marlin_q8_g128(ctx, src0, src1, nullptr, dst) ||
        ggml_cuda_mul_mat_marlin_q4_a32(ctx, src0, src1, nullptr, dst)) {
        return;
    }
    // ggml_cuda_canonicalize_unserved_marlin_weights restores the canonical layout
    // before capture for every consumer the Marlin executors decline.
    if (ggml_cuda_marlin_owner_is_repacked(src0)) {
        GGML_ABORT("repacked Marlin tensor '%s' reached a canonical MUL_MAT executor", src0->name);
    }
#endif

    // A wide BF16 projection (an output head) at decode width streams faster
    // through the cuBLAS GEMM than through the vector kernels: A100 Qwen3.8-27B
    // head 1.40 ms vs 1.66 ms (mmvf) and 1.45 ms (mmf) per token.
    // Skip when GGML_PREC_F32 is requested: cuBLAS falls back to chunked BF16->F32
    // conversion + F32 gemvx (~5x slower), whereas mmvf accumulates in F32 directly.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // 1-kernel BF16 m16n8k16 MMA GEMM for small multi-token batches (2 <= T <= 16) on Blackwell:
    // reads F32 (or retained BF16) activations directly, eliminating convert_unary + splitKreduce.
    if (cc == GGML_CUDA_CC_BLACKWELL && src0->op == GGML_OP_NONE &&
            src0->type == GGML_TYPE_BF16 && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && ggml_prec(dst->op_params[0]) != GGML_PREC_F32 &&
            ne11 >= 2 && ne11 <= 16 && ne01 >= 256 && ne01 < 32768 && (ne00 % 64) == 0 && ne00 >= 256 &&
            ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
            ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
        const void * x_data = ctx.retained_bf16_activation_data(src1);
        const bool x_is_bf16 =
            ctx.humming_bf16_activations.count(src1) != 0 ||
            ctx.humming_bf16_activation_uses.count(src1) != 0;
        float * dst_ptr = (float *) dst->data;
        const int row_end = (int) ne01;
        if (ggml_cuda_op_mul_mat_bf16_t8_mma(
                ctx, (const nv_bfloat16 *) src0->data, x_data, x_is_bf16,
                ne01, ne00, ne11, ne00, 1, &dst_ptr, &row_end, nullptr,
                ggml_cuda_tensor_is_immutable_weights(src0))) {
            if (x_is_bf16) {
                const bool consumed = ctx.consume_bf16_activation(src1);
                GGML_ASSERT(consumed);
            }
            return;
        }
    }
#endif

    if (src0->type == GGML_TYPE_BF16 && ggml_prec(dst->op_params[0]) != GGML_PREC_F32 &&
            GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc) &&
            ((ne01 >= 32768 && ne11 <= 4) ||
             (cc == GGML_CUDA_CC_BLACKWELL && ne11 >= 4 && ne11 <= 16 &&
              ne01 >= 1024 && ne00 >= 1024 && ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1) ||
             ctx.is_retained_bf16_activation(src1))) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }
    if (ggml_cuda_mmvf_layout_supported(src0, src1, nullptr, dst) &&
            ggml_cuda_should_use_mmvf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_mmvf_layout_supported(src1, src0, nullptr, dst)
            && ggml_cuda_should_use_mmvf(src1->type, cc, warp_size, src1->ne, src1->nb, /*ne11 =*/ 1)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    const bool mmf_base_aligned = src0->type == GGML_TYPE_F32
        ? ggml_cuda_ptr_aligned_plan(src0, sizeof(float))
        : (ggml_cuda_ptr_aligned_plan(src0, 4) &&
           ggml_cuda_ptr_aligned_plan(src1, 8) &&
           (src1->ne[1] == 1 || (src1->nb[1] & 7) == 0) &&
           (src1->ne[2] == 1 || (src1->nb[2] & 7) == 0) &&
           (src1->ne[3] == 1 || (src1->nb[3] & 7) == 0));
    if (mmf_base_aligned && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    const bool wide_q5_mmq = ggml_cuda_use_wide_q5_mmq(cc, src0, dst);
    const bool force_mmq = wide_q5_mmq || (hint == GGML_HINT_FORCE_MMQ &&
            GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_ADA_LOVELACE);
    const bool src0_block_aligned = ggml_cuda_quantized_layout_aligned(src0);
    if (!force_mmq && src0_block_aligned && ggml_cuda_f8_mmvq_layout_supported(src0) &&
            ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    // MMQ serves batches up to GGML_CUDA_MMQ_MAX_BATCH rows (-1 = always);
    // larger batches dequantize and run cuBLAS. On datacenter tensor-core
    // hardware the MMQ kernels reach well under half the dense GEMM rate, so
    // the dequant pass pays for itself once the batch is large enough (A100,
    // 27B: crossover near 192 rows, 1.5-2x faster at 512-2048) -> default 128
    // there. Consumer parts have a far lower BF16 GEMM rate relative to their
    // int8 MMQ rate: RTX 3090 pp2048 is 1.27-1.55x faster on MMQ -> default -1.
    static const int64_t mmq_max_batch_env = [] {
        const char * env = std::getenv("GGML_CUDA_MMQ_MAX_BATCH");
        return env != nullptr ? std::atoll(env) : int64_t(INT64_MIN);
    }();
    const bool datacenter_bf16 = GGML_CUDA_CC_IS_NVIDIA(cc) &&
        (cc == GGML_CUDA_CC_AMPERE || cc == GGML_CUDA_CC_HOPPER || (cc >= 1000 && cc < GGML_CUDA_CC_BLACKWELL));
    const int64_t mmq_max_batch = mmq_max_batch_env != INT64_MIN ? mmq_max_batch_env : (datacenter_bf16 ? 128 : -1);
    if (src0_block_aligned && (mmq_max_batch < 0 || ne11 <= mmq_max_batch) &&
            ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// Single shared direct-kernel admission predicate for CUDA graph capture scheduling
// (ggml_cuda_mul_mat_id_needs_sync), MoE-cache routing (ggml_cuda_mul_mat_id_uses_mmvq),
// indexed MMVQ fusions, and execution (ggml_cuda_mul_mat_id).
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static ggml_cuda_mmid_dispatch ggml_cuda_select_mmid_dispatch(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    if (ggml_cuda_is_exl3(src0->type)) {
        return ggml_cuda_exl3_mul_mat_id_fast(dst) ? ggml_cuda_mmid_dispatch::EXL3_FAST : ggml_cuda_mmid_dispatch::SORTED;
    }
    if (!ggml_cuda_mul_mat_id_direct_layout(dst)) {
        return ggml_cuda_mmid_dispatch::SORTED;
    }
    if (ggml_cuda_mmid_host_routed(src0)) {
        return ggml_cuda_mmid_dispatch::MMVQ;
    }

    const bool src0_block_aligned = ggml_cuda_quantized_layout_aligned(src0);

    static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        const bool host_experts = ggml_is_quantized(src0->type) && src0->buffer &&
            ggml_backend_buffer_is_host(src0->buffer);
        if (src0_block_aligned && (host_experts || (ggml_cuda_f8_mmvq_layout_supported(src0) && ggml_cuda_should_use_mmvq(src0->type, cc, dst->ne[2])))) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return ggml_cuda_mmid_dispatch::MMVQ;
            }
        } else if (!ggml_is_quantized(src0->type) && src0->type != GGML_TYPE_F8_E4M3 && GGML_CUDA_CC_IS_AMD(cc) &&
                ggml_cuda_mmvf_layout_supported(src0, src1, ids, dst)) {
            return ggml_cuda_mmid_dispatch::MMVF;
        }
    }

    const bool slab_divisible = src1->nb[1] > 0 && (src1->nb[2] % src1->nb[1] == 0) &&
                                dst->nb[1]  > 0 && (dst->nb[2]  % dst->nb[1]  == 0);
    // MMQ activation quantizers issue 16B float4 loads indexed by (base_idx + i00)/4.
    const bool mmq_src1_aligned = ggml_cuda_ptr_aligned_plan(src1, 16) &&
        ((src1->ne[1] == 1 && src1->ne[2] == 1) || ((src1->nb[1] & 15) == 0 && (src1->nb[2] & 15) == 0));
    if (slab_divisible && src0_block_aligned && mmq_src1_aligned && src1->ne[3] == 1 &&
            ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return ggml_cuda_mmid_dispatch::MMQ;
    }

    // Small-batch MMF (ncols_dst <= 16) uses channel_y = channel_dst with only 1->n_used broadcast;
    // intermediate repeats (1 < ne11 < ids->ne[0]) must fall through to the sorted path.
    // Large-batch MMF (ncols_dst > 16) computes sis1 = nb12 / nb11 and requires slab divisibility.
    // BF16/F16 MMF issues 4B pair loads from src0 and 8B float2 loads from src1.
    const bool mmf_align_ok = src0->type == GGML_TYPE_F32
        ? ggml_cuda_ptr_aligned_plan(src0, sizeof(float))
        : (ggml_cuda_ptr_aligned_plan(src0, 4) &&
           ggml_cuda_ptr_aligned_plan(src1, 8) && (src1->nb[1] & 7) == 0 && (src1->nb[2] & 7) == 0);
    const bool mmf_layout_ok = mmf_align_ok && src1->ne[3] == dst->ne[3] &&
        (src1->ne[2] > 16
            ? (slab_divisible && src1->nb[2] >= src1->nb[1])
            : (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0]));
    if (mmf_layout_ok && ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return ggml_cuda_mmid_dispatch::MMF;
    }

    return ggml_cuda_mmid_dispatch::SORTED;
}

bool ggml_cuda_mul_mat_id_direct_layout(const ggml_tensor * dst) {
    // contiguous dim-0 floats in src1/dst and dense dim-0 I32 IDs
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) &&
        ids != nullptr && ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t);
}

bool ggml_cuda_mul_mat_id_uses_mmvq(const ggml_tensor * dst, const int cc) {
    return ggml_cuda_select_mmid_dispatch(dst, cc) == ggml_cuda_mmid_dispatch::MMVQ;
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    if (ggml_mmid_window_n_local(dst) != 0 && dst->src[2] != nullptr && dst->src[2]->type == GGML_TYPE_I32) {
        // ggml_cuda_mul_mat_id_windowed remaps ids into a packed pool buffer before calling ggml_cuda_mul_mat_id.
        ggml_tensor ids_local = *dst->src[2];
        ids_local.data      = nullptr;
        ids_local.view_src  = nullptr;
        ids_local.view_offs = 0;
        ids_local.nb[0]     = sizeof(int32_t);
        ids_local.nb[1]     = ids_local.ne[0] * sizeof(int32_t);
        ids_local.nb[2]     = ids_local.nb[1] * ids_local.ne[1];
        ids_local.nb[3]     = ids_local.nb[2];
        ggml_tensor shadow  = *dst;
        shadow.src[2]       = &ids_local;
        ggml_mul_mat_id_set_expert_window(&shadow, 0, 0);
        return ggml_cuda_select_mmid_dispatch(&shadow, cc) == ggml_cuda_mmid_dispatch::SORTED;
    }
    return ggml_cuda_select_mmid_dispatch(dst, cc) == ggml_cuda_mmid_dispatch::SORTED;
}

// Stride-aware direct gather from a [ne10, ne11, ne12] F32 activation view into contiguous
// [ne10, ne_active_rows] sorted rows, respecting nb10 (e.g. permuted views even at T == 1),
// nb11, and nb12 (integral or non-integral slabs) without allocating an intermediate pack buffer.
template <typename dst_t>
static __global__ void k_gather_mmid_src1_f32(
        const char * __restrict__ src, const int32_t * __restrict__ ids_to_sorted, dst_t * __restrict__ dst,
        int64_t ne10, int64_t ne11, int64_t ne_active_rows, size_t nb10, size_t nb11, size_t nb12) {
    const int64_t pos = blockIdx.x;
    if (pos >= ne_active_rows) {
        return;
    }
    const int64_t row = ids_to_sorted[pos];
    const int64_t i12 = row / ne11;
    const int64_t i11 = row - i12 * ne11;
    const char * s = src + i12 * nb12 + i11 * nb11;
    dst_t * d = dst + pos * ne10;
    for (int64_t i0 = threadIdx.x; i0 < ne10; i0 += blockDim.x) {
        const float v = *reinterpret_cast<const float *>(s + i0 * nb10);
        d[i0] = ggml_cuda_cast<dst_t>(v);
    }
}

// Zero rows routed to masked (< lo) or out-of-range (>= lo + n_local) expert slots.
// Each physical wave scans wave_size rows in parallel via ballot and only writes rows that are actually foreign.
static __global__ void k_mmid_zero_foreign_rows(const int32_t * __restrict__ ids, float * __restrict__ dst,
        const int64_t ne0, const int64_t n_used, const int64_t n_tokens,
        const size_t ids_nb0, const size_t ids_nb1,
        const size_t dst_nb1, const size_t dst_nb2, const int32_t lo, const int32_t n_local) {
    const int64_t n_rows = n_used * n_tokens;
#if defined(GGML_USE_HIP)
    const int wave_size  = warpSize; // physical HIP wave width: 64 on wave64, 32 on wave32
#else
    constexpr int wave_size = 32;
#endif
    const int lane       = threadIdx.x & (wave_size - 1);
    const int64_t tid    = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = int64_t(gridDim.x) * blockDim.x;
    for (int64_t base = tid - lane; base < n_rows; base += stride) {
        const int64_t row = base + lane;
        bool is_foreign = false;
        if (row < n_rows) {
            const int64_t t = row / n_used;
            const int64_t u = row - t * n_used;
            const int32_t id = *(const int32_t *) ((const char *) ids + t * ids_nb1 + u * ids_nb0);
            const int32_t local = id - lo;
            is_foreign = (local < 0 || local >= n_local);
        }
#if defined(GGML_USE_HIP)
        uint64_t mask = __ballot(is_foreign);
        while (mask) {
            const int b = __ffsll(static_cast<unsigned long long>(mask)) - 1;
            mask &= mask - 1;
            const int64_t frow = base + b;
            const int64_t t = frow / n_used;
            const int64_t u = frow - t * n_used;
            float * d = (float *) ((char *) dst + t * dst_nb2 + u * dst_nb1);
            for (int64_t i = lane; i < ne0; i += wave_size) {
                d[i] = 0.0f;
            }
        }
#else
        unsigned mask = __ballot_sync(0xFFFFFFFFu, is_foreign);
        while (mask) {
            const int b = __ffs(mask) - 1;
            mask &= mask - 1;
            const int64_t frow = base + b;
            const int64_t t = frow / n_used;
            const int64_t u = frow - t * n_used;
            float * d = (float *) ((char *) dst + t * dst_nb2 + u * dst_nb1);
            for (int64_t i = lane; i < ne0; i += wave_size) {
                d[i] = 0.0f;
            }
        }
#endif
    }
}

static inline void ggml_cuda_launch_zero_foreign_rows(
        const ggml_tensor * ids, ggml_tensor * dst, int32_t lo, int32_t n_local, cudaStream_t stream) {
    const int64_t n_rows = ids->ne[0] * ids->ne[1];
    if (n_rows <= 0) {
        return;
    }
    const unsigned nblocks = (unsigned) std::min<int64_t>(256, (n_rows + 255) / 256);
    k_mmid_zero_foreign_rows<<<nblocks, 256, 0, stream>>>(
        (const int32_t *) ids->data, (float *) dst->data, dst->ne[0], ids->ne[0], ids->ne[1],
        ids->nb[0], ids->nb[1], dst->nb[1], dst->nb[2], lo, n_local);
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const bool zero_foreign = true) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;

    if (ggml_cuda_is_exl3(src0->type)) {
        GGML_ASSERT(ggml_cuda_exl3_supports_mul_mat_id(dst, /*allow_bare_probe=*/false));
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    switch (ggml_cuda_select_mmid_dispatch(dst, cc)) {
        case ggml_cuda_mmid_dispatch::EXL3_FAST:
            ggml_cuda_mul_mat_id_exl3(ctx, dst);
            return;
        case ggml_cuda_mmid_dispatch::MMVQ:
            ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
            return;
        case ggml_cuda_mmid_dispatch::MMVF:
            ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
            return;
        case ggml_cuda_mmid_dispatch::MMQ:
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            if (zero_foreign) {
                ggml_cuda_launch_zero_foreign_rows(ids, dst, 0, (int32_t) ne02, ctx.stream());
            }
            return;
        case ggml_cuda_mmid_dispatch::MMF:
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            if (zero_foreign && dst->ne[2] > 1) {
                ggml_cuda_launch_zero_foreign_rows(ids, dst, 0, (int32_t) ne02, ctx.stream());
            }
            return;
        case ggml_cuda_mmid_dispatch::SORTED:
            break;
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb2 % nb1 == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_F8_E4M3 ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    // Sentinel row index `ne_get_rows` points to a zeroed tail row in dst_sorted for masked/out-of-range slots.
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, int32_t(ne_get_rows));

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne_get_rows + 1)*ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // O(T * n_used + n_experts) 2-pass counting sort: count and scatter every valid (token, slot) pair
    // (including duplicate expert IDs within a token, matching GGML_OP_MUL_MAT_ID's per-slot contract).
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        const char * row_ptr = ids_host.data() + i12 * ids->nb[1];
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t expert_to_use = *(const int32_t *)(row_ptr + iex * ids->nb[0]);
            if (expert_to_use < 0 || expert_to_use >= ne02) {
                continue; // negative/foreign slot or out-of-range id: masked to zero sentinel row
            }
            tokens_per_expert[expert_to_use]++;
        }
    }
    std::vector<int32_t> expert_offsets(ne02, 0);
    int64_t ne_active_rows = 0;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        expert_offsets[i02] = int32_t(ne_active_rows);
        ne_active_rows += tokens_per_expert[i02];
    }
    GGML_ASSERT(ne_active_rows <= ne_get_rows);
    ids_to_sorted_host.assign(ne_get_rows, 0); // pad (foreign rows) so the buffer layout below stays fixed
    for (int64_t i12 = 0; i12 < ne12; ++i12) {
        const char * row_ptr = ids_host.data() + i12 * ids->nb[1];
        for (int64_t iex = 0; iex < n_expert_used; ++iex) {
            const int32_t expert_to_use = *(const int32_t *)(row_ptr + iex * ids->nb[0]);
            if (expert_to_use < 0 || expert_to_use >= ne02) {
                continue;
            }
            const int32_t pos = expert_offsets[expert_to_use]++;
            ids_to_sorted_host[pos] = int32_t(i12 * ne11 + iex % ne11);
            ids_from_sorted_host[i12 * n_expert_used + iex] = pos;
        }
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // When src1 has non-unit feature stride (nb10 != sizeof(float), even at T == 1) or padded token slabs
    // (ne12 > 1 && nb12 != ne11 * nb11), gather directly into src1_sorted using all three source strides.
    const bool src1_needs_strided_gather = nb10 != sizeof(float) || (ne12 > 1 && nb12 != (size_t) ne11 * nb11);
    if (src1_needs_strided_gather) {
        if (ne_active_rows > 0) {
            switch (type_src1_sorted) {
                case GGML_TYPE_F32:
                    k_gather_mmid_src1_f32<float><<<unsigned(ne_active_rows), 256, 0, stream>>>(
                        static_cast<const char *>(src1->data), ids_to_sorted, reinterpret_cast<float *>(src1_sorted.ptr),
                        ne10, ne11, ne_active_rows, nb10, nb11, nb12);
                    break;
                case GGML_TYPE_F16:
                    k_gather_mmid_src1_f32<half><<<unsigned(ne_active_rows), 256, 0, stream>>>(
                        static_cast<const char *>(src1->data), ids_to_sorted, reinterpret_cast<half *>(src1_sorted.ptr),
                        ne10, ne11, ne_active_rows, nb10, nb11, nb12);
                    break;
                case GGML_TYPE_BF16:
                    k_gather_mmid_src1_f32<nv_bfloat16><<<unsigned(ne_active_rows), 256, 0, stream>>>(
                        static_cast<const char *>(src1->data), ids_to_sorted, reinterpret_cast<nv_bfloat16 *>(src1_sorted.ptr),
                        ne10, ne11, ne_active_rows, nb10, nb11, nb12);
                    break;
                default:
                    GGML_ABORT("unsupported type_src1_sorted");
            }
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    if (ne_active_rows < ne_get_rows) {
        // Zero the extra sentinel row at index `ne_get_rows` so all masked/out-of-range slots scatter 0.0f.
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_get_rows * ne0 * ts_dst_sorted, 0, ne0 * ts_dst_sorted, stream));
    }

    const bool exl3_prefill_done =
        ggml_cuda_is_exl3(src0->type) &&
        type_src1_sorted == GGML_TYPE_F32 &&
        type_dst_sorted == GGML_TYPE_F32 &&
        ggml_cuda_mul_mat_id_exl3_prefill(
            ctx, src0, dst,
            reinterpret_cast<const float *>(src1_sorted.ptr),
            reinterpret_cast<float *>(dst_sorted.ptr),
            tokens_per_expert.data(), ne02, ne_active_rows);

    if (!exl3_prefill_done) {
    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.ne[3]    = 1;
        src0_slice.nb[2]    = src0_slice.nb[1] * (size_t) src0_slice.ne[1];
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = nullptr; // transient stack descriptor backed by src1_sorted pool: never cache in q8_cache
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        // EXL3 experts: this expert's output scale / input sign columns as the mul_mat's src[2]/src[3]
        ggml_tensor svh_slice, suh_slice;
        if (ggml_cuda_is_exl3(src0->type)) {
            GGML_ASSERT(dst->src[3] != nullptr && dst->src[4] != nullptr);
            svh_slice = *dst->src[3];
            svh_slice.ne[1] = 1;
            svh_slice.nb[1] = svh_slice.ne[0] * svh_slice.nb[0];
            svh_slice.nb[2] = svh_slice.nb[1];
            svh_slice.nb[3] = svh_slice.nb[1];
            svh_slice.data  = (char *) dst->src[3]->data + i02*dst->src[3]->nb[1];
            suh_slice = *dst->src[4];
            suh_slice.ne[1] = 1;
            suh_slice.nb[1] = suh_slice.ne[0] * suh_slice.nb[0];
            suh_slice.nb[2] = suh_slice.nb[1];
            suh_slice.nb[3] = suh_slice.nb[1];
            suh_slice.data  = (char *) dst->src[4]->data + i02*dst->src[4]->nb[1];
            dst_slice.src[0] = &src0_slice;
            dst_slice.src[1] = &src1_slice;
            dst_slice.src[2] = &svh_slice;
            dst_slice.src[3] = &suh_slice;
            dst_slice.op     = GGML_OP_MUL_MAT;
        }

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

// expert-parallel window: rewrite the routed ids into the local expert space once, then run the
// ordinary executors on a shadow node whose ids point at the remapped copy
static __global__ void k_mmid_remap_ids(const int32_t * __restrict__ ids, int32_t * __restrict__ out,
        const int64_t ne0, const int64_t ne1, const size_t nb0, const size_t nb1, const int32_t lo, const int32_t n_local) {
    const int64_t i = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (i >= ne0 * ne1) {
        return;
    }
    const int64_t i1 = i / ne0;
    const int64_t i0 = i - i1 * ne0;
    const int32_t id    = *(const int32_t *) ((const char *) ids + i1 * nb1 + i0 * nb0);
    const int32_t local = id - lo; // same mapping as ggml_mmid_expert_index (host-only inline)
    out[i] = (local < 0 || local >= n_local) ? -1 : local;
}

static void ggml_cuda_mul_mat_id_windowed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_exl3_mul_mat_id_window(dst)) {
        ggml_cuda_mul_mat_id_exl3(ctx, dst);
        return;
    }
    const ggml_tensor * ids = dst->src[2];
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    const int64_t n = ids->ne[0] * ids->ne[1];
    ggml_cuda_pool_alloc<int32_t> remapped(ctx.pool(), n);
    k_mmid_remap_ids<<<(n + 255) / 256, 256, 0, ctx.stream()>>>(
        (const int32_t *) ids->data, remapped.get(), ids->ne[0], ids->ne[1], ids->nb[0], ids->nb[1],
        ggml_mmid_window_lo(dst), ggml_mmid_window_n_local(dst));
    CUDA_CHECK(cudaGetLastError());
    ggml_tensor ids_local = *ids;
    ids_local.data      = remapped.get();
    ids_local.nb[0]     = sizeof(int32_t);
    ids_local.nb[1]     = ids->ne[0] * sizeof(int32_t);
    ids_local.nb[2]     = ids_local.nb[1] * ids->ne[1];
    ids_local.nb[3]     = ids_local.nb[2];
    ids_local.view_src  = nullptr;
    ids_local.view_offs = 0;
    ggml_tensor shadow = *dst;
    shadow.src[2] = &ids_local;
    ggml_mul_mat_id_set_expert_window(&shadow, 0, 0);
    // Windowed wrapper owns the foreign-row zeroing pass below; skip duplicate inner cleanup on MMQ/MMF.
    ggml_cuda_mul_mat_id(ctx, &shadow, /*zero_foreign=*/false);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    ggml_cuda_launch_zero_foreign_rows(ids, dst, ggml_mmid_window_lo(dst), ggml_mmid_window_n_local(dst), ctx.stream());
}

struct ggml_cuda_deferred_rel_bias_staging {
    void * r_ptr[GGML_CUDA_MAX_STREAMS] = {};
    size_t r_cap[GGML_CUDA_MAX_STREAMS] = {};
    void * s_ptr[GGML_CUDA_MAX_STREAMS] = {};
    size_t s_cap[GGML_CUDA_MAX_STREAMS] = {};
    void * kv_mm_ptr = nullptr;
    size_t kv_mm_cap = 0;
    std::vector<void *> retired; // geometrically grown old buffers retained only while captured graphs exist
    int    device = -1;
};

static std::unordered_map<ggml_backend_cuda_context *, ggml_cuda_deferred_rel_bias_staging> g_rel_bias_staging;
static std::mutex g_rel_bias_staging_mutex;

static void ggml_cuda_rel_bias_staging_release(ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_rel_bias_staging_mutex);
    auto it = g_rel_bias_staging.find(ctx);
    if (it != g_rel_bias_staging.end()) {
        if (it->second.device >= 0) {
            ggml_cuda_set_device(it->second.device);
            for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
                if (it->second.r_ptr[s]) {
                    CUDA_CHECK(cudaFree(it->second.r_ptr[s]));
                }
                if (it->second.s_ptr[s]) {
                    CUDA_CHECK(cudaFree(it->second.s_ptr[s]));
                }
            }
            if (it->second.kv_mm_ptr) {
                CUDA_CHECK(cudaFree(it->second.kv_mm_ptr));
            }
            for (void * old_ptr : it->second.retired) {
                if (old_ptr != nullptr) {
                    CUDA_CHECK(cudaFree(old_ptr));
                }
            }
        }
        g_rel_bias_staging.erase(it);
    }
}

static void ggml_cuda_rel_bias_init_kv_cache(ggml_backend_cuda_context * ctx, ggml_cuda_fattn_kv_minmax_cache & cache) {
    constexpr int SLOT_ELEMS = 4096; // 4096 int2 = 32 KiB per slot, 4 slots = 128 KiB total (supports up to 262k seq len)
    constexpr size_t TOTAL_BYTES = size_t(ggml_cuda_fattn_kv_minmax_cache::MAX_SLOTS) * SLOT_ELEMS * sizeof(int2);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(ctx->stream(), &cap_status) == cudaSuccess &&
                            cap_status != cudaStreamCaptureStatusNone);
    std::lock_guard<std::mutex> lock(g_rel_bias_staging_mutex);
    auto & st = g_rel_bias_staging[ctx];
    st.device = ctx->device;
    if (!st.kv_mm_ptr && !capturing) {
        if (ggml_cuda_device_malloc(&st.kv_mm_ptr, TOTAL_BYTES, ctx->device) == cudaSuccess) {
            st.kv_mm_cap = TOTAL_BYTES;
        }
    }
    if (st.kv_mm_ptr && st.kv_mm_cap >= TOTAL_BYTES) {
        int2 * base = (int2 *) st.kv_mm_ptr;
        for (int k = 0; k < ggml_cuda_fattn_kv_minmax_cache::MAX_SLOTS; ++k) {
            cache.slot_ptrs[k] = base + k * SLOT_ELEMS;
        }
        cache.slot_cap_elems = SLOT_ELEMS;
    }
}

static void * ggml_cuda_rel_bias_staging_ensure(
        ggml_backend_cuda_context * ctx, bool is_r, size_t nbytes, bool capturing) {
    const int sno = ctx->curr_stream_no;
    if (sno < 0 || sno >= GGML_CUDA_MAX_STREAMS) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(g_rel_bias_staging_mutex);
    auto & st = g_rel_bias_staging[ctx];
    st.device = ctx->device;
    void *& ptr = is_r ? st.r_ptr[sno] : st.s_ptr[sno];
    size_t & cap = is_r ? st.r_cap[sno] : st.s_cap[sno];
    if (cap >= nbytes && ptr != nullptr) {
        return ptr;
    }
    if (capturing) {
        return nullptr;
    }
    // Geometric growth caps cumulative retired memory to <2x final size even under monotonic growth.
    const size_t alloc_bytes = std::max(nbytes, cap > 0 ? cap * 2 : nbytes);
    size_t actual_cap = alloc_bytes;
    void * new_ptr = nullptr;
    const cudaError_t alloc_err = ggml_cuda_device_malloc(&new_ptr, alloc_bytes, ctx->device);
    if (alloc_err != cudaSuccess) {
        if (alloc_err != cudaErrorMemoryAllocation) {
            CUDA_CHECK(alloc_err);
        }
        (void) cudaGetLastError(); // consume handled geometric OOM before retrying exact size
        if (alloc_bytes == nbytes) {
            return nullptr;
        }
        const cudaError_t retry_err = ggml_cuda_device_malloc(&new_ptr, nbytes, ctx->device);
        if (retry_err != cudaSuccess) {
            if (retry_err != cudaErrorMemoryAllocation) {
                CUDA_CHECK(retry_err);
            }
            (void) cudaGetLastError();
            return nullptr;
        }
        actual_cap = nbytes;
    }
    if (ptr != nullptr) {
        bool has_live_graphs = false;
#ifdef USE_CUDA_GRAPH
        has_live_graphs = !ctx->cuda_graphs.empty();
#endif
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        has_live_graphs = has_live_graphs || !ctx->step_graph_epoch_refs.empty();
#endif
        if (has_live_graphs) {
            st.retired.push_back(ptr);
        } else {
            CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
            CUDA_CHECK(cudaFree(ptr));
        }
    }
    ptr = new_ptr;
    cap = actual_cap;
    return ptr;
}

struct ggml_cuda_deferred_rel_bias_scope {
    ggml_backend_cuda_context * ctx = nullptr;
    std::unordered_map<const ggml_tensor *, ggml_cuda_fattn_rel_bias_onfly> entries;
    ggml_cuda_fattn_kv_minmax_cache kv_cache;
    ggml_cuda_deferred_rel_bias_scope * prev = nullptr;

    explicit ggml_cuda_deferred_rel_bias_scope(ggml_backend_cuda_context * c);
    ~ggml_cuda_deferred_rel_bias_scope();
};

static thread_local ggml_cuda_deferred_rel_bias_scope * tl_rel_bias_scope = nullptr;

ggml_cuda_deferred_rel_bias_scope::ggml_cuda_deferred_rel_bias_scope(ggml_backend_cuda_context * c) : ctx(c) {
    prev = tl_rel_bias_scope;
    tl_rel_bias_scope = this;
    ggml_cuda_rel_bias_init_kv_cache(c, kv_cache);
}

ggml_cuda_deferred_rel_bias_scope::~ggml_cuda_deferred_rel_bias_scope() {
    tl_rel_bias_scope = prev;
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            if (ggml_mmid_window_n_local(dst) != 0) {
                ggml_cuda_mul_mat_id_windowed(ctx, dst);
            } else {
                ggml_cuda_mul_mat_id(ctx, dst);
            }
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT: {
            ggml_cuda_fattn_kv_minmax_cache * kv_cache =
                (tl_rel_bias_scope && tl_rel_bias_scope->ctx == &ctx) ? &tl_rel_bias_scope->kv_cache : nullptr;
            if (tl_rel_bias_scope && tl_rel_bias_scope->ctx == &ctx && dst->src[6] != nullptr) {
                auto it = tl_rel_bias_scope->entries.find(dst->src[6]);
                if (it != tl_rel_bias_scope->entries.end()) {
                    const ggml_cuda_fattn_rel_bias_onfly onfly = it->second;
                    tl_rel_bias_scope->entries.erase(it);
                    ggml_cuda_flash_attn_ext_mma_f16_rel(ctx, dst, &onfly, nullptr, nullptr, kv_cache);
                    break;
                }
            }
            if (ggml_flash_attn_ext_bias_is_indexed(dst) &&
                    ggml_cuda_flash_attn_ext_mma_f16_rel_supported(ctx.device, dst, nullptr)) {
                ggml_cuda_flash_attn_ext_mma_f16_rel(ctx, dst, nullptr, nullptr, nullptr, kv_cache);
                break;
            }
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        }
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET_TREE:
            ggml_cuda_op_gated_delta_net_tree(ctx, dst);
            break;
        case GGML_OP_SSM_CONV_TREE:
            ggml_cuda_op_ssm_conv_tree(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PARAMS:
            ggml_cuda_op_dsv4_hc_params(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_MIX:
            ggml_cuda_op_dsv4_hc_mix(ctx, dst);
            break;
        case GGML_OP_DFLASH2_CONV:
            ggml_cuda_op_dflash2_conv(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_TURBO_WHT:
            ggml_cuda_op_turbo_wht(ctx, dst);
            break;
        case GGML_OP_KQ_MASK_POS:
            ggml_cuda_op_kq_mask_pos(ctx, dst);
            break;
        case GGML_OP_HOST_FEED:
            ggml_cuda_op_host_feed(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    // Delete context first so all streams are drained and captured CUDA graphs destroyed
    // before freeing persistent/retired rel_bias staging buffers.
    delete cuda_ctx;
    ggml_cuda_rel_bias_staging_release(cuda_ctx);
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    // Async backend calls are valid independently of whichever device the
    // calling thread most recently used. This matters for background and
    // multi-device transfers that visit backends without a graph launch.
    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_land_uploads(cuda_ctx, (char *) tensor->data + offset, size);
#if !defined(GGML_USE_HIP)
    auto * buf_ctx = static_cast<ggml_backend_cuda_buffer_context *>(buf->context);
    ggml_tensor * owner = ggml_cuda_tensor_owner(tensor);
    if (tensor == owner && offset == 0 && size == ggml_nbytes(owner)) {
        buf_ctx->forget_repacked(owner->data);
    } else {
        ggml_cuda_set_device(buf_ctx->device);
        ggml_cuda_canonicalize_repacked(buf_ctx, tensor);
    }
#endif
    // host weights may hold registered fill sources: split the copy at their edges
    CUDA_CHECK(moe_zc_memcpy_h2d_async((char *) tensor->data + offset, data, size, cuda_ctx->stream()));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_bump_weight_epoch(buf);
#endif
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_land_uploads(cuda_ctx, (const char *) tensor->data + offset, size);
#if !defined(GGML_USE_HIP)
    auto * buf_ctx = static_cast<ggml_backend_cuda_buffer_context *>(buf->context);
    const ggml_tensor * owner = ggml_cuda_tensor_owner(tensor);
    if (owner != tensor &&
        buf_ctx->repacked(owner->data)) {
        ggml_cuda_set_device(buf_ctx->device);
        ggml_cuda_canonicalize_repacked(buf_ctx, const_cast<ggml_tensor *>(tensor));
    }
    if (buf_ctx->repacked(tensor->data)) {
        ggml_backend_cuda_buffer_get_tensor(buf, tensor, data, offset, size);
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_land_uploads(cuda_ctx, (char *) tensor->data + offset, n_copies * std::max(size, stride_tensor));
#if !defined(GGML_USE_HIP)
    auto * buf_ctx = static_cast<ggml_backend_cuda_buffer_context *>(buf->context);
    ggml_cuda_set_device(buf_ctx->device);
    ggml_cuda_canonicalize_repacked(buf_ctx, tensor);
#endif
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_bump_weight_epoch(buf);
#endif
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_cuda_land_uploads(cuda_ctx, (const char *) tensor->data + offset, n_copies * std::max(size, stride_tensor));
#if !defined(GGML_USE_HIP)
    auto * buf_ctx = static_cast<ggml_backend_cuda_buffer_context *>(buf->context);
    const ggml_tensor * owner = ggml_cuda_tensor_owner(tensor);
    if (owner != tensor &&
        buf_ctx->repacked(owner->data)) {
        ggml_cuda_set_device(buf_ctx->device);
        ggml_cuda_canonicalize_repacked(buf_ctx, const_cast<ggml_tensor *>(tensor));
    }
    if (buf_ctx->repacked(tensor->data)) {
        ggml_backend_cuda_buffer_get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
        return;
    }
#endif
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;
    // the upload rings are per device: wait on the source's, and complete any deferred to the destination
    if (ggml_cuda_land_uploads(cuda_ctx_dst->device, dst->data, ggml_nbytes(dst))) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    ggml_cuda_set_device(cuda_ctx_src->device);
    ggml_cuda_wait_uploads(cuda_ctx_src->stream());

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

#if !defined(GGML_USE_HIP)
    const ggml_tensor * src_owner = ggml_cuda_tensor_owner(src);
    ggml_tensor * dst_owner = ggml_cuda_tensor_owner(dst);
    if (src_owner != src &&
        buf_ctx_src->repacked(src_owner->data)) {
        ggml_cuda_set_device(buf_ctx_src->device);
        ggml_cuda_canonicalize_repacked(buf_ctx_src, const_cast<ggml_tensor *>(src));
    }
    if (dst_owner != dst) {
        ggml_cuda_set_device(buf_ctx_dst->device);
        ggml_cuda_canonicalize_repacked(buf_ctx_dst, dst);
    }
    const bool src_fp8_repacked = buf_ctx_src->humming_fp8_repacked.count(src->data) != 0;
    const bool src_marlin_q4_repacked = buf_ctx_src->marlin_q4_a32_repacked.count(src->data) != 0;
    const bool src_marlin_q8_repacked = buf_ctx_src->marlin_q8_g128_repacked.count(src->data) != 0;
    const int dst_cc = ggml_cuda_info().devices[buf_ctx_dst->device].cc;
    if (src_marlin_q4_repacked &&
        !ggml_cuda_marlin_q4_a32_supports_shape(dst->ne[1], dst->ne[0], 1, dst_cc)) {
        return false;
    }
    if (src_marlin_q8_repacked &&
        !ggml_cuda_marlin_q8_g128_supports_shape(dst->ne[1], dst->ne[0], 1, dst_cc)) {
        return false;
    }
    if ((src_fp8_repacked || src_marlin_q4_repacked || src_marlin_q8_repacked) &&
        (dst_owner != dst || src->type != dst->type || !ggml_are_same_shape(src, dst))) {
        return false;
    }
    buf_ctx_dst->forget_repacked(dst->data);
#endif

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
#if !defined(GGML_USE_HIP)
    if (src_fp8_repacked) {
        buf_ctx_dst->mark_repacked(buf_ctx_dst->humming_fp8_repacked, dst->data);
        ggml_cuda_humming_fp8_any_repacked.store(true, std::memory_order_relaxed);
    }
    if (src_marlin_q4_repacked) {
        buf_ctx_dst->mark_repacked(buf_ctx_dst->marlin_q4_a32_repacked, dst->data);
    }
    if (src_marlin_q8_repacked) {
        buf_ctx_dst->mark_repacked(buf_ctx_dst->marlin_q8_g128_repacked, dst->data);
    }
#endif
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    ggml_cuda_bump_weight_epoch(buf_dst);
#endif
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));

    GGML_UNUSED(backend);
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

// first node index >= j that is not a view or no-op, or limit (default n_nodes)
static int ggml_cuda_next_non_view(const ggml_cgraph * cgraph, int j, int limit = -1) {
    const int end = (limit < 0 || limit > cgraph->n_nodes) ? cgraph->n_nodes : limit;
    while (j < end && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        j++;
    }
    return j;
}

// t is not a graph output and has exactly one consumer
static bool ggml_cuda_single_use(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    return !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_bitset_get(cgraph->visited_hash_set.used, pos) &&
        cgraph->use_counts[pos] == 1;
}

#ifdef USE_CUDA_GRAPH
// n_tokens: set to the widest matmul batch in the graph
static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph, int device, int64_t * n_tokens) {

    bool use_cuda_graph = true;
    *n_tokens = 0;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT) {
            // Depth-mix weighted sum is MUL_MAT(SOFT_MAX [B, Q, T], CONT(TRANSPOSE(states)) [B, n_embd, T]),
            // where ne[1] is n_embd (not token count) and ne[2] is T; counting ne[1] would misclassify
            // single-token decode as wide prefill and disable CUDA graph capture.
            const bool is_depth_mix_mm =
                node->src[0] != nullptr && node->src[0]->op == GGML_OP_SOFT_MAX &&
                node->src[1] != nullptr && node->src[1]->op == GGML_OP_CONT &&
                node->src[1]->src[0] != nullptr && node->src[1]->src[0]->op == GGML_OP_TRANSPOSE;
            *n_tokens = std::max(*n_tokens, is_depth_mix_mm ? node->ne[2] : node->ne[1]);
        }

        if (node->op == GGML_OP_MUL_MAT_ID) {
            // under these conditions, the mul_mat_id operation will need to synchronize the stream, so we cannot use CUDA graphs
            // TODO: figure out a way to enable for larger batch sizes, without hurting performance
            const int cc = ggml_cuda_info().devices[device].cc;
            if (ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        // bounded f16 prefill runs a group loop with pool/reserved scratch and asserts it is not
        // captured: a graph holding such a node always runs eagerly. With GGML_CUDA_PREFILL_KV_MIB=0
        // / off the check returns at once.
        if (node->op == GGML_OP_FLASH_ATTN_EXT &&
                ggml_cuda_flash_attn_ext_bounded_prefill_applies(device, node)) {
            use_cuda_graph = false;
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs due to bounded fattn prefill\n", __func__);
#endif
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

// Captured graphs hard-code tensor shapes. Keep alternating speculative verify
// widths in separate cache entries without walking every graph node on the hot
// path. A residual collision is safe: the normal update check recaptures it.
// Graphs that can never be captured (prefill widths) share one key, so they don't fill the cache
// with an entry per split and shape that pushes the decode graphs out before they warm up.
static constexpr uint64_t ggml_cuda_graph_uncapturable_key = 0;

// prefill (optional): set when the graph is wider than ggml_cuda_graph_max_tokens
static uint64_t ggml_cuda_graph_get_key(ggml_cgraph * cgraph, int device, bool * prefill = nullptr) {
    // Reused cgraphs keep an immutable topology and uid (same contract as ggml_cuda_graph_update_required).
    // Caching by (uid, device, n_nodes, pipelined) avoids walking all ~7,000 nodes of looped models on every token
    // while keeping device-dependent compatibility decisions isolated per device.
    if (cgraph->uid != 0) {
        struct key_cache_entry {
            uint64_t uid       = 0;
            int      device    = -1;
            int      n_nodes   = 0;
            bool     pipelined = false;
            bool     wide      = false;
            uint64_t key       = 0;
        };
        static thread_local key_cache_entry cache[4] = {};
        static thread_local uint32_t next_slot = 0;
        for (int k = 0; k < 4; ++k) {
            if (cache[k].uid == cgraph->uid && cache[k].device == device &&
                    cache[k].n_nodes == cgraph->n_nodes && cache[k].pipelined == cgraph->pipelined) {
                if (prefill) {
                    *prefill = cache[k].wide;
                }
                return cache[k].key;
            }
        }
        int64_t n_tokens = 0;
        const bool compatible = ggml_cuda_graph_check_compability(cgraph, device, &n_tokens);
        const bool wide = n_tokens > ggml_cuda_graph_max_tokens;
        const uint64_t key = compatible && (!wide || cgraph->pipelined) ? ggml_cuda_graph_shape_key(cgraph) : ggml_cuda_graph_uncapturable_key;
        cache[next_slot & 3] = { cgraph->uid, device, cgraph->n_nodes, cgraph->pipelined, wide, key };
        next_slot++;
        if (prefill) {
            *prefill = wide;
        }
        return key;
    }

    int64_t n_tokens = 0;
    const bool compatible = ggml_cuda_graph_check_compability(cgraph, device, &n_tokens);
    const bool wide = n_tokens > ggml_cuda_graph_max_tokens;
    if (prefill) {
        *prefill = wide;
    }
    return compatible && (!wide || cgraph->pipelined) ? ggml_cuda_graph_shape_key(cgraph) : ggml_cuda_graph_uncapturable_key;
}

static bool ggml_cuda_graph_update_required(
        ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, uint64_t graph_key) {
    bool res = false;

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    // This context's fattn scratch buffers can move without touching any node's src[]. Check the
    // context-local epoch FIRST and unconditionally — the
    // cgraph->uid fast path right below returns early without walking nodes, and a stale-address
    // graph replayed through it is exactly the hazard this fences.
    const unsigned long long scratch_epoch_now = cuda_ctx->fattn_scratch.epoch;
    if (scratch_epoch_now != graph->fattn_scratch_epoch_at_capture) {
        graph->fattn_scratch_epoch_at_capture = scratch_epoch_now;
        res = true;
    }

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        if (!res) {
            GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
            GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
            return false;
        }
        // fattn scratch moved since this uid was captured — fall through and recapture even
        // though the ggml-level graph itself is being reused verbatim.
    }

    graph->uid = cgraph->uid;


    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));
        // Tensor object identity is not baked into the captured kernels, and a ggml graph rebuild
        // (or scheduler re-split) re-creates identical nodes at new addresses. Compare what the
        // kernels consume instead: data pointers, shapes, strides and types.
        std::fill(std::begin(prop.node.src), std::end(prop.node.src), nullptr);
        prop.node.view_src = nullptr;

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                prop.node_src_type[j]      = cgraph->nodes[i]->src[j]->type;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

// A large prefill executable holds ~100 MiB of device memory. When VRAM is fully committed (e.g. a
// MoE cache sized to free memory), trade older cached executables for this one instead of aborting.
static void ggml_cuda_graph_instantiate(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph,
        cudaGraphExec_t & instance, cudaGraph_t source) {
    bool synced = false;
    cudaError_t err;
    while ((err = cudaGraphInstantiate(&instance, source, NULL, NULL, 0)) == cudaErrorMemoryAllocation) {
        (void) cudaGetLastError();
        if (cuda_ctx->release_lru_cuda_graph_instance(graph)) {
            continue;
        }
        if (synced) {
            break;
        }
        // Executables destroyed while in flight are freed only when their launch completes.
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
        synced = true;
    }
    if (err == cudaErrorMemoryAllocation) {
        GGML_LOG_ERROR("%s: no device %d memory left for a CUDA graph executable: free some VRAM (lower -ngl/-ts on "
                       "this device, smaller -ub) or set GGML_CUDA_DISABLE_GRAPHS=1\n", __func__, cuda_ctx->device);
    }
    CUDA_CHECK(err);
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph,
        cudaGraphExec_t & instance, cudaGraph_t source) {
    if (instance == nullptr) {
        ggml_cuda_graph_instantiate(cuda_ctx, graph, instance, source);
        return;
    }
#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, source, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(instance, source, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(instance));
        instance = nullptr;
        ggml_cuda_graph_instantiate(cuda_ctx, graph, instance, source);
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only the norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
            mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    // a reshape between mul and rope only regroups rows when everything is contiguous and the weight is one row
    if (rope->src[0] != mul) {
        const ggml_tensor * shape = rope->src[0];
        const ggml_tensor * weight = mul->src[0] == rms_norm ? mul->src[1] : mul->src[0];
        if (shape->op != GGML_OP_RESHAPE || shape->src[0] != mul || shape->ne[0] != mul->ne[0] ||
                !ggml_is_contiguous(rms_norm->src[0]) || !ggml_is_contiguous(mul) || ggml_nrows(weight) != 1) {
            return false;
        }
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox/multi rope modes (offset rejected below)
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
            mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

static bool ggml_cuda_can_retain_glu_bf16(
        const ggml_cgraph * cgraph, const ggml_tensor * activation, int cc);
static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b);
static const ggml_tensor * ggml_cuda_find_bf16_projection_input(
        const ggml_cgraph * cgraph, const ggml_tensor * activation, int cc);
static const ggml_tensor * ggml_cuda_find_int8_projection_input(
        const ggml_cgraph * cgraph, const ggml_tensor * activation, int cc);

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_backend_cuda_context * cuda_ctx,
        ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    int                 cpy_idx = -1;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        cpy_idx = j;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    const ggml_tensor * rms_result = nullptr;
    const ggml_tensor * rms_gate_tensor = nullptr;

    // For the exact imported FLA prefill shape, fold the immediately following
    // per-head RMS norm and channel weight into the BF16->F32 output unpack.
    // The state scatter above and this normalized output are the only material
    // consumers of the GDN result in this pattern.
    const bool kda = gdn->src[3]->ne[0] == S_v;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (ggml_cuda_gdn_fla_ptx_supported(
            cc, kda, K > 1, S_v, H, gdn->src[0]->ne[1], n_tokens, n_seqs)) {
        int rms_idx = -1;
        for (int j = cpy_idx + 1; j < cgraph->n_nodes; ++j) {
            if (ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
                continue;
            }
            rms_idx = j;
            break;
        }
        if (rms_idx >= 0 && rms_idx + 1 < cgraph->n_nodes) {
            const ggml_tensor * rms = cgraph->nodes[rms_idx];
            const ggml_tensor * mul = cgraph->nodes[rms_idx + 1];
            const ggml_tensor * attn_view = rms->src[0];
            const ggml_tensor * weight = mul->src[0] == rms ? mul->src[1] :
                                         mul->src[1] == rms ? mul->src[0] : nullptr;
            const auto has_exact_consumers = [&](const ggml_tensor * source,
                                                  std::initializer_list<const ggml_tensor *> allowed) {
                size_t uses = 0;
                for (int j = 0; j < cgraph->n_nodes; ++j) {
                    const ggml_tensor * consumer = cgraph->nodes[j];
                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                        if (consumer->src[s] != source) {
                            continue;
                        }
                        ++uses;
                        if (std::find(allowed.begin(), allowed.end(), consumer) == allowed.end()) {
                            return false;
                        }
                    }
                }
                return uses == allowed.size();
            };
            const bool consumers_closed = attn_view != nullptr &&
                !(gdn->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                !(src->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                !(attn_view->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                !(rms->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                has_exact_consumers(gdn, { src, attn_view }) &&
                has_exact_consumers(src, { cpy }) &&
                has_exact_consumers(attn_view, { rms });
            const std::array<int64_t, GGML_MAX_DIMS> expected_attn = { S_v, H, n_tokens, n_seqs };
            if (consumers_closed && rms->op == GGML_OP_RMS_NORM && mul->op == GGML_OP_MUL && weight != nullptr &&
                    attn_view != nullptr && attn_view->op == GGML_OP_VIEW &&
                    attn_view->view_src == gdn && attn_view->view_offs == 0 &&
                    std::equal(expected_attn.begin(), expected_attn.end(), attn_view->ne) &&
                    rms->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
                    weight->type == GGML_TYPE_F32 && ggml_is_contiguous(weight) &&
                    weight->ne[0] == S_v && weight->ne[1] == 1 && weight->ne[2] == 1 && weight->ne[3] == 1 &&
                    ggml_are_same_shape(rms, mul) &&
                    ggml_is_contiguous(mul) && ggml_node_get_use_count(cgraph, rms_idx) == 1 &&
                    !ggml_cuda_tensors_overlap(rms, attn_view) &&
                    !ggml_cuda_tensors_overlap(mul, weight) &&
                    !ggml_cuda_tensors_overlap(dst, mul) &&
                    !ggml_cuda_tensors_overlap(dst, weight)) {
                fused_state_cpy.rms_weight = static_cast<const float *>(weight->data);
                fused_state_cpy.rms_output = static_cast<float *>(mul->data);
                rms_result = mul;
                memcpy(&fused_state_cpy.rms_eps, rms->op_params, sizeof(float));
                skip = rms_idx + 1 - node_idx;

                int silu_idx = rms_idx + 2;
                while (silu_idx < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[silu_idx])) {
                    ++silu_idx;
                }
                const int gated_idx = silu_idx + 1;
                if (n_tokens > 1 && gated_idx < cgraph->n_nodes) {
                    const ggml_tensor * silu = cgraph->nodes[silu_idx];
                    const ggml_tensor * gated = cgraph->nodes[gated_idx];
                    const ggml_tensor * gate = silu->src[0];
                    const bool gated_inputs =
                        (gated->src[0] == mul && gated->src[1] == silu) ||
                        (gated->src[1] == mul && gated->src[0] == silu);
                    const ggml_unary_op uop = silu->op == GGML_OP_UNARY ? ggml_get_unary_op(silu) : GGML_UNARY_OP_COUNT;
                    const bool gate_act_ok = uop == GGML_UNARY_OP_SILU || uop == GGML_UNARY_OP_SIGMOID;
                    if (gate_act_ok &&
                            gated->op == GGML_OP_MUL && gated_inputs && gate != nullptr &&
                            !(mul->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            !(silu->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            gate->type == GGML_TYPE_F32 && silu->type == GGML_TYPE_F32 &&
                            gated->type == GGML_TYPE_F32 && ggml_is_contiguous(gate) &&
                            ggml_is_contiguous(silu) && ggml_is_contiguous(gated) &&
                            ggml_are_same_shape(gate, mul) && ggml_are_same_shape(silu, mul) &&
                            ggml_are_same_shape(gated, mul) &&
                            (!ggml_cuda_tensors_overlap(gated, gate) || gated->data == gate->data) &&
                            (!ggml_cuda_tensors_overlap(silu, gate) ||
                             (silu->data == gate->data && gated->data == gate->data)) &&
                            !ggml_cuda_tensors_overlap(gated, weight) &&
                            !ggml_cuda_tensors_overlap(dst, gate) &&
                            !ggml_cuda_tensors_overlap(dst, gated) &&
                            ggml_node_get_use_count(cgraph, rms_idx + 1) == 1 &&
                            ggml_node_get_use_count(cgraph, silu_idx) == 1) {
                        fused_state_cpy.rms_gate = static_cast<const float *>(gate->data);
                        fused_state_cpy.rms_gate_bf16 = false;
                        fused_state_cpy.rms_gate_sigmoid = (uop == GGML_UNARY_OP_SIGMOID);
                        fused_state_cpy.rms_output = static_cast<float *>(gated->data);
                        rms_result = gated;
                        rms_gate_tensor = gate;
                        skip = gated_idx - node_idx;
                    }
                }
            }
        }
    }
#if !defined(GGML_USE_HIP)
    const bool gate_dst_disjoint = rms_gate_tensor == nullptr || fused_state_cpy.rms_gate_bf16 ||
        !ggml_cuda_tensors_overlap(rms_result, rms_gate_tensor);
    const ggml_tensor * int8_projection_input =
            rms_result != nullptr && fused_state_cpy.rms_gate != nullptr && !fused_state_cpy.rms_gate_sigmoid &&
            gate_dst_disjoint ?
        ggml_cuda_find_int8_projection_input(cgraph, rms_result, cc) : nullptr;
    const ggml_tensor * projection_input = int8_projection_input == nullptr &&
            rms_result != nullptr && gate_dst_disjoint ?
        ggml_cuda_find_bf16_projection_input(cgraph, rms_result, cc) : nullptr;
    if (int8_projection_input != nullptr) {
        GGML_ASSERT(int8_projection_input->data == rms_result->data);
        const size_t quantized_bytes = ggml_nelements(int8_projection_input);
        GGML_ASSERT(quantized_bytes % alignof(float) == 0);
        fused_state_cpy.rms_output_int8 = true;
        fused_state_cpy.rms_output_scale = reinterpret_cast<float *>(
            static_cast<uint8_t *>(int8_projection_input->data) + quantized_bytes);
        cuda_ctx->int8_channel_activations.insert(int8_projection_input);
    } else if (projection_input != nullptr) {
        fused_state_cpy.rms_output_bf16 = true;
        cuda_ctx->humming_bf16_activations.insert(projection_input);
    }
#endif
    return skip;
}

// gated_delta_net reads its input state through s_copy.
//
// build_rs (src/llama-graph.cpp) gathers each sequence's recurrent state out of the cache with
//   G = GET_ROWS(cache2d [D, rows], s_copy [n_seqs])  ->  RESHAPE [S_v, S_v, H, n_seqs]  ->  src[5] of the gdn
// For the Qwen3.5/3.8 GDN layers that is one 3 MiB copy per layer per ubatch, read once by the gdn. When
// the plan below accepts a (G, gdn) pair, G is not launched and the gdn launch reads row s_copy[s] of the
// cache itself (gated_delta_net.cu, input_rows + state_row_stride). The kernels read exactly the floats G
// would have copied (k_get_rows_float_vec moves int4s), at the same positions, so the output is the same
// bytes. Correct only while every one of these holds (checked per evaluation, with data pointers):
//  - the gdn is G's only consumer, through at most two zero-offset contiguous RESHAPE/VIEW nodes each read
//    only by the next (use counts, no OUTPUT flag), so nothing else ever reads G's now unwritten output;
//  - no node that runs between G and the gdn writes the cache matrix or the s_copy rows (byte ranges; this
//    also catches the allocator reusing the rows' memory in a graph that never went through graph_optimize,
//    where the rows are kept allocated until the gdn by an alloc dep), so the gdn sees what G would have seen;
//  - with n_seqs > 1 the gdn does not write the cache itself (ggml_cuda_try_gdn_cache_fusion): one
//    sequence's source row can be another sequence's snapshot row, and different blocks would race.
//    With one sequence each thread reads its state elements before it writes the same elements of any
//    snapshot row, so source row == snapshot row (a ring plane reused in place) is safe;
//  - the gdn's own output (non-fused) and the fused snapshot rows never overlap the s_copy rows;
//  - the node order is not rearranged by concurrent streams (GGML_CUDA_GRAPH_OPT): no plan is made then.
// GGML_CUDA_GDN_STATE_READ=0 turns it off; the global GGML_CUDA_DISABLE_FUSION=1 does too.
static bool ggml_cuda_gdn_state_read_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_GDN_STATE_READ");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

static int32_t ggml_cuda_gdn_state_read_uses(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    if (cgraph->use_counts == nullptr) {
        return -1;
    }
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return -1;
    }
    return cgraph->use_counts[pos];
}

// structural match (no data pointers: also runs in graph_optimize before allocation): the GET_ROWS whose
// output reaches gdn->src[5] and nothing else, or nullptr
static const ggml_tensor * ggml_cuda_gdn_state_read_source(const ggml_cgraph * cgraph, const ggml_tensor * gdn) {
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return nullptr;
    }
    const ggml_tensor * s = gdn->src[5];
    const ggml_tensor * v = gdn->src[2];
    if (s == nullptr || v == nullptr || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s)) {
        return nullptr;
    }
    const int64_t S_v    = v->ne[0];
    const int64_t H      = v->ne[1];
    const int64_t n_seqs = v->ne[3];
    const int64_t D      = S_v * S_v * H;
    if (ggml_nelements(s) != D * n_seqs) {
        return nullptr;
    }

    // view_src is the root of a view chain and view_offs is relative to it, so a zero offset on every hop
    // plus s->view_src == G below means src[5]->data == G->data
    const ggml_tensor * t = s;
    for (int hop = 0; hop < 2 && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW); ++hop) {
        if (t->src[0] == nullptr || t->view_src == nullptr || t->view_offs != 0 || !ggml_is_contiguous(t) ||
            (t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_gdn_state_read_uses(cgraph, t) != 1) {
            return nullptr;
        }
        t = t->src[0];
    }

    const ggml_tensor * G = t;
    if (s != G && s->view_src != G) {
        return nullptr;
    }
    if (G->op != GGML_OP_GET_ROWS || G->type != GGML_TYPE_F32 || G->view_src != nullptr ||
        (G->flags & GGML_TENSOR_FLAG_OUTPUT) || (G->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        ggml_cuda_gdn_state_read_uses(cgraph, G) != 1 || !ggml_is_contiguous(G) ||
        G->ne[0] != D || G->ne[1] != n_seqs || G->ne[2] != 1 || G->ne[3] != 1) {
        return nullptr;
    }
    const ggml_tensor * cache = G->src[0];
    const ggml_tensor * rows  = G->src[1];
    if (cache == nullptr || rows == nullptr || cache->type != GGML_TYPE_F32 || rows->type != GGML_TYPE_I32 ||
        cache->ne[0] != D || cache->ne[2] != 1 || cache->ne[3] != 1 ||
        cache->nb[0] != sizeof(float) || cache->nb[1] % sizeof(float) != 0 ||
        rows->ne[0] != n_seqs || rows->ne[1] != 1 || rows->ne[2] != 1 || rows->ne[3] != 1 ||
        rows->nb[0] != sizeof(int32_t)) {
        return nullptr;
    }
    return G;
}

// [begin, end) bytes a node's result occupies (the allocation size where the buffer pads it)
static void ggml_cuda_gdn_state_read_range(const ggml_tensor * t, uintptr_t & begin, uintptr_t & end) {
    begin = (uintptr_t) t->data;
    size_t size = ggml_nbytes(t);
    if (t->buffer != nullptr && t->view_src == nullptr) {
        size = std::max(size, ggml_backend_buft_get_alloc_size(t->buffer->buft, t));
    }
    end = begin + size;
}

static bool ggml_cuda_gdn_state_read_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    uintptr_t a0, a1, b0, b1;
    ggml_cuda_gdn_state_read_range(a, a0, a1);
    ggml_cuda_gdn_state_read_range(b, b0, b1);
    return a0 < b1 && b0 < a1;
}

// fills cuda_ctx->gdn_state_reads and marks the GET_ROWS nodes the evaluation skips
static void ggml_cuda_gdn_state_read_plan(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
                                          std::vector<uint8_t> & skip) {
    cuda_ctx->gdn_state_reads.clear();
    skip.clear();

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion || !ggml_cuda_gdn_state_read_enabled()) {
        return;
    }

    for (int gi = 0; gi < cgraph->n_nodes; ++gi) {
        const ggml_tensor * gdn = cgraph->nodes[gi];
        if (gdn->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        const ggml_tensor * G = ggml_cuda_gdn_state_read_source(cgraph, gdn);
        if (G == nullptr) {
            continue;
        }
        // input_rows disables the FLA PTX prefill, whose shape also lets the cache fusion fold
        // the RMS/MUL epilogue into it: leave those GDNs (prefill, the read is negligible) alone
        {
            const ggml_tensor * v = gdn->src[2];
            const int64_t S_v = v->ne[0];
            if (ggml_cuda_gdn_fla_prefill_prefix_len(ggml_cuda_info().devices[cuda_ctx->device].cc,
                    gdn->src[3]->ne[0] == S_v, ggml_get_op_params_i32(gdn, 0),
                    S_v, v->ne[1], gdn->src[0]->ne[1], v->ne[2], v->ne[3]) > 0) {
                continue;
            }
        }
        int ri = -1;
        for (int j = gi - 1; j >= 0; --j) {
            if (cgraph->nodes[j] == G) {
                ri = j;
                break;
            }
        }
        if (ri < 0 || (!skip.empty() && skip[ri])) {
            continue;
        }
        const ggml_tensor * cache = G->src[0];
        const ggml_tensor * rows  = G->src[1];
        if (cache->data == nullptr || rows->data == nullptr || gdn->data == nullptr) {
            continue;
        }

        bool ok = true;
        for (int j = ri + 1; j < gi && ok; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            ok = n->data != nullptr && !ggml_cuda_gdn_state_read_overlap(n, cache) &&
                 !ggml_cuda_gdn_state_read_overlap(n, rows);
        }
        if (!ok) {
            continue;
        }

        const int64_t n_seqs = gdn->src[2]->ne[3];
        ggml_cuda_gated_delta_net_fused_cache fused_cache;
        const int cache_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, gi, cuda_ctx, fused_cache);
        if (cache_skip > 0) {
            if (n_seqs > 1 || ggml_cuda_gdn_state_read_overlap(cgraph->nodes[gi + cache_skip], rows)) {
                continue;
            }
        }
        if (ggml_cuda_gdn_state_read_overlap(gdn, rows) || ggml_cuda_gdn_state_read_overlap(gdn, cache)) {
            continue;
        }

        if (skip.empty()) {
            skip.assign(cgraph->n_nodes, 0);
        }
        skip[ri] = 1;

        ggml_backend_cuda_context::gdn_state_read_entry e;
        e.gdn        = gdn;
        e.base       = (const float *) cache->data;
        e.rows       = (const int32_t *) rows->data;
        e.row_stride = (int64_t) (cache->nb[1] / sizeof(float));
        cuda_ctx->gdn_state_reads.push_back(e);
    }
}

// every planned gdn must have taken its rows: a skipped GET_ROWS whose reader did not would leave the state unread
static void ggml_cuda_gdn_state_read_finish(ggml_backend_cuda_context * cuda_ctx) {
    for (const auto & e : cuda_ctx->gdn_state_reads) {
        if (!e.used) {
            GGML_ABORT("gated_delta_net %s skipped its state GET_ROWS but was not launched with the cache rows",
                       e.gdn->name);
        }
    }
    cuda_ctx->gdn_state_reads.clear();
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.norm_bias       = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP|SCALE->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (node_idx < n_nodes && nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // the sum is clamped from below, or a SCALE with scale 1 adds a bias (DeepSeek-V4.1, Inkling 2)
        const ggml_tensor * denom = node_idx < n_nodes ? nodes[node_idx] : nullptr;
        const bool is_clamp = denom && denom->op == GGML_OP_CLAMP;
        const bool is_bias  = denom && denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) == 1.0f;
        if ((!is_clamp && !is_bias) || denom->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }
        args.norm_bias = is_bias;
        node_idx++;

        // DIV <- CLAMP|SCALE, RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (node_idx < n_nodes && nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

static bool ggml_cuda_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const int64_t a_start = (int64_t) a->data;
    const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
    const int64_t b_start = (int64_t) b->data;
    const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);
    return (b_start <= a_start && a_start < b_end) ||
           (a_start <= b_start && b_start < a_end);
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }

                if (ggml_cuda_tensors_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// Fused MoE gating starting at node i; with a router, node i - 1 is the router MUL_MAT feeding
// the gating op and it runs in the same launch. Returns the extra nodes consumed, or 0.
static int ggml_cuda_try_fuse_topk_moe(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
        const ggml_tensor * router) {
    const ggml_tensor *     node = cgraph->nodes[i];
    ggml_cuda_topk_moe_args args;
    if (!ggml_cuda_topk_moe_fusion(cgraph, i, args)) {
        return 0;
    }
    std::vector<ggml_op> ops;
    ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

    const ggml_tensor * logits  = node->src[0];
    ggml_tensor *       weights = nullptr;
    ggml_tensor *       ids     = nullptr;
    const ggml_tensor * bias    = nullptr;
    const ggml_tensor * clamp   = nullptr;
    const ggml_tensor * scale   = nullptr;

    if (!args.delayed_softmax) {
        int out_nodes[2];  // nodes which can't be elided

        if (args.sigmoid) {
            ops.insert(ops.end(), { GGML_OP_UNARY });
        } else if (args.sqrt_softplus) {
            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
        } else {
            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
        }
        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

        if (args.prob_bias) {
            bias = cgraph->nodes[i_probs + 2]->src[1];
            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                    GGML_OP_GET_ROWS });
            out_nodes[0] = i_probs + 4;
        } else {
            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
            out_nodes[0] = i_probs + 3;
        }
        ids = cgraph->nodes[out_nodes[0]];

        if (args.norm) {
            ops.insert(ops.end(),
                       { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_bias ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
            clamp = cgraph->nodes[i + ops.size() - 3];
        }
        if (args.scale) {
            ops.insert(ops.end(), { GGML_OP_SCALE });
            scale = cgraph->nodes[i + ops.size() - 1];
        }

        weights      = cgraph->nodes[i + ops.size() - 1];
        out_nodes[1] = i + ops.size() - 1;

        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
            // the router's activation may alias weights or ids: every block reads it before the
            // last block, which writes them, takes its ticket
            if (router) {
                ggml_cuda_op_router_topk_moe(ctx, router, weights, ids, clamp, scale, bias, args);
            } else {
                ggml_cuda_op_topk_moe(ctx, logits, weights, ids, clamp, scale, bias, args);
            }
            return ops.size() - 1;
        }
    } else if (!args.norm && !args.prob_bias && !router) {
        //special case gpt-oss, no norm, no bias.
        ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
        weights                     = cgraph->nodes[i + 5];
        ids                         = cgraph->nodes[i + 1];
        const ggml_tensor * softmax = cgraph->nodes[i + 4];

        int out_nodes[2] = { i + 1, i + 5 };
        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
            ggml_cuda_op_topk_moe(ctx, logits, weights, ids, clamp, scale, bias, args);
            return ops.size() - 1;
        }
    }
    return 0;
}

// Recognize the closed selected-KV interval structurally: the cache views can
// add metadata nodes, so the real graph need not have the fixture's node count.
static int ggml_cuda_try_ordered_attention(ggml_backend_cuda_context & ctx,
        const ggml_cgraph * graph, int first) {
    if (ggml_cuda_info().devices[ctx.device].cc != 860 || graph->nodes[first]->op != GGML_OP_GET_ROWS) return 0;
    int last = first + 1;
    for (; last < graph->n_nodes && last < first + 20; ++last) {
        const auto op = graph->nodes[last]->op;
        if (op == GGML_OP_FLASH_ATTN_EXT) break;
        if (op != GGML_OP_GET_ROWS && op != GGML_OP_VIEW && op != GGML_OP_RESHAPE &&
                op != GGML_OP_PERMUTE && op != GGML_OP_CPY && op != GGML_OP_ADD) return 0;
    }
    if (last >= graph->n_nodes || last >= first + 20 || graph->nodes[last]->op != GGML_OP_FLASH_ATTN_EXT) return 0;
    auto * out = graph->nodes[last];
    const auto * q = out->src[0];
    if (!q || q->ne[3] < 1 || q->ne[3] > 4) return 0;
    const auto kv_gather = [q](const ggml_tensor * cast) -> const ggml_tensor * {
        if (!cast || cast->op != GGML_OP_CPY || cast->src[1] != cast ||
                cast->type != GGML_TYPE_F16 || !ggml_is_contiguous(cast)) return nullptr;
        const auto * perm = cast->src[0];
        const auto * shape = perm ? perm->src[0] : nullptr;
        const auto * gather = shape ? shape->src[0] : nullptr;
        if (!perm || perm->op != GGML_OP_PERMUTE || !shape || shape->op != GGML_OP_RESHAPE ||
                !gather || gather->op != GGML_OP_GET_ROWS || gather->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(gather) || !ggml_is_contiguous(shape) ||
                shape->ne[0] != 256 || shape->ne[1] != 2 || shape->ne[2] != 2051 || shape->ne[3] != q->ne[3] ||
                perm->ne[0] != 256 || perm->ne[1] != 2051 || perm->ne[2] != 2 || perm->ne[3] != q->ne[3] ||
                perm->nb[0] != shape->nb[0] || perm->nb[1] != shape->nb[2] ||
                perm->nb[2] != shape->nb[1] || perm->nb[3] != shape->nb[3] ||
                !ggml_are_same_shape(cast, perm)) return nullptr;
        return gather;
    };
    const auto * kg = kv_gather(out->src[1]);
    const auto * vg = kv_gather(out->src[2]);
    if (kg != graph->nodes[first] || !vg || !kg->src[0] || !kg->src[1] ||
            !vg->src[0] || vg->src[1] != kg->src[1]) return 0;
    // mask = cast_f16(reshape(gathered_mask + live_bias)), live_bias 0 or -inf per slot
    const auto * cast = out->src[3];
    const auto * shape = cast ? cast->src[0] : nullptr;
    const auto * add = shape ? shape->src[0] : nullptr;
    const auto * mask2d = add ? add->src[0] : nullptr;
    const auto * live_bias = add ? add->src[1] : nullptr;
    const auto * mg = mask2d ? mask2d->src[0] : nullptr;
    if (!cast || cast->op != GGML_OP_CPY || cast->src[1] != cast || cast->type != GGML_TYPE_F16 ||
            !shape || shape->op != GGML_OP_RESHAPE || !ggml_is_contiguous(shape) ||
            !add || add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
            !mask2d || mask2d->op != GGML_OP_RESHAPE || !ggml_are_same_shape(add, mask2d) ||
            !live_bias || !ggml_are_same_shape(add, live_bias) ||
            !mg || mg->op != GGML_OP_GET_ROWS || mg->type != GGML_TYPE_F32 ||
            !mg->src[0] || !mg->src[1] || !ggml_is_contiguous(mg) ||
            !ggml_is_contiguous(cast) || !ggml_are_same_shape(cast, shape) ||
            shape->ne[0] != 2051 || shape->ne[1] != 1 || shape->ne[2] != 1 || shape->ne[3] != q->ne[3] ||
            mg->ne[0] != 1 || mg->ne[1] != 2051 || mg->ne[2] != q->ne[3] || mg->ne[3] != 1 ||
            !ggml_is_contiguous(mg->src[1]) || mg->src[1]->data != kg->src[1]->data ||
            ggml_nelements(mg->src[1]) != ggml_nelements(kg->src[1])) return 0;

    const ggml_tensor * required_nodes[] = {kg, out->src[1]->src[0]->src[0], out->src[1]->src[0], out->src[1],
        vg, out->src[2]->src[0]->src[0], out->src[2]->src[0], out->src[2], mg, mask2d, add, shape, cast};
    for (const auto * required : required_nodes) {
        if (std::find(graph->nodes + first, graph->nodes + last, required) == graph->nodes + last) return 0;
    }

    // Only materialized results (and their aliases) disappear. External-input
    // views remain valid, including host views whose consumers the scheduler
    // redirected to device copies without changing the original use counts.
    bool elided[20] = {};
    for (int i = first; i < last; ++i) {
        const auto * part = graph->nodes[i];
        if ((part->op == GGML_OP_GET_ROWS && part != kg && part != vg && part != mg) ||
                (part->op == GGML_OP_ADD && part != add) ||
                (part->op == GGML_OP_CPY && part != out->src[1] && part != out->src[2] && part != cast)) return 0;
        bool loses_data = part->op == GGML_OP_GET_ROWS || part->op == GGML_OP_CPY || part->op == GGML_OP_ADD;
        for (int j = first; j < i; ++j) {
            if (!elided[j - first]) continue;
            loses_data |= part->view_src == graph->nodes[j];
            for (auto * src : part->src) loses_data |= src == graph->nodes[j];
        }
        elided[i - first] = loses_data;
        if (!loses_data) continue;
        if (part->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) return 0;
        int internal = 0;
        for (int j = first; j <= last; ++j) {
            for (auto * src : graph->nodes[j]->src) internal += src == part;
        }
        if (internal != ggml_node_get_use_count(graph, i)) return 0;
    }
    const ggml_tensor * inputs[] = {q, kg->src[0], vg->src[0], kg->src[1], mg->src[0], live_bias};
    bool overlaps = false;
    for (const auto * source : inputs) {
        if (!source->buffer || !out->buffer) return 0;
        for (int i = first; i < last; ++i) {
            if (elided[i - first] && source == graph->nodes[i]) return 0;
        }
        overlaps |= ggml_cuda_tensors_overlap(out, source);
    }
    // Gallocr may reuse selected-ID storage after the gathers. Indexed FA still
    // reads it, so stage only the small final output when those lifetimes overlap.
    // Both the launch and copy use the pool's stream; no host synchronization or
    // global graph-allocation changes are needed.
    ggml_cuda_pool_alloc<float> staged(ctx.pool());
    ggml_tensor result = *out;
    if (overlaps) result.data = staged.alloc(ggml_nelements(out));
    if (!ggml_cuda_flash_attn_ext_ordered(ctx, &result, kg->src[0], vg->src[0], kg->src[1], mg->src[0], live_bias)) return 0;
    if (overlaps) {
        CUDA_CHECK(cudaMemcpyAsync(out->data, result.data, ggml_nbytes(out), cudaMemcpyDeviceToDevice, ctx.stream()));
    }
    return last - first;
}

// A key gather (+ reshape) read only by a lightning indexer, as the k-pool indexers gather every
// pooled key each step: skip the copy and let the indexer read the rows through the index list.
static int ggml_cuda_defer_lightning_k_gather(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int first) {
    const ggml_tensor * gather = graph->nodes[first];
    if (gather->op != GGML_OP_GET_ROWS || first + 1 >= graph->n_nodes) return 0;
    const ggml_tensor * shape = graph->nodes[first + 1];
    if (shape->op != GGML_OP_RESHAPE || shape->src[0] != gather) return 0;

    const ggml_tensor * src = gather->src[0];
    const ggml_tensor * idx = gather->src[1];
    // one index per key, each key a single row of the source
    if (gather->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I32 || !ggml_is_contiguous(idx) || !ggml_is_vector(idx) ||
            src->ne[2] != 1 || src->ne[3] != 1 ||
            shape->ne[0] != gather->ne[0] || shape->ne[1] != 1 || shape->ne[3] != 1) return 0;
    // the indexer reads 16-byte aligned rows of contiguous elements
    if (!ggml_cuda_lightning_indexer_k_type_supported(src->type) || src->nb[0] != ggml_type_size(src->type) ||
            (!ggml_is_quantized(src->type) && (src->nb[1] % 16 != 0 || (uintptr_t) src->data % 16 != 0))) return 0;

    int indexer = -1;
    for (int i = first + 2; i < graph->n_nodes && i < first + 64; ++i) {
        if (graph->nodes[i]->op == GGML_OP_LIGHTNING_INDEXER && graph->nodes[i]->src[1] == shape) {
            indexer = i;
            break;
        }
    }
    const int nodes[] = { first, first + 1, indexer };
    const ggml_op ops[] = { GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_LIGHTNING_INDEXER };
    if (indexer < 0 || !ggml_can_fuse_subgraph_ext(graph, nodes, 3, ops, &indexer, 1)) return 0;
    // nothing up to the indexer's own output may rewrite the rows or the indices, as the allocator
    // considers both dead once the skipped gather ran
    for (int i = first + 2; i <= indexer; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        if (!ggml_cuda_is_view_or_noop(node) &&
                (ggml_cuda_tensors_overlap(node, src) || ggml_cuda_tensors_overlap(node, idx))) return 0;
    }
    ctx.lightning_deferred_k.insert(gather->data);
    return 1;
}

static int32_t ggml_cuda_tensor_use_count(
        const ggml_cgraph * cgraph, const ggml_tensor * tensor) {
    const size_t hash_pos = ggml_hash_find(&cgraph->visited_hash_set, tensor);
    return hash_pos != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, hash_pos)
        ? cgraph->use_counts[hash_pos]
        : 0;
}

bool ggml_cuda_match_mmvq_post_silu(
        const ggml_cgraph * cgraph, int node_idx,
        ggml_cuda_mmvq_post_silu_fusion & fusion, bool check_memory_ranges) {
    fusion = {};
    if (node_idx < 0 ||
            !ggml_can_fuse(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY })) {
        return false;
    }
    ggml_tensor * mm = cgraph->nodes[node_idx];
    ggml_tensor * scale = cgraph->nodes[node_idx + 1];
    ggml_tensor * silu = cgraph->nodes[node_idx + 2];
    if (ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
            scale->src[0] != mm || silu->src[0] != scale) {
        return false;
    }
    const float factor = ggml_get_op_params_f32(scale, 0);
    const float bias = ggml_get_op_params_f32(scale, 1);
    uint32_t bias_bits;
    std::memcpy(&bias_bits, &bias, sizeof(bias_bits));
    if (factor != 0.25f || bias_bits != 0 || !mm->src[0] || !mm->src[1] ||
            mm->src[0]->type != GGML_TYPE_Q8_0 || mm->src[1]->type != GGML_TYPE_F32 ||
            mm->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(mm) || !ggml_is_contiguous(scale) || !ggml_is_contiguous(silu) ||
            mm->ne[1] != 1 || mm->ne[2] != 1 || mm->ne[3] != 1) {
        return false;
    }
    if (check_memory_ranges) {
        const bool mm_overlap = ggml_cuda_tensors_overlap(silu, mm);
        const bool scale_overlap = ggml_cuda_tensors_overlap(silu, scale);
        if ((mm_overlap && silu->data != mm->data) ||
                (scale_overlap && silu->data != scale->data) ||
                ggml_cuda_tensors_overlap(silu, mm->src[0]) ||
                ggml_cuda_tensors_overlap(silu, mm->src[1])) {
            return false;
        }
    }
    fusion.mm = mm;
    fusion.scale = scale;
    fusion.silu = silu;
    fusion.factor = factor;
    fusion.nodes_to_skip = 2;
    return true;
}

bool ggml_cuda_match_hc_grouped_rms(
        const ggml_cgraph * cgraph, int node_idx,
        ggml_cuda_hc_grouped_rms_fusion & fusion, bool check_memory_ranges) {
    fusion = {};
    if (node_idx < 0 || !ggml_can_fuse_subgraph(cgraph, node_idx,
            { GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL }, { node_idx + 2 })) {
        return false;
    }

    ggml_tensor * rms = cgraph->nodes[node_idx];
    ggml_tensor * reshape = cgraph->nodes[node_idx + 1];
    ggml_tensor * mul = cgraph->nodes[node_idx + 2];
    if (!rms->src[0] || reshape->src[0] != rms || reshape->view_src != rms ||
            reshape->view_offs != 0 || mul->src[0] != reshape || !mul->src[1]) {
        return false;
    }
    ggml_tensor * src = rms->src[0];
    ggml_tensor * gamma = mul->src[1];
    float eps = 0.0f;
    std::memcpy(&eps, rms->op_params, sizeof(eps));
    const int64_t ncols = src->ne[0];
    const int64_t hc = src->ne[1];
    const int64_t nt = src->ne[2];
    if (!(eps >= 0.0f) || src->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 ||
            reshape->type != GGML_TYPE_F32 || gamma->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32 || ncols <= 0 || hc <= 1 || nt <= 0 || src->ne[3] != 1 ||
            rms->ne[0] != ncols || rms->ne[1] != hc || rms->ne[2] != nt || rms->ne[3] != 1 ||
            reshape->ne[0] != ncols*hc || reshape->ne[1] != nt ||
            reshape->ne[2] != 1 || reshape->ne[3] != 1 ||
            gamma->ne[0] != ncols*hc || gamma->ne[1] != 1 ||
            gamma->ne[2] != 1 || gamma->ne[3] != 1 ||
            !ggml_are_same_shape(reshape, mul) ||
            !ggml_is_contiguous_rows(src) || !ggml_is_contiguous(rms) ||
            !ggml_is_contiguous(reshape) || !ggml_is_contiguous(gamma) ||
            !ggml_is_contiguous(mul)) {
        return false;
    }
    if (check_memory_ranges) {
        const bool rms_overlap = ggml_cuda_tensors_overlap(mul, rms);
        const bool reshape_overlap = ggml_cuda_tensors_overlap(mul, reshape);
        if ((rms_overlap && mul->data != rms->data) ||
                (reshape_overlap && mul->data != reshape->data) ||
                ggml_cuda_tensors_overlap(mul, src) ||
                ggml_cuda_tensors_overlap(mul, gamma)) {
            return false;
        }
    }
    fusion.rms = rms;
    fusion.reshape = reshape;
    fusion.gamma = gamma;
    fusion.dst = mul;
    fusion.nodes_to_skip = 2;
    return true;
}

#ifdef GGML_CUDA_HC_GROUPED_RMS_TEST_INSTRUMENTATION
static std::atomic<uint64_t> ggml_cuda_hc_grouped_rms_test_dispatches{0};
static std::atomic<uint64_t> ggml_cuda_hc_grouped_rms_test_nodes_skipped{0};

static void ggml_cuda_hc_grouped_rms_test_stats_reset() {
    ggml_cuda_hc_grouped_rms_test_dispatches.store(0, std::memory_order_relaxed);
    ggml_cuda_hc_grouped_rms_test_nodes_skipped.store(0, std::memory_order_relaxed);
}

static void ggml_cuda_hc_grouped_rms_test_stats_get(uint64_t * dispatches, uint64_t * nodes_skipped) {
    *dispatches = ggml_cuda_hc_grouped_rms_test_dispatches.load(std::memory_order_relaxed);
    *nodes_skipped = ggml_cuda_hc_grouped_rms_test_nodes_skipped.load(std::memory_order_relaxed);
}
#endif

#ifdef GGML_CUDA_HC_COMBINE_TEST_INSTRUMENTATION
static std::atomic<uint64_t> ggml_cuda_hc_combine_test_dispatches{0};
static std::atomic<uint64_t> ggml_cuda_hc_combine_test_nodes_skipped{0};

static void ggml_cuda_hc_combine_test_stats_reset() {
    ggml_cuda_hc_combine_test_dispatches.store(0, std::memory_order_relaxed);
    ggml_cuda_hc_combine_test_nodes_skipped.store(0, std::memory_order_relaxed);
}

static void ggml_cuda_hc_combine_test_stats_get(uint64_t * dispatches, uint64_t * nodes_skipped) {
    *dispatches = ggml_cuda_hc_combine_test_dispatches.load(std::memory_order_relaxed);
    *nodes_skipped = ggml_cuda_hc_combine_test_nodes_skipped.load(std::memory_order_relaxed);
}
#endif

#ifdef GGML_CUDA_Q8_POST_SILU_TEST_INSTRUMENTATION
static std::atomic<uint64_t> ggml_cuda_q8_post_silu_test_dispatches{0};
static std::atomic<uint64_t> ggml_cuda_q8_post_silu_test_nodes_skipped{0};

static void ggml_cuda_q8_post_silu_test_graph_stats_reset() {
    ggml_cuda_q8_post_silu_test_dispatches.store(0, std::memory_order_relaxed);
    ggml_cuda_q8_post_silu_test_nodes_skipped.store(0, std::memory_order_relaxed);
}

static void ggml_cuda_q8_post_silu_test_graph_stats_get(uint64_t * dispatches, uint64_t * nodes_skipped) {
    *dispatches = ggml_cuda_q8_post_silu_test_dispatches.load(std::memory_order_relaxed);
    *nodes_skipped = ggml_cuda_q8_post_silu_test_nodes_skipped.load(std::memory_order_relaxed);
}
#endif

#ifdef GGML_CUDA_HC_STREAM_MEAN_TEST_INSTRUMENTATION
static std::atomic<uint64_t> ggml_cuda_hc_stream_mean_test_dispatches{0};
static std::atomic<uint64_t> ggml_cuda_hc_stream_mean_test_nodes_skipped{0};

static void ggml_cuda_hc_stream_mean_test_stats_reset() {
    ggml_cuda_hc_stream_mean_test_dispatches.store(0, std::memory_order_relaxed);
    ggml_cuda_hc_stream_mean_test_nodes_skipped.store(0, std::memory_order_relaxed);
}

static void ggml_cuda_hc_stream_mean_test_stats_get(uint64_t * dispatches, uint64_t * nodes_skipped) {
    *dispatches = ggml_cuda_hc_stream_mean_test_dispatches.load(std::memory_order_relaxed);
    *nodes_skipped = ggml_cuda_hc_stream_mean_test_nodes_skipped.load(std::memory_order_relaxed);
}
#endif
bool ggml_cuda_match_hc_stream_mean(
        const ggml_cgraph * cgraph, int node_idx,
        ggml_cuda_hc_stream_mean_fusion & fusion, bool check_memory_ranges) {
    fusion = {};
    if (node_idx < 0 || node_idx >= cgraph->n_nodes || cgraph->nodes[node_idx]->op != GGML_OP_ADD) {
        return false;
    }

    // This edge is distinctive and cheap to reject. Avoid scanning ahead for
    // every unrelated ADD in the graph.
    const ggml_tensor * first_add = cgraph->nodes[node_idx];
    if (!first_add->src[0] || first_add->src[0]->op != GGML_OP_CONT ||
            !first_add->src[0]->src[0] || first_add->src[0]->src[0]->op != GGML_OP_VIEW ||
            !first_add->src[1] || first_add->src[1]->op != GGML_OP_VIEW) {
        return false;
    }

    const ggml_tensor * adds[3] = {};
    int n_adds = 0;
    ggml_tensor * scale = nullptr;
    int scale_idx = -1;
    const int end = std::min(cgraph->n_nodes, node_idx + 7);
    for (int i = node_idx; i < end; ++i) {
        ggml_tensor * tensor = cgraph->nodes[i];
        if (tensor->op == GGML_OP_ADD) {
            if (n_adds == 3 || scale) {
                return false;
            }
            adds[n_adds] = tensor;
            ++n_adds;
        } else if (tensor->op == GGML_OP_SCALE) {
            if (scale || n_adds != 3) {
                return false;
            }
            scale = tensor;
            scale_idx = i;
            break;
        } else if (tensor->op != GGML_OP_VIEW) {
            return false;
        }
    }
    if (n_adds != 3 || !scale || adds[0] != cgraph->nodes[node_idx] ||
            adds[1]->src[0] != adds[0] || adds[2]->src[0] != adds[1] || scale->src[0] != adds[2]) {
        return false;
    }

    const ggml_tensor * stream0 = adds[0]->src[0];
    const ggml_tensor * views[4] = {
        stream0 ? stream0->src[0] : nullptr,
        adds[0]->src[1], adds[1]->src[1], adds[2]->src[1],
    };
    if (!stream0 || stream0->op != GGML_OP_CONT || !views[0] || !views[0]->view_src) {
        return false;
    }
    const ggml_tensor * base = views[0]->view_src;
    const int64_t n_embd = stream0->ne[0];
    const int64_t nt = stream0->ne[1];
    const bool base_3d = base->ne[0] == n_embd && base->ne[1] == 4 && base->ne[2] == nt && base->ne[3] == 1;
    const bool base_2d = base->ne[0] == 4*n_embd && base->ne[1] == nt && base->ne[2] == 1 && base->ne[3] == 1;
    const size_t base_token_stride = base_2d ? base->nb[1] : base->nb[2];
    const float scale_bias = ggml_get_op_params_f32(scale, 1);
    uint32_t scale_bias_bits;
    static_assert(sizeof(scale_bias_bits) == sizeof(scale_bias));
    std::memcpy(&scale_bias_bits, &scale_bias, sizeof(scale_bias_bits));
    if (n_embd <= 0 || nt <= 0 || nt > 65535 || base->type != GGML_TYPE_F32 || !ggml_is_contiguous(base) ||
            (!base_3d && !base_2d) ||
            stream0->type != GGML_TYPE_F32 || !ggml_is_contiguous(stream0) ||
            stream0->ne[2] != 1 || stream0->ne[3] != 1 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) ||
            !ggml_are_same_shape(stream0, scale) ||
            ggml_get_op_params_f32(scale, 0) != 0.25f || scale_bias_bits != 0) {
        return false;
    }

    for (int c = 0; c < 4; ++c) {
        const ggml_tensor * view = views[c];
        if (!view || view->op != GGML_OP_VIEW || view->view_src != base ||
                view->view_offs != (size_t) c*n_embd*sizeof(float) ||
                view->type != GGML_TYPE_F32 || view->ne[0] != n_embd || view->ne[1] != nt ||
                view->ne[2] != 1 || view->ne[3] != 1 ||
                view->nb[0] != sizeof(float) || view->nb[1] != base_token_stride ||
                (view->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ggml_cuda_tensor_use_count(cgraph, view) != 1) {
            return false;
        }
    }
    if (stream0->src[0] != views[0] || ggml_cuda_tensor_use_count(cgraph, stream0) != 1) {
        return false;
    }

    for (int a = 0; a < 3; ++a) {
        if (adds[a]->type != GGML_TYPE_F32 || !ggml_is_contiguous(adds[a]) ||
                !ggml_are_same_shape(adds[a], stream0) ||
                (adds[a]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                (adds[a]->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ggml_cuda_tensor_use_count(cgraph, adds[a]) != 1) {
            return false;
        }
    }
    if ((scale->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    for (int i = node_idx; i <= scale_idx; ++i) {
        const ggml_tensor * tensor = cgraph->nodes[i];
        bool known = tensor == scale;
        for (int a = 0; a < 3; ++a) {
            known |= tensor == adds[a];
        }
        for (int c = 0; c < 4; ++c) {
            known |= tensor == views[c];
        }
        if (!known || (tensor != scale && (tensor->flags & GGML_TENSOR_FLAG_OUTPUT) != 0)) {
            return false;
        }
    }

    if (check_memory_ranges) {
        const bool stream0_overlap = ggml_cuda_tensors_overlap(scale, stream0);
        if ((stream0_overlap && scale->data != stream0->data) ||
                ggml_cuda_tensors_overlap(scale, views[1]) ||
                ggml_cuda_tensors_overlap(scale, views[2]) ||
                ggml_cuda_tensors_overlap(scale, views[3])) {
            return false;
        }
    }

    fusion.streams[0] = stream0;
    fusion.streams[1] = views[1];
    fusion.streams[2] = views[2];
    fusion.streams[3] = views[3];
    fusion.dst = scale;
    fusion.nodes_to_skip = scale_idx - node_idx;
    return true;
}

bool ggml_cuda_match_hc_combine(
        const ggml_cgraph * cgraph, int node_idx,
        ggml_cuda_hc_combine_fusion & fusion, bool check_memory_ranges) {
    fusion = {};
    if (node_idx < 0 || node_idx >= cgraph->n_nodes) {
        return false;
    }

    // The two independent input branches may be scheduled in either order. Scan
    // only the bounded fusion window, then prove the topology from tensor links.
    if (cgraph->nodes[node_idx]->op != GGML_OP_SCALE) {
        return false;
    }
    const ggml_tensor * scales[2] = {};
    int scale_idx[2] = {};
    int n_scales = 0;
    const ggml_tensor * sigmoid = nullptr;
    const ggml_tensor * repeat = nullptr;
    const ggml_tensor * mul = nullptr;
    ggml_tensor * add = nullptr;
    int sigmoid_idx = -1;
    int repeat_idx = -1;
    int mul_idx = -1;
    int add_idx = -1;
    const int end = std::min(cgraph->n_nodes, node_idx + 8);
    for (int i = node_idx; i < end; ++i) {
        const ggml_tensor * tensor = cgraph->nodes[i];
        switch (tensor->op) {
            case GGML_OP_SCALE:
                if (n_scales == 2) {
                    return false;
                }
                scales[n_scales] = tensor;
                scale_idx[n_scales++] = i;
                break;
            case GGML_OP_UNARY:
                if (sigmoid) {
                    return false;
                }
                sigmoid = tensor;
                sigmoid_idx = i;
                break;
            case GGML_OP_REPEAT:
                if (repeat) {
                    return false;
                }
                repeat = tensor;
                repeat_idx = i;
                break;
            case GGML_OP_MUL:
                if (mul) {
                    return false;
                }
                mul = tensor;
                mul_idx = i;
                break;
            case GGML_OP_ADD:
                add = cgraph->nodes[i];
                add_idx = i;
                i = end;
                break;
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
                break;
            default:
                return false;
        }
    }
    if (n_scales != 2 || !sigmoid || !mul || !add) {
        return false;
    }

    const ggml_tensor * scale_in = nullptr;
    const ggml_tensor * scale_out = nullptr;
    int scale_in_idx = -1;
    int scale_out_idx = -1;
    for (int s = 0; s < 2; ++s) {
        if (sigmoid->src[0] == scales[s]) {
            scale_in = scales[s];
            scale_in_idx = scale_idx[s];
        }
        if (scales[s]->src[0] == sigmoid) {
            scale_out = scales[s];
            scale_out_idx = scale_idx[s];
        }
    }

    if (!scale_in || !scale_out || ggml_get_unary_op(sigmoid) != GGML_UNARY_OP_SIGMOID) {
        return false;
    }

    const ggml_tensor * weights_view = nullptr;
    const ggml_tensor * mul_repeat = nullptr;
    if (mul->src[0] && mul->src[0]->op == GGML_OP_REPEAT) {
        mul_repeat = mul->src[0];
        weights_view = mul->src[1];
    } else if (mul->src[1] && mul->src[1]->op == GGML_OP_REPEAT) {
        mul_repeat = mul->src[1];
        weights_view = mul->src[0];
    } else {
        return false;
    }
    if (repeat && repeat != mul_repeat) {
        return false;
    }
    repeat = mul_repeat;
    if (repeat_idx < 0) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i] == repeat) {
                repeat_idx = i;
                break;
            }
        }
    }
    if (repeat_idx < 0) {
        return false;
    }
    const ggml_tensor * residual = nullptr;
    if (add->src[0] == mul) {
        residual = add->src[1];
    } else if (add->src[1] == mul) {
        residual = add->src[0];
    } else {
        return false;
    }

    const ggml_tensor * block_view = repeat->src[0];
    if (!block_view || block_view->op != GGML_OP_RESHAPE || !block_view->src[0] ||
            !weights_view || weights_view->op != GGML_OP_RESHAPE ||
            weights_view->src[0] != scale_out) {
        return false;
    }
    const ggml_tensor * block = block_view->src[0];
    const ggml_tensor * inject = scale_in->src[0];
    if (!inject) {
        return false;
    }

    const int64_t n_embd = residual->ne[0];
    const int64_t hc = residual->ne[1];
    const int64_t nt = residual->ne[2];
    if (n_embd <= 0 || hc <= 0 || hc > 65535 || nt <= 0 || nt > 65535 || residual->ne[3] != 1 ||
            inject->ne[0] != hc || inject->ne[1] != nt ||
            inject->ne[2] != 1 || inject->ne[3] != 1 ||
            block->ne[0] != n_embd || block->ne[1] != nt ||
            block->ne[2] != 1 || block->ne[3] != 1 ||
            block_view->ne[0] != n_embd || block_view->ne[1] != 1 ||
            block_view->ne[2] != nt || block_view->ne[3] != 1 ||
            weights_view->ne[0] != 1 || weights_view->ne[1] != hc ||
            weights_view->ne[2] != nt || weights_view->ne[3] != 1 ||
            !ggml_are_same_shape(repeat, residual) ||
            !ggml_are_same_shape(mul, residual) ||
            !ggml_are_same_shape(add, residual)) {
        return false;
    }

    const ggml_tensor * tensors[] = {
        residual, block, inject, scale_in, sigmoid, scale_out,
        block_view, repeat, weights_view, mul, add,
    };
    for (const ggml_tensor * tensor : tensors) {
        if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor)) {
            return false;
        }
    }

    if (ggml_get_op_params_f32(scale_in, 0) != 1.0f / (float) hc ||
            ggml_get_op_params_f32(scale_in, 1) != 0.0f ||
            ggml_get_op_params_f32(scale_out, 0) != 2.0f ||
            ggml_get_op_params_f32(scale_out, 1) != 0.0f) {
        return false;
    }

    const int exec_idx[] = { scale_in_idx, sigmoid_idx, scale_out_idx, repeat_idx, mul_idx };
    for (const int idx : exec_idx) {
        if (idx < node_idx) {
            continue;
        }
        const ggml_tensor * tensor = cgraph->nodes[idx];
        if ((tensor->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                (tensor->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ggml_node_get_use_count(cgraph, idx) != 1) {
            return false;
        }
    }
    if ((add->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            ggml_cuda_tensor_use_count(cgraph, weights_view) != 1) {
        return false;
    }
    if (repeat_idx >= node_idx && ggml_cuda_tensor_use_count(cgraph, block_view) != 1) {
        return false;
    }

    for (int n = node_idx; n <= add_idx; ++n) {
        const ggml_tensor * tensor = cgraph->nodes[n];
        bool is_exec = false;
        for (const int idx : exec_idx) {
            is_exec |= n == idx;
        }
        is_exec |= n == add_idx;
        if (!is_exec) {
            if ((tensor->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                    (tensor != block_view && tensor != weights_view)) {
                return false;
            }
        }
    }

    if (check_memory_ranges) {
        const bool residual_overlap = ggml_cuda_tensors_overlap(add, residual);
        // In the normal Qwen schedule REPEAT is materialized before SCALE.
        // The allocator may then reuse the compact block allocation for inject;
        // extending the compact block lifetime into this fusion would read the
        // overwritten injection values. Consume the materialized repeat there.
        const bool use_repeated_block = repeat_idx < node_idx;
        const ggml_tensor * block_input = use_repeated_block ? repeat : block;
        if ((residual_overlap && add->data != residual->data) ||
                ggml_cuda_tensors_overlap(add, block_input) ||
                ggml_cuda_tensors_overlap(add, inject) ||
                (!use_repeated_block && ggml_cuda_tensors_overlap(block, inject))) {
            return false;
        }
    }

    fusion.residual = residual;
    fusion.block = block;
    fusion.repeated = repeat;
    fusion.inject = inject;
    fusion.dst = add;
    fusion.use_repeated_block = repeat_idx < node_idx;
    fusion.nodes_to_skip = add_idx - node_idx;
    return true;
}

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_reshape_rope_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE };

    if (is_equal(rms_norm_mul_reshape_rope_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 3];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        // fused rms_norm+mul only supports F32
        if (rms_norm->src[0]->type != GGML_TYPE_F32 ||
            rms_norm->type != GGML_TYPE_F32) {
            return false;
        }

        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous_rows(rms_norm->src[0]) || !ggml_is_contiguous(scale)) {
            return false;
        }

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        const int output = node_idx + 1;
        return bias == 0.0f && scale->type == GGML_TYPE_F32 &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, 2, &output, 1);
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        const bool simple_rows = ggml_is_contiguous_1(other) && ggml_is_contiguous_1(unary->src[0]);
        const bool strided_rows = ggml_is_contiguous_rows(other) && ggml_is_contiguous_rows(unary->src[0]);
        if ((!simple_rows && !strided_rows) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// try and fuse nodes and return the number of nodes to skip
static bool ggml_cuda_all_consumers_use_cached_bf16(
        const ggml_cgraph * cgraph, int first_consumer, const ggml_tensor * activation, int cc) {
    if ((activation->flags & GGML_TENSOR_FLAG_OUTPUT) || activation->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(activation)) {
        return false;
    }
    bool found = false;
    for (int j = first_consumer; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * consumer = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (consumer->src[s] != activation) {
                continue;
            }
            found = true;
            if (consumer->op != GGML_OP_MUL_MAT || s != 1 || consumer->src[0] == nullptr) {
                return false;
            }
            const ggml_tensor * weight = consumer->src[0];
            const bool bf16_cublas = consumer->src[2] == nullptr && weight->type == GGML_TYPE_BF16 &&
                ggml_is_contiguous(weight) && weight->ne[0] == activation->ne[0];
            const bool q4_marlin = consumer->src[2] == nullptr && ggml_cuda_marlin_q4_a32_enabled() &&
                weight->type == GGML_TYPE_Q4_A32 &&
                ggml_cuda_marlin_q4_a32_is_repacked(weight) &&
                ggml_cuda_marlin_q4_a32_supports_shape(
                    weight->ne[1], weight->ne[0], activation->ne[1], cc);
            const bool i8_channel = cc >= GGML_CUDA_CC_AMPERE && weight->ne[0] % 8 == 0 &&
                ggml_cuda_int8_channel_supports(
                    weight, activation, consumer->src[2], consumer, cc);
            if (!bf16_cublas && !q4_marlin && !i8_channel) {
                return false;
            }
        }
    }
    return found;
}

#if !defined(GGML_USE_HIP)
static bool ggml_cuda_cublas_bf16_compute_ok(int cc, const ggml_tensor * consumer) {
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || !ampere_mma_available(cc) || !fast_bf16_hardware_available(cc)) {
        return false;
    }
    if ((ggml_prec) ggml_get_op_params_i32(consumer, 0) == GGML_PREC_F32) {
        return false;
    }
    const char * env_c = std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr && env_c[0] != '\0') {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(static_cast<unsigned char>(c));
        }
        if (env_cpp == "f32" || env_cpp == "fp32" || env_cpp == "f16" || env_cpp == "fp16") {
            return false;
        }
    }
    return true;
}
#endif

static bool ggml_cuda_can_retain_glu_bf16(
        const ggml_cgraph * cgraph, const ggml_tensor * activation, int cc) {
#if defined(GGML_USE_HIP)
    GGML_UNUSED(cgraph);
    GGML_UNUSED(activation);
    GGML_UNUSED(cc);
    return false;
#else
    if ((activation->flags & GGML_TENSOR_FLAG_OUTPUT) || activation->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(activation)) {
        return false;
    }

    const ggml_tensor * consumer = nullptr;
    int source_slot = -1;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * candidate = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (candidate->src[s] != activation) {
                continue;
            }
            if (consumer != nullptr) {
                return false;
            }
            consumer = candidate;
            source_slot = s;
        }
    }
    if (consumer == nullptr || source_slot != 1 || consumer->op != GGML_OP_MUL_MAT ||
            consumer->src[0] == nullptr ||
            consumer->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(consumer->src[0]) || !ggml_is_contiguous(consumer) ||
            consumer->src[0]->ne[0] != activation->ne[0]) {
        return false;
    }
    const ggml_tensor * weight = consumer->src[0];
    // BF16 cuBLAS GEMM consumes retained BF16 activations directly for prefill batches (T >= 128)
    // and at the Qwen3.8 FFN width (17408).
    if (weight->type == GGML_TYPE_BF16) {
        return consumer->src[2] == nullptr && consumer->src[3] == nullptr &&
            ggml_cuda_cublas_bf16_compute_ok(cc, consumer) &&
            ggml_cuda_bf16_standalone_act_type(cc, WARP_SIZE, consumer) == GGML_TYPE_BF16 &&
            (activation->ne[0] == 17408 ||
             (activation->ne[1] >= 128 && activation->ne[2] == 1 && activation->ne[3] == 1 &&
              weight->ne[2] == 1 && weight->ne[3] == 1) ||
             (cc == GGML_CUDA_CC_BLACKWELL && activation->ne[1] >= 4 &&
              activation->ne[2] == 1 && activation->ne[3] == 1 &&
              weight->ne[2] == 1 && weight->ne[3] == 1 &&
              weight->ne[0] >= 1024 && weight->ne[1] >= 1024 && weight->ne[1] < 32768));
    }
    if (weight->type == GGML_TYPE_I8) {
        return activation->ne[0] == 17408 && cc >= GGML_CUDA_CC_AMPERE && weight->ne[0] % 8 == 0 &&
            ggml_cuda_int8_channel_supports(weight, activation, consumer->src[2], consumer, cc);
    }
    // A Marlin consumer reads BF16 input for every contract it serves; the
    // same predicate gates its dispatch, so the retained activation cannot
    // reach a canonical executor.
    if (weight->type == GGML_TYPE_Q4_A32) {
        return ggml_cuda_marlin_q4_a32_is_repacked(weight) &&
            ggml_cuda_marlin_q4_a32_accepts_mul_mat(weight, activation, consumer->src[2], consumer, cc);
    }
    if (weight->type == GGML_TYPE_Q8_0_G128) {
        static const bool disable = std::getenv("GGML_CUDA_DISABLE_MARLIN_Q8_RETAIN") != nullptr;
        return !disable && ggml_cuda_marlin_q8_g128_is_repacked(weight) &&
            ggml_cuda_marlin_q8_g128_accepts_mul_mat(weight, activation, consumer->src[2], consumer, cc);
    }
    return false;
#endif
}

static const ggml_tensor * ggml_cuda_find_bf16_projection_input(
        const ggml_cgraph * cgraph, const ggml_tensor * activation, int cc) {
    const ggml_tensor * current = activation;
    for (int depth = 0; depth < 4; ++depth) {
        if ((current->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return nullptr;
        }
        if (ggml_cuda_can_retain_glu_bf16(cgraph, current, cc)) {
            return current;
        }

        const ggml_tensor * consumer = nullptr;
        int source_slot = -1;
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * candidate = cgraph->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (candidate->src[s] != current) {
                    continue;
                }
                if (consumer != nullptr) {
                    return nullptr;
                }
                consumer = candidate;
                source_slot = s;
            }
        }
        if (consumer == nullptr || source_slot != 0 ||
                consumer->op != GGML_OP_RESHAPE ||
                consumer->data != current->data ||
                consumer->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(consumer) ||
                ggml_nelements(consumer) != ggml_nelements(current)) {
            return nullptr;
        }
        current = consumer;
    }
    return nullptr;
}

static const ggml_tensor * ggml_cuda_find_int8_projection_input(
        const ggml_cgraph * cgraph, const ggml_tensor * activation, int cc) {
    const ggml_tensor * current = activation;
    for (int depth = 0; depth < 4; ++depth) {
        if ((current->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
            return nullptr;
        }
        const ggml_tensor * consumer = nullptr;
        int source_slot = -1;
        for (int j = 0; j < cgraph->n_nodes; ++j) {
            const ggml_tensor * candidate = cgraph->nodes[j];
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                if (candidate->src[s] != current) {
                    continue;
                }
                if (consumer != nullptr) {
                    return nullptr;
                }
                consumer = candidate;
                source_slot = s;
            }
        }
        if (consumer == nullptr) {
            return nullptr;
        }
        if (source_slot == 1 && consumer->op == GGML_OP_MUL_MAT &&
                consumer->src[0] != nullptr && consumer->src[0]->type == GGML_TYPE_I8 &&
                ggml_cuda_int8_channel_supports(
                    consumer->src[0], current, consumer->src[2], consumer, cc)) {
            return current;
        }
        if (source_slot != 0 || consumer->op != GGML_OP_RESHAPE ||
                consumer->data != current->data || consumer->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(consumer) ||
                ggml_nelements(consumer) != ggml_nelements(current)) {
            return nullptr;
        }
        current = consumer;
    }
    return nullptr;
}

#if !defined(GGML_USE_HIP)
static void ggml_cuda_prepare_q8_activation_reuse(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int node_index) {
    const ggml_tensor * node = cgraph->nodes[node_index];
    if (node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr || node->src[1] == nullptr ||
            node->src[0]->type != GGML_TYPE_Q8_0_G128 || node->src[1]->type != GGML_TYPE_F32 ||
            node->src[2] != nullptr) {
        return;
    }

    const ggml_tensor * activation = node->src[1];
    if (cuda_ctx->mmq_q8_reuse_requests.count(activation) != 0) {
        return;
    }
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (ggml_cuda_marlin_q8_g128_enabled() &&
            ggml_cuda_marlin_q8_g128_is_repacked(node->src[0]) &&
            ggml_cuda_marlin_q8_g128_supports_shape(
                node->src[0]->ne[1], node->src[0]->ne[0], activation->ne[1], cc)) {
        return;
    }
    if (!ggml_cuda_should_use_mmq(node->src[0]->type, cc, activation->ne[1], /*n_experts=*/0)) {
        return;
    }
    std::array<int, 3> consumers{};
    int n_consumers = 0;
    for (int j = 0; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * candidate = cgraph->nodes[j];
        bool uses_activation = false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (candidate->src[s] == activation) {
                if (uses_activation || s != 1 || candidate->op != GGML_OP_MUL_MAT ||
                        candidate->src[0] == nullptr || candidate->src[0]->type != GGML_TYPE_Q8_0_G128 ||
                        candidate->src[2] != nullptr || candidate->type != GGML_TYPE_F32 ||
                        candidate->src[0]->ne[0] != node->src[0]->ne[0] || n_consumers == 3) {
                    return;
                }
                uses_activation = true;
                consumers[n_consumers++] = j;
            }
        }
    }

    if (n_consumers != 3 || consumers[0] != node_index) {
        return;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(
                cgraph, node_index, consumers[2] - node_index + 1, consumers.data(), n_consumers)) {
        return;
    }
    cuda_ctx->mmq_q8_reuse_requests.emplace(activation, n_consumers);
}

#endif

// Gated key pooling: ADD (gate + ape) -> CONT(permute) -> SOFT_MAX over the pool axis ->
// MUL with CONT(permute(key)) -> SUM_ROWS, views in between, as one kernel.
// Returns the number of extra nodes consumed, 0 when the pattern does not match.
static int ggml_cuda_try_fuse_kpool_pool(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_CONT, GGML_OP_SOFT_MAX, GGML_OP_CONT, GGML_OP_MUL, GGML_OP_SUM_ROWS };
    constexpr int n_ops = sizeof(ops)/sizeof(ops[0]);

    ggml_tensor * add = cgraph->nodes[i];
    ggml_tensor * chain[n_ops];
    int j = i;
    for (int n = 0; n < n_ops; ++n) {
        j = ggml_cuda_next_non_view(cgraph, j + 1);
        if (j >= cgraph->n_nodes) {
            return 0;
        }
        chain[n] = cgraph->nodes[j];
        if (chain[n]->op != ops[n] || chain[n]->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    ggml_tensor * cont_g = chain[0];
    ggml_tensor * sm     = chain[1];
    ggml_tensor * cont_k = chain[2];
    ggml_tensor * mul    = chain[3];
    ggml_tensor * sum    = chain[4];

    // the src of a (1, 0, 2, 3) permute, or nullptr
    const auto unswap = [](const ggml_tensor * t) -> ggml_tensor * {
        const int32_t * p = (const int32_t *) t->op_params;
        return t->op == GGML_OP_PERMUTE && p[0] == 1 && p[1] == 0 && p[2] == 2 && p[3] == 3 ? t->src[0] : nullptr;
    };
    // the src of a reshape, else t
    const auto unreshape = [](ggml_tensor * t) {
        return t->op == GGML_OP_RESHAPE ? t->src[0] : t;
    };

    ggml_tensor * gate = add->src[0];
    ggml_tensor * ape  = add->src[1];
    ggml_tensor * key  = unswap(cont_k->src[0]);
    float sm_params[2];
    memcpy(sm_params, sm->op_params, sizeof(sm_params));

    if (add->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 || ape->type != GGML_TYPE_F32 ||
            !key || key->type != GGML_TYPE_F32 ||
            unswap(cont_g->src[0]) != add || unreshape(sm->src[0]) != cont_g ||
            sm->src[1] || sm->src[2] || sm_params[0] != 1.0f || sm_params[1] != 0.0f || sm->ne[0] != add->ne[1] ||
            unreshape(mul->src[0]) != sm || mul->src[1] != cont_k || !ggml_are_same_shape(mul, cont_k) ||
            sum->src[0] != mul || !ggml_is_contiguous(sum) ||
            !ggml_are_same_shape(gate, add) || !ggml_are_same_shape(key, add) || add->ne[3] != 1 ||
            ape->ne[0] != add->ne[0] || ape->ne[1] != add->ne[1] || ggml_nrows(ape) != ape->ne[1] ||
            gate->nb[0] != sizeof(float) || key->nb[0] != sizeof(float) || ape->nb[0] != sizeof(float)) {
        return 0;
    }
    for (const ggml_tensor * t : { add, cont_g->src[0], cont_g, sm->src[0], sm, mul->src[0], cont_k, mul }) {
        if (!ggml_cuda_single_use(cgraph, t)) {
            return 0;
        }
    }

    // fold in the SET_ROWS that scatters the pooled keys
    const int j_sr = ggml_cuda_next_non_view(cgraph, j + 1);
    if (j_sr < cgraph->n_nodes && ggml_cuda_single_use(cgraph, sum)) {
        ggml_tensor * sr = cgraph->nodes[j_sr];
        const ggml_tensor * val  = sr->src[0];
        const ggml_tensor * rows = sr->src[1];
        if (sr->op == GGML_OP_SET_ROWS && (val == sum || (val->op == GGML_OP_RESHAPE && val->src[0] == sum &&
                    ggml_cuda_single_use(cgraph, val))) &&
                val->ne[0] == sum->ne[1] && val->ne[1] == sum->ne[2] && sr->ne[0] == val->ne[0] &&
                (sr->type == GGML_TYPE_F32 || sr->type == GGML_TYPE_F16 || sr->type == GGML_TYPE_BF16) &&
                sr->nb[0] == ggml_type_size(sr->type) && rows->type == GGML_TYPE_I64 &&
                ggml_nelements(rows) == val->ne[1] && ggml_is_contiguous(rows) &&
                !ggml_cuda_tensors_overlap(sr, gate) && !ggml_cuda_tensors_overlap(sr, key) &&
                !ggml_cuda_tensors_overlap(sr, ape) && !ggml_cuda_tensors_overlap(sr, rows)) {
            ggml_cuda_op_kpool_pool(ctx, gate, ape, key, sr, rows);
            return j_sr - i;
        }
    }

    if (ggml_cuda_tensors_overlap(sum, gate) || ggml_cuda_tensors_overlap(sum, key) || ggml_cuda_tensors_overlap(sum, ape)) {
        return 0;
    }
    ggml_cuda_op_kpool_pool(ctx, gate, ape, key, sum);
    return j - i;
}

// FILL(-inf), one or two SET_ROWS into it, then a view of its first ne[0] - 1 rows added to a mask: the
// DSA selection mask. Returns the number of nodes fused after the FILL, or 0.
static int ggml_cuda_try_fuse_sel_mask(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * fill = cgraph->nodes[i];
    if (ggml_get_op_params_f32(fill, 0) != -INFINITY || fill->ne[0] != 1 || fill->ne[3] != 1 ||
            (fill->type != GGML_TYPE_F16 && fill->type != GGML_TYPE_F32)) {
        return 0;
    }
    if (!ggml_cuda_single_use(cgraph, fill)) {
        return 0;
    }

    sel_mask_scatter sc[2];
    const ggml_tensor * srs[2];
    int n_sc = 0;
    const ggml_tensor * prev = fill;
    int j = i;
    ggml_tensor * add = nullptr;
    while (true) {
        j = ggml_cuda_next_non_view(cgraph, j + 1);
        if (j >= cgraph->n_nodes) {
            return 0;
        }
        add = cgraph->nodes[j];
        if (add->op != GGML_OP_SET_ROWS || n_sc == 2) {
            break;
        }
        const ggml_tensor * val = add->src[0];
        const ggml_tensor * idx = add->src[1];
        if (add->src[2] != prev || !ggml_cuda_single_use(cgraph, add) || val->type != GGML_TYPE_F32 || idx->type != GGML_TYPE_I32 ||
                val->ne[1] != idx->ne[0] || val->ne[2] != fill->ne[2] || idx->ne[1] != fill->ne[2] ||
                val->ne[3] != 1 || idx->ne[2] != 1 || idx->nb[0] != sizeof(int32_t) ||
                val->nb[1] % sizeof(float) != 0 || val->nb[2] % sizeof(float) != 0) {
            return 0;
        }
        sc[n_sc] = { (const float *) val->data, (const int32_t *) idx->data, (int) idx->ne[0],
            int64_t(val->nb[1]/sizeof(float)), int64_t(val->nb[2]/sizeof(float)),
            1, int64_t(idx->nb[1]/sizeof(int32_t)) };
        srs[n_sc++] = add;
        prev = add;
    }
    if (n_sc == 0 || add->op != GGML_OP_ADD) {
        return 0;
    }

    // the add reads the first n_kv columns of the last scatter, at offset 0
    const ggml_tensor * view = add->src[0];
    const ggml_tensor * mask = add->src[1];
    const size_t ts = ggml_type_size(fill->type);
    if (view->op != GGML_OP_VIEW || view->src[0] != prev || view->data != fill->data || !ggml_cuda_single_use(cgraph, view) ||
            view->ne[0] != fill->ne[1] - 1 || view->ne[1] != fill->ne[2] || view->ne[2] != 1 || view->ne[3] != 1 ||
            view->nb[0] != ts || view->nb[1] != fill->nb[2] ||
            add->type != fill->type || mask->type != fill->type || !ggml_are_same_shape(add, view) ||
            !ggml_are_same_shape(mask, add) || mask->nb[0] != ts || add->nb[0] != ts ||
            (ggml_cuda_tensors_overlap(add, mask) && (add->data != mask->data || add->nb[1] != mask->nb[1])) ||
            sc[0].n + (n_sc > 1 ? sc[1].n : 0) > SEL_MASK_MAX_SLOTS) {
        return 0;
    }
    // the kernel reads mask before the fill, so mask must not be the fill/scatter storage it skips
    if (ggml_cuda_tensors_overlap(mask, fill)) {
        return 0;
    }
    for (int k = 0; k < n_sc; ++k) {
        if (ggml_cuda_tensors_overlap(add, srs[k]->src[0]) || ggml_cuda_tensors_overlap(add, srs[k]->src[1])) {
            return 0;
        }
    }

    ggml_cuda_op_sel_mask(ctx, mask, sc, n_sc, add);
    return j - i;
}

// CONCAT(a, b) in dim 0, a zero right PAD in dim 0, then a SET_ROWS of its rows. Returns the number of
// nodes fused after the CONCAT, or 0.
static int ggml_cuda_try_fuse_set_rows_concat(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * cat = cgraph->nodes[i];
    const ggml_tensor * a = cat->src[0];
    const ggml_tensor * b = cat->src[1];
    if (ggml_get_op_params_i32(cat, 0) != 0 || cat->type != GGML_TYPE_F32 || a->type != GGML_TYPE_F32 ||
            b->type != GGML_TYPE_F32 || a->nb[0] != sizeof(float) || b->nb[0] != sizeof(float) ||
            a->ne[2] != 1 || a->ne[3] != 1 || b->ne[2] != 1 || b->ne[3] != 1) {
        return 0;
    }
    const int j_pad = ggml_cuda_next_non_view(cgraph, i + 1);
    if (j_pad >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * pad = cgraph->nodes[j_pad];
    if (pad->op != GGML_OP_PAD || pad->src[0] != cat || ggml_get_op_params_i32(pad, 0) != 0 ||
            ggml_get_op_params_i32(pad, 8) != 0) {
        return 0;
    }
    for (int p = 2; p < 8; ++p) {
        if (ggml_get_op_params_i32(pad, p) != 0) {
            return 0;
        }
    }
    const int j = ggml_cuda_next_non_view(cgraph, j_pad + 1);
    if (j >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * sr = cgraph->nodes[j];
    const ggml_tensor * val = sr->src[0];
    const ggml_tensor * idx = sr->src[1];
    if (sr->op != GGML_OP_SET_ROWS || val->data != pad->data || !ggml_is_contiguous(val) ||
            val->ne[0] != pad->ne[0] || val->ne[1] != a->ne[1] || ggml_nelements(val) != ggml_nelements(pad) ||
            sr->ne[0] != pad->ne[0] || sr->nb[0] != ggml_type_size(sr->type) ||
            (sr->type != GGML_TYPE_F32 && sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_BF16) ||
            (idx->type != GGML_TYPE_I32 && idx->type != GGML_TYPE_I64) || idx->ne[0] != a->ne[1] ||
            ggml_nelements(idx) != idx->ne[0] ||
            ggml_cuda_tensors_overlap(sr, a) || ggml_cuda_tensors_overlap(sr, b) || ggml_cuda_tensors_overlap(sr, idx)) {
        return 0;
    }
    // cat, pad and the views between pad and the SET_ROWS have no other consumers
    for (int k = i; k < j; ++k) {
        if (!ggml_cuda_single_use(cgraph, cgraph->nodes[k])) {
            return 0;
        }
    }

    ggml_cuda_op_set_rows_concat(ctx, a, b, idx, sr);
    return j - i;
}

// TOP_K -> GET_ROWS(scores) -> ARGSORT(DESC) -> GET_ROWS(reorder) -> GET_ROWS(pool cells): the DSA indexer
// selection. Returns the number of nodes fused after the TOP_K, or 0.
static int ggml_cuda_try_fuse_dsa_topk(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * tk    = cgraph->nodes[i];
    const ggml_tensor * score = tk->src[0];
    const int64_t       k     = tk->ne[0];
    if (ggml_top_k_is_stable(tk) || score->type != GGML_TYPE_F32 || score->nb[0] != sizeof(float) ||
            score->ne[2] != 1 || score->ne[3] != 1 || tk->ne[1] != score->ne[1] || k > DSA_TOPK_MAX_K) {
        return 0;
    }
    ggml_tensor * nodes[4];
    int j = i;
    for (int n = 0; n < 4; ++n) {
        j = ggml_cuda_next_non_view(cgraph, j + 1);
        if (j >= cgraph->n_nodes) {
            return 0;
        }
        nodes[n] = cgraph->nodes[j];
    }
    const ggml_tensor * g_score = nodes[0];
    const ggml_tensor * order   = nodes[1];
    const ggml_tensor * g_top   = nodes[2];
    ggml_tensor *       g_cells = nodes[3];
    const ggml_tensor * pidx    = g_cells->src[0];
    if (g_score->op != GGML_OP_GET_ROWS || g_score->src[1] != tk || !ggml_cuda_is_whole_reshape(g_score->src[0], score) ||
            g_score->src[0]->ne[0] != 1 ||
            order->op != GGML_OP_ARGSORT || !ggml_cuda_is_whole_reshape(order->src[0], g_score) ||
            ggml_get_op_params_i32(order, 0) != GGML_SORT_ORDER_DESC || order->ne[0] != k ||
            g_top->op != GGML_OP_GET_ROWS || !ggml_cuda_is_whole_reshape(g_top->src[0], tk) || g_top->src[0]->ne[0] != 1 ||
            g_top->src[1] != order ||
            g_cells->op != GGML_OP_GET_ROWS || !ggml_cuda_is_whole_reshape(g_cells->src[1], g_top) ||
            pidx->type != GGML_TYPE_I32 || pidx->nb[0] != sizeof(int32_t) || pidx->ne[2] != 1 || pidx->ne[3] != 1 ||
            g_cells->type != GGML_TYPE_I32 || !ggml_is_contiguous(g_cells) || g_cells->ne[0] != pidx->ne[0] ||
            ggml_nelements(g_cells) != pidx->ne[0]*k*score->ne[1] ||
            ggml_cuda_tensors_overlap(g_cells, score) || ggml_cuda_tensors_overlap(g_cells, pidx)) {
        return 0;
    }
    // everything before the last GET_ROWS is consumed inside the chain only
    for (int m = i; m < j; ++m) {
        const ggml_tensor * t = cgraph->nodes[m];
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return 0;
        }
        int refs = 0;
        for (int n = m + 1; n <= j; ++n) {
            for (const ggml_tensor * s : cgraph->nodes[n]->src) {
                refs += s == t;
            }
        }
        if (refs != ggml_node_get_use_count(cgraph, m)) {
            return 0;
        }
    }

    ggml_cuda_op_dsa_topk(ctx, score, pidx, (int) k, g_cells);
    return j - i;
}

// Row stride in floats of an f32 tensor whose rows (dims 1-3 flattened) sit at one uniform stride, else -1.
static int64_t ggml_cuda_chain_row_stride(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
        return -1;
    }
    bool   has_s1 = false;
    size_t s1     = 0;
    size_t expect = 0;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] == 1) {
            continue;
        }
        if (t->nb[d] == 0) {
            return -1;
        }
        if (!has_s1) {
            s1     = t->nb[d];
            has_s1 = true;
        } else if (t->nb[d] != expect) {
            return -1;
        }
        expect = t->nb[d]*t->ne[d];
    }
    if (!has_s1) {
        return t->ne[0];
    }
    return s1 % sizeof(float) == 0 ? (int64_t) (s1/sizeof(float)) : -1;
}

// Elementwise chain ("midi-kernel"): collapse a run of consecutive same-shape elementwise
// ops into a single kernel that keeps the value in a register across the whole run. Saves a
// dispatch AND a full HBM round trip per elided op. Typical runs on hybrid MoE graphs are
// SIGMOID->MUL->ADD->ADD, ADD->SOFTPLUS->MUL, CLAMP->DIV, SILU->MUL.
// Returns the number of extra nodes fused (len - 1) or -1 when nothing was fused. Lives in its
// own function (not inline in ggml_cuda_try_fuse) so its locals do not add to that function's
// frame; gcc 13 reported a stringop-overflow false positive in an unrelated fusion there once
// the frame grew.
static int ggml_cuda_fuse_elem_chain(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (i + 1 >= cgraph->n_nodes) {
        return -1;
    }
    static bool disable_chain = getenv("GGML_CUDA_FUSE_CHAIN") != nullptr && std::atoi(getenv("GGML_CUDA_FUSE_CHAIN")) == 0;

    auto chain_code = [](const ggml_tensor * t, int & code, float & p0, float & p1) -> bool {
        switch (t->op) {
            case GGML_OP_ADD:   code = TQ_CHAIN_ADD;   return true;
            case GGML_OP_MUL:   code = TQ_CHAIN_MUL;   return true;
            case GGML_OP_DIV:   code = TQ_CHAIN_DIV;   return true;
            case GGML_OP_SCALE: code = TQ_CHAIN_SCALE;
                memcpy(&p0, (const char *) t->op_params + 0*sizeof(float), sizeof(float));
                memcpy(&p1, (const char *) t->op_params + 1*sizeof(float), sizeof(float));
                return true;
            case GGML_OP_CLAMP: code = TQ_CHAIN_CLAMP;
                memcpy(&p0, (const char *) t->op_params + 0*sizeof(float), sizeof(float));
                memcpy(&p1, (const char *) t->op_params + 1*sizeof(float), sizeof(float));
                return true;
            case GGML_OP_SQR:   code = TQ_CHAIN_SQR;   return true;
            case GGML_OP_UNARY:
                switch (ggml_get_unary_op(t)) {
                    case GGML_UNARY_OP_SILU:     code = TQ_CHAIN_SILU;     return true;
                    case GGML_UNARY_OP_SIGMOID:  code = TQ_CHAIN_SIGMOID;  return true;
                    case GGML_UNARY_OP_SOFTPLUS: code = TQ_CHAIN_SOFTPLUS; return true;
                    case GGML_UNARY_OP_GELU:     code = TQ_CHAIN_GELU;     return true;
                    case GGML_UNARY_OP_RELU:     code = TQ_CHAIN_RELU;     return true;
                    case GGML_UNARY_OP_NEG:      code = TQ_CHAIN_NEG;      return true;
                    default: return false;
                }
            default: return false;
        }
    };

    auto chain_ok_tensor = [](const ggml_tensor * t) -> bool {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    };

    tq_chain_desc desc = {};
    const ggml_tensor * head_src = nullptr;
    int len = 0;
    int head_off = 0;   // 1 when node i is a CONT that the chain folds into its head read

    if (!disable_chain) {
        const ggml_tensor * prev = nullptr;
        // CONT of a row-strided f32 view (e.g. the attention gate half of a joint Q+gate
        // projection): the chain reads the view in place and the copy is not run.
        if (cgraph->nodes[i]->op == GGML_OP_CONT && chain_ok_tensor(cgraph->nodes[i])) {
            const ggml_tensor * cont = cgraph->nodes[i];
            const int64_t s1 = ggml_cuda_chain_row_stride(cont->src[0]);
            if (s1 > 0 && ggml_nelements(cont->src[0]) == ggml_nelements(cont)) {
                head_src     = cont->src[0];
                desc.src_ne0 = head_src->ne[0];
                desc.src_s1  = s1;
                prev         = cont;
                head_off     = 1;
            }
        }
        for (int j = i + head_off; j < cgraph->n_nodes && len < TQ_CHAIN_MAX_OPS; ++j) {
            ggml_tensor * nd = cgraph->nodes[j];
            int code = 0; float p0 = 0.0f, p1 = 0.0f;

            if (!chain_ok_tensor(nd) || !chain_code(nd, code, p0, p1)) break;
            if ((len > 0 || head_off) && !ggml_are_same_shape(nd, cgraph->nodes[i])) break;

            const bool binary = (nd->op == GGML_OP_ADD || nd->op == GGML_OP_MUL || nd->op == GGML_OP_DIV);
            const ggml_tensor * a = nd->src[0];
            const ggml_tensor * b = binary ? nd->src[1] : nullptr;

            if (!chain_ok_tensor(a)) break;
            if (binary && !chain_ok_tensor(b)) break;
            // operand may be same-shape, or a single value broadcast over the run
            const bool a_b = chain_ok_tensor(a) && (ggml_are_same_shape(a, nd) || ggml_nelements(a) == 1);
            const bool b_b = !binary || (chain_ok_tensor(b) && (ggml_are_same_shape(b, nd) || ggml_nelements(b) == 1));
            if (!a_b || !b_b) break;

            const ggml_tensor * other = nullptr;
            int chain_lhs = 1;

            if (len == 0 && !head_off) {
                // the value we carry must be a full-size tensor, not the broadcast scalar
                if (ggml_nelements(a) != ggml_nelements(nd)) break;
                head_src = a;
                other    = b;
            } else {
                // must consume the previous node's output
                if (a == prev)              { other = b; chain_lhs = 1; }
                else if (binary && b == prev) { other = a; chain_lhs = 0; }
                else break;
            }

            // The other operand must not be a node this chain elides: those are never written
            // (e.g. t0 = SILU(x); out = MUL(t0, t0) passes the subgraph check because both uses
            // are inside it, but t0->data would be read unset).
            if (other) {
                bool is_intermediate = false;
                for (int k = i; k < j; ++k) {
                    if (cgraph->nodes[k] == other) { is_intermediate = true; break; }
                }
                if (is_intermediate) break;
            }

            desc.bcast[len]         = other ? (ggml_nelements(other) == 1 ? 1 : 0) : 0;
            desc.code[len]          = code;
            desc.other[len]         = other ? (const float *) other->data : nullptr;
            desc.chain_is_lhs[len]  = chain_lhs;
            desc.p0[len]            = p0;
            desc.p1[len]            = p1;
            len++;
            prev = nd;
        }
    }

    const int n_nodes = head_off + len;
    if (len >= 1 && n_nodes >= 2) {
        ggml_tensor * out = cgraph->nodes[i + n_nodes - 1];
        ggml_op ops_ch[TQ_CHAIN_MAX_OPS + 1];
        for (int k = 0; k < n_nodes; ++k) {
            ops_ch[k] = cgraph->nodes[i + k]->op;
        }
        const int out_ch[1] = { i + n_nodes - 1 };

        // A run of same-op ADDs or MULs over same-layout operands, chained through src0, is what
        // the tuned multi-ADD/MUL kernels in ggml_cuda_try_fuse() take, and they are a little
        // faster than the chain kernel for it (MI210, four ADDs over 4096x64 f32: 3.75-3.96 us
        // per run tuned vs 4.0 us chain). Leave that pattern to them.
        if (!head_off) {
            bool pure_run = (ops_ch[0] == GGML_OP_ADD || ops_ch[0] == GGML_OP_MUL);
            for (int k = 0; k < len && pure_run; ++k) {
                const ggml_tensor * nd = cgraph->nodes[i + k];
                pure_run = nd->op == ops_ch[0] && !desc.bcast[k] && (k == 0 || desc.chain_is_lhs[k]) &&
                           ggml_are_same_layout(nd->src[1], cgraph->nodes[i]->src[1]);
            }
            if (pure_run) {
                return -1;
            }
        }

        // Aliasing. ggml_cuda_check_fusion_memory_ranges() is not used here on purpose: it
        // vetoes any overlap between the output and an input, and exact in-place aliasing is
        // the common case for this pattern (galloc hands residual adds their input's buffer).
        // Every same-shape operand is read at index i and dst is written at index i after
        // that read, so an output that aliases an operand exactly is safe and must NOT be
        // vetoed. Anything else
        // that overlaps the output is not: a broadcast operand is read at index 0 by every
        // thread, and a same-shape operand at a different offset is read at index i after
        // another thread may already have written it.
        bool alias_veto = false;
        {
            const char * db = (const char *) out->data;
            const size_t dn = ggml_nbytes(out);
            auto overlaps = [&](const void * ptr, size_t n) {
                const char * ob = (const char *) ptr;
                return ob < db + dn && db < ob + n;
            };
            auto exact = [&](const void * ptr, size_t n) {
                return ptr == (const void *) db && n == dn;
            };
            if (overlaps(head_src->data, ggml_nbytes(head_src)) && !exact(head_src->data, ggml_nbytes(head_src))) {
                alias_veto = true;
            }
            for (int k = 0; k < len && !alias_veto; ++k) {
                if (!desc.other[k]) {
                    continue;
                }
                const ggml_tensor * nd = cgraph->nodes[i + head_off + k];
                const ggml_tensor * ot = desc.chain_is_lhs[k] ? nd->src[1] : nd->src[0];
                const size_t on = ggml_nbytes(ot);
                if (desc.bcast[k]) {
                    alias_veto |= overlaps(ot->data, on);
                } else {
                    alias_veto |= overlaps(ot->data, on) && !exact(ot->data, on);
                }
            }
        }

        if (!alias_veto &&
            ggml_are_same_shape(out, cgraph->nodes[i]) &&
            ggml_can_fuse_subgraph(cgraph, i, n_nodes, ops_ch, out_ch, 1)) {

            desc.n_ops = len;
            ggml_cuda_op_elem_chain(ctx, (const float *) head_src->data,
                                    (float *) out->data, ggml_nelements(out), desc);
            return n_nodes - 1;   // nodes consumed beyond this one
        }
    }
    return -1;
}

static bool ggml_cuda_try_defer_rel_bias(
        ggml_backend_cuda_context * cuda_ctx,
        const ggml_cgraph * cgraph,
        const int i,
        const int n,
        const int fuse_end,
        const ggml_tensor * sub,
        const ggml_tensor * w,
        const ggml_tensor * r,
        const ggml_tensor * sinks,
        const bool has_clip,
        const ggml_tensor * clip_w,
        const float clip_eps,
        const float clip_scale,
        const float clip_bias,
        const ggml_tensor * clip_f) {
    if (!tl_rel_bias_scope || tl_rel_bias_scope->ctx != cuda_ctx) {
        return false;
    }
    if (r->ne[2] < 2 || w->ne[0] != 16 || (sub->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    if (!tl_rel_bias_scope->entries.empty()) {
        return false;
    }

    int fa_idx = -1;
    for (int k = 0; k < cgraph->n_nodes; ++k) {
        if (k >= i && k < i + n) {
            continue;
        }
        const ggml_tensor * kn = cgraph->nodes[k];
        if (kn->view_src == sub) {
            return false;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (kn->src[s] == sub) {
                if (fa_idx >= 0 || k < i + n || k >= fuse_end ||
                        kn->op != GGML_OP_FLASH_ATTN_EXT || s != 6) {
                    return false;
                }
                fa_idx = k;
            }
        }
    }
    if (fa_idx < 0) {
        return false;
    }
    const ggml_tensor * fa = cgraph->nodes[fa_idx];

    ggml_cuda_fattn_rel_bias_onfly onfly;
    onfly.w          = w;
    onfly.r          = r;
    onfly.sinks      = sinks;
    onfly.has_clip   = has_clip;
    onfly.clip_w     = clip_w;
    onfly.clip_f     = clip_f;
    onfly.clip_eps   = clip_eps;
    onfly.clip_scale = clip_scale;
    onfly.clip_bias  = clip_bias;

    if (!ggml_cuda_flash_attn_ext_mma_f16_rel_supported(cuda_ctx->device, fa, &onfly)) {
        return false;
    }

    bool r_clobbered     = false;
    bool sinks_clobbered = false;
    for (int k = i + n; k < fa_idx; ++k) {
        const ggml_tensor * kn = cgraph->nodes[k];
        if (kn->op == GGML_OP_NONE || kn->op == GGML_OP_VIEW || kn->op == GGML_OP_RESHAPE ||
                kn->op == GGML_OP_PERMUTE || kn->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        if (ggml_cuda_tensors_overlap(kn, w) ||
                (clip_w && ggml_cuda_tensors_overlap(kn, clip_w)) ||
                (clip_f && ggml_cuda_tensors_overlap(kn, clip_f))) {
            return false;
        }
        if (ggml_cuda_tensors_overlap(kn, r)) {
            r_clobbered = true;
        }
        if (ggml_cuda_tensors_overlap(kn, sinks)) {
            sinks_clobbered = true;
        }
    }

    if (r_clobbered || sinks_clobbered) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(cuda_ctx->stream(), &cap_status) == cudaSuccess) &&
                               (cap_status != cudaStreamCaptureStatusNone);
        if (r_clobbered) {
            const size_t nb = ggml_nbytes(r);
            void * dst_r = ggml_cuda_rel_bias_staging_ensure(cuda_ctx, /*is_r=*/true, nb, capturing);
            if (!dst_r) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(dst_r, r->data, nb, cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
            onfly.r_data = dst_r;
        }
        if (sinks_clobbered) {
            const size_t nb = ggml_nbytes(sinks);
            void * dst_s = ggml_cuda_rel_bias_staging_ensure(cuda_ctx, /*is_r=*/false, nb, capturing);
            if (!dst_s) {
                return false;
            }
            CUDA_CHECK(cudaMemcpyAsync(dst_s, sinks->data, nb, cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
            onfly.sinks_data = dst_s;
        }
    }

    tl_rel_bias_scope->entries[sub] = onfly;
    return true;
}

// fused op chains of the Inkling 2 graph (inkling2.cuh, ggml_cuda_op_l2_clip)

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// Follows immediate src[0] (and view_src) through metadata-only ops (VIEW, RESHAPE, PERMUTE, TRANSPOSE)
// to find the actual value producer(s) and checks if any non-view producer lies in cgraph->nodes[first .. first + count - 1].
static bool ggml_cuda_tensor_produced_in_range(const ggml_cgraph * cgraph, int first, int count, const ggml_tensor * t) {
    auto in_range = [&](const ggml_tensor * p) {
        for (int idx = first; idx < first + count; ++idx) {
            if (cgraph->nodes[idx] == p) {
                return true;
            }
        }
        return false;
    };
    const ggml_tensor * cur = t;
    for (int hops = 0; cur != nullptr; ++hops) {
        if (!ggml_cuda_is_view_or_noop(cur)) {
            if (in_range(cur)) {
                return true;
            }
            break;
        }
        if (hops >= 64) {
            // Never treat a truncated metadata chain as proof of independence.
            return true;
        }
        cur = (cur->src[0] != nullptr) ? cur->src[0] : cur->view_src;
    }
    for (cur = t ? t->view_src : nullptr; cur != nullptr; cur = cur->view_src) {
        if (!ggml_cuda_is_view_or_noop(cur) && in_range(cur)) {
            return true;
        }
    }
    return false;
}

static bool ggml_cuda_mul_mat_bad_padding_clear(const ggml_tensor * src0) {
    return src0 && src0->buffer &&
        ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
        src0->view_src != nullptr;
}

// Match the standalone ggml_cuda_mul_mat() dispatch for BF16 batch-1 projections:
// return true iff standalone executes F32-input MMVF rather than cuBLAS/BF16-rounding.
static bool ggml_cuda_bf16_t1_standalone_uses_mmvf(
        const ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst) {
    if (!src0 || !src1 || !dst ||
            dst->src[2] != nullptr || dst->src[3] != nullptr ||
            ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
            ggml_cuda_mul_mat_bad_padding_clear(src0) ||
            src0->type != GGML_TYPE_BF16 || src1->type != GGML_TYPE_F32 ||
            dst->type != GGML_TYPE_F32 || src1->ne[1] != 1) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    if (ggml_prec(dst->op_params[0]) != GGML_PREC_F32 &&
            GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc) &&
            (src0->ne[1] >= 32768 || ctx.is_retained_bf16_activation(src1))) {
        return false;
    }
    return ggml_cuda_mmvf_layout_supported(src0, src1, nullptr, dst) &&
           ggml_cuda_should_use_mmvf(src0->type, cc, warp_size, src0->ne, src0->nb, /*ne11 =*/ 1);
}

// Direct span overlap test against every live GDN fusion input (including GGML_OP_NONE
// leaf activations, which ggml_cuda_check_fusion_memory_ranges intentionally skips).
static bool ggml_cuda_gdn_output_is_disjoint(
        const ggml_tensor * dst,
        const ggml_tensor * alpha_w,
        const ggml_tensor * beta_w,
        const ggml_tensor * input,
        const ggml_tensor * dt,
        const ggml_tensor * a) {
    return !ggml_cuda_tensors_overlap(dst, alpha_w) &&
           !ggml_cuda_tensors_overlap(dst, beta_w) &&
           !ggml_cuda_tensors_overlap(dst, input) &&
           !ggml_cuda_tensors_overlap(dst, dt) &&
           !ggml_cuda_tensors_overlap(dst, a);
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (i + n > fuse_end || !ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // Peek ahead: if this d_rel=16 l2_clip feeds directly into PAD -> MUL_MAT(pad, dst) -> [RESHAPE(sinks)] -> SUB,
        // fuse l2_clip + rel_bias_f32_d16 into one launch without materializing dst.
        if (dst->ne[0] == 16 && dst->ne[3] == 1 && ggml_is_contiguous(x) &&
                (((uintptr_t) x->data & 15) == 0) &&
                (!w || (((uintptr_t) w->data & 15) == 0 && (w->nb[1] & 15) == 0 && (w->nb[2] & 15) == 0)) &&
                (!f || f->ne[1] == 1) &&
                i + n + 2 < fuse_end &&
                cgraph->nodes[i + n]->op == GGML_OP_PAD &&
                cgraph->nodes[i + n + 1]->op == GGML_OP_MUL_MAT) {
            const int rb = i + n;
            const ggml_tensor * pad = cgraph->nodes[rb];
            const ggml_tensor * mm  = cgraph->nodes[rb + 1];
            const bool has_rs = rb + 3 < fuse_end && cgraph->nodes[rb + 2]->op == GGML_OP_RESHAPE;
            const int  n_rb   = has_rs ? 4 : 3;
            if (rb + n_rb <= fuse_end && mm->src[0] == pad && mm->src[1] == dst) {
                const ggml_tensor * rs  = has_rs ? cgraph->nodes[rb + 2] : nullptr;
                ggml_tensor *       sub = cgraph->nodes[rb + n_rb - 1];
                const int32_t * p = (const int32_t *) pad->op_params;
                const ggml_tensor * rb_w  = pad->src[0];
                const ggml_tensor * sinks = sub->src[1];
                if (sub->op == GGML_OP_SUB && sub->src[0] == mm && (!has_rs || sub->src[1] == rs) &&
                        p[0] == 0 && p[1] == 0 && p[2] == 0 && p[3] == 1 &&
                        p[4] == 0 && p[5] == 0 && p[6] == 0 && p[7] == 0 && p[8] == 0 &&
                        rb_w->type == GGML_TYPE_F32 && pad->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
                        sinks->type == GGML_TYPE_F32 && sub->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(rb_w) && ggml_is_contiguous(sinks) && ggml_is_contiguous(sub) &&
                        (((uintptr_t) rb_w->data & 15) == 0) &&
                        rb_w->ne[0] == 16 && rb_w->ne[2] == 1 && rb_w->ne[3] == 1 &&
                        sinks->ne[0] == 1 && sinks->ne[1] == dst->ne[1] && sinks->ne[2] == dst->ne[2] && sinks->ne[3] == 1 &&
                        sub->ne[0] == rb_w->ne[1] + 1 && sub->ne[1] == dst->ne[1] && sub->ne[2] == dst->ne[2] && sub->ne[3] == 1 &&
                        dst->ne[1] <= 65535 && dst->ne[2] <= 65535 && rb_w->ne[1] <= 65535 * 32) {
                    int     c_idxs[8];
                    ggml_op c_ops[8];
                    int     c_n = 0;
                    for (int k = 0; k < n; ++k) {
                        c_idxs[c_n] = i + k;
                        c_ops[c_n]  = ops[k];
                        c_n++;
                    }
                    c_idxs[c_n] = rb;            c_ops[c_n++] = GGML_OP_PAD;
                    c_idxs[c_n] = rb + 1;        c_ops[c_n++] = GGML_OP_MUL_MAT;
                    c_idxs[c_n] = rb + n_rb - 1; c_ops[c_n++] = GGML_OP_SUB;
                    const int c_out = rb + n_rb - 1;
                    const bool no_overlap = !ggml_cuda_tensors_overlap(sub, rb_w) &&
                        !ggml_cuda_tensors_overlap(sub, x) &&
                        !ggml_cuda_tensors_overlap(sub, sinks) &&
                        (!w || !ggml_cuda_tensors_overlap(sub, w)) &&
                        (!f || !ggml_cuda_tensors_overlap(sub, f));
                    const bool ext_inputs_ok =
                        !ggml_cuda_tensor_produced_in_range(cgraph, i, n + n_rb, rb_w) &&
                        !ggml_cuda_tensor_produced_in_range(cgraph, i, n + n_rb, sinks);
                    if (no_overlap && ext_inputs_ok && ggml_can_fuse_subgraph_ext(cgraph, c_idxs, c_n, c_ops, &c_out, 1)) {
                        if (!ggml_cuda_try_defer_rel_bias(cuda_ctx, cgraph, i, n + n_rb, fuse_end, sub, rb_w, x, sinks,
                                true, w, ggml_get_op_params_f32(l2, 0),
                                ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), f)) {
                            ggml_cuda_op_rel_bias(*cuda_ctx, rb_w, x, sinks, sub,
                                    true, w, ggml_get_op_params_f32(l2, 0),
                                    ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1), f);
                        }
                        return n + n_rb - 1;
                    }
                }
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

extern bool ggml_cuda_mul_mat_q_nvfp4_reduce(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * down_node,
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        const float * scale_table, const float * expert_scale, const float * routing_weights,
        int n_expert_used, float * reduced_dst,
        const ggml_cuda_situ_quant_args * situ_quant);

extern bool ggml_cuda_mul_mat_q_nvfp4_situ(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_situ_quant_args & situ_quant);

extern bool ggml_cuda_mul_mat_q_nvfp4_moe_prefill(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nvfp4_moe_gu_args & gu,
        const ggml_tensor * down_node,
        const ggml_tensor * down_w,
        ggml_tensor * down_dst,
        const float * down_scale_table,
        const float * down_expert_scale,
        const float * routing_weights,
        int n_expert_used,
        float * reduced_dst);

extern bool ggml_cuda_mul_mat_q_nvfp4_swiglu_moe_prefill(
        ggml_backend_cuda_context & ctx,
        const ggml_cuda_nvfp4_swiglu_moe_args & sw,
        const ggml_tensor * down_node,
        const ggml_tensor * down_w,
        const float * down_scale_table,
        const float * down_expert_scale,
        const float * routing_weights,
        int n_expert_used,
        float * reduced_dst);

// Whole Blackwell NVFP4 SwiGLU MoE prefill fusion:
//   mm0 (+ optional [RESHAPE->]REPEAT->GET_ROWS->MUL scale)
//   mm1 (+ optional [RESHAPE->]REPEAT->GET_ROWS->MUL scale)
//   GLU(SWIGLU, gate, up)
//   down_mm (+ optional [RESHAPE->]REPEAT->GET_ROWS scale)
//   moe_weighted_reduction (MUL [-> MUL] -> VIEWs -> ADDs -> dst)
// Runs one routing sort, one x_in quantization, L2-resident compact BF16 gate/up with
// per-expert scales folded in, fused BF16 SwiGLU->NVFP4 quantization, and down with
// fused atomicAdd weighted reduction directly into dst.
static int ggml_cuda_try_fuse_nvfp4_swiglu_moe_prefill(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i, int fuse_end) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(cuda_ctx, cgraph, i, fuse_end);
    return 0;
#else
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (cc != GGML_CUDA_CC_BLACKWELL || !blackwell_mma_available(cc)) {
        return 0;
    }

    const ggml_tensor * mm0 = cgraph->nodes[i];
    if (mm0->op != GGML_OP_MUL_MAT_ID || (mm0->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !mm0->src[0] || !mm0->src[1] || !mm0->src[2] ||
            mm0->src[0]->type != GGML_TYPE_NVFP4 || mm0->type != GGML_TYPE_F32 ||
            mm0->ne[3] != 1 || ggml_mmid_window_n_local(mm0) != 0 ||
            ggml_cuda_mmid_host_routed(mm0->src[0]) ||
            cuda_ctx->is_retained_bf16_activation(mm0->src[1])) {
        return 0;
    }

    const ggml_tensor * x_in = mm0->src[1];
    const ggml_tensor * ids  = mm0->src[2];
    const int64_t E = mm0->src[0]->ne[2];
    const int64_t T = x_in->ne[2];
    if (T < 16 || x_in->ne[1] != 1 || x_in->ne[3] != 1 ||
            ids->type != GGML_TYPE_I32 || ids->ne[1] != T || ids->ne[0] < 2) {
        return 0;
    }

    constexpr int max_sub = 64;
    int     idxs[max_sub];
    ggml_op ops[max_sub];
    int     n_sub = 0;
    auto push_node = [&](int idx) -> bool {
        if (n_sub >= max_sub) {
            return false;
        }
        idxs[n_sub] = idx;
        ops[n_sub]  = cgraph->nodes[idx]->op;
        ++n_sub;
        return true;
    };

    // Match optional [RESHAPE(tbl)] -> REPEAT -> GET_ROWS(rep, ids) -> MUL(mm, get_rows)
    // right after a MUL_MAT_ID projection. External-source RESHAPE views of tbl are skipped
    // from the subgraph node list (zero-cost view of an external weight tensor).
    auto match_proj_scale = [&](int mm_idx, const ggml_tensor * mm,
            const ggml_tensor *& out_scaled, const ggml_tensor *& out_tbl, int & next_idx) -> bool {
        if (!push_node(mm_idx)) {
            return false;
        }
        out_scaled = mm;
        out_tbl    = nullptr;
        const int cand = ggml_cuda_next_non_view(cgraph, mm_idx + 1, fuse_end);
        if (cand >= fuse_end) {
            return false;
        }
        if (cgraph->nodes[cand]->op == GGML_OP_REPEAT && cand + 2 < fuse_end) {
            const ggml_tensor * rep = cgraph->nodes[cand];
            const ggml_tensor * rsh = rep->src[0];
            const ggml_tensor * gr  = cgraph->nodes[cand + 1];
            const ggml_tensor * mul = cgraph->nodes[cand + 2];
            if (rsh && rsh->op == GGML_OP_RESHAPE && rsh->src[0] &&
                    gr->op == GGML_OP_GET_ROWS && gr->src[0] == rep && gr->src[1] == ids &&
                    mul->op == GGML_OP_MUL && mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) &&
                    ((mul->src[0] == mm && mul->src[1] == gr) || (mul->src[0] == gr && mul->src[1] == mm))) {
                const ggml_tensor * tbl = rsh->src[0];
                if (tbl->type == GGML_TYPE_F32 && ggml_is_contiguous(tbl) &&
                        tbl->ne[0] == E && tbl->ne[1] == 1 && tbl->ne[2] == 1 && tbl->ne[3] == 1 &&
                        rsh->ne[0] == 1 && rsh->ne[1] == E && rsh->ne[2] == 1 && rsh->ne[3] == 1 &&
                        rep->ne[0] == 1 && rep->ne[1] == E && rep->ne[2] == T && rep->ne[3] == 1 &&
                        gr->ne[0] == 1 && gr->ne[1] == ids->ne[0] && gr->ne[2] == T && gr->ne[3] == 1) {
                    // Only allow the single external-weight RESHAPE view between mm_idx and cand.
                    for (int v = mm_idx + 1; v < cand; ++v) {
                        if (cgraph->nodes[v] != rsh) {
                            return false;
                        }
                    }
                    if (!push_node(cand) || !push_node(cand + 1) || !push_node(cand + 2)) {
                        return false;
                    }
                    out_scaled = mul;
                    out_tbl    = tbl;
                    next_idx   = cand + 3;
                    return true;
                }
            }
        }
        // Unscaled path: require no intervening views at all.
        if (cand != mm_idx + 1) {
            return false;
        }
        next_idx = cand;
        return true;
    };

    const ggml_tensor * out0 = nullptr;
    const ggml_tensor * tbl0 = nullptr;
    int mm1_idx = 0;
    if (!match_proj_scale(i, mm0, out0, tbl0, mm1_idx) || mm1_idx >= fuse_end) {
        return 0;
    }

    const ggml_tensor * mm1 = cgraph->nodes[mm1_idx];
    if (mm1->op != GGML_OP_MUL_MAT_ID || (mm1->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !mm1->src[0] || mm1->src[1] != x_in || mm1->src[2] != ids ||
            mm1->src[0]->type != GGML_TYPE_NVFP4 || mm1->type != GGML_TYPE_F32 ||
            mm1->ne[3] != 1 || ggml_mmid_window_n_local(mm1) != 0 ||
            ggml_cuda_mmid_host_routed(mm1->src[0]) ||
            !ggml_are_same_shape(mm0->src[0], mm1->src[0])) {
        return 0;
    }

    const ggml_tensor * out1 = nullptr;
    const ggml_tensor * tbl1 = nullptr;
    int glu_idx = 0;
    if (!match_proj_scale(mm1_idx, mm1, out1, tbl1, glu_idx) || glu_idx >= fuse_end) {
        return 0;
    }

    const ggml_tensor * glu = cgraph->nodes[glu_idx];
    if (glu->op != GGML_OP_GLU || ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU ||
            ggml_get_op_params_i32(glu, 1) != 0 ||
            glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) ||
            glu->src[0] == nullptr || glu->src[1] == nullptr) {
        return 0;
    }

    const ggml_tensor * gate_mm  = nullptr;
    const ggml_tensor * up_mm    = nullptr;
    const ggml_tensor * gate_tbl = nullptr;
    const ggml_tensor * up_tbl   = nullptr;
    if (glu->src[0] == out0 && glu->src[1] == out1) {
        gate_mm = mm0; gate_tbl = tbl0;
        up_mm   = mm1; up_tbl   = tbl1;
    } else if (glu->src[0] == out1 && glu->src[1] == out0) {
        gate_mm = mm1; gate_tbl = tbl1;
        up_mm   = mm0; up_tbl   = tbl0;
    } else {
        return 0;
    }
    if (!push_node(glu_idx)) {
        return 0;
    }

    const int down_idx = glu_idx + 1;
    if (down_idx >= fuse_end) {
        return 0;
    }
    const ggml_tensor * down_mm = cgraph->nodes[down_idx];
    if (down_mm->op != GGML_OP_MUL_MAT_ID || (down_mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !down_mm->src[0] || down_mm->src[1] != glu || down_mm->src[2] != ids ||
            down_mm->src[0]->type != GGML_TYPE_NVFP4 || down_mm->type != GGML_TYPE_F32 ||
            down_mm->ne[3] != 1 || ggml_mmid_window_n_local(down_mm) != 0 ||
            ggml_cuda_mmid_host_routed(down_mm->src[0]) ||
            ggml_moe_cpu_share_merges(down_mm) ||
            down_mm->src[0]->ne[0] != gate_mm->src[0]->ne[1] ||
            down_mm->src[0]->ne[2] != E) {
        return 0;
    }
    if (!push_node(down_idx)) {
        return 0;
    }

    // Optional [RESHAPE(down_tbl)] -> REPEAT -> GET_ROWS(rep, ids) before moe_weighted_reduction.
    const int red_i = ggml_cuda_next_non_view(cgraph, down_idx + 1, fuse_end);
    if (red_i >= fuse_end) {
        return 0;
    }
    int moe_start = red_i;
    const ggml_tensor * down_tbl = nullptr;
    const ggml_tensor * down_gr  = nullptr;
    if (cgraph->nodes[red_i]->op == GGML_OP_REPEAT) {
        if (red_i + 2 >= fuse_end) {
            return 0;
        }
        const ggml_tensor * rep = cgraph->nodes[red_i];
        const ggml_tensor * rsh = rep->src[0];
        const ggml_tensor * gr  = cgraph->nodes[red_i + 1];
        if (!rsh || rsh->op != GGML_OP_RESHAPE || !rsh->src[0] ||
                gr->op != GGML_OP_GET_ROWS || gr->src[0] != rep || gr->src[1] != ids) {
            return 0;
        }
        const ggml_tensor * tbl = rsh->src[0];
        if (tbl->type != GGML_TYPE_F32 || !ggml_is_contiguous(tbl) ||
                tbl->ne[0] != E || tbl->ne[1] != 1 || tbl->ne[2] != 1 || tbl->ne[3] != 1 ||
                rsh->ne[0] != 1 || rsh->ne[1] != E || rsh->ne[2] != 1 || rsh->ne[3] != 1 ||
                rep->ne[0] != 1 || rep->ne[1] != E || rep->ne[2] != T || rep->ne[3] != 1 ||
                gr->ne[0] != 1 || gr->ne[1] != ids->ne[0] || gr->ne[2] != T || gr->ne[3] != 1) {
            return 0;
        }
        for (int v = down_idx + 1; v < red_i; ++v) {
            if (cgraph->nodes[v] != rsh) {
                return 0;
            }
        }
        if (!push_node(red_i) || !push_node(red_i + 1)) {
            return 0;
        }
        down_tbl  = tbl;
        down_gr   = gr;
        moe_start = red_i + 2;
    } else if (red_i != down_idx + 1) {
        return 0;
    }

    if (moe_start >= fuse_end) {
        return 0;
    }
    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, moe_start, match) ||
            match.experts != down_mm ||
            moe_start + match.node_count > fuse_end ||
            (down_gr != nullptr && match.expert_scale != down_gr)) {
        return 0;
    }
    for (int m = 0; m < match.node_count; ++m) {
        if (!push_node(moe_start + m)) {
            return 0;
        }
    }

    const int out_idx = moe_start + match.node_count - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, &out_idx, 1)) {
        return 0;
    }

    const ggml_tensor * down_exp_scale = down_tbl ? nullptr : match.expert_scale;
    const int total_span = out_idx - i + 1;
    const ggml_tensor * all_externals[] = {
        gate_mm->src[0], up_mm->src[0], down_mm->src[0], x_in, ids,
        match.weights, gate_tbl, up_tbl, down_tbl, down_exp_scale
    };
    for (const ggml_tensor * ext : all_externals) {
        if (ext && ggml_cuda_tensor_produced_in_range(cgraph, i, total_span, ext)) {
            return 0;
        }
    }
    // Step 5 (swiglu_quantize) is the first write to match.dst; ids, x_in, gate_w, up_w,
    // gate_tbl, and up_tbl are consumed strictly in Steps 1-4 on the same stream and never
    // read again (ggml_gallocr routinely reuses the dead ids buffer for match.dst).
    // Only externals still read in Step 6 must be disjoint from match.dst.
    const ggml_tensor * step6_externals[] = {
        down_mm->src[0], match.weights, down_tbl, down_exp_scale
    };
    for (const ggml_tensor * ext : step6_externals) {
        if (ext && ggml_cuda_tensors_overlap(match.dst, ext)) {
            return 0;
        }
    }

    if (ggml_cuda_select_mmid_dispatch(gate_mm, cc) != ggml_cuda_mmid_dispatch::MMQ ||
            ggml_cuda_select_mmid_dispatch(up_mm, cc) != ggml_cuda_mmid_dispatch::MMQ ||
            ggml_cuda_select_mmid_dispatch(down_mm, cc) != ggml_cuda_mmid_dispatch::MMQ) {
        return 0;
    }

    ggml_cuda_nvfp4_swiglu_moe_args sw = {};
    sw.gate_node        = gate_mm;
    sw.gate_w           = gate_mm->src[0];
    sw.up_node          = up_mm;
    sw.up_w             = up_mm->src[0];
    sw.x_in             = x_in;
    sw.ids              = ids;
    sw.gate_scale_table = gate_tbl ? (const float *) gate_tbl->data : nullptr;
    sw.up_scale_table   = up_tbl   ? (const float *) up_tbl->data   : nullptr;

    if (!ggml_cuda_mul_mat_q_nvfp4_swiglu_moe_prefill(
            *cuda_ctx, sw, down_mm, down_mm->src[0],
            down_tbl ? (const float *) down_tbl->data : nullptr,
            down_exp_scale ? (const float *) down_exp_scale->data : nullptr,
            (const float *) match.weights->data,
            (int) ids->ne[0],
            (float *) match.dst->data)) {
        return 0;
    }

    return out_idx - i;
#endif
}

static int ggml_cuda_try_fuse_moe_reduce_short_conv(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i, int fuse_end,
        const ggml_cuda_situ_quant_args * situ_quant = nullptr,
        const ggml_tensor * situ_gate = nullptr, const ggml_tensor * situ_up = nullptr,
        const ggml_tensor * situ_row_scale = nullptr,
        const ggml_cuda_nvfp4_moe_gu_args * nvfp4_gu = nullptr,
        const ggml_tensor * gu_scale_tbl = nullptr);

// Try fusing a matched (scaled) SITU activation directly into the following NVFP4 MoE down_exps
// MUL_MAT_ID (and when T >= 1024, further into the fused atomicAdd weighted reduction + short_conv).
// Eliminates writing and re-reading the F32 SITU intermediate tensor.
static int ggml_cuda_try_fuse_situ_nvfp4_down(
        ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph,
        const int situ_start, const int situ_end, ggml_tensor * situ_dst,
        const ggml_tensor * gate, const ggml_tensor * up, const ggml_tensor * row_scale,
        const float s[4], const float b[4], const int fuse_end) {
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (cc != GGML_CUDA_CC_BLACKWELL || !blackwell_mma_available(cc)) {
        return 0;
    }
    if ((situ_dst->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ggml_node_get_use_count(cgraph, situ_end - 1) != 1) {
        return 0;
    }
    const int64_t ne0 = gate->ne[0];
    if (ne0 < QK_NVFP4 || ne0 > 4096 || (ne0 % QK_NVFP4) != 0 ||
            gate->ne[3] != 1 || up->ne[3] != 1 ||
            gate->nb[2] != gate->nb[1] * gate->ne[1] ||
            up->nb[2]   != up->nb[1]   * up->ne[1] ||
            ((uintptr_t(gate->data) | uintptr_t(up->data)) & 15) != 0 ||
            (gate->nb[1] & 15) != 0 || (up->nb[1] & 15) != 0 ||
            (row_scale && (!ggml_is_contiguous(row_scale) || row_scale->ne[0] != 1 ||
                row_scale->ne[1] != gate->ne[1] || row_scale->ne[2] != gate->ne[2] || row_scale->ne[3] != 1))) {
        return 0;
    }

    const int down_i = ggml_cuda_next_non_view(cgraph, situ_end, fuse_end);
    if (down_i >= fuse_end) {
        return 0;
    }
    for (int v = situ_end; v < down_i; ++v) {
        const ggml_tensor * vn = cgraph->nodes[v];
        if ((vn->src[0] && ggml_cuda_tensor_produced_in_range(cgraph, situ_start, situ_end - situ_start, vn->src[0])) ||
            (vn->view_src && ggml_cuda_tensor_produced_in_range(cgraph, situ_start, situ_end - situ_start, vn->view_src))) {
            return 0;
        }
    }

    ggml_tensor * dn = cgraph->nodes[down_i];
    if (dn->op != GGML_OP_MUL_MAT_ID || (dn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            !dn->src[0] || !dn->src[1] || !dn->src[2] ||
            dn->src[1] != situ_dst || dn->src[0]->type != GGML_TYPE_NVFP4 ||
            dn->src[2]->type != GGML_TYPE_I32 || dn->type != GGML_TYPE_F32 ||
            dn->ne[2] < 64 || dn->ne[3] != 1 ||
            dn->ne[1] != gate->ne[1] || dn->ne[2] != gate->ne[2] ||
            ggml_mmid_window_n_local(dn) != 0 ||
            ggml_cuda_select_mmid_dispatch(dn, cc) != ggml_cuda_mmid_dispatch::MMQ ||
            ggml_cuda_tensor_produced_in_range(cgraph, situ_start, situ_end - situ_start, dn->src[0]) ||
            ggml_cuda_tensor_produced_in_range(cgraph, situ_start, situ_end - situ_start, dn->src[2])) {
        return 0;
    }

    ggml_cuda_situ_quant_args sq = {};
    sq.gate      = (const float *) gate->data;
    sq.up        = (const float *) up->data;
    sq.row_scale = row_scale ? (const float *) row_scale->data : nullptr;
    sq.g_s1      = gate->nb[1] / sizeof(float);
    sq.u_s1      = up->nb[1]   / sizeof(float);
    for (int k = 0; k < 4; ++k) {
        sq.s[k] = s[k];
        sq.b[k] = b[k];
    }

    // First try chaining into fused NVFP4 down + atomicAdd weighted reduction + short_conv (T >= 1024).
    if (const int n_moe = ggml_cuda_try_fuse_moe_reduce_short_conv(
            cuda_ctx, cgraph, down_i, fuse_end, &sq, gate, up, row_scale)) {
        return (down_i - situ_start) + n_moe;
    }

    // Otherwise (e.g. T = 512), fuse SITU directly into down's NVFP4 activation quantizer.
    if (ggml_cuda_mul_mat_q_nvfp4_situ(*cuda_ctx, dn->src[0], dn->src[2], dn, sq)) {
        ggml_cuda_launch_zero_foreign_rows(dn->src[2], dn, 0, (int32_t) dn->src[0]->ne[2], cuda_ctx->stream());
        return down_i - situ_start;
    }
    return 0;
}

// situ on merged gate_up (with up VIEW at slot 5, 10 nodes) or separate gate/up (9 nodes):
// SCALE -> TANH -> SCALE, SIGMOID, MUL, [VIEW(up),] SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    if (i + 9 > fuse_end) {
        return 0;
    }
    const bool has_up_view = (i + 10 <= fuse_end && cgraph->nodes[i + 5]->op == GGML_OP_VIEW);
    const int  n           = has_up_view ? 10 : 9;
    const int  u0          = has_up_view ? 6 : 5;

    static constexpr ggml_op core_ops[9] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    const int idxs[9] = { i, i + 1, i + 2, i + 3, i + 4, i + u0, i + u0 + 1, i + u0 + 2, i + u0 + 3 };

    for (int k = 0; k < 9; ++k) {
        if (cgraph->nodes[idxs[k]]->op != core_ops[k]) {
            return 0;
        }
    }

    ggml_tensor * nd[9];
    for (int k = 0; k < 9; ++k) {
        nd[k] = cgraph->nodes[idxs[k]];
    }

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = has_up_view ? cgraph->nodes[i + 5] : nd[5]->src[0];
    const ggml_tensor * up_origin = has_up_view ? up->view_src : up;
    for (int k = 0; k < n; ++k) {
        if (gate == cgraph->nodes[i + k] || up_origin == cgraph->nodes[i + k]) {
            return 0;
        }
    }

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[6]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[5]->src[0] != up || nd[6]->src[0] != nd[5] || nd[7]->src[0] != nd[6] || !is_mul_of(nd[8], nd[4], nd[7])) {
        return 0;
    }

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[8]) || !ggml_is_contiguous(nd[8])) {
        return 0;
    }
    for (int k = 0; k < 9; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, core_ops, &out, 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[5], 0), ggml_get_op_params_f32(nd[7], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[5], 1), ggml_get_op_params_f32(nd[7], 1),
    };

    if (const int n_fused = ggml_cuda_try_fuse_situ_nvfp4_down(
            cuda_ctx, cgraph, i, i + n, nd[8], gate, up, nullptr, s, b, fuse_end)) {
        return n_fused;
    }

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[8]);
    return n - 1;
}

// per-row scaled situ on merged gate_up (12 nodes):
// MUL(raw, row_scale) -> VIEW(gate) -> SCALE -> TANH -> SCALE, SIGMOID, MUL, VIEW(up) -> SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_scaled_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    if (i + 12 > fuse_end) {
        return 0;
    }

    static constexpr ggml_op ops[12] = {
        GGML_OP_MUL,
        GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };

    ggml_tensor * nd[12];
    int idxs[12];
    for (int k = 0; k < 12; ++k) {
        idxs[k] = i + k;
        nd[k]   = cgraph->nodes[i + k];
        if (nd[k]->op != ops[k] || nd[k]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    const ggml_tensor * mul = nd[0];
    if (!mul->src[0] || !mul->src[1]) {
        return 0;
    }
    const ggml_tensor * raw       = nullptr;
    const ggml_tensor * row_scale = nullptr;
    if (mul->src[0]->ne[0] == mul->ne[0] && mul->src[1]->ne[0] == 1) {
        raw       = mul->src[0];
        row_scale = mul->src[1];
    } else if (mul->src[1]->ne[0] == mul->ne[0] && mul->src[0]->ne[0] == 1) {
        raw       = mul->src[1];
        row_scale = mul->src[0];
    } else {
        return 0;
    }

    if (raw->type != GGML_TYPE_F32 || row_scale->type != GGML_TYPE_F32 ||
            raw->nb[0] != sizeof(float) || (raw->ne[0] & 1) != 0 ||
            !ggml_are_same_shape(raw, mul) || !ggml_is_contiguous(mul) ||
            row_scale->ne[1] != raw->ne[1] || row_scale->ne[2] != raw->ne[2] || row_scale->ne[3] != raw->ne[3]) {
        return 0;
    }

    const int64_t n_ff = raw->ne[0] / 2;
    const ggml_tensor * gate_v = nd[1];
    const ggml_tensor * up_v   = nd[7];
    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (gate_v->view_src != mul || gate_v->view_offs != 0 ||
            up_v->view_src != mul || up_v->view_offs != (size_t) n_ff * sizeof(float) ||
            gate_v->ne[0] != n_ff || gate_v->ne[1] != raw->ne[1] || gate_v->ne[2] != raw->ne[2] || gate_v->ne[3] != raw->ne[3] ||
            gate_v->nb[0] != mul->nb[0] || gate_v->nb[1] != mul->nb[1] || gate_v->nb[2] != mul->nb[2] || gate_v->nb[3] != mul->nb[3] ||
            up_v->nb[0] != mul->nb[0] || up_v->nb[1] != mul->nb[1] || up_v->nb[2] != mul->nb[2] || up_v->nb[3] != mul->nb[3] ||
            !ggml_are_same_shape(gate_v, up_v) || !ggml_are_same_shape(gate_v, nd[11]) || !ggml_is_contiguous(nd[11]) ||
            ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_TANH ||
            ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_SIGMOID ||
            ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH ||
            nd[2]->src[0] != gate_v || nd[3]->src[0] != nd[2] || nd[4]->src[0] != nd[3] ||
            nd[5]->src[0] != gate_v || !is_mul_of(nd[6], nd[4], nd[5]) ||
            nd[8]->src[0] != up_v   || nd[9]->src[0] != nd[8] || nd[10]->src[0] != nd[9] ||
            !is_mul_of(nd[11], nd[6], nd[10])) {
        return 0;
    }

    const int out = i + 11;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 12, ops, &out, 1) ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, 12, raw) ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, 12, row_scale)) {
        return 0;
    }

    ggml_tensor gate_raw = *gate_v;
    gate_raw.data        = (char *) raw->data;
    gate_raw.view_src    = nullptr;
    gate_raw.view_offs   = 0;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        gate_raw.nb[d] = raw->nb[d];
    }
    ggml_tensor up_raw = gate_raw;
    up_raw.data        = (char *) raw->data + (size_t) n_ff * sizeof(float);

    const float s[4] = {
        ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[4], 0),
        ggml_get_op_params_f32(nd[8], 0), ggml_get_op_params_f32(nd[10], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[4], 1),
        ggml_get_op_params_f32(nd[8], 1), ggml_get_op_params_f32(nd[10], 1),
    };

    ggml_tensor * dst = nd[11];
    if (const int n_fused = ggml_cuda_try_fuse_situ_nvfp4_down(
            cuda_ctx, cgraph, i, i + 12, dst, &gate_raw, &up_raw, row_scale, s, b, fuse_end)) {
        return n_fused;
    }

    if (ggml_cuda_tensors_overlap(dst, raw) || ggml_cuda_tensors_overlap(dst, row_scale)) {
        ggml_cuda_pool_alloc<float> tmp(cuda_ctx->pool(), ggml_nelements(dst));
        ggml_tensor dst_tmp = *dst;
        dst_tmp.data        = tmp.get();
        ggml_cuda_op_situ(*cuda_ctx, &gate_raw, &up_raw, s, b, &dst_tmp, row_scale);
        CUDA_CHECK(cudaMemcpyAsync(dst->data, tmp.get(), ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
    } else {
        ggml_cuda_op_situ(*cuda_ctx, &gate_raw, &up_raw, s, b, dst, row_scale);
    }
    return 11;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX, TRANSPOSE -> CONT -> MUL_MAT
static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= fuse_end) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    // Match both topological orders:
    //   [Q, ne, T] (mm2 = mul_mat(sm, ct)): [REPEAT], MUL_MAT(mm1), SOFT_MAX(sm), TRANSPOSE(tr), CONT(ct), MUL_MAT(mm2)
    //   [ne, Q, T] (mm2 = mul_mat(ct, sm)): TRANSPOSE(tr), CONT(ct), [REPEAT], MUL_MAT(mm1), SOFT_MAX(sm), MUL_MAT(mm2)
    const bool tr_first = cgraph->nodes[j + 1]->op == GGML_OP_TRANSPOSE;
    const bool has_rep  = tr_first
        ? (j + 3 < fuse_end && cgraph->nodes[j + 3]->op == GGML_OP_REPEAT)
        : (cgraph->nodes[j + 1]->op == GGML_OP_REPEAT);

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (tr_first) {
        ops[n++] = GGML_OP_TRANSPOSE;
        ops[n++] = GGML_OP_CONT;
        if (has_rep) {
            ops[n++] = GGML_OP_REPEAT;
        }
        ops[n++] = GGML_OP_MUL_MAT;
        ops[n++] = GGML_OP_SOFT_MAX;
    } else {
        if (has_rep) {
            ops[n++] = GGML_OP_REPEAT;
        }
        ops[n++] = GGML_OP_MUL_MAT;
        ops[n++] = GGML_OP_SOFT_MAX;
        ops[n++] = GGML_OP_TRANSPOSE;
        ops[n++] = GGML_OP_CONT;
    }
    ops[n++] = GGML_OP_MUL_MAT;

    if (i + n > fuse_end) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * tr  = tr_first ? cgraph->nodes[j + 1] : cgraph->nodes[i + n - 3];
    const ggml_tensor * ct  = tr_first ? cgraph->nodes[j + 2] : cgraph->nodes[i + n - 2];
    const ggml_tensor * rep = has_rep  ? cgraph->nodes[tr_first ? j + 3 : j + 1] : nullptr;
    const ggml_tensor * mm1 = tr_first ? cgraph->nodes[i + n - 3] : cgraph->nodes[i + n - 5];
    const ggml_tensor * sm  = tr_first ? cgraph->nodes[i + n - 2] : cgraph->nodes[i + n - 4];
    ggml_tensor *       mm2 = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    const bool dst_q_major  = (mm2->src[0] == sm && mm2->src[1] == ct);
    const bool dst_ne_major = (mm2->src[0] == ct && mm2->src[1] == sm);
    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != cc || ct->src[0] != tr || (!dst_q_major && !dst_ne_major)) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, mm2 }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    const bool shape_ok = dst_ne_major ? (mm2->ne[0] == ne && mm2->ne[1] == Q) : (mm2->ne[0] == Q && mm2->ne[1] == ne);
    const ggml_tensor * eff_query = mm1->src[1];
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        T > 65535 || Q > 65535 ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        eff_query->ne[0] != ne || eff_query->ne[1] != Q || eff_query->ne[2] != T || eff_query->ne[3] != 1 ||
        !shape_ok || mm2->ne[2] != T || mm2->ne[3] != 1 || !ggml_is_contiguous(mm2) ||
        ggml_cuda_tensor_produced_in_range(cgraph, i, n, stack) ||
        ggml_cuda_tensor_produced_in_range(cgraph, i, n, cur) ||
        ggml_cuda_tensor_produced_in_range(cgraph, i, n, query)) {
        return 0;
    }

    const float eps = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;

    // Optional trailing [RESHAPE] -> RMS_NORM -> MUL(weight) when Q == 1 and dst_ne_major.
    if (dst_ne_major && Q == 1 && i + n + 2 <= fuse_end) {
        const bool has_post_rs = cgraph->nodes[i + n]->op == GGML_OP_RESHAPE;
        const int  rn_idx      = i + n + (has_post_rs ? 1 : 0);
        const int  mul_idx     = rn_idx + 1;
        if (mul_idx < fuse_end &&
                cgraph->nodes[rn_idx]->op == GGML_OP_RMS_NORM &&
                cgraph->nodes[mul_idx]->op == GGML_OP_MUL) {
            const ggml_tensor * post_rs = has_post_rs ? cgraph->nodes[i + n] : nullptr;
            const ggml_tensor * post_rn = cgraph->nodes[rn_idx];
            ggml_tensor *       post_m  = cgraph->nodes[mul_idx];
            const ggml_tensor * rn_in   = has_post_rs ? post_rs : (const ggml_tensor *) mm2;
            const bool rs_ok = !has_post_rs || (post_rs->src[0] == mm2 && post_rs->ne[0] == ne &&
                    post_rs->ne[1] == T && post_rs->ne[2] == 1 && post_rs->ne[3] == 1);
            const ggml_tensor * post_w = nullptr;
            if (post_m->src[0] == post_rn) {
                post_w = post_m->src[1];
            } else if (post_m->src[1] == post_rn) {
                post_w = post_m->src[0];
            }
            if (rs_ok && post_rn->src[0] == rn_in && post_rn->type == GGML_TYPE_F32 &&
                    post_w != nullptr && post_w->type == GGML_TYPE_F32 && ggml_is_contiguous(post_w) &&
                    post_w->ne[0] == ne && post_w->ne[1] == 1 && post_w->ne[2] == 1 && post_w->ne[3] == 1 &&
                    post_m->type == GGML_TYPE_F32 && ggml_is_contiguous(post_m) &&
                    post_m->ne[0] == ne && ggml_nelements(post_m) == ne * T) {
                ggml_op ops_ext[11];
                for (int k = 0; k < n; ++k) {
                    ops_ext[k] = ops[k];
                }
                int n_ext = n;
                if (has_post_rs) {
                    ops_ext[n_ext++] = GGML_OP_RESHAPE;
                }
                ops_ext[n_ext++] = GGML_OP_RMS_NORM;
                ops_ext[n_ext++] = GGML_OP_MUL;
                const int out_ext = i + n_ext - 1;
                const bool post_disjoint =
                    !ggml_cuda_tensors_overlap(post_m, stack) &&
                    !ggml_cuda_tensors_overlap(post_m, cur) &&
                    !ggml_cuda_tensors_overlap(post_m, query) &&
                    !ggml_cuda_tensors_overlap(post_m, post_w);
                if (!ggml_cuda_tensor_produced_in_range(cgraph, i, n_ext, post_w) &&
                        ggml_can_fuse_subgraph(cgraph, i, n_ext, ops_ext, &out_ext, 1)) {
                    const float post_eps = ggml_get_op_params_f32(post_rn, 0);
                    if (post_disjoint) {
                        ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query,
                                ggml_get_op_params_f32(sm, 0), post_m, dst_ne_major, post_w, post_eps);
                    } else {
                        const size_t nbytes = ggml_nbytes(post_m);
                        ggml_cuda_pool_alloc<char> staged(cuda_ctx->pool(), nbytes);
                        ggml_tensor post_tmp = *post_m;
                        post_tmp.data = staged.ptr;
                        ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query,
                                ggml_get_op_params_f32(sm, 0), &post_tmp, dst_ne_major, post_w, post_eps);
                        CUDA_CHECK(cudaMemcpyAsync(post_m->data, staged.ptr, nbytes, cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
                    }
                    return n_ext - 1;
                }
            }
        }
    }

    // Optional trailing 3x (VIEW(mm2, j) -> [CONT] -> RMS_NORM -> MUL(weight[j])) when Q == 3 and dst_ne_major.
    if (dst_ne_major && Q == 3) {
        ggml_op ops_ext[20];
        for (int k = 0; k < n; ++k) {
            ops_ext[k] = ops[k];
        }
        int n_ext = n;
        int outs_ext[3] = { -1, -1, -1 };
        ggml_tensor *       post_m[3] = { nullptr, nullptr, nullptr };
        const ggml_tensor * post_w[3] = { nullptr, nullptr, nullptr };
        float post_eps = 0.0f;
        bool ok3 = true;
        const size_t exp_nb1 = (T == 1) ? mm2->nb[1] : mm2->nb[2];
        for (int qj = 0; qj < 3 && ok3; ++qj) {
            const int v_idx = i + n_ext;
            if (v_idx + 2 >= fuse_end || cgraph->nodes[v_idx]->op != GGML_OP_VIEW) {
                ok3 = false;
                break;
            }
            const ggml_tensor * vw = cgraph->nodes[v_idx];
            if (vw->view_src != mm2 || vw->view_offs != (size_t) qj * mm2->nb[1] ||
                    vw->ne[0] != ne || vw->ne[1] != T || vw->ne[2] != 1 || vw->ne[3] != 1 ||
                    vw->nb[0] != sizeof(float) || (T > 1 && vw->nb[1] != exp_nb1)) {
                ok3 = false;
                break;
            }
            ops_ext[n_ext++] = GGML_OP_VIEW;
            const ggml_tensor * rn_in = vw;
            if (i + n_ext < fuse_end && cgraph->nodes[i + n_ext]->op == GGML_OP_CONT) {
                const ggml_tensor * ct_v = cgraph->nodes[i + n_ext];
                if (ct_v->src[0] != vw || ct_v->type != GGML_TYPE_F32) {
                    ok3 = false;
                    break;
                }
                ops_ext[n_ext++] = GGML_OP_CONT;
                rn_in = ct_v;
            }
            if (i + n_ext + 1 >= fuse_end ||
                    cgraph->nodes[i + n_ext]->op != GGML_OP_RMS_NORM ||
                    cgraph->nodes[i + n_ext + 1]->op != GGML_OP_MUL) {
                ok3 = false;
                break;
            }
            const ggml_tensor * rn = cgraph->nodes[i + n_ext];
            ggml_tensor *       ml = cgraph->nodes[i + n_ext + 1];
            const ggml_tensor * pw = (ml->src[0] == rn) ? ml->src[1] : (ml->src[1] == rn ? ml->src[0] : nullptr);
            const float eps_j = ggml_get_op_params_f32(rn, 0);
            if (qj == 0) {
                post_eps = eps_j;
            }
            if (rn->src[0] != rn_in || rn->type != GGML_TYPE_F32 || eps_j != post_eps ||
                    pw == nullptr || pw->type != GGML_TYPE_F32 || !ggml_is_contiguous(pw) ||
                    pw->ne[0] != ne || pw->ne[1] != 1 || pw->ne[2] != 1 || pw->ne[3] != 1 ||
                    ml->type != GGML_TYPE_F32 || !ggml_is_contiguous(ml) ||
                    ml->ne[0] != ne || ggml_nelements(ml) != ne * T) {
                ok3 = false;
                break;
            }
            ops_ext[n_ext++] = GGML_OP_RMS_NORM;
            ops_ext[n_ext++] = GGML_OP_MUL;
            outs_ext[qj] = i + n_ext - 1;
            post_m[qj]   = ml;
            post_w[qj]   = pw;
        }
        bool post3_disjoint = ok3;
        for (int qj = 0; qj < 3 && post3_disjoint; ++qj) {
            if (ggml_cuda_tensors_overlap(post_m[qj], stack) ||
                    ggml_cuda_tensors_overlap(post_m[qj], cur) ||
                    ggml_cuda_tensors_overlap(post_m[qj], query)) {
                post3_disjoint = false;
            }
            for (int wk = 0; wk < 3 && post3_disjoint; ++wk) {
                if (ggml_cuda_tensors_overlap(post_m[qj], post_w[wk])) {
                    post3_disjoint = false;
                }
            }
        }
        if (post3_disjoint &&
                !ggml_cuda_tensor_produced_in_range(cgraph, i, n_ext, post_w[0]) &&
                !ggml_cuda_tensor_produced_in_range(cgraph, i, n_ext, post_w[1]) &&
                !ggml_cuda_tensor_produced_in_range(cgraph, i, n_ext, post_w[2]) &&
                !ggml_cuda_tensors_overlap(post_m[0], post_m[1]) &&
                !ggml_cuda_tensors_overlap(post_m[0], post_m[2]) &&
                !ggml_cuda_tensors_overlap(post_m[1], post_m[2]) &&
                ggml_can_fuse_subgraph(cgraph, i, n_ext, ops_ext, outs_ext, 3) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ext, outs_ext, 3)) {
            ggml_cuda_op_depth_mix_post3(*cuda_ctx, stack, cur, has_norm, eps, query,
                    ggml_get_op_params_f32(sm, 0), post_m, post_w, post_eps);
            return n_ext - 1;
        }
    }

    // Optional trailing Qx (VIEW(mm2, j) -> CONT) when Q in {3, 4} and dst_ne_major (eliminates Q strided D2D copies).
    if (dst_ne_major && (Q == 3 || Q == 4) && T > 1 && i + n + 2 * Q <= fuse_end) {
        ggml_op ops_ext[16];
        for (int k = 0; k < n; ++k) {
            ops_ext[k] = ops[k];
        }
        int n_ext = n;
        int outs_ext[4] = { -1, -1, -1, -1 };
        ggml_tensor * split_dst[4] = { nullptr, nullptr, nullptr, nullptr };
        bool ok_sp = true;
        const size_t exp_nb1 = mm2->nb[2];
        for (int qj = 0; qj < (int) Q && ok_sp; ++qj) {
            const int v_idx = i + n_ext;
            const int c_idx = v_idx + 1;
            if (c_idx >= fuse_end ||
                    cgraph->nodes[v_idx]->op != GGML_OP_VIEW ||
                    cgraph->nodes[c_idx]->op != GGML_OP_CONT) {
                ok_sp = false;
                break;
            }
            const ggml_tensor * vw = cgraph->nodes[v_idx];
            ggml_tensor *       ct_v = cgraph->nodes[c_idx];
            if (vw->view_src != mm2 || vw->view_offs != (size_t) qj * mm2->nb[1] ||
                    vw->ne[0] != ne || vw->ne[1] != T || vw->ne[2] != 1 || vw->ne[3] != 1 ||
                    vw->nb[0] != sizeof(float) || vw->nb[1] != exp_nb1 ||
                    ct_v->src[0] != vw || ct_v->type != GGML_TYPE_F32 ||
                    !ggml_is_contiguous(ct_v) || ct_v->ne[0] != ne || ggml_nelements(ct_v) != ne * T) {
                ok_sp = false;
                break;
            }
            ops_ext[n_ext++] = GGML_OP_VIEW;
            ops_ext[n_ext++] = GGML_OP_CONT;
            outs_ext[qj]  = c_idx;
            split_dst[qj] = ct_v;
        }
        bool sp_disjoint = ok_sp;
        for (int qj = 0; qj < (int) Q && sp_disjoint; ++qj) {
            if (ggml_cuda_tensors_overlap(split_dst[qj], stack) ||
                    ggml_cuda_tensors_overlap(split_dst[qj], cur) ||
                    ggml_cuda_tensors_overlap(split_dst[qj], query)) {
                sp_disjoint = false;
            }
            for (int qk = qj + 1; qk < (int) Q && sp_disjoint; ++qk) {
                if (ggml_cuda_tensors_overlap(split_dst[qj], split_dst[qk])) {
                    sp_disjoint = false;
                }
            }
        }
        if (ok_sp && ggml_can_fuse_subgraph(cgraph, i, n_ext, ops_ext, outs_ext, (int) Q)) {
            if (sp_disjoint) {
                ggml_cuda_op_depth_mix_split(*cuda_ctx, stack, cur, has_norm, eps, query,
                        ggml_get_op_params_f32(sm, 0), split_dst, (int) Q);
                return n_ext - 1;
            } else {
                // Output aliased a dead input: stage into pool, then copy out cleanly.
                const size_t one_bytes = ggml_nbytes(split_dst[0]);
                ggml_cuda_pool_alloc<char> staged(cuda_ctx->pool(), one_bytes * (size_t) Q);
                ggml_tensor tmp_t[4];
                ggml_tensor * tmp_p[4];
                for (int qj = 0; qj < (int) Q; ++qj) {
                    tmp_t[qj] = *split_dst[qj];
                    tmp_t[qj].data = staged.ptr + (size_t) qj * one_bytes;
                    tmp_p[qj] = &tmp_t[qj];
                }
                ggml_cuda_op_depth_mix_split(*cuda_ctx, stack, cur, has_norm, eps, query,
                        ggml_get_op_params_f32(sm, 0), tmp_p, (int) Q);
                for (int qj = 0; qj < (int) Q; ++qj) {
                    CUDA_CHECK(cudaMemcpyAsync(split_dst[qj]->data, tmp_t[qj].data, one_bytes,
                            cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
                }
                return n_ext - 1;
            }
        }
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1)) {
        return 0;
    }

    const bool mm2_disjoint =
        !ggml_cuda_tensors_overlap(mm2, stack) &&
        !ggml_cuda_tensors_overlap(mm2, cur) &&
        !ggml_cuda_tensors_overlap(mm2, query);
    if (mm2_disjoint) {
        ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), mm2, dst_ne_major);
    } else {
        const size_t nbytes = ggml_nbytes(mm2);
        ggml_cuda_pool_alloc<char> staged(cuda_ctx->pool(), nbytes);
        ggml_tensor mm2_tmp = *mm2;
        mm2_tmp.data = staged.ptr;
        ggml_cuda_op_depth_mix(*cuda_ctx, stack, cur, has_norm, eps, query, ggml_get_op_params_f32(sm, 0), &mm2_tmp, dst_ne_major);
        CUDA_CHECK(cudaMemcpyAsync(mm2->data, staged.ptr, nbytes, cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
    }
    return n - 1;
}

// relative-position bias: PAD(w, 0, 1, 0, 0) -> MUL_MAT(pad, r) -> [RESHAPE(sinks)] -> SUB
static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    if (i + 3 > fuse_end) {
        return 0;
    }
    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    if (pad->op != GGML_OP_PAD || mm->op != GGML_OP_MUL_MAT || mm->src[0] != pad) {
        return 0;
    }

    const bool has_rs = i + 3 < fuse_end && cgraph->nodes[i + 2]->op == GGML_OP_RESHAPE;
    const int  n      = has_rs ? 4 : 3;
    if (i + n > fuse_end) {
        return 0;
    }
    const ggml_tensor * rs  = has_rs ? cgraph->nodes[i + 2] : nullptr;
    ggml_tensor *       sub = cgraph->nodes[i + n - 1];
    if (sub->op != GGML_OP_SUB || sub->src[0] != mm || (has_rs && sub->src[1] != rs)) {
        return 0;
    }

    const int32_t * p = (const int32_t *) pad->op_params;
    if (p[0] != 0 || p[1] != 0 || p[2] != 0 || p[3] != 1 ||
            p[4] != 0 || p[5] != 0 || p[6] != 0 || p[7] != 0 || p[8] != 0) {
        return 0;
    }

    const ggml_tensor * w     = pad->src[0];
    const ggml_tensor * r     = mm->src[1];
    const ggml_tensor * sinks = sub->src[1];
    if (w->type != GGML_TYPE_F32 || pad->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 ||
            mm->type != GGML_TYPE_F32 || sinks->type != GGML_TYPE_F32 || sub->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(sinks) || !ggml_is_contiguous(sub)) {
        return 0;
    }
    const int64_t d_rel  = w->ne[0];
    const int64_t n_ext  = w->ne[1];
    const int64_t n_head = r->ne[1];
    const int64_t T      = r->ne[2];
    if (w->ne[2] != 1 || w->ne[3] != 1 || r->ne[0] != d_rel || r->ne[3] != 1 ||
            sinks->ne[0] != 1 || sinks->ne[1] != n_head || sinks->ne[2] != T || sinks->ne[3] != 1 ||
            sub->ne[0] != n_ext + 1 || sub->ne[1] != n_head || sub->ne[2] != T || sub->ne[3] != 1 ||
            T > 65535 || n_head > 65535 || n_ext > 65535 * 32) {
        return 0;
    }

    // Exclude the optional external-source RESHAPE view (rs) from ggml_can_fuse_subgraph_ext because
    // ggml_can_fuse_subgraph_ext rejects views whose view_src (sinks) lies outside the subgraph.
    // rs is a zero-cost view of external `sinks`, so it remains valid unchanged.
    const int idxs[3]    = { i, i + 1, i + n - 1 };
    const ggml_op ops[3] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out        = i + n - 1;
    if (ggml_cuda_tensor_produced_in_range(cgraph, i, n, w) ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, n, r) ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, n, sinks) ||
            !ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops, &out, 1) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    if (!ggml_cuda_try_defer_rel_bias(cuda_ctx, cgraph, i, n, fuse_end, sub, w, r, sinks,
            false, nullptr, 0.0f, 1.0f, 0.0f, nullptr)) {
        ggml_cuda_op_rel_bias(*cuda_ctx, w, r, sinks, sub);
    }
    return n - 1;
}

struct loop_ctrl_match_info {
    const ggml_tensor * cur     = nullptr;
    const ggml_tensor * msg     = nullptr;
    const ggml_tensor * wd      = nullptr;
    const ggml_tensor * wg      = nullptr;
    const ggml_tensor * wf      = nullptr;
    ggml_tensor *       down    = nullptr;
    ggml_tensor *       ctrl_d  = nullptr;
    const ggml_tensor * norm_w  = nullptr;
    ggml_tensor *       out_d   = nullptr;
    int                 start   = 0;
    int                 end     = 0; // exclusive
    int                 out_idx = 0;
    int64_t             ne      = 0;
    int64_t             T       = 0;
    int64_t             rank    = 0;
    float               eps     = 0.0f;
    float               norm_eps = 0.0f;
    bool                has_norm = false;
};

static bool ggml_cuda_match_one_loop_ctrl(const ggml_cgraph * cgraph, int i, int fuse_end, loop_ctrl_match_info & m, bool try_post_norm) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > fuse_end) {
        return false;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return false;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_RESHAPE || cc->src[1]->op != GGML_OP_RESHAPE) {
        return false;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    ggml_tensor *       down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return false;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    if (!ggml_is_contiguous(cur) || !ggml_is_contiguous(msg) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        cc->src[0]->ne[0] != ne || cc->src[0]->ne[1] != 1 || cc->src[0]->ne[2] != T || cc->src[0]->ne[3] != 1 ||
        cc->src[1]->ne[0] != ne || cc->src[1]->ne[1] != 1 || cc->src[1]->ne[2] != T || cc->src[1]->ne[3] != 1 ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return false;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, wd, wf, wg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return false;
    }

    m.cur     = cur;
    m.msg     = msg;
    m.wd      = wd;
    m.wg      = wg;
    m.wf      = wf;
    m.down    = down;
    m.ctrl_d  = dst;
    m.out_d   = dst;
    m.start   = i;
    m.end     = i + n;
    m.out_idx = i + n - 1;
    m.ne      = ne;
    m.T       = T;
    m.rank    = rank;
    m.eps     = ggml_get_op_params_f32(nd[1], 0);
    m.has_norm = false;

    if (try_post_norm && i + n + 2 <= fuse_end &&
            cgraph->nodes[i + n]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + n + 1]->op == GGML_OP_MUL) {
        const ggml_tensor * rn  = cgraph->nodes[i + n];
        ggml_tensor *       mul = cgraph->nodes[i + n + 1];
        const ggml_tensor * nw  = mul->src[0] == rn ? mul->src[1] : (mul->src[1] == rn ? mul->src[0] : nullptr);
        if (rn->src[0] == dst && rn->type == GGML_TYPE_F32 &&
                nw != nullptr && nw->type == GGML_TYPE_F32 && ggml_is_contiguous(nw) &&
                nw->ne[0] == ne && nw->ne[1] == 1 && nw->ne[2] == 1 && nw->ne[3] == 1 &&
                mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) && ggml_are_same_shape(mul, dst)) {
            m.norm_w   = nw;
            m.out_d    = mul;
            m.norm_eps = ggml_get_op_params_f32(rn, 0);
            m.end      = i + n + 2;
            m.out_idx  = i + n + 1;
            m.has_norm = true;
        }
    }
    return true;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD [-> RMS_NORM -> MUL(norm_w)]
// Also batches 3 consecutive independent controllers (Q, K, V) into 1 batched down + 1 batched up (+ 1 batched rms_norm).
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    loop_ctrl_match_info m0;
    if (!ggml_cuda_match_one_loop_ctrl(cgraph, i, fuse_end, m0, true)) {
        return 0;
    }

    // Prefill path (T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS): fuse the 12-node loop controller via
    // pair_rms_norm -> cuBLAS TF32 down -> fused TF32 MMA up+tanh+blend (leaving trailing RMS_NORM+MUL
    // separate so rms_norm_mul_bcast_f32 preserves retain_bf16 for downstream BF16 projections).
    if (m0.T > GGML_CUDA_LOOP_CTRL_MAX_TOKENS) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
            return 0;
        }
        static constexpr ggml_op prefill_ops[12] = {
            GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
            GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
        };
        if (ggml_cuda_tensor_produced_in_range(cgraph, i, 12, m0.cur) ||
                ggml_cuda_tensor_produced_in_range(cgraph, i, 12, m0.msg) ||
                ggml_cuda_tensor_produced_in_range(cgraph, i, 12, m0.wd) ||
                ggml_cuda_tensor_produced_in_range(cgraph, i, 12, m0.wg) ||
                ggml_cuda_tensor_produced_in_range(cgraph, i, 12, m0.wf)) {
            return 0;
        }
        const int out_dst = i + 11;
        const int outs_both[2] = { i + 3, i + 11 };
        const bool down_is_internal = ggml_can_fuse_subgraph(cgraph, i, 12, prefill_ops, &out_dst, 1);
        if (!down_is_internal && !ggml_can_fuse_subgraph(cgraph, i, 12, prefill_ops, outs_both, 2)) {
            return 0;
        }
        // ctrl_d may alias cur or msg in-place (exact same address, since pair_rms_norm finishes before up_blend
        // and each thread reads cur/msg before writing the exact same element in dst), but must not partially overlap
        // cur/msg or overlap weights.
        const bool cur_ip = m0.ctrl_d->data == m0.cur->data;
        const bool msg_ip = m0.ctrl_d->data == m0.msg->data;
        if ((!cur_ip && ggml_cuda_tensors_overlap(m0.ctrl_d, m0.cur)) ||
                (!msg_ip && ggml_cuda_tensors_overlap(m0.ctrl_d, m0.msg)) ||
                ggml_cuda_tensors_overlap(m0.ctrl_d, m0.wd) ||
                ggml_cuda_tensors_overlap(m0.ctrl_d, m0.wg) ||
                ggml_cuda_tensors_overlap(m0.ctrl_d, m0.wf)) {
            return 0;
        }
        if (!down_is_internal) {
            if (ggml_cuda_tensors_overlap(m0.down, m0.cur) || ggml_cuda_tensors_overlap(m0.down, m0.msg) ||
                    ggml_cuda_tensors_overlap(m0.down, m0.wd) || ggml_cuda_tensors_overlap(m0.down, m0.wg) ||
                    ggml_cuda_tensors_overlap(m0.down, m0.wf) || ggml_cuda_tensors_overlap(m0.down, m0.ctrl_d)) {
                return 0;
            }
        } else {
            // Try batching 3 consecutive independent 12-node prefill controllers (Q, K, V).
            auto skip_views_p = [&](int pos) {
                while (pos < fuse_end && ggml_cuda_is_view_or_noop(cgraph->nodes[pos])) {
                    ++pos;
                }
                return pos;
            };
            const int i1 = skip_views_p(i + 12);
            loop_ctrl_match_info m1, m2;
            if (ggml_cuda_match_one_loop_ctrl(cgraph, i1, fuse_end, m1, false) &&
                    m1.ne == m0.ne && m1.T == m0.T && m1.rank == m0.rank && m1.eps == m0.eps) {
                const int i2 = skip_views_p(i1 + 12);
                if (ggml_cuda_match_one_loop_ctrl(cgraph, i2, fuse_end, m2, false) &&
                        m2.ne == m0.ne && m2.T == m0.T && m2.rank == m0.rank && m2.eps == m0.eps) {
                    const int total_n = i2 + 12 - i;
                    const int out1 = i1 + 11;
                    const int out2 = i2 + 11;
                    const loop_ctrl_match_info * ms[3] = { &m0, &m1, &m2 };
                    bool batch_ok =
                        ggml_can_fuse_subgraph(cgraph, i1, 12, prefill_ops, &out1, 1) &&
                        ggml_can_fuse_subgraph(cgraph, i2, 12, prefill_ops, &out2, 1);
                    for (int a = 0; batch_ok && a < 3; ++a) {
                        if (ggml_cuda_tensor_produced_in_range(cgraph, i, total_n, ms[a]->cur) ||
                                ggml_cuda_tensor_produced_in_range(cgraph, i, total_n, ms[a]->msg) ||
                                ggml_cuda_tensor_produced_in_range(cgraph, i, total_n, ms[a]->wd) ||
                                ggml_cuda_tensor_produced_in_range(cgraph, i, total_n, ms[a]->wg) ||
                                ggml_cuda_tensor_produced_in_range(cgraph, i, total_n, ms[a]->wf)) {
                            batch_ok = false;
                            break;
                        }
                        for (int b = 0; b < 3; ++b) {
                            if (a != b && ggml_cuda_tensors_overlap(ms[a]->ctrl_d, ms[b]->ctrl_d)) {
                                batch_ok = false;
                                break;
                            }
                            const bool cur_ip_same = (a == b) && (ms[a]->ctrl_d->data == ms[b]->cur->data);
                            const bool msg_ip_same = (a == b) && (ms[a]->ctrl_d->data == ms[b]->msg->data);
                            if ((!cur_ip_same && ggml_cuda_tensors_overlap(ms[a]->ctrl_d, ms[b]->cur)) ||
                                    (!msg_ip_same && ggml_cuda_tensors_overlap(ms[a]->ctrl_d, ms[b]->msg)) ||
                                    ggml_cuda_tensors_overlap(ms[a]->ctrl_d, ms[b]->wd) ||
                                    ggml_cuda_tensors_overlap(ms[a]->ctrl_d, ms[b]->wg) ||
                                    ggml_cuda_tensors_overlap(ms[a]->ctrl_d, ms[b]->wf)) {
                                batch_ok = false;
                                break;
                            }
                        }
                    }
                    if (batch_ok) {
                        const ggml_tensor * cur3[3] = { m0.cur, m1.cur, m2.cur };
                        const ggml_tensor * msg3[3] = { m0.msg, m1.msg, m2.msg };
                        const ggml_tensor * wd3[3]  = { m0.wd,  m1.wd,  m2.wd  };
                        const ggml_tensor * wg3[3]  = { m0.wg,  m1.wg,  m2.wg  };
                        const ggml_tensor * wf3[3]  = { m0.wf,  m1.wf,  m2.wf  };
                        ggml_tensor * dst3[3]       = { m0.ctrl_d, m1.ctrl_d, m2.ctrl_d };
                        ggml_cuda_op_loop_ctrl_prefill_batch3(*cuda_ctx, cur3, msg3, m0.eps, wd3, wg3, wf3, dst3);
                        return total_n - 1;
                    }
                }
            }
        }
        ggml_cuda_op_loop_ctrl_prefill(*cuda_ctx, m0.cur, m0.msg, m0.eps, m0.wd, m0.wg, m0.wf,
            down_is_internal ? nullptr : m0.down, m0.ctrl_d);
        return 11;
#else
        return 0;
#endif
    }

    // Try batching 3 consecutive independent controllers (skipping only view/reshape ops between them).
    auto skip_views = [&](int pos) {
        while (pos < fuse_end && ggml_cuda_is_view_or_noop(cgraph->nodes[pos])) {
            ++pos;
        }
        return pos;
    };
    const int i1 = skip_views(m0.end);
    loop_ctrl_match_info m1, m2;
    if (ggml_cuda_match_one_loop_ctrl(cgraph, i1, fuse_end, m1, m0.has_norm) &&
            m1.has_norm == m0.has_norm && m1.ne == m0.ne && m1.T == m0.T && m1.rank == m0.rank &&
            m1.eps == m0.eps && (!m0.has_norm || m1.norm_eps == m0.norm_eps)) {
        const int i2 = skip_views(m1.end);
        if (ggml_cuda_match_one_loop_ctrl(cgraph, i2, fuse_end, m2, m0.has_norm) &&
                m2.has_norm == m0.has_norm && m2.ne == m0.ne && m2.T == m0.T && m2.rank == m0.rank &&
                m2.eps == m0.eps && (!m0.has_norm || m2.norm_eps == m0.norm_eps)) {
            const int total_n = m2.end - i;
            const loop_ctrl_match_info * ms[3] = { &m0, &m1, &m2 };
            bool can_batch = true;
            // Verify each individual controller subgraph (12 or 14 nodes < 32) is self-contained,
            // and that none of the 3 controllers consumes an output of another.
            static constexpr ggml_op ctrl_ops_14[14] = {
                GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT,
                GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
                GGML_OP_RMS_NORM, GGML_OP_MUL,
            };
            const int ctrl_n = m0.has_norm ? 14 : 12;
            for (int k = 0; k < 3 && can_batch; ++k) {
                const int out_k = ms[k]->out_idx;
                if (!ggml_can_fuse_subgraph(cgraph, ms[k]->start, ctrl_n, ctrl_ops_14, &out_k, 1)) {
                    can_batch = false;
                }
                if (can_batch) {
                    const ggml_tensor * ext_inputs[] = {
                        ms[k]->cur, ms[k]->msg, ms[k]->wd, ms[k]->wg, ms[k]->wf,
                        m0.has_norm ? ms[k]->norm_w : nullptr,
                    };
                    for (const ggml_tensor * ext : ext_inputs) {
                        if (ext && ggml_cuda_tensor_produced_in_range(cgraph, i, total_n, ext)) {
                            can_batch = false;
                            break;
                        }
                    }
                }
                for (int j = 0; j < 3 && can_batch; ++j) {
                    if (k != j) {
                        // When m0.has_norm is true, ggml_cuda_op_loop_ctrl_batch3 stages all 3 controller
                        // outputs into a disjoint pool buffer (ctrl_alloc) before rms_norm_mul_batch3 writes
                        // out_d[0..2], so out_d[k] overlapping dead cur[j]/msg[j] is safe.
                        if (ms[k]->cur == ms[j]->out_d || ms[k]->msg == ms[j]->out_d ||
                                ggml_cuda_tensors_overlap(ms[k]->out_d, ms[j]->out_d) ||
                                (!m0.has_norm && ggml_cuda_tensors_overlap(ms[k]->out_d, ms[j]->cur)) ||
                                (!m0.has_norm && ggml_cuda_tensors_overlap(ms[k]->out_d, ms[j]->msg)) ||
                                ggml_cuda_tensors_overlap(ms[k]->out_d, ms[j]->wd) ||
                                ggml_cuda_tensors_overlap(ms[k]->out_d, ms[j]->wg) ||
                                ggml_cuda_tensors_overlap(ms[k]->out_d, ms[j]->wf) ||
                                (m0.has_norm && ggml_cuda_tensors_overlap(ms[k]->out_d, ms[j]->norm_w))) {
                            can_batch = false;
                        }
                    } else {
                        const bool cur_ip = m0.has_norm || (ms[k]->out_d->data == ms[k]->cur->data && ms[k]->out_d->nb[1] == ms[k]->cur->nb[1]);
                        const bool msg_ip = m0.has_norm || (ms[k]->out_d->data == ms[k]->msg->data && ms[k]->out_d->nb[1] == ms[k]->msg->nb[1]);
                        if ((!cur_ip && ggml_cuda_tensors_overlap(ms[k]->out_d, ms[k]->cur)) ||
                                (!msg_ip && ggml_cuda_tensors_overlap(ms[k]->out_d, ms[k]->msg)) ||
                                ggml_cuda_tensors_overlap(ms[k]->out_d, ms[k]->wd) ||
                                ggml_cuda_tensors_overlap(ms[k]->out_d, ms[k]->wg) ||
                                ggml_cuda_tensors_overlap(ms[k]->out_d, ms[k]->wf) ||
                                (m0.has_norm && ggml_cuda_tensors_overlap(ms[k]->out_d, ms[k]->norm_w))) {
                            can_batch = false;
                        }
                    }
                }
            }
            if (can_batch) {
                const ggml_tensor * curs[3]   = { m0.cur,    m1.cur,    m2.cur    };
                const ggml_tensor * msgs[3]   = { m0.msg,    m1.msg,    m2.msg    };
                const ggml_tensor * wds[3]    = { m0.wd,     m1.wd,     m2.wd     };
                const ggml_tensor * wgs[3]    = { m0.wg,     m1.wg,     m2.wg     };
                const ggml_tensor * wfs[3]    = { m0.wf,     m1.wf,     m2.wf     };
                ggml_tensor *       dsts[3]   = { m0.out_d,  m1.out_d,  m2.out_d  };
                const ggml_tensor * normws[3] = {
                    m0.has_norm ? m0.norm_w : nullptr,
                    m0.has_norm ? m1.norm_w : nullptr,
                    m0.has_norm ? m2.norm_w : nullptr,
                };
                ggml_cuda_op_loop_ctrl_batch3(*cuda_ctx, curs, msgs, m0.eps, wds, wgs, wfs, dsts, normws, m0.norm_eps);
                return total_n - 1;
            }
        }
    }

    // Single controller fallback (12 nodes; gate is written to nd[3] unless internal/aliased, and dst to nd[11]).
    static constexpr ggml_op single_ops[12] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    if (ggml_cuda_tensor_produced_in_range(cgraph, i, 12, m0.cur) ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, 12, m0.msg) ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, 12, m0.wd) ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, 12, m0.wg) ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, 12, m0.wf)) {
        return 0;
    }
    const int out_dst = i + 11;
    const int outs_both[2] = { i + 3, i + 11 };
    const bool down_is_internal = ggml_can_fuse_subgraph(cgraph, i, 12, single_ops, &out_dst, 1);
    if (!down_is_internal && !ggml_can_fuse_subgraph(cgraph, i, 12, single_ops, outs_both, 2)) {
        return 0;
    }
    const bool cur_ip = m0.ctrl_d->data == m0.cur->data && m0.ctrl_d->nb[1] == m0.cur->nb[1];
    const bool msg_ip = m0.ctrl_d->data == m0.msg->data && m0.ctrl_d->nb[1] == m0.msg->nb[1];
    if ((!cur_ip && ggml_cuda_tensors_overlap(m0.ctrl_d, m0.cur)) ||
            (!msg_ip && ggml_cuda_tensors_overlap(m0.ctrl_d, m0.msg)) ||
            ggml_cuda_tensors_overlap(m0.ctrl_d, m0.wd) ||
            ggml_cuda_tensors_overlap(m0.ctrl_d, m0.wg) ||
            ggml_cuda_tensors_overlap(m0.ctrl_d, m0.wf)) {
        return 0;
    }
    if (!down_is_internal) {
        if (ggml_cuda_tensors_overlap(m0.down, m0.cur) || ggml_cuda_tensors_overlap(m0.down, m0.msg) ||
                ggml_cuda_tensors_overlap(m0.down, m0.wd) || ggml_cuda_tensors_overlap(m0.down, m0.wg) ||
                ggml_cuda_tensors_overlap(m0.down, m0.wf) || ggml_cuda_tensors_overlap(m0.down, m0.ctrl_d)) {
            return 0;
        }
    }

    ggml_cuda_op_loop_ctrl(*cuda_ctx, m0.cur, m0.msg, m0.eps, m0.wd, m0.wg, m0.wf, down_is_internal ? nullptr : m0.down, m0.ctrl_d);
    return 11;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale, +5 for KV write
    constexpr int MAX_NODES = 16 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > fuse_end) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > fuse_end) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1 ||
            (ar->flags & GGML_TENSOR_FLAG_OUTPUT) || (sb->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (cs->flags & GGML_TENSOR_FLAG_OUTPUT) || (ord->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (ar->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (sb->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (cs->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > fuse_end) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > fuse_end) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > fuse_end) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // Fused K/V tail: short_conv -> RESHAPE([128, H, T]) -> (L2_NORM -> SCALE | RMS_NORM) -> VIEW([C, T]) -> SET_ROWS(kv, view, idxs)
    if (S == 1 && C % 128 == 0 && k + 4 <= fuse_end && cgraph->nodes[k]->op == GGML_OP_RESHAPE) {
        const ggml_tensor * rsh = cgraph->nodes[k];
        const int64_t n_kv_heads = C / 128;
        if (rsh->src[0] == sc && rsh->ne[0] == 128 && rsh->ne[1] == n_kv_heads &&
                rsh->ne[2] == Ts && rsh->ne[3] == 1 && rsh->type == GGML_TYPE_F32) {
            const ggml_tensor * op1 = cgraph->nodes[k + 1];
            const bool try_k = op1->op == GGML_OP_L2_NORM && k + 5 <= fuse_end;
            const bool try_v = op1->op == GGML_OP_RMS_NORM;
            if ((try_k || try_v) && op1->src[0] == rsh && op1->type == GGML_TYPE_F32) {
                const int vw_idx = try_k ? k + 3 : k + 2;
                const int sr_idx = vw_idx + 1;
                const ggml_tensor * norm_out = try_k ? cgraph->nodes[k + 2] : op1;
                const ggml_tensor * vw = cgraph->nodes[vw_idx];
                const ggml_tensor * sr = cgraph->nodes[sr_idx];
                const bool k_sc_ok = !try_k || (norm_out->op == GGML_OP_SCALE && norm_out->src[0] == op1 && norm_out->type == GGML_TYPE_F32);
                const ggml_tensor * kv_idxs = sr->op == GGML_OP_SET_ROWS ? sr->src[1] : nullptr;
                const bool kv_type_ok = (sr->type == GGML_TYPE_F16 || sr->type == GGML_TYPE_BF16 || sr->type == GGML_TYPE_F32) &&
                    ggml_cuda_set_rows_direct_store_eligible(sr, C);
                if (k_sc_ok &&
                        vw->op == GGML_OP_VIEW && vw->view_src == norm_out && vw->view_offs == 0 &&
                        vw->ne[0] == C && vw->ne[1] == Ts && vw->ne[2] == 1 && vw->ne[3] == 1 && ggml_is_contiguous(vw) &&
                        sr->op == GGML_OP_SET_ROWS && sr->src[0] == vw && kv_type_ok &&
                        sr->nb[0] == ggml_type_size(sr->type) && sr->ne[0] == C && sr->ne[2] == 1 && sr->ne[3] == 1 &&
                        kv_idxs && (kv_idxs->type == GGML_TYPE_I64 || kv_idxs->type == GGML_TYPE_I32) &&
                        kv_idxs->ne[0] == Ts && kv_idxs->ne[1] == 1 && kv_idxs->ne[2] == 1 && kv_idxs->ne[3] == 1) {
                    const int n_sub_save = n_sub;
                    add_node(k);
                    add_node(k + 1);
                    if (try_k) {
                        add_node(k + 2);
                    }
                    add_node(vw_idx);
                    add_node(sr_idx);
                    const int outs_kv[] = { cpy_idx, sr_idx };
                    const bool past_in_place = Ts == 1 && kw == 1 &&
                        past->data == cell->data &&
                        (int64_t) (past->nb[1] / sizeof(float)) == ch_s;
                    const int span_kv = sr_idx - i + 1;
                    bool ok_kv = ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs_kv, 2) &&
                        !ggml_cuda_tensors_overlap(cell, sr);
                    for (const ggml_tensor * ext : { past, cur, w, dyn, kv_idxs }) {
                        if (ext && ggml_cuda_tensor_produced_in_range(cgraph, i, span_kv, ext)) {
                            ok_kv = false;
                        }
                    }
                    if (ok_kv) {
                        for (const ggml_tensor * src_t : { cur, w, dyn, kv_idxs }) {
                            if (src_t && ggml_cuda_tensors_overlap(cell, src_t)) {
                                ok_kv = false;
                            }
                        }
                        if (ggml_cuda_tensors_overlap(cell, past) && !past_in_place) {
                            ok_kv = false;
                        }
                        for (const ggml_tensor * src_t : { past, cur, w, dyn, kv_idxs }) {
                            if (src_t && ggml_cuda_tensors_overlap(sr, src_t)) {
                                ok_kv = false;
                            }
                        }
                    }
                    if (ok_kv) {
                        ggml_cuda_short_conv_kv_args kv_args = {};
                        kv_args.sc.past         = (const float *) past->data;
                        kv_args.sc.past_s1      = past->nb[1] / sizeof(float);
                        kv_args.sc.past_s2      = past->nb[2] / sizeof(float);
                        kv_args.sc.cur          = (const float *) cur->data;
                        kv_args.sc.w            = (const float *) w->data;
                        kv_args.sc.dyn          = dyn ? (const float *) dyn->data : nullptr;
                        kv_args.sc.dyn_s1       = dyn ? dyn->nb[1] / sizeof(float) : 0;
                        kv_args.sc.n_heads      = (int) n_heads;
                        kv_args.sc.res          = nullptr;
                        kv_args.sc.dst          = nullptr;
                        kv_args.sc.state        = (float *) cell->data;
                        kv_args.sc.state_slot_s = slot_s;
                        kv_args.sc.state_ch_s   = ch_s;
                        kv_args.sc.state_seq_s  = seq_s;
                        kv_args.sc.kw           = (int) kw;
                        kv_args.sc.run          = (int) Ts;
                        kv_args.sc.C            = (int) C;
                        kv_args.sc.K            = (int) K;
                        kv_args.sc.Ts           = (int) Ts;
                        kv_args.sc.S            = (int) S;
                        kv_args.sc.scale        = ggml_get_op_params_f32(sc, 0);
                        kv_args.sc.bias         = ggml_get_op_params_f32(sc, 1);
                        kv_args.kv_dst          = sr->data;
                        kv_args.kv_s1           = sr->nb[1] / ggml_type_size(sr->type);
                        kv_args.idxs            = kv_idxs->data;
                        kv_args.idx_s0          = kv_idxs->nb[0] / ggml_type_size(kv_idxs->type);
                        kv_args.idx_is_i64      = kv_idxs->type == GGML_TYPE_I64;
                        kv_args.kv_type         = sr->type;
                        kv_args.head_dim        = 128;
                        kv_args.n_kv_heads      = (int) n_kv_heads;
                        kv_args.is_v            = try_v;
                        kv_args.norm_eps        = ggml_get_op_params_f32(op1, 0);
                        kv_args.clip_scale      = try_k ? ggml_get_op_params_f32(norm_out, 0) : 1.0f;
                        kv_args.clip_bias       = try_k ? ggml_get_op_params_f32(norm_out, 1) : 0.0f;
                        ggml_cuda_op_short_conv_kv(*cuda_ctx, kv_args);
                        return sr_idx - i;
                    }
                    n_sub = n_sub_save;
                }
            }
        }
    }

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < fuse_end && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && !ggml_cuda_tensor_produced_in_range(cgraph, i, k - i, r) &&
            r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }
    for (const ggml_tensor * ext : { past, cur, w, dyn, resid }) {
        if (ext && ggml_cuda_tensor_produced_in_range(cgraph, i, n, ext)) {
            return 0;
        }
    }

    // the kernel reads past, cur, w, the taps and the residual and writes the state and dst. a thread reads the residual
    // and cur at a token right before it writes dst there, so dst may be either of them in place when one thread has
    // the whole sequence; any other overlap is rejected
    const bool cur_in_place = cur->data == dst->data;
    if ((cur_in_place && Ts > 64) || (!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    const bool past_in_place = Ts == 1 && kw == 1 &&
        past->data == cell->data &&
        (int64_t) (past->nb[1] / sizeof(float)) == ch_s &&
        (S == 1 || (int64_t) (past->nb[2] / sizeof(float)) == seq_s);
    for (const ggml_tensor * src : { w, dyn }) {
        if (src && ggml_cuda_tensors_overlap(cell, src)) {
            return 0;
        }
    }
    if (ggml_cuda_tensors_overlap(cell, past) && !past_in_place) {
        return 0;
    }
    for (const ggml_tensor * src : { past, w, dyn }) {
        if (src && ggml_cuda_tensors_overlap(dst, src)) {
            return 0;
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    ggml_cuda_short_conv_args args = {};
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = cur_in_place || Ts <= 8 ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    ggml_cuda_op_short_conv(*cuda_ctx, args);
    return n - 1;
}

// Fused [REPEAT->GET_ROWS(nvfp4 expert scale)] -> moe_weighted_reduction -> static short_conv -> [ADD(res)]
static int ggml_cuda_try_fuse_moe_reduce_short_conv(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i, int fuse_end,
        const ggml_cuda_situ_quant_args * situ_quant,
        const ggml_tensor * situ_gate, const ggml_tensor * situ_up,
        const ggml_tensor * situ_row_scale,
        const ggml_cuda_nvfp4_moe_gu_args * nvfp4_gu,
        const ggml_tensor * gu_scale_tbl) {
    const ggml_tensor * down_node = nullptr;
    bool is_nvfp4_prefill = false;
    int red_i = i;
    if (cgraph->nodes[i]->op == GGML_OP_MUL_MAT_ID) {
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const ggml_tensor * dn = cgraph->nodes[i];
        if ((dn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                !dn->src[0] || !dn->src[1] || !dn->src[2] ||
                ggml_cuda_mmid_host_routed(dn->src[0]) ||
                ggml_mmid_window_n_local(dn) != 0 ||
                dn->src[1]->type != GGML_TYPE_F32 ||
                (situ_quant == nullptr && nvfp4_gu == nullptr && dn->src[1]->nb[0] != sizeof(float)) ||
                dn->src[2]->type != GGML_TYPE_I32 || dn->type != GGML_TYPE_F32 ||
                dn->ne[3] != 1 || dn->ne[1] < 2 || dn->ne[1] > 8) {
            return 0;
        }
        const bool is_nvfp4 = dn->src[0]->type == GGML_TYPE_NVFP4;
        if (dn->ne[2] != 1) {
            if (!(is_nvfp4 && cc == GGML_CUDA_CC_BLACKWELL && blackwell_mma_available(cc) &&
                    ((nvfp4_gu != nullptr && dn->ne[2] >= 4) || dn->ne[2] >= 256) &&
                    dn->ne[0] % 128 == 0 &&
                    dn->src[0]->ne[0] >= 128 && dn->src[0]->ne[0] % 128 == 0)) {
                return 0;
            }
            is_nvfp4_prefill = true;
        }
        const bool is_mmvf  = !is_nvfp4_prefill && (dn->src[0]->type == GGML_TYPE_BF16 || dn->src[0]->type == GGML_TYPE_F16);
        const bool is_exl3  = !is_nvfp4_prefill && dn->src[0]->type == ggml_exl3_type(4, 2) &&
            dn->src[3] != nullptr && dn->src[4] != nullptr && ggml_cuda_exl3_mul_mat_id_fast(dn);
        const bool is_mmvq  = !is_nvfp4 && !is_mmvf && !is_exl3 &&
            dn->src[3] == nullptr && dn->src[4] == nullptr &&
            ggml_cuda_mmvq_moe_down_reduce_short_conv_supported(dn->src[0]->type);
        if (is_nvfp4 && !is_nvfp4_prefill) {
            if (!blackwell_mma_available(cc) ||
                    dn->src[0]->ne[0] < QK_NVFP4 || dn->src[0]->ne[0] > 2048 ||
                    dn->src[0]->ne[0] % QK_NVFP4 != 0) {
                return 0;
            }
        } else if (is_mmvf) {
            if (dn->src[0]->ne[0] < 8 || dn->src[0]->ne[0] % 8 != 0) {
                return 0;
            }
        } else if (is_mmvq) {
            const int64_t qk0 = ggml_blck_size(dn->src[0]->type);
            if (dn->src[0]->ne[0] < QK8_1 || dn->src[0]->ne[0] % qk0 != 0 || dn->src[0]->ne[0] % QK8_1 != 0) {
                return 0;
            }
        } else if (!is_exl3 && !is_nvfp4_prefill) {
            return 0;
        }
        down_node = dn;
        red_i = ggml_cuda_next_non_view(cgraph, i + 1, fuse_end);
        if (red_i >= fuse_end) {
            return 0;
        }
    }

    int moe_start = red_i;
    const ggml_tensor * scale_table = nullptr;
    const ggml_tensor * scale_ids   = nullptr;
    const ggml_tensor * scale_get   = nullptr;
    const ggml_tensor * scale_rsh   = nullptr;

    if (cgraph->nodes[red_i]->op == GGML_OP_REPEAT) {
        if (red_i + 3 >= fuse_end) {
            return 0;
        }
        const ggml_tensor * rep = cgraph->nodes[red_i];
        const ggml_tensor * rsh = rep->src[0];
        const ggml_tensor * gr  = cgraph->nodes[red_i + 1];
        if (!rsh || rsh->op != GGML_OP_RESHAPE || gr->op != GGML_OP_GET_ROWS ||
                gr->src[0] != rep || !rsh->src[0] || !gr->src[1]) {
            return 0;
        }
        const ggml_tensor * tbl = rsh->src[0];
        const ggml_tensor * ids = gr->src[1];
        if (tbl->type != GGML_TYPE_F32 || !ggml_is_contiguous(tbl) ||
                tbl->ne[1] != 1 || tbl->ne[2] != 1 || tbl->ne[3] != 1 ||
                rsh->ne[0] != 1 || rsh->ne[1] != tbl->ne[0] || rsh->ne[2] != 1 || rsh->ne[3] != 1 ||
                rep->ne[0] != 1 || rep->ne[1] != tbl->ne[0] || rep->ne[2] != ids->ne[1] || rep->ne[3] != 1 ||
                gr->ne[0] != 1 || gr->ne[1] != ids->ne[0] || gr->ne[2] != ids->ne[1] || gr->ne[3] != 1 ||
                ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || ids->ne[2] != 1 || ids->ne[3] != 1) {
            return 0;
        }
        scale_table = tbl;
        scale_ids   = ids;
        scale_get   = gr;
        scale_rsh   = rsh;
        moe_start   = ggml_cuda_next_non_view(cgraph, red_i + 2, fuse_end);
        if (moe_start >= fuse_end) {
            return 0;
        }
    } else if (cgraph->nodes[red_i]->op != GGML_OP_MUL) {
        return 0;
    }

    ggml_cuda_moe_weighted_reduction_match match;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, moe_start, match)) {
        return 0;
    }
    if (down_node && match.experts != down_node) {
        return 0;
    }
    if (scale_get && match.expert_scale != scale_get) {
        return 0;
    }
    if (ggml_moe_cpu_share_merges(match.experts)) {
        return 0;
    }
    if (match.experts->ne[3] != 1) {
        return 0;
    }
    if (scale_ids && (scale_ids->ne[0] != match.experts->ne[1] || scale_ids->ne[1] != match.experts->ne[2])) {
        return 0;
    }

    const int moe_out_idx = moe_start + match.node_count - 1;
    if (moe_out_idx >= fuse_end) {
        return 0;
    }
    const ggml_tensor * moe_out = match.dst;
    const int conv_start = ggml_cuda_next_non_view(cgraph, moe_out_idx + 1, fuse_end);
    if (conv_start + 8 > fuse_end || cgraph->nodes[conv_start]->op != GGML_OP_CONCAT) {
        return 0;
    }

    const ggml_tensor * cc   = cgraph->nodes[conv_start];
    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];
    if (ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 ||
            past->nb[0] != sizeof(float) || cc->ne[2] != 1 || cc->ne[3] != 1 || !ggml_is_contiguous(cc) ||
            xin->op != GGML_OP_TRANSPOSE || !xin->src[0] || xin->src[0]->op != GGML_OP_RESHAPE ||
            xin->src[0]->src[0] != moe_out) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != 1 ||
            xin->ne[0] != Ts || C != match.experts->ne[0] || Ts != match.experts->ne[2]) {
        return 0;
    }

    constexpr int MAX_SUB = 64;
    int     idxs[MAX_SUB];
    ggml_op ops[MAX_SUB];
    int     n_sub = 0;
    auto add_node = [&](int idx) -> bool {
        if (n_sub >= MAX_SUB) {
            return false;
        }
        idxs[n_sub] = idx;
        ops[n_sub]  = cgraph->nodes[idx]->op;
        n_sub++;
        return true;
    };

    if (down_node) {
        if (!add_node(i)) {
            return 0;
        }
        // Any metadata views skipped between down_node and red_i must be external (scale_rsh, past, or view of external).
        for (int j = i + 1; j < red_i; ++j) {
            const ggml_tensor * vn = cgraph->nodes[j];
            if (vn == scale_rsh) {
                if (!add_node(j)) {
                    return 0;
                }
            } else if (vn != past) {
                return 0;
            }
        }
    }

    if (scale_get) {
        if (!add_node(red_i) || !add_node(red_i + 1)) { // REPEAT, GET_ROWS
            return 0;
        }
        // Any views skipped between GET_ROWS and moe_start must be external past view (no-op).
        for (int j = red_i + 2; j < moe_start; ++j) {
            if (cgraph->nodes[j] != past) {
                return 0;
            }
        }
    }
    for (int j = moe_start; j <= moe_out_idx; ++j) {
        if (!add_node(j)) {
            return 0;
        }
    }
    for (int j = moe_out_idx + 1; j < conv_start; ++j) {
        const ggml_tensor * vn = cgraph->nodes[j];
        if (vn == xin->src[0] || vn == xin) {
            if (!add_node(j)) {
                return 0;
            }
        } else if (vn != past) {
            return 0; // unexpected unrelated view between moe_out and concat
        }
    }

    int k = conv_start;
    if (!add_node(k++)) {
        return 0;
    }

    // State store (rollback ARANGE variant or simple VIEW/VIEW/CPY)
    const ggml_tensor * cell   = nullptr;
    int                 st_idx = -1;
    int64_t             kw     = 1;
    int64_t             slot_s = 0;
    int64_t             ch_s   = K1;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > fuse_end) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
                sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
                win->view_src != cc || win->view_offs != (size_t) (Ts - kw + 1)*sizeof(float) ||
                win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != 1 ||
                win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] ||
                sb->src[0] != ar || cs->src[0] != sb || ord->view_src != cs || sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl ||
                ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 1) != (float) n_slots || ggml_get_op_params_f32(ar, 2) != 1.0f ||
                ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
                ggml_get_op_params_i32(cs, 0) != 0 || cs->type != GGML_TYPE_I32 ||
                ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || !ggml_is_contiguous(ord) ||
                kw < 1 || kw > n_slots || kw > Ts ||
                sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) || sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != 1 ||
                sl->nb[1] % sizeof(float) != 0 || sl->nb[2] % sizeof(float) != 0) {
            return 0;
        }
        // The slot-order index tensors are skipped without being materialized; verify they have no external consumers or output flags.
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
                ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) ||
                ggml_node_get_use_count(cgraph, k + 4) != 1 ||
                (ar->flags & GGML_TENSOR_FLAG_OUTPUT) || (sb->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                (cs->flags & GGML_TENSOR_FLAG_OUTPUT) || (ord->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                (ar->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (sb->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                (cs->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1] / sizeof(float);
        ch_s   = sl->nb[2] / sizeof(float);
        if (!add_node(k) || !add_node(k + 6)) {
            return 0;
        }
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
                tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
                tail->ne[2] != 1 || tail->nb[1] != cc->nb[1] || cpy->src[0] != tail || cpy->src[1] != cell ||
                cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != 1 ||
                ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        if (!add_node(k) || !add_node(k + 2)) {
            return 0;
        }
        k += 3;
    }

    if (k + 4 > fuse_end) {
        return 0;
    }
    const ggml_tensor * conv    = cgraph->nodes[k];
    const ggml_tensor * w       = conv->src[1];
    const ggml_tensor * out     = cgraph->nodes[k + 1];
    const ggml_tensor * res_add = cgraph->nodes[k + 2];
    ggml_tensor *       sc      = cgraph->nodes[k + 3];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
            w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv ||
            out->ne[0] != C || out->ne[1] != Ts ||
            res_add->op != GGML_OP_ADD || res_add->src[0] != moe_out || res_add->src[1] != out ||
            sc->op != GGML_OP_SCALE || sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    if (!add_node(k) || !add_node(k + 1) || !add_node(k + 2) || !add_node(k + 3)) {
        return 0;
    }
    k += 4;

    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < fuse_end && cgraph->nodes[k]->op == GGML_OP_ADD &&
            (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && !ggml_cuda_tensor_produced_in_range(cgraph, i, k - i, r) &&
                r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
                ggml_is_contiguous(add) && add->type == GGML_TYPE_F32 && add_node(k)) {
            const int outs_try[] = { st_idx, k };
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs_try, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    if (down_node && !is_nvfp4_prefill && (Ts != 1 || kw != 1)) {
        return 0;
    }
    if (is_nvfp4_prefill && scale_ids != nullptr && scale_ids != down_node->src[2]) {
        return 0;
    }

    const int outs[] = { st_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    if (ggml_cuda_tensors_overlap(cell, dst)) {
        return 0;
    }
    const ggml_tensor * exp_scale_src = scale_table ? nullptr : match.expert_scale;
    const ggml_tensor * down_w_src    = down_node ? down_node->src[0] : nullptr;
    const ggml_tensor * down_x_src    = down_node ? down_node->src[1] : nullptr;
    const ggml_tensor * down_ids_src  = down_node ? down_node->src[2] : nullptr;
    const ggml_tensor * down_svh_src  = down_node ? down_node->src[3] : nullptr;
    const ggml_tensor * down_suh_src  = down_node ? down_node->src[4] : nullptr;
    const ggml_tensor * experts_src   = down_node ? nullptr : match.experts;
    const int total_n = k - i;
    const ggml_tensor * gu_w_src = nvfp4_gu ? nvfp4_gu->gate_up_w : nullptr;
    const ggml_tensor * gu_x_src = nvfp4_gu ? nvfp4_gu->x_in : nullptr;
    const ggml_tensor * gu_i_src = nvfp4_gu ? nvfp4_gu->ids : nullptr;
    for (const ggml_tensor * ext : { experts_src, down_w_src, down_x_src, down_ids_src, down_svh_src, down_suh_src, match.weights, exp_scale_src, scale_table, scale_ids, past, w, resid, situ_gate, situ_up, situ_row_scale, gu_w_src, gu_x_src, gu_i_src, gu_scale_tbl }) {
        if (ext && ggml_cuda_tensor_produced_in_range(cgraph, i, total_n, ext)) {
            return 0;
        }
    }
    const bool past_in_place = Ts == 1 && kw == 1 &&
        past->data == cell->data &&
        (int64_t) (past->nb[1] / sizeof(float)) == ch_s;
    // Role-specific overlap checks: only the past role may alias cell (when past_in_place),
    // and only the resid role may alias dst (when resid->data == dst->data).
    const ggml_tensor * non_past_reads[] = {
        experts_src, down_w_src, down_x_src, down_ids_src, down_svh_src, down_suh_src,
        match.weights, exp_scale_src, scale_table, scale_ids, w, resid,
        situ_gate, situ_up, situ_row_scale, gu_w_src, gu_x_src, gu_i_src, gu_scale_tbl
    };
    for (const ggml_tensor * src_t : non_past_reads) {
        if (src_t && ggml_cuda_tensors_overlap(cell, src_t)) {
            return 0;
        }
    }
    if (ggml_cuda_tensors_overlap(cell, past) && !past_in_place) {
        return 0;
    }
    const bool down_x_elided = is_nvfp4_prefill && (nvfp4_gu != nullptr || situ_quant != nullptr);
    const ggml_tensor * non_resid_reads[] = {
        experts_src, down_w_src, down_x_elided ? nullptr : down_x_src, down_ids_src, down_svh_src, down_suh_src,
        match.weights, exp_scale_src, scale_table, scale_ids, past, w
    };
    for (const ggml_tensor * src_t : non_resid_reads) {
        if (src_t && ggml_cuda_tensors_overlap(dst, src_t)) {
            return 0;
        }
    }
    if (resid && ggml_cuda_tensors_overlap(dst, resid) && resid->data != dst->data) {
        return 0;
    }

    ggml_cuda_moe_reduce_short_conv_args args = {};
    args.sc.past         = (const float *) past->data;
    args.sc.past_s1      = past->nb[1] / sizeof(float);
    args.sc.past_s2      = 0;
    args.sc.cur          = nullptr;
    args.sc.w            = (const float *) w->data;
    args.sc.dyn          = nullptr;
    args.sc.dyn_s1       = 0;
    args.sc.n_heads      = 0;
    args.sc.res          = resid ? (const float *) resid->data : nullptr;
    args.sc.dst          = (float *) dst->data;
    args.sc.state        = (float *) cell->data;
    args.sc.state_slot_s = slot_s;
    args.sc.state_ch_s   = ch_s;
    args.sc.state_seq_s  = 0;
    args.sc.kw           = (int) kw;
    args.sc.run          = (int) Ts;
    args.sc.C            = (int) C;
    args.sc.K            = (int) K;
    args.sc.Ts           = (int) Ts;
    args.sc.S            = 1;
    args.sc.scale        = ggml_get_op_params_f32(sc, 0);
    args.sc.bias         = ggml_get_op_params_f32(sc, 1);
    args.experts         = (const float *) match.experts->data;
    args.weights         = (const float *) match.weights->data;
    args.expert_scale    = exp_scale_src ? (const float *) exp_scale_src->data : nullptr;
    args.scale_table     = scale_table ? (const float *) scale_table->data : nullptr;
    args.ids             = scale_ids ? (const int32_t *) scale_ids->data : nullptr;
    args.ids_s1          = scale_ids ? (scale_ids->nb[1] / sizeof(int32_t)) : 0;
    args.n_expert_used   = (int) match.experts->ne[1];

    if (down_node) {
        if (is_nvfp4_prefill) {
            ggml_cuda_pool_alloc<float> reduced_buf(cuda_ctx->pool(), size_t(C) * size_t(Ts));
            const bool ok = nvfp4_gu != nullptr
                ? ggml_cuda_mul_mat_q_nvfp4_moe_prefill(*cuda_ctx, *nvfp4_gu, down_node, down_w_src, nullptr,
                        args.scale_table, args.expert_scale, args.weights, args.n_expert_used, reduced_buf.ptr)
                : ggml_cuda_mul_mat_q_nvfp4_reduce(*cuda_ctx, down_node, down_w_src, down_x_src, down_ids_src,
                        args.scale_table, args.expert_scale, args.weights, args.n_expert_used, reduced_buf.ptr,
                        situ_quant);
            if (!ok) {
                return 0;
            }
            args.sc.cur = reduced_buf.ptr;
            args.sc.run = Ts <= 8 ? (int) Ts : 1;
            ggml_cuda_op_short_conv(*cuda_ctx, args.sc);
            return k - i - 1;
        }
        if (situ_quant != nullptr || nvfp4_gu != nullptr) {
            return 0;
        }
        if (down_w_src->type == GGML_TYPE_NVFP4) {
            if (!ggml_cuda_nvfp4_moe_down_reduce_short_conv(*cuda_ctx, down_w_src, down_x_src, down_ids_src, args)) {
                return 0;
            }
        } else if (ggml_cuda_is_exl3(down_w_src->type)) {
            if (!ggml_cuda_exl3_moe_down_reduce_short_conv(*cuda_ctx, down_node, args)) {
                return 0;
            }
        } else if (down_w_src->type == GGML_TYPE_BF16 || down_w_src->type == GGML_TYPE_F16) {
            if (!ggml_cuda_mmvf_moe_down_reduce_short_conv(*cuda_ctx, down_w_src, down_x_src, down_ids_src, args)) {
                return 0;
            }
        } else {
            if (!ggml_cuda_mmvq_moe_down_reduce_short_conv(*cuda_ctx, down_w_src, down_x_src, down_ids_src, args)) {
                return 0;
            }
        }
        return k - i - 1;
    }

    ggml_cuda_op_moe_reduce_short_conv(*cuda_ctx, args);
    return k - i - 1;
}

// Fused merged gate_up MUL_MAT_ID [+ optional NVFP4 expert scale] + Inkling-2 SITU activation,
// or split EXL3 4-bit (gate_exps + up_exps) MUL_MAT_ID pair + Inkling-2 SITU activation.
static int ggml_cuda_try_fuse_gate_up_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT_ID || !mm->src[0] || !mm->src[1] || !mm->src[2]) {
        return 0;
    }
    // Split EXL3 4-bit MoE gate + up + SITU (11 nodes: MUL_MAT_ID, MUL_MAT_ID, SCALE, TANH, SCALE, SIGMOID, MUL, SCALE, TANH, SCALE, MUL).
    if (mm->src[0]->type == ggml_exl3_type(4, 2) && i + 11 <= fuse_end &&
            cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID &&
            cgraph->nodes[i + 1]->src[0] && cgraph->nodes[i + 1]->src[0]->type == ggml_exl3_type(4, 2) &&
            ggml_cuda_exl3_mul_mat_id_fast(mm) && ggml_cuda_exl3_mul_mat_id_fast(cgraph->nodes[i + 1])) {
        const ggml_tensor * mm0 = cgraph->nodes[i];
        const ggml_tensor * mm1 = cgraph->nodes[i + 1];
        ggml_tensor ** nd = cgraph->nodes + i + 2;
        static constexpr ggml_op split_ops[11] = {
            GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID,
            GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
            GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
        };
        bool ops_ok = true;
        for (int j = 0; j < 9; ++j) {
            if (nd[j]->op != split_ops[j + 2] || nd[j]->type != GGML_TYPE_F32) {
                ops_ok = false;
                break;
            }
        }
        if (ops_ok) {
            const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
                return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
            };
            const ggml_tensor * gate_mm = nd[0]->src[0];
            const ggml_tensor * up_mm   = nd[5]->src[0];
            if (((gate_mm == mm0 && up_mm == mm1) || (gate_mm == mm1 && up_mm == mm0)) &&
                    ggml_get_unary_op(nd[1]) == GGML_UNARY_OP_TANH &&
                    ggml_get_unary_op(nd[3]) == GGML_UNARY_OP_SIGMOID &&
                    ggml_get_unary_op(nd[6]) == GGML_UNARY_OP_TANH &&
                    nd[1]->src[0] == nd[0] && nd[2]->src[0] == nd[1] &&
                    nd[3]->src[0] == gate_mm && is_mul_of(nd[4], nd[2], nd[3]) &&
                    nd[6]->src[0] == nd[5] && nd[7]->src[0] == nd[6] &&
                    is_mul_of(nd[8], nd[4], nd[7]) && ggml_is_contiguous(nd[8])) {
                const int out_idx = i + 10;
                ggml_tensor * dst = nd[8];
                if (ggml_can_fuse_subgraph(cgraph, i, 11, split_ops, &out_idx, 1)) {
                    const ggml_tensor * exts[] = {
                        gate_mm->src[0], gate_mm->src[1], gate_mm->src[2], gate_mm->src[3], gate_mm->src[4],
                        up_mm->src[0], up_mm->src[3], up_mm->src[4],
                    };
                    bool safe = true;
                    for (const ggml_tensor * ext : exts) {
                        if (ext && (ggml_cuda_tensor_produced_in_range(cgraph, i, 11, ext) ||
                                ggml_cuda_tensors_overlap(dst, ext))) {
                            safe = false;
                            break;
                        }
                    }
                    if (safe) {
                        const float situ_s[4] = {
                            ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0),
                            ggml_get_op_params_f32(nd[5], 0), ggml_get_op_params_f32(nd[7], 0),
                        };
                        const float situ_b[4] = {
                            ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1),
                            ggml_get_op_params_f32(nd[5], 1), ggml_get_op_params_f32(nd[7], 1),
                        };
                        if (ggml_cuda_exl3_moe_gate_up_situ(*cuda_ctx, gate_mm, up_mm, situ_s, situ_b, dst)) {
                            return 10;
                        }
                    }
                }
            }
        }
    }
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const ggml_tensor * ids  = mm->src[2];
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    const bool is_mmvf = (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F16) &&
        mm->ne[2] == 1 && mm->ne[3] == 1 && ggml_mmid_window_n_local(mm) == 0 &&
        src1->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32 && mm->type == GGML_TYPE_F32 &&
        src1->nb[0] == sizeof(float) && mm->nb[0] == sizeof(float) && ids->nb[0] == sizeof(int32_t);
    const bool is_nvfp4_prefill = !is_mmvf &&
        src0->type == GGML_TYPE_NVFP4 && cc == GGML_CUDA_CC_BLACKWELL && blackwell_mma_available(cc) &&
        mm->ne[2] >= 4 && mm->ne[3] == 1 && ggml_mmid_window_n_local(mm) == 0 &&
        src1->type == GGML_TYPE_F32 && src1->ne[1] == 1 && src1->ne[3] == 1 &&
        ids->type == GGML_TYPE_I32 && mm->type == GGML_TYPE_F32 &&
        src0->ne[0] >= 256 && (src0->ne[0] % 256) == 0 &&
        src0->ne[1] >= 256 && (src0->ne[1] % 256) == 0 &&
        (mm->ne[2] < 64 || ggml_cuda_select_mmid_dispatch(mm, cc) == ggml_cuda_mmid_dispatch::MMQ);
    const bool is_mmvq = !is_mmvf && !is_nvfp4_prefill && ggml_cuda_should_fuse_mul_mat_vec_q(mm);
    if (!is_mmvf && !is_mmvq && !is_nvfp4_prefill) {
        return 0;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 || mm->ne[0] % 2 != 0 || (mm->ne[0] / 2) % 4 != 0 ||
            mm->ne[3] != 1 || src0->ne[3] != 1 || src1->ne[3] != 1) {
        return 0;
    }
    ggml_moe_cache_route_table route;
    if (ggml_moe_cache_route_find(src0->data, route)) {
        return 0;
    }

    int k = i + 1;
    const ggml_tensor * gate_up_out = mm;
    const ggml_tensor * scale_table = nullptr;
    bool has_scale = false;
    if (k + 3 < fuse_end &&
            cgraph->nodes[k]->op == GGML_OP_RESHAPE &&
            cgraph->nodes[k + 1]->op == GGML_OP_REPEAT &&
            cgraph->nodes[k + 2]->op == GGML_OP_GET_ROWS &&
            cgraph->nodes[k + 3]->op == GGML_OP_MUL) {
        const ggml_tensor * rsh = cgraph->nodes[k];
        const ggml_tensor * rep = cgraph->nodes[k + 1];
        const ggml_tensor * gr  = cgraph->nodes[k + 2];
        const ggml_tensor * mul = cgraph->nodes[k + 3];
        const ggml_tensor * tbl = rsh->src[0];
        if (src0->type == GGML_TYPE_NVFP4 && tbl && tbl->type == GGML_TYPE_F32 && ggml_is_contiguous(tbl) &&
                tbl->ne[0] == src0->ne[2] && tbl->ne[1] == 1 && tbl->ne[2] == 1 && tbl->ne[3] == 1 &&
                rsh->ne[0] == 1 && rsh->ne[1] == src0->ne[2] && rsh->ne[2] == 1 && rsh->ne[3] == 1 &&
                rep->src[0] == rsh && rep->ne[0] == 1 && rep->ne[1] == src0->ne[2] &&
                rep->ne[2] == ids->ne[1] && rep->ne[3] == 1 &&
                gr->src[0] == rep && gr->src[1] == ids &&
                gr->ne[0] == 1 && gr->ne[1] == ids->ne[0] && gr->ne[2] == ids->ne[1] && gr->ne[3] == 1 &&
                ((mul->src[0] == mm && mul->src[1] == gr) || (mul->src[0] == gr && mul->src[1] == mm))) {
            scale_table = tbl;
            gate_up_out = mul;
            has_scale   = true;
            k += 4;
        }
    }

    // Expect: VIEW(gate), SCALE, TANH, SCALE, SIGMOID, MUL, VIEW(up), SCALE, TANH, SCALE, MUL
    if (k + 11 > fuse_end) {
        return 0;
    }
    ggml_tensor ** nd = cgraph->nodes + k;
    static constexpr ggml_op s_ops[11] = {
        GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    for (int j = 0; j < 11; ++j) {
        if (nd[j]->op != s_ops[j] || nd[j]->type != GGML_TYPE_F32) {
            return 0;
        }
    }

    const int64_t n_ff = mm->ne[0] / 2;
    const ggml_tensor * gate_v = nd[0];
    const ggml_tensor * up_v   = nd[6];
    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };
    if (gate_v->view_src != gate_up_out || gate_v->view_offs != 0 ||
            up_v->view_src != gate_up_out || up_v->view_offs != (size_t) n_ff * sizeof(float) ||
            gate_v->ne[0] != n_ff || gate_v->ne[1] != mm->ne[1] || gate_v->ne[2] != mm->ne[2] || gate_v->ne[3] != 1 ||
            gate_v->nb[0] != gate_up_out->nb[0] || gate_v->nb[1] != gate_up_out->nb[1] ||
            gate_v->nb[2] != gate_up_out->nb[2] || gate_v->nb[3] != gate_up_out->nb[3] ||
            up_v->nb[0] != gate_up_out->nb[0] || up_v->nb[1] != gate_up_out->nb[1] ||
            up_v->nb[2] != gate_up_out->nb[2] || up_v->nb[3] != gate_up_out->nb[3] ||
            !ggml_are_same_shape(gate_v, up_v) ||
            ggml_get_unary_op(nd[2]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[4]) != GGML_UNARY_OP_SIGMOID ||
            ggml_get_unary_op(nd[8]) != GGML_UNARY_OP_TANH ||
            nd[1]->src[0] != gate_v || nd[2]->src[0] != nd[1] || nd[3]->src[0] != nd[2] ||
            nd[4]->src[0] != gate_v || !is_mul_of(nd[5], nd[3], nd[4]) ||
            nd[7]->src[0] != up_v   || nd[8]->src[0] != nd[7] || nd[9]->src[0] != nd[8] ||
            !is_mul_of(nd[10], nd[5], nd[9]) || !ggml_is_contiguous(nd[10])) {
        return 0;
    }

    const int n_total = (k - i) + 11;
    const int out_idx = i + n_total - 1;
    int     idxs[20];
    ggml_op ops[20];
    int     n_sub = 0;
    for (int j = 0; j < n_total; ++j) {
        // Exclude the external-source RESHAPE of scale_table from subgraph check (zero-cost view).
        if (has_scale && j == 1) {
            continue;
        }
        idxs[n_sub] = i + j;
        ops[n_sub]  = cgraph->nodes[i + j]->op;
        n_sub++;
    }
    ggml_tensor * dst = nd[10];
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, &out_idx, 1)) {
        return 0;
    }
    for (const ggml_tensor * ext : { src0, src1, ids, scale_table }) {
        if (ext && ggml_cuda_tensor_produced_in_range(cgraph, i, n_total, ext)) {
            return 0;
        }
    }
    if (!is_nvfp4_prefill && (ggml_cuda_tensors_overlap(dst, src0) || ggml_cuda_tensors_overlap(dst, ids) ||
            (scale_table && ggml_cuda_tensors_overlap(dst, scale_table)) ||
            (is_mmvf && ggml_cuda_tensors_overlap(dst, src1)) ||
            (!is_mmvf && ggml_cuda_tensors_overlap(dst, src1) && !ggml_is_contiguous(src1)))) {
        return 0;
    }

    const float situ_s[4] = {
        ggml_get_op_params_f32(nd[1], 0), ggml_get_op_params_f32(nd[3], 0),
        ggml_get_op_params_f32(nd[7], 0), ggml_get_op_params_f32(nd[9], 0),
    };
    const float situ_b[4] = {
        ggml_get_op_params_f32(nd[1], 1), ggml_get_op_params_f32(nd[3], 1),
        ggml_get_op_params_f32(nd[7], 1), ggml_get_op_params_f32(nd[9], 1),
    };

    if (is_nvfp4_prefill) {
        // Full L2-resident compact BF16 NVFP4 MoE pipeline:
        // gate_up (compact BF16 + expert_scale) -> situ_quantize_mmq_nvfp4_bf16 -> down (+ optional reduce + short_conv)
        if ((dst->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
                ggml_node_get_use_count(cgraph, out_idx) != 1) {
            return 0;
        }
        const int down_i = ggml_cuda_next_non_view(cgraph, i + n_total, fuse_end);
        if (down_i >= fuse_end) {
            return 0;
        }
        for (int v = i + n_total; v < down_i; ++v) {
            const ggml_tensor * vn = cgraph->nodes[v];
            if ((vn->src[0] && ggml_cuda_tensor_produced_in_range(cgraph, i, n_total, vn->src[0])) ||
                (vn->view_src && ggml_cuda_tensor_produced_in_range(cgraph, i, n_total, vn->view_src))) {
                return 0;
            }
        }
        ggml_tensor * dn = cgraph->nodes[down_i];
        if (dn->op != GGML_OP_MUL_MAT_ID || (dn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                !dn->src[0] || !dn->src[1] || !dn->src[2] ||
                dn->src[1] != dst || dn->src[2] != ids || dn->src[0]->type != GGML_TYPE_NVFP4 ||
                ggml_cuda_mmid_host_routed(dn->src[0]) ||
                dn->type != GGML_TYPE_F32 || dn->ne[3] != 1 || ggml_mmid_window_n_local(dn) != 0 ||
                dn->src[0]->ne[0] != n_ff || dn->src[0]->ne[2] != src0->ne[2] ||
                ggml_cuda_tensor_produced_in_range(cgraph, i, n_total, dn->src[0])) {
            return 0;
        }

        ggml_cuda_nvfp4_moe_gu_args gu = {};
        gu.gate_up_node   = mm;
        gu.gate_up_w      = src0;
        gu.x_in           = src1;
        gu.ids            = ids;
        gu.gu_scale_table = scale_table ? (const float *) scale_table->data : nullptr;
        for (int m = 0; m < 4; ++m) {
            gu.s[m] = situ_s[m];
            gu.b[m] = situ_b[m];
        }

        if (const int n_moe = ggml_cuda_try_fuse_moe_reduce_short_conv(
                cuda_ctx, cgraph, down_i, fuse_end, nullptr, nullptr, nullptr, nullptr, &gu, scale_table)) {
            return (down_i - i) + n_moe;
        }
        if (!ggml_cuda_tensors_overlap(dn, src0) &&
                !ggml_cuda_tensors_overlap(dn, ids) &&
                !ggml_cuda_tensors_overlap(dn, dn->src[0]) &&
                (!scale_table || !ggml_cuda_tensors_overlap(dn, scale_table)) &&
                ggml_cuda_mul_mat_q_nvfp4_moe_prefill(*cuda_ctx, gu, dn, dn->src[0], dn,
                    nullptr, nullptr, nullptr, int(ids->ne[0]), nullptr)) {
            ggml_cuda_launch_zero_foreign_rows(dn->src[2], dn, 0, (int32_t) dn->src[0]->ne[2], cuda_ctx->stream());
            return down_i - i;
        }
        return 0;
    }

    if (is_mmvf) {
        if (scale_table != nullptr || !ggml_cuda_mmvf_moe_gate_up_situ(*cuda_ctx, src0, src1, ids, situ_s, situ_b, dst)) {
            return 0;
        }
        return n_total - 1;
    }

    ggml_cuda_mul_mat_vec_q_situ(*cuda_ctx, src0, src1, ids, scale_table, situ_s, situ_b, dst);
    return n_total - 1;
}

namespace {

struct pre_attn_q_match {
    const ggml_tensor * x     = nullptr;
    const ggml_tensor * w     = nullptr;
    const ggml_tensor * f     = nullptr;
    ggml_tensor *       dst   = nullptr;
    int                 end   = 0;
    float               eps   = 0.0f;
    float               scale = 1.0f;
    float               bias  = 0.0f;
};

struct pre_attn_r_match {
    const ggml_tensor * x      = nullptr;
    const ggml_tensor * clip_w = nullptr;
    const ggml_tensor * clip_f = nullptr;
    const ggml_tensor * rb_w   = nullptr;
    const ggml_tensor * sinks  = nullptr;
    ggml_tensor *       dst    = nullptr;
    int                 end    = 0;
    float               eps    = 0.0f;
    float               scale  = 1.0f;
    float               bias   = 0.0f;
};

struct pre_attn_kv_match {
    ggml_cuda_short_conv_kv_args args = {};
    const ggml_tensor * past = nullptr;
    const ggml_tensor * cur  = nullptr;
    const ggml_tensor * w    = nullptr;
    const ggml_tensor * dyn  = nullptr;
    const ggml_tensor * idxs = nullptr;
    const ggml_tensor * cell = nullptr;
    const ggml_tensor * sr   = nullptr;
    int                 end  = 0;
    bool                past_in_place = false;
};

} // namespace

static bool ggml_cuda_match_pre_attn_q(const ggml_cgraph * cgraph, int i, pre_attn_q_match & m) {
    if (i >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return false;
    }
    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != 128 || x->ne[1] < 1 || x->ne[1] > 32 ||
        x->ne[2] < 1 || x->ne[2] > 8 || x->ne[3] != 1) {
        return false;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != 128 || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return false;
    }
    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) { ops[n++] = GGML_OP_MUL; }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) { ops[n++] = GGML_OP_MUL; }
        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }
        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;
        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || !ggml_are_same_shape(dst, x)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }
        m.x     = x;
        m.w     = w;
        m.f     = f;
        m.dst   = dst;
        m.end   = i + n;
        m.eps   = ggml_get_op_params_f32(l2, 0);
        m.scale = ggml_get_op_params_f32(sc, 0);
        m.bias  = ggml_get_op_params_f32(sc, 1);
        return true;
    }
    return false;
}

static bool ggml_cuda_match_pre_attn_r(const ggml_cgraph * cgraph, int i, pre_attn_r_match & m) {
    if (i >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return false;
    }
    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != 16 || x->ne[2] < 1 || x->ne[2] > 8 || x->ne[3] != 1 ||
        (((uintptr_t) x->data & 15) != 0)) {
        return false;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != 16 || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_cuda_can_bcast_to(w, x, 1) ||
                  (((uintptr_t) w->data & 15) != 0) || (w->nb[1] & 15) != 0 || (w->nb[2] & 15) != 0)) {
        return false;
    }
    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) { ops[n++] = GGML_OP_MUL; }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) { ops[n++] = GGML_OP_MUL; }
        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }
        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        const ggml_tensor * dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;
        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }
        const int rb = i + n;
        if (rb + 3 > cgraph->n_nodes || cgraph->nodes[rb]->op != GGML_OP_PAD || cgraph->nodes[rb + 1]->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const ggml_tensor * pad    = cgraph->nodes[rb];
        const ggml_tensor * mm     = cgraph->nodes[rb + 1];
        const bool          has_rs = rb + 3 < cgraph->n_nodes && cgraph->nodes[rb + 2]->op == GGML_OP_RESHAPE;
        const int           n_rb   = has_rs ? 4 : 3;
        if (rb + n_rb > cgraph->n_nodes || mm->src[0] != pad || mm->src[1] != dst) {
            continue;
        }
        const ggml_tensor * rs    = has_rs ? cgraph->nodes[rb + 2] : nullptr;
        ggml_tensor *       sub   = cgraph->nodes[rb + n_rb - 1];
        const int32_t *     p     = (const int32_t *) pad->op_params;
        const ggml_tensor * rb_w  = pad->src[0];
        const ggml_tensor * sinks = sub->src[1];
        if (sub->op != GGML_OP_SUB || sub->src[0] != mm || (has_rs && sub->src[1] != rs) ||
            p[0] != 0 || p[1] != 0 || p[2] != 0 || p[3] != 1 ||
            p[4] != 0 || p[5] != 0 || p[6] != 0 || p[7] != 0 || p[8] != 0 ||
            rb_w->type != GGML_TYPE_F32 || pad->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            sinks->type != GGML_TYPE_F32 || sub->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(rb_w) || !ggml_is_contiguous(sinks) || !ggml_is_contiguous(sub) ||
            (((uintptr_t) rb_w->data & 15) != 0) ||
            rb_w->ne[0] != 16 || rb_w->ne[2] != 1 || rb_w->ne[3] != 1 ||
            sinks->ne[0] != 1 || sinks->ne[1] != dst->ne[1] || sinks->ne[2] != dst->ne[2] || sinks->ne[3] != 1 ||
            sub->ne[0] != rb_w->ne[1] + 1 || sub->ne[1] != dst->ne[1] || sub->ne[2] != dst->ne[2] || sub->ne[3] != 1) {
            continue;
        }
        int     c_idxs[8];
        ggml_op c_ops[8];
        int     c_n = 0;
        for (int k = 0; k < n; ++k) {
            c_idxs[c_n] = i + k;
            c_ops[c_n]  = ops[k];
            c_n++;
        }
        c_idxs[c_n] = rb;            c_ops[c_n++] = GGML_OP_PAD;
        c_idxs[c_n] = rb + 1;        c_ops[c_n++] = GGML_OP_MUL_MAT;
        c_idxs[c_n] = rb + n_rb - 1; c_ops[c_n++] = GGML_OP_SUB;
        const int c_out = rb + n_rb - 1;
        if (!ggml_can_fuse_subgraph_ext(cgraph, c_idxs, c_n, c_ops, &c_out, 1)) {
            continue;
        }
        m.x      = x;
        m.clip_w = w;
        m.clip_f = f;
        m.rb_w   = rb_w;
        m.sinks  = sinks;
        m.dst    = sub;
        m.end    = rb + n_rb;
        m.eps    = ggml_get_op_params_f32(l2, 0);
        m.scale  = ggml_get_op_params_f32(sc, 0);
        m.bias   = ggml_get_op_params_f32(sc, 1);
        return true;
    }
    return false;
}

static bool ggml_cuda_match_pre_attn_kv(const ggml_cgraph * cgraph, int i, bool expect_v, pre_attn_kv_match & m) {
    constexpr int MAX_NODES = 16 + 7 * GGML_CUDA_SHORT_CONV_MAX_K;
    if (i + 8 > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0) {
        return false;
    }
    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];
    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return false;
    }
    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;
    const ggml_tensor * cur = xin->src[0]->src[0];
    if (S != 1 || Ts < 1 || Ts > 8 || C <= 0 || C % 128 != 0 || K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K ||
        past->ne[1] != C || past->ne[2] != 1 || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C * Ts) {
        return false;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int idx) {
        idxs[n_sub] = idx;
        ops[n_sub]  = cgraph->nodes[idx]->op;
        n_sub++;
    };
    int k = i;
    add_node(k++);

    const ggml_tensor * cell   = nullptr;
    int                 st_idx = -1;
    int64_t             slot_s = 0;
    int64_t             ch_s   = K1;
    int64_t             seq_s  = 0;
    int64_t             kw     = 1;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return false;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];
        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];
        if (kw < 1 || kw > n_slots || kw > Ts || win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY ||
            ord->op != GGML_OP_VIEW || sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw) * sizeof(int32_t) || n_slots < 1 ||
            win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != 1 ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1)) * sizeof(float) ||
            sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != 1 ||
            ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1 ||
            (ar->flags & GGML_TENSOR_FLAG_OUTPUT) || (sb->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (cs->flags & GGML_TENSOR_FLAG_OUTPUT) || (ord->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (ar->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (sb->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (cs->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1] / sizeof(float);
        ch_s   = sl->nb[2] / sizeof(float);
        seq_s  = sl->nb[3] / sizeof(float);
        add_node(k);
        add_node(k + 6);
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts * sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != 1 || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1 * C || ggml_nrows(cell) != 1 ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return false;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1] / sizeof(float);
        add_node(k);
        add_node(k + 2);
        k += 3;
    }

    if (k + 4 > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts) {
        return false;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return false;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag) * sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != 1 || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return false;
            }
            for (int r = 0; r < 4; ++r) { add_node(k + r); }
            k += 4;
            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts) {
                    return false;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K * n_heads || n_heads < 1 || C % n_heads != 0) {
                    return false;
                }
                k += 1;
            }
            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag * sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0] * K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C / n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return false;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    const ggml_tensor * sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return false;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    const int need_tail = expect_v ? 4 : 5;
    if (k + need_tail > cgraph->n_nodes || cgraph->nodes[k]->op != GGML_OP_RESHAPE) {
        return false;
    }
    const ggml_tensor * rsh = cgraph->nodes[k];
    const int64_t n_kv_heads = C / 128;
    if (rsh->src[0] != sc || rsh->ne[0] != 128 || rsh->ne[1] != n_kv_heads || rsh->ne[2] != Ts || rsh->ne[3] != 1 ||
        rsh->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * op1 = cgraph->nodes[k + 1];
    if ((expect_v ? (op1->op != GGML_OP_RMS_NORM) : (op1->op != GGML_OP_L2_NORM)) ||
        op1->src[0] != rsh || op1->type != GGML_TYPE_F32) {
        return false;
    }
    const int vw_idx = expect_v ? k + 2 : k + 3;
    const int sr_idx = vw_idx + 1;
    const ggml_tensor * norm_out = expect_v ? op1 : cgraph->nodes[k + 2];
    const ggml_tensor * vw       = cgraph->nodes[vw_idx];
    const ggml_tensor * sr       = cgraph->nodes[sr_idx];
    if (!expect_v && (norm_out->op != GGML_OP_SCALE || norm_out->src[0] != op1 || norm_out->type != GGML_TYPE_F32)) {
        return false;
    }
    const ggml_tensor * kv_idxs = sr->op == GGML_OP_SET_ROWS ? sr->src[1] : nullptr;
    const bool kv_type_ok = (sr->type == GGML_TYPE_F16 || sr->type == GGML_TYPE_BF16 || sr->type == GGML_TYPE_F32) &&
        ggml_cuda_set_rows_direct_store_eligible(sr, C);
    if (vw->op != GGML_OP_VIEW || vw->view_src != norm_out || vw->view_offs != 0 ||
        vw->ne[0] != C || vw->ne[1] != Ts || vw->ne[2] != 1 || vw->ne[3] != 1 || !ggml_is_contiguous(vw) ||
        sr->op != GGML_OP_SET_ROWS || sr->src[0] != vw || !kv_type_ok ||
        sr->nb[0] != ggml_type_size(sr->type) || sr->ne[0] != C || sr->ne[2] != 1 || sr->ne[3] != 1 ||
        !kv_idxs || (kv_idxs->type != GGML_TYPE_I64 && kv_idxs->type != GGML_TYPE_I32) ||
        kv_idxs->ne[0] != Ts || kv_idxs->ne[1] != 1 || kv_idxs->ne[2] != 1 || kv_idxs->ne[3] != 1) {
        return false;
    }
    add_node(k);
    add_node(k + 1);
    if (!expect_v) {
        add_node(k + 2);
    }
    add_node(vw_idx);
    add_node(sr_idx);

    const int outs_kv[] = { st_idx, sr_idx };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs_kv, 2)) {
        return false;
    }

    m.args.sc.past         = (const float *) past->data;
    m.args.sc.past_s1      = past->nb[1] / sizeof(float);
    m.args.sc.past_s2      = past->nb[2] / sizeof(float);
    m.args.sc.cur          = (const float *) cur->data;
    m.args.sc.w            = (const float *) w->data;
    m.args.sc.dyn          = dyn ? (const float *) dyn->data : nullptr;
    m.args.sc.dyn_s1       = dyn ? dyn->nb[1] / sizeof(float) : 0;
    m.args.sc.n_heads      = (int) n_heads;
    m.args.sc.res          = nullptr;
    m.args.sc.dst          = nullptr;
    m.args.sc.state        = (float *) cell->data;
    m.args.sc.state_slot_s = slot_s;
    m.args.sc.state_ch_s   = ch_s;
    m.args.sc.state_seq_s  = seq_s;
    m.args.sc.kw           = (int) kw;
    m.args.sc.run          = 1;
    m.args.sc.C            = (int) C;
    m.args.sc.K            = (int) K;
    m.args.sc.Ts           = (int) Ts;
    m.args.sc.S            = 1;
    m.args.sc.scale        = ggml_get_op_params_f32(sc, 0);
    m.args.sc.bias         = ggml_get_op_params_f32(sc, 1);
    m.args.kv_dst          = sr->data;
    m.args.kv_s1           = sr->nb[1] / ggml_type_size(sr->type);
    m.args.idxs            = kv_idxs->data;
    m.args.idx_s0          = kv_idxs->nb[0] / ggml_type_size(kv_idxs->type);
    m.args.idx_is_i64      = kv_idxs->type == GGML_TYPE_I64;
    m.args.kv_type         = sr->type;
    m.args.head_dim        = 128;
    m.args.n_kv_heads      = (int) n_kv_heads;
    m.args.is_v            = expect_v;
    m.args.norm_eps        = ggml_get_op_params_f32(op1, 0);
    m.args.clip_scale      = expect_v ? 1.0f : ggml_get_op_params_f32(norm_out, 0);
    m.args.clip_bias       = expect_v ? 0.0f : ggml_get_op_params_f32(norm_out, 1);
    m.past          = past;
    m.cur           = cur;
    m.w             = w;
    m.dyn           = dyn;
    m.idxs          = kv_idxs;
    m.cell          = cell;
    m.sr            = sr;
    m.end           = sr_idx + 1;
    m.past_in_place = Ts == 1 && kw == 1 && past->data == cell->data && (int64_t) (past->nb[1] / sizeof(float)) == ch_s;
    return true;
}

// Mega-fuse T == 1, S == 1 parallel pre-attention chain:
//   [optional Q l2_clip (d=128)] -> [R l2_clip + rel_bias_f32_d16] -> [K short_conv_kv] -> [V short_conv_kv]
static int ggml_cuda_try_fuse_pre_attn(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    auto skip_views = [&](int pos) {
        while (pos < fuse_end && ggml_cuda_is_view_or_noop(cgraph->nodes[pos])) {
            ++pos;
        }
        return pos;
    };

    auto try_launch = [&](bool has_q, const pre_attn_q_match & qm, const pre_attn_r_match & rm,
                          const pre_attn_kv_match & km, const pre_attn_kv_match & vm) -> int {
        const int64_t T = km.args.sc.Ts;
        if (vm.end > fuse_end || vm.args.sc.Ts != T || rm.x->ne[2] != T || (has_q && qm.x->ne[2] != T) ||
                km.args.kv_type != vm.args.kv_type || (km.dyn != nullptr) != (vm.dyn != nullptr)) {
            return 0;
        }
        const int total_n = vm.end - i;

        enum pre_attn_branch { BR_Q = 0, BR_R = 1, BR_K = 2, BR_V = 3 };
        enum pre_attn_role   { ROLE_OTHER = 0, ROLE_Q_IN = 1, ROLE_Q_DST = 2, ROLE_KV_PAST = 3, ROLE_KV_CELL = 4 };
        struct tagged_tensor {
            const ggml_tensor * t;
            pre_attn_branch     br;
            pre_attn_role       role;
        };

        const tagged_tensor inputs[] = {
            { has_q ? qm.x : nullptr, BR_Q, ROLE_Q_IN },
            { has_q ? qm.w : nullptr, BR_Q, ROLE_OTHER },
            { has_q ? qm.f : nullptr, BR_Q, ROLE_OTHER },
            { rm.x,      BR_R, ROLE_OTHER },
            { rm.clip_w, BR_R, ROLE_OTHER },
            { rm.clip_f, BR_R, ROLE_OTHER },
            { rm.rb_w,   BR_R, ROLE_OTHER },
            { rm.sinks,  BR_R, ROLE_OTHER },
            { km.past,   BR_K, ROLE_KV_PAST },
            { km.cur,    BR_K, ROLE_OTHER },
            { km.w,      BR_K, ROLE_OTHER },
            { km.dyn,    BR_K, ROLE_OTHER },
            { km.idxs,   BR_K, ROLE_OTHER },
            { vm.past,   BR_V, ROLE_KV_PAST },
            { vm.cur,    BR_V, ROLE_OTHER },
            { vm.w,      BR_V, ROLE_OTHER },
            { vm.dyn,    BR_V, ROLE_OTHER },
            { vm.idxs,   BR_V, ROLE_OTHER },
        };
        for (const tagged_tensor & inp : inputs) {
            if (inp.t && ggml_cuda_tensor_produced_in_range(cgraph, i, total_n, inp.t)) {
                return 0;
            }
        }

        const tagged_tensor outputs[] = {
            { has_q ? qm.dst : nullptr, BR_Q, ROLE_Q_DST },
            { rm.dst,  BR_R, ROLE_OTHER },
            { km.cell, BR_K, ROLE_KV_CELL },
            { km.sr,   BR_K, ROLE_OTHER },
            { vm.cell, BR_V, ROLE_KV_CELL },
            { vm.sr,   BR_V, ROLE_OTHER },
        };
        constexpr int n_out = (int) (sizeof(outputs) / sizeof(outputs[0]));
        auto kv_cells_slot_disjoint = [&]() -> bool {
            if (km.args.sc.state_slot_s <= 0 ||
                    km.args.sc.state_slot_s != vm.args.sc.state_slot_s ||
                    km.args.sc.state_ch_s   != vm.args.sc.state_ch_s ||
                    km.args.sc.state_ch_s   <= 0) {
                return false;
            }
            const int64_t slot_b = km.args.sc.state_slot_s * (int64_t) sizeof(float);
            const int64_t k_span = (int64_t) km.args.sc.C * km.args.sc.state_ch_s * (int64_t) sizeof(float);
            const int64_t v_span = (int64_t) vm.args.sc.C * vm.args.sc.state_ch_s * (int64_t) sizeof(float);
            const int64_t diff   = (const char *) vm.cell->data - (const char *) km.cell->data;
            if (diff >= k_span && diff + v_span <= slot_b) {
                return true;
            }
            if (-diff >= v_span && -diff + k_span <= slot_b) {
                return true;
            }
            return false;
        };
        const bool kv_cells_ok = kv_cells_slot_disjoint();
        for (int a = 0; a < n_out; ++a) {
            if (!outputs[a].t) { continue; }
            for (int b = a + 1; b < n_out; ++b) {
                if (outputs[b].t && ggml_cuda_tensors_overlap(outputs[a].t, outputs[b].t)) {
                    if (kv_cells_ok && outputs[a].role == ROLE_KV_CELL && outputs[b].role == ROLE_KV_CELL) {
                        continue;
                    }
                    return 0;
                }
            }
        }

        bool q_self_overlap = false;
        for (const tagged_tensor & out : outputs) {
            if (!out.t) { continue; }
            for (const tagged_tensor & inp : inputs) {
                if (!inp.t) { continue; }
                if (!ggml_cuda_tensors_overlap(out.t, inp.t)) {
                    continue;
                }
                // Only same-branch matching-role in-place aliases are safe; all cross-branch
                // overlaps (even via an identical tensor pointer shared by two branches) are refused.
                if (out.br == inp.br) {
                    if (has_q && out.br == BR_Q && out.role == ROLE_Q_DST && inp.role == ROLE_Q_IN) {
                        if (!(qm.x->data == qm.dst->data && ggml_is_contiguous(qm.x))) {
                            if (T > 1) {
                                return 0;
                            }
                            q_self_overlap = true;
                        }
                        continue;
                    }
                    if (out.br == BR_K && out.role == ROLE_KV_CELL && inp.role == ROLE_KV_PAST && km.past_in_place) {
                        continue;
                    }
                    if (out.br == BR_V && out.role == ROLE_KV_CELL && inp.role == ROLE_KV_PAST && vm.past_in_place) {
                        continue;
                    }
                }
                return 0;
            }
        }

        auto is_static_w = [](const ggml_tensor * t) {
            return !t || ggml_cuda_tensor_is_immutable_weights(t);
        };

        ggml_cuda_pre_attn_args args = {};
        args.has_q          = has_q;
        args.q_self_overlap = q_self_overlap;
        if (has_q) {
            args.q_x      = (const float *) qm.x->data;
            args.q_w      = qm.w ? (const float *) qm.w->data : nullptr;
            args.q_f      = qm.f ? (const float *) qm.f->data : nullptr;
            args.q_dst    = (float *) qm.dst->data;
            args.q_w_s1   = (qm.w && qm.w->ne[1] > 1) ? (qm.w->nb[1] / sizeof(float)) : 0;
            args.q_f_s2   = (qm.f && qm.f->ne[2] > 1) ? (qm.f->nb[2] / sizeof(float)) : 0;
            args.q_n_head = (int) qm.x->ne[1];
            args.q_eps    = qm.eps;
            args.q_scale  = qm.scale;
            args.q_bias   = qm.bias;
        }
        args.rb_w         = (const float *) rm.rb_w->data;
        args.r_x          = (const float *) rm.x->data;
        args.r_sinks      = (const float *) rm.sinks->data;
        args.rb_dst       = (float *) rm.dst->data;
        args.r_clip_w     = rm.clip_w ? (const float *) rm.clip_w->data : nullptr;
        args.r_clip_f     = rm.clip_f ? (const float *) rm.clip_f->data : nullptr;
        args.r_clip_w_s1  = (rm.clip_w && rm.clip_w->ne[1] > 1) ? (rm.clip_w->nb[1] / sizeof(float)) : 0;
        args.r_clip_f_s2  = (rm.clip_f && rm.clip_f->ne[2] > 1) ? (rm.clip_f->nb[2] / sizeof(float)) : 0;
        args.rb_n_ext     = (int) rm.rb_w->ne[1];
        args.rb_n_head    = (int) rm.x->ne[1];
        args.r_clip_eps   = rm.eps;
        args.r_clip_scale = rm.scale;
        args.r_clip_bias  = rm.bias;
        args.k            = km.args;
        args.v            = vm.args;
        args.prefetch_static = (!has_q || is_static_w(qm.w)) && is_static_w(rm.rb_w) &&
                               is_static_w(rm.clip_w) && is_static_w(km.w) && is_static_w(vm.w);

        ggml_cuda_op_pre_attn(*cuda_ctx, args);
        return total_n - 1;
    };

    // Attempt 4-way {Q, R, K, V}
    pre_attn_q_match  qm;
    pre_attn_r_match  rm;
    pre_attn_kv_match km, vm;
    if (ggml_cuda_match_pre_attn_q(cgraph, i, qm) && qm.end < fuse_end) {
        const int r_i = skip_views(qm.end);
        if (r_i < fuse_end && ggml_cuda_match_pre_attn_r(cgraph, r_i, rm) && rm.end < fuse_end) {
            const int k_i = skip_views(rm.end);
            if (k_i < fuse_end && ggml_cuda_match_pre_attn_kv(cgraph, k_i, false, km) && km.end < fuse_end) {
                const int v_i = skip_views(km.end);
                if (v_i < fuse_end && ggml_cuda_match_pre_attn_kv(cgraph, v_i, true, vm)) {
                    if (int n = try_launch(true, qm, rm, km, vm)) {
                        return n;
                    }
                }
            }
        }
    }

    // Attempt 3-way {R, K, V} (e.g. if Q ran separately due to buffer overlap with R)
    if (ggml_cuda_match_pre_attn_r(cgraph, i, rm) && rm.end < fuse_end) {
        const int k_i = skip_views(rm.end);
        if (k_i < fuse_end && ggml_cuda_match_pre_attn_kv(cgraph, k_i, false, km) && km.end < fuse_end) {
            const int v_i = skip_views(km.end);
            if (v_i < fuse_end && ggml_cuda_match_pre_attn_kv(cgraph, v_i, true, vm)) {
                if (int n = try_launch(false, qm, rm, km, vm)) {
                    return n;
                }
            }
        }
    }

    return 0;
}

static int ggml_cuda_try_fuse_fattn_rel_gate(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    if (i + 3 > fuse_end) {
        return 0;
    }
    ggml_tensor * fa  = cgraph->nodes[i];
    ggml_tensor * rsh = cgraph->nodes[i + 1];
    if (fa->op != GGML_OP_FLASH_ATTN_EXT || rsh->op != GGML_OP_RESHAPE || rsh->src[0] != fa) {
        return 0;
    }

    bool gate_sigmoid = false;
    int  n_nodes      = 3;
    ggml_tensor * mul = nullptr;
    const ggml_tensor * gate_mul = nullptr;

    if (fa->src[0] != nullptr && fa->src[0]->ne[1] >= 2 && fa->src[0]->ne[1] <= 8) {
        int sig_idx = i + 2;
        if (sig_idx < fuse_end && cgraph->nodes[sig_idx]->op == GGML_OP_VIEW) {
            ++sig_idx;
        }
        if (sig_idx + 1 < fuse_end &&
                cgraph->nodes[sig_idx]->op == GGML_OP_UNARY &&
                ggml_get_unary_op(cgraph->nodes[sig_idx]) == GGML_UNARY_OP_SIGMOID &&
                cgraph->nodes[sig_idx + 1]->op == GGML_OP_MUL) {
            ggml_tensor * sig = cgraph->nodes[sig_idx];
            mul = cgraph->nodes[sig_idx + 1];
            const ggml_tensor * fa_out = (sig_idx == i + 3 && cgraph->nodes[i + 2]->view_src == rsh)
                ? cgraph->nodes[i + 2]
                : rsh;
            if ((mul->src[0] == fa_out && mul->src[1] == sig) || (mul->src[1] == fa_out && mul->src[0] == sig) ||
                    (mul->src[0] == rsh && mul->src[1] == sig) || (mul->src[1] == rsh && mul->src[0] == sig)) {
                int     idxs_g[5];
                ggml_op ops_g[5];
                int     cnt_g = 0;
                for (int k = i; k <= sig_idx + 1; ++k) {
                    // Only include an intermediate VIEW in the fused subgraph if it is a view of rsh (internal);
                    // if it is an external view of Gate (src of sig), exclude it from the fused subgraph.
                    if (k == i + 2 && sig_idx == i + 3 && cgraph->nodes[k]->view_src != rsh) {
                        continue;
                    }
                    idxs_g[cnt_g] = k;
                    ops_g[cnt_g]  = cgraph->nodes[k]->op;
                    ++cnt_g;
                }
                const int out_g = sig_idx + 1;
                if (ggml_can_fuse_subgraph_ext(cgraph, idxs_g, cnt_g, ops_g, &out_g, 1)) {
                    gate_mul     = sig->src[0];
                    gate_sigmoid = true;
                    n_nodes      = (sig_idx + 1) - i + 1;
                }
            }
        }
    }

    if (!gate_sigmoid) {
        mul = cgraph->nodes[i + 2];
        if (mul->op != GGML_OP_MUL) {
            return 0;
        }
        gate_mul = (mul->src[0] == rsh) ? mul->src[1] : ((mul->src[1] == rsh) ? mul->src[0] : nullptr);
        static constexpr ggml_op ops3[3] = { GGML_OP_FLASH_ATTN_EXT, GGML_OP_RESHAPE, GGML_OP_MUL };
        const int out3 = i + 2;
        if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &out3, 1)) {
            return 0;
        }
    }

    if (!ggml_is_contiguous(fa) || !ggml_is_contiguous(mul) ||
            fa->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * gate_base = (gate_mul && gate_mul->view_src) ? gate_mul->view_src : gate_mul;
    const uintptr_t gate_align_mask = gate_sigmoid ? 15u : 7u;
    if (!gate_mul || gate_mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate_mul) ||
            !ggml_are_same_shape(gate_mul, mul) || ggml_nelements(gate_mul) != ggml_nelements(fa) ||
            ((uintptr_t(mul->data) | uintptr_t(gate_mul->data)) & gate_align_mask) != 0 ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, n_nodes, gate_base)) {
        return 0;
    }

    bool has_onfly = false;
    ggml_cuda_fattn_rel_bias_onfly onfly = {};
    if (tl_rel_bias_scope && tl_rel_bias_scope->ctx == cuda_ctx && fa->src[6] != nullptr) {
        auto it = tl_rel_bias_scope->entries.find(fa->src[6]);
        if (it != tl_rel_bias_scope->entries.end()) {
            // Sigmoid-gate fusion runs gqa_splitk which requires materialized bias, not deferred on-the-fly bias.
            if (gate_sigmoid) {
                return 0;
            }
            has_onfly = true;
            onfly = it->second;
        }
    }
    if (!has_onfly) {
        if (!ggml_flash_attn_ext_bias_is_indexed(fa) ||
                !ggml_cuda_flash_attn_ext_mma_f16_rel_supported(cuda_ctx->device, fa, nullptr)) {
            return 0;
        }
    }
    if (gate_sigmoid && !ggml_cuda_flash_attn_ext_gqa_splitk_rel_supported(cuda_ctx->device, fa)) {
        return 0;
    }

    // Check output overlap against all inputs (mul == gate_mul in-place is safe since each thread reads before writing).
    // For gqa_splitk (gate_sigmoid) with n_kv > 16, actual_splits >= 2 stages partials in a separate pool buffer and only
    // writes mul in the combine kernel after Q and bias are completely consumed, so mul overlapping Q (s==0) or bias (s==6) is safe!
    if (mul->data != gate_mul->data && ggml_cuda_tensors_overlap(mul, gate_mul)) {
        return 0;
    }
    bool force_split = false;
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        const ggml_tensor * src = fa->src[s];
        if (!src) {
            continue;
        }
        // Deferred bias buffer is never read when has_onfly is true.
        if (has_onfly && s == 6) {
            continue;
        }
        if (ggml_cuda_tensors_overlap(mul, src)) {
            if (gate_sigmoid && (s == 0 || s == 6) && fa->src[1] != nullptr && fa->src[1]->ne[1] > 16) {
                force_split = true;
                continue;
            }
            return 0;
        }
    }
    if (has_onfly) {
        if (ggml_cuda_tensors_overlap(mul, onfly.w) ||
                (!onfly.r_data && ggml_cuda_tensors_overlap(mul, onfly.r)) ||
                (!onfly.sinks_data && ggml_cuda_tensors_overlap(mul, onfly.sinks)) ||
                (onfly.clip_w && ggml_cuda_tensors_overlap(mul, onfly.clip_w)) ||
                (onfly.clip_f && ggml_cuda_tensors_overlap(mul, onfly.clip_f))) {
            return 0;
        }
        tl_rel_bias_scope->entries.erase(fa->src[6]);
    }

    bool bf16_out = false;
#if !defined(GGML_USE_HIP)
    if (gate_sigmoid && !ggml_cuda_tensors_overlap(mul, gate_mul)) {
        const ggml_tensor * bf16_act = ggml_cuda_find_bf16_projection_input(
            cgraph, mul, ggml_cuda_info().devices[cuda_ctx->device].cc);
        if (bf16_act == mul) {
            bf16_out = true;
            cuda_ctx->humming_bf16_activations.insert(mul);
        }
    }
#endif

    ggml_cuda_fattn_kv_minmax_cache * kv_cache =
        (tl_rel_bias_scope && tl_rel_bias_scope->ctx == cuda_ctx) ? &tl_rel_bias_scope->kv_cache : nullptr;
    ggml_cuda_flash_attn_ext_mma_f16_rel(*cuda_ctx, fa, has_onfly ? &onfly : nullptr, gate_mul, mul, kv_cache, gate_sigmoid, bf16_out, force_split);
    return n_nodes - 1;
}

static int ggml_cuda_try_fuse_sigmoid_mul(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    if (i + 2 > fuse_end) {
        return 0;
    }
    ggml_tensor * sig = cgraph->nodes[i];
    ggml_tensor * mul = cgraph->nodes[i + 1];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || mul->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * b = sig->src[0];
    const ggml_tensor * a = (mul->src[0] == sig) ? mul->src[1] : ((mul->src[1] == sig) ? mul->src[0] : nullptr);
    if (!a || !b || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(mul) ||
            !ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, mul) ||
            (ggml_nelements(mul) % 4) != 0 ||
            ((uintptr_t(a->data) | uintptr_t(b->data) | uintptr_t(mul->data)) & 15) != 0 ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, 2, a) ||
            ggml_cuda_tensor_produced_in_range(cgraph, i, 2, b)) {
        return 0;
    }
    // Elementwise in-place (mul->data == a->data or b->data) is safe; partial misaligned overlap is not.
    if ((mul->data != a->data && ggml_cuda_tensors_overlap(mul, a)) ||
        (mul->data != b->data && ggml_cuda_tensors_overlap(mul, b))) {
        return 0;
    }
    static constexpr ggml_op ops[2] = { GGML_OP_UNARY, GGML_OP_MUL };
    const int out = i + 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, 2, ops, &out, 1)) {
        return 0;
    }
    const ggml_tensor * bf16_act = nullptr;
#if !defined(GGML_USE_HIP)
    if (mul->data != a->data && mul->data != b->data) {
        bf16_act = ggml_cuda_find_bf16_projection_input(
            cgraph, mul, ggml_cuda_info().devices[cuda_ctx->device].cc);
    }
#endif
    ggml_cuda_op_mul_sigmoid(*cuda_ctx, a, b, mul, bf16_act);
    return 1;
}

static int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    switch (cgraph->nodes[i]->op) {
        case GGML_OP_MUL_MAT_ID:
            return ggml_cuda_try_fuse_gate_up_situ(cuda_ctx, cgraph, i, fuse_end);
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_try_fuse_fattn_rel_gate(cuda_ctx, cgraph, i, fuse_end);
        case GGML_OP_UNARY:
            return ggml_cuda_try_fuse_sigmoid_mul(cuda_ctx, cgraph, i, fuse_end);
        case GGML_OP_CONCAT:
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i, fuse_end)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i, fuse_end)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i, fuse_end);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i, fuse_end);
        case GGML_OP_MUL:
            if (int n = ggml_cuda_try_fuse_scaled_situ(cuda_ctx, cgraph, i, fuse_end)) {
                return n;
            }
            [[fallthrough]];
        case GGML_OP_L2_NORM:
            if (int n = ggml_cuda_try_fuse_pre_attn(cuda_ctx, cgraph, i, fuse_end)) {
                return n;
            }
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i, fuse_end);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i, fuse_end);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i, fuse_end);
        default:
            return 0;
    }
}

static int ggml_cuda_try_fuse_exl3_bundle(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || node->src[0] == nullptr || !ggml_cuda_is_exl3(node->src[0]->type)) {
        return 0;
    }
    const int exl3_cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    // N-way single-token EXL3 multi-projection bundle (allows distinct src[1] inputs + optional trailing sigmoid).
    if (GGML_CUDA_CC_IS_NVIDIA(exl3_cc) && exl3_cc >= GGML_CUDA_CC_AMPERE &&
            node->ne[1] == 1 && ggml_cuda_exl3_codebook(node->src[0]->type) == 2 &&
            i + 1 < fuse_end) {
        ggml_tensor * mms[GGML_CUDA_EXL3_MULTI_MAX];
        const ggml_type ref_type = node->src[0]->type;
        const int64_t   ref_k    = node->src[0]->ne[0];
        int n_mats = 0;
        while (n_mats < GGML_CUDA_EXL3_MULTI_MAX && i + n_mats < fuse_end) {
            ggml_tensor * m = cgraph->nodes[i + n_mats];
            if (m->op != GGML_OP_MUL_MAT || m->src[0] == nullptr || m->src[0]->type != ref_type ||
                    m->ne[1] != 1 || m->src[0]->ne[0] != ref_k ||
                    !ggml_cuda_exl3_supports_mul_mat(m) || !m->src[2] || !m->src[3]) {
                break;
            }
            mms[n_mats++] = m;
        }
        if (n_mats >= 2) {
            // Optional trailing SIGMOID on the last projection (e.g. Gate_s = sigmoid(Gate)).
            ggml_tensor * sig_node = nullptr;
            if (i + n_mats < fuse_end) {
                ggml_tensor * cand = cgraph->nodes[i + n_mats];
                if (cand->op == GGML_OP_UNARY && ggml_get_unary_op(cand) == GGML_UNARY_OP_SIGMOID &&
                        cand->src[0] == mms[n_mats - 1] &&
                        cand->type == GGML_TYPE_F32 && ggml_is_contiguous(cand) &&
                        ggml_are_same_shape(cand, mms[n_mats - 1])) {
                    sig_node = cand;
                }
            }
            auto try_multi = [&](ggml_tensor * sig) -> int {
                const int total_n = n_mats + (sig ? 1 : 0);
                ggml_op ops[GGML_CUDA_EXL3_MULTI_MAX + 1];
                int outputs[GGML_CUDA_EXL3_MULTI_MAX];
                for (int p = 0; p < n_mats; ++p) {
                    ops[p]     = GGML_OP_MUL_MAT;
                    outputs[p] = (sig && p == n_mats - 1) ? (i + n_mats) : (i + p);
                }
                if (sig) {
                    ops[n_mats] = GGML_OP_UNARY;
                }
                if (!ggml_can_fuse_subgraph(cgraph, i, total_n, ops, outputs, n_mats)) {
                    return 0;
                }
                // Verify all inputs are produced outside the fused range and all outputs are pairwise disjoint
                // from each other and from weights/scales and any later slot's src[1]. Overlap with an earlier
                // or own src[1] (p >= q) is safe because ggml_cuda_exl3_multi stages aliased src[1] vectors
                // into fresh pool memory before launching the fused kernel.
                for (int p = 0; p < n_mats; ++p) {
                    const ggml_tensor * out_p = cgraph->nodes[outputs[p]];
                    const ggml_tensor * ins_p[4] = { mms[p]->src[0], mms[p]->src[1], mms[p]->src[2], mms[p]->src[3] };
                    for (const ggml_tensor * in_t : ins_p) {
                        if (in_t && ggml_cuda_tensor_produced_in_range(cgraph, i, total_n, in_t)) {
                            return 0;
                        }
                    }
                    for (int q = 0; q < n_mats; ++q) {
                        if (p != q && ggml_cuda_tensors_overlap(out_p, cgraph->nodes[outputs[q]])) {
                            return 0;
                        }
                        if (mms[q]->src[0] && ggml_cuda_tensors_overlap(out_p, mms[q]->src[0])) { return 0; }
                        if (mms[q]->src[2] && ggml_cuda_tensors_overlap(out_p, mms[q]->src[2])) { return 0; }
                        if (mms[q]->src[3] && ggml_cuda_tensors_overlap(out_p, mms[q]->src[3])) { return 0; }
                        if (p < q && mms[q]->src[1] && ggml_cuda_tensors_overlap(out_p, mms[q]->src[1])) {
                            return 0;
                        }
                    }
                }
                if (ggml_cuda_exl3_multi(*cuda_ctx, mms, n_mats, sig)) {
                    return total_n - 1;
                }
                return 0;
            };
            if (sig_node) {
                if (int adv = try_multi(sig_node)) {
                    return adv;
                }
            }
            if (int adv = try_multi(nullptr)) {
                return adv;
            }
        }
    }
    if (i + 1 < fuse_end && cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT &&
            ((exl3_cc == 860 && (node->ne[1] <= 8 || node->ne[1] == 13)) ||
             (GGML_CUDA_CC_IS_NVIDIA(exl3_cc) && exl3_cc >= GGML_CUDA_CC_AMPERE && node->ne[1] == 1))) {
        const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
        const int outputs[] = { i, i + 1 };
        if (ggml_can_fuse_subgraph(cgraph, i, 2, ops, outputs, 2) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, outputs, 2) &&
                ggml_cuda_exl3_bundle(*cuda_ctx, node, cgraph->nodes[i + 1])) {
            return 1;
        }
    }
    return 0;
}

static int ggml_cuda_try_fuse_mul_mm(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    ggml_tensor * node = cgraph->nodes[i];
    // Fused elementwise MUL(a, b) -> MUL_MAT(w, mul) [-> static short_conv(Ts=1, S=1, kw=1) [-> ADD(res)]]
    // (e.g. gated attention output * Gate_s -> wo -> attn_post_conv [+ inpSA]).
    if (node->op != GGML_OP_MUL || i + 1 >= fuse_end ||
            cgraph->nodes[i + 1]->op != GGML_OP_MUL_MAT ||
            cgraph->nodes[i + 1]->src[1] != node ||
            !((cgraph->nodes[i + 1]->src[2] == nullptr && cgraph->nodes[i + 1]->src[3] == nullptr) ||
              ggml_cuda_is_exl3(cgraph->nodes[i + 1]->src[0]->type))) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[i + 1];
#if !defined(GGML_USE_HIP)
    if (mm->src[0] != nullptr && ggml_cuda_marlin_owner_is_repacked(mm->src[0])) {
        return 0;
    }
#endif
    const ggml_tensor * a = node->src[0];
    const ggml_tensor * b = node->src[1];
    if (!a || !b || a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(a, b) || !ggml_are_same_stride(a, b) ||
            !ggml_is_contiguous(a) || !ggml_is_contiguous(b)) {
        return 0;
    }

    // Try extended fusion with trailing static short_conv (+ optional residual ADD) for T == 1 BF16/F16/MMVQ/EXL3 wo.
    const bool sc_mmvf = mm->src[0]->type == GGML_TYPE_BF16 || mm->src[0]->type == GGML_TYPE_F16;
    const bool sc_exl3 = !sc_mmvf && ggml_cuda_is_exl3(mm->src[0]->type);
    const bool sc_mmvq = !sc_mmvf && !sc_exl3 && ggml_cuda_mul_mat_vec_q_mul_in_sc_supported(mm->src[0]->type) &&
        ggml_cuda_should_fuse_mul_mat_vec_q(mm);
    if ((sc_mmvf || sc_mmvq || sc_exl3) && mm->ne[1] == 1 && mm->ne[2] == 1 && mm->ne[3] == 1) {
        int sc_i = i + 2;
        while (sc_i < fuse_end && ggml_cuda_is_view_or_noop(cgraph->nodes[sc_i])) {
            ++sc_i;
        }
        if (sc_i + 8 <= fuse_end && cgraph->nodes[sc_i]->op == GGML_OP_CONCAT &&
                ggml_get_op_params_i32(cgraph->nodes[sc_i], 0) == 0) {
            const ggml_tensor * cc   = cgraph->nodes[sc_i];
            const ggml_tensor * past = cc->src[0];
            const ggml_tensor * xin  = cc->src[1];
            const int64_t K1 = past->ne[0];
            const int64_t C  = cc->ne[1];
            const int64_t S  = cc->ne[2];
            const int64_t Ts = cc->ne[0] - K1;
            const int64_t K  = K1 + 1;
            if (cc->type == GGML_TYPE_F32 && past->type == GGML_TYPE_F32 && past->nb[0] == sizeof(float) &&
                    cc->ne[3] == 1 && ggml_is_contiguous(cc) &&
                    xin->op == GGML_OP_TRANSPOSE && xin->src[0]->op == GGML_OP_RESHAPE &&
                    xin->src[0]->src[0] == mm &&
                    S == 1 && Ts == 1 && C == mm->ne[0] && K >= 2 && K <= 8 &&
                    past->ne[1] == C && past->ne[2] == 1 && xin->ne[0] == 1) {
                int k_rsh = -1, k_tr = -1;
                for (int p = i + 2; p < sc_i; ++p) {
                    if (cgraph->nodes[p] == xin->src[0]) { k_rsh = p; }
                    if (cgraph->nodes[p] == xin)         { k_tr  = p; }
                }
                if (k_rsh >= 0 && k_tr >= 0) {
                    int     idxs[24];
                    ggml_op ops[24];
                    int     n_sub = 0;
                    auto add_nd = [&](int idx) {
                        idxs[n_sub] = idx;
                        ops[n_sub]  = cgraph->nodes[idx]->op;
                        n_sub++;
                    };
                    add_nd(i);
                    add_nd(i + 1);
                    add_nd(k_rsh);
                    add_nd(k_tr);
                    add_nd(sc_i);
                    int k = sc_i + 1;
                    const ggml_tensor * cell   = nullptr;
                    int                 st_idx = -1;
                    int64_t             ch_s   = K1;
                    bool st_ok = false;
                    if (k + 7 <= fuse_end && cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
                        const ggml_tensor * win = cgraph->nodes[k];
                        const ggml_tensor * ar  = cgraph->nodes[k + 1];
                        const ggml_tensor * sb  = cgraph->nodes[k + 2];
                        const ggml_tensor * cs  = cgraph->nodes[k + 3];
                        const ggml_tensor * ord = cgraph->nodes[k + 4];
                        const ggml_tensor * sl  = cgraph->nodes[k + 5];
                        const ggml_tensor * sr  = cgraph->nodes[k + 6];
                        const int64_t n_slots = ar->ne[0];
                        if (ord->ne[0] == 1 && win->op == GGML_OP_VIEW && sb->op == GGML_OP_SCALE && cs->op == GGML_OP_CPY &&
                                ord->op == GGML_OP_VIEW && sl->op == GGML_OP_VIEW && sr->op == GGML_OP_SET_ROWS &&
                                ggml_get_op_params_f32(ar, 0) == 0.0f && ggml_get_op_params_f32(ar, 2) == 1.0f && sb->src[0] == ar &&
                                ggml_get_op_params_f32(sb, 0) == -1.0f && ggml_get_op_params_f32(sb, 1) == (float) (n_slots - 1) &&
                                cs->src[0] == sb && cs->type == GGML_TYPE_I32 && ord->view_src == cs &&
                                ord->view_offs == (size_t) (n_slots - 1) * sizeof(int32_t) && n_slots >= 1 &&
                                win->view_src == cc && win->ne[0] == K1 && win->ne[1] == 1 && win->ne[2] == C && win->ne[3] == 1 &&
                                win->nb[0] == sizeof(float) && win->nb[1] == sizeof(float) && win->nb[2] == cc->nb[1] && win->nb[3] == cc->nb[2] &&
                                win->view_offs == sizeof(float) &&
                                sr->src[0] == win && sr->src[1] == ord && sr->src[2] == sl && sl->type == GGML_TYPE_F32 && sl->nb[0] == sizeof(float) &&
                                sl->ne[0] == K1 && sl->ne[1] == n_slots && sl->ne[2] == C && sl->ne[3] == 1 &&
                                ggml_node_get_use_count(cgraph, k + 1) == 1 && ggml_node_get_use_count(cgraph, k + 2) == 1 &&
                                ggml_node_get_use_count(cgraph, k + 3) == 1 + (cs->src[1] == cs ? 1 : 0) && ggml_node_get_use_count(cgraph, k + 4) == 1 &&
                                !(ar->flags & GGML_TENSOR_FLAG_OUTPUT) && !(sb->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                !(cs->flags & GGML_TENSOR_FLAG_OUTPUT) && !(ord->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                                (ar->flags & GGML_TENSOR_FLAG_COMPUTE) && (sb->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                                (cs->flags & GGML_TENSOR_FLAG_COMPUTE)) {
                            cell   = sl;
                            st_idx = k + 6;
                            ch_s   = sl->nb[2] / sizeof(float);
                            add_nd(k);
                            add_nd(k + 6);
                            k += 7;
                            st_ok = true;
                        }
                    } else if (k + 3 <= fuse_end) {
                        const ggml_tensor * tail = cgraph->nodes[k];
                        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
                        cell = cgraph->nodes[k + 1];
                        if (tail->op == GGML_OP_VIEW && cell->op == GGML_OP_VIEW && cpy->op == GGML_OP_CPY &&
                                tail->view_src == cc && tail->view_offs == sizeof(float) && tail->ne[0] == K1 && tail->ne[1] == C &&
                                tail->ne[2] == 1 && tail->nb[1] == cc->nb[1] && tail->nb[2] == cc->nb[2] && cpy->src[0] == tail && cpy->src[1] == cell &&
                                cell->type == GGML_TYPE_F32 && cell->nb[0] == sizeof(float) && cell->ne[0] == K1 * C && ggml_nrows(cell) == 1 &&
                                ggml_get_op_params_i32(cpy, 0) == 0) {
                            st_idx = k + 2;
                            add_nd(k);
                            add_nd(k + 2);
                            k += 3;
                            st_ok = true;
                        }
                    }
                    if (st_ok && k + 4 <= fuse_end) {
                        const ggml_tensor * conv    = cgraph->nodes[k];
                        const ggml_tensor * conv_w  = conv->src[1];
                        const ggml_tensor * conv_r  = cgraph->nodes[k + 1];
                        const ggml_tensor * res_add = cgraph->nodes[k + 2];
                        ggml_tensor *       sc      = cgraph->nodes[k + 3];
                        if (conv->op == GGML_OP_SSM_CONV && conv->src[0] == cc &&
                                conv_w->type == GGML_TYPE_F32 && ggml_is_contiguous(conv_w) && conv_w->ne[0] == K && conv_w->ne[1] == C &&
                                conv_r->op == GGML_OP_RESHAPE && conv_r->src[0] == conv && conv_r->ne[0] == C && conv_r->ne[1] == 1 &&
                                res_add->op == GGML_OP_ADD && res_add->src[0] == mm && res_add->src[1] == conv_r &&
                                sc->op == GGML_OP_SCALE && sc->src[0] == res_add && ggml_is_contiguous(sc) && sc->type == GGML_TYPE_F32) {
                            add_nd(k);
                            add_nd(k + 1);
                            add_nd(k + 2);
                            add_nd(k + 3);
                            k += 4;
                            ggml_tensor *       sc_dst = sc;
                            const ggml_tensor * resid  = nullptr;
                            if (k < fuse_end && cgraph->nodes[k]->op == GGML_OP_ADD &&
                                    (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
                                ggml_tensor *       add = cgraph->nodes[k];
                                const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
                                if (r != sc && !ggml_cuda_tensor_produced_in_range(cgraph, i, k - i, r) &&
                                        r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
                                        ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
                                    int try_outs[] = { st_idx, k };
                                    add_nd(k);
                                    if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, try_outs, 2)) {
                                        sc_dst = add;
                                        resid  = r;
                                        k += 1;
                                    } else {
                                        n_sub--;
                                    }
                                }
                            }
                            const int total_n = k - i;
                            const int outs[]  = { st_idx, k - 1 };
                            const ggml_tensor * exts[] = { mm->src[0], mm->src[2], mm->src[3], a, b, past, conv_w, resid };
                            bool ok = ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2) &&
                                !ggml_cuda_tensors_overlap(cell, sc_dst);
                            for (const ggml_tensor * ext : exts) {
                                if (ext && ggml_cuda_tensor_produced_in_range(cgraph, i, total_n, ext)) {
                                    ok = false;
                                }
                            }
                            const bool past_in_place = past->data == cell->data && (int64_t) (past->nb[1] / sizeof(float)) == ch_s;
                            if (ok) {
                                // Role-specific overlap checks: only the past role may alias cell (when past_in_place),
                                // and only the resid role may alias sc_dst (when resid->data == sc_dst->data).
                                const ggml_tensor * non_past_reads[] = { mm->src[0], mm->src[2], mm->src[3], a, b, conv_w, resid };
                                for (const ggml_tensor * t : non_past_reads) {
                                    if (t && ggml_cuda_tensors_overlap(cell, t)) {
                                        ok = false;
                                    }
                                }
                                if (ggml_cuda_tensors_overlap(cell, past) && !past_in_place) {
                                    ok = false;
                                }
                                const ggml_tensor * non_resid_reads[] = { mm->src[0], mm->src[2], mm->src[3], a, b, past, conv_w };
                                for (const ggml_tensor * t : non_resid_reads) {
                                    if (t && ggml_cuda_tensors_overlap(sc_dst, t)) {
                                        ok = false;
                                    }
                                }
                                if (resid && ggml_cuda_tensors_overlap(sc_dst, resid) && resid->data != sc_dst->data) {
                                    ok = false;
                                }
                            }
                            if (ok) {
                                ggml_cuda_mmvf_short_conv_epilogue sc_ep = {};
                                sc_ep.past       = (const float *) past->data;
                                sc_ep.past_s1    = past->nb[1] / sizeof(float);
                                sc_ep.w          = (const float *) conv_w->data;
                                sc_ep.res        = resid ? (const float *) resid->data : nullptr;
                                sc_ep.dst        = (float *) sc_dst->data;
                                sc_ep.state      = (float *) cell->data;
                                sc_ep.state_ch_s = ch_s;
                                sc_ep.K          = (int) K;
                                sc_ep.scale      = ggml_get_op_params_f32(sc, 0);
                                sc_ep.bias       = ggml_get_op_params_f32(sc, 1);
                                if (sc_mmvf) {
                                    if (ggml_cuda_mul_mat_vec_f_mul_in(*cuda_ctx, mm->src[0], a, b, mm, &sc_ep)) {
                                        return total_n - 1;
                                    }
                                } else if (sc_exl3) {
                                    if (ggml_cuda_mul_mat_exl3_mul_in(*cuda_ctx, a, b, mm, &sc_ep)) {
                                        return total_n - 1;
                                    }
                                } else if (ggml_cuda_mul_mat_vec_q_mul_in_sc(*cuda_ctx, mm->src[0], a, b, sc_ep)) {
                                    return total_n - 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    static constexpr ggml_op mul_mm_ops[2] = { GGML_OP_MUL, GGML_OP_MUL_MAT };
    const int mul_mm_out = i + 1;
    if (ggml_can_fuse_subgraph(cgraph, i, 2, mul_mm_ops, &mul_mm_out, 1) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, &mul_mm_out, 1)) {
        if (ggml_cuda_is_exl3(mm->src[0]->type)) {
            if (ggml_cuda_mul_mat_exl3_mul_in(*cuda_ctx, a, b, mm)) {
                return 1;
            }
        } else {
            if (ggml_cuda_mul_mat_vec_f_mul_in(*cuda_ctx, mm->src[0], a, b, mm)) {
                return 1;
            }
            if (mm->src[0]->type != GGML_TYPE_F8_E4M3 && ggml_cuda_should_fuse_mul_mat_vec_q(mm)) {
                ggml_cuda_mul_mat_vec_q_mul_in(*cuda_ctx, mm->src[0], a, b, mm);
                return 1;
            }
        }
    }
    return 0;
}

static int ggml_cuda_try_fuse_mm_multi(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || i + 1 >= fuse_end || cgraph->nodes[i + 1]->op != GGML_OP_MUL_MAT) {
        return 0;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // Consecutive multi-token (T >= 4) BF16 MUL_MATs sharing the same F32 src[1]:
    // pack their immutable BF16 weights once (reusing contiguous subslices across looped passes)
    // and execute 1 cuBLAS BF16 GEMM + 1 vectorized BF16->F32 split kernel (eliminates small
    // split-K GEMMs and splitKreduce launches across Q/Gate/R/sinks/K/V and speculative verify).
    {
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const ggml_tensor * ref_src1 = node->src[1];
        const bool ref_in_bf16_single = ref_src1 != nullptr && cuda_ctx->humming_bf16_activations.count(ref_src1) != 0;
        const auto ref_bf16_uses_it   = ref_src1 != nullptr ? cuda_ctx->humming_bf16_activation_uses.find(ref_src1)
                                                            : cuda_ctx->humming_bf16_activation_uses.end();
        const bool ref_in_bf16_multi  = ref_bf16_uses_it != cuda_ctx->humming_bf16_activation_uses.end();
        const bool ref_in_bf16_sidecar = ref_src1 != nullptr && cuda_ctx->humming_bf16_activation_ptrs.count(ref_src1) != 0;
        if (cc >= GGML_CUDA_CC_AMPERE && ref_src1 != nullptr && !ref_in_bf16_single && !ref_in_bf16_sidecar &&
                ref_src1->type == GGML_TYPE_F32 && ggml_is_contiguous(ref_src1) &&
                ref_src1->ne[1] >= 2 && ref_src1->ne[1] <= INT_MAX &&
                ref_src1->ne[2] == 1 && ref_src1->ne[3] == 1) {
            ggml_tensor * mms[8];
            int n_mats = 0;
            int n_same = 0;
            int64_t M_total = 0;
            int64_t M_same  = 0;
            bool multi_x = false;
            const int64_t K_in = ref_src1->ne[0];
            const int64_t T    = ref_src1->ne[1];
            const bool allow_multi_x = (cc == GGML_CUDA_CC_BLACKWELL && !ref_in_bf16_multi &&
                T >= 2 && T <= 16 && (K_in % 64) == 0 && K_in >= 256);
            const int max_mats = ref_in_bf16_multi ? std::min(8, ref_bf16_uses_it->second) : 8;
            const ggml_tensor * prev_src1 = ref_src1;
            while (n_mats < max_mats && i + n_mats < fuse_end) {
                ggml_tensor * mm = cgraph->nodes[i + n_mats];
                const ggml_tensor * w = mm->src[0];
                const ggml_tensor * s1 = mm->src[1];
                if (mm->op != GGML_OP_MUL_MAT || (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                        !ggml_cuda_cublas_bf16_compute_ok(cc, mm) ||
                        s1 == nullptr || mm->src[2] != nullptr || mm->src[3] != nullptr ||
                        mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
                        w == nullptr || w->type != GGML_TYPE_BF16 || !ggml_is_contiguous(w) ||
                        !ggml_cuda_tensor_is_immutable_weights(w) ||
                        w->ne[0] != K_in || w->ne[2] != 1 || w->ne[3] != 1 ||
                        mm->ne[0] != w->ne[1] || mm->ne[1] != T || mm->ne[2] != 1 || mm->ne[3] != 1 ||
                        (mm->ne[0] % 8) != 0 ||
                        (!ref_in_bf16_multi && T <= 8 && w->ne[1] < 256) ||
                        ggml_cuda_tensors_overlap(mm, s1) || ggml_cuda_tensors_overlap(mm, w)) {
                    break;
                }
                if (s1 != prev_src1) {
                    if (!allow_multi_x || (M_total & 15) != 0 ||
                            s1->type != GGML_TYPE_F32 || !ggml_is_contiguous(s1) ||
                            s1->ne[0] != K_in || s1->ne[1] != T || s1->ne[2] != 1 || s1->ne[3] != 1 ||
                            cuda_ctx->humming_bf16_activations.count(s1) != 0 ||
                            cuda_ctx->humming_bf16_activation_uses.count(s1) != 0) {
                        break;
                    }
                    multi_x = true;
                }
                bool overlap_prev = false;
                for (int k = 0; k < n_mats; ++k) {
                    if (ggml_cuda_tensors_overlap(mm, mms[k]) ||
                            ggml_cuda_tensors_overlap(mm, mms[k]->src[1]) ||
                            ggml_cuda_tensors_overlap(s1, mms[k])) {
                        overlap_prev = true;
                        break;
                    }
                }
                if (overlap_prev) {
                    break;
                }
                mms[n_mats++] = mm;
                M_total += w->ne[1];
                prev_src1 = s1;
                if (!multi_x) {
                    n_same = n_mats;
                    M_same = M_total;
                }
            }
            // cuBLAS fallback only supports T >= 4 and single src[1]; if multi_x exceeds the
            // Blackwell MMA M_total limit, trim back to the same-src[1] prefix.
            if (multi_x && M_total >= 32768) {
                n_mats  = n_same;
                M_total = M_same;
                multi_x = false;
            }
            // Only group projections matching the ordinary BF16-operand cuBLAS / Blackwell MMA dispatch
            // (on Ampere, T <= 8 uses F32-activation mmvf; on Blackwell, MMA requires M_total >= 256 & K >= 256).
            if (!multi_x && T <= 8 && !(cc == GGML_CUDA_CC_BLACKWELL && M_total >= 256 && M_total < 32768 && (K_in % 64) == 0 && K_in >= 256)) {
                n_mats = 0;
            }
            if (n_mats >= 2 && M_total <= INT_MAX) {
                // For ordinary F32 activations, verify every constituent projection would take a
                // BF16-activation standalone executor before packing or launching either grouped path.
                // Retained-BF16 activations already consume BF16 in standalone execution.
                if (!ref_in_bf16_multi) {
                    const auto & dev_info = ggml_cuda_info().devices[cuda_ctx->device];
                    for (int k = 0; k < n_mats; ++k) {
                        if (ggml_cuda_bf16_standalone_act_type(dev_info.cc, dev_info.warp_size, mms[k]) != GGML_TYPE_BF16) {
                            return 0;
                        }
                    }
                }
                cudaStream_t stream = cuda_ctx->stream();
                // Never clear caches/graphs mid-evaluation or during capture; decline cached packs until
                // the outer graph-compute entry safely drains streams and latches the new weight epoch.
                if (cuda_ctx->cached_weight_epoch != ggml_cuda_weight_buffer_epoch().load(std::memory_order_relaxed)) {
                    return 0;
                }

                const nv_bfloat16 * packed_w = nullptr;
                for (auto & e : cuda_ctx->bf16_packed_weights) {
                    if (e.cols != K_in || (int) e.ptrs.size() < n_mats) {
                        continue;
                    }
                    for (int s = 0; s + n_mats <= (int) e.ptrs.size(); ++s) {
                        bool match = true;
                        for (int k = 0; k < n_mats; ++k) {
                            if (e.ptrs[s + k] != mms[k]->src[0]->data || e.rows[s + k] != mms[k]->src[0]->ne[1]) {
                                match = false;
                                break;
                            }
                        }
                        if (match) {
                            ggml_backend_cuda_context::wait_cached_weight_ready(e.producer_stream, e.ready_event, stream);
                            int64_t row_off = 0;
                            for (int j = 0; j < s; ++j) {
                                row_off += e.rows[j];
                            }
                            packed_w = e.dev_ptr + row_off * K_in;
                            break;
                        }
                    }
                    if (packed_w != nullptr) {
                        break;
                    }
                }

                if (packed_w == nullptr) {
                    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
                    const size_t bytes_needed = size_t(M_total) * size_t(K_in) * sizeof(nv_bfloat16);
                    size_t free_b = 0, total_b = 0;
                    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
                            cap_status == cudaStreamCaptureStatusNone &&
                            cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                            free_b > (2ULL << 30) + bytes_needed &&
                            cuda_ctx->bf16_packed_weights_bytes + bytes_needed <= (2ULL << 30)) {
                        nv_bfloat16 * dev_ptr = nullptr;
                        if (cudaMalloc(&dev_ptr, bytes_needed) == cudaSuccess) {
                            ggml_backend_cuda_context::bf16_packed_weight_entry entry;
                            entry.cols            = K_in;
                            entry.dev_ptr         = dev_ptr;
                            entry.nbytes          = bytes_needed;
                            entry.producer_stream = stream;
                            CUDA_CHECK(cudaEventCreateWithFlags(&entry.ready_event, cudaEventDisableTiming));
                            entry.ptrs.reserve(n_mats);
                            entry.rows.reserve(n_mats);
                            int64_t row_off = 0;
                            for (int k = 0; k < n_mats; ++k) {
                                const int64_t rk = mms[k]->src[0]->ne[1];
                                entry.ptrs.push_back(mms[k]->src[0]->data);
                                entry.rows.push_back(rk);
                                CUDA_CHECK(cudaMemcpyAsync(
                                    dev_ptr + row_off * K_in, mms[k]->src[0]->data,
                                    size_t(rk) * size_t(K_in) * sizeof(nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, stream));
                                row_off += rk;
                            }
                            CUDA_CHECK(cudaEventRecord(entry.ready_event, stream));
                            cuda_ctx->bf16_packed_weights_bytes += bytes_needed;
                            cuda_ctx->bf16_packed_weights.push_back(std::move(entry));
                            packed_w = dev_ptr;
                        }
                    }
                }

                if (packed_w != nullptr) {
                    if (cc == GGML_CUDA_CC_BLACKWELL && T >= 2 && T <= 16 &&
                            M_total >= 256 && M_total < 32768 && (K_in % 64) == 0 && K_in >= 256) {
                        float * dsts[8];
                        const void * xs[8];
                        int row_ends[8];
                        int acc = 0;
                        for (int k = 0; k < n_mats; ++k) {
                            dsts[k] = (float *) mms[k]->data;
                            xs[k]   = mms[k]->src[1]->data;
                            acc += (int) mms[k]->ne[0];
                            row_ends[k] = acc;
                        }
                        if (ggml_cuda_op_mul_mat_bf16_t8_mma(
                                *cuda_ctx, packed_w, ref_src1->data, ref_in_bf16_multi,
                                M_total, K_in, T, K_in, n_mats, dsts, row_ends,
                                multi_x ? xs : nullptr)) {
                            if (ref_in_bf16_multi) {
                                for (int k = 0; k < n_mats; ++k) {
                                    const bool consumed = cuda_ctx->consume_bf16_activation(ref_src1);
                                    GGML_ASSERT(consumed);
                                }
                            }
                            return n_mats - 1;
                        }
                    }
                    if (multi_x || T < 4) {
                        return 0;
                    }
                    {
                        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                        const bool is_cap = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                             cap_st != cudaStreamCaptureStatusNone);
                        // Grouped BF16 cuBLAS allocates temporary pool scratch (y_f32, optional src1_tmp);
                        // on legacy non-VMM pools, freed scratch can be evicted under later OOM before replay.
                        if (is_cap && !cuda_ctx->pool().is_vmm()) {
                            return 0;
                        }
                    }
                    const nv_bfloat16 * src1_bf16 = nullptr;
                    ggml_cuda_pool_alloc<nv_bfloat16> src1_tmp(cuda_ctx->pool());
                    if (ref_in_bf16_multi) {
                        for (int k = 0; k < n_mats; ++k) {
                            const bool consumed = cuda_ctx->consume_bf16_activation(ref_src1);
                            GGML_ASSERT(consumed);
                        }
                        src1_bf16 = static_cast<const nv_bfloat16 *>(ref_src1->data);
                    } else {
                        src1_bf16 = ggml_cuda_prepare_bf16_input(
                            *cuda_ctx, ref_src1, ggml_nelements(ref_src1), stream);
                        if (src1_bf16 == nullptr) {
                            src1_tmp.alloc(size_t(K_in) * size_t(T));
                            const auto convert_fn = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
                            convert_fn(ref_src1->data, src1_tmp.get(), size_t(K_in) * size_t(T), stream);
                            src1_bf16 = src1_tmp.get();
                        }
                    }
                    ggml_cuda_pool_alloc<float> y_f32(cuda_ctx->pool(), size_t(M_total) * size_t(T));
                    const float alpha = 1.0f;
                    const float beta  = 0.0f;
                    cublasHandle_t cublas_h = cuda_ctx->cublas_handle();
                    CUBLAS_CHECK(cublasSetStream(cublas_h, stream));
                    CUBLAS_CHECK(cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                        (int) M_total, (int) T, (int) K_in,
                        &alpha, packed_w,  CUDA_R_16BF, (int) K_in,
                                src1_bf16, CUDA_R_16BF, (int) K_in,
                        &beta,  y_f32.ptr, CUDA_R_32F,  (int) M_total,
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

                    float * dsts[8];
                    int row_ends[8];
                    int acc = 0;
                    for (int k = 0; k < n_mats; ++k) {
                        dsts[k] = (float *) mms[k]->data;
                        acc += (int) mms[k]->ne[0];
                        row_ends[k] = acc;
                    }
                    ggml_cuda_split_f32_multi(y_f32.ptr, dsts, row_ends, n_mats, (int) M_total, (int) T, stream);
                    return n_mats - 1;
                }
            }
        }
    }
#endif

    // consecutive small-batch f16/bf16 MUL_MATs (same ncols/n_tokens; allows distinct src1 inputs)
    {
        ggml_tensor * mms[MMVF_F16_MULTI_MAX];
        int n_mats = 0;
        const ggml_tensor * ref_src1 = node->src[1];
        const ggml_type w_type = node->src[0] ? node->src[0]->type : GGML_TYPE_COUNT;
        while (n_mats < MMVF_F16_MULTI_MAX && i + n_mats < fuse_end) {
            ggml_tensor * mm = cgraph->nodes[i + n_mats];
            const auto & dev_info = ggml_cuda_info().devices[cuda_ctx->device];
            if ((mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    mm->src[2] != nullptr || mm->src[3] != nullptr ||
                    cuda_ctx->is_retained_bf16_activation(mm->src[1]) ||
                    ggml_cuda_bf16_standalone_act_type(dev_info.cc, dev_info.warp_size, mm) != GGML_TYPE_F32 ||
                    !ggml_cuda_mul_mat_vec_f16_multi_supported(mm, ref_src1) ||
                    mm->src[0]->type != w_type || ggml_cuda_tensors_overlap(mm, mm->src[1]) ||
                    ggml_cuda_tensors_overlap(mm, mm->src[0])) {
                break;
            }
            bool overlap_prev = false;
            for (int k = 0; k < n_mats; ++k) {
                if (ggml_cuda_tensors_overlap(mm, mms[k]) ||
                        ggml_cuda_tensors_overlap(mm, mms[k]->src[0]) ||
                        ggml_cuda_tensors_overlap(mm, mms[k]->src[1]) ||
                        ggml_cuda_tensors_overlap(mms[k], mm->src[0]) ||
                        ggml_cuda_tensors_overlap(mms[k], mm->src[1])) {
                    overlap_prev = true;
                    break;
                }
            }
            if (overlap_prev) {
                break;
            }
            mms[n_mats++] = mm;
        }
        if (n_mats >= 2) {
            // fold in a SIGMOID of the last result when only views sit between them
            const ggml_tensor * last = mms[n_mats - 1];
            const int j = ggml_cuda_next_non_view(cgraph, i + n_mats, fuse_end);
            const ggml_tensor * sig = j < fuse_end ? cgraph->nodes[j] : nullptr;
            bool fuse_sig = sig && (sig->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                sig->type == GGML_TYPE_F32 && sig->src[0]->data == last->data &&
                ggml_nelements(sig) == ggml_nelements(last) && ggml_is_contiguous(sig) &&
                ggml_is_contiguous(sig->src[0]) && ggml_is_contiguous(last);
            for (int k = 0; fuse_sig && k < n_mats; ++k) {
                if ((k < n_mats - 1 && ggml_cuda_tensors_overlap(sig, mms[k])) ||
                        (k == n_mats - 1 && sig->data != last->data && ggml_cuda_tensors_overlap(sig, last)) ||
                        ggml_cuda_tensors_overlap(sig, mms[k]->src[0]) ||
                        ggml_cuda_tensors_overlap(sig, mms[k]->src[1])) {
                    fuse_sig = false;
                }
            }
            ggml_cuda_mul_mat_vec_f16_multi(*cuda_ctx, mms, n_mats, fuse_sig ? sig : nullptr);
            return fuse_sig ? j - i : n_mats - 1;
        }
    }

    // consecutive small-batch quantized MUL_MATs (e.g. QKV/gate/rel/sink, including per-matrix src1 and mixed quant types)
    {
        ggml_tensor * mms[MMVQ_MULTI_MAX];
        int n_mats = 0;
        const ggml_tensor * ref_src1 = node->src[1];
        while (n_mats < MMVQ_MULTI_MAX && i + n_mats < fuse_end) {
            ggml_tensor * mm = cgraph->nodes[i + n_mats];
            if ((mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    mm->src[2] != nullptr || mm->src[3] != nullptr ||
#if !defined(GGML_USE_HIP)
                    (mm->src[0] != nullptr && ggml_cuda_marlin_owner_is_repacked(mm->src[0])) ||
#endif
                    !ggml_cuda_mul_mat_vec_q_multi_supported(mm, ref_src1) ||
                    ggml_cuda_tensors_overlap(mm, mm->src[0])) {
                break;
            }
            // Note: mm overlapping its own or an earlier slot's src[1] (k <= n_mats) is safe because
            // ggml_cuda_mul_mat_vec_q_multi quantizes all src[1] inputs into separate pool/cache q8_1
            // buffers BEFORE writing any mm output. Earlier output mms[k] overlapping later mm->src[1]
            // (data dependency / overwrite order) is still forbidden.
            bool overlap_prev = false;
            for (int k = 0; k < n_mats; ++k) {
                if (ggml_cuda_tensors_overlap(mm, mms[k]) ||
                        ggml_cuda_tensors_overlap(mm, mms[k]->src[0]) ||
                        ggml_cuda_tensors_overlap(mms[k], mm->src[0]) ||
                        ggml_cuda_tensors_overlap(mms[k], mm->src[1])) {
                    overlap_prev = true;
                    break;
                }
            }
            if (overlap_prev) {
                break;
            }
            mms[n_mats++] = mm;
        }
        if (n_mats >= 2) {
            const ggml_tensor * last = mms[n_mats - 1];
            const int j = ggml_cuda_next_non_view(cgraph, i + n_mats, fuse_end);
            const ggml_tensor * sig = j < fuse_end ? cgraph->nodes[j] : nullptr;
            bool fuse_sig = sig && (sig->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                sig->op == GGML_OP_UNARY && ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID &&
                sig->type == GGML_TYPE_F32 && sig->src[0]->data == last->data &&
                ggml_nelements(sig) == ggml_nelements(last) && sig->ne[0] == last->ne[0] &&
                ggml_is_contiguous(sig) && ggml_is_contiguous(sig->src[0]) && ggml_is_contiguous(last);
            for (int k = 0; fuse_sig && k < n_mats; ++k) {
                if ((k < n_mats - 1 && ggml_cuda_tensors_overlap(sig, mms[k])) ||
                        (k == n_mats - 1 && sig->data != last->data && ggml_cuda_tensors_overlap(sig, last)) ||
                        ggml_cuda_tensors_overlap(sig, mms[k]->src[0])) {
                    fuse_sig = false;
                }
            }
            ggml_cuda_mul_mat_vec_q_multi(*cuda_ctx, mms, n_mats, fuse_sig ? sig : nullptr);
            return fuse_sig ? j - i : n_mats - 1;
        }
    }

    return 0;
}

// Fused DSpark Markov vocab projection:
//   MUL_MAT(BF16 [256, V], F32 [256, 1]) [+ ADD(b1)] [+ [VIEW] ADD(b2)] [+ SCALE -> TANH -> SCALE]
// Uses a 1-warp-per-row 128-bit coalesced BF16 GEMV kernel (zero SMEM, full GDDR7 bandwidth).
static int ggml_cuda_try_fuse_dspark_fold_gemv(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || !node->src[0] || !node->src[1] || node->src[2] != nullptr || node->src[3] != nullptr) {
        return 0;
    }
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];
    if (w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
            w->ne[0] != 256 || w->ne[1] < 16384 || w->ne[2] != 1 || w->ne[3] != 1 ||
            x->ne[0] != 256 || x->ne[1] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
            node->ne[0] != w->ne[1] || node->ne[1] != 1 || node->ne[2] != 1 || node->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(node) ||
            ((uintptr_t) w->data & 15) != 0 || ((uintptr_t) x->data & 15) != 0) {
        return 0;
    }

    const int64_t nrows = w->ne[1];
    int     idxs[10];
    ggml_op ops[10];
    int     n_sub = 0;
    idxs[n_sub] = i;
    ops[n_sub]  = GGML_OP_MUL_MAT;
    n_sub++;

    ggml_tensor * cur = node;
    int pos = i + 1;
    const ggml_tensor * b1 = nullptr;
    const ggml_tensor * b2 = nullptr;

    for (int add_try = 0; add_try < 2; ++add_try) {
        const int next = ggml_cuda_next_non_view(cgraph, pos, fuse_end);
        if (next >= fuse_end || cgraph->nodes[next]->op != GGML_OP_ADD) {
            break;
        }
        ggml_tensor * add = cgraph->nodes[next];
        const ggml_tensor * other = (add->src[0] == cur) ? add->src[1] : ((add->src[1] == cur) ? add->src[0] : nullptr);
        if (!other || other == cur || other->type != GGML_TYPE_F32 ||
                other->nb[0] != sizeof(float) || other->ne[0] != nrows ||
                other->ne[1] != 1 || other->ne[2] != 1 || other->ne[3] != 1 ||
                add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) ||
                add->ne[0] != nrows || add->ne[1] != 1 || add->ne[2] != 1 || add->ne[3] != 1) {
            break;
        }
        bool views_ok = true;
        for (int v = pos; v < next; ++v) {
            const ggml_tensor * vn = cgraph->nodes[v];
            if ((vn->src[0] && ggml_cuda_tensor_produced_in_range(cgraph, i, pos - i, vn->src[0])) ||
                (vn->view_src && ggml_cuda_tensor_produced_in_range(cgraph, i, pos - i, vn->view_src))) {
                views_ok = false;
                break;
            }
        }
        if (!views_ok) {
            break;
        }
        if (!b1) { b1 = other; } else { b2 = other; }
        idxs[n_sub] = next;
        ops[n_sub]  = GGML_OP_ADD;
        n_sub++;
        cur = add;
        pos = next + 1;
    }

    float inv_cap = 0.0f;
    float cap     = 0.0f;
    if (pos + 3 <= fuse_end &&
            cgraph->nodes[pos]->op == GGML_OP_SCALE &&
            cgraph->nodes[pos + 1]->op == GGML_OP_UNARY &&
            ggml_get_unary_op(cgraph->nodes[pos + 1]) == GGML_UNARY_OP_TANH &&
            cgraph->nodes[pos + 2]->op == GGML_OP_SCALE) {
        ggml_tensor * sc1 = cgraph->nodes[pos];
        ggml_tensor * th  = cgraph->nodes[pos + 1];
        ggml_tensor * sc2 = cgraph->nodes[pos + 2];
        const float s1   = ggml_get_op_params_f32(sc1, 0);
        const float b_s1 = ggml_get_op_params_f32(sc1, 1);
        const float s2   = ggml_get_op_params_f32(sc2, 0);
        const float b_s2 = ggml_get_op_params_f32(sc2, 1);
        if (sc1->src[0] == cur && th->src[0] == sc1 && sc2->src[0] == th &&
                b_s1 == 0.0f && b_s2 == 0.0f && s2 != 0.0f &&
                sc2->type == GGML_TYPE_F32 && ggml_is_contiguous(sc2) &&
                sc2->ne[0] == nrows && sc2->ne[1] == 1 && sc2->ne[2] == 1 && sc2->ne[3] == 1) {
            inv_cap = s1;
            cap     = s2;
            idxs[n_sub] = pos;     ops[n_sub] = GGML_OP_SCALE; n_sub++;
            idxs[n_sub] = pos + 1; ops[n_sub] = GGML_OP_UNARY; n_sub++;
            idxs[n_sub] = pos + 2; ops[n_sub] = GGML_OP_SCALE; n_sub++;
            cur = sc2;
            pos += 3;
        }
    }

    if (cap == 0.0f && pos < fuse_end &&
            cgraph->nodes[pos]->op == GGML_OP_ARGMAX &&
            cgraph->nodes[pos]->src[0] == cur &&
            cgraph->nodes[pos]->type == GGML_TYPE_I32 &&
            ggml_nelements(cgraph->nodes[pos]) == 1) {
        ggml_tensor * am = cgraph->nodes[pos];
        idxs[n_sub] = pos;
        ops[n_sub]  = GGML_OP_ARGMAX;
        const int am_sub = n_sub + 1;
        const int am_out = pos;
        if (ggml_can_fuse_subgraph_ext(cgraph, idxs, am_sub, ops, &am_out, 1)) {
            auto produced_inside_am = [&](const ggml_tensor * t) {
                if (!t) { return false; }
                const ggml_tensor * base_t = t->view_src ? t->view_src : t;
                for (int s = 0; s < am_sub; ++s) {
                    if (cgraph->nodes[idxs[s]] == t || cgraph->nodes[idxs[s]] == base_t) {
                        return true;
                    }
                }
                return false;
            };
            if (!produced_inside_am(w) && !produced_inside_am(x) &&
                    !produced_inside_am(b1) && !produced_inside_am(b2) &&
                    !ggml_cuda_tensors_overlap(am, w) &&
                    (!b1 || !ggml_cuda_tensors_overlap(am, b1)) &&
                    (!b2 || !ggml_cuda_tensors_overlap(am, b2))) {
                if (ggml_cuda_op_dspark_fold_gemv_bf16_k256_argmax(*cuda_ctx, w, x, b1, b2, am)) {
                    return pos - i;
                }
            }
        }
    }

    if (n_sub < 2) {
        return 0;
    }

    const int out_idx = idxs[n_sub - 1];
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, &out_idx, 1)) {
        return 0;
    }

    auto produced_inside = [&](const ggml_tensor * t) {
        if (!t) { return false; }
        const ggml_tensor * base_t = t->view_src ? t->view_src : t;
        for (int s = 0; s < n_sub; ++s) {
            if (cgraph->nodes[idxs[s]] == t || cgraph->nodes[idxs[s]] == base_t) {
                return true;
            }
        }
        return false;
    };
    if (produced_inside(w) || produced_inside(x) || produced_inside(b1) || produced_inside(b2)) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(cur, w) || ggml_cuda_tensors_overlap(cur, x) ||
            (b1 && b1->data != cur->data && ggml_cuda_tensors_overlap(cur, b1)) ||
            (b2 && b2->data != cur->data && ggml_cuda_tensors_overlap(cur, b2))) {
        return 0;
    }

    if (!ggml_cuda_op_dspark_fold_gemv_bf16_k256(*cuda_ctx, w, x, b1, b2, inv_cap, cap, cur)) {
        return 0;
    }
    return pos - i - 1;
}

// Fuse Inkling-2 DSpark 18-node single-block RNN state update:
//   GET_ROWS(w1, prev) -> CONCAT(state, w1_prev) -> MUL_MAT(proj_state, step_inp) -> VIEW(ctx_s) -> ADD(raw)
//   -> VIEW/CONT/TANH(latent) + VIEW/CONT/SIGMOID(gate) -> MUL(g*state) -> SCALE(-1,1) -> VIEW/CONT/TANH(cand) -> MUL -> ADD(new_state)
static int ggml_cuda_try_fuse_dspark_rnn_step(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end) {
    if (i + 18 > fuse_end || cgraph->nodes[i + 3]->op != GGML_OP_VIEW) {
        return 0;
    }
    static constexpr int idxs_off[17] = {
        0, 1, 2, /* skip external VIEW ctx_s at +3 */ 4,
        5, 6, 7,
        8, 9, 10, 11,
        12, 13, 14, 15, 16, 17,
    };
    static constexpr ggml_op ops17[17] = {
        GGML_OP_GET_ROWS, GGML_OP_CONCAT, GGML_OP_MUL_MAT, GGML_OP_ADD,
        GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_UNARY,
        GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL,
        GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    int idxs17[17];
    for (int k = 0; k < 17; ++k) {
        idxs17[k] = i + idxs_off[k];
    }
    const int outs2[2] = { i + 7, i + 17 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs17, 17, ops17, outs2, 2)) {
        return 0;
    }

    ggml_tensor * gr        = cgraph->nodes[i + 0];
    ggml_tensor * cc        = cgraph->nodes[i + 1];
    ggml_tensor * mm        = cgraph->nodes[i + 2];
    ggml_tensor * ctx_s     = cgraph->nodes[i + 3];
    ggml_tensor * raw       = cgraph->nodes[i + 4];
    ggml_tensor * v_out     = cgraph->nodes[i + 5];
    ggml_tensor * c_out     = cgraph->nodes[i + 6];
    ggml_tensor * latent    = cgraph->nodes[i + 7];
    ggml_tensor * v_gate    = cgraph->nodes[i + 8];
    ggml_tensor * c_gate    = cgraph->nodes[i + 9];
    ggml_tensor * gate      = cgraph->nodes[i + 10];
    ggml_tensor * g_st      = cgraph->nodes[i + 11];
    ggml_tensor * omg       = cgraph->nodes[i + 12];
    ggml_tensor * v_cand    = cgraph->nodes[i + 13];
    ggml_tensor * c_cand    = cgraph->nodes[i + 14];
    ggml_tensor * cand      = cgraph->nodes[i + 15];
    ggml_tensor * omg_c     = cgraph->nodes[i + 16];
    ggml_tensor * state_out = cgraph->nodes[i + 17];

    const ggml_tensor * w1         = gr->src[0];
    const ggml_tensor * prev       = gr->src[1];
    const ggml_tensor * state_in   = cc->src[0];
    const ggml_tensor * proj_state = mm->src[0];
    const int64_t rank = state_in ? state_in->ne[0] : 0;

    if (!w1 || !prev || !state_in || !proj_state || rank <= 0 ||
            ggml_get_op_params_i32(cc, 0) != 0 || cc->src[1] != gr ||
            mm->src[1] != cc || mm->src[2] != nullptr || mm->src[3] != nullptr ||
            !((raw->src[0] == mm && raw->src[1] == ctx_s) || (raw->src[1] == mm && raw->src[0] == ctx_s)) ||
            v_out->view_src != raw  || v_out->view_offs  != (size_t) (2 * rank) * sizeof(float) || c_out->src[0]  != v_out  ||
            v_gate->view_src != raw || v_gate->view_offs != 0                                    || c_gate->src[0] != v_gate ||
            v_cand->view_src != raw || v_cand->view_offs != (size_t) rank * sizeof(float)        || c_cand->src[0] != v_cand ||
            ggml_get_unary_op(latent) != GGML_UNARY_OP_TANH    || latent->src[0] != c_out  ||
            ggml_get_unary_op(gate)   != GGML_UNARY_OP_SIGMOID || gate->src[0]   != c_gate ||
            ggml_get_unary_op(cand)   != GGML_UNARY_OP_TANH    || cand->src[0]   != c_cand ||
            !((g_st->src[0] == gate && g_st->src[1] == state_in) || (g_st->src[1] == gate && g_st->src[0] == state_in)) ||
            omg->src[0] != gate || ggml_get_op_params_f32(omg, 0) != -1.0f || ggml_get_op_params_f32(omg, 1) != 1.0f ||
            !((omg_c->src[0] == omg && omg_c->src[1] == cand) || (omg_c->src[1] == omg && omg_c->src[0] == cand)) ||
            !((state_out->src[0] == g_st && state_out->src[1] == omg_c) || (state_out->src[1] == g_st && state_out->src[0] == omg_c))) {
        return 0;
    }

    const ggml_tensor * exts[] = { w1, prev, state_in, proj_state, ctx_s->view_src ? ctx_s->view_src : ctx_s };
    for (const ggml_tensor * ext : exts) {
        if (ext && ggml_cuda_tensor_produced_in_range(cgraph, i, 18, ext)) {
            return 0;
        }
    }
    if (ggml_cuda_tensors_overlap(latent, state_out)) {
        return 0;
    }
    const ggml_tensor * ov_exts[] = { w1, proj_state, ctx_s };
    for (const ggml_tensor * ext : ov_exts) {
        if (ggml_cuda_tensors_overlap(latent, ext) || ggml_cuda_tensors_overlap(state_out, ext)) {
            return 0;
        }
    }

    if (!ggml_cuda_op_dspark_rnn_step(*cuda_ctx, w1, prev, state_in, proj_state, ctx_s, latent, state_out)) {
        return 0;
    }
    return 17;
}

// Wave 4A: Fuse Qwen4 DSV4_HC_POST (identity comb) + grouped RMS_NORM + MUL(w_norm)
// [+ RESHAPE + MUL_MAT(w_inject [4*ne0, 4] BF16, xn)] into a single kernel pass.
static int ggml_cuda_try_fuse_dsv4_hc_post_rms_norm_inject(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i, int fuse_end) {
    ggml_tensor * post = cgraph->nodes[i];
    if (post->op != GGML_OP_DSV4_HC_POST || (post->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            post->src[0] == nullptr || post->src[1] == nullptr || post->src[2] == nullptr ||
            post->src[3] != nullptr || post->type != GGML_TYPE_F32 || !ggml_is_contiguous(post)) {
        return 0;
    }

    const ggml_tensor * x           = post->src[0];
    const ggml_tensor * residual    = post->src[1];
    const ggml_tensor * prev_inject = post->src[2];
    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    if (x->type != GGML_TYPE_F32 || residual->type != GGML_TYPE_F32 || prev_inject->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(x) || !ggml_is_contiguous(residual) ||
            post->ne[0] != n_embd || post->ne[1] != 4 || post->ne[2] != n_tokens || post->ne[3] != 1 ||
            residual->ne[0] != n_embd || residual->ne[1] != 4 || residual->ne[2] != n_tokens || residual->ne[3] != 1 ||
            x->ne[2] != 1 || x->ne[3] != 1 ||
            prev_inject->ne[0] != 4 || prev_inject->ne[1] != n_tokens || prev_inject->ne[2] != 1 || prev_inject->ne[3] != 1 ||
            (prev_inject->nb[0] % sizeof(float)) != 0 || (prev_inject->nb[1] % sizeof(float)) != 0 ||
            (n_embd % 4) != 0 || n_tokens <= 0 || n_tokens > INT_MAX ||
            (((uintptr_t(x->data) | uintptr_t(residual->data) | uintptr_t(post->data)) & 15) != 0)) {
        return 0;
    }
    if ((post->data != residual->data && ggml_cuda_tensors_overlap(post, residual)) ||
            ggml_cuda_tensors_overlap(post, x) || ggml_cuda_tensors_overlap(post, prev_inject)) {
        return 0;
    }

    const int rn_idx = ggml_cuda_next_non_view(cgraph, i + 1, fuse_end);
    if (rn_idx + 1 >= fuse_end) {
        return 0;
    }
    const ggml_tensor * rn  = cgraph->nodes[rn_idx];
    ggml_tensor *       mul = cgraph->nodes[rn_idx + 1];
    if (rn->op != GGML_OP_RMS_NORM || (rn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (rn->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            rn->type != GGML_TYPE_F32 || rn->src[0] == nullptr ||
            rn->ne[0] != n_embd || rn->ne[1] != 4 || rn->ne[2] != n_tokens || rn->ne[3] != 1 ||
            ggml_node_get_use_count(cgraph, rn_idx) != 1 ||
            ggml_cuda_tensors_overlap(rn, post)) {
        return 0;
    }
    const ggml_tensor * rn_in = rn->src[0];
    if (rn_in != post) {
        if (rn_in->data != post->data || rn_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(rn_in) ||
                rn_in->ne[0] != n_embd || rn_in->ne[1] != 4 || rn_in->ne[2] != n_tokens || rn_in->ne[3] != 1) {
            return 0;
        }
    }
    for (int v = i + 1; v < rn_idx; ++v) {
        const ggml_tensor * vn = cgraph->nodes[v];
        if (vn != rn_in || (vn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
    }

    if (mul->op != GGML_OP_MUL || (mul->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
            mul->ne[0] != n_embd || mul->ne[1] != 4 || mul->ne[2] != n_tokens || mul->ne[3] != 1) {
        return 0;
    }
    const ggml_tensor * mul_src = (mul->src[0] == rn) ? mul->src[1] : (mul->src[1] == rn ? mul->src[0] : nullptr);
    if (mul_src == nullptr || mul_src->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul_src) ||
            ((uintptr_t(mul_src->data) & 15) != 0) ||
            mul_src->ne[0] != n_embd || (mul_src->ne[1] != 1 && mul_src->ne[1] != 4) ||
            mul_src->ne[2] != 1 || mul_src->ne[3] != 1) {
        return 0;
    }
    const bool mul_aliases_res = (mul->data == residual->data);
    if (ggml_cuda_tensors_overlap(post, mul_src) ||
            ggml_cuda_tensors_overlap(mul, post) || ggml_cuda_tensors_overlap(mul, x) ||
            (!mul_aliases_res && ggml_cuda_tensors_overlap(mul, residual)) ||
            ggml_cuda_tensors_overlap(mul, prev_inject) ||
            ggml_cuda_tensors_overlap(mul, mul_src)) {
        return 0;
    }

    const int mul_idx = rn_idx + 1;
    const auto & dev_info = ggml_cuda_info().devices[cuda_ctx->device];
    const int cc = dev_info.cc;
    const int warp_size = dev_info.warp_size;

    // Optional fused w_inject [4*ne0, 4] BF16 projection right after mul (and its 2D reshape).
    int inj_idx = -1;
    const ggml_tensor * w_inject = nullptr;
    ggml_tensor * inject_dst = nullptr;
    bool inj_needs_tmp = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    {
        const int cand_idx = ggml_cuda_next_non_view(cgraph, mul_idx + 1, fuse_end);
        if (cand_idx < fuse_end && cgraph->nodes[cand_idx]->op == GGML_OP_MUL_MAT) {
            ggml_tensor * mm = cgraph->nodes[cand_idx];
            const ggml_tensor * w  = mm->src[0];
            const ggml_tensor * xi = mm->src[1];
            bool views_ok = true;
            for (int v = mul_idx + 1; v < cand_idx; ++v) {
                const ggml_tensor * vn = cgraph->nodes[v];
                if (vn->op != GGML_OP_RESHAPE || vn->src[0] != mul || vn->data != mul->data ||
                        vn->type != GGML_TYPE_F32 || !ggml_is_contiguous(vn) ||
                        ggml_nelements(vn) != ggml_nelements(mul)) {
                    views_ok = false;
                    break;
                }
            }
            const bool xi_ok = (xi == mul) ||
                (xi != nullptr && xi->op == GGML_OP_RESHAPE && xi->src[0] == mul &&
                 xi->data == mul->data && xi->type == GGML_TYPE_F32 && ggml_is_contiguous(xi) &&
                 xi->ne[0] == 4 * n_embd && xi->ne[1] == n_tokens && xi->ne[2] == 1 && xi->ne[3] == 1);
            if (views_ok && xi_ok && (mm->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && w != nullptr &&
                    w->type == GGML_TYPE_BF16 && ggml_is_contiguous(w) &&
                    ((uintptr_t(w->data) & 7) == 0) &&
                    w->ne[0] == 4 * n_embd && w->ne[1] == 4 && w->ne[2] == 1 && w->ne[3] == 1 &&
                    mm->src[2] == nullptr && mm->src[3] == nullptr &&
                    mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) &&
                    mm->ne[0] == 4 && mm->ne[1] == n_tokens && mm->ne[2] == 1 && mm->ne[3] == 1 &&
                    ggml_get_op_params_i32(mm, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
                    !ggml_cuda_mul_mat_bad_padding_clear(w) &&
                    ggml_cuda_bf16_standalone_act_type(cc, warp_size, mm) == GGML_TYPE_BF16 &&
                    !ggml_cuda_tensors_overlap(mm, post) && !ggml_cuda_tensors_overlap(mm, mul) &&
                    !ggml_cuda_tensors_overlap(mm, mul_src) && !ggml_cuda_tensors_overlap(mm, w)) {
                // Exact mm->data == prev_inject->data is CTA-local (each CTA reads prev_inject[it]
                // at entry and writes inject[it] at exit). Overlap with x, residual, or partial
                // prev_inject uses a tiny 4*T*4 byte staging tail in hc_bf16_sidecar + D2D copy.
                const bool exact_pinj = (mm->data == prev_inject->data &&
                    prev_inject->nb[0] == sizeof(float) && prev_inject->nb[1] == 4 * sizeof(float));
                const bool overlaps_live_in =
                    ggml_cuda_tensors_overlap(mm, x) ||
                    ggml_cuda_tensors_overlap(mm, residual) ||
                    (!exact_pinj && ggml_cuda_tensors_overlap(mm, prev_inject));
                inj_idx       = cand_idx;
                w_inject      = w;
                inject_dst    = mm;
                inj_needs_tmp = overlaps_live_in;
            }
        }
    }
#endif

    // Check BF16 retention for mul (ignoring the fused inj_idx consumer if present).
    bool retain_bf16 = false;
    bool has_marlin_consumer = false;
    constexpr int max_alias_nodes = 4;
    const ggml_tensor * alias_tensors[max_alias_nodes];
    int                 alias_indices[max_alias_nodes];
    int                 alias_uses[max_alias_nodes];
    int                 n_aliases = 0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    {
        bool all_consumers_bf16_ok = !(mul->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            bf16_mma_hardware_available(cc);
        int                 max_consumer_idx = mul_idx;
        bool                has_bf16_mm = false;
        if (all_consumers_bf16_ok) {
            alias_tensors[0] = mul;
            alias_indices[0] = mul_idx;
            alias_uses[0]    = 0;
            n_aliases        = 1;
        }
        for (int a = 0; all_consumers_bf16_ok && a < n_aliases; ++a) {
            const ggml_tensor * cur = alias_tensors[a];
            const int cur_idx = alias_indices[a];
            int total_uses_found = 0;
            for (int j = cur_idx + 1; all_consumers_bf16_ok && j < cgraph->n_nodes; ++j) {
                ggml_tensor * consumer = cgraph->nodes[j];
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (consumer->src[s] != cur) {
                        continue;
                    }
                    ++total_uses_found;
                    if (j == inj_idx) {
                        // Consumed inside this fused kernel; do not increment alias_uses[a].
                        continue;
                    }
                    if (j > max_consumer_idx) {
                        max_consumer_idx = j;
                    }
                    if (consumer->op == GGML_OP_RESHAPE) {
                        if (s != 0 || (consumer->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                                consumer->data != mul->data ||
                                consumer->type != GGML_TYPE_F32 ||
                                !ggml_is_contiguous(consumer) ||
                                ggml_nelements(consumer) != ggml_nelements(mul)) {
                            all_consumers_bf16_ok = false;
                            break;
                        }
                        bool already = false;
                        for (int k = 0; k < n_aliases; ++k) {
                            if (alias_tensors[k] == consumer) {
                                already = true;
                                break;
                            }
                        }
                        if (!already) {
                            if (n_aliases >= max_alias_nodes) {
                                all_consumers_bf16_ok = false;
                                break;
                            }
                            alias_tensors[n_aliases] = consumer;
                            alias_indices[n_aliases] = j;
                            alias_uses[n_aliases]    = 0;
                            ++n_aliases;
                        }
                        continue;
                    }
                    if (consumer->op == GGML_OP_DSV4_HC_PRE) {
                        if (s != 0 || consumer->src[1] == cur ||
                                ggml_get_op_params_i32(consumer, 1) == 0) {
                            all_consumers_bf16_ok = false;
                            break;
                        }
                        ++alias_uses[a];
                        continue;
                    }
                    const ggml_tensor * weight = consumer->src[0];
                    if (consumer->op != GGML_OP_MUL_MAT || s != 1 || weight == nullptr ||
                            consumer->type != GGML_TYPE_F32 ||
                            ggml_get_op_params_i32(consumer, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
                            ggml_cuda_mul_mat_bad_padding_clear(weight)) {
                        all_consumers_bf16_ok = false;
                        break;
                    }
                    const bool bf16_gemm = weight->type == GGML_TYPE_BF16 && ggml_is_contiguous(weight) &&
                        consumer->src[2] == nullptr && consumer->src[3] == nullptr &&
                        ggml_cuda_cublas_bf16_compute_ok(cc, consumer) &&
                        ggml_cuda_bf16_standalone_act_type(cc, warp_size, consumer) == GGML_TYPE_BF16 &&
                        (cur->ne[1] > 16 ||
                         (cc == GGML_CUDA_CC_BLACKWELL && cur->ne[1] >= 4 &&
                          cur->ne[2] == 1 && cur->ne[3] == 1 &&
                          weight->ne[2] == 1 && weight->ne[3] == 1 &&
                          weight->ne[0] >= 1024 && weight->ne[1] < 32768));
                    const bool marlin = !mul_aliases_res && (
                        (weight->type == GGML_TYPE_Q4_A32 && ggml_cuda_marlin_q4_a32_is_repacked(weight) &&
                         ggml_cuda_marlin_q4_a32_accepts_mul_mat(weight, cur, consumer->src[2], consumer, cc)) ||
                        (weight->type == GGML_TYPE_Q8_0_G128 && ggml_cuda_marlin_q8_g128_is_repacked(weight) &&
                         ggml_cuda_marlin_q8_g128_accepts_mul_mat(weight, cur, consumer->src[2], consumer, cc)));
                    if (!bf16_gemm && !marlin) {
                        all_consumers_bf16_ok = false;
                        break;
                    }
                    if (marlin) {
                        has_marlin_consumer = true;
                    }
                    ++alias_uses[a];
                    has_bf16_mm = true;
                }
            }
            if (total_uses_found != ggml_node_get_use_count(cgraph, cur_idx)) {
                all_consumers_bf16_ok = false;
            }
        }
        for (int m = mul_idx + 1; all_consumers_bf16_ok && m <= max_consumer_idx; ++m) {
            if (m == inj_idx) {
                continue;
            }
            const ggml_tensor * t = cgraph->nodes[m];
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            if (ggml_cuda_tensors_overlap(t, mul) ||
                    (t->op == GGML_OP_CPY && t->src[1] != nullptr && ggml_cuda_tensors_overlap(t->src[1], mul)) ||
                    (t->op == GGML_OP_SET_ROWS && t->src[2] != nullptr && ggml_cuda_tensors_overlap(t->src[2], mul))) {
                all_consumers_bf16_ok = false;
            }
        }
        retain_bf16 = all_consumers_bf16_ok && has_bf16_mm && ((uintptr_t(mul->data) & 7) == 0);
    }
#endif

    void *  xn_dst_override = nullptr;
    float * inject_tmp      = nullptr;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool use_xn_sidecar = retain_bf16 && mul_aliases_res && !has_marlin_consumer;
    if (use_xn_sidecar || (inject_dst != nullptr && inj_needs_tmp)) {
        const size_t xn_bytes = use_xn_sidecar
            ? GGML_PAD((size_t) ggml_nelements(mul) * sizeof(nv_bfloat16), 16)
            : 0;
        const size_t inj_bytes = (inject_dst != nullptr && inj_needs_tmp)
            ? (size_t) 4 * (size_t) n_tokens * sizeof(float)
            : 0;
        void * sidecar = cuda_ctx->acquire_hc_bf16_sidecar(xn_bytes + inj_bytes, cuda_ctx->stream());
        if (sidecar != nullptr) {
            if (use_xn_sidecar) {
                xn_dst_override = sidecar;
            }
            if (inj_bytes > 0) {
                inject_tmp = reinterpret_cast<float *>(static_cast<char *>(sidecar) + xn_bytes);
            }
        } else {
            // Sidecar unavailable (already in use, during capture before growth, or OOM):
            // decline the entire match so inject's BF16 consumer count cannot drift out of sync.
            return 0;
        }
    }
#endif

    if (!retain_bf16 && ((uintptr_t(mul->data) & 15) != 0)) {
        return 0;
    }

    ggml_cuda_op_dsv4_hc_post_rms_norm_inject(
        *cuda_ctx, post, rn, mul, mul_src, retain_bf16, w_inject, inject_dst, xn_dst_override, inject_tmp);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (retain_bf16) {
        for (int a = 0; a < n_aliases; ++a) {
            if (alias_uses[a] > 0) {
                const auto inserted = cuda_ctx->humming_bf16_activation_uses.emplace(alias_tensors[a], alias_uses[a]);
                GGML_ASSERT(inserted.second);
                if (xn_dst_override != nullptr) {
                    cuda_ctx->humming_bf16_activation_ptrs[alias_tensors[a]] = xn_dst_override;
                    ++cuda_ctx->hc_bf16_sidecar.in_use;
                }
            }
        }
    }
#endif
    return (inject_dst != nullptr ? inj_idx : mul_idx) - i;
}

// Wave 5B: Fuse BF16 hc_up (MUL_MAT -> [RESHAPE] -> gated DSV4_HC_PRE) in one Tensor-Core pass,
// keeping FP32 gate accumulation and eliminating the 4*n_embd*T gate write/read + pool scratch.
static int ggml_cuda_try_fuse_hc_up_pre_bf16(
        ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph, int i, int fuse_end) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(cuda_ctx, cgraph, i, fuse_end);
    return 0;
#else
    const auto & dev_info = ggml_cuda_info().devices[cuda_ctx->device];
    const int cc = dev_info.cc;
    const int warp_size = dev_info.warp_size;
    if (!ampere_mma_available(cc) || dev_info.smpbo < 65536) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || (mm->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            mm->src[0] == nullptr || mm->src[1] == nullptr ||
            mm->src[2] != nullptr || mm->src[3] != nullptr ||
            mm->type != GGML_TYPE_F32 || !ggml_is_contiguous(mm) ||
            ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return 0;
    }
    const ggml_tensor * w  = mm->src[0];
    const ggml_tensor * lo = mm->src[1];
    if (w->type != GGML_TYPE_BF16 || !ggml_is_contiguous(w) ||
            w->ne[2] != 1 || w->ne[3] != 1 ||
            w->ne[0] <= 0 || (w->ne[0] % 64) != 0 || w->ne[0] > 256 ||
            w->ne[1] > INT_MAX ||
            lo->type != GGML_TYPE_F32 || !ggml_is_contiguous(lo) ||
            lo->ne[0] != w->ne[0] ||
            lo->ne[1] <= 16 || lo->ne[1] > INT_MAX ||
            lo->ne[2] != 1 || lo->ne[3] != 1 ||
            ((uintptr_t(w->data) & 15) != 0) || ((uintptr_t(lo->data) & 15) != 0) ||
            ggml_cuda_mul_mat_bad_padding_clear(w) ||
            !ggml_cuda_cublas_bf16_compute_ok(cc, mm) ||
            ggml_cuda_bf16_standalone_act_type(cc, warp_size, mm) != GGML_TYPE_BF16 ||
            cuda_ctx->is_retained_bf16_activation(lo)) {
        return 0;
    }

    const int pre_idx = ggml_cuda_next_non_view(cgraph, i + 1, fuse_end);
    if (pre_idx >= fuse_end) {
        return 0;
    }
    ggml_tensor * pre = cgraph->nodes[pre_idx];
    if (pre->op != GGML_OP_DSV4_HC_PRE || (pre->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
            ggml_get_op_params_i32(pre, 1) == 0 ||
            pre->src[0] == nullptr || pre->src[1] == nullptr ||
            pre->type != GGML_TYPE_F32 || !ggml_is_contiguous(pre) ||
            ((uintptr_t(pre->data) & 7) != 0)) {
        return 0;
    }
    const ggml_tensor * xn      = pre->src[0];
    const ggml_tensor * gate_in = pre->src[1];
    if (xn == mm || xn == gate_in ||
            xn->type != GGML_TYPE_F32 || !ggml_is_contiguous(xn) ||
            xn->ne[0] <= 0 || (xn->ne[0] % 128) != 0 || (xn->ne[0] / 128) > 65535 || xn->ne[1] != 4 ||
            xn->ne[0] != gate_in->ne[0] || xn->ne[1] != gate_in->ne[1] ||
            xn->ne[2] != gate_in->ne[2] || xn->ne[3] != 1 || gate_in->ne[3] != 1 ||
            pre->ne[0] != xn->ne[0] || pre->ne[1] != xn->ne[2] || pre->ne[2] != 1 || pre->ne[3] != 1 ||
            gate_in->ne[0] * gate_in->ne[1] != w->ne[1] || gate_in->ne[2] != lo->ne[1] ||
            gate_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(gate_in)) {
        return 0;
    }
    const void * xn_ptr = cuda_ctx->retained_bf16_activation_data(xn);
    const size_t xn_align_mask = cuda_ctx->is_retained_bf16_activation(xn) ? 3u : 7u;
    if ((uintptr_t(xn_ptr) & xn_align_mask) != 0) {
        return 0;
    }

    if (ggml_node_get_use_count(cgraph, i) != 1) {
        return 0;
    }
    if (gate_in != mm) {
        if (gate_in->op != GGML_OP_RESHAPE || gate_in->src[0] != mm ||
                gate_in->data != mm->data || (gate_in->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        int rv = -1;
        for (int v = i + 1; v < pre_idx; ++v) {
            if (cgraph->nodes[v] == gate_in) {
                rv = v;
                break;
            }
        }
        if (rv < 0 || ggml_node_get_use_count(cgraph, rv) != 1) {
            return 0;
        }
    }

    if (ggml_cuda_tensors_overlap(pre, w) || ggml_cuda_tensors_overlap(pre, xn) ||
            ggml_cuda_tensors_overlap(mm, xn) || ggml_cuda_tensors_overlap(mm, w) ||
            ggml_cuda_tensors_overlap(mm, lo)) {
        return 0;
    }
    const float * lo_override = nullptr;
    if (ggml_cuda_tensors_overlap(pre, lo)) {
        // When gallocr reuses dead lo for pre, stage the small [K, T] lo tensor into the
        // otherwise unused mm->data buffer (guaranteed disjoint from lo/w/xn/pre).
        if (ggml_nbytes(mm) < ggml_nbytes(lo) || ((uintptr_t(mm->data) & 15) != 0) ||
                ggml_cuda_tensors_overlap(mm, pre)) {
            return 0;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            mm->data, lo->data, ggml_nbytes(lo), cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
        lo_override = static_cast<const float *>(mm->data);
    }

    ggml_cuda_op_dsv4_hc_up_pre_bf16_mma(*cuda_ctx, w, lo, pre, lo_override);
    return pre_idx - i;
#endif
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i, int fuse_end = -1) {
    if (fuse_end < 0 || fuse_end > cgraph->n_nodes) {
        fuse_end = cgraph->n_nodes;
    }

    static const bool disable_fusion = [] {
        const char * value = std::getenv("GGML_CUDA_DISABLE_FUSION");
        return value != nullptr && std::atoi(value) != 0;
    }();
    if (disable_fusion) {
        return 0;
    }

    if (int n = ggml_cuda_try_fuse_inkling2(cuda_ctx, cgraph, i, fuse_end)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_dspark_fold_gemv(cuda_ctx, cgraph, i, fuse_end)) {
        return n;
    }
    if (int n = ggml_cuda_try_fuse_dspark_rnn_step(cuda_ctx, cgraph, i, fuse_end)) {
        return n;
    }

    ggml_tensor * node = cgraph->nodes[i];
    if (fuse_end < cgraph->n_nodes) {
        // When an execution boundary (deferred upload wait or concurrent stream switch)
        // lies ahead, only run matchers that strictly honor fuse_end while keeping the
        // full cgraph's use counts for external-reader validation.
        if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) &&
                node->src[0] != nullptr && ggml_cuda_is_exl3(node->src[0]->type)) {
            if (node->op == GGML_OP_MUL_MAT_ID) {
                return ggml_cuda_try_fuse_moe_reduce_short_conv(cuda_ctx, cgraph, i, fuse_end);
            }
            return ggml_cuda_try_fuse_exl3_bundle(cuda_ctx, cgraph, i, fuse_end);
        }
        if (node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_REPEAT || node->op == GGML_OP_MUL) {
            if (int n = ggml_cuda_try_fuse_moe_reduce_short_conv(cuda_ctx, cgraph, i, fuse_end)) {
                return n;
            }
        }
        if (int n = ggml_cuda_try_fuse_mul_mm(cuda_ctx, cgraph, i, fuse_end)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_mm_multi(cuda_ctx, cgraph, i, fuse_end)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_dspark_fold_gemv(cuda_ctx, cgraph, i, fuse_end)) {
            return n;
        }
        if (int n = ggml_cuda_try_fuse_dspark_rnn_step(cuda_ctx, cgraph, i, fuse_end)) {
            return n;
        }
        return 0;
    }
    const ggml_op scale_add_ops[] = { GGML_OP_MUL, GGML_OP_ADD };
    const int scale_add_output = i + 1;
    if (node->op == GGML_OP_MUL &&
            ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_BLACKWELL &&
            ggml_can_fuse_subgraph(cgraph, i, 2, scale_add_ops, &scale_add_output, 1)) {
        const ggml_tensor * x = node->src[0];
        const ggml_tensor * scale = node->src[1];
        ggml_tensor * add = cgraph->nodes[i + 1];
        const ggml_tensor * residual = add->src[1];
        if (add->src[0] == node && x->op == GGML_OP_MUL_MAT &&
                x->src[0]->type == GGML_TYPE_NVFP4 && x->ne[1] >= 128 &&
                x->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 &&
                node->type == GGML_TYPE_F32 && residual->type == GGML_TYPE_F32 &&
                add->type == GGML_TYPE_F32 && ggml_nelements(scale) == 1 &&
                ggml_are_same_shape(x, node) && ggml_are_same_shape(x, add) &&
                ggml_are_same_shape(residual, add) &&
                ggml_is_contiguous(x) && ggml_is_contiguous(scale) &&
                ggml_is_contiguous(node) && ggml_is_contiguous(residual) && ggml_is_contiguous(add) &&
                !ggml_cuda_tensors_overlap(add, scale) &&
                (!ggml_cuda_tensors_overlap(add, x) || add->data == x->data) &&
                (!ggml_cuda_tensors_overlap(add, residual) || add->data == residual->data)) {
            ggml_cuda_scale_add(*cuda_ctx, x, scale, residual, add);
            return 1;
        }
    }
    // Whole EXL3 MoE layer at decode: up, gate, swiglu, down, then the weighted expert reduction
    if (node->op == GGML_OP_MUL_MAT_ID && ggml_cuda_is_exl3(node->src[0]->type) && node->src[2]->ne[1] == 1) {
        // EXP: where a decode-shaped layer leaves the fused match
        static int said = 0;
        if (said < 6) {
            said++;
            ggml_cuda_moe_weighted_reduction_match m;
            const bool room = i + 4 < cgraph->n_nodes;
            const bool red = room && ggml_cuda_match_moe_weighted_reduction(cgraph, i + 4, m);
            GGML_LOG_WARN("EXP exl3 fuse probe %s room=%d conc=%d ops=%s,%s,%s,%s,%s red=%d experts=%d scale=%d nodes=%d\n",
                node->src[0]->name, int(room), int(cuda_ctx->stream_context().concurrent_events.empty()),
                room ? ggml_op_name(cgraph->nodes[i + 1]->op) : "-", room ? ggml_op_name(cgraph->nodes[i + 2]->op) : "-",
                room ? ggml_op_name(cgraph->nodes[i + 3]->op) : "-", room ? ggml_op_name(cgraph->nodes[i + 4]->op) : "-",
                i + 5 < cgraph->n_nodes ? ggml_op_name(cgraph->nodes[i + 5]->op) : "-", int(red),
                red ? int(m.experts == cgraph->nodes[i + 3]) : -1, red ? int(m.expert_scale != nullptr) : -1, red ? m.node_count : -1);
        }
    }
    if (node->op == GGML_OP_MUL_MAT_ID && ggml_cuda_is_exl3(node->src[0]->type) && i + 4 < cgraph->n_nodes &&
            cuda_ctx->stream_context().concurrent_events.empty()) {
        const ggml_tensor * glu  = cgraph->nodes[i + 2];
        const ggml_tensor * down = cgraph->nodes[i + 3];
        ggml_cuda_moe_weighted_reduction_match match;
        if (cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID && glu->op == GGML_OP_GLU && glu->src[1] != nullptr &&
                ggml_get_op_params_i32(glu, 1) == 0 &&
                (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU || ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP) &&
                ((glu->src[0] == node && glu->src[1] == cgraph->nodes[i + 1]) ||
                 (glu->src[1] == node && glu->src[0] == cgraph->nodes[i + 1])) &&
                down->op == GGML_OP_MUL_MAT_ID && down->src[1] == glu &&
                ggml_cuda_match_moe_weighted_reduction(cgraph, i + 4, match) &&
                match.experts == down && match.expert_scale == nullptr) {
            const int count = 4 + match.node_count;
            // the kernel treats a zero limit as plain SWIGLU, so a nonpositive clamp stays unfused
            const float limit = ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP ? ggml_get_op_params_f32(glu, 3) : 0.0f;
            const bool limit_ok = ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU || limit > 0.0f;
            // a following shared expert with the same swiglu, added to the expert sum, joins the launch:
            // gate and up MUL_MAT (either order), GLU, down MUL_MAT, ADD
            const ggml_tensor * sh_glu = nullptr, * sh_down = nullptr;
            ggml_tensor * sh_add = nullptr;
            if (i + count + 4 < cgraph->n_nodes) {
                const ggml_tensor * m0 = cgraph->nodes[i + count], * m1 = cgraph->nodes[i + count + 1];
                sh_glu  = cgraph->nodes[i + count + 2];
                sh_down = cgraph->nodes[i + count + 3];
                sh_add  = cgraph->nodes[i + count + 4];
                const bool ok = m0->op == GGML_OP_MUL_MAT && m1->op == GGML_OP_MUL_MAT &&
                    sh_glu->op == GGML_OP_GLU && ggml_get_glu_op(sh_glu) == ggml_get_glu_op(glu) &&
                    ggml_get_op_params_i32(sh_glu, 1) == 0 && (limit == 0.0f || ggml_get_op_params_f32(sh_glu, 3) == limit) &&
                    ((sh_glu->src[0] == m0 && sh_glu->src[1] == m1) || (sh_glu->src[0] == m1 && sh_glu->src[1] == m0)) &&
                    sh_down->op == GGML_OP_MUL_MAT && sh_down->src[1] == sh_glu &&
                    sh_add->op == GGML_OP_ADD && ggml_are_same_shape(sh_add, match.dst) &&
                    ((sh_add->src[0] == match.dst && sh_add->src[1] == sh_down) ||
                     (sh_add->src[0] == sh_down && sh_add->src[1] == match.dst));
                if (!ok) {
                    sh_add = nullptr;
                }
            }
            // the routed experts plus the n_sh shared expert nodes in one launch
            const auto try_fuse = [&](int n_sh) {
                const int n = count + n_sh;
                const int out_idx = i + n - 1;
                ggml_op ops[32];
                if (n >= 32) {
                    return false;
                }
                for (int j = 0; j < n; ++j) {
                    ops[j] = cgraph->nodes[i + j]->op;
                }
                {
                    static int said = 0;
                    if (node->src[2]->ne[1] == 1 && said < 6) {
                        said++;
                        GGML_LOG_WARN("EXP exl3 fuse try n_sh=%d n=%d can=%d\n", n_sh, n, int(ggml_can_fuse_subgraph(cgraph, i, n, ops, &out_idx, 1)));
                    }
                }
                return ggml_can_fuse_subgraph(cgraph, i, n, ops, &out_idx, 1) &&
                    ggml_cuda_exl3_moe_fused(*cuda_ctx, glu->src[1], glu->src[0], down, limit, match.weights,
                        n_sh ? sh_glu->src[1] : nullptr, n_sh ? sh_glu->src[0] : nullptr, n_sh ? sh_down : nullptr,
                        n_sh ? sh_add : match.dst, !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out_idx, 1));
            };
            if (limit_ok) {
                if (sh_add && try_fuse(5)) {
                    return count + 5 - 1;
                }
                if (try_fuse(0)) {
                    return count - 1;
                }
            }
        }
    }

    // EXP moe-cpu-share for unfused routed EXL3 layers: up, gate, GLU and down, then (past any
    // hoisted shared-expert nodes) the weighted reduction that merges the host's rows
    if (node->op == GGML_OP_MUL_MAT_ID && ggml_cuda_is_exl3(node->src[0]->type) && i + 4 < cgraph->n_nodes &&
            node->src[2]->ne[1] <= 8 && cuda_ctx->stream_context().concurrent_events.empty()) {
        const ggml_tensor * glu  = cgraph->nodes[i + 2];
        const ggml_tensor * down = cgraph->nodes[i + 3];
        if (cgraph->nodes[i + 1]->op == GGML_OP_MUL_MAT_ID && glu->op == GGML_OP_GLU && glu->src[1] != nullptr &&
                ggml_get_op_params_i32(glu, 1) == 0 &&
                (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU || ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP) &&
                ((glu->src[0] == node && glu->src[1] == cgraph->nodes[i + 1]) ||
                 (glu->src[1] == node && glu->src[0] == cgraph->nodes[i + 1])) &&
                down->op == GGML_OP_MUL_MAT_ID && down->src[1] == glu &&
                (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU || ggml_get_op_params_f32(glu, 3) > 0.0f)) {
            const float limit = ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_CLAMP ? ggml_get_op_params_f32(glu, 3) : 0.0f;
            for (int j = i + 4; j < std::min(cgraph->n_nodes, i + 80); ++j) {
                ggml_cuda_moe_weighted_reduction_match match;
                if (ggml_cuda_match_moe_weighted_reduction(cgraph, j, match)) {
                    if (match.experts == down && match.expert_scale == nullptr) {
                        // swiglu: silu(src0) * src1, so src0 is the gate
                        ggml_moe_cpu_share_exl3_arm(glu->src[1], glu->src[0], down, limit);
                    }
                    break;
                }
            }
        }
    }

    // EXL3 projections retain independent input signs even when sharing a launch.
    if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) &&
            node->src[0] != nullptr && ggml_cuda_is_exl3(node->src[0]->type)) {
        if (node->op == GGML_OP_MUL_MAT_ID) {
            return ggml_cuda_try_fuse_moe_reduce_short_conv(cuda_ctx, cgraph, i, fuse_end);
        }
        return ggml_cuda_try_fuse_exl3_bundle(cuda_ctx, cgraph, i, fuse_end);
    }
#if !defined(GGML_USE_HIP)
    // No matcher below may read a private Marlin layout as canonical blocks;
    // only the gate/up/GLU and residual + RMS-norm matchers, which dispatch
    // to the Marlin executors, may see a repacked weight.
    if (node->op == GGML_OP_MUL_MAT && node->src[0] != nullptr &&
            ggml_cuda_marlin_owner_is_repacked(node->src[0])) {
        static const ggml_op residual_ops[4] = { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        static const ggml_op reshaped_ops[5] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int residual_out[] = { i + 1, i + 3 };
        const int reshaped_out[] = { i + 2, i + 4 };
        const bool marlin_fusion =
            (i + 2 < cgraph->n_nodes &&
             ggml_cuda_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {})) ||
            ggml_can_fuse_subgraph(cgraph, i, 4, residual_ops, residual_out, 2) ||
            ggml_can_fuse_subgraph(cgraph, i, 5, reshaped_ops, reshaped_out, 2);
        if (!marlin_fusion) {
            return 0;
        }
    }

#endif
    // Input-quantized projections carry their activation contract in src[3].
    // The ordinary MUL_MAT executor implements it; legacy graph fusions do
    // not. Keep these nodes on that path until an individual fusion consumes
    // the scale/marker explicitly.
    if (node->op == GGML_OP_MUL_MAT && node->src[3] != nullptr) {
        if (ggml_cuda_can_prepare_dynamic_fp8_mmv(*cuda_ctx, node)) {
            // One-token, one-sequence DConv4. The state-slot VIEW remains an
            // output binding; the two actual writers are CPY and SiLU.
            const ggml_op conv_ops[] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_TRANSPOSE,
                GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY,
                GGML_OP_SSM_CONV, GGML_OP_UNARY };
            const int conv_outputs[] = { i + 5, i + 6, i + 8 };
            if (node->src[0]->ne[0] >= 2048 && node->src[0]->ne[0] % 128 == 0 &&
                    ggml_is_contiguous(node->src[0]) &&
                    ggml_can_fuse_subgraph(cgraph, i, 9, conv_ops, conv_outputs, 3)) {
                const ggml_tensor * reshape = cgraph->nodes[i + 1];
                const ggml_tensor * body = cgraph->nodes[i + 2];
                const ggml_tensor * concat = cgraph->nodes[i + 3];
                const ggml_tensor * tail = cgraph->nodes[i + 4];
                const ggml_tensor * state_view = cgraph->nodes[i + 5];
                ggml_tensor * state = cgraph->nodes[i + 6];
                const ggml_tensor * conv = cgraph->nodes[i + 7];
                ggml_tensor * out = cgraph->nodes[i + 8];
                const ggml_tensor * prefix = concat->src[0];
                const ggml_tensor * cw = conv->src[1];
                const ggml_tensor * scale = node->src[2];
                const int64_t rows = node->ne[0];
                if (reshape->src[0] == node && body->src[0] == reshape && concat->src[1] == body &&
                        ggml_get_op_params_i32(concat, 0) == 0 &&
                        prefix->type == GGML_TYPE_F32 && ggml_is_contiguous(prefix) &&
                        prefix->ne[0] == 3 && prefix->ne[1] == rows && prefix->ne[2] == 1 && prefix->ne[3] == 1 &&
                        body->ne[0] == 1 && body->ne[1] == rows && body->ne[2] == 1 && body->ne[3] == 1 &&
                        concat->type == GGML_TYPE_F32 && ggml_is_contiguous(concat) &&
                        concat->ne[0] == 4 && concat->ne[1] == rows && concat->ne[2] == 1 &&
                        tail->view_src == concat && tail->view_offs == sizeof(float) &&
                        ggml_are_same_shape(tail, prefix) && tail->nb[1] == concat->nb[1] &&
                        tail->nb[2] == concat->nb[2] && state->src[0] == tail && state->src[1] == state_view &&
                        state->type == GGML_TYPE_F32 && ggml_is_contiguous(state) &&
                        ggml_nelements(state) == 3 * rows &&
                        conv->src[0] == concat && cw->type == GGML_TYPE_F32 && ggml_is_contiguous(cw) &&
                        cw->ne[0] == 4 && cw->ne[1] == rows && ggml_nelements(cw) == 4 * rows &&
                        out->src[0] == conv && ggml_get_unary_op(out) == GGML_UNARY_OP_SILU &&
                        out->type == GGML_TYPE_F32 && ggml_is_contiguous(out) && ggml_nelements(out) == rows &&
                        scale && (scale->type == GGML_TYPE_F32 || scale->type == GGML_TYPE_BF16) &&
                        ggml_is_contiguous(scale) && ggml_nelements(scale) == rows) {
                    bool safe = !ggml_cuda_tensors_overlap(out, state) &&
                        !ggml_cuda_tensors_overlap(out, prefix) &&
                        (!ggml_cuda_tensors_overlap(state, prefix) || state->data == prefix->data);
                    const ggml_tensor * inputs[] = { node->src[0], node->src[1], node->src[2], node->src[3], cw };
                    for (const ggml_tensor * input : inputs) {
                        safe = safe && !ggml_cuda_tensors_overlap(out, input) &&
                            !ggml_cuda_tensors_overlap(state, input);
                    }
                    if (safe) {
                        ggml_cuda_mul_mat_vec_q_conv(*cuda_ctx, node, prefix, cw, state, out);
                        return 8;
                    }
                }
            }
            for (bool reshaped : { false, true }) {
                const ggml_op direct_ops[] = { GGML_OP_MUL_MAT, GGML_OP_ADD };
                const ggml_op reshape_ops[] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD };
                const int count = reshaped ? 3 : 2;
                const int output = i + count - 1;
                if (!ggml_can_fuse_subgraph(cgraph, i, count,
                        reshaped ? reshape_ops : direct_ops, &output, 1)) continue;
                ggml_tensor * projected = cgraph->nodes[output - 1];
                ggml_tensor * add = cgraph->nodes[output];
                const ggml_tensor * residual = add->src[0] == projected ? add->src[1] :
                    add->src[1] == projected ? add->src[0] : nullptr;
                const ggml_tensor * scale = node->src[2];
                if ((reshaped && projected->src[0] != node) || !residual || !scale ||
                        (scale->type != GGML_TYPE_F32 && scale->type != GGML_TYPE_BF16) ||
                        !ggml_is_contiguous(scale) || ggml_nelements(scale) != node->ne[0] ||
                        residual->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
                        !ggml_is_contiguous(residual) || !ggml_is_contiguous(add) ||
                        !ggml_are_same_shape(residual, add) || !ggml_are_same_shape(node, add)) continue;
                // In-place residual addition is row-local. All matrix/activation
                // inputs must remain disjoint from the output; elided intermediates
                // were already checked for outside observers by the graph matcher.
                bool safe = !ggml_cuda_tensors_overlap(add, residual) || add->data == residual->data;
                for (int s = 0; s < 4; ++s) {
                    if (node->src[s] && ggml_cuda_tensors_overlap(add, node->src[s])) safe = false;
                }
                if (!safe) continue;
                ggml_cuda_mm_fusion_args_host fusion{};
                fusion.x_scale = scale;
                fusion.residual = residual;
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, node->src[0], node->src[1], nullptr,
                    add, &fusion, 1.0f, false, node->src[3]);
                return count - 1;
            }
        }
        const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
        const int output = i + 2;
        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, &output, 1) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &output, 1)) {
            ggml_tensor * glu = cgraph->nodes[output];
            ggml_tensor * gate = glu->src[0]; ggml_tensor * up = glu->src[1];
            if (((gate == node && up == cgraph->nodes[i + 1]) || (up == node && gate == cgraph->nodes[i + 1])) &&
                    ggml_cuda_fp8_channel_pair(*cuda_ctx, gate, up, glu)) return 2;
        }
        return 0;
    }

    // Consume SwiGLU directly while packing dynamic FP8 activations. Unlike
    // legacy projection fusions, this executor honors both scale sources.
    if (node->op == GGML_OP_GLU && node->type == GGML_TYPE_F32 && node->ne[1] >= 384 &&
            i + 1 < cgraph->n_nodes) {
        ggml_tensor * mm = cgraph->nodes[i + 1];
        const ggml_op ops[] = { GGML_OP_GLU, GGML_OP_MUL_MAT };
        const int output = i + 1;
        if (mm->op == GGML_OP_MUL_MAT && mm->src[1] == node && mm->src[3] &&
                ggml_can_fuse_subgraph(cgraph, i, 2, ops, &output, 1) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, &output, 1) &&
                (ggml_cuda_mul_mat_fp8_channel_bf16(*cuda_ctx, mm, true) ||
                 ggml_cuda_mul_mat_fp8_channel_lt(*cuda_ctx, mm, true))) {
            return 1;
        }
    }

    // A Marlin-repacked weight (Q4-A32 or Q8-G128) is served only by its
    // executor: unfused through ggml_cuda_mul_mat, or by the gate/up/GLU and
    // residual + RMS-norm matchers below. Q4-A32 weights that are not repacked
    // (unsupported shapes, other devices) also stay on their ordinary graph so
    // the group-32 asymmetric contract is never reinterpreted by a fusion.
    if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) &&
            node->src[0] != nullptr && node->src[0]->type == GGML_TYPE_Q4_A32 &&
#if !defined(GGML_USE_HIP)
            !ggml_cuda_marlin_owner_is_repacked(node->src[0])) {
#else
            true) {
#endif
        return 0;
    }

#if !defined(GGML_USE_HIP)
    if (node->op == GGML_OP_MUL_MAT && node->src[1] != nullptr &&
            node->src[1]->ne[1] > MMVQ_MAX_BATCH_SIZE) {
        ggml_cuda_prepare_q8_activation_reuse(cuda_ctx, cgraph, i);
    }
#endif

    if (i + 1 < cgraph->n_nodes && node->op == GGML_OP_MUL_MAT &&
            node->src[1] != nullptr && node->src[1]->ne[1] > MMVQ_MAX_BATCH_SIZE) {
        ggml_tensor * pair = cgraph->nodes[i + 1];
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const int pair_outputs[] = { i, i + 1 };
        if (pair->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1] &&
                node->src[2] == nullptr && pair->src[2] == nullptr &&
                node->src[0]->type == GGML_TYPE_Q8_0_G128 &&
                pair->src[0]->type == node->src[0]->type &&
                !ggml_cuda_marlin_q8_g128_is_repacked(node->src[0]) &&
                !ggml_cuda_marlin_q8_g128_is_repacked(pair->src[0]) &&
                pair->src[1] == node->src[1] &&
                ggml_are_same_shape(pair->src[0], node->src[0]) &&
                ggml_are_same_stride(pair->src[0], node->src[0]) &&
                ggml_are_same_shape(pair, node) && ggml_are_same_stride(pair, node) &&
                ggml_cuda_should_use_mmq(node->src[0]->type, cc, node->src[1]->ne[1], /*n_experts=*/0) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, pair_outputs, 2)) {
            ggml_cuda_mul_mat_q_pair(
                *cuda_ctx, node->src[0], pair->src[0], node->src[1], nullptr, node, pair);
            return 1;
        }
    }

    // Qwen recurrent attention normalizes matching Q and K views side by side.
    // One grid preserves the ordinary per-row reduction while removing one
    // launch per recurrent layer.
    static const bool qwen35_pair_norm = std::getenv("GGML_CUDA_DISABLE_QWEN35_PAIR_NORM") == nullptr;
    const bool gdn_rms = node->op == GGML_OP_RMS_NORM;
    const int norm_nodes = gdn_rms ? 5 : 3;
    if (qwen35_pair_norm && i + norm_nodes <= cgraph->n_nodes &&
            (gdn_rms || node->op == GGML_OP_L2_NORM)) {
        const int q_idx = i + (gdn_rms ? 1 : 0);
        const int k_view_idx = i + (gdn_rms ? 2 : 1);
        const int k_idx = i + norm_nodes - 1;
        ggml_tensor * q_norm = cgraph->nodes[q_idx];
        ggml_tensor * k_view = cgraph->nodes[k_view_idx];
        ggml_tensor * k_norm = cgraph->nodes[k_idx];
        ggml_cuda_gdn_norm q_params, k_params;
        const ggml_tensor * q_view = ggml_cuda_gdn_norm_input(q_norm, q_params);
        const ggml_tensor * k_input = ggml_cuda_gdn_norm_input(k_norm, k_params);

        // RMS intermediates disappear only when the following SCALE is their sole use.
        bool chain_valid = true;
        if (gdn_rms) {
            ggml_tensor * k_rms = cgraph->nodes[i + 3];
            const int outputs[] = { q_idx, k_idx };
            chain_valid = q_norm->op == GGML_OP_SCALE && q_norm->src[0] == node &&
                k_rms->op == GGML_OP_RMS_NORM && k_rms->src[0] == k_view &&
                k_norm->op == GGML_OP_SCALE && k_norm->src[0] == k_rms &&
                ggml_node_get_use_count(cgraph, i) == 1 &&
                ggml_node_get_use_count(cgraph, i + 3) == 1 &&
                !(node->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                !(k_rms->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                (node->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                (k_rms->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                node->type == GGML_TYPE_F32 && k_rms->type == GGML_TYPE_F32 &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, norm_nodes, outputs, 2);
        }
        // Q and K are views of one shared convolution (Qwen) or reshapes of
        // separate ones (GLM KDA).
        const auto is_norm_input = [](const ggml_tensor * t) {
            return t && (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) && t->view_src;
        };
        const bool valid = chain_valid && is_norm_input(k_view) && k_input == k_view && is_norm_input(q_view) &&
            q_view->type == GGML_TYPE_F32 && k_view->type == GGML_TYPE_F32 &&
            q_norm->type == GGML_TYPE_F32 && k_norm->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(q_view, k_view) && ggml_are_same_shape(q_norm, k_norm) &&
            q_view->ne[0] > 0 && q_view->ne[0] < 1024 &&
            q_view->nb[0] == sizeof(float) && k_view->nb[0] == sizeof(float) &&
            q_view->nb[1] == k_view->nb[1] && q_view->nb[2] == k_view->nb[2] &&
            q_view->nb[3] == k_view->nb[3] && ggml_is_contiguous(q_norm) &&
            ggml_is_contiguous(k_norm) && q_params.eps == k_params.eps && q_params.rms == k_params.rms &&
            q_params.post_scale == k_params.post_scale && q_params.sum_eps == k_params.sum_eps &&
            !(q_norm->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            !(k_norm->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            ggml_node_get_use_count(cgraph, k_view_idx) == 1 &&
            (q_norm->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            (k_view->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            (k_norm->flags & GGML_TENSOR_FLAG_COMPUTE);
        if (valid) {
            if (ggml_node_get_use_count(cgraph, q_idx) == 1 &&
                    ggml_node_get_use_count(cgraph, k_idx) == 1) {
                for (int j = i + norm_nodes; j < cgraph->n_nodes; ++j) {
                    ggml_tensor * gdn = cgraph->nodes[j];
                    if (gdn->op != GGML_OP_GATED_DELTA_NET ||
                            gdn->src[0] != q_norm || gdn->src[1] != k_norm) {
                        continue;
                    }
                    const ggml_tensor * v = gdn->src[2];
                    const bool same_conv = v && v->op == GGML_OP_VIEW &&
                        k_view->view_src == q_view->view_src && v->view_src == q_view->view_src;
                    // V keeping a shared convolution allocation alive prevents allocator recycling,
                    // not an explicit intervening write to Q/K or normalized Q/K. Always verify no
                    // intervening node writes to a byte range overlapping either raw input or
                    // normalized output span, or independently reads the deferred normalized output.
                    bool live = (same_conv || k_view->view_src != q_view->view_src) &&
#if !defined(GGML_USE_HIP)
                        !cuda_ctx->has_concurrent_events &&
#endif
                        !ggml_cuda_tensors_overlap(q_norm, k_norm);
                    for (int m = i + norm_nodes; live && m <= j; ++m) {
                        const ggml_tensor * t = cgraph->nodes[m];
                        if (ggml_cuda_is_view_or_noop(t)) {
                            continue;
                        }
                        if (m < j && (t->op == GGML_OP_OPT_STEP_ADAMW || t->op == GGML_OP_OPT_STEP_SGD ||
                                t->op == GGML_OP_CUSTOM)) {
                            live = false;
                            break;
                        }
                        auto writes_target = [&](const ggml_tensor * target) {
                            return ggml_cuda_tensors_overlap(t, target) ||
                                (t->op == GGML_OP_CPY && t->src[1] != nullptr &&
                                 ggml_cuda_tensors_overlap(t->src[1], target)) ||
                                (t->op == GGML_OP_SET_ROWS && t->src[2] != nullptr &&
                                 ggml_cuda_tensors_overlap(t->src[2], target));
                        };
                        if (writes_target(q_view) || writes_target(k_view) ||
                                (m < j && (writes_target(q_norm) || writes_target(k_norm)))) {
                            live = false;
                            break;
                        }
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            const ggml_tensor * src = t->src[s];
                            if (src == nullptr) {
                                continue;
                            }
                            if (m == j && s < 2) {
                                continue;
                            }
                            if ((t->op == GGML_OP_CPY && s == 1) || (t->op == GGML_OP_SET_ROWS && s == 2)) {
                                continue;
                            }
                            if (ggml_cuda_tensors_overlap(src, q_norm) || ggml_cuda_tensors_overlap(src, k_norm)) {
                                live = false;
                                break;
                            }
                        }
                    }
                    const bool supported = live &&
                        ggml_cuda_gdn_fla_prefill_prefix_len(
                            ggml_cuda_info().devices[cuda_ctx->device].cc,
                            gdn->src[3]->ne[0] == v->ne[0],
                            ggml_get_op_params_i32(gdn, 0),
                            v->ne[0], v->ne[1], q_norm->ne[1], v->ne[2], v->ne[3]) > 0;
#if !defined(GGML_USE_HIP)
                    // V keeps the shared convolution alive until deferred normalization.
                    // In a long recurrent batch each value column otherwise
                    // repeats the same Q/K norm at every token. Normalize once
                    // in the paired kernel; retain launch fusion for decode.
                    const bool standard = live && gdn->src[3] &&
                        (gdn->src[3]->ne[0] == 1 || gdn->src[3]->ne[0] == v->ne[0]) && v->ne[2] <= 16;
#else
                    const bool standard = false;
#endif
#if !defined(GGML_USE_HIP)
                    if (supported || standard) {
                        cuda_ctx->gdn_deferred_l2.insert(q_norm->data);
                        cuda_ctx->gdn_deferred_l2.insert(k_norm->data);
                        return norm_nodes - 1;
                    }
#endif
                    break;
                }
            }
            ggml_cuda_op_l2_norm_pair(*cuda_ctx, q_norm, k_norm);
            return norm_nodes - 1;
        }
    }

    // Qwen3.5-family recurrent decode computes two small projections from
    // the same activation, then immediately applies their gate epilogues.
    // Pairing the projections and eliding four launch-sized epilogues is
    // worthwhile for BF16 batch one and measured SM86 F16 verify batches.
    // Keep the structural and layout checks strict
    // so all other graphs retain the ordinary implementation.
    static const bool qwen35_gates = std::getenv("GGML_CUDA_DISABLE_QWEN35_GATES") == nullptr;
    if (qwen35_gates && i + 8 < cgraph->n_nodes) {
        constexpr ggml_op ops[] = {
            GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_UNARY,
            GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE,
            GGML_OP_UNARY,
        };
        const int out_nodes[] = { i + 5, i + 8 };
        if (ggml_can_fuse_subgraph(cgraph, i, 9, ops, out_nodes, 2)) {
            ggml_tensor * alpha_mm = cgraph->nodes[i + 0];
            ggml_tensor * alpha_reshape = cgraph->nodes[i + 1];
            ggml_tensor * alpha_add = cgraph->nodes[i + 2];
            ggml_tensor * alpha_softplus = cgraph->nodes[i + 3];
            ggml_tensor * gate_mul = cgraph->nodes[i + 4];
            ggml_tensor * gate = cgraph->nodes[i + 5];
            ggml_tensor * beta_mm = cgraph->nodes[i + 6];
            ggml_tensor * beta_reshape = cgraph->nodes[i + 7];
            ggml_tensor * beta = cgraph->nodes[i + 8];

            const ggml_tensor * dt = alpha_add->src[0] == alpha_reshape ? alpha_add->src[1] :
                                     alpha_add->src[1] == alpha_reshape ? alpha_add->src[0] : nullptr;
            const ggml_tensor * a = gate_mul->src[0] == alpha_softplus ? gate_mul->src[1] :
                                    gate_mul->src[1] == alpha_softplus ? gate_mul->src[0] : nullptr;
            const ggml_tensor * input = alpha_mm->src[1];

            const bool edges_ok = alpha_reshape->src[0] == alpha_mm &&
                dt && a && input &&
                !ggml_cuda_tensor_produced_in_range(cgraph, i, 9, dt) &&
                !ggml_cuda_tensor_produced_in_range(cgraph, i, 9, a) &&
                !ggml_cuda_tensor_produced_in_range(cgraph, i, 9, beta_mm->src[0]) &&
                alpha_softplus->src[0] == alpha_add &&
                ggml_get_unary_op(alpha_softplus) == GGML_UNARY_OP_SOFTPLUS &&
                gate->src[0] == gate_mul && beta_reshape->src[0] == beta_mm &&
                beta->src[0] == beta_reshape &&
                ggml_get_unary_op(beta) == GGML_UNARY_OP_SIGMOID &&
                beta_mm->src[1] == input;
            const bool layout_ok = edges_ok &&
                (alpha_mm->src[0]->type == GGML_TYPE_BF16 ||
                    // Above eight rows the ordinary F16 route changes its
                    // accumulation, so only fuse the matching half2 reduction.
                    (alpha_mm->src[0]->type == GGML_TYPE_F16 && input->ne[1] <= 8 &&
                     alpha_mm->src[0]->ne[0] == 5120 &&
                     ggml_cuda_info().devices[cuda_ctx->device].cc == 860 &&
                     ggml_get_op_params_i32(alpha_mm, 0) == GGML_PREC_DEFAULT &&
                     ggml_get_op_params_i32(beta_mm, 0) == GGML_PREC_DEFAULT)) &&
                beta_mm->src[0]->type == alpha_mm->src[0]->type && input->type == GGML_TYPE_F32 &&
                dt->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 &&
                alpha_mm->type == GGML_TYPE_F32 && beta_mm->type == GGML_TYPE_F32 &&
                gate->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(alpha_mm->src[0]) && ggml_is_contiguous(beta_mm->src[0]) &&
                ggml_is_contiguous(input) && ggml_is_contiguous(dt) && ggml_is_contiguous(a) &&
                ggml_is_contiguous(gate) && ggml_is_contiguous(beta) &&
                input->ne[1] >= 1 && alpha_mm->src[0]->ne[0] % 2 == 0 &&
                alpha_mm->src[0]->ne[0] == beta_mm->src[0]->ne[0] &&
                alpha_mm->src[0]->ne[1] == beta_mm->src[0]->ne[1] &&
                ggml_nelements(alpha_mm) == alpha_mm->src[0]->ne[1] * input->ne[1] &&
                ggml_nelements(beta_mm) == alpha_mm->src[0]->ne[1] * input->ne[1] &&
                ggml_nelements(gate) == ggml_nelements(alpha_mm) &&
                ggml_nelements(beta) == ggml_nelements(alpha_mm) &&
                dt->ne[0] == alpha_mm->src[0]->ne[1] && ggml_nelements(dt) == alpha_mm->src[0]->ne[1] &&
                a->ne[0]  == alpha_mm->src[0]->ne[1] && ggml_nelements(a)  == alpha_mm->src[0]->ne[1];
            if (layout_ok) {
                if ((input->ne[1] == 1 || alpha_mm->src[0]->type == GGML_TYPE_F16) &&
                        !cuda_ctx->is_retained_bf16_activation(input) &&
                        (alpha_mm->src[0]->type == GGML_TYPE_F16 ||
                            (ggml_cuda_bf16_t1_standalone_uses_mmvf(*cuda_ctx, alpha_mm->src[0], input, alpha_mm) &&
                             ggml_cuda_bf16_t1_standalone_uses_mmvf(*cuda_ctx, beta_mm->src[0], input, beta_mm))) &&
                        ((uintptr_t) input->data % 8) == 0 &&
                        ((uintptr_t) alpha_mm->src[0]->data % 4) == 0 &&
                        ((uintptr_t) beta_mm->src[0]->data % 4) == 0) {
                    if (ggml_cuda_tensors_overlap(gate, beta)) {
                        return 0;
                    }
                    const bool gate_direct = ggml_cuda_gdn_output_is_disjoint(
                        gate, alpha_mm->src[0], beta_mm->src[0], input, dt, a);
                    const bool beta_direct = ggml_cuda_gdn_output_is_disjoint(
                        beta, alpha_mm->src[0], beta_mm->src[0], input, dt, a);
                    // The unfused schedule may reuse the input for a gate result.
                    // Stage only overlapping outputs until every fused block has
                    // finished reading, then copy back on the same stream.
                    ggml_cuda_pool_alloc<float> gate_scratch(cuda_ctx->pool());
                    ggml_cuda_pool_alloc<float> beta_scratch(cuda_ctx->pool());
                    ggml_tensor gate_tmp = *gate;
                    ggml_tensor beta_tmp = *beta;
                    if (!gate_direct) {
                        gate_tmp.data = gate_scratch.alloc(ggml_nelements(gate));
                    }
                    if (!beta_direct) {
                        beta_tmp.data = beta_scratch.alloc(ggml_nelements(beta));
                    }
                    if (alpha_mm->src[0]->type == GGML_TYPE_F16) {
                        ggml_cuda_op_qwen35_recurrent_gates_f16(
                            *cuda_ctx, alpha_mm->src[0], beta_mm->src[0], input, dt, a, &gate_tmp, &beta_tmp);
                    } else {
                        ggml_cuda_op_qwen35_recurrent_gates(
                            *cuda_ctx, alpha_mm->src[0], beta_mm->src[0], input, dt, a, &gate_tmp, &beta_tmp);
                    }
                    if (!gate_direct) {
                        CUDA_CHECK(cudaMemcpyAsync(gate->data, gate_tmp.data, ggml_nbytes(gate),
                            cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
                    }
                    if (!beta_direct) {
                        CUDA_CHECK(cudaMemcpyAsync(beta->data, beta_tmp.data, ggml_nbytes(beta),
                            cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
                    }
                } else if (input->ne[1] > 16 &&
                        !ggml_cuda_tensors_overlap(gate, beta) &&
                        ggml_cuda_gdn_output_is_disjoint(gate, alpha_mm->src[0], beta_mm->src[0], input, dt, a) &&
                        ggml_cuda_gdn_output_is_disjoint(beta, alpha_mm->src[0], beta_mm->src[0], input, dt, a)) {
                    // The ordinary graph consumes alpha before producing beta,
                    // so its planner may alias their temporary destinations.
                    // This fused schedule needs both values at once.
                    const size_t n_values = ggml_nelements(alpha_mm);
                    ggml_cuda_pool_alloc<float> alpha_scratch(cuda_ctx->pool(), n_values);
                    ggml_cuda_pool_alloc<float> beta_scratch(cuda_ctx->pool(), n_values);
                    ggml_tensor alpha_tmp = *alpha_mm;
                    ggml_tensor beta_tmp  = *beta_mm;
                    alpha_tmp.data = alpha_scratch.get();
                    beta_tmp.data  = beta_scratch.get();
                    ggml_cuda_mul_mat_cublas(*cuda_ctx, alpha_mm->src[0], input, &alpha_tmp);
                    ggml_cuda_mul_mat_cublas(*cuda_ctx, beta_mm->src[0], input, &beta_tmp);
                    ggml_cuda_op_qwen35_recurrent_gate_epilogue(
                        *cuda_ctx, &alpha_tmp, &beta_tmp, dt, a, gate, beta);
                } else {
                    return 0;
                }
                return 8;
            }
        }
    }

    // Qwen4 merged ssm_beta_alpha_cat recurrent gates for T == 1:
    // MUL_MAT(ba) -> VIEW(alpha) -> ADD(dt) -> SOFTPLUS -> MUL(a) -> RESHAPE(gate), VIEW(beta) -> SIGMOID(beta)
    if (qwen35_gates && i + 7 < cgraph->n_nodes && node->op == GGML_OP_MUL_MAT && node->src[3] == nullptr) {
        constexpr ggml_op ops[] = {
            GGML_OP_MUL_MAT, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_UNARY,
            GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_UNARY,
        };
        const int out_nodes[] = { i + 5, i + 7 };
        if (ggml_can_fuse_subgraph(cgraph, i, 8, ops, out_nodes, 2)) {
            ggml_tensor * ba_mm          = cgraph->nodes[i + 0];
            ggml_tensor * alpha_view     = cgraph->nodes[i + 1];
            ggml_tensor * alpha_add      = cgraph->nodes[i + 2];
            ggml_tensor * alpha_softplus = cgraph->nodes[i + 3];
            ggml_tensor * gate_mul       = cgraph->nodes[i + 4];
            ggml_tensor * gate           = cgraph->nodes[i + 5];
            ggml_tensor * beta_view      = cgraph->nodes[i + 6];
            ggml_tensor * beta           = cgraph->nodes[i + 7];

            const ggml_tensor * dt = alpha_add->src[0] == alpha_view ? alpha_add->src[1] :
                                     alpha_add->src[1] == alpha_view ? alpha_add->src[0] : nullptr;
            const ggml_tensor * a  = gate_mul->src[0] == alpha_softplus ? gate_mul->src[1] :
                                     gate_mul->src[1] == alpha_softplus ? gate_mul->src[0] : nullptr;
            const ggml_tensor * w     = ba_mm->src[0];
            const ggml_tensor * input = ba_mm->src[1];
            const int64_t       H     = w ? w->ne[1] / 2 : 0;

            const bool edges_ok = w && input && dt && a &&
                !ggml_cuda_tensor_produced_in_range(cgraph, i, 8, dt) &&
                !ggml_cuda_tensor_produced_in_range(cgraph, i, 8, a) &&
                alpha_view->src[0] == ba_mm && beta_view->src[0] == ba_mm &&
                alpha_softplus->src[0] == alpha_add &&
                ggml_get_unary_op(alpha_softplus) == GGML_UNARY_OP_SOFTPLUS &&
                gate->src[0] == gate_mul && beta->src[0] == beta_view &&
                ggml_get_unary_op(beta) == GGML_UNARY_OP_SIGMOID;
            const bool layout_ok = edges_ok &&
                !cuda_ctx->is_retained_bf16_activation(input) &&
                ggml_cuda_bf16_t1_standalone_uses_mmvf(*cuda_ctx, w, input, ba_mm) &&
                w->type == GGML_TYPE_BF16 && (w->ne[1] & 1) == 0 && H > 0 && (w->ne[0] & 1) == 0 &&
                w->ne[2] == 1 && w->ne[3] == 1 &&
                input->type == GGML_TYPE_F32 && input->ne[1] == 1 && input->ne[2] == 1 && input->ne[3] == 1 &&
                dt->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 &&
                ba_mm->type == GGML_TYPE_F32 && alpha_view->type == GGML_TYPE_F32 && beta_view->type == GGML_TYPE_F32 &&
                gate->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(w) && ggml_is_contiguous(input) &&
                ggml_is_contiguous(dt) && ggml_is_contiguous(a) &&
                ggml_is_contiguous(alpha_view) && ggml_is_contiguous(beta_view) &&
                ggml_is_contiguous(gate) && ggml_is_contiguous(beta) &&
                ((uintptr_t) input->data % 8) == 0 && ((uintptr_t) w->data % 4) == 0 && (w->nb[1] % 4) == 0 &&
                beta_view->view_offs == 0 && alpha_view->view_offs == (size_t) H * sizeof(float) &&
                ggml_nelements(beta_view) == H && ggml_nelements(alpha_view) == H &&
                ggml_nelements(gate) == H && ggml_nelements(beta) == H &&
                ggml_nelements(dt) == H && ggml_nelements(a) == H;
            if (layout_ok) {
                if (ggml_cuda_tensors_overlap(gate, beta)) {
                    return 0;
                }
                const bool gate_direct = ggml_cuda_gdn_output_is_disjoint(gate, w, w, input, dt, a);
                const bool beta_direct = ggml_cuda_gdn_output_is_disjoint(beta, w, w, input, dt, a);
                ggml_tensor beta_w  = *w;
                beta_w.ne[1]        = H;
                beta_w.nb[2]        = beta_w.nb[1] * H;
                beta_w.nb[3]        = beta_w.nb[2];
                ggml_tensor alpha_w = beta_w;
                alpha_w.data        = (char *) w->data + (size_t) H * w->nb[1];

                ggml_cuda_pool_alloc<float> gate_scratch(cuda_ctx->pool());
                ggml_cuda_pool_alloc<float> beta_scratch(cuda_ctx->pool());
                ggml_tensor gate_tmp = *gate;
                ggml_tensor beta_tmp = *beta;
                if (!gate_direct) {
                    gate_tmp.data = gate_scratch.alloc(ggml_nelements(gate));
                }
                if (!beta_direct) {
                    beta_tmp.data = beta_scratch.alloc(ggml_nelements(beta));
                }
                ggml_cuda_op_qwen35_recurrent_gates(
                    *cuda_ctx, &alpha_w, &beta_w, input, dt, a, &gate_tmp, &beta_tmp);
                if (!gate_direct) {
                    CUDA_CHECK(cudaMemcpyAsync(gate->data, gate_tmp.data, ggml_nbytes(gate),
                        cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
                }
                if (!beta_direct) {
                    CUDA_CHECK(cudaMemcpyAsync(beta->data, beta_tmp.data, ggml_nbytes(beta),
                        cudaMemcpyDeviceToDevice, cuda_ctx->stream()));
                }
                ggml_cuda_q8_cache_invalidate_range(*cuda_ctx, gate->data, ggml_cuda_tensor_span_bytes(gate));
                ggml_cuda_q8_cache_invalidate_range(*cuda_ctx, beta->data, ggml_cuda_tensor_span_bytes(beta));
                return 7;
            }
        }
    }

    // Coalesce independent state-window copies. VIEW nodes carry metadata only;
    // every read/write range must remain disjoint from the other copies.
    if (node->op == GGML_OP_CPY && ggml_cuda_info().devices[cuda_ctx->device].cc == 860) {
        const ggml_tensor * sources[16];
        ggml_tensor * destinations[16];
        int count = 0, last = i;
        for (int j = i; j < cgraph->n_nodes && count < 16; ++j) {
            ggml_tensor * candidate = cgraph->nodes[j];
            if (candidate->op == GGML_OP_VIEW) continue;
            if (candidate->op != GGML_OP_CPY || candidate->type != GGML_TYPE_F32 ||
                    (candidate->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                    candidate->src[0]->type != GGML_TYPE_F32 ||
                    // External DFlash views may carry device data without a
                    // buffer object. Leave those on the ordinary copy path.
                    candidate->buffer == nullptr || candidate->src[0]->buffer == nullptr ||
                    ggml_nelements(candidate) != ggml_nelements(candidate->src[0]) ||
                    ggml_cuda_tensors_overlap(candidate, candidate->src[0])) break;
            bool independent = true;
            for (int c = 0; independent && c < count; ++c) {
                independent = !ggml_cuda_tensors_overlap(candidate, destinations[c]) &&
                    !ggml_cuda_tensors_overlap(candidate, sources[c]) &&
                    !ggml_cuda_tensors_overlap(candidate->src[0], destinations[c]);
            }
            if (!independent) break;
            sources[count] = candidate->src[0];
            destinations[count++] = candidate;
            last = j;
        }
        if (count > 1) {
            ggml_cuda_cpy_batch(*cuda_ctx, sources, destinations, count);
            return last - i;
        }
    }

    // Recurrent conv state at decode width: CONCAT(saved prefix, transposed
    // projection) is followed by a VIEW of its last columns copied back into
    // the state buffer. One kernel writes both the concatenation and the state
    // slot from the two sources; SSM_CONV then reads the concatenation.
    if (node->op == GGML_OP_CONCAT && ggml_get_op_params_i32(node, 0) == 0 &&
            node->type == GGML_TYPE_F32 && i + 2 < cgraph->n_nodes) {
        const ggml_tensor * prefix = node->src[0];
        const ggml_tensor * body   = node->src[1];
        ggml_tensor * view = cgraph->nodes[i + 1];
        // The state-slot VIEW may sit between the tail VIEW and the CPY.
        const int cpy_index = cgraph->nodes[i + 2]->op == GGML_OP_VIEW && i + 3 < cgraph->n_nodes ? i + 3 : i + 2;
        ggml_tensor * cpy  = cgraph->nodes[cpy_index];
        const int64_t n_prefix = prefix->ne[0];
        const int64_t n_t      = body->ne[0];
        if (cpy_index < fuse_end && (cpy->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                prefix->type == GGML_TYPE_F32 && body->type == GGML_TYPE_F32 &&
                n_prefix <= 16 && node->ne[2] <= 65535 && (n_t <= 8 || n_t <= 65535LL * 32) &&
                prefix->ne[1] == body->ne[1] && prefix->ne[2] == body->ne[2] &&
                prefix->ne[3] == 1 && body->ne[3] == 1 && node->ne[0] == n_prefix + n_t &&
                ggml_is_contiguous(prefix) && ggml_is_contiguous(node) &&
                body->nb[0] % sizeof(float) == 0 && body->nb[0] >= size_t(body->ne[1]) * sizeof(float) &&
                body->nb[1] == sizeof(float) &&
                view->op == GGML_OP_VIEW && view->view_src == node &&
                view->ne[0] == n_prefix && view->ne[1] == node->ne[1] && view->ne[2] == node->ne[2] &&
                view->view_offs == size_t(n_t) * sizeof(float) &&
                view->nb[1] == node->nb[1] && view->nb[2] == node->nb[2] &&
                cpy->op == GGML_OP_CPY && cpy->src[0] == view && cpy->type == GGML_TYPE_F32 &&
                cpy->ne[0] == n_prefix * node->ne[1] && cpy->ne[1] == node->ne[2] &&
                ggml_nelements(cpy) == ggml_nelements(view) && cpy->nb[0] == sizeof(float) &&
                !ggml_cuda_tensors_overlap(node, prefix) && !ggml_cuda_tensors_overlap(node, body) &&
                !ggml_cuda_tensors_overlap(cpy, body) &&
                // In steady-state decode the saved prefix is read from the very
                // slot it is written back to; each thread owns one channel row.
                (!ggml_cuda_tensors_overlap(cpy, prefix) ||
                 (cpy->data == prefix->data && cpy->nb[1] == prefix->nb[2]))) {
            // At decode width the same kernel can also evaluate the following
            // SSM_CONV + SiLU from its register window, provided the SiLU
            // output does not alias the two sources (the allocator may reuse
            // them) — a thread only owns its own channel row.
            const ggml_tensor * conv_weight = nullptr;
            ggml_tensor * silu = nullptr;
            ggml_tensor * conv = nullptr;
            int conv_idx = -1;
            // Wide DConv4 can avoid materializing CONCAT entirely when the
            // state copy and convolution are its only observers.
            const bool prefill_conv = n_t > 32 && n_t <= 65535LL * 32 && node->ne[2] <= 65535 && n_prefix == 3 &&
                ggml_node_get_use_count(cgraph, i) == 2 && ggml_node_get_use_count(cgraph, i + 1) == 1 &&
                !(node->flags & GGML_TENSOR_FLAG_OUTPUT) && !(view->flags & GGML_TENSOR_FLAG_OUTPUT);
            if (n_t <= 8 || prefill_conv) {
                for (int j = cpy_index + 1; j < fuse_end; ++j) {
                    ggml_tensor * cand = cgraph->nodes[j];
                    if (cand->op != GGML_OP_SSM_CONV || cand->src[0] != node) {
                        continue;
                    }
                    ggml_tensor * next = j + 1 < fuse_end ? cgraph->nodes[j + 1] : nullptr;
                    // One-token in-place SiLU owns the same channel element it
                    // loaded into its register window. No intervening operation
                    // may still observe the original projected value.
                    const bool inplace_body = next && n_t == 1 && body->ne[2] == 1 &&
                        j == cpy_index + 1 && next->data == body->data &&
                        !ggml_cuda_tensors_overlap(next, cand->src[1]);
                    // When the allocator reuses body's dead buffer for the SiLU output at prefill width,
                    // prefill DConv4 can save only the 3-token tile halos into the otherwise unused
                    // CONCAT buffer (`node->data`) and evaluate the convolution + SiLU in place.
                    const bool inplace_prefill_body = prefill_conv && next != nullptr &&
                        next->data == body->data && !(body->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        body->nb[0] == size_t(node->ne[1]) * sizeof(float) &&
                        (node->ne[2] == 1 || body->nb[2] == next->nb[2]) &&
                        !ggml_cuda_tensors_overlap(node, next) &&
                        !ggml_cuda_tensors_overlap(node, cpy) &&
                        !ggml_cuda_tensors_overlap(node, cand->src[1]);
                    if (next != nullptr && (cand->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                            (next->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                            next->op == GGML_OP_UNARY && next->src[0] == cand &&
                            ggml_get_unary_op(next) == GGML_UNARY_OP_SILU &&
                            ggml_node_get_use_count(cgraph, j) == 1 &&
                            !(cand->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            cand->src[1]->type == GGML_TYPE_F32 && cand->src[1]->ne[0] == n_prefix + 1 &&
                            cand->src[1]->ne[1] == node->ne[1] && cand->src[1]->nb[0] == sizeof(float) &&
                            next->type == GGML_TYPE_F32 && ggml_is_contiguous(next) &&
                            next->ne[0] == node->ne[1] && next->ne[1] == n_t && next->ne[2] == node->ne[2] &&
                            !ggml_cuda_tensors_overlap(next, prefix) &&
                            (!ggml_cuda_tensors_overlap(next, body) || inplace_body || inplace_prefill_body) &&
                            ((prefill_conv && !inplace_prefill_body) || !ggml_cuda_tensors_overlap(next, node)) &&
                            !ggml_cuda_tensors_overlap(next, cpy) &&
                            (!prefill_conv || (ggml_is_contiguous(cand->src[1]) &&
                                cand->src[1]->op == GGML_OP_NONE))) {
                        // The SiLU write moves before any intervening nodes (state
                        // gathers, or whole sibling convs when a model builds several
                        // in one pass). It must not overwrite their live inputs or
                        // outputs, even when the allocator reuses storage. The leaf
                        // weight must also remain unchanged until conv.
                        bool safe = true;
                        if (prefill_conv || j > cpy_index + 1) {
                            safe = !ggml_cuda_tensors_overlap(next, cand->src[1]) &&
                                !ggml_cuda_tensors_overlap(cpy, cand->src[1]);
                            for (int k = cpy_index + 1; safe && k < j; ++k) {
                                const ggml_tensor * between = cgraph->nodes[k];
                                // Views (e.g. the conv weight reshape) neither read nor write.
                                if (ggml_cuda_is_view_or_noop(between)) {
                                    continue;
                                }
                                if (ggml_cuda_tensors_overlap(next, between) ||
                                        ggml_cuda_tensors_overlap(cand->src[1], between)) {
                                    safe = false;
                                }
                                for (const ggml_tensor * src : between->src) {
                                    if (src != nullptr && ggml_cuda_tensors_overlap(next, src)) {
                                        safe = false;
                                    }
                                }
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        conv_weight = cand->src[1];
                        conv = cand;
                        silu = next;
                        conv_idx = j;
                    }
                    break;
                }
            }
#if !defined(GGML_USE_HIP)
            // Defer prefill DConv4 + SiLU + paired Q/K L2-norm directly into the
            // FLA BF16 input packer when the sole consumer of silu is a single-seq
            // FLA-eligible GATED_DELTA_NET on a single-stream graph.
            bool deferred_to_gdn = false;
            if (prefill_conv && !cuda_ctx->has_concurrent_events && conv != nullptr && silu != nullptr &&
                    conv_idx >= 0 && node->ne[2] == 1 && !(silu->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                    !ggml_cuda_tensors_overlap(cpy, conv_weight)) {
                int gdn_idx = -1;
                for (int m = conv_idx + 2; m < fuse_end; ++m) {
                    if (cgraph->nodes[m]->op == GGML_OP_GATED_DELTA_NET) {
                        gdn_idx = m;
                        break;
                    }
                }
                if (gdn_idx > conv_idx + 1) {
                    const ggml_tensor * gdn = cgraph->nodes[gdn_idx];
                    const ggml_tensor * src_q = gdn->src[0];
                    const ggml_tensor * src_k = gdn->src[1];
                    const ggml_tensor * src_v = gdn->src[2];
                    const ggml_tensor * src_g = gdn->src[3];
                    const ggml_tensor * src_b = gdn->src[4];
                    const ggml_tensor * src_s = gdn->src[5];
                    const bool in_state_reads = std::any_of(
                        cuda_ctx->gdn_state_reads.begin(), cuda_ctx->gdn_state_reads.end(),
                        [gdn](const auto & e) { return e.gdn == gdn; });
                    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                    if (!in_state_reads && (gdn->flags & GGML_TENSOR_FLAG_COMPUTE) && gdn->type == GGML_TYPE_F32 &&
                            src_q && src_k && src_v && src_g && src_b && src_s &&
                            src_q->type == GGML_TYPE_F32 && src_k->type == GGML_TYPE_F32 &&
                            src_v->type == GGML_TYPE_F32 && src_g->type == GGML_TYPE_F32 &&
                            src_b->type == GGML_TYPE_F32 && src_s->type == GGML_TYPE_F32 &&
                            src_v->ne[0] == 128 && src_v->ne[2] == n_t && src_v->ne[3] == 1 &&
                            src_q->ne[0] == 128 && src_q->ne[2] == n_t && src_q->ne[3] == 1 &&
                            src_k->ne[0] == 128 && src_k->ne[1] == src_q->ne[1] &&
                            src_k->ne[2] == n_t && src_k->ne[3] == 1 &&
                            src_g->ne[0] == 1 && ggml_get_op_params_i32(gdn, 0) <= 1 &&
                            (2 * src_q->ne[1] + src_v->ne[1]) * 128 == node->ne[1] &&
                            ggml_is_contiguous_rows(src_q) && ggml_is_contiguous_rows(src_k) &&
                            ggml_is_contiguous_rows(src_v) && ggml_are_same_stride(src_q, src_k) &&
                            ggml_is_contiguous(src_g) && ggml_is_contiguous(src_b) && ggml_is_contiguous(src_s) &&
                            ggml_cuda_gdn_fla_ptx_supported(
                                cc, false, false, src_v->ne[0], src_v->ne[1], src_q->ne[1], n_t, 1) &&
                            !ggml_cuda_tensors_overlap(cpy, src_g) && !ggml_cuda_tensors_overlap(cpy, src_b) &&
                            !ggml_cuda_tensors_overlap(cpy, src_s) && !ggml_cuda_tensors_overlap(cpy, gdn)) {
                        ggml_cuda_gdn_norm q_np, k_np;
                        const ggml_tensor * q_view = ggml_cuda_gdn_norm_input(src_q, q_np);
                        const ggml_tensor * k_view = ggml_cuda_gdn_norm_input(src_k, k_np);
                        const ggml_tensor * q_rms = src_q->op == GGML_OP_SCALE ? src_q->src[0] : nullptr;
                        const ggml_tensor * k_rms = src_k->op == GGML_OP_SCALE ? src_k->src[0] : nullptr;
                        const int64_t hk_ch = src_q->ne[1] * 128;
                        const size_t row_bytes = size_t(node->ne[1]) * sizeof(float);
                        const size_t head_bytes = 128 * sizeof(float);
                        const bool norm_ok = q_view != nullptr && k_view != nullptr &&
                            q_np.eps >= 0.0f && q_np.eps == k_np.eps && q_np.rms == k_np.rms &&
                            q_np.post_scale == k_np.post_scale && q_np.sum_eps == k_np.sum_eps &&
                            (src_q->flags & GGML_TENSOR_FLAG_COMPUTE) && !(src_q->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            (src_k->flags & GGML_TENSOR_FLAG_COMPUTE) && !(src_k->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            (!q_rms || (q_rms->type == GGML_TYPE_F32 && (q_rms->flags & GGML_TENSOR_FLAG_COMPUTE) && !(q_rms->flags & GGML_TENSOR_FLAG_OUTPUT))) &&
                            (!k_rms || (k_rms->type == GGML_TYPE_F32 && (k_rms->flags & GGML_TENSOR_FLAG_COMPUTE) && !(k_rms->flags & GGML_TENSOR_FLAG_OUTPUT))) &&
                            ggml_are_same_shape(q_view, src_q) && ggml_are_same_shape(k_view, src_k) &&
                            q_view->type == GGML_TYPE_F32 && k_view->type == GGML_TYPE_F32 &&
                            q_view->op == GGML_OP_VIEW && q_view->view_src == silu && q_view->view_offs == 0 &&
                            !(q_view->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            q_view->nb[0] == sizeof(float) && q_view->nb[1] == head_bytes && q_view->nb[2] == row_bytes &&
                            k_view->op == GGML_OP_VIEW && k_view->view_src == silu &&
                            k_view->view_offs == size_t(hk_ch) * sizeof(float) &&
                            !(k_view->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            k_view->nb[0] == sizeof(float) && k_view->nb[1] == head_bytes && k_view->nb[2] == row_bytes &&
                            src_v->op == GGML_OP_VIEW && src_v->view_src == silu &&
                            src_v->view_offs == size_t(2 * hk_ch) * sizeof(float) &&
                            !(src_v->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                            src_v->nb[0] == sizeof(float) && src_v->nb[1] == head_bytes && src_v->nb[2] == row_bytes &&
                            !ggml_cuda_tensors_overlap(cpy, node) && !ggml_cuda_tensors_overlap(cpy, conv) &&
                            !ggml_cuda_tensors_overlap(cpy, src_q) && !ggml_cuda_tensors_overlap(cpy, src_k) &&
                            (!q_rms || !ggml_cuda_tensors_overlap(cpy, q_rms)) &&
                            (!k_rms || !ggml_cuda_tensors_overlap(cpy, k_rms)) &&
                            !ggml_cuda_tensors_overlap(src_q, silu) && !ggml_cuda_tensors_overlap(src_k, silu) &&
                            !ggml_cuda_tensors_overlap(src_q, src_k) &&
                            (!q_rms || (!ggml_cuda_tensors_overlap(q_rms, silu) && !ggml_cuda_tensors_overlap(q_rms, src_k) &&
                                (!k_rms || !ggml_cuda_tensors_overlap(q_rms, k_rms)))) &&
                            (!k_rms || (!ggml_cuda_tensors_overlap(k_rms, silu) && !ggml_cuda_tensors_overlap(k_rms, src_q)));
                        if (norm_ok) {
                            auto find_node_idx = [&](const ggml_tensor * target, int lo, int hi) -> int {
                                for (int m = lo; m < hi; ++m) {
                                    if (cgraph->nodes[m] == target) {
                                        return m;
                                    }
                                }
                                return -1;
                            };
                            const int src_q_idx = find_node_idx(src_q, conv_idx + 2, gdn_idx);
                            const int src_k_idx = find_node_idx(src_k, conv_idx + 2, gdn_idx);
                            const int q_rms_idx = q_rms ? find_node_idx(q_rms, conv_idx + 2, gdn_idx) : -1;
                            const int k_rms_idx = k_rms ? find_node_idx(k_rms, conv_idx + 2, gdn_idx) : -1;
                            bool ok = src_q_idx >= 0 && src_k_idx >= 0 &&
                                (!q_rms || (q_rms_idx >= 0 && q_rms_idx < src_q_idx)) &&
                                (!k_rms || (k_rms_idx >= 0 && k_rms_idx < src_k_idx));
                            auto has_exact_uses = [&](const ggml_tensor * source,
                                                      std::initializer_list<const ggml_tensor *> allowed) {
                                size_t uses = 0;
                                for (int m = 0; m < cgraph->n_nodes; ++m) {
                                    const ggml_tensor * consumer = cgraph->nodes[m];
                                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                        if (consumer->src[s] != source) {
                                            continue;
                                        }
                                        ++uses;
                                        if (std::find(allowed.begin(), allowed.end(), consumer) == allowed.end()) {
                                            return false;
                                        }
                                    }
                                }
                                return uses == allowed.size();
                            };
                            if (ok) {
                                ok = has_exact_uses(silu, { q_view, k_view, src_v }) &&
                                    has_exact_uses(q_view, { q_rms ? q_rms : src_q }) &&
                                    has_exact_uses(k_view, { k_rms ? k_rms : src_k }) &&
                                    (!q_rms || has_exact_uses(q_rms, { src_q })) &&
                                    (!k_rms || has_exact_uses(k_rms, { src_k })) &&
                                    has_exact_uses(src_q, { gdn }) &&
                                    has_exact_uses(src_k, { gdn }) &&
                                    has_exact_uses(src_v, { gdn });
                            }
                            if (ok) {
                                struct elided_write_t {
                                    const ggml_tensor * tensor;
                                    int prod_idx;
                                    int last_use_idx;
                                    uintptr_t lo;
                                    uintptr_t hi;
                                };
                                auto tensor_range = [](const ggml_tensor * t, uintptr_t & lo, uintptr_t & hi) -> bool {
                                    if (t == nullptr || t->data == nullptr) {
                                        return false;
                                    }
                                    const size_t n = ggml_cuda_tensor_span_bytes(t);
                                    if (n == 0) {
                                        return false;
                                    }
                                    lo = reinterpret_cast<uintptr_t>(t->data);
                                    hi = lo + n;
                                    return hi > lo;
                                };
                                auto ranges_overlap = [](uintptr_t a_lo, uintptr_t a_hi, uintptr_t b_lo, uintptr_t b_hi) -> bool {
                                    return a_lo < b_hi && b_lo < a_hi;
                                };
                                auto span_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) -> bool {
                                    uintptr_t a_lo = 0, a_hi = 0, b_lo = 0, b_hi = 0;
                                    return tensor_range(a, a_lo, a_hi) && tensor_range(b, b_lo, b_hi) &&
                                        ranges_overlap(a_lo, a_hi, b_lo, b_hi);
                                };
                                elided_write_t elided[7];
                                int n_elided = 0;
                                uintptr_t elided_lo = UINTPTR_MAX;
                                uintptr_t elided_hi = 0;
                                auto add_elided = [&](const ggml_tensor * t, int prod, int last_use) {
                                    if (t == nullptr) {
                                        return;
                                    }
                                    uintptr_t lo = 0, hi = 0;
                                    if (!tensor_range(t, lo, hi)) {
                                        ok = false;
                                        return;
                                    }
                                    elided[n_elided++] = { t, prod, last_use, lo, hi };
                                    elided_lo = std::min(elided_lo, lo);
                                    elided_hi = std::max(elided_hi, hi);
                                };
                                add_elided(node,  i,            conv_idx);
                                add_elided(conv,  conv_idx,     conv_idx + 1);
                                add_elided(silu,  conv_idx + 1, gdn_idx);
                                add_elided(q_rms, q_rms_idx,    src_q_idx);
                                add_elided(src_q, src_q_idx,    gdn_idx);
                                add_elided(k_rms, k_rms_idx,    src_k_idx);
                                add_elided(src_k, src_k_idx,    gdn_idx);

                                auto is_matched_elided = [&](const ggml_tensor * t) {
                                    return t == node || t == conv || t == silu ||
                                        t == q_rms || t == src_q || t == k_rms || t == src_k;
                                };
                                struct written_range_t {
                                    uintptr_t lo;
                                    uintptr_t hi;
                                    int idx;
                                };
                                std::vector<std::pair<const ggml_tensor *, int>> written_nodes;
                                std::vector<written_range_t> written_cpy_ranges;
                                auto is_overwritten_after = [&](const ggml_tensor * r, uintptr_t r_lo, uintptr_t r_hi, int after_idx) -> bool {
                                    const ggml_tensor * root = r;
                                    while (root->view_src != nullptr) {
                                        root = root->view_src;
                                    }
                                    for (const auto & w : written_nodes) {
                                        if (w.first == root && w.second > after_idx) {
                                            return true;
                                        }
                                    }
                                    for (const auto & wr : written_cpy_ranges) {
                                        if (wr.idx > after_idx && wr.lo <= r_lo && r_hi <= wr.hi) {
                                            return true;
                                        }
                                    }
                                    return false;
                                };

                                for (int m = cpy_index + 1; ok && m < cgraph->n_nodes; ++m) {
                                    const ggml_tensor * cur = cgraph->nodes[m];
                                    if (is_matched_elided(cur) || ggml_cuda_is_view_or_noop(cur)) {
                                        continue;
                                    }
                                    if ((cur->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                        continue;
                                    }
                                    const bool broad_write =
                                        cur->op == GGML_OP_OPT_STEP_ADAMW || cur->op == GGML_OP_OPT_STEP_SGD || cur->op == GGML_OP_CUSTOM;
                                    if (m < gdn_idx && broad_write) {
                                        ok = false;
                                        break;
                                    }
                                    // Check reads of deferred cpy (before gdn_idx) and independent reads of elided writes.
                                    for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                        const ggml_tensor * src = cur->src[s];
                                        if (src == nullptr) {
                                            continue;
                                        }
                                        if (m == gdn_idx && s < 3) {
                                            continue;
                                        }
                                        if ((cur->op == GGML_OP_CPY && s == 1) || (cur->op == GGML_OP_SET_ROWS && s == 2)) {
                                            continue;
                                        }
                                        if (m < gdn_idx && span_overlap(cpy, src)) {
                                            ok = false;
                                            break;
                                        }
                                        uintptr_t r_lo = 0, r_hi = 0;
                                        if (tensor_range(src, r_lo, r_hi) && ranges_overlap(r_lo, r_hi, elided_lo, elided_hi)) {
                                            for (int e = 0; e < n_elided; ++e) {
                                                if (m > elided[e].prod_idx &&
                                                        ranges_overlap(r_lo, r_hi, elided[e].lo, elided[e].hi) &&
                                                        !is_overwritten_after(src, r_lo, r_hi, elided[e].prod_idx)) {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                            if (!ok) {
                                                break;
                                            }
                                        }
                                    }
                                    if (!ok) {
                                        break;
                                    }
                                    // Before gdn_idx, reject writes to deferred inputs, deferred cpy, or any elided
                                    // intermediate during its live [prod_idx, last_use_idx] window.
                                    if (m < gdn_idx) {
                                        auto writes_overlap = [&](const ggml_tensor * target) {
                                            if (span_overlap(cur, target)) {
                                                return true;
                                            }
                                            if (cur->op == GGML_OP_CPY && cur->src[1] && span_overlap(cur->src[1], target)) {
                                                return true;
                                            }
                                            if (cur->op == GGML_OP_SET_ROWS && cur->src[2] && span_overlap(cur->src[2], target)) {
                                                return true;
                                            }
                                            return false;
                                        };
                                        if (writes_overlap(prefix) || writes_overlap(body) ||
                                                writes_overlap(conv_weight) || writes_overlap(cpy)) {
                                            ok = false;
                                            break;
                                        }
                                        for (int e = 0; e < n_elided; ++e) {
                                            if (m > elided[e].prod_idx && m < elided[e].last_use_idx &&
                                                    writes_overlap(elided[e].tensor)) {
                                                ok = false;
                                                break;
                                            }
                                        }
                                        if (!ok) {
                                            break;
                                        }
                                    }
                                    // Track subsequent full non-elided overwrites of the elided address range so
                                    // normal gallocr reuse after an elided tensor dies is not rejected.
                                    if (cur->op == GGML_OP_CPY) {
                                        if (cur->src[1] != nullptr && ggml_is_contiguous(cur->src[1])) {
                                            uintptr_t w_lo = 0, w_hi = 0;
                                            if (tensor_range(cur->src[1], w_lo, w_hi) &&
                                                    ranges_overlap(w_lo, w_hi, elided_lo, elided_hi)) {
                                                written_cpy_ranges.push_back({ w_lo, w_hi, m });
                                            }
                                        }
                                    } else if (!broad_write && cur->op != GGML_OP_SET_ROWS && cur->view_src == nullptr) {
                                        uintptr_t w_lo = 0, w_hi = 0;
                                        if (tensor_range(cur, w_lo, w_hi) &&
                                                ranges_overlap(w_lo, w_hi, elided_lo, elided_hi)) {
                                            written_nodes.push_back({ cur, m });
                                        }
                                    }
                                }
                                // Also reject any graph output (including alias views at any position)
                                // that would observe an unoverwritten elided write after graph completion.
                                for (int m = 0; ok && m < cgraph->n_nodes; ++m) {
                                    const ggml_tensor * out_t = cgraph->nodes[m];
                                    if (out_t == nullptr || !(out_t->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                                            is_matched_elided(out_t)) {
                                        continue;
                                    }
                                    uintptr_t o_lo = 0, o_hi = 0;
                                    if (tensor_range(out_t, o_lo, o_hi) && ranges_overlap(o_lo, o_hi, elided_lo, elided_hi)) {
                                        const bool view_or_leaf = ggml_cuda_is_view_or_noop(out_t) || out_t->op == GGML_OP_NONE;
                                        for (int e = 0; e < n_elided; ++e) {
                                            if ((view_or_leaf || m < elided[e].prod_idx) &&
                                                    ranges_overlap(o_lo, o_hi, elided[e].lo, elided[e].hi) &&
                                                    !is_overwritten_after(out_t, o_lo, o_hi, elided[e].prod_idx)) {
                                                ok = false;
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                            if (ok) {
                                ggml_cuda_gdn_deferred_conv entry{};
                                entry.prefix          = static_cast<const float *>(prefix->data);
                                entry.body            = static_cast<const float *>(body->data);
                                entry.conv_weight     = static_cast<const float *>(conv_weight->data);
                                entry.conv_state_out  = static_cast<float *>(cpy->data);
                                entry.body_row_stride = int64_t(body->nb[0] / sizeof(float));
                                entry.norm_eps        = q_np.eps;
                                entry.norm_post_scale = q_np.post_scale;
                                entry.norm_rms        = q_np.rms;
                                entry.norm_sum_eps    = q_np.sum_eps;
                                cuda_ctx->gdn_deferred_convs[gdn] = entry;
                                cuda_ctx->precomputed_ssm_convs.insert(conv);
                                cuda_ctx->gdn_deferred_norm_nodes.insert(src_q);
                                cuda_ctx->gdn_deferred_norm_nodes.insert(src_k);
                                if (q_rms) {
                                    cuda_ctx->gdn_deferred_norm_nodes.insert(q_rms);
                                }
                                if (k_rms) {
                                    cuda_ctx->gdn_deferred_norm_nodes.insert(k_rms);
                                }
                                deferred_to_gdn = true;
                            }
                        }
                    }
                }
            }
            if (!deferred_to_gdn) {
                ggml_cuda_op_conv_state_concat(*cuda_ctx, prefix, body, node, cpy, conv_weight, silu);
                if (conv != nullptr) {
                    cuda_ctx->precomputed_ssm_convs.insert(conv);
                }
            }
#else
            ggml_cuda_op_conv_state_concat(*cuda_ctx, prefix, body, node, cpy, conv_weight, silu);
            if (conv != nullptr) {
                cuda_ctx->precomputed_ssm_convs.insert(conv);
            }
#endif
            return cpy_index - i;
        }
    }
    if (node->op == GGML_OP_SSM_CONV && cuda_ctx->precomputed_ssm_convs.erase(node) != 0) {
        // The conv-state fusion already wrote this convolution's SiLU output.
        return 1;
    }
    ggml_cuda_hc_grouped_rms_fusion hc_grouped_rms;
    if (node->op == GGML_OP_RMS_NORM &&
            ggml_cuda_match_hc_grouped_rms(cgraph, i, hc_grouped_rms)) {
        ggml_cuda_op_rms_norm_grouped_mul(*cuda_ctx, hc_grouped_rms.rms,
            hc_grouped_rms.gamma, hc_grouped_rms.dst);
#ifdef GGML_CUDA_HC_GROUPED_RMS_TEST_INSTRUMENTATION
        ggml_cuda_hc_grouped_rms_test_dispatches.fetch_add(1, std::memory_order_relaxed);
        ggml_cuda_hc_grouped_rms_test_nodes_skipped.fetch_add(
            hc_grouped_rms.nodes_to_skip, std::memory_order_relaxed);
#endif
        return hc_grouped_rms.nodes_to_skip;
    }

    const ggml_op hc_pre_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL_MAT, GGML_OP_DSV4_HC_PARAMS };
    // a DSV4_HC_POST whose output the hc_pre RMS_NORM reads (through views) is computed by the same launch
    int ir = i;
    ggml_tensor * hc_post = nullptr;
    if (node->op == GGML_OP_DSV4_HC_POST) {
        ir = ggml_cuda_next_non_view(cgraph, i + 1);
        if (ir < cgraph->n_nodes && cgraph->nodes[ir]->op == GGML_OP_RMS_NORM &&
                ggml_cuda_dsv4_hc_post_fold_supported(node, cgraph->nodes[ir])) {
            hc_post = node;
        }
    }
    const int hc_pre_output = ir + 2;
    if ((node->op == GGML_OP_RMS_NORM || hc_post) &&
            ggml_can_fuse_subgraph(cgraph, ir, 3, hc_pre_ops, &hc_pre_output, 1) &&
            ggml_cuda_dsv4_hc_pre_fused_supported(cgraph->nodes[ir], cgraph->nodes[ir + 1], cgraph->nodes[ir + 2])) {
        // fold in the DSV4_HC_PRE that consumes pre, when only views sit between them
        const int j = ggml_cuda_next_non_view(cgraph, ir + 3);
        ggml_tensor * hc_pre = j < cgraph->n_nodes && ggml_cuda_dsv4_hc_pre_apply_supported(cgraph->nodes[ir + 2], cgraph->nodes[j]) ?
            cgraph->nodes[j] : nullptr;
        // and the RMS_NORM -> MUL of its output, which the waiters write while the last block still writes params
        // and other waiters still read the streams
        const ggml_op norm_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        const int n = hc_pre ? ggml_cuda_next_non_view(cgraph, j + 1) : cgraph->n_nodes;
        const int norm_output = n + 1;
        ggml_tensor * norm = n + 1 < cgraph->n_nodes &&
            ggml_can_fuse_subgraph(cgraph, n, 2, norm_ops, &norm_output, 1) &&
            ggml_cuda_dsv4_hc_pre_norm_supported(cgraph->nodes[ir]->src[0], hc_pre, cgraph->nodes[n], cgraph->nodes[n + 1]) &&
            !ggml_cuda_tensors_overlap(cgraph->nodes[n + 1], cgraph->nodes[ir + 2]) &&
            !ggml_cuda_tensors_overlap(cgraph->nodes[n + 1], hc_pre->src[0]) ? cgraph->nodes[n + 1] : nullptr;
        ggml_cuda_op_dsv4_hc_pre_fused(*cuda_ctx, cgraph->nodes[ir], cgraph->nodes[ir + 1], cgraph->nodes[ir + 2], hc_pre, hc_post, norm);
        return (norm ? n + 1 : hc_pre ? j : ir + 2) - i;
    }

    if (node->op == GGML_OP_DSV4_HC_POST) {
        if (const int n = ggml_cuda_try_fuse_dsv4_hc_post_rms_norm_inject(cuda_ctx, cgraph, i, fuse_end)) {
            return n;
        }
    }

    if (node->op == GGML_OP_MUL_MAT) {
        if (const int n = ggml_cuda_try_fuse_hc_up_pre_bf16(cuda_ctx, cgraph, i, fuse_end)) {
            return n;
        }
    }

    ggml_cuda_mmvq_post_silu_fusion mmvq_post_silu;
    if (node->op == GGML_OP_MUL_MAT &&
            ggml_cuda_match_mmvq_post_silu(cgraph, i, mmvq_post_silu) &&
            ggml_cuda_should_fuse_mmvq_post_silu(mmvq_post_silu.mm)) {
        ggml_cuda_mul_mat_vec_q(*cuda_ctx, mmvq_post_silu.mm->src[0], mmvq_post_silu.mm->src[1],
            nullptr, mmvq_post_silu.silu, nullptr, mmvq_post_silu.factor, true);
#ifdef GGML_CUDA_Q8_POST_SILU_TEST_INSTRUMENTATION
        ggml_cuda_q8_post_silu_test_dispatches.fetch_add(1, std::memory_order_relaxed);
        ggml_cuda_q8_post_silu_test_nodes_skipped.fetch_add(
            mmvq_post_silu.nodes_to_skip, std::memory_order_relaxed);
#endif
        return mmvq_post_silu.nodes_to_skip;
    }

    ggml_cuda_hc_combine_fusion hc_combine;
    if (node->op == GGML_OP_SCALE && ggml_cuda_match_hc_combine(cgraph, i, hc_combine)) {
        ggml_cuda_op_hc_combine_fused(*cuda_ctx, hc_combine.residual,
            hc_combine.block, hc_combine.repeated, hc_combine.inject,
            hc_combine.dst, hc_combine.use_repeated_block);
#ifdef GGML_CUDA_HC_COMBINE_TEST_INSTRUMENTATION
        ggml_cuda_hc_combine_test_dispatches.fetch_add(1, std::memory_order_relaxed);
        ggml_cuda_hc_combine_test_nodes_skipped.fetch_add(
            hc_combine.nodes_to_skip, std::memory_order_relaxed);
#endif
        return hc_combine.nodes_to_skip;
    }

    ggml_cuda_hc_stream_mean_fusion hc_stream_mean;
    if (node->op == GGML_OP_ADD && ggml_cuda_match_hc_stream_mean(cgraph, i, hc_stream_mean)) {
        ggml_cuda_op_hc_stream_mean_fused(*cuda_ctx, hc_stream_mean.streams, hc_stream_mean.dst);
#ifdef GGML_CUDA_HC_STREAM_MEAN_TEST_INSTRUMENTATION
        ggml_cuda_hc_stream_mean_test_dispatches.fetch_add(1, std::memory_order_relaxed);
        ggml_cuda_hc_stream_mean_test_nodes_skipped.fetch_add(
            hc_stream_mean.nodes_to_skip, std::memory_order_relaxed);
#endif
        return hc_stream_mean.nodes_to_skip;
    }

    if (i + 1 < cgraph->n_nodes && node->op == GGML_OP_ROPE_BACK) {
        ggml_tensor * concat = cgraph->nodes[i + 1];
        const ggml_tensor * prefix = concat->src[0];
        const ggml_tensor * rope_src = node->src[0];
        const int mode = ((int32_t *) node->op_params)[2];
        const int n_dims = ((int32_t *) node->op_params)[1];
        const int concat_dim = ((int32_t *) concat->op_params)[0];
        const enum ggml_op ops[] = { GGML_OP_ROPE_BACK, GGML_OP_CONCAT };
        const int output = i + 1;
        if (concat->op == GGML_OP_CONCAT && concat->src[1] == node &&
            prefix && rope_src && node->src[1] &&
            mode == GGML_ROPE_TYPE_NORMAL && concat_dim == 0 &&
            prefix->type == GGML_TYPE_F32 && rope_src->type == GGML_TYPE_F32 &&
            node->type == GGML_TYPE_F32 && concat->type == GGML_TYPE_F32 &&
            prefix->nb[0] == sizeof(float) &&
            prefix->ne[0] > 0 && prefix->ne[0] % 2 == 0 &&
            rope_src->ne[0] > 0 && rope_src->ne[0] % 2 == 0 &&
            n_dims == rope_src->ne[0] &&
            prefix->ne[1] == rope_src->ne[1] &&
            prefix->ne[2] == rope_src->ne[2] &&
            prefix->ne[3] == rope_src->ne[3] &&
            concat->ne[0] == prefix->ne[0] + rope_src->ne[0] &&
            concat->ne[1] == rope_src->ne[1] &&
            concat->ne[2] == rope_src->ne[2] &&
            concat->ne[3] == rope_src->ne[3] &&
            ggml_is_contiguous(concat) &&
            ggml_can_fuse_subgraph(cgraph, i, 2, ops, &output, 1)) {
            int out_nodes[] = { output };
            if (ggml_cuda_check_fusion_memory_ranges(
                    cgraph, i, 2, out_nodes, 1)) {
                ggml_cuda_op_rope_back_concat(*cuda_ctx, node, concat);
                return 1;
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        ggml_moe_cache_route_table route;
        const bool cache_routed = ggml_moe_cache_route_find(cgraph->nodes[i + 2]->src[1]->src[0]->data, route) ||
            ggml_moe_cache_route_find(cgraph->nodes[i + 2]->src[0]->src[0]->data, route);
        // The cache/CPU-share owner must see each routed projection independently.
        if (!cache_routed && ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID) {
        if (const int n = ggml_cuda_try_fuse_nvfp4_swiglu_moe_prefill(cuda_ctx, cgraph, i, fuse_end)) {
            return n;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_REPEAT || node->op == GGML_OP_MUL) {
        if (const int n = ggml_cuda_try_fuse_moe_reduce_short_conv(cuda_ctx, cgraph, i, fuse_end)) {
            return n;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && i + 1 < fuse_end &&
            ggml_mmid_window_n_local(node) == 0 && !ggml_moe_cpu_share_merge(node).skip &&
            !cuda_ctx->is_retained_bf16_activation(node->src[1]) &&
            ggml_cuda_single_use(cgraph, node)) {
        const int mul_i = ggml_cuda_next_non_view(cgraph, i + 1, fuse_end);
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const ggml_cuda_mmid_dispatch mmid_disp = ggml_cuda_select_mmid_dispatch(node, cc);
        if (mul_i < fuse_end && cgraph->nodes[mul_i]->op == GGML_OP_MUL &&
                (mmid_disp == ggml_cuda_mmid_dispatch::MMF || mmid_disp == ggml_cuda_mmid_dispatch::MMVQ)) {
            bool views_ok = true;
            for (int v = i + 1; v < mul_i; ++v) {
                const ggml_tensor * vn = cgraph->nodes[v];
                if (vn->src[0] == node || vn->view_src == node) {
                    views_ok = false;
                    break;
                }
            }
            ggml_cuda_moe_weighted_reduction_match match;
            if (views_ok && ggml_cuda_match_moe_weighted_reduction(cgraph, mul_i, match) &&
                    match.experts == node && mul_i + match.node_count <= fuse_end) {
                const int total_nodes = (mul_i - i) + match.node_count;
                const int output_idx  = mul_i + match.node_count - 1;
                if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, total_nodes, &output_idx, 1) &&
                        !ggml_cuda_tensors_overlap(match.dst, node->src[0]) &&
                        !ggml_cuda_tensors_overlap(match.dst, node->src[1]) &&
                        !ggml_cuda_tensors_overlap(match.dst, node->src[2]) &&
                        !ggml_cuda_tensors_overlap(match.dst, match.weights) &&
                        (!match.expert_scale || !ggml_cuda_tensors_overlap(match.dst, match.expert_scale))) {
                    const bool fused = mmid_disp == ggml_cuda_mmid_dispatch::MMF
                        ? ggml_cuda_mul_mat_f_moe_down_reduce(
                              *cuda_ctx, node->src[0], node->src[1], node->src[2],
                              match.expert_scale, match.weights, match.dst)
                        : ggml_cuda_mmvq_moe_down_reduce(
                              *cuda_ctx, node->src[0], node->src[1], node->src[2],
                              match.expert_scale, match.weights, match.dst);
                    if (fused) {
                        return total_nodes - 1;
                    }
                }
            }
        }
    }

    if (node->op == GGML_OP_MUL_MAT && i + 3 < fuse_end &&
            node->src[0] && (node->src[0]->type == GGML_TYPE_F32 || node->src[0]->type == GGML_TYPE_BF16) &&
            node->src[0]->ne[1] == 1 &&
            node->src[2] == nullptr && node->src[3] == nullptr &&
            ggml_get_op_params_i32(node, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
            !ggml_cuda_mul_mat_bad_padding_clear(node->src[0]) &&
            !cuda_ctx->is_retained_bf16_activation(node->src[1])) {
        const enum ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
        const int output_idx = i + 3;
        if (ggml_can_fuse_subgraph(cgraph, i, 4, ops, &output_idx, 1)) {
            ggml_tensor * sig = cgraph->nodes[i + 1];
            ggml_tensor * mul = cgraph->nodes[i + 2];
            ggml_tensor * add = cgraph->nodes[i + 3];
            if (ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && sig->src[0] == node &&
                    (mul->src[0] == sig || mul->src[1] == sig) &&
                    (add->src[0] == mul || add->src[1] == mul)) {
                const ggml_tensor * shexp   = mul->src[0] == sig ? mul->src[1] : mul->src[0];
                const ggml_tensor * moe_out = add->src[0] == mul ? add->src[1] : add->src[0];
                bool act_prec_ok = true;
                bool round_x_bf16 = false;
                if (node->src[0]->type == GGML_TYPE_BF16) {
                    const auto & dev_info = ggml_cuda_info().devices[cuda_ctx->device];
                    const ggml_type act_t = ggml_cuda_bf16_standalone_act_type(dev_info.cc, dev_info.warp_size, node);
                    if (act_t == GGML_TYPE_BF16) {
                        round_x_bf16 = true;
                    } else if (act_t != GGML_TYPE_F32) {
                        act_prec_ok = false;
                    }
                }
                if (act_prec_ok &&
                        !ggml_cuda_tensor_produced_in_range(cgraph, i, 4, shexp) &&
                        !ggml_cuda_tensor_produced_in_range(cgraph, i, 4, moe_out) &&
                        !ggml_cuda_tensors_overlap(add, node->src[0]) &&
                        (!ggml_cuda_tensors_overlap(add, node->src[1]) || add->data == node->src[1]->data) &&
                        (!ggml_cuda_tensors_overlap(add, shexp) || add->data == shexp->data) &&
                        (!ggml_cuda_tensors_overlap(add, moe_out) || add->data == moe_out->data) &&
                        ggml_cuda_op_shared_expert_gate_add(
                            *cuda_ctx, node->src[0], node->src[1], shexp, moe_out, add, round_x_bf16)) {
                    return 3;
                }
            }
        }
    }

    // Qwen4 PLE dilated depthwise 1D causal conv + transpose + SiLU:
    // IM2COL -> RESHAPE -> MUL_MAT -> PERMUTE -> CONT -> RESHAPE -> UNARY(SILU).
    if (node->op == GGML_OP_IM2COL && i + 6 < fuse_end) {
        const enum ggml_op ops[] = {
            GGML_OP_IM2COL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT,
            GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_UNARY,
        };
        const int output_idx = i + 6;
        if (ggml_can_fuse_subgraph(cgraph, i, 7, ops, &output_idx, 1)) {
            const ggml_tensor * im       = cgraph->nodes[i + 0];
            const ggml_tensor * x        = cgraph->nodes[i + 1];
            const ggml_tensor * y        = cgraph->nodes[i + 2];
            const ggml_tensor * y_perm   = cgraph->nodes[i + 3];
            const ggml_tensor * y_cont   = cgraph->nodes[i + 4];
            const ggml_tensor * conv_out = cgraph->nodes[i + 5];
            ggml_tensor       * silu_out = cgraph->nodes[i + 6];
            const ggml_tensor * kshape   = im->src[0];
            const ggml_tensor * padded2  = im->src[1];
            const ggml_tensor * w        = y->src[0];

            const int32_t s0    = ((const int32_t *) im->op_params)[0];
            const int32_t s1    = ((const int32_t *) im->op_params)[1];
            const int32_t p0    = ((const int32_t *) im->op_params)[2];
            const int32_t p1    = ((const int32_t *) im->op_params)[3];
            const int32_t d0    = ((const int32_t *) im->op_params)[4];
            const int32_t d1    = ((const int32_t *) im->op_params)[5];
            const bool    is_2d = ((const int32_t *) im->op_params)[6] == 1;

            const int64_t K = kshape ? kshape->ne[0] : 0;
            const int64_t T = x->ne[1];
            const int64_t C = x->ne[2];
            const int64_t B = x->ne[3];

            if (kshape && padded2 && w && !is_2d && s0 == 1 && s1 == 0 && p0 == 0 && p1 == 0 && d0 >= 1 && d1 == 0 &&
                    !cuda_ctx->is_retained_bf16_activation(padded2) &&
                    !ggml_cuda_tensor_produced_in_range(cgraph, i, 7, padded2) &&
                    !ggml_cuda_tensor_produced_in_range(cgraph, i, 7, w) &&
                    kshape->ne[1] == 1 && padded2->ne[1] == 1 && padded2->ne[2] == C * B && padded2->ne[3] == 1 &&
                    im->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 &&
                    y_cont->type == GGML_TYPE_F32 && conv_out->type == GGML_TYPE_F32 &&
                    x->src[0] == im && x->ne[0] == K &&
                    y->src[1] == x && y->src[2] == nullptr && y->src[3] == nullptr &&
                    ggml_get_op_params_i32(y, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
                    w->ne[0] == K && w->ne[1] == 1 && w->ne[2] == C && w->ne[3] == 1 &&
                    y_perm->src[0] == y && y_perm->ne[0] == C && y_perm->ne[1] == T &&
                    y_perm->ne[2] == 1 && y_perm->ne[3] == B &&
                    y_perm->nb[0] == y->nb[2] && y_perm->nb[1] == y->nb[1] &&
                    y_perm->nb[2] == y->nb[0] && y_perm->nb[3] == y->nb[3] &&
                    y_cont->src[0] == y_perm && conv_out->src[0] == y_cont &&
                    silu_out->src[0] == conv_out && ggml_get_unary_op(silu_out) == GGML_UNARY_OP_SILU &&
                    !ggml_cuda_tensors_overlap(silu_out, padded2) &&
                    !ggml_cuda_tensors_overlap(silu_out, w)) {
                const int cc        = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const int warp_size = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
                // Standalone ggml_cuda_mul_mat() dispatches single-channel F32 weights
                // to transposed-vector F32 MMVF (which never applies cuBLAS overrides).
                const bool standalone_uses_mmvf =
                    !ggml_cuda_mul_mat_bad_padding_clear(w) &&
                    C == 1 && B == 1 && w->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(w) && ggml_is_contiguous(x) && ggml_is_contiguous(y) &&
                    ggml_cuda_mmvf_layout_supported(x, w, nullptr, y) &&
                    ggml_cuda_should_use_mmvf(x->type, cc, warp_size, x->ne, x->nb, /*ne11 =*/ 1);
                const ggml_type compute_type = standalone_uses_mmvf
                    ? GGML_TYPE_F32
                    : ggml_cuda_select_cublas_compute_type(cc, w, x, y);
                if (ggml_cuda_op_ple_conv1d_dw_silu(*cuda_ctx, padded2, w, silu_out, C, T, B, K, d0, compute_type)) {
                    ggml_cuda_q8_cache_invalidate_range(*cuda_ctx, silu_out->data, ggml_cuda_tensor_span_bytes(silu_out));
                    return 6;
                }
            }
        }
    }

    if (const int n = ggml_cuda_try_fuse_mul_mm(cuda_ctx, cgraph, i, fuse_end)) {
        return n;
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                ggml_cuda_op_moe_weighted_reduction(
                    *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                return match.node_count - 1;
            }
        }
    }

    if (const int skipped = ggml_cuda_try_ordered_attention(*cuda_ctx, cgraph, i)) return skipped;
    if (const int skipped = ggml_cuda_defer_lightning_k_gather(*cuda_ctx, cgraph, i)) return skipped;

    // Fused QSA kpool update (dim=128, kpool=4, T<=8, n_new<=8, F16 cache):
    // FILL(0) -> CONCAT(k_raw, pzero) -> [RESHAPE/VIEW] -> SET_ROWS(k_cache, packed, k_idxs)
    // -> [VIEW/RESHAPE] -> GET_ROWS(k_cache_raw, new_pool_idxs) -> [RESHAPE/VIEW] -> CONT -> 4-slice mean
    // -> RMS_NORM -> MUL(norm_w) -> [RESHAPE] -> ROPE -> [RESHAPE/VIEW] -> SET_ROWS(k_cache_pooled, pooled, new_pool_rep).
    if (node->op == GGML_OP_FILL && i + 18 < fuse_end &&
            node->type == GGML_TYPE_F32 && node->ne[0] == 128 &&
            node->ne[1] >= 1 && node->ne[1] <= 8 && node->ne[2] == 1 && node->ne[3] == 1 &&
            ggml_get_op_params_f32(node, 0) == 0.0f) {
        const int cat_idx = ggml_cuda_next_non_view(cgraph, i + 1, fuse_end);
        const ggml_tensor * cat = (cat_idx < fuse_end) ? cgraph->nodes[cat_idx] : nullptr;
        if (cat && cat->op == GGML_OP_CONCAT && cat->src[0] && cat->src[1] == node &&
                ggml_get_op_params_i32(cat, 0) == 0 && cat->src[0]->type == GGML_TYPE_F32 &&
                cat->src[0]->ne[0] == 128 && cat->src[0]->ne[1] == node->ne[1]) {
            const int set1_idx = ggml_cuda_next_non_view(cgraph, cat_idx + 1, fuse_end);
            ggml_tensor * set1 = (set1_idx < fuse_end) ? cgraph->nodes[set1_idx] : nullptr;
            if (set1 && set1->op == GGML_OP_SET_ROWS && set1->type == GGML_TYPE_F16 &&
                    set1->ne[0] == 256 && set1->ne[2] == 1 && set1->ne[3] == 1 &&
                    set1->src[0] && set1->src[1] && set1->src[0]->data == cat->data) {
                const int get_idx = ggml_cuda_next_non_view(cgraph, set1_idx + 1, fuse_end);
                const ggml_tensor * get_r = (get_idx < fuse_end) ? cgraph->nodes[get_idx] : nullptr;
                if (get_r && get_r->op == GGML_OP_GET_ROWS && get_r->type == GGML_TYPE_F32 &&
                        get_r->src[0] && get_r->src[1] &&
                        get_r->src[0]->type == GGML_TYPE_F16 && get_r->src[0]->ne[0] == 128 &&
                        get_r->src[0]->data == set1->data && get_r->src[0]->nb[1] == set1->nb[1] &&
                        get_r->src[0]->ne[2] == 1 && get_r->src[1]->type == GGML_TYPE_I32) {
                    const int cont_idx = ggml_cuda_next_non_view(cgraph, get_idx + 1, fuse_end);
                    const ggml_tensor * cont0 = (cont_idx < fuse_end) ? cgraph->nodes[cont_idx] : nullptr;
                    const int add0_idx = (cont0 && cont0->op == GGML_OP_CONT)
                        ? ggml_cuda_next_non_view(cgraph, cont_idx + 1, fuse_end) : fuse_end;
                    ggml_cuda_hc_stream_mean_fusion hc_mean;
                    if (add0_idx < fuse_end && cgraph->nodes[add0_idx]->op == GGML_OP_ADD &&
                            ggml_cuda_match_hc_stream_mean(cgraph, add0_idx, hc_mean, false) &&
                            hc_mean.streams[1] && hc_mean.streams[1]->view_src &&
                            (hc_mean.streams[1]->view_src == get_r ||
                             (hc_mean.streams[1]->view_src->op == GGML_OP_RESHAPE &&
                              hc_mean.streams[1]->view_src->src[0] == get_r)) &&
                            hc_mean.dst->ne[0] == 128 &&
                            hc_mean.dst->ne[1] >= 1 && hc_mean.dst->ne[1] <= 8 &&
                            get_r->ne[0] == 128 && get_r->ne[1] == 4 * hc_mean.dst->ne[1]) {
                        const int scale_idx = add0_idx + hc_mean.nodes_to_skip;
                        const int rms_idx   = ggml_cuda_next_non_view(cgraph, scale_idx + 1, fuse_end);
                        const int mul_idx   = (rms_idx + 1 < fuse_end) ? ggml_cuda_next_non_view(cgraph, rms_idx + 1, fuse_end) : fuse_end;
                        const int rope_idx  = (mul_idx + 1 < fuse_end) ? ggml_cuda_next_non_view(cgraph, mul_idx + 1, fuse_end) : fuse_end;
                        const int set2_idx  = (rope_idx + 1 < fuse_end) ? ggml_cuda_next_non_view(cgraph, rope_idx + 1, fuse_end) : fuse_end;
                        if (set2_idx < fuse_end && set2_idx - i + 1 <= 31) {
                            const ggml_tensor * rms  = cgraph->nodes[rms_idx];
                            const ggml_tensor * mul  = cgraph->nodes[mul_idx];
                            const ggml_tensor * rope = cgraph->nodes[rope_idx];
                            ggml_tensor *       set2 = cgraph->nodes[set2_idx];
                            if (rms->op == GGML_OP_RMS_NORM && rms->src[0] == hc_mean.dst &&
                                    mul->op == GGML_OP_MUL && (mul->src[0] == rms || mul->src[1] == rms) &&
                                    rope->op == GGML_OP_ROPE && rope->src[0] && rope->src[1] && rope->src[2] == nullptr &&
                                    (rope->src[0] == mul || (rope->src[0]->op == GGML_OP_RESHAPE && rope->src[0]->src[0] == mul)) &&
                                    set2->op == GGML_OP_SET_ROWS && set2->src[0] && set2->src[1] &&
                                    (set2->src[0] == rope || (set2->src[0]->op == GGML_OP_RESHAPE && set2->src[0]->src[0] == rope)) &&
                                    set2->type == GGML_TYPE_F16 && set2->ne[0] == 128 &&
                                    set2->nb[1] == set1->nb[1] &&
                                    (const char *) set2->data == (const char *) set1->data + 128 * sizeof(half)) {
                                const int span = set2_idx - i + 1;
                                const ggml_tensor * k_raw  = cat->src[0];
                                const ggml_tensor * norm_w = (mul->src[0] == rms) ? mul->src[1] : mul->src[0];
                                bool subgraph_ok = (span <= 31);
                                for (int k = i; subgraph_ok && k <= set2_idx; ++k) {
                                    const ggml_tensor * tk = cgraph->nodes[k];
                                    if ((tk->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                                        subgraph_ok = false;
                                        break;
                                    }
                                    if (k == set1_idx || k == set2_idx) {
                                        continue;
                                    }
                                    const bool is_view = ggml_cuda_is_view_or_noop(tk);
                                    bool backed_by_elided = !is_view;
                                    if (is_view) {
                                        for (const ggml_tensor * vs = tk->view_src; vs != nullptr; vs = vs->view_src) {
                                            for (int j = i; j < k; ++j) {
                                                if (cgraph->nodes[j] == vs && j != set1_idx) {
                                                    backed_by_elided = true;
                                                    break;
                                                }
                                            }
                                            if (backed_by_elided) {
                                                break;
                                            }
                                        }
                                    }
                                    if (backed_by_elided) {
                                        if ((tk->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) {
                                            subgraph_ok = false;
                                            break;
                                        }
                                        int sub_uses = 0;
                                        for (int j = k + 1; j <= set2_idx; ++j) {
                                            const ggml_tensor * tj = cgraph->nodes[j];
                                            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                                                if (tj->src[s] == tk) {
                                                    ++sub_uses;
                                                }
                                            }
                                        }
                                        if (sub_uses != ggml_node_get_use_count(cgraph, k)) {
                                            subgraph_ok = false;
                                            break;
                                        }
                                    }
                                }
                                if (subgraph_ok &&
                                        !ggml_cuda_tensors_overlap(set1, k_raw) &&
                                        !ggml_cuda_tensors_overlap(set1, set1->src[1]) &&
                                        !ggml_cuda_tensors_overlap(set1, get_r->src[1]) &&
                                        !ggml_cuda_tensors_overlap(set1, norm_w) &&
                                        !ggml_cuda_tensors_overlap(set1, rope->src[1]) &&
                                        !ggml_cuda_tensors_overlap(set1, set2->src[1]) &&
                                        ggml_cuda_op_qsa_kpool_update(*cuda_ctx, k_raw, set1->src[1], set1,
                                            get_r->src[1], rms, norm_w, rope, set2->src[1], set2)) {
                                    return span - 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Gather F16 cache cells straight into the final head-major F16 window.
    // Preserve the selection order and attention geometry; only remove the
    // transient F32 gather and its subsequent layout-changing cast.
    if (node->op == GGML_OP_GET_ROWS && i + 3 < cgraph->n_nodes &&
            ggml_cuda_info().devices[cuda_ctx->device].cc == 860) {
        constexpr ggml_op ops[] = {GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_PERMUTE, GGML_OP_CPY};
        const int output = i + 3;
        ggml_tensor * shape = cgraph->nodes[i + 1];
        ggml_tensor * perm = cgraph->nodes[i + 2];
        ggml_tensor * dst = cgraph->nodes[output];
        const ggml_tensor * keys = node->src[0];
        const ggml_tensor * ids = node->src[1];
        if (ggml_can_fuse_subgraph(cgraph, i, 4, ops, &output, 1) &&
                keys && ids && keys->type == GGML_TYPE_F16 && ids->type == GGML_TYPE_I32 &&
                keys->nb[0] == sizeof(half) && ids->nb[0] == sizeof(int32_t) &&
                keys->ne[3] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
                ids->ne[1] > 0 && ids->ne[1] == keys->ne[2] &&
                node->type == GGML_TYPE_F32 && ggml_is_contiguous(node) &&
                shape->src[0] == node && ggml_is_contiguous(shape) &&
                shape->ne[0] > 0 && shape->ne[1] > 0 && shape->ne[2] > 0 && shape->ne[3] > 0 &&
                shape->ne[0]*shape->ne[1] == keys->ne[0] && shape->ne[3] % ids->ne[1] == 0 &&
                ids->ne[0] == shape->ne[2]*(shape->ne[3]/ids->ne[1]) &&
                perm->src[0] == shape && perm->ne[0] == shape->ne[0] &&
                perm->ne[1] == shape->ne[2] && perm->ne[2] == shape->ne[1] &&
                perm->ne[3] == shape->ne[3] && perm->nb[0] == shape->nb[0] &&
                perm->nb[1] == shape->nb[2] && perm->nb[2] == shape->nb[1] && perm->nb[3] == shape->nb[3] &&
                dst->src[0] == perm && dst->src[1] == dst && dst->type == GGML_TYPE_F16 &&
                ggml_is_contiguous(dst) && ggml_are_same_shape(dst, perm) &&
                !ggml_cuda_tensors_overlap(dst, keys) && !ggml_cuda_tensors_overlap(dst, ids)) {
            // CPY's self-source is its destination; keys and IDs are the only external reads.
            const int64_t queries = shape->ne[3]/ids->ne[1];
            for (int64_t stream = 0; stream < ids->ne[1]; ++stream) {
                get_rows_cuda((const char *) keys->data + stream*keys->nb[2], GGML_TYPE_F16,
                        (const int32_t *) ((const char *) ids->data + stream*ids->nb[1]),
                        (char *) dst->data + stream*queries*dst->nb[3], GGML_TYPE_F16,
                        dst->ne[0], keys->nb[1], dst->ne[0]*sizeof(half), 0,
                        dst->ne[1], dst->ne[2], queries, sizeof(int32_t), 0, dst->ne[1]*sizeof(int32_t),
                        dst->nb[1], dst->nb[2], dst->nb[3], cuda_ctx->stream());
            }
            return 3;
        }
    }

    // QSA pooling: four ordered member slices of a gathered F16 history.
    // This is stateless; cache layout/sequence changes still flow through IDs.
    if (node->op == GGML_OP_GET_ROWS && i + 13 < cgraph->n_nodes &&
            ggml_cuda_info().devices[cuda_ctx->device].cc == 860) {
        constexpr ggml_op ops[] = {
            GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
            GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD,
            GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD,
            GGML_OP_VIEW, GGML_OP_CONT, GGML_OP_ADD, GGML_OP_SCALE,
        };
        const int output = i + 13;
        ggml_tensor * shape = cgraph->nodes[i + 1];
        ggml_tensor * dst = cgraph->nodes[output];
        const ggml_tensor * keys = node->src[0];
        const ggml_tensor * ids = node->src[1];
        bool match = ggml_can_fuse_subgraph(cgraph, i, 14, ops, &output, 1) &&
            keys && ids && keys->type == GGML_TYPE_F16 && ids->type == GGML_TYPE_I32 &&
            keys->nb[0] == sizeof(half) && ids->nb[0] == sizeof(int32_t) &&
            keys->ne[3] == 1 && ids->ne[2] == 1 && ids->ne[3] == 1 &&
            shape->src[0] == node && shape->ne[1] == 4 && ggml_is_contiguous(node) &&
            dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst) &&
            dst->ne[0] == keys->ne[0] && dst->ne[0] > 0 && dst->ne[1] > 0 &&
            ids->ne[0] == 4*dst->ne[1] && ids->ne[1] == keys->ne[2] &&
            dst->ne[2] == keys->ne[2] && dst->ne[3] == 1 &&
            shape->ne[0] == dst->ne[0] && shape->ne[2] == dst->ne[1] &&
            shape->ne[3] == dst->ne[2] &&
            ggml_get_op_params_f32(dst, 0) == .25f && ggml_get_op_params_f32(dst, 1) == 0.0f;
        ggml_tensor * sum = nullptr;
        const int views[] = {2, 4, 7, 10};
        for (int member = 0; match && member < 4; ++member) {
            ggml_tensor * view = cgraph->nodes[i + views[member]];
            ggml_tensor * copy = cgraph->nodes[i + views[member] + 1];
            match = view->src[0] == shape && copy->src[0] == view &&
                view->view_offs == size_t(member)*shape->nb[1] &&
                view->nb[0] == sizeof(float) && view->nb[1] == shape->nb[2] &&
                view->nb[2] == shape->nb[3] && ggml_are_same_shape(view, dst) &&
                copy->type == GGML_TYPE_F32 && ggml_is_contiguous(copy) &&
                ggml_are_same_shape(copy, dst);
            if (member == 0) {
                sum = copy;
            } else {
                ggml_tensor * add = cgraph->nodes[i + views[member] + 2];
                match = match && add->src[0] == sum && add->src[1] == copy &&
                    add->type == GGML_TYPE_F32 && ggml_are_same_shape(add, dst);
                sum = add;
            }
        }
        if (match && dst->src[0] == sum &&
                !ggml_cuda_tensors_overlap(dst, keys) && !ggml_cuda_tensors_overlap(dst, ids) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 14, &output, 1)) {
            ggml_cuda_op_get_rows_mean4(*cuda_ctx, node, dst);
            return 13;
        }
    }

    // Single-sequence verification can read the indexed initial state directly.
    // The source remains an explicit graph dependency; no host-side row index
    // is baked into a captured graph. Keep all other shapes on the gather path.
    if (node->op == GGML_OP_GET_ROWS && i + 2 < cgraph->n_nodes &&
        ggml_cuda_info().devices[cuda_ctx->device].cc == 860) {
        constexpr ggml_op ops[] = {GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_GATED_DELTA_NET};
        const int outputs[] = {i + 2};
        ggml_tensor * reshape = cgraph->nodes[i + 1];
        ggml_tensor * gdn = cgraph->nodes[i + 2];
        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, outputs, 1) &&
            reshape->src[0] == node && gdn->src[5] == reshape &&
            node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
            node->src[1]->type == GGML_TYPE_I32 && ggml_nelements(node->src[1]) == 1 &&
            ggml_is_contiguous(node->src[0]) && ggml_is_contiguous(node->src[1]) &&
            ggml_is_matrix(node->src[0]) && gdn->src[2]->ne[3] == 1 &&
            gdn->src[2]->ne[0] == 128 && gdn->src[3]->ne[0] == 1 &&
            gdn->src[2]->ne[2] >= 2 && gdn->src[2]->ne[2] <= 16 &&
            ggml_get_op_params_i32(gdn, 0) > 1 &&
            node->src[0]->ne[0] == ggml_nelements(reshape) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, outputs, 1)) {
            ggml_cuda_gated_delta_net_fused_cache cache{};
            const int skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i + 2, cuda_ctx, cache);
            cache.input_state = static_cast<const float *>(node->src[0]->data);
            cache.input_rows = static_cast<const int32_t *>(node->src[1]->data);
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, gdn, cache);
            return 2 + skip;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy{};
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, cuda_ctx, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // Clamp the up lane while evaluating SwiGLU. The gate lane is already
    // materialized because the expert projections can be assigned to
    // different backend graph segments.
    if (i + 1 < cgraph->n_nodes) {
        const int out_nodes[] = { i + 1 };
        ggml_tensor * up_clamp = cgraph->nodes[i + 0];
        ggml_tensor * glu      = cgraph->nodes[i + 1];
        const ggml_tensor * gate = glu->src[0];

        if (up_clamp->op == GGML_OP_CLAMP &&
            glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
            !ggml_get_op_params_i32(glu, 1) &&
            glu->src[1] == up_clamp && gate && up_clamp->src[0] &&
            ggml_are_same_shape(gate, up_clamp->src[0]) &&
            ggml_are_same_shape(gate, glu) &&
            gate->type == up_clamp->src[0]->type && gate->type == glu->type &&
            (glu->type == GGML_TYPE_F32 || glu->type == GGML_TYPE_F16) &&
            ggml_is_contiguous_1(gate) && ggml_is_contiguous_1(up_clamp->src[0]) &&
            ggml_is_contiguous(glu) &&
            (up_clamp->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            !(up_clamp->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            (glu->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            ggml_node_get_use_count(cgraph, i) == 1 &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, out_nodes, 1)) {
            ggml_cuda_op_up_clamp_swiglu(*cuda_ctx, glu);
            return 1;
        }
    }

    //topk-moe
    if (node->op == GGML_OP_MUL_MAT && (node->flags & GGML_TENSOR_FLAG_COMPUTE) && i + 1 < cgraph->n_nodes &&
            (cgraph->nodes[i + 1]->op == GGML_OP_UNARY || cgraph->nodes[i + 1]->op == GGML_OP_SOFT_MAX) &&
            cgraph->nodes[i + 1]->src[0] == node && ggml_cuda_router_topk_moe_supported(node) &&
            !cuda_ctx->is_retained_bf16_activation(node->src[1])) {
        const int n_fused = ggml_cuda_try_fuse_topk_moe(*cuda_ctx, cgraph, i + 1, node);
        if (n_fused) {
            return n_fused + 1;
        }
    }
    if (node->op == GGML_OP_UNARY || node->op == GGML_OP_SOFT_MAX || node->op == GGML_OP_ARGSORT) {
        const int n_fused = ggml_cuda_try_fuse_topk_moe(*cuda_ctx, cgraph, i, nullptr);
        if (n_fused) {
            return n_fused;
        }
    }

    // Elementwise chain ("midi-kernel"), see ggml_cuda_fuse_elem_chain(). It runs before the
    // tuned fusions below (multi-ADD/MUL, unary+MUL, RELU+SQR) and covers a superset of their
    // patterns; a pure same-layout ADD or MUL run is the one case it hands back to them, since
    // their kernels are a little faster for it (numbers in ggml_cuda_fuse_elem_chain()).
    {
        const int n_fused = ggml_cuda_fuse_elem_chain(*cuda_ctx, cgraph, i);
        if (n_fused >= 0) {
            return n_fused;
        }
    }

    // Single-consumer Bonsai transforms can write MMVQ's Q8 activation layout
    // directly. The subgraph check deliberately leaves shared Q/K/V rotations
    // on the ordinary path instead of recomputing them for every projection.
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { i + 4 })) {
        const ggml_tensor * mul = node;
        const ggml_tensor * reshape = cgraph->nodes[i + 1];
        const ggml_tensor * rot = cgraph->nodes[i + 2];
        const ggml_tensor * restored = cgraph->nodes[i + 3];
        ggml_tensor * mm = cgraph->nodes[i + 4];
        const ggml_tensor * x = mul->src[0];
        const ggml_tensor * signs = mul->src[1];
        const ggml_tensor * w = mm->src[0];
        const int output = i + 4;
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        if (ggml_get_op_params_i32(rot, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            rot->ne[0] == 1024 && rot->src[1] == reshape && reshape->src[0] == mul &&
            restored->src[0] == rot && mm->src[1] == restored &&
            (w->type == GGML_TYPE_PTQ1_0 || w->type == GGML_TYPE_Q2_0_G128) &&
            x->type == GGML_TYPE_F32 && signs->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
            x->ne[0] % 1024 == 0 && ggml_are_same_shape(x, restored) &&
            signs->ne[0] == x->ne[0] && ggml_nelements(signs) == x->ne[0] &&
            ggml_is_contiguous(x) && ggml_is_contiguous(signs) && ggml_is_contiguous(w) &&
            ggml_is_contiguous(restored) && ggml_is_contiguous(mm) &&
            ggml_backend_buft_is_cuda(w->buffer->buft) &&
            ggml_cuda_should_use_mmvq(w->type, cc, x->ne[1]) &&
            ggml_get_op_params_i32(mm, 1) != GGML_HINT_FORCE_MMQ &&
            !w->view_src &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, &output, 1)) {
            ggml_cuda_mul_mat_vec_q_fwht(*cuda_ctx, x, signs, mm);
            return 4;
        }
    }

    // Inverse embedding rotation: gather, FWHT, then signs, without an
    // intermediate dequantized embedding or transform buffer.
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_MUL }, { i + 4 })) {
        const ggml_tensor * reshape = cgraph->nodes[i + 1];
        const ggml_tensor * rot = cgraph->nodes[i + 2];
        const ggml_tensor * restored = cgraph->nodes[i + 3];
        ggml_tensor * out = cgraph->nodes[i + 4];
        const int output = i + 4;
        if (ggml_get_op_params_i32(rot, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            rot->ne[0] == 1024 && rot->src[1] == reshape && reshape->src[0] == node &&
            restored->src[0] == rot && out->src[0] == restored &&
            ggml_backend_buft_is_cuda(node->src[0]->buffer->buft) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 5, &output, 1) &&
            ggml_cuda_get_rows_fwht(*cuda_ctx, node, out->src[1], out)) {
            return 4;
        }
    }

    // A complete segmented transform can scatter directly to the final row,
    // avoiding the per-segment temporaries and concatenation launches.
    if (node->op == GGML_OP_MUL) {
        static constexpr ggml_op ops[] = {GGML_OP_MUL, GGML_OP_MUL_MAT,
            GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_CONCAT,
            GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_CONCAT};
        for (int segments : {3, 2}) {
            const int count = segments == 3 ? 10 : 6;
            const int output = i + count - 1;
            if (output >= cgraph->n_nodes || cgraph->nodes[i+2]->op != GGML_OP_VIEW ||
                    (segments == 3 && cgraph->nodes[i+6]->op != GGML_OP_VIEW)) continue;
            // Input views remain valid; only their materialized consumers are
            // elided. Including views would falsely require their external
            // activation producer to be part of this subgraph.
            const int indices[] = {i, i+1, i+3, i+4, i+5, i+7, i+8, i+9};
            if (!ggml_can_fuse_subgraph_ext(cgraph, indices, segments == 3 ? 8 : 5, ops, &output, 1)) continue;
            auto * first_concat = cgraph->nodes[i + 5];
            auto * out = cgraph->nodes[output];
            const ggml_tensor * mm[] = {cgraph->nodes[i + 1], cgraph->nodes[i + 4],
                                       segments == 3 ? cgraph->nodes[i + 8] : nullptr};
            bool linked = mm[0]->src[1] == node && mm[1]->src[1] == cgraph->nodes[i + 3] &&
                first_concat->src[0] == mm[0] && first_concat->src[1] == mm[1] &&
                ggml_get_op_params_i32(first_concat, 0) == 0;
            if (segments == 3) linked &= mm[2]->src[1] == cgraph->nodes[i + 7] &&
                out->src[0] == first_concat && out->src[1] == mm[2] && ggml_get_op_params_i32(out, 0) == 0;
            if (linked && ggml_cuda_check_fusion_memory_ranges(cgraph, i, count, &output, 1) &&
                    ggml_cuda_op_fwht_segments(*cuda_ctx, mm, segments, out)) return count - 1;
        }
    }

    // Segmented rotations already have the transform width, without a reshape.
    // Read their strided activation views directly during the signed FWHT.
    if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_MUL_MAT }, { i + 1 })) {
        ggml_tensor * mm = cgraph->nodes[i + 1];
        const ggml_tensor * x = node->src[0];
        const ggml_tensor * signs = node->src[1];
        const int output = i + 1;
        if (mm->src[1] == node && ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            signs->ne[0] == x->ne[0] && ggml_nelements(signs) == x->ne[0] &&
            ggml_are_same_shape(x, mm) && node->type == x->type &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, &output, 1) &&
            ggml_cuda_op_fwht_signed(*cuda_ctx, x, signs, mm)) {
            return 1;
        }
    }

    // Hadamard sign flip + reshape + FWHT-hint matmul: multiply the sign
    // vector during the transform's load instead of a separate full pass
    if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { i + 2 })) {
        const ggml_tensor * mul     = cgraph->nodes[i];
        const ggml_tensor * reshape = cgraph->nodes[i + 1];
        ggml_tensor *       mm      = cgraph->nodes[i + 2];

        const ggml_tensor * x     = mul->src[0];
        const ggml_tensor * signs = mul->src[1];

        const bool pattern_ok = ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            mm->src[1] == reshape && reshape->src[0] == mul &&
            signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1 &&
            signs->type == GGML_TYPE_F32 &&
            (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) &&
            // ggml_mul keeps src0's type, so an F16 x gives an F16 mul
            mul->type == x->type &&
            ggml_is_contiguous(x) && ggml_is_contiguous(signs) &&
            signs->ne[0] == x->ne[0] && signs->ne[0] % mm->src[0]->ne[0] == 0;

        if (pattern_ok && ggml_cuda_op_fwht_signed(*cuda_ctx, x, signs, mm)) {
            return 2;
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_mul_mat_scale = [](const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        const bool scale_lhs_mm = scale_node->src[0] == mm_node;
        const bool scale_rhs_mm = scale_node->src[1] == mm_node;
        if (!scale_lhs_mm && !scale_rhs_mm) {
            return nullptr;
        }

        const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
        const ggml_type weight_type = mm_node->src[0]->type;
        const bool nvfp4_scale = weight_type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 &&
                                 ggml_nelements(scale) == 1;
        const bool f8_scale = weight_type == GGML_TYPE_F8_E4M3 && scale->type == GGML_TYPE_BF16 &&
                              scale->ne[0] == mm_node->src[0]->ne[1] &&
                              scale->ne[1] == 1 && scale->ne[2] == 1 && scale->ne[3] == 1;
        if (scale_node->type != GGML_TYPE_F32 || (!nvfp4_scale && !f8_scale) || !ggml_is_contiguous(scale) ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_mul_mat_id_scale = [](const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
            const ggml_tensor * scale_node, const ggml_tensor * mm_node) -> const ggml_tensor * {
        if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
            return nullptr;
        }
        if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
                (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
            return nullptr;
        }

        const ggml_tensor * scale = reshape->src[0];
        if (mm_node->src[0]->type != GGML_TYPE_NVFP4 || scale_node->type != GGML_TYPE_F32 ||
                scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
                !ggml_are_same_shape(scale_node, mm_node)) {
            return nullptr;
        }

        return scale;
    };

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        const ggml_tensor * b = nullptr;
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                b = bias_node->src[1];
            } else if (bias_node->src[1] == mul_node) {
                b = bias_node->src[0];
            }
        } else {
            GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
            GGML_ASSERT(bias_node->src[0] == mul_node);
            b = bias_node->src[1];
        }
        // Fused MMVF/MMVQ kernels index x_bias / gate_bias densely as F32 with no element stride.
        if (!b || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b)) {
            return nullptr;
        }
        return b;
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!up_bias || !gate_bias ||
                        !ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);
                fusion_data.retain_bf16_output = ggml_cuda_can_retain_glu_bf16(
                    cgraph, glu, ggml_cuda_info().devices[cuda_ctx->device].cc);

#if !defined(GGML_USE_HIP)
                if (up_n->src[3] == nullptr && gate_n->src[3] == nullptr &&
                        ggml_cuda_mul_mat_humming_fp8(*cuda_ctx, src0, src1, ids,
                        cgraph->nodes[glu_idx], &fusion_data)) {
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
#endif

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, gate_n->src[0])) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                // Keep the PP contractions unchanged, but combine their scalar
                // scales with SwiGLU instead of materializing two scaled arrays.
                if (!with_bias && src0->type == GGML_TYPE_NVFP4 &&
                        ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_BLACKWELL &&
                        up_n->ne[1] >= 128 && up_n->ne[2] == 1 && up_n->ne[3] == 1 &&
                        ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                        gate_n->type == GGML_TYPE_F32 && up_n->type == GGML_TYPE_F32 &&
                        glu->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(gate_n) && ggml_is_contiguous(up_n) &&
                        ggml_is_contiguous(gate_scale_n) && ggml_is_contiguous(up_scale_n) &&
                        ggml_is_contiguous(glu) &&
                        !ggml_cuda_tensors_overlap(gate_scale_n, up_scale_n) &&
                        !ggml_cuda_tensors_overlap(gate_scale_n, src1) &&
                        !ggml_cuda_tensors_overlap(up_scale_n, src1) &&
                        (!ggml_cuda_tensors_overlap(glu, gate_scale_n) || glu->data == gate_scale_n->data) &&
                        (!ggml_cuda_tensors_overlap(glu, up_scale_n) || glu->data == up_scale_n->data)) {
                    // The raw MM destinations may already be reusable by the
                    // other contraction. Use the scaled tensors' live storage.
                    ggml_tensor gate_tmp = *gate_n;
                    ggml_tensor up_tmp = *up_n;
                    gate_tmp.data = gate_scale_n->data;
                    up_tmp.data = up_scale_n->data;
                    ggml_cuda_mul_mat(*cuda_ctx, gate_tmp.src[0], src1, &gate_tmp);
                    ggml_cuda_mul_mat(*cuda_ctx, src0, src1, &up_tmp);
                    ggml_cuda_scaled_swiglu(*cuda_ctx,
                        static_cast<const float *>(gate_tmp.data), static_cast<const float *>(up_tmp.data),
                        static_cast<const float *>(gate_scale->data), static_cast<const float *>(up_scale->data),
                        static_cast<float *>(cgraph->nodes[glu_idx]->data), ggml_nelements(glu));
                    fused_mul_mat_vec = true;
                    fused_node_count = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!up_bias || !gate_bias)) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, gate_n->src[0])) {
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(*cuda_ctx, up_n, gate_n->src[0], gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n, gate_n->src[0])) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else {
            const ggml_op glu_ops[] = { op, op, GGML_OP_GLU };
            const int glu_out[] = { i + 2 };
            if (!ggml_can_fuse_subgraph(cgraph, i, 3, glu_ops, glu_out, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, glu_out, 1)) {
                continue;
            }

            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            const bool retain_bf16_output = ggml_cuda_can_retain_glu_bf16(
                cgraph, glu, ggml_cuda_info().devices[cuda_ctx->device].cc);
#if !defined(GGML_USE_HIP)
            if (retain_bf16_output && up->src[0]->type == GGML_TYPE_BF16 &&
                    gate->src[0]->type == GGML_TYPE_BF16) {
                cuda_ctx->bf16_glu_outputs.insert(glu);
            }
#endif
            if (ggml_cuda_mul_mat_int8_channel_swiglu(
                    *cuda_ctx, up, gate, src1, glu, retain_bf16_output)) {
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            // The generic fusion contract intentionally rejects scale-aware
            // MUL_MAT nodes. The INT8 path above owns that representation;
            // retain the existing predicate for every fallback below.
            if (!ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
                continue;
            }
#if !defined(GGML_USE_HIP)
            if (ggml_cuda_mul_mat_humming_fp8_block_swiglu(
                    *cuda_ctx, up, gate, src1, glu, retain_bf16_output)) {
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            ggml_cuda_mm_fusion_args_host marlin_fusion{};
            marlin_fusion.gate   = gate->src[0];
            marlin_fusion.glu_op = ggml_get_glu_op(glu);
            marlin_fusion.retain_bf16_output = retain_bf16_output;
            if (ggml_cuda_mul_mat_marlin_q4_a32(*cuda_ctx, src0, src1, ids, glu, &marlin_fusion) ||
                    ggml_cuda_mul_mat_marlin_q8_g128(*cuda_ctx, src0, src1, ids, glu, &marlin_fusion)) {
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

#endif
            if (ggml_cuda_should_fuse_mul_mat_vec_f(*cuda_ctx, up, gate->src[0], gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (op == GGML_OP_MUL_MAT_ID && !retain_bf16_output &&
                    ggml_mmid_window_n_local(up) == 0 && ggml_mmid_window_n_local(gate) == 0 &&
                    !cuda_ctx->is_retained_bf16_activation(src1) &&
                    gate->src[1] == src1 && gate->src[2] == ids) {
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                if (ggml_cuda_select_mmid_dispatch(up, cc) == ggml_cuda_mmid_dispatch::MMF &&
                        ggml_cuda_select_mmid_dispatch(gate, cc) == ggml_cuda_mmid_dispatch::MMF &&
                        !ggml_cuda_tensors_overlap(glu, src0) && !ggml_cuda_tensors_overlap(glu, gate->src[0]) &&
                        !ggml_cuda_tensors_overlap(glu, src1) && !ggml_cuda_tensors_overlap(glu, ids) &&
                        ggml_cuda_mul_mat_f_moe_gate_up_glu(*cuda_ctx, src0, gate->src[0], src1, ids,
                            ggml_get_glu_op(glu), ggml_get_op_params_f32(glu, 2), ggml_get_op_params_f32(glu, 3), glu)) {
                    fused_mul_mat_vec = true;
                    fused_node_count  = 3;
                    break;
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up, gate->src[0])) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
            const int64_t n_tokens = src1->ne[2];
            const bool use_mmvq = n_tokens <= MMVQ_MAX_BATCH_SIZE &&
                n_tokens <= get_mmvq_mmid_max_batch(src0->type, cc);
            if (op == GGML_OP_MUL_MAT_ID && cc == GGML_CUDA_CC_BLACKWELL && !use_mmvq &&
                    ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
                    ggml_cuda_select_mmid_dispatch(up, cc) == ggml_cuda_mmid_dispatch::MMQ &&
                    ggml_cuda_select_mmid_dispatch(gate, cc) == ggml_cuda_mmid_dispatch::MMQ) {
                ggml_cuda_mul_mat_q_pair(
                    *cuda_ctx, up->src[0], gate->src[0], src1, ids, up, gate);
                ggml_cuda_launch_zero_foreign_rows(ids, up,   0, (int32_t) up->src[0]->ne[2],   cuda_ctx->stream());
                ggml_cuda_launch_zero_foreign_rows(ids, gate, 0, (int32_t) gate->src[0]->ne[2], cuda_ctx->stream());
                ggml_cuda_op_swiglu(*cuda_ctx, glu);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

#if !defined(GGML_USE_HIP)
    // Block-scaled FP8 stores its weight-scale grid directly on MUL_MAT, so
    // there is no post-matmul MUL node to match. Retain the Humming BF16
    // projection through the recurrent reshape and residual/RMS boundary.
    {
        constexpr int n_ops = 5;
        const ggml_op ops[n_ops] = {
            GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_ADD,
            GGML_OP_RMS_NORM, GGML_OP_MUL,
        };
        const int out_nodes[] = { i + 2, i + 4 };
        if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 2)) {
            ggml_tensor * mm_node   = cgraph->nodes[i + 0];
            ggml_tensor * reshaped  = cgraph->nodes[i + 1];
            ggml_tensor * add_node  = cgraph->nodes[i + 2];
            ggml_tensor * rms_node  = cgraph->nodes[i + 3];
            ggml_tensor * norm_node = cgraph->nodes[i + 4];

            const ggml_tensor * residual = add_node->src[0] == reshaped ? add_node->src[1] :
                                           add_node->src[1] == reshaped ? add_node->src[0] : nullptr;
            const ggml_tensor * norm_weight = norm_node->src[0] == rms_node ? norm_node->src[1] :
                                              norm_node->src[1] == rms_node ? norm_node->src[0] : nullptr;
            const bool block_fp8 = mm_node->src[0]->type == GGML_TYPE_F8_E4M3 &&
                mm_node->src[2] != nullptr;
            // Marlin-repacked weights take the same residual + RMS epilogue.
            const bool marlin = mm_node->src[2] == nullptr &&
                ggml_cuda_marlin_owner_is_repacked(mm_node->src[0]);
            if ((block_fp8 || marlin) &&
                    reshaped->src[0] == mm_node && residual != nullptr &&
                    norm_weight != nullptr && rms_node->src[0] == add_node &&
                    residual->type == GGML_TYPE_F32 && norm_weight->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(residual) && ggml_is_contiguous(norm_weight) &&
                    ggml_is_contiguous(add_node) && ggml_is_contiguous(norm_node) &&
                    ggml_nelements(reshaped) == ggml_nelements(mm_node) &&
                    ggml_nelements(add_node) == ggml_nelements(mm_node) &&
                    ggml_nelements(rms_node) == ggml_nelements(mm_node) &&
                    ggml_nelements(norm_node) == ggml_nelements(mm_node) &&
                    ggml_nelements(norm_weight) == mm_node->src[0]->ne[1]) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.residual     = residual;
                fusion_data.residual_out = add_node;
                fusion_data.rms_weight   = norm_weight;
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const bool all_consumers_cached = ggml_cuda_all_consumers_use_cached_bf16(
                    cgraph, i + n_ops, norm_node, cc);
                // Marlin chains always write the F32 norm output: a consumer
                // outside the cached-BF16 predicate reads it (AWQ KLD 0.27
                // versus 0.009 without it), and at decode the write is tiny.
                fusion_data.materialize_rms_output = !all_consumers_cached || marlin;
                memcpy(&fusion_data.rms_eps, rms_node->op_params, sizeof(float));
                if (ggml_cuda_mul_mat_bf16_residual_rms(
                        *cuda_ctx, mm_node, residual, add_node, norm_weight,
                        norm_node, fusion_data.materialize_rms_output, fusion_data.rms_eps) ||
                    ggml_cuda_mul_mat_int8_channel_fused(
                        *cuda_ctx, mm_node->src[0], mm_node->src[1], mm_node->src[2],
                        norm_node, &fusion_data) ||
                    ggml_cuda_mul_mat_marlin_q4_a32(
                        *cuda_ctx, mm_node->src[0], mm_node->src[1], nullptr,
                        norm_node, &fusion_data) ||
                    ggml_cuda_mul_mat_marlin_q8_g128(
                        *cuda_ctx, mm_node->src[0], mm_node->src[1], nullptr,
                        norm_node, &fusion_data) ||
                    ggml_cuda_mul_mat_humming_fp8_block_fused(
                        *cuda_ctx, mm_node->src[0], mm_node->src[1], mm_node->src[2],
                        norm_node, &fusion_data)) {
                    return n_ops - 1;
                }
            }
        }
    }

    // Dense block-scaled projection + residual add + RMS norm. This mirrors
    // the channel-scaled Humming epilogue below, without a post-matmul scale.
    {
        constexpr int n_ops = 4;
        const ggml_op ops[n_ops] = {
            GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL,
        };
        const int out_nodes[] = { i + 1, i + 3 };
        if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 2)) {
            ggml_tensor * mm_node   = cgraph->nodes[i + 0];
            ggml_tensor * add_node  = cgraph->nodes[i + 1];
            ggml_tensor * rms_node  = cgraph->nodes[i + 2];
            ggml_tensor * norm_node = cgraph->nodes[i + 3];

            const ggml_tensor * residual = add_node->src[0] == mm_node ? add_node->src[1] :
                                           add_node->src[1] == mm_node ? add_node->src[0] : nullptr;
            const ggml_tensor * norm_weight = norm_node->src[0] == rms_node ? norm_node->src[1] :
                                              norm_node->src[1] == rms_node ? norm_node->src[0] : nullptr;
            const bool block_fp8 = mm_node->src[0]->type == GGML_TYPE_F8_E4M3 &&
                mm_node->src[2] != nullptr;
            // Marlin-repacked weights take the same residual + RMS epilogue.
            const bool marlin = mm_node->src[2] == nullptr &&
                ggml_cuda_marlin_owner_is_repacked(mm_node->src[0]);
            if ((block_fp8 || marlin) &&
                    residual != nullptr && norm_weight != nullptr &&
                    rms_node->src[0] == add_node && residual->type == GGML_TYPE_F32 &&
                    norm_weight->type == GGML_TYPE_F32 && ggml_is_contiguous(residual) &&
                    ggml_is_contiguous(norm_weight) && ggml_is_contiguous(add_node) &&
                    ggml_is_contiguous(norm_node) &&
                    ggml_nelements(norm_weight) == mm_node->src[0]->ne[1] &&
                    ggml_are_same_shape(mm_node, add_node) &&
                    ggml_are_same_shape(add_node, rms_node) &&
                    ggml_are_same_shape(rms_node, norm_node)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.residual     = residual;
                fusion_data.residual_out = add_node;
                fusion_data.rms_weight   = norm_weight;
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const bool all_consumers_cached = ggml_cuda_all_consumers_use_cached_bf16(
                    cgraph, i + n_ops, norm_node, cc);
                // Marlin chains always write the F32 norm output: a consumer
                // outside the cached-BF16 predicate reads it (AWQ KLD 0.27
                // versus 0.009 without it), and at decode the write is tiny.
                fusion_data.materialize_rms_output = !all_consumers_cached || marlin;
                memcpy(&fusion_data.rms_eps, rms_node->op_params, sizeof(float));
                if (ggml_cuda_mul_mat_bf16_residual_rms(
                        *cuda_ctx, mm_node, residual, add_node, norm_weight,
                        norm_node, fusion_data.materialize_rms_output, fusion_data.rms_eps) ||
                    ggml_cuda_mul_mat_int8_channel_fused(
                        *cuda_ctx, mm_node->src[0], mm_node->src[1], mm_node->src[2],
                        norm_node, &fusion_data) ||
                    ggml_cuda_mul_mat_marlin_q4_a32(
                        *cuda_ctx, mm_node->src[0], mm_node->src[1], nullptr,
                        norm_node, &fusion_data) ||
                    ggml_cuda_mul_mat_marlin_q8_g128(
                        *cuda_ctx, mm_node->src[0], mm_node->src[1], nullptr,
                        norm_node, &fusion_data) ||
                    ggml_cuda_mul_mat_humming_fp8_block_fused(
                        *cuda_ctx, mm_node->src[0], mm_node->src[1], mm_node->src[2],
                        norm_node, &fusion_data)) {
                    return n_ops - 1;
                }
            }
        }
    }

    // Recurrent output projections reshape their scaled result before the
    // residual boundary. The reshape is metadata-only, so retain the Humming
    // BF16 result through residual+RMS just as for the adjacent dense form.
    {
        constexpr int n_ops = 6;
        const ggml_op ops[n_ops] = {
            GGML_OP_MUL_MAT, GGML_OP_MUL, GGML_OP_RESHAPE,
            GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL,
        };
        const int out_nodes[] = { i + 3, i + 5 };
        if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 2)) {
            ggml_tensor * mm_node    = cgraph->nodes[i + 0];
            ggml_tensor * scale_node = cgraph->nodes[i + 1];
            ggml_tensor * reshaped   = cgraph->nodes[i + 2];
            ggml_tensor * add_node   = cgraph->nodes[i + 3];
            ggml_tensor * rms_node   = cgraph->nodes[i + 4];
            ggml_tensor * norm_node  = cgraph->nodes[i + 5];

            const ggml_tensor * scale = get_mul_mat_scale(scale_node, mm_node);
            const ggml_tensor * residual = add_node->src[0] == reshaped ? add_node->src[1] :
                                           add_node->src[1] == reshaped ? add_node->src[0] : nullptr;
            const ggml_tensor * norm_weight = norm_node->src[0] == rms_node ? norm_node->src[1] :
                                              norm_node->src[1] == rms_node ? norm_node->src[0] : nullptr;
            if (scale != nullptr && reshaped->src[0] == scale_node && residual != nullptr &&
                    norm_weight != nullptr && rms_node->src[0] == add_node &&
                    mm_node->src[0]->type == GGML_TYPE_F8_E4M3 &&
                    mm_node->src[2] == nullptr && mm_node->src[3] == nullptr &&
                    residual->type == GGML_TYPE_F32 && norm_weight->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(residual) && ggml_is_contiguous(norm_weight) &&
                    ggml_is_contiguous(add_node) && ggml_is_contiguous(norm_node) &&
                    ggml_nelements(reshaped) == ggml_nelements(scale_node) &&
                    ggml_nelements(add_node) == ggml_nelements(scale_node) &&
                    ggml_nelements(rms_node) == ggml_nelements(scale_node) &&
                    ggml_nelements(norm_node) == ggml_nelements(scale_node) &&
                    ggml_nelements(norm_weight) == mm_node->src[0]->ne[1]) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.x_scale      = scale;
                fusion_data.residual     = residual;
                fusion_data.residual_out = add_node;
                fusion_data.rms_weight   = norm_weight;
                memcpy(&fusion_data.rms_eps, rms_node->op_params, sizeof(float));
                if (ggml_cuda_mul_mat_humming_fp8(*cuda_ctx, mm_node->src[0], mm_node->src[1],
                                                  nullptr, norm_node, &fusion_data)) {
                    return n_ops - 1;
                }
            }
        }
    }

    // Dense projection + scale + residual add + RMS norm + norm weight. Humming
    // can keep its BF16 accumulator output through the residual/norm epilogue,
    // while still materializing the two F32 graph outputs required by other
    // consumers. A persistent BF16 copy of the normalized output is reused by
    // all following Humming projections.
    {
        constexpr int n_ops = 5;
        const ggml_op ops[n_ops] = {
            GGML_OP_MUL_MAT, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL,
        };
        const int out_nodes[] = { i + 2, i + 4 };
        // This fusion launches the projection and epilogue in stream order.
        // The epilogue reads each residual row, synchronizes that row's block,
        // and only then writes its normalized result, so the scheduler's usual
        // in-place reuse of residual/source storage is safe here. The generic
        // memory-range guard rejects that valid reuse because it assumes a
        // single kernel with unordered input/output access.
        if (ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 2)) {
            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = cgraph->nodes[i + 1];
            ggml_tensor * add_node   = cgraph->nodes[i + 2];
            ggml_tensor * rms_node   = cgraph->nodes[i + 3];
            ggml_tensor * norm_node  = cgraph->nodes[i + 4];

            const ggml_tensor * scale = get_mul_mat_scale(scale_node, mm_node);
            const ggml_tensor * residual = add_node->src[0] == scale_node ? add_node->src[1] :
                                           add_node->src[1] == scale_node ? add_node->src[0] : nullptr;
            const ggml_tensor * norm_weight = norm_node->src[0] == rms_node ? norm_node->src[1] :
                                              norm_node->src[1] == rms_node ? norm_node->src[0] : nullptr;
            if (scale != nullptr && residual != nullptr && norm_weight != nullptr &&
                    mm_node->src[2] == nullptr && mm_node->src[3] == nullptr &&
                    rms_node->src[0] == add_node &&
                    residual->type == GGML_TYPE_F32 && norm_weight->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(residual) && ggml_is_contiguous(norm_weight) &&
                    ggml_nelements(norm_weight) == mm_node->src[0]->ne[1] &&
                    ggml_are_same_shape(scale_node, add_node) &&
                    ggml_are_same_shape(add_node, rms_node) &&
                    ggml_are_same_shape(rms_node, norm_node)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.x_scale      = scale;
                fusion_data.residual     = residual;
                fusion_data.residual_out = add_node;
                fusion_data.rms_weight   = norm_weight;
                memcpy(&fusion_data.rms_eps, rms_node->op_params, sizeof(float));

                const ggml_tensor * src0 = mm_node->src[0];
                const ggml_tensor * src1 = mm_node->src[1];
                if (ggml_cuda_mul_mat_humming_fp8(*cuda_ctx, src0, src1, nullptr, norm_node, &fusion_data)) {
                    return n_ops - 1;
                }
            }
        }
    }

    // Canonical NVFP4 decode can publish its scaled F32 result directly into
    // the residual. Keep the scale rounding boundary inside the MMVQ epilogue.
    if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_NVFP4 &&
            ggml_cuda_info().devices[cuda_ctx->device].cc == GGML_CUDA_CC_BLACKWELL &&
            ggml_cuda_should_fuse_mul_mat_vec_q(node)) {
        const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_MUL, GGML_OP_ADD };
        const int output = i + 2;
        if (ggml_can_fuse_subgraph(cgraph, i, 3, ops, &output, 1)) {
            ggml_tensor * scaled = cgraph->nodes[i + 1];
            ggml_tensor * add = cgraph->nodes[output];
            const ggml_tensor * scale = get_mul_mat_scale(scaled, node);
            const ggml_tensor * residual = add->src[0] == scaled ? add->src[1] :
                add->src[1] == scaled ? add->src[0] : nullptr;
            if (scale && scale->type == GGML_TYPE_F32 && ggml_nelements(scale) == 1 &&
                    residual && residual->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 &&
                    ggml_is_contiguous(residual) && ggml_is_contiguous(add) &&
                    ggml_are_same_shape(residual, add) && ggml_are_same_shape(node, add) &&
                    (!ggml_cuda_tensors_overlap(add, residual) || add->data == residual->data) &&
                    !ggml_cuda_tensors_overlap(add, node->src[0]) &&
                    !ggml_cuda_tensors_overlap(add, node->src[1]) &&
                    !ggml_cuda_tensors_overlap(add, scale)) {
                ggml_cuda_mm_fusion_args_host fusion{};
                fusion.x_scale = scale;
                fusion.residual = residual;
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, node->src[0], node->src[1], nullptr, add, &fusion);
                return 2;
            }
        }
    }

#endif
    // KDA decay gate MUL_MAT -> ADD -> MUL -> SCALE -> SIGMOID -> SCALE, plus an f16 MUL_MAT right after it
    if (node->op == GGML_OP_MUL_MAT && ggml_cuda_mul_mat_vec_f16_kda_gate_supported(node)) {
        const ggml_op chain_ops[] = { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_MUL, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL_MAT };
        constexpr int max_nodes = 16;
        int idxs[max_nodes];
        ggml_op ops[max_nodes];
        ggml_tensor * chain[7];
        int end[7]; // subgraph size up to and including chain[k]
        int n = 0;
        int n_chain = 0;
        for (int j = i; j < cgraph->n_nodes && n < max_nodes && n_chain < 7; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            const bool view = ggml_cuda_is_view_or_noop(t);
            if (!view && t->op != chain_ops[n_chain]) {
                break;
            }
            idxs[n] = j;
            ops[n++] = t->op;
            if (!view) {
                chain[n_chain] = t;
                end[n_chain++] = n;
            }
        }
        if (n_chain >= 6) {
            ggml_tensor * add = chain[1];
            ggml_tensor * mul = chain[2];
            ggml_tensor * g1  = chain[5];
            const ggml_tensor * x    = node->src[1];
            const ggml_tensor * bias = add->src[0] == node ? add->src[1] : add->src[1] == node ? add->src[0] : nullptr;
            const ggml_tensor * a    = mul->src[1];
            const int64_t rows = node->ne[0];
            const ggml_tensor * gate_in = mul->src[0];
            // the gate may be viewed per head, but only as an in-place reshape of the whole ADD
            const bool gate_in_ok = gate_in == add || (gate_in->view_src == add && gate_in->view_offs == 0 &&
                ggml_is_contiguous(gate_in) && ggml_nelements(gate_in) == ggml_nelements(add));
            const bool ok = bias && bias->type == GGML_TYPE_F32 && ggml_is_contiguous(bias) && ggml_nelements(bias) == rows &&
                add->type == GGML_TYPE_F32 && ggml_are_same_shape(add, node) && ggml_is_contiguous(add) &&
                gate_in_ok && mul->type == GGML_TYPE_F32 &&
                a->type == GGML_TYPE_F32 && ggml_is_contiguous(a) && a->ne[0] == 1 && ggml_nelements(a) == a->ne[1] &&
                mul->ne[1] == a->ne[1] && mul->ne[0] * a->ne[1] == rows &&
                chain[3]->src[0] == mul && chain[3]->type == GGML_TYPE_F32 &&
                ggml_get_unary_op(chain[4]) == GGML_UNARY_OP_SIGMOID && chain[4]->src[0] == chain[3] &&
                chain[4]->type == GGML_TYPE_F32 &&
                g1->src[0] == chain[4] && g1->type == GGML_TYPE_F32 && ggml_is_contiguous(g1) &&
                ggml_nelements(g1) == ggml_nelements(node) &&
                !ggml_cuda_tensors_overlap(g1, x) && !ggml_cuda_tensors_overlap(g1, bias) && !ggml_cuda_tensors_overlap(g1, a);
            // the gate intermediates are never materialized, so the second product must not read them
            const auto from_gate = [&](const ggml_tensor * t) {
                for (int k = 0; k < end[5]; ++k) {
                    if (t == cgraph->nodes[idxs[k]] || t->view_src == cgraph->nodes[idxs[k]]) {
                        return true;
                    }
                }
                return false;
            };
            ggml_tensor * mm2 = n_chain == 7 ? chain[6] : nullptr;
            if (mm2 && !(ggml_cuda_mul_mat_vec_f16_kda_gate_supported(mm2) && mm2->ne[1] == node->ne[1] &&
                    !from_gate(mm2->src[0]) && !from_gate(mm2->src[1]) &&
                    mm2->src[0]->ne[0] == node->src[0]->ne[0] &&
                    !ggml_cuda_tensors_overlap(g1, mm2->src[1]) && !ggml_cuda_tensors_overlap(mm2, mm2->src[1]) &&
                    !ggml_cuda_tensors_overlap(mm2, x) && !ggml_cuda_tensors_overlap(mm2, bias) &&
                    !ggml_cuda_tensors_overlap(mm2, a) && !ggml_cuda_tensors_overlap(mm2, g1))) {
                mm2 = nullptr;
            }
            const int count = end[mm2 ? 6 : 5];
            const int outputs[2] = { idxs[end[5] - 1], mm2 ? idxs[end[6] - 1] : -1 };
            if (ok && ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, outputs, mm2 ? 2 : 1)) {
                ggml_cuda_mul_mat_vec_f16_kda_gate(*cuda_ctx, node, bias, a, chain[3], g1, mm2);
                return idxs[count - 1] - i;
            }
        }
    }

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        for (const bool with_bias : { false, true }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias))) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

#if !defined(GGML_USE_HIP)
            if (mm_node->src[3] == nullptr &&
                    ggml_cuda_mul_mat_humming_fp8(*cuda_ctx, src0, src1, ids, out_node, &fusion_data)) {
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
#endif

            if (op == GGML_OP_MUL_MAT_ID && !with_bias && src0->type == GGML_TYPE_NVFP4 &&
                    mm_node->src[3] == nullptr && !cuda_ctx->is_retained_bf16_activation(src1) &&
                    ggml_mmid_window_n_local(mm_node) == 0 && !ggml_moe_cpu_share_merge(mm_node).skip &&
                    i + n_ops < fuse_end) {
                const int red_start = ggml_cuda_next_non_view(cgraph, i + n_ops, fuse_end);
                bool views_ok = red_start < fuse_end;
                for (int v = i + n_ops; views_ok && v < red_start; ++v) {
                    const ggml_tensor * vn = cgraph->nodes[v];
                    if (vn->src[0] == scale_node || vn->view_src == scale_node) {
                        views_ok = false;
                    }
                }
                ggml_cuda_moe_weighted_reduction_match red_match;
                if (views_ok && ggml_cuda_match_moe_weighted_reduction(cgraph, red_start, red_match) &&
                        red_match.experts == scale_node && red_match.expert_scale == nullptr &&
                        red_start + red_match.node_count <= fuse_end) {
                    int end_idx = red_start + red_match.node_count;
                    ggml_tensor * cur_out = red_match.dst;
                    const ggml_tensor * shgate_w = nullptr;
                    const ggml_tensor * shgate_x = nullptr;
                    const ggml_tensor * shexp_out = nullptr;
                    const ggml_tensor * hc_res = nullptr;
                    const ggml_tensor * hc_inj = nullptr;
                    float hc_inj_scale = 0.0f;

                    auto can_fuse_span = [&](int cand_end) -> bool {
                        const int span = cand_end - i;
                        if (span <= 0 || span > 31 || cand_end > fuse_end) {
                            return false;
                        }
                        ggml_op span_ops[31];
                        for (int k = 0; k < span; ++k) {
                            span_ops[k] = cgraph->nodes[i + k]->op;
                        }
                        const int out_i = cand_end - 1;
                        return ggml_can_fuse_subgraph(cgraph, i, span, span_ops, &out_i, 1);
                    };

                    if (can_fuse_span(end_idx)) {
                        if (end_idx + 4 <= fuse_end && can_fuse_span(end_idx + 4)) {
                            const ggml_tensor * sh_mm  = cgraph->nodes[end_idx + 0];
                            const ggml_tensor * sh_sig = cgraph->nodes[end_idx + 1];
                            const ggml_tensor * sh_mul = cgraph->nodes[end_idx + 2];
                            ggml_tensor       * sh_add = cgraph->nodes[end_idx + 3];
                            if (sh_mm->op == GGML_OP_MUL_MAT && sh_mm->src[0] &&
                                    (sh_mm->src[0]->type == GGML_TYPE_BF16 || sh_mm->src[0]->type == GGML_TYPE_F32) &&
                                    sh_mm->src[0]->ne[1] == 1 && sh_mm->src[2] == nullptr && sh_mm->src[3] == nullptr &&
                                    ggml_get_op_params_i32(sh_mm, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
                                    !ggml_cuda_mul_mat_bad_padding_clear(sh_mm->src[0]) &&
                                    !cuda_ctx->is_retained_bf16_activation(sh_mm->src[1]) &&
                                    sh_sig->op == GGML_OP_UNARY && ggml_get_unary_op(sh_sig) == GGML_UNARY_OP_SIGMOID &&
                                    sh_sig->src[0] == sh_mm &&
                                    sh_mul->op == GGML_OP_MUL && (sh_mul->src[0] == sh_sig || sh_mul->src[1] == sh_sig) &&
                                    sh_add->op == GGML_OP_ADD &&
                                    ((sh_add->src[0] == cur_out && sh_add->src[1] == sh_mul) ||
                                     (sh_add->src[1] == cur_out && sh_add->src[0] == sh_mul))) {
                                const ggml_tensor * cand_shexp = (sh_mul->src[0] == sh_sig) ? sh_mul->src[1] : sh_mul->src[0];
                                bool act_prec_ok = true;
                                if (sh_mm->src[0]->type == GGML_TYPE_BF16) {
                                    const auto & dev_info = ggml_cuda_info().devices[cuda_ctx->device];
                                    act_prec_ok = ggml_cuda_bf16_standalone_act_type(dev_info.cc, dev_info.warp_size, sh_mm) == GGML_TYPE_F32;
                                }
                                if (act_prec_ok &&
                                        !ggml_cuda_tensor_produced_in_range(cgraph, i, end_idx + 4 - i, cand_shexp) &&
                                        !ggml_cuda_tensor_produced_in_range(cgraph, i, end_idx + 4 - i, sh_mm->src[0]) &&
                                        !ggml_cuda_tensor_produced_in_range(cgraph, i, end_idx + 4 - i, sh_mm->src[1]) &&
                                        !ggml_cuda_tensors_overlap(sh_add, src0) &&
                                        !ggml_cuda_tensors_overlap(sh_add, src1) &&
                                        !ggml_cuda_tensors_overlap(sh_add, ids) &&
                                        !ggml_cuda_tensors_overlap(sh_add, scale) &&
                                        !ggml_cuda_tensors_overlap(sh_add, red_match.weights) &&
                                        !ggml_cuda_tensors_overlap(sh_add, sh_mm->src[0]) &&
                                        !ggml_cuda_tensors_overlap(sh_add, sh_mm->src[1]) &&
                                        (!ggml_cuda_tensors_overlap(sh_add, cand_shexp) || sh_add->data == cand_shexp->data)) {
                                    shgate_w  = sh_mm->src[0];
                                    shgate_x  = sh_mm->src[1];
                                    shexp_out = cand_shexp;
                                    cur_out   = sh_add;
                                    end_idx  += 4;
                                }
                            }
                        }

                        if (end_idx + 1 <= fuse_end && can_fuse_span(end_idx + 1)) {
                            ggml_tensor * hc_node = cgraph->nodes[end_idx];
                            if (hc_node->op == GGML_OP_DSV4_HC_POST &&
                                    hc_node->src[0] == cur_out && hc_node->src[1] != nullptr &&
                                    hc_node->src[2] != nullptr && hc_node->src[3] == nullptr &&
                                    ggml_get_op_params_i32(hc_node, 0) != 0 &&
                                    !ggml_cuda_tensor_produced_in_range(cgraph, i, end_idx + 1 - i, hc_node->src[1]) &&
                                    !ggml_cuda_tensor_produced_in_range(cgraph, i, end_idx + 1 - i, hc_node->src[2])) {
                                const bool hc_mem_ok =
                                    !ggml_cuda_tensors_overlap(hc_node, src0) &&
                                    !ggml_cuda_tensors_overlap(hc_node, src1) &&
                                    !ggml_cuda_tensors_overlap(hc_node, ids) &&
                                    !ggml_cuda_tensors_overlap(hc_node, scale) &&
                                    !ggml_cuda_tensors_overlap(hc_node, red_match.weights) &&
                                    (!shgate_w  || !ggml_cuda_tensors_overlap(hc_node, shgate_w)) &&
                                    (!shgate_x  || !ggml_cuda_tensors_overlap(hc_node, shgate_x)) &&
                                    (!shexp_out || !ggml_cuda_tensors_overlap(hc_node, shexp_out)) &&
                                    !ggml_cuda_tensors_overlap(hc_node, hc_node->src[2]) &&
                                    (!ggml_cuda_tensors_overlap(hc_node, hc_node->src[1]) || hc_node->data == hc_node->src[1]->data);
                                if (hc_mem_ok) {
                                    hc_res       = hc_node->src[1];
                                    hc_inj       = hc_node->src[2];
                                    hc_inj_scale = ggml_get_op_params_f32(hc_node, 1);
                                    cur_out      = hc_node;
                                    end_idx     += 1;
                                }
                            }
                        }

                        const bool mem_ok =
                            !ggml_cuda_tensors_overlap(cur_out, src0) &&
                            !ggml_cuda_tensors_overlap(cur_out, src1) &&
                            !ggml_cuda_tensors_overlap(cur_out, ids) &&
                            !ggml_cuda_tensors_overlap(cur_out, scale) &&
                            !ggml_cuda_tensors_overlap(cur_out, red_match.weights) &&
                            (!shgate_w  || !ggml_cuda_tensors_overlap(cur_out, shgate_w)) &&
                            (!shgate_x  || !ggml_cuda_tensors_overlap(cur_out, shgate_x)) &&
                            (!shexp_out || !ggml_cuda_tensors_overlap(cur_out, shexp_out) ||
                                (!hc_res && cur_out->data == shexp_out->data)) &&
                            (!hc_inj    || !ggml_cuda_tensors_overlap(cur_out, hc_inj)) &&
                            (!hc_res    || !ggml_cuda_tensors_overlap(cur_out, hc_res) || cur_out->data == hc_res->data);

                        const ggml_tensor * prev_gemv = cuda_ctx->prev_nvfp4_moe_gemv_dst;
                        const bool preload_before_sync =
                            prev_gemv != nullptr &&
                            (prev_gemv == src1 || (src1->view_src != nullptr && prev_gemv == src1->view_src)) &&
                            ggml_cuda_tensor_is_immutable_weights(src0) &&
                            (!scale || ggml_cuda_tensor_is_immutable_weights(scale)) &&
                            (!shgate_w || ggml_cuda_tensor_is_immutable_weights(shgate_w)) &&
                            !ggml_cuda_tensors_overlap(prev_gemv, ids) &&
                            !ggml_cuda_tensors_overlap(prev_gemv, red_match.weights) &&
                            (!shgate_x  || !ggml_cuda_tensors_overlap(prev_gemv, shgate_x)) &&
                            (!shexp_out || !ggml_cuda_tensors_overlap(prev_gemv, shexp_out)) &&
                            (!hc_res    || !ggml_cuda_tensors_overlap(prev_gemv, hc_res)) &&
                            (!hc_inj    || !ggml_cuda_tensors_overlap(prev_gemv, hc_inj));

                        if (mem_ok && ggml_cuda_nvfp4_moe_down_reduce(
                                *cuda_ctx, src0, src1, ids, scale, red_match.weights,
                                shgate_w, shgate_x, shexp_out, hc_res, hc_inj, hc_inj_scale, cur_out,
                                preload_before_sync)) {
                            fused_mul_mat_vec = true;
                            fused_node_count  = end_idx - i;
                            break;
                        }
                    }
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias_tensor)) {
            continue;
        }
        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(*cuda_ctx, mm_node)) {
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // Fused BF16 MUL_MAT (T=1..8) [+ optional RESHAPE] -> DSV4_HC_POST inject epilogue.
    if (node->op == GGML_OP_MUL_MAT && node->src[0] && node->src[1] &&
            node->src[0]->type == GGML_TYPE_BF16 && node->src[1]->type == GGML_TYPE_F32 &&
            node->src[2] == nullptr && node->src[3] == nullptr &&
            node->src[1]->ne[1] >= 1 && node->src[1]->ne[1] <= 8 &&
            node->src[1]->ne[2] == 1 && node->src[1]->ne[3] == 1 &&
            ggml_get_op_params_i32(node, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
            !ggml_cuda_mul_mat_bad_padding_clear(node->src[0]) &&
            !cuda_ctx->is_retained_bf16_activation(node->src[1])) {
        const auto & dev_info = ggml_cuda_info().devices[cuda_ctx->device];
        if (ggml_cuda_bf16_standalone_act_type(dev_info.cc, dev_info.warp_size, node) == GGML_TYPE_F32) {
            const int hc_idx = ggml_cuda_next_non_view(cgraph, i + 1, fuse_end);
            const int span   = hc_idx - i + 1;
            if (hc_idx < fuse_end && span >= 2 && span <= 3) {
                ggml_tensor * hc_node = cgraph->nodes[hc_idx];
                ggml_tensor * prev_t  = cgraph->nodes[hc_idx - 1];
                bool view_ok = (hc_idx == i + 1) ||
                    (prev_t->op == GGML_OP_RESHAPE && prev_t->src[0] == node && ggml_is_contiguous(prev_t));
                if (view_ok && hc_node->op == GGML_OP_DSV4_HC_POST &&
                        hc_node->src[0] == prev_t && hc_node->src[1] != nullptr &&
                        hc_node->src[2] != nullptr && hc_node->src[3] == nullptr &&
                        ggml_get_op_params_i32(hc_node, 0) != 0) {
                    ggml_op ops[3];
                    for (int k = 0; k < span; ++k) {
                        ops[k] = cgraph->nodes[i + k]->op;
                    }
                    const int out_i = hc_idx;
                    const ggml_tensor * src0   = node->src[0];
                    const ggml_tensor * src1   = node->src[1];
                    const ggml_tensor * hc_res = hc_node->src[1];
                    const ggml_tensor * hc_inj = hc_node->src[2];
                    if (ggml_can_fuse_subgraph(cgraph, i, span, ops, &out_i, 1) &&
                            !ggml_cuda_tensors_overlap(hc_node, src0) &&
                            !ggml_cuda_tensors_overlap(hc_node, src1) &&
                            !ggml_cuda_tensors_overlap(hc_node, hc_inj) &&
                            (!ggml_cuda_tensors_overlap(hc_node, hc_res) || hc_node->data == hc_res->data) &&
                            ggml_cuda_mul_mat_vec_bf16_hc_post(*cuda_ctx, src0, src1, hc_res, hc_inj,
                                ggml_get_op_params_f32(hc_node, 1), hc_node)) {
                        return span - 1;
                    }
                }
            }
        }
    }

    // Fused lm_head MUL_MAT (F16/BF16, T<=8, nrows>=16384) + softcap (SCALE -> TANH -> SCALE):
    // eliminates full-vocab 2x DRAM pass of softcap_f32 on both Target and Draft.
    if (node->op == GGML_OP_MUL_MAT && i + 3 < cgraph->n_nodes &&
            node->src[0] && node->src[1] &&
            (node->src[0]->type == GGML_TYPE_BF16 || node->src[0]->type == GGML_TYPE_F16) &&
            node->src[0]->ne[1] >= 16384 &&
            node->src[1]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
            !cuda_ctx->is_retained_bf16_activation(node->src[1])) {
        const ggml_tensor * sc1  = cgraph->nodes[i + 1];
        const ggml_tensor * th   = cgraph->nodes[i + 2];
        ggml_tensor       * sc2  = cgraph->nodes[i + 3];
        const ggml_op ops4[] = { GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE };
        const int out_idx = i + 3;
        if (sc1->op == GGML_OP_SCALE && th->op == GGML_OP_UNARY && sc2->op == GGML_OP_SCALE &&
                sc1->src[0] == node && th->src[0] == sc1 && sc2->src[0] == th &&
                ggml_get_unary_op(th) == GGML_UNARY_OP_TANH &&
                ggml_get_op_params_f32(sc1, 1) == 0.0f && ggml_get_op_params_f32(sc2, 1) == 0.0f &&
                !ggml_cuda_tensors_overlap(sc2, node->src[0]) &&
                !ggml_cuda_tensors_overlap(sc2, node->src[1]) &&
                ggml_can_fuse_subgraph(cgraph, i, 4, ops4, &out_idx, 1)) {
            const float s1 = ggml_get_op_params_f32(sc1, 0);
            const float s2 = ggml_get_op_params_f32(sc2, 0);
            const auto & dev_info = ggml_cuda_info().devices[cuda_ctx->device];
            const ggml_type act_t = ggml_cuda_bf16_standalone_act_type(dev_info.cc, dev_info.warp_size, node);
            if (act_t != GGML_TYPE_F16 &&
                    ggml_cuda_mul_mat_vec_f_softcap(*cuda_ctx, node->src[0], node->src[1], sc2, s1, s2, act_t == GGML_TYPE_BF16)) {
                return 3;
            }
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 3], nullptr);
        return 3;
    }

    // Gated RMS normalization: preserve the original per-row reduction and
    // F32 roundings, but avoid materializing the two intermediate products.
    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes) {
        int unary_idx = i + 2;
        while (unary_idx < cgraph->n_nodes &&
                (cgraph->nodes[unary_idx]->op == GGML_OP_VIEW ||
                 cgraph->nodes[unary_idx]->op == GGML_OP_RESHAPE)) {
            ++unary_idx;
        }
        const int indices[] = {i, i + 1, unary_idx, unary_idx + 1};
        const ggml_op ops[] = {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL};
        const int outputs[] = {unary_idx + 1};
        if (unary_idx + 1 < cgraph->n_nodes && ggml_can_fuse_subgraph_ext(cgraph, indices, 4, ops, outputs, 1)) {
            ggml_tensor * norm = cgraph->nodes[i + 1];
            ggml_tensor * unary = cgraph->nodes[unary_idx];
            ggml_tensor * dst = cgraph->nodes[unary_idx + 1];
            const ggml_tensor * x = node->src[0];
            const ggml_tensor * gamma = norm->src[1];
            const ggml_tensor * gate = unary->src[0];
            if (norm->src[0] == node && dst->src[0] == norm && dst->src[1] == unary &&
                    (ggml_get_unary_op(unary) == GGML_UNARY_OP_SILU || ggml_get_unary_op(unary) == GGML_UNARY_OP_SIGMOID) &&
                    x->type == GGML_TYPE_F32 && gamma->type == GGML_TYPE_F32 &&
                    gate->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                    (x->ne[0] == 256 || x->ne[0] == 128) &&
                    // Verification preserves token/sequence axes around the
                    // contiguous normalization rows. Keep the measured small-
                    // batch extension on SM86; other shapes use existing paths.
                    ((x->ne[2] == 1 && x->ne[3] == 1) ||
                     (ggml_cuda_info().devices[cuda_ctx->device].cc == 860 &&
                      x->ne[2] <= 13 && x->ne[3] <= 4)) &&
                    ggml_are_same_shape(x, gate) && ggml_are_same_shape(x, dst) &&
                    ggml_is_contiguous(x) && ggml_is_contiguous(dst) &&
                    ggml_is_contiguous(gamma) && gamma->ne[0] == x->ne[0] &&
                    ggml_nelements(gamma) == x->ne[0] &&
                    gate->nb[0] == sizeof(float) &&
                    (!ggml_cuda_tensors_overlap(dst, x) || dst->data == x->data) &&
                    !ggml_cuda_tensors_overlap(dst, gamma) &&
                    (!ggml_cuda_tensors_overlap(dst, gate) ||
                     (dst->data == gate->data && ggml_is_contiguous(gate)))) {
                const ggml_tensor * bf16_activation = nullptr;
#if !defined(GGML_USE_HIP)
                // Unlike the separate unary kernel, this fusion reads x, not
                // the intermediate normalized tensor sharing dst's allocation.
                // Compact writes remain forbidden if they overlap a real input.
                if (!(dst->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                        !ggml_cuda_tensors_overlap(dst, x) && !ggml_cuda_tensors_overlap(dst, gate)) {
                    bf16_activation = ggml_cuda_find_bf16_projection_input(
                        cgraph, dst, ggml_cuda_info().devices[cuda_ctx->device].cc);
                }
#endif
                ggml_cuda_op_rms_norm_silu(*cuda_ctx, node, gamma, gate, dst, bf16_activation,
                    ggml_get_unary_op(unary) == GGML_UNARY_OP_SIGMOID);
                return unary_idx + 1 - i;
            }
        }
    }

    if (node->op == GGML_OP_ADD) {
        const int n_fused = ggml_cuda_try_fuse_kpool_pool(*cuda_ctx, cgraph, i);
        if (n_fused) {
            return n_fused;
        }
    }

    if (node->op == GGML_OP_FILL) {
        const int n_fused = ggml_cuda_try_fuse_sel_mask(*cuda_ctx, cgraph, i);
        if (n_fused) {
            return n_fused;
        }
    }

    if (node->op == GGML_OP_CONCAT) {
        const int n_fused = ggml_cuda_try_fuse_set_rows_concat(*cuda_ctx, cgraph, i);
        if (n_fused) {
            return n_fused;
        }
    }

    if (node->op == GGML_OP_TOP_K) {
        const int n_fused = ggml_cuda_try_fuse_dsa_topk(*cuda_ctx, cgraph, i);
        if (n_fused) {
            return n_fused;
        }
    }

    // LayerNorm with a per-column weight and bias.
    if (node->op == GGML_OP_NORM && ggml_can_fuse(cgraph, i, { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD })) {
        ggml_tensor * mul = cgraph->nodes[i + 1];
        ggml_tensor * add = cgraph->nodes[i + 2];
        const auto is_col_vector = [node](const ggml_tensor * t) {
            return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[0] == node->ne[0] && ggml_nelements(t) == t->ne[0];
        };
        const int out_node = i + 2;
        if (node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                mul->src[0] == node && is_col_vector(mul->src[1]) && mul->type == GGML_TYPE_F32 &&
                add->src[0] == mul && is_col_vector(add->src[1]) && add->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(node, add) && ggml_is_contiguous(add) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, &out_node, 1)) {
            ggml_cuda_op_norm(*cuda_ctx, node, mul->src[1], add->src[1], add);
            return 2;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        ggml_tensor * mul = cgraph->nodes[i + 1];
        bool retain_bf16 = false;
#if !defined(GGML_USE_HIP)
        // The normalized activation is kept as BF16 when every consumer takes
        // BF16 input directly: a BF16 GEMM (prefill widths only), a Marlin
        // executor for a contract it serves, or (via contiguous same-pointer
        // RESHAPE aliases, e.g. Qwen4 HC pre-norm) a gated DSV4_HC_PRE alongside
        // at least one BF16/Marlin projection.
        const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
        const ggml_tensor * mul_src = (mul->src[0] == node) ? mul->src[1] : mul->src[0];
        const bool mul_src_bcast_ok = mul_src != nullptr &&
            mul_src->type == GGML_TYPE_F32 && mul_src->nb[0] == sizeof(float) &&
            mul_src->ne[0] == node->src[0]->ne[0] &&
            (mul_src->ne[1] == 1 || mul_src->ne[1] == node->src[0]->ne[1]) &&
            mul_src->ne[2] == 1 && mul_src->ne[3] == 1;
        bool all_consumers_bf16_ok = mul_src_bcast_ok &&
            !(mul->flags & GGML_TENSOR_FLAG_OUTPUT) &&
            mul->type == GGML_TYPE_F32 && ggml_is_contiguous(mul) &&
            !ggml_cuda_tensors_overlap(mul, node->src[0]) &&
            !ggml_cuda_tensors_overlap(mul, mul_src) &&
            bf16_mma_hardware_available(cc);

        constexpr int max_alias_nodes = 4;
        const ggml_tensor * alias_tensors[max_alias_nodes];
        int                 alias_indices[max_alias_nodes];
        int                 alias_uses[max_alias_nodes];
        int                 n_aliases = 0;
        int                 max_consumer_idx = i + 1;
        bool                has_bf16_mm = false;
        if (all_consumers_bf16_ok) {
            alias_tensors[0] = mul;
            alias_indices[0] = i + 1;
            alias_uses[0]    = 0;
            n_aliases        = 1;
        }

        for (int a = 0; all_consumers_bf16_ok && a < n_aliases; ++a) {
            const ggml_tensor * cur = alias_tensors[a];
            const int cur_idx = alias_indices[a];
            int total_uses_found = 0;
            for (int j = cur_idx + 1; all_consumers_bf16_ok && j < cgraph->n_nodes; ++j) {
                ggml_tensor * consumer = cgraph->nodes[j];
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (consumer->src[s] != cur) {
                        continue;
                    }
                    ++total_uses_found;
                    if (j > max_consumer_idx) {
                        max_consumer_idx = j;
                    }
                    if (consumer->op == GGML_OP_RESHAPE) {
                        if (s != 0 || (consumer->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                                consumer->data != mul->data ||
                                consumer->type != GGML_TYPE_F32 ||
                                !ggml_is_contiguous(consumer) ||
                                ggml_nelements(consumer) != ggml_nelements(mul)) {
                            all_consumers_bf16_ok = false;
                            break;
                        }
                        bool already = false;
                        for (int k = 0; k < n_aliases; ++k) {
                            if (alias_tensors[k] == consumer) {
                                already = true;
                                break;
                            }
                        }
                        if (!already) {
                            if (n_aliases >= max_alias_nodes) {
                                all_consumers_bf16_ok = false;
                                break;
                            }
                            alias_tensors[n_aliases] = consumer;
                            alias_indices[n_aliases] = j;
                            alias_uses[n_aliases]    = 0;
                            ++n_aliases;
                        }
                        continue;
                    }
#if !defined(GGML_USE_MUSA)
                    if (consumer->op == GGML_OP_DSV4_HC_PRE) {
                        if (s != 0 || consumer->src[1] == cur ||
                                ggml_get_op_params_i32(consumer, 1) == 0) {
                            all_consumers_bf16_ok = false;
                            break;
                        }
                        ++alias_uses[a];
                        continue;
                    }
#endif
                    const ggml_tensor * weight = consumer->src[0];
                    if (consumer->op != GGML_OP_MUL_MAT || s != 1 || weight == nullptr ||
                            consumer->type != GGML_TYPE_F32 ||
                            ggml_get_op_params_i32(consumer, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
                            ggml_cuda_mul_mat_bad_padding_clear(weight)) {
                        all_consumers_bf16_ok = false;
                        break;
                    }
                    const int warp_size = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
                    const bool bf16_gemm = weight->type == GGML_TYPE_BF16 && ggml_is_contiguous(weight) &&
                        consumer->src[2] == nullptr && consumer->src[3] == nullptr &&
                        ggml_cuda_cublas_bf16_compute_ok(cc, consumer) &&
                        ggml_cuda_bf16_standalone_act_type(cc, warp_size, consumer) == GGML_TYPE_BF16 &&
                        (cur->ne[1] > 16 ||
                         (cc == GGML_CUDA_CC_BLACKWELL && cur->ne[1] >= 4 &&
                          cur->ne[2] == 1 && cur->ne[3] == 1 &&
                          weight->ne[2] == 1 && weight->ne[3] == 1 &&
                          weight->ne[0] >= 1024 && weight->ne[1] < 32768));
                    const bool marlin =
                        (weight->type == GGML_TYPE_Q4_A32 && ggml_cuda_marlin_q4_a32_is_repacked(weight) &&
                         ggml_cuda_marlin_q4_a32_accepts_mul_mat(weight, cur, consumer->src[2], consumer, cc)) ||
                        (weight->type == GGML_TYPE_Q8_0_G128 && ggml_cuda_marlin_q8_g128_is_repacked(weight) &&
                         ggml_cuda_marlin_q8_g128_accepts_mul_mat(weight, cur, consumer->src[2], consumer, cc));
                    if (!bf16_gemm && !marlin) {
                        all_consumers_bf16_ok = false;
                        break;
                    }
                    ++alias_uses[a];
                    has_bf16_mm = true;
                }
            }
            if (total_uses_found != ggml_node_get_use_count(cgraph, cur_idx)) {
                all_consumers_bf16_ok = false;
            }
        }
        // Ensure no intervening non-view node up to the last consumer overwrites mul's buffer.
        for (int m = i + 2; all_consumers_bf16_ok && m <= max_consumer_idx; ++m) {
            const ggml_tensor * t = cgraph->nodes[m];
            if (ggml_cuda_is_view_or_noop(t)) {
                continue;
            }
            if (ggml_cuda_tensors_overlap(t, mul) ||
                    (t->op == GGML_OP_CPY && t->src[1] != nullptr && ggml_cuda_tensors_overlap(t->src[1], mul)) ||
                    (t->op == GGML_OP_SET_ROWS && t->src[2] != nullptr && ggml_cuda_tensors_overlap(t->src[2], mul))) {
                all_consumers_bf16_ok = false;
            }
        }
        retain_bf16 = all_consumers_bf16_ok && has_bf16_mm;
        if (retain_bf16) {
            for (int a = 0; a < n_aliases; ++a) {
                if (alias_uses[a] > 0) {
                    const auto inserted = cuda_ctx->humming_bf16_activation_uses.emplace(alias_tensors[a], alias_uses[a]);
                    GGML_ASSERT(inserted.second);
                }
            }
        }
#endif
        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, mul, retain_bf16);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_tensor * mul = cgraph->nodes[i + 1];
        const ggml_tensor * projection_input = ggml_cuda_find_bf16_projection_input(
            cgraph, mul, ggml_cuda_info().devices[cuda_ctx->device].cc);
        ggml_cuda_op_unary_mul(*cuda_ctx, node, mul, projection_input);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    // clamped SwiGLU computed inside the input load of the EXL3 projection consuming it
    ggml_tensor * down = node->op == GGML_OP_GLU && node->src[1] && i + 1 < cgraph->n_nodes ? cgraph->nodes[i + 1] : nullptr;
    if (down && down->op == GGML_OP_MUL_MAT && down->src[1] == node && ggml_cuda_is_exl3(down->src[0]->type)) {
        // and the ADD of another contiguous row set (e.g. routed experts + shared expert);
        // the sum may reuse the residual's memory in place
        ggml_tensor * add = i + 2 < cgraph->n_nodes ? cgraph->nodes[i + 2] : nullptr;
        if (add && add->op == GGML_OP_ADD && (add->src[0] == down) != (add->src[1] == down)) {
            const ggml_tensor * residual = add->src[add->src[0] == down ? 1 : 0];
            const ggml_op ops3[] = { GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_ADD };
            const int sum_idx = i + 2;
            if (residual->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 &&
                    ggml_are_same_shape(residual, down) && ggml_are_same_shape(add, down) &&
                    ggml_is_contiguous(residual) && ggml_is_contiguous(add) &&
                    (add->data == residual->data || !ggml_cuda_tensors_overlap(add, residual)) &&
                    !ggml_cuda_tensors_overlap(add, node->src[0]) && !ggml_cuda_tensors_overlap(add, node->src[1]) &&
                    ggml_can_fuse_subgraph(cgraph, i, 3, ops3, &sum_idx, 1) &&
                    ggml_cuda_mul_mat_exl3_glu(*cuda_ctx, node, down, residual, add)) {
                return 2;
            }
        }
        const ggml_op ops[] = { GGML_OP_GLU, GGML_OP_MUL_MAT };
        const int out_idx = i + 1;
        if (ggml_can_fuse_subgraph(cgraph, i, 2, ops, &out_idx, 1) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, &out_idx, 1) &&
                ggml_cuda_mul_mat_exl3_glu(*cuda_ctx, node, down)) {
            return 1;
        }
    }

    if (const int n = ggml_cuda_try_fuse_mm_multi(cuda_ctx, cgraph, i, fuse_end)) {
        return n;
    }
    if (const int n = ggml_cuda_try_fuse_dspark_fold_gemv(cuda_ctx, cgraph, i, fuse_end)) {
        return n;
    }

    return 0;
}


static int ggml_cuda_find_deferred_at(const ggml_cgraph * cgraph, const ggml_tensor * input) {
    if (!input || cgraph->n_nodes <= 0) {
        return -1;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const ggml_tensor * src = cgraph->nodes[i]->src[j];
            if (src && (src == input || src->view_src == input)) {
                return i;
            }
        }
    }
    return 0;
}

static void ggml_cuda_q8_cache_invalidate_node(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
    if (node == nullptr || ggml_cuda_is_view_or_noop(node)) {
        return;
    }
    const bool broad_write =
        node->op == GGML_OP_OPT_STEP_ADAMW || node->op == GGML_OP_OPT_STEP_SGD || node->op == GGML_OP_CUSTOM;
#if !defined(GGML_USE_HIP)
    // Invalidate converted BF16 input cache across ALL streams if a write overlaps a cached source tensor.
    for (auto & hi : ctx.humming_inputs) {
        if (hi.source != nullptr) {
            if (broad_write ||
                    ggml_cuda_tensors_overlap(node, hi.source) ||
                    (node->op == GGML_OP_CPY && node->src[1] != nullptr && ggml_cuda_tensors_overlap(node->src[1], hi.source)) ||
                    (node->op == GGML_OP_SET_ROWS && node->src[2] != nullptr && ggml_cuda_tensors_overlap(node->src[2], hi.source))) {
                hi.source = nullptr;
                hi.source_count = 0;
            }
        }
    }
#endif
    // Invalidate cached FlashAttention mask min/max bounds if a write overlaps a cached mask buffer.
    if (tl_rel_bias_scope && tl_rel_bias_scope->ctx == &ctx && tl_rel_bias_scope->kv_cache.n_entries > 0) {
        auto & kv_cache = tl_rel_bias_scope->kv_cache;
        if (broad_write) {
            for (int e_i = 0; e_i < kv_cache.n_entries; ++e_i) {
                kv_cache.entries[e_i].mask_data  = nullptr;
                kv_cache.entries[e_i].mask_bytes = 0;
                kv_cache.entries[e_i].stream     = nullptr;
            }
        } else {
            kv_cache.invalidate_range(node->data, ggml_cuda_tensor_span_bytes(node));
            if (node->op == GGML_OP_CPY && node->src[1] != nullptr) {
                kv_cache.invalidate_range(node->src[1]->data, ggml_cuda_tensor_span_bytes(node->src[1]));
            } else if (node->op == GGML_OP_SET_ROWS && node->src[2] != nullptr) {
                kv_cache.invalidate_range(node->src[2]->data, ggml_cuda_tensor_span_bytes(node->src[2]));
            }
        }
    }
    bool any_live = false;
    for (const auto & e : ctx.q8_cache.entries) {
        if (e.epoch == ctx.graph_epoch && e.data != nullptr && e.src_bytes > 0) {
            any_live = true;
            break;
        }
    }
    if (!any_live) {
        return;
    }
    if (broad_write) {
        for (auto & e : ctx.q8_cache.entries) {
            e.epoch = 0;
        }
        return;
    }
    ggml_cuda_q8_cache_invalidate_range(ctx, node->data, ggml_cuda_tensor_span_bytes(node));
    if (node->op == GGML_OP_CPY && node->src[1] != nullptr) {
        ggml_cuda_q8_cache_invalidate_range(ctx, node->src[1]->data, ggml_cuda_tensor_span_bytes(node->src[1]));
    } else if (node->op == GGML_OP_SET_ROWS && node->src[2] != nullptr) {
        ggml_cuda_q8_cache_invalidate_range(ctx, node->src[2]->data, ggml_cuda_tensor_span_bytes(node->src[2]));
    }
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, ggml_cuda_graph * active_graph) {
    ggml_cuda_deferred_rel_bias_scope rel_bias_scope(cuda_ctx);
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (!should_launch_concurrent_events) {
            return;
        }
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    // segmented capture: see ggml_cuda_graph::head
    int seg_every = 0;
    int seg_next  = 0;
    size_t n_head = 0;
#ifdef USE_CUDA_GRAPH
    static const int n_segments = getenv("GGML_CUDA_GRAPH_SEGMENTS") ? atoi(getenv("GGML_CUDA_GRAPH_SEGMENTS")) : 1;
    if (use_cuda_graph && cuda_graph_update_required && n_segments > 1 && cgraph->n_nodes >= 1000) {
        seg_every = cgraph->n_nodes / n_segments;
        seg_next  = seg_every;
    }
#endif

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            cuda_ctx->precomputed_ssm_convs.clear();
#if !defined(GGML_USE_HIP)
            cuda_ctx->gdn_deferred_l2.clear();
            cuda_ctx->gdn_deferred_convs.clear();
            cuda_ctx->gdn_deferred_norm_nodes.clear();
#endif
            [[maybe_unused]] int prev_i = 0;

            bool valid_concurrent_events = false;
            if (stream_ctx.concurrent_events.size() > 0) {
                valid_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    valid_concurrent_events = valid_concurrent_events && event.is_valid();
                }
                if (!valid_concurrent_events) {
                    stream_ctx.concurrent_events.clear();
                }
            }
            should_launch_concurrent_events = valid_concurrent_events && !cuda_ctx->deferred_input;
#if !defined(GGML_USE_HIP)
            cuda_ctx->has_concurrent_events = should_launch_concurrent_events;
#endif

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            }

            // GET_ROWS state gathers the gated_delta_net launches replace (see ggml_cuda_gdn_state_read_plan)
            std::vector<uint8_t> gdn_state_read_skip;
            if (should_launch_concurrent_events) {
                cuda_ctx->gdn_state_reads.clear();
            } else {
                ggml_cuda_gdn_state_read_plan(cuda_ctx, cgraph, gdn_state_read_skip);
            }

            // first consumer of a side-stream upload; its other producers are marked as outputs
            // for this evaluation so no fusion pulls the consumer in ahead of the wait
            int deferred_at = ggml_cuda_find_deferred_at(cgraph, cuda_ctx->deferred_input);
            struct deferred_barriers_guard {
                ggml_tensor * barriers[GGML_MAX_SRC] = {};
                ~deferred_barriers_guard() {
                    for (ggml_tensor * barrier : barriers) {
                        if (barrier) {
                            barrier->flags &= ~GGML_TENSOR_FLAG_OUTPUT;
                        }
                    }
                }
            } deferred_barriers;
            if (deferred_at >= 0) {
                const ggml_tensor * input = cuda_ctx->deferred_input;
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    ggml_tensor * src = cgraph->nodes[deferred_at]->src[j];
                    if (src && src != input && !(src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                        src->flags |= GGML_TENSOR_FLAG_OUTPUT;
                        deferred_barriers.barriers[j] = src;
                    }
                }
            }

            int cached_stream_run_end = -1;
            int cached_stream_no      = -1;
            const ggml_cuda_concurrent_event * cached_stream_event = nullptr;

            // Ensure any active concurrent fork rejoins stream 0 and curr_stream_no is
            // restored if a sibling node throws (e.g. ggml_cuda_pool_alloc_failure) before join.
            struct concurrent_capture_unwind_guard {
                ggml_backend_cuda_context *    ctx;
                bool &                         active;
                ggml_cuda_concurrent_event * & ev;
                ~concurrent_capture_unwind_guard() {
                    if (active && ev != nullptr) {
                        ctx->curr_stream_no = 0;
                        cudaStream_t main_stream = ctx->stream();
                        for (int s = 1; s <= ev->n_streams; ++s) {
                            cudaStream_t sib = ctx->stream(ctx->device, s);
                            if (cudaEventRecord(ev->join_events[s - 1], sib) != cudaSuccess) {
                                (void) cudaGetLastError();
                            }
                            if (cudaStreamWaitEvent(main_stream, ev->join_events[s - 1]) != cudaSuccess) {
                                (void) cudaGetLastError();
                            }
                        }
                        active = false;
                        ev     = nullptr;
                    } else if (ctx->curr_stream_no != 0) {
                        ctx->curr_stream_no = 0;
                    }
#if !defined(GGML_USE_HIP)
                    ctx->has_concurrent_events = false;
#endif
                }
            } concurrent_unwind{ cuda_ctx, is_concurrent_event_active, concurrent_event };

            cuda_ctx->last_nvfp4_moe_gemv_dst    = nullptr;
            cuda_ctx->prev_nvfp4_moe_gemv_dst    = nullptr;
            cuda_ctx->last_nvfp4_moe_gemv_stream = -1;

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (deferred_at >= 0 && i >= deferred_at) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
                    const unsigned int wait_flags = 0;
#else
                    const unsigned int wait_flags = use_cuda_graph && cuda_graph_update_required ? cudaEventWaitExternal : 0;
#endif
                    CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), cuda_ctx->deferred_input_event, wait_flags));
                    deferred_at = -1;
                    cuda_ctx->last_nvfp4_moe_gemv_dst = nullptr;
                }
#ifdef USE_CUDA_GRAPH
                if (seg_every > 0 && i >= seg_next && !is_concurrent_event_active) {
                    ggml_cuda_graph * graph = active_graph;
                    GGML_ASSERT(graph != nullptr);
                    cudaGraph_t seg = nullptr;
                    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &seg));
                    if (n_head < graph->head.size()) {
                        CUDA_CHECK(cudaGraphDestroy(graph->head[n_head].graph));
                        graph->head[n_head].graph = seg;
                    } else {
                        graph->head.push_back({seg, nullptr});
                    }
                    n_head++;
                    CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                    seg_next += seg_every;
                    cuda_ctx->last_nvfp4_moe_gemv_dst = nullptr;
                }
#endif
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                        cuda_ctx->last_nvfp4_moe_gemv_dst = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                prev_i = i;

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                if (!gdn_state_read_skip.empty() && gdn_state_read_skip[i]) {
                    continue;
                }
#if !defined(GGML_USE_HIP)
                if (!cuda_ctx->gdn_deferred_norm_nodes.empty() && cuda_ctx->gdn_deferred_norm_nodes.erase(node) != 0) {
                    continue;
                }
#endif

                int fuse_end = cgraph->n_nodes;
                if (deferred_at >= 0 && deferred_at > i) {
                    fuse_end = std::min(fuse_end, deferred_at);
                }
                if (is_concurrent_event_active) {
                    const int cur_stream = cuda_ctx->curr_stream_no;
                    if (concurrent_event != cached_stream_event || cur_stream != cached_stream_no || i >= cached_stream_run_end) {
                        int k = i + 1;
                        while (k < cgraph->n_nodes) {
                            const ggml_tensor * kn = cgraph->nodes[k];
                            if (kn == concurrent_event->join_node) {
                                break;
                            }
                            const auto it = concurrent_event->stream_mapping.find(kn);
                            if (it == concurrent_event->stream_mapping.end() || it->second != cur_stream) {
                                break;
                            }
                            ++k;
                        }
                        cached_stream_run_end = k;
                        cached_stream_no      = cur_stream;
                        cached_stream_event   = concurrent_event;
                    }
                    fuse_end = std::min(fuse_end, cached_stream_run_end);
                }
                cuda_ctx->prev_nvfp4_moe_gemv_dst =
                    (cuda_ctx->last_nvfp4_moe_gemv_stream == cuda_ctx->curr_stream_no)
                    ? cuda_ctx->last_nvfp4_moe_gemv_dst : nullptr;
                cuda_ctx->last_nvfp4_moe_gemv_dst = nullptr;
                int nodes_to_skip = ggml_cuda_try_fuse(cuda_ctx, cgraph, i, fuse_end);
                GGML_ASSERT(i + nodes_to_skip < fuse_end);

                if (nodes_to_skip != 0) {
                    for (int k = i; k <= i + nodes_to_skip; ++k) {
                        ggml_cuda_q8_cache_invalidate_node(*cuda_ctx, cgraph->nodes[k]);
                    }
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                       (integrated && ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               (integrated && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
                ggml_cuda_q8_cache_invalidate_node(*cuda_ctx, node);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
        }

        ggml_cuda_gdn_state_read_finish(cuda_ctx);
        ggml_moe_tier_join(cuda_ctx->device, cuda_ctx->stream());

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = active_graph;
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            GGML_ASSERT(graph != nullptr);
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph_evaluated_or_captured = true; // CUDA graph has been captured
            for (size_t s = n_head; s < graph->head.size(); s++) {
                if (graph->head[s].instance != nullptr) {
                    CUDA_CHECK(cudaGraphExecDestroy(graph->head[s].instance));
                }
                CUDA_CHECK(cudaGraphDestroy(graph->head[s].graph));
            }
            graph->head.resize(n_head);

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = active_graph;
        GGML_ASSERT(graph != nullptr);
        if (cuda_graph_update_required || graph->instance == nullptr) {
            for (auto & seg : graph->head) {
                ggml_cuda_graph_update_executable(cuda_ctx, graph, seg.instance, seg.graph);
            }
            ggml_cuda_graph_update_executable(cuda_ctx, graph, graph->instance, graph->graph);
        }
        // Launch graph
        for (auto & seg : graph->head) {
            CUDA_CHECK(cudaGraphLaunch(seg.instance, cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        GGML_UNUSED(active_graph);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, uint64_t graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            // is_enabled() honors GGML_CUDA_FORCE_GRAPHS over this flag — don't log "disabling"
            // when the override is active (it fires per graph key and reads as the flag not
            // working; P100 A/B nearly misfiled over exactly that).
            static const bool force_cuda_graphs = (getenv("GGML_CUDA_FORCE_GRAPHS") != nullptr);
            if (!graph->disable_due_to_gpu_arch && !force_cuda_graphs) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture "
                               "(set GGML_CUDA_FORCE_GRAPHS=1 to override)\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

#ifdef USE_CUDA_GRAPH
// EXP GGML_CUDA_GRAPH_STATS=N: every N graph computes per device, log the graph cache churn and the
// host time spent per outcome
static void ggml_cuda_graph_stats_add(ggml_backend_cuda_context * cuda_ctx, int outcome, int64_t t0) {
    static const int every = [] { const char * e = getenv("GGML_CUDA_GRAPH_STATS"); return e ? atoi(e) : 0; }();
    if (every <= 0) {
        return;
    }
    auto & s = cuda_ctx->graph_stats;
    s.n[outcome]++;
    s.us[outcome] += ggml_time_us() - t0;
    if (++s.calls % every != 0) {
        return;
    }
    static const char * names[6] = { "replay", "capture", "warm", "uncap", "off", "ext" };
    char buf[512];
    int len = snprintf(buf, sizeof(buf), "cuda graph stats dev%d ctx %03x: calls %" PRIu64 " entries %zu new %" PRIu64 " evict lru %" PRIu64 " sweep %" PRIu64 " (inst %" PRIu64 ", %.1f ms) resets %" PRIu64 " |",
        cuda_ctx->device, (unsigned) (((uintptr_t) cuda_ctx >> 4) & 0xfff), s.calls, cuda_ctx->cuda_graphs.size(), s.n_new, s.n_evict_lru, s.n_evict_sweep, s.n_evict_inst, s.us_evict/1e3, s.n_resets);
    for (int i = 0; i < 6 && len > 0 && len < (int) sizeof(buf); i++) {
        len += snprintf(buf + len, sizeof(buf) - len, " %s %" PRIu64 " %.1f ms", names[i], s.n[i], s.us[i]/1e3);
    }
    GGML_LOG_INFO("%s\n", buf);
    s = {};
}
#endif

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
#ifdef USE_CUDA_GRAPH
    const int64_t t_stats = ggml_time_us();
    int stats_outcome = 4;
#endif

    ggml_cuda_set_device(cuda_ctx->device);
    if (!cuda_ctx->external_capture) {
        ggml_cuda_wait_uploads(cuda_ctx->stream());
    }

    // New graph eval: invalidate the shared-quantize cache (see q8_cache in common.cuh).
    cuda_ctx->graph_epoch++;

#if !defined(GGML_USE_HIP)
    // Humming projections in one graph can consume the same activation (for
    // example QKV and its gate). Reset the per-evaluation identity cache here;
    // a captured graph still contains the one required conversion on replay.
    for (auto & input : cuda_ctx->humming_inputs) {
        input.source = nullptr;
        input.source_count = 0;
    }
    for (auto & q8 : cuda_ctx->mmq_q8_activations) {
        q8.source = nullptr;
    }
    cuda_ctx->mmq_q8_reuse_requests.clear();
    cuda_ctx->humming_bf16_activations.clear();
    cuda_ctx->humming_bf16_activation_uses.clear();
    cuda_ctx->humming_bf16_activation_ptrs.clear();
    cuda_ctx->hc_bf16_sidecar.in_use = 0;
    cuda_ctx->int8_channel_activations.clear();
    cuda_ctx->bf16_glu_outputs.clear();
    cuda_ctx->gdn_deferred_l2.clear();
    cuda_ctx->gdn_deferred_convs.clear();
    cuda_ctx->gdn_deferred_norm_nodes.clear();
    cuda_ctx->humming_prepared_active.clear();

    ggml_cuda_canonicalize_unserved_marlin_weights(cuda_ctx, cgraph);
    ggml_cuda_canonicalize_unserved_humming_fp8_weights(cuda_ctx, cgraph);
#endif
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (!cuda_ctx->external_capture) {
        const uint64_t cur_epoch = ggml_cuda_weight_buffer_epoch().load(std::memory_order_relaxed);
        if (cuda_ctx->cached_weight_epoch != cur_epoch) {
            cuda_ctx->clear_weight_caches();
            cuda_ctx->cached_weight_epoch = cur_epoch;
        }
    }
#endif
    cuda_ctx->precomputed_ssm_convs.clear();

    if (ggml_moe_tier_enabled()) {
        ggml_moe_tier_scan_graph(cgraph, cuda_ctx->device);
    }

    // VBR S5: if a KV degrade wave is in flight on the side stream, GPU-wait on it here (before
    // any capture/launch) so this graph reads the flipped tensors post-transcode. Host never blocks.
    ggml_cuda_vbr_fence_consume(cuda_ctx->device, cuda_ctx->stream());

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    uint64_t graph_key = 0;

    if (cuda_ctx->external_capture) {
        // The meta backend is recording the whole step on our stream: plain launches only.
        try {
            ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, /*use_cuda_graph =*/ false, /*cuda_graph_update_required =*/ false, nullptr);
        } catch (const ggml_cuda_pool_alloc_failure &) {
            GGML_LOG_ERROR("%s: CUDA pool allocation failed (out of VRAM) during step capture\n", __func__);
            return GGML_STATUS_ALLOC_FAILED;
        }
#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph_stats_add(cuda_ctx, 5, t_stats);
#endif
        return GGML_STATUS_SUCCESS;
    }

    ggml_cuda_graph * active_graph = nullptr;
#ifdef USE_CUDA_GRAPH
    bool prefill = false;
    graph_key = ggml_cuda_graph_has_legacy_pool_humming(cuda_ctx, cgraph)
        ? ggml_cuda_graph_uncapturable_key
        : ggml_cuda_graph_get_key(cgraph, cuda_ctx->device, &prefill);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    active_graph = graph;
    if (graph->is_enabled()) {
        if (graph_key != ggml_cuda_graph_uncapturable_key) {
            if (prefill) {
                // no warmup runs ahead of a prefill capture: grow its lazy scratch now, so no node
                // frees an address an earlier node of the same capture recorded
                ggml_cuda_fattn_scratch_reserve(*cuda_ctx, cgraph);
            }
            const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph, graph_key);

            if (prefill) {
                // A pipelined prefill split keeps its shape for the rest of the batch and changes with the next
                // one, so a warmup would run exactly the calls a capture serves eagerly. One launch per split keeps
                // the host ahead of every device in the pipeline instead of stalling on one device's queue.
                use_cuda_graph = true;
                cuda_graph_update_required = properties_changed || graph->instance == nullptr;
            } else if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    cuda_ctx->graph_stats.n_resets++;
                    graph->warmup_complete = false;
                    GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                }
            }
        } else {
            // graph incompatible (e.g. a bounded fattn prefill node, which asserts it is not
            // captured): fall through to the eager path with the same result.
            GGML_LOG_DEBUG("%s: CUDA graph incompatible with this batch; running eagerly\n", __func__);
        }
    }
    // A captured graph can only be replayed when the baked-in deferred wait matches
    // the exact required wait position and event (preserving late-wait replay for
    // unchanged dependencies while recapturing on B-to-A, event, or mode switches).
    const int req_deferred_at = cuda_ctx->deferred_input
        ? ggml_cuda_find_deferred_at(cgraph, cuda_ctx->deferred_input)
        : -1;
    const cudaEvent_t req_deferred_event = (req_deferred_at >= 0)
        ? cuda_ctx->deferred_input_event
        : nullptr;
    if (use_cuda_graph && !cuda_graph_update_required &&
            (graph->deferred_input_at != req_deferred_at ||
             graph->deferred_input_event != req_deferred_event)) {
        cuda_graph_update_required = true;
    }
    if (use_cuda_graph && cuda_graph_update_required && ggml_cuda_graph_needs_humming_init(cuda_ctx, cgraph)) {
        // Property tracking above already overwrote cached node_props for this key; erase the
        // stale entry so the next identical call recaptures instead of replaying an old executable.
        cuda_ctx->cuda_graphs.erase(graph_key);
        active_graph               = nullptr;
        graph                      = nullptr;
        use_cuda_graph             = false;
        cuda_graph_update_required = false;
    }
    if (graph && graph->is_enabled()) {
        stats_outcome = graph_key == ggml_cuda_graph_uncapturable_key ? 3 : !use_cuda_graph ? 2 : cuda_graph_update_required ? 1 : 0;
    }
#endif // USE_CUDA_GRAPH

    cudaStream_t capture_origin_stream = nullptr;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    std::unordered_set<const void *> pre_capture_fp8_keys;
    int32_t * pre_capture_lock_ptrs[GGML_CUDA_MAX_STREAMS] = {};
    size_t    pre_capture_lock_counts[GGML_CUDA_MAX_STREAMS] = {};
    size_t    pre_capture_lock_retired[GGML_CUDA_MAX_STREAMS] = {};
    const bool track_humming_rollback = (use_cuda_graph && cuda_graph_update_required);
    if (track_humming_rollback) {
        for (const auto & kv : cuda_ctx->humming_fp8_cache) {
            pre_capture_fp8_keys.insert(kv.first);
        }
        for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
            pre_capture_lock_ptrs[s]    = cuda_ctx->humming_fp8_locks[s].ptr;
            pre_capture_lock_counts[s]  = cuda_ctx->humming_fp8_locks[s].count;
            pre_capture_lock_retired[s] = cuda_ctx->humming_fp8_locks[s].retired.size();
        }
    }
#endif
    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture on the origin stream (stream 0)
        GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
        capture_origin_stream = cuda_ctx->stream();
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        // Pre-allocate and zero persistent EXL3 int8 counters outside capture (portable across CUDA/HIP/MUSA).
        ggml_cuda_exl3_prepare_capture(*cuda_ctx, cgraph);

        CUDA_CHECK(cudaStreamBeginCapture(capture_origin_stream, cudaStreamCaptureModeRelaxed));
    }

    try {
        ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, active_graph);
        cuda_ctx->deferred_input = nullptr;
#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) {
            active_graph->deferred_input_at    = req_deferred_at;
            active_graph->deferred_input_event = req_deferred_event;
            active_graph->capture_count++;
            active_graph->last_used_time = ggml_time_us();
        }
#endif
    } catch (const ggml_cuda_pool_alloc_failure &) {
        cuda_ctx->deferred_input = nullptr;
        cuda_ctx->curr_stream_no = 0;
#ifdef USE_CUDA_GRAPH
        if (use_cuda_graph && cuda_graph_update_required) {
            // A capture owns one global CUDA-pool lock count until EndCapture. The
            // normal evaluator releases it; the exceptional path must do the same.
            // Any active concurrent fork has already been rejoined onto stream 0 by
            // concurrent_capture_unwind_guard; end capture on the actual origin stream.
            cudaGraph_t captured_graph = nullptr;
            const cudaError_t err = cudaStreamEndCapture(capture_origin_stream, &captured_graph);
            if (err == cudaSuccess && captured_graph != nullptr) {
                // This is already a recoverable allocation-failure path. Do not
                // turn a secondary graph-cleanup failure into a process abort.
                (void) cudaGraphDestroy(captured_graph);
            } else if (err != cudaSuccess) {
                (void) cudaGetLastError();
            }

            {
                std::lock_guard<std::mutex> lock(ggml_cuda_lock);
                if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                    ggml_cuda_lock_cv.notify_all();
                }
            }

            // Invalidate the entire cache entry (prior executable, updated node_props,
            // and any head segments already recorded under segmented capture) so a later
            // retry cannot replay stale addresses or external waits.
            cuda_ctx->cuda_graphs.erase(graph_key);
        }
#endif
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if (track_humming_rollback) {
            // Roll back persistent Humming FP8 scale-reorder or lock-buffer entries whose device
            // initialization was only recorded into the aborted capture and never executed.
            for (auto it = cuda_ctx->humming_fp8_cache.begin(); it != cuda_ctx->humming_fp8_cache.end(); ) {
                if (pre_capture_fp8_keys.count(it->first) == 0) {
                    if (it->second.scale != nullptr) {
                        (void) cudaFree(it->second.scale);
                    }
                    it = cuda_ctx->humming_fp8_cache.erase(it);
                } else {
                    ++it;
                }
            }
            for (int s = 0; s < GGML_CUDA_MAX_STREAMS; ++s) {
                auto & ls = cuda_ctx->humming_fp8_locks[s];
                if (ls.ptr != pre_capture_lock_ptrs[s]) {
                    if (ls.ptr != nullptr) {
                        (void) cudaFree(ls.ptr);
                    }
                    for (size_t idx = pre_capture_lock_retired[s]; idx < ls.retired.size(); ++idx) {
                        if (ls.retired[idx] != pre_capture_lock_ptrs[s] && ls.retired[idx] != nullptr) {
                            (void) cudaFree(ls.retired[idx]);
                        }
                    }
                    ls.retired.resize(pre_capture_lock_retired[s]);
                    ls.ptr   = pre_capture_lock_ptrs[s];
                    ls.count = pre_capture_lock_counts[s];
                }
            }
        }
#endif
        GGML_LOG_ERROR("%s: CUDA pool allocation failed (out of VRAM), failing graph compute\n", __func__);
        return GGML_STATUS_ALLOC_FAILED;
    }

#ifdef USE_CUDA_GRAPH
    ggml_cuda_graph_stats_add(cuda_ctx, stats_outcome, t_stats);
#endif
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        // ROCm requires current device to match the stream's device for hipStreamWaitEvent.
        // In pipeline-parallel multi-GPU, the scheduler alternates between devices and may
        // call event_wait with a stale current device from the previous split.
        ggml_cuda_set_device(cuda_ctx->device);
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    // Retain the pre-sync allocation policy. Extending top-k input lifetimes to
    // force extra fusions showed no throughput gain in Flash-Next MoE-cache
    // qualification and changed routing tie/rounding behavior. Existing top-k
    // fusions remain eligible in graph_compute without these extra dependencies.
    if (!disable_fusion) {
        // Structural checks are batch independent; runtime MMVQ/cache eligibility is separate.
        ggml_cuda_set_device(cuda_ctx->device);
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL) {
                continue;
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (!ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                continue;
            }

            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
            if (match.expert_scale != nullptr) {
                params->add_alloc_dep(
                    params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
            }
            {
                int down_i = i - 1;
                while (down_i >= 0 && ggml_cuda_is_view_or_noop(cgraph->nodes[down_i])) {
                    --down_i;
                }
                if (match.experts->op == GGML_OP_MUL_MAT_ID && match.experts->src[0] &&
                        match.experts->src[0]->type == GGML_TYPE_NVFP4) {
                    // Keep NVFP4 down_exps [+ scale] + weighted_reduction [+ shexp_gate_add [+ hc_post]] inputs live.
                    ggml_tensor * mm_down   = const_cast<ggml_tensor *>(match.experts);
                    ggml_tensor * final_out = match.dst;
                    ggml_tensor * sh_x      = nullptr;
                    ggml_tensor * sh_out    = nullptr;
                    ggml_tensor * hc_inj    = nullptr;
                    int tail = i + match.node_count;
                    if (tail + 3 < cgraph->n_nodes) {
                        ggml_tensor * sh_mm  = cgraph->nodes[tail + 0];
                        ggml_tensor * sh_sig = cgraph->nodes[tail + 1];
                        ggml_tensor * sh_mul = cgraph->nodes[tail + 2];
                        ggml_tensor * sh_add = cgraph->nodes[tail + 3];
                        if (sh_mm->op == GGML_OP_MUL_MAT && sh_mm->src[0] &&
                                (sh_mm->src[0]->type == GGML_TYPE_BF16 || sh_mm->src[0]->type == GGML_TYPE_F32) &&
                                sh_mm->src[0]->ne[1] == 1 &&
                                sh_sig->op == GGML_OP_UNARY && ggml_get_unary_op(sh_sig) == GGML_UNARY_OP_SIGMOID &&
                                sh_sig->src[0] == sh_mm &&
                                sh_mul->op == GGML_OP_MUL && (sh_mul->src[0] == sh_sig || sh_mul->src[1] == sh_sig) &&
                                sh_add->op == GGML_OP_ADD &&
                                ((sh_add->src[0] == final_out && sh_add->src[1] == sh_mul) ||
                                 (sh_add->src[1] == final_out && sh_add->src[0] == sh_mul))) {
                            sh_x      = sh_mm->src[1];
                            sh_out    = sh_mul->src[0] == sh_sig ? sh_mul->src[1] : sh_mul->src[0];
                            final_out = sh_add;
                            tail     += 4;
                        }
                    }
                    if (tail < cgraph->n_nodes && cgraph->nodes[tail]->op == GGML_OP_DSV4_HC_POST &&
                            cgraph->nodes[tail]->src[0] == final_out && cgraph->nodes[tail]->src[3] == nullptr &&
                            ggml_get_op_params_i32(cgraph->nodes[tail], 0) != 0) {
                        hc_inj    = cgraph->nodes[tail]->src[2];
                        final_out = cgraph->nodes[tail];
                    }
                    params->add_alloc_dep(params->user_data, mm_down->src[1], final_out);
                    params->add_alloc_dep(params->user_data, mm_down->src[2], final_out);
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), final_out);
                    if (match.expert_scale != nullptr) {
                        params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.expert_scale), final_out);
                    }
                    if (sh_x) {
                        params->add_alloc_dep(params->user_data, sh_x, final_out);
                    }
                    if (sh_out) {
                        params->add_alloc_dep(params->user_data, sh_out, final_out);
                    }
                    if (hc_inj) {
                        params->add_alloc_dep(params->user_data, hc_inj, final_out);
                    }
                } else if (down_i >= 0 && cgraph->nodes[down_i] == match.experts &&
                        match.experts->op == GGML_OP_MUL_MAT_ID) {
                    params->add_alloc_dep(params->user_data, match.experts->src[1], match.dst);
                    params->add_alloc_dep(params->user_data, match.experts->src[2], match.dst);
                }
            }
            // A reduction merging host-computed experts waits for the host: run the
            // independent nodes that follow it (the shared expert) before it instead.
            // Skip hoisting when the expert weights are fully GPU-resident (no host buffer
            // or moe-cache route) so down+reduce and shared-expert gate+add stay fusible.
            const int end = i + match.node_count;
            int stop = end;
            bool expert_may_share_cpu = true;
            if (match.experts->op == GGML_OP_MUL_MAT_ID && match.experts->src[0]) {
                const ggml_tensor * ew = match.experts->src[0];
                ggml_moe_cache_route_table route;
                const bool host_buf     = ew->buffer && ggml_backend_buffer_is_host(ew->buffer);
                const bool cache_routed = ggml_moe_cache_route_find(ew->data, route);
                expert_may_share_cpu    = host_buf || cache_routed;
            }
            if (expert_may_share_cpu && ggml_moe_cpu_share_hoist(match.dst->ne[1])) {
                auto in_reduction = [&](const ggml_tensor * t) {
                    for (int k = i; t && k < end; ++k) {
                        if (cgraph->nodes[k] == t || cgraph->nodes[k] == t->view_src) {
                            return true;
                        }
                    }
                    return false;
                };
                // an in-place node must not overwrite what the reduction still reads
                auto read_by_reduction = [&](const ggml_tensor * t) {
                    for (int k = i; k < end; ++k) {
                        for (int s = 0; s < GGML_MAX_SRC; ++s) {
                            const ggml_tensor * src = cgraph->nodes[k]->src[s];
                            if (src && (src == t || src->view_src == t)) {
                                return true;
                            }
                        }
                    }
                    return false;
                };
                for (; stop < cgraph->n_nodes && stop < end + 64; ++stop) {
                    const ggml_tensor * node = cgraph->nodes[stop];
                    bool dependent = node->view_src && read_by_reduction(node->view_src);
                    for (int s = 0; s < GGML_MAX_SRC && !dependent; ++s) {
                        dependent = in_reduction(node->src[s]);
                    }
                    if (dependent) {
                        break;
                    }
                }
                std::rotate(cgraph->nodes + i, cgraph->nodes + end, cgraph->nodes + stop);
            }
            i = stop - 1;
        }
        // Keep inputs live for fused BF16 MUL_MAT [+ RESHAPE] -> DSV4_HC_POST inject.
        for (int i = 0; i + 1 < cgraph->n_nodes; ++i) {
            ggml_tensor * mm = cgraph->nodes[i];
            if (mm->op != GGML_OP_MUL_MAT || !mm->src[0] || !mm->src[1] ||
                    mm->src[0]->type != GGML_TYPE_BF16 || mm->src[1]->type != GGML_TYPE_F32 ||
                    mm->src[2] != nullptr || mm->src[3] != nullptr ||
                    mm->src[1]->ne[1] < 1 || mm->src[1]->ne[1] > 8) {
                continue;
            }
            int hc_i = i + 1;
            ggml_tensor * prev_t = mm;
            if (hc_i + 1 < cgraph->n_nodes && cgraph->nodes[hc_i]->op == GGML_OP_RESHAPE &&
                    cgraph->nodes[hc_i]->src[0] == mm) {
                prev_t = cgraph->nodes[hc_i];
                ++hc_i;
            }
            ggml_tensor * hc = cgraph->nodes[hc_i];
            if (hc->op == GGML_OP_DSV4_HC_POST && hc->src[0] == prev_t &&
                    hc->src[1] != nullptr && hc->src[2] != nullptr && hc->src[3] == nullptr &&
                    ggml_get_op_params_i32(hc, 0) != 0) {
                params->add_alloc_dep(params->user_data, mm->src[1], hc);
                params->add_alloc_dep(params->user_data, hc->src[2], hc);
            }
        }
        for (int i = 0; i + 3 < cgraph->n_nodes; ++i) {
            ggml_tensor * mm = cgraph->nodes[i];
            if (mm->op != GGML_OP_MUL_MAT || !mm->src[0] ||
                    (mm->src[0]->type != GGML_TYPE_F32 && mm->src[0]->type != GGML_TYPE_BF16) ||
                    mm->src[0]->ne[1] != 1 || mm->src[3] != nullptr) {
                continue;
            }
            const enum ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
            const int out_idx = i + 3;
            if (!ggml_can_fuse_subgraph(cgraph, i, 4, ops, &out_idx, 1)) {
                continue;
            }
            ggml_tensor * sig = cgraph->nodes[i + 1];
            ggml_tensor * mul = cgraph->nodes[i + 2];
            ggml_tensor * add = cgraph->nodes[i + 3];
            if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm ||
                    (mul->src[0] != sig && mul->src[1] != sig) ||
                    (add->src[0] != mul && add->src[1] != mul)) {
                continue;
            }
            ggml_tensor * shexp = mul->src[0] == sig ? mul->src[1] : mul->src[0];
            params->add_alloc_dep(params->user_data, mm->src[1], add);
            params->add_alloc_dep(params->user_data, shexp, add);
        }
        // Keep padded conv input live across the fused PLE dilated conv+SiLU subgraph.
        for (int i = 0; i + 6 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_IM2COL) {
                continue;
            }
            const enum ggml_op ops[] = {
                GGML_OP_IM2COL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT,
                GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_UNARY,
            };
            const int out_idx = i + 6;
            if (!ggml_can_fuse_subgraph(cgraph, i, 7, ops, &out_idx, 1)) {
                continue;
            }
            ggml_tensor * im = cgraph->nodes[i];
            ggml_tensor * silu_out = cgraph->nodes[i + 6];
            if (im->src[1] && ggml_get_unary_op(silu_out) == GGML_UNARY_OP_SILU) {
                params->add_alloc_dep(params->user_data, im->src[1], silu_out);
            }
        }
    }

    // a gated_delta_net that reads its state through s_copy reads the s_copy rows at its own position, not
    // at the GET_ROWS it replaces: keep them allocated until then (the eval-time plan re-checks with pointers
    // and falls back to the GET_ROWS when anything in between writes them)
    if (!disable_fusion && ggml_cuda_gdn_state_read_enabled()) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * G = ggml_cuda_gdn_state_read_source(cgraph, cgraph->nodes[i]);
            if (G == nullptr) {
                continue;
            }
            params->add_alloc_dep(params->user_data, G->src[1], cgraph->nodes[i]);
            if (G->src[0]->data == nullptr) {
                params->add_alloc_dep(params->user_data, G->src[0], cgraph->nodes[i]);
            }
        }
    }

#ifdef USE_CUDA_GRAPH
    const uint64_t graph_key = ggml_cuda_graph_get_key(cgraph, cuda_ctx->device);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

cudaError_t ggml_cuda_device_memory_info(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);
    const cudaError_t err = cudaMemGetInfo(free, total);
#if defined(GGML_USE_HIP) && defined(__linux__)
    // ROCm 7.2 can charge each small VMM mapping as 2 MiB in hipMemGetInfo:
    // 2 GiB in 256 KiB chunks reports zero free on a 16 GiB Radeon. Use the
    // kernel's physical VRAM accounting, which includes other processes and the
    // desktop. Do not substitute a whole-device total for an APU or partition.
    if (err == cudaSuccess && !ggml_cuda_info().devices[device].integrated) {
        char bus_id[32] = {};
        const int physical = ggml_cuda_info().devices[device].physical_device;
        if (cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), physical) == cudaSuccess) {
            unsigned domain, bus, slot, function;
            if (sscanf(bus_id, "%x:%x:%x.%x", &domain, &bus, &slot, &function) == 4) {
                char path[128];
                const auto read_counter = [&](const char * name, uint64_t & value) {
                    snprintf(path, sizeof(path), "/sys/bus/pci/devices/%04x:%02x:%02x.%x/%s",
                            domain, bus, slot, function, name);
                    FILE * file = fopen(path, "r");
                    if (!file) {
                        return false;
                    }
                    const bool ok = fscanf(file, "%" SCNu64, &value) == 1;
                    fclose(file);
                    return ok;
                };
                uint64_t physical_total, used;
                if (read_counter("mem_info_vram_total", physical_total) &&
                    read_counter("mem_info_vram_used", used) &&
                    physical_total == *total && used <= physical_total) {
                    size_t available = physical_total - used;
                    // Preserve HIP's optional caller-requested reserve (MiB).
                    if (const char * env = getenv("HIP_HIDDEN_FREE_MEM")) {
                        uint64_t mib = 0;
                        const auto parsed = std::from_chars(env, env + strlen(env), mib);
                        if (parsed.ec == std::errc() && *parsed.ptr == '\0') {
                            available = mib > available / (1024 * 1024)
                                    ? 0 : available - size_t(mib) * 1024 * 1024;
                        }
                    }
                    *free = available;
                }
            }
        }
    }
#endif
    return err;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    CUDA_CHECK(ggml_cuda_device_memory_info(device, free, total));

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
    // cudaDeviceProp.integrated; cudaGetDeviceProperties is too slow to call per query (~1 ms)
    bool integrated;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    // a memory query must never kill the process: on a device squeezed below the CUDA
    // context floor (~300-500 MiB), cudaMemGetInfo returns OOM for a NEW process before
    // it has allocated a single byte — report 0 free so the caller's normal failure path
    // produces an honest error instead of an abort (co-tenancy race loser)
    const cudaError_t err = ggml_cuda_device_memory_info(ctx->device, free, total);
    if (err != cudaSuccess) {
        GGML_LOG_WARN("%s: cudaMemGetInfo failed on device %d (%s) — reporting 0 free\n",
                __func__, ctx->device, cudaGetErrorString(err));
        (void) cudaGetLastError(); // clear the sticky error
        *free  = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = ctx->integrated || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    return ctx->integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                        ggml_is_contiguous_rows(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (op->op == GGML_OP_MUL_MAT_ID && ggml_get_op_params_i32(op, 3) == GGML_PREC_F32) {
                    return false;
                }
                if (ggml_cuda_is_exl3(a->type)) {
#if defined(GGML_USE_HIP)
                    // The shared EXL3 executor uses 32-lane transforms. Wave64
                    // devices retain the independent CPU expert-cache bridge.
                    if (ggml_cuda_info().devices[dev_ctx->device].warp_size != 32) {
                        return false;
                    }
#endif
                    if (op->op == GGML_OP_MUL_MAT_ID) {
                        // per-expert dispatch through the EXL3 mul_mat; validate scales src[3]/src[4]
                        return ggml_cuda_exl3_supports_mul_mat_id(op, /*allow_bare_probe=*/true);
                    }
                    return op->op == GGML_OP_MUL_MAT && ggml_cuda_exl3_supports_mul_mat_batched(op);
                }
                if (op->op == GGML_OP_MUL_MAT && op->src[3] != nullptr) {
#if defined(GGML_USE_HIP)
                    return false;
#else
                    const ggml_tensor * input_scale = op->src[3];
                    const bool mxfp8 = a->type == GGML_TYPE_F8_E4M3 && op->src[2] != nullptr &&
                        op->src[2]->type == GGML_TYPE_I8 && input_scale->type == GGML_TYPE_I32 &&
                        a->ne[2] == 1 && a->ne[3] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
                        a->ne[0] % 32 == 0 && op->src[2]->ne[0] == a->ne[0] / 32 &&
                        op->src[2]->ne[1] == a->ne[1];
                    const bool grouped_fp8 = a->type == GGML_TYPE_F8_E4M3 && op->src[2] != nullptr &&
                        op->src[2]->type == GGML_TYPE_BF16 && input_scale->type == GGML_TYPE_I16 &&
                        a->ne[2] == 1 && a->ne[3] == 1 && b->ne[2] == 1 && b->ne[3] == 1 &&
                        a->ne[0] % 32 == 0 && op->src[2]->ne[0] == a->ne[0] / 32 &&
                        op->src[2]->ne[1] == a->ne[1];
                    const bool static_fp8 = op->src[2] == nullptr && a->type == GGML_TYPE_F8_E4M3;
                    const bool channel_fp8 = a->type == GGML_TYPE_F8_E4M3 && op->src[2] != nullptr &&
                        (op->src[2]->type == GGML_TYPE_BF16 || op->src[2]->type == GGML_TYPE_F32) &&
                        ggml_is_contiguous(op->src[2]) &&
                        op->src[2]->ne[0] == a->ne[1] && op->src[2]->ne[1] == 1 &&
                        op->src[2]->ne[2] == 1 && op->src[2]->ne[3] == 1;
                    const bool static_i8 = op->src[2] != nullptr && a->type == GGML_TYPE_I8;
                    const bool quantized_i4 = op->src[2] == nullptr && a->type == GGML_TYPE_Q4_A32;
                    const bool dynamic_mxfp4 = op->src[2] == nullptr && a->type == GGML_TYPE_MXFP4 &&
                        input_scale->type == GGML_TYPE_I32;
                    const bool valid_weight_scale = static_i8 &&
                        ggml_is_contiguous(op->src[2]) && op->src[2]->ne[0] == a->ne[1] &&
                        op->src[2]->ne[1] == 1 && op->src[2]->ne[2] == 1 && op->src[2]->ne[3] == 1 &&
                        (op->src[2]->type == GGML_TYPE_F32 || op->src[2]->type == GGML_TYPE_F16 ||
                         op->src[2]->type == GGML_TYPE_BF16);
                    return (mxfp8 || grouped_fp8 || static_fp8 || channel_fp8 || quantized_i4 ||
                               dynamic_mxfp4 || valid_weight_scale) &&
                           ggml_cuda_quantized_layout_aligned(a) &&
                           b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                           ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
                           (input_scale->type == GGML_TYPE_F32 || input_scale->type == GGML_TYPE_I32 ||
                            (grouped_fp8 && input_scale->type == GGML_TYPE_I16) ||
                            (static_i8 && (input_scale->type == GGML_TYPE_I16 ||
                                           input_scale->type == GGML_TYPE_I64)) ||
                            (quantized_i4 && input_scale->type == GGML_TYPE_I16)) &&
                           ggml_is_contiguous(input_scale) &&
                           ggml_nelements(input_scale) == 1 && b->ne[0] == a->ne[0] &&
                           op->ne[0] == a->ne[1] && op->ne[1] == b->ne[1];
#endif
                }
                if (op->op == GGML_OP_MUL_MAT && op->src[2] != nullptr) {
#if defined(GGML_USE_HIP)
                    return false;
#else
                    const ggml_tensor * scale = op->src[2];
                    const bool bnb4 = (a->type == GGML_TYPE_BNB_NF4 || a->type == GGML_TYPE_BNB_FP4) &&
                        b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                        scale->type == GGML_TYPE_I8 && a->ne[2] == 1 && a->ne[3] == 1 &&
                        b->ne[2] == 1 && b->ne[3] == 1 && a->ne[0] % 64 == 0 &&
                        b->ne[0] == a->ne[0] && op->ne[0] == a->ne[1] && op->ne[1] == b->ne[1] &&
                        ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                        ggml_is_contiguous(scale) && ggml_is_contiguous(op);
                    if (bnb4) {
                        return true;
                    }
                    const bool gptq_ao = a->type == GGML_TYPE_GPTQ_AO &&
                        b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                        scale->type == GGML_TYPE_I8 && a->ne[2] == 1 && a->ne[3] == 1 &&
                        b->ne[2] == 1 && b->ne[3] == 1 && a->ne[0] % 8 == 0 &&
                        b->ne[0] == a->ne[0] && op->ne[0] == a->ne[1] && op->ne[1] == b->ne[1] &&
                        ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                        ggml_is_contiguous(scale) && ggml_is_contiguous(op);
                    if (gptq_ao) {
                        return true;
                    }
                    const bool w8a16 = (a->type == GGML_TYPE_I8 || a->type == GGML_TYPE_F8_E4M3) &&
                        b->type == GGML_TYPE_F32 &&
                        op->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_I8 &&
                        scale->ne[0] == static_cast<int64_t>(sizeof(ggml_w8a16_scale_header) +
                            a->ne[1] * sizeof(uint16_t)) &&
                        ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                        ggml_is_contiguous(scale) && ggml_is_contiguous(op) &&
                        b->ne[0] == a->ne[0] && op->ne[0] == a->ne[1] && op->ne[1] == b->ne[1];
                    if (w8a16) {
                        return true;
                    }
                    const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                    const bool i8_channel = a->type == GGML_TYPE_I8 && b->type == GGML_TYPE_F32 &&
                        op->type == GGML_TYPE_F32 && cc >= GGML_CUDA_CC_VOLTA &&
                        ggml_is_contiguous(a) && ggml_is_contiguous(b) &&
                        ggml_is_contiguous(scale) && ggml_is_contiguous(op) &&
                        a->ne[0] % 4 == 0 && a->ne[1] % 4 == 0 &&
                        scale->ne[0] == a->ne[1] && scale->ne[1] == 1 &&
                        scale->ne[2] == 1 && scale->ne[3] == 1 &&
                        (scale->type == GGML_TYPE_F32 ||
                         scale->type == GGML_TYPE_F16 || scale->type == GGML_TYPE_BF16) &&
                        b->ne[0] == a->ne[0] && op->ne[0] == a->ne[1] && op->ne[1] == b->ne[1];
                    if (i8_channel) {
                        return true;
                    }
                    // Generic scale-aware fallbacks also work on Volta, without native FP8 MMA.
                    const bool f8_channel = a->type == GGML_TYPE_F8_E4M3 &&
                        b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                        cc >= GGML_CUDA_CC_VOLTA && ggml_is_contiguous(a) &&
                        ggml_is_contiguous(b) && ggml_is_contiguous(scale) &&
                        ggml_is_contiguous(op) && (scale->type == GGML_TYPE_BF16 || scale->type == GGML_TYPE_F32) &&
                        scale->ne[0] == a->ne[1] && scale->ne[1] == 1 &&
                        scale->ne[2] == 1 && scale->ne[3] == 1 &&
                        b->ne[0] == a->ne[0] && op->ne[0] == a->ne[1] &&
                        op->ne[1] == b->ne[1];
                    if (f8_channel) {
                        return true;
                    }
                    return a->type == GGML_TYPE_F8_E4M3 && b->type == GGML_TYPE_F32 &&
                           op->type == GGML_TYPE_F32 && ggml_is_contiguous(a) &&
                           b->nb[0] == sizeof(float) && ggml_is_contiguous(scale) &&
                           ggml_is_contiguous(op) && a->ne[0] % 128 == 0 && a->ne[1] % 128 == 0 &&
                           scale->type == GGML_TYPE_F32 && scale->ne[0] == a->ne[1] * a->ne[2] / 128 &&
                           scale->ne[1] == a->ne[0] / 128 && scale->ne[2] == 1 && scale->ne[3] == 1 &&
                           b->ne[0] == a->ne[0] && op->ne[0] == a->ne[1] && op->ne[1] == b->ne[1] &&
                           a->ne[3] == 1 && b->ne[2] == a->ne[2] && b->ne[3] == 1 &&
                           cc >= GGML_CUDA_CC_VOLTA;
#endif
                }
                // Model placement probes MUL_MAT before the graph attaches the
                // per-output-channel scale. Raw I8 weights are executable on
                // CUDA only through that scale-aware graph contract, but they
                // still need a CUDA buffer selected here.
#if !defined(GGML_USE_HIP)
                if (op->op == GGML_OP_MUL_MAT && a->type == GGML_TYPE_I8 &&
                        b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
                        a->ne[0] % 4 == 0 && a->ne[1] % 4 == 0 && b->ne[0] == a->ne[0] &&
                        op->ne[0] == a->ne[1] && op->ne[1] == b->ne[1]) {
                    return true;
                }
                if (op->op == GGML_OP_MUL_MAT &&
                        (a->type == GGML_TYPE_BNB_NF4 || a->type == GGML_TYPE_BNB_FP4) &&
                        b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
                        a->ne[0] % 64 == 0 && b->ne[0] == a->ne[0] &&
                        op->ne[0] == a->ne[1] && op->ne[1] == b->ne[1]) {
                    return true;
                }
                if (op->op == GGML_OP_MUL_MAT && a->type == GGML_TYPE_GPTQ_AO &&
                        b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(op) &&
                        a->ne[0] % 8 == 0 && b->ne[0] == a->ne[0] &&
                        op->ne[0] == a->ne[1] && op->ne[1] == b->ne[1]) {
                    return true;
                }
#endif
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                if (ggml_is_quantized(a->type)) {
                    if (!ggml_cuda_quantized_layout_aligned(a)) {
                        return false;
                    }
                    if (!ggml_is_contiguously_allocated(a) && ggml_get_to_fp32_nc_cuda(a->type) == nullptr) {
                        return false;
                    }
                }
                const bool is_hadamard = op->op == GGML_OP_MUL_MAT &&
                    ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD;
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 &&
                    !(is_hadamard && a->type == GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q2_0_G128:
                    case GGML_TYPE_PTQ1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q4_A32:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q8_0_G128:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q2_0_G128:
                    case GGML_TYPE_PTQ1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_TURBO2_0:
                    case GGML_TYPE_TURBO3_0:
                    case GGML_TYPE_TURBO4_0:
                    case GGML_TYPE_TURBO8_0:
                    case GGML_TYPE_TURBO3_TCQ:
                    case GGML_TYPE_TURBO2_TCQ:
                    case GGML_TYPE_TURBO1_TCQ:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL ||
                               op->type == GGML_TYPE_TURBO2_0 || op->type == GGML_TYPE_TURBO3_0 || op->type == GGML_TYPE_TURBO4_0 ||
                               op->type == GGML_TYPE_TURBO8_0 ||
                               op->type == GGML_TYPE_TURBO3_TCQ ||
                               op->type == GGML_TYPE_TURBO2_TCQ ||
                               op->type == GGML_TYPE_TURBO1_TCQ) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->op == GGML_OP_MUL && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_BF16 &&
                    op->type == GGML_TYPE_F32) {
                return true;
            }
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_SSM_CONV_TREE: {
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0])) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
                   (ggml_is_contiguous(op->src[1]) || ggml_is_contiguous_channels(op->src[1]));
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
#if defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
            return true;
#else
            return op->src[0]->ne[0] <= 1024;
#endif // defined(GGML_USE_HIP) || defined(GGML_CUDA_USE_CUB)
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return true;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_GATED_DELTA_NET_TREE:
            //TODO: enable once MUSA compiler is solved https://github.com/ggml-org/llama.cpp/pull/19504#issuecomment-4018634327
#ifdef GGML_USE_MUSA
            return false;
#else
            return true;
#endif // GGML_USE_MUSA
        case GGML_OP_DSV4_HC_PARAMS:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->ne[0] == 24;
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                op->ne[0] == 4 && op->ne[1] == 4;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_MIX:
            return ggml_cuda_dsv4_hc_mix_supported(op);
        case GGML_OP_DFLASH2_CONV:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                (op->src[2]->type == GGML_TYPE_F16 || op->src[2]->type == GGML_TYPE_BF16 || op->src[2]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]) &&
                ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op->src[2]);
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_TURBO_WHT:
            return true;
        case GGML_OP_KQ_MASK_POS:
            return op->src[0]->type == GGML_TYPE_I32 && op->src[1]->type == GGML_TYPE_I32 &&
                ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                (op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_I32);
        case GGML_OP_HOST_FEED:
            return ggml_cuda_host_feed_supported(op);
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    #ifdef GGML_CUDA_TURBO_FA
        features.push_back({ "TURBO_FA", "1" });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

// DFlash GPU cross-attention ring (cross-ring-interleave.cu)
extern "C" void * dflash_cross_ring_gpu_alloc(int, int, int);
extern "C" void   dflash_cross_ring_gpu_free(void *);
extern "C" void   dflash_cross_ring_gpu_write(void *, int, int, const float *, int, int);
extern "C" void   dflash_cross_ring_gpu_write_d2d(void *, int, int, const void *, int, int);
extern "C" void   dflash_cross_ring_gpu_read(void *, int, int, float *, int, int);
extern "C" const float * dflash_cross_ring_gpu_interleave(void *, int, int, int);
extern "C" void   dflash_cross_ring_gpu_set_tensor(void *, const void *, size_t, size_t);
extern "C" void * dflash_crosskv_alloc(int, int64_t, int64_t, int, int);
extern "C" void   dflash_crosskv_free(void *);
extern "C" void   dflash_crosskv_write(void *, int, int, int, const void *, int);
extern "C" void   dflash_crosskv_read_window(void *, int, int, int, int, void *, size_t);
extern "C" void   dflash_crosskv_sync(void);

// TurboQuant/VBR KV-cache backend interface (ggml-vbr.h): every slot filled — libllama
// resolves this vtable via GGML_VBR_BACKEND_IFACE_PROC instead of linking CUDA symbols.
const ggml_vbr_backend_iface * ggml_backend_cuda_vbr_iface(void) {
    static const auto tensor_memset_async = [](
            ggml_backend_t backend, ggml_tensor * tensor,
            size_t offset, size_t size) {
        ggml_backend_cuda_context * cuda_ctx =
            (ggml_backend_cuda_context *) backend->context;
        ggml_backend_buffer_t buf = tensor->view_src
            ? tensor->view_src->buffer : tensor->buffer;
        GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device));
        CUDA_CHECK(cudaMemsetAsync(
            (char *) tensor->data + offset, 0, size, cuda_ctx->stream()));
    };
    static const ggml_vbr_backend_iface iface = {
        /* .get_device_count  = */ ggml_backend_cuda_get_device_count,
        /* .buffer_type       = */ ggml_backend_cuda_buffer_type,
        /* .get_device_memory = */ ggml_backend_cuda_get_device_memory,
        /* .backend_init      = */ ggml_backend_cuda_init,
        /* .sync_device       = */ ggml_backend_cuda_sync_device,
        /* .vmm_available     = */ ggml_backend_cuda_vmm_available,
        /* .vmm_granularity   = */ ggml_backend_cuda_vmm_granularity,
        /* .vmm_pool_init     = */ ggml_backend_cuda_vmm_pool_init,
        /* .vmm_pool_free     = */ ggml_backend_cuda_vmm_pool_free,
        /* .vmm_pool_base     = */ ggml_backend_cuda_vmm_pool_base,
        /* .vmm_pool_mapped   = */ ggml_backend_cuda_vmm_pool_mapped,
        /* .vmm_pool_residency_epoch = */ ggml_backend_cuda_vmm_pool_residency_epoch,
        /* .vmm_pool_mapped_in_range = */ ggml_backend_cuda_vmm_pool_mapped_in_range,
        /* .vmm_pool_map      = */ ggml_backend_cuda_vmm_pool_map,
        /* .vmm_pool_unmap    = */ ggml_backend_cuda_vmm_pool_unmap,
        /* .vmm_pool_clear    = */ ggml_backend_cuda_vmm_pool_clear,
        /* .buffer_from_ptr   = */ ggml_backend_cuda_buffer_from_ptr,
        /* .kv_transcode      = */ ggml_backend_cuda_kv_transcode,
        /* .kv_stash_capture  = */ ggml_backend_cuda_kv_stash_capture,
        /* .fence_arm         = */ ggml_backend_cuda_vbr_fence_arm,
        /* .kv_dequant_scratch_reserve = */ ggml_backend_cuda_kv_dequant_scratch_reserve,
        /* .kv_dequant_scratch_memory  = */ ggml_backend_cuda_kv_dequant_scratch_memory,
        /* .kv_transcode_workspace_memory  = */ ggml_backend_cuda_kv_transcode_workspace_memory,
        /* .kv_transcode_workspace_reserve = */ ggml_backend_cuda_kv_transcode_workspace_reserve,
        /* .tensor_memset_async = */ tensor_memset_async,
    };
    return &iface;
}

const ggml_vbr_cross_domain_iface_v1 * ggml_backend_cuda_vbr_cross_domain_iface_v1(void) {
    static const ggml_vbr_cross_domain_iface_v1 iface = {
        /* .abi_version = */ GGML_VBR_CROSS_DOMAIN_IFACE_V1_VERSION,
        /* .struct_size = */ sizeof(ggml_vbr_cross_domain_iface_v1),
        /* .kv_cross_domain_reconstruct = */ ggml_backend_cuda_kv_cross_domain_reconstruct,
        /* .kv_transcode_workspace_memory_v2 = */ ggml_backend_cuda_kv_transcode_workspace_memory_v2,
        /* .kv_transcode_workspace_reserve_v2 = */ ggml_backend_cuda_kv_transcode_workspace_reserve_v2,
    };
    return &iface;
}

// Pool bytes the sorted MUL_MAT_ID fallback takes on dev for n_tokens tokens, n_used experts each, through
// an expert matrix of type [n_in, n_out, n_expert]; 0 when a kernel handles the shape without sorting.
static size_t ggml_backend_cuda_mul_mat_id_sorted_bytes(ggml_backend_dev_t dev, ggml_type type,
        int64_t n_in, int64_t n_out, int64_t n_expert, int64_t n_used, int64_t n_tokens) {
    const int cc = ggml_cuda_info().devices[((ggml_backend_cuda_device_context *) dev->context)->device].cc;
    auto shape = [](ggml_tensor & t, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2) {
        t.type  = type;
        t.ne[0] = ne0; t.ne[1] = ne1; t.ne[2] = ne2; t.ne[3] = 1;
        t.nb[0] = ggml_type_size(type);
        t.nb[1] = ggml_row_size(type, ne0);
        t.nb[2] = t.nb[1]*ne1;
        t.nb[3] = t.nb[2]*ne2;
    };
    ggml_tensor w = {}, x = {}, ids = {}, dst = {}, svh = {}, suh = {};
    shape(w,   type,           n_in,   n_out,    n_expert);
    shape(x,   GGML_TYPE_F32,  n_in,   1,        n_tokens);
    shape(ids, GGML_TYPE_I32,  n_used, n_tokens, 1);
    shape(dst, GGML_TYPE_F32,  n_out,  n_used,   n_tokens);
    shape(svh, GGML_TYPE_F16,  n_out,  n_expert, 1);
    shape(suh, GGML_TYPE_F16,  n_in,   n_expert, 1);
    dst.op     = GGML_OP_MUL_MAT_ID;
    dst.src[0] = &w;
    dst.src[1] = &x;
    dst.src[2] = &ids;
    // EXL3 expert banks carry their F16 trellis scale/sign tables as extra sources
    dst.src[3] = &svh;
    dst.src[4] = &suh;
    if (!ggml_cuda_mul_mat_id_needs_sync(&dst, cc)) {
        return 0;
    }
    const size_t ts_x = (type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(type) || type == GGML_TYPE_F8_E4M3
        ? sizeof(float) : ggml_type_size(type);
    const size_t pairs = (size_t) (n_tokens * n_used);
    // Account for ids_buf_dev (2 * pairs int32s), src1_sorted, dst_sorted (+ 1 zero-sentinel row).
    // Strided activations gather directly into src1_sorted with no intermediate pack allocation.
    size_t bytes = 2 * pairs * sizeof(int32_t) +
                   pairs * (n_in * ts_x + n_out * sizeof(float)) + (size_t) n_out * sizeof(float);
#if !defined(GGML_USE_HIP)
    // Budget the EXL3 4-bit grouped prefill F16 activation workspace (xh) + metadata/tile descriptors
    // allocated while src1_sorted and dst_sorted are live.
    if (ggml_cuda_is_exl3(type) && ggml_cuda_exl3_bits(type) == 4 && ggml_cuda_exl3_codebook(type) == 2 &&
            turing_mma_available(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_TURING &&
            n_in % 128 == 0 && n_out % 128 == 0) {
        bytes += pairs * (size_t) n_in * sizeof(half) +
                 (2 * pairs + 3 * (pairs / 32 + (size_t) n_expert + 1)) * sizeof(int32_t);
    }
#endif
    return bytes;
}

// test hook: cumulative count of a named fusion on this context ("gdn_state_read")
static int64_t ggml_cuda_fusion_count(ggml_backend_t backend, const char * fusion) {
    auto * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (strcmp(fusion, "gdn_state_read") == 0) {
        return cuda_ctx->gdn_state_read_count;
    }
    return -1; // unknown name (negative = the check failed on purpose)
}

static int ggml_backend_cuda_exl3_int8_max_m(ggml_backend_dev_t dev, int bits) {
    const int device = ((ggml_backend_cuda_device_context *) dev->context)->device;
    return ggml_cuda_exl3_int8_max_m(device, bits);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_cuda_mul_mat_id_sorted_bytes") == 0) {
        return (void *) ggml_backend_cuda_mul_mat_id_sorted_bytes;
    }
    if (strcmp(name, "ggml_backend_cuda_exl3_int8_max_m") == 0) {
        return (void *) ggml_backend_cuda_exl3_int8_max_m;
    }
    if (strcmp(name, "ggml_cuda_fusion_count") == 0) {
        return (void *) ggml_cuda_fusion_count;
    }
    if (strcmp(name, GGML_VBR_BACKEND_IFACE_PROC) == 0) {
        return (void *)ggml_backend_cuda_vbr_iface;
    }
    if (strcmp(name, GGML_VBR_CROSS_DOMAIN_IFACE_V1_PROC) == 0) {
        return (void *)ggml_backend_cuda_vbr_cross_domain_iface_v1;
    }
#ifdef GGML_CUDA_Q8_MMV_TEST_INSTRUMENTATION
    if (strcmp(name, "ggml_cuda_q8_0_mmv_test_stats_reset") == 0) {
        return (void *) ggml_cuda_q8_0_mmv_test_stats_reset;
    }
    if (strcmp(name, "ggml_cuda_q8_0_mmv_test_stats_get") == 0) {
        return (void *) ggml_cuda_q8_0_mmv_test_stats_get;
    }
    if (strcmp(name, "ggml_cuda_q8_0_mmv_test_compute_capability") == 0) {
        return (void *) ggml_cuda_q8_0_mmv_test_compute_capability;
    }
#endif
#ifdef GGML_CUDA_MOE_CACHE_FLAT_HITS_TEST_INSTRUMENTATION
    if (strcmp(name, "ggml_cuda_moe_cache_flat_hits_test_stats_reset") == 0) {
        return (void *) ggml_cuda_moe_cache_flat_hits_test_stats_reset;
    }
    if (strcmp(name, "ggml_cuda_moe_cache_flat_hits_test_stats_get") == 0) {
        return (void *) ggml_cuda_moe_cache_flat_hits_test_stats_get;
    }
#endif
#ifdef GGML_CUDA_Q8_POST_SILU_TEST_INSTRUMENTATION
    if (strcmp(name, "ggml_cuda_q8_post_silu_test_graph_stats_reset") == 0) {
        return (void *) ggml_cuda_q8_post_silu_test_graph_stats_reset;
    }
    if (strcmp(name, "ggml_cuda_q8_post_silu_test_graph_stats_get") == 0) {
        return (void *) ggml_cuda_q8_post_silu_test_graph_stats_get;
    }
    if (strcmp(name, "ggml_cuda_q8_post_silu_test_kernel_stats_reset") == 0) {
        return (void *) ggml_cuda_q8_post_silu_test_kernel_stats_reset;
    }
    if (strcmp(name, "ggml_cuda_q8_post_silu_test_kernel_stats_get") == 0) {
        return (void *) ggml_cuda_q8_post_silu_test_kernel_stats_get;
    }
    if (strcmp(name, "ggml_cuda_q8_post_silu_test_compute_capability") == 0) {
        return (void *) ggml_cuda_q8_post_silu_test_compute_capability;
    }
#endif
#ifdef GGML_CUDA_HC_COMBINE_TEST_INSTRUMENTATION
    if (strcmp(name, "ggml_cuda_hc_combine_test_stats_reset") == 0) {
        return (void *) ggml_cuda_hc_combine_test_stats_reset;
    }
    if (strcmp(name, "ggml_cuda_hc_combine_test_stats_get") == 0) {
        return (void *) ggml_cuda_hc_combine_test_stats_get;
    }
#endif
#ifdef GGML_CUDA_HC_STREAM_MEAN_TEST_INSTRUMENTATION
    if (strcmp(name, "ggml_cuda_hc_stream_mean_test_stats_reset") == 0) {
        return (void *) ggml_cuda_hc_stream_mean_test_stats_reset;
    }
    if (strcmp(name, "ggml_cuda_hc_stream_mean_test_stats_get") == 0) {
        return (void *) ggml_cuda_hc_stream_mean_test_stats_get;
    }
#endif
#ifdef GGML_CUDA_HC_GROUPED_RMS_TEST_INSTRUMENTATION
    if (strcmp(name, "ggml_cuda_hc_grouped_rms_test_stats_reset") == 0) {
        return (void *) ggml_cuda_hc_grouped_rms_test_stats_reset;
    }
    if (strcmp(name, "ggml_cuda_hc_grouped_rms_test_stats_get") == 0) {
        return (void *) ggml_cuda_hc_grouped_rms_test_stats_get;
    }
#endif
    if (strcmp(name, "ggml_backend_step_capturable") == 0) {
        return (void *)ggml_backend_cuda_step_capturable;
    }
    if (strcmp(name, "ggml_backend_step_epoch") == 0) {
        return (void *)ggml_backend_cuda_step_epoch;
    }
    if (strcmp(name, "ggml_backend_step_wait_uploads") == 0) {
        return (void *)ggml_backend_cuda_step_wait_uploads;
    }
    if (strcmp(name, "ggml_backend_step_capture_begin") == 0) {
        return (void *)ggml_backend_cuda_step_capture_begin;
    }
    if (strcmp(name, "ggml_backend_step_capture_end") == 0) {
        return (void *)ggml_backend_cuda_step_capture_end;
    }
    if (strcmp(name, "ggml_backend_step_launch") == 0) {
        return (void *)ggml_backend_cuda_step_launch;
    }
    if (strcmp(name, "ggml_backend_step_free") == 0) {
        return (void *)ggml_backend_cuda_step_free;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor_rank_v2") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor_rank;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "dflash_cross_ring_gpu_alloc") == 0) {
        return (void *)dflash_cross_ring_gpu_alloc;
    }
    if (strcmp(name, "dflash_cross_ring_gpu_free") == 0) {
        return (void *)dflash_cross_ring_gpu_free;
    }
    if (strcmp(name, "dflash_cross_ring_gpu_write") == 0) {
        return (void *)dflash_cross_ring_gpu_write;
    }
    if (strcmp(name, "dflash_cross_ring_gpu_write_d2d") == 0) {
        return (void *)dflash_cross_ring_gpu_write_d2d;
    }
    if (strcmp(name, "dflash_cross_ring_gpu_read") == 0) {
        return (void *)dflash_cross_ring_gpu_read;
    }
    if (strcmp(name, "dflash_cross_ring_gpu_interleave") == 0) {
        return (void *)dflash_cross_ring_gpu_interleave;
    }
    if (strcmp(name, "dflash_cross_ring_gpu_set_tensor") == 0) {
        return (void *)dflash_cross_ring_gpu_set_tensor;
    }
    if (strcmp(name, "dflash_crosskv_alloc") == 0) {
        return (void *)dflash_crosskv_alloc;
    }
    if (strcmp(name, "dflash_crosskv_free") == 0) {
        return (void *)dflash_crosskv_free;
    }
    if (strcmp(name, "dflash_crosskv_write") == 0) {
        return (void *)dflash_crosskv_write;
    }
    if (strcmp(name, "dflash_crosskv_read_window") == 0) {
        return (void *)dflash_crosskv_read_window;
    }
    if (strcmp(name, "dflash_crosskv_sync") == 0) {
        return (void *)dflash_crosskv_sync;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                cudaDeviceProp prop;
                CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));
                dev_ctx->integrated = prop.integrated > 0;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
#if !defined(GGML_USE_MUSA)
        ggml_moe_cache_register(&reg);
#endif
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
