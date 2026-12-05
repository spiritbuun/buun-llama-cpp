#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "traits.h"
#include "iqp.h"
#include "exl3.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"
#include "common.h"
#include "tiled/tiled.h"

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

#include "../ggml-backend-moe-cache.h"

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#define GGML_CACHE_LINE  64

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];
float ggml_table_f32_e4m3[1 << 8];

#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>

#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0xffffU)
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16,
        .vec_dot_type             = GGML_TYPE_F16,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0_G128] = {
        .from_float               = quantize_row_q2_0_g128,
        .vec_dot                  = ggml_vec_dot_q2_0_g128_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_PTQ1_0] = {
        .from_float               = quantize_row_ptq1_0,
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_A32] = {
        .from_float               = quantize_row_q4_a32,
        .vec_dot                  = ggml_vec_dot_q4_a32_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_0_G128] = {
        .from_float               = quantize_row_q8_0_g128,
        .vec_dot                  = ggml_vec_dot_q8_0_g128_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_F8_E4M3] = {
        .from_float               = quantize_row_f8_e4m3,
        .vec_dot                  = ggml_vec_dot_f8_e4m3_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TURBO2_0] = {
        .from_float               = (ggml_from_float_t) quantize_row_turbo2_0_ref,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_TURBO3_0] = {
        .from_float               = (ggml_from_float_t) quantize_row_turbo3_0_ref,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_TURBO4_0] = {
        .from_float               = (ggml_from_float_t) quantize_row_turbo4_0_ref,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_TURBO8_0] = {
        .from_float               = (ggml_from_float_t) quantize_row_turbo8_0_ref,
        .vec_dot                  = NULL,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64) && !defined(_M_ARM64EC))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

// Threadpool def
struct ggml_threadpool {
    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    enum ggml_status ec;
    // Only the caller/thread 0 accesses this; published before launching workers.
    bool moe_preplanned;
    // Thread 0 only: activations saved when down's output aliases them.
    void * moe_acts_copy;
    size_t moe_acts_copy_size;
    int pin_mode; // ggml_cpu_pin_mode, fixed for the pool
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_threadpool * threadpool;
    int ith;
};

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
    uint8_t cpu_node[GGML_NUMA_MAX_CPUS]; // node of each hardware thread
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

void ggml_barrier(struct ggml_threadpool * tp) {
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }

#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#else
    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {
    atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value) {
    return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                g_state.numa.cpu_node[c] = (uint8_t) n;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    UNUSED(numa_flag);
    // TODO
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

bool ggml_numa_experts(void) {
    return g_state.numa.numa_strategy == GGML_NUMA_STRATEGY_EXPERTS && ggml_is_numa();
}

// the experts strategy leaves worker threads unpinned
static bool ggml_numa_pins_threads(void) {
    return ggml_is_numa() && !ggml_numa_experts();
}

// every expert's rows are split into this many equal parts, part k homed on node k
static int ggml_numa_expert_parts(void) {
    return ggml_numa_experts() ? (int) g_state.numa.n_nodes : 1;
}

// first row of part `part` of an expert with n_rows rows; part n_parts is the end
static int64_t ggml_numa_expert_part_row(int64_t n_rows, int part) {
    return n_rows * part / ggml_numa_expert_parts();
}

static int ggml_numa_current_node(void) {
#if defined(__gnu_linux__)
    const int cpu = sched_getcpu();
    return cpu >= 0 && (uint32_t) cpu < g_state.numa.total_cpus ? g_state.numa.cpu_node[cpu] : 0;
#else
    return 0;
#endif
}

#if defined(__gnu_linux__)
// the kernel intersects the node mask with the allowed CPUs, so this only fails when none remain
static int ggml_numa_pin_to_node(uint32_t node_num) {
    const struct ggml_numa_node * node = &g_state.numa.nodes[node_num];
    const size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);
    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }
    const int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    CPU_FREE(cpus);
    return rv;
}

struct ggml_numa_place_state {
    int fd;
    size_t offset;
    size_t row_size;
    int64_t n_rows;
    int64_t n_expert;
    atomic_int next[GGML_NUMA_MAX_NODES];
    atomic_bool unpinned;
};

struct ggml_numa_place_worker {
    struct ggml_numa_place_state * state;
    uint32_t node;
};

static void * ggml_numa_place_thread(void * data) {
    const struct ggml_numa_place_worker * w = data;
    struct ggml_numa_place_state * s = w->state;
    // a read off the home node would first-touch the pages onto the wrong node
    if (ggml_numa_pin_to_node(w->node) != 0) {
        atomic_store(&s->unpinned, true);
        return NULL;
    }

    const size_t buf_size = 4u << 20;
    char * buf = malloc(buf_size);
    if (buf == NULL) {
        return NULL;
    }
    // first touch: the page cache pages a read allocates land on the reading thread's node
    const size_t part_beg = s->row_size * ggml_numa_expert_part_row(s->n_rows, w->node);
    const size_t part_end = s->row_size * ggml_numa_expert_part_row(s->n_rows, w->node + 1);
    for (;;) {
        const int64_t e = atomic_fetch_add(&s->next[w->node], 1);
        if (e >= s->n_expert) {
            break;
        }
        const size_t beg = s->offset + (size_t) e * s->row_size * s->n_rows;
        for (size_t off = part_beg; off < part_end; off += buf_size) {
            const size_t n = MIN(buf_size, part_end - off);
            if (pread(s->fd, buf, n, (off_t) (beg + off)) <= 0) {
                break;
            }
        }
    }
    free(buf);
    return NULL;
}

// fraction of [offset, offset + size) of fd held in the page cache, or -1 if unknown
static double ggml_numa_cached_fraction(int fd, size_t offset, size_t size) {
    const size_t page_size = (size_t) sysconf(_SC_PAGESIZE);
    const size_t beg = offset & ~(page_size - 1);
    const size_t len = ((offset + size + page_size - 1) & ~(page_size - 1)) - beg;
    void * map = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, (off_t) beg);
    if (map == MAP_FAILED) {
        return -1.0;
    }
    const size_t n_pages = len / page_size;
    unsigned char * vec = malloc(n_pages);
    size_t n_cached = 0;
    const bool ok = vec != NULL && mincore(map, len, vec) == 0;
    for (size_t i = 0; ok && i < n_pages; ++i) {
        n_cached += vec[i] & 1;
    }
    free(vec);
    munmap(map, len);
    return ok ? (double) n_cached / (double) n_pages : -1.0;
}
#endif

bool ggml_numa_place_experts(int fd, size_t offset, size_t row_size, int64_t n_rows, int64_t n_expert) {
    const size_t expert_size = row_size * n_rows;
    if (!ggml_numa_experts() || expert_size == 0 || n_expert < 2) {
        return false;
    }
#if defined(__gnu_linux__)
    // Placement can only home a cached page by dropping and re-reading it (moving it needs
    // move_pages, which containers usually deny), so it runs on cold experts only. A warm cache
    // most often comes from an earlier placed load, and re-reading it from disk costs far more
    // load time than misplaced pages cost decode.
    if (ggml_numa_cached_fraction(fd, offset, expert_size * n_expert) >= 0.5) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: experts already page-cached, keeping their pages where they are (drop the page cache to re-place them)\n", __func__);
        }
        return false;
    }
    // A private open file description, so its readahead state is ours: readahead past an
    // expert's end would first-touch the next expert's pages from the wrong node.
    char path[64];
    snprintf(path, sizeof(path), "/proc/self/fd/%d", fd);
    struct ggml_numa_place_state state = { .fd = open(path, O_RDONLY), .offset = offset,
        .row_size = row_size, .n_rows = n_rows, .n_expert = n_expert };
    if (state.fd < 0) {
        return false;
    }
    // drops only pages no process maps, so the experts must not have been touched yet
    posix_fadvise(state.fd, (off_t) offset, (off_t) (expert_size * n_expert), POSIX_FADV_DONTNEED);
    posix_fadvise(state.fd, 0, 0, POSIX_FADV_RANDOM);

    // the reads are I/O bound; a few threads per node keep the device queue full
    enum { THREADS_PER_NODE = 8 };
    pthread_t threads[GGML_NUMA_MAX_NODES * THREADS_PER_NODE];
    struct ggml_numa_place_worker workers[GGML_NUMA_MAX_NODES * THREADS_PER_NODE];
    int n_threads = 0;
    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        const struct ggml_numa_node * node = &g_state.numa.nodes[n];
        for (uint32_t i = 0; i < MIN(node->n_cpus, (uint32_t) THREADS_PER_NODE); ++i) {
            workers[n_threads] = (struct ggml_numa_place_worker) { &state, n };
            if (ggml_thread_create(&threads[n_threads], NULL, ggml_numa_place_thread, &workers[n_threads]) == 0) {
                n_threads++;
            }
        }
    }
    for (int i = 0; i < n_threads; ++i) {
        ggml_thread_join(threads[i], NULL);
    }
    close(state.fd);
    return n_threads > 0 && !atomic_load(&state.unpinned);
#else
    GGML_UNUSED(fd);
    GGML_UNUSED(offset);
    GGML_UNUSED(n_rows);
    return false;
#endif
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

// ggml_compute_forward_mul_mat

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                float * dst_col = (float*)((char*)dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3));

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ir0 += num_rows_per_vec_dot) {
                    vec_dot(ne00, &tmp[ir0 - iir0], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }

                for (int cn = 0; cn < num_rows_per_vec_dot; ++cn) {
                    memcpy(&dst_col[iir0 + cn * nb1 / nb0], tmp + (cn * 16), (MIN(iir0 + blck_0, ir0_end) - iir0) * sizeof(float));
                }
            }
        }
    }
}

static float ggml_cpu_quant_scale_value(const struct ggml_tensor * scale, int64_t row) {
    if (scale->type == GGML_TYPE_F32) {
        return ((const float *) scale->data)[row];
    }
    if (scale->type == GGML_TYPE_F16) {
        return ggml_fp16_to_fp32(((const ggml_fp16_t *) scale->data)[row]);
    }
    GGML_ASSERT(scale->type == GGML_TYPE_BF16);
    return ggml_bf16_to_fp32(((const ggml_bf16_t *) scale->data)[row]);
}

static void ggml_compute_forward_mul_mat_i8_channel(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input = dst->src[1];
    const struct ggml_tensor * weight_scale = dst->src[2];
    const struct ggml_tensor * input_scale = dst->src[3];
    GGML_ASSERT(weight->type == GGML_TYPE_I8 && input->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t m = input->ne[1];
    const int64_t r2 = input->ne[2] / weight->ne[2];
    const int64_t r3 = input->ne[3] / weight->ne[3];
    const int64_t total = n * m * input->ne[2] * input->ne[3];

    for (int64_t index = params->ith; index < total; index += params->nth) {
        int64_t rem = index;
        const int64_t row = rem % n; rem /= n;
        const int64_t token = rem % m; rem /= m;
        const int64_t i2 = rem % input->ne[2];
        const int64_t i3 = rem / input->ne[2];
        const int64_t w2 = i2 / r2;
        const int64_t w3 = i3 / r3;
        const int8_t * w = (const int8_t *) ((const char *) weight->data +
            row * weight->nb[1] + w2 * weight->nb[2] + w3 * weight->nb[3]);
        const float * x = (const float *) ((const char *) input->data +
            token * input->nb[1] + i2 * input->nb[2] + i3 * input->nb[3]);

        float sx;
        int32_t zero_point = 0;
        float outlier_threshold = 0.0f;
        if (input_scale != NULL) {
            if (input_scale->type == GGML_TYPE_I64) {
                memcpy(&sx, input_scale->data, sizeof(sx));
                int8_t zero_point_i8;
                memcpy(&zero_point_i8, (const char *) input_scale->data + sizeof(sx), sizeof(zero_point_i8));
                zero_point = zero_point_i8;
            } else if (input_scale->type == GGML_TYPE_I32) {
                memcpy(&outlier_threshold, input_scale->data, sizeof(outlier_threshold));
                float max_abs = 0.0f;
                for (int64_t col = 0; col < k; ++col) {
                    bool outlier = false;
                    for (int64_t other_token = 0; other_token < m && !outlier; ++other_token) {
                        const float * other = (const float *) ((const char *) input->data +
                            other_token * input->nb[1] + i2 * input->nb[2] + i3 * input->nb[3]);
                        outlier = fabsf(other[col]) > outlier_threshold;
                    }
                    const float value = fabsf(x[col]);
                    if (outlier_threshold <= 0.0f || !outlier) {
                        max_abs = MAX(max_abs, value);
                    }
                }
                sx = max_abs / 127.0f;
            } else {
                GGML_ASSERT(input_scale->type == GGML_TYPE_F32);
                sx = *(const float *) input_scale->data;
            }
        } else {
            float max_abs = 0.0f;
            for (int64_t col = 0; col < k; ++col) {
                max_abs = MAX(max_abs, fabsf(x[col]));
            }
            sx = max_abs / 127.0f;
        }
        const float inverse = sx == 0.0f ? 0.0f : 1.0f / sx;
        int32_t sum = 0;
        int32_t weight_sum = 0;
        float outlier_sum = 0.0f;
        for (int64_t col = 0; col < k; ++col) {
            bool outlier = false;
            for (int64_t other_token = 0; other_token < m && outlier_threshold > 0.0f && !outlier; ++other_token) {
                const float * other = (const float *) ((const char *) input->data +
                    other_token * input->nb[1] + i2 * input->nb[2] + i3 * input->nb[3]);
                outlier = fabsf(other[col]) > outlier_threshold;
            }
            const float rounded = outlier ? 0.0f : nearbyintf(x[col] * inverse) + zero_point;
            const int32_t q = (int32_t) MAX(-128.0f, MIN(127.0f, rounded));
            sum += (int32_t) w[col] * q;
            weight_sum += w[col];
            if (outlier) {
                outlier_sum += (float) w[col] * x[col];
            }
        }
        float * out = (float *) ((char *) dst->data +
            row * dst->nb[0] + token * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        const float sw = ggml_cpu_quant_scale_value(weight_scale, row);
        *out = (float) (sum - zero_point * weight_sum) * sx * sw + outlier_sum * sw;
    }
}

static void ggml_compute_forward_mul_mat_w8a16(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input = dst->src[1];
    const struct ggml_tensor * bundle = dst->src[2];
    GGML_ASSERT((weight->type == GGML_TYPE_I8 || weight->type == GGML_TYPE_F8_E4M3) &&
        input->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        bundle->type == GGML_TYPE_I8);
    const struct ggml_w8a16_scale_header * header =
        (const struct ggml_w8a16_scale_header *) bundle->data;
    GGML_ASSERT(header->magic == GGML_W8A16_SCALE_MAGIC && header->version == 1 &&
        header->n_channels == weight->ne[1] && header->total_size == bundle->ne[0] &&
        header->values_offset + header->n_channels * sizeof(ggml_bf16_t) <= header->total_size);
    const ggml_bf16_t * scales = (const ggml_bf16_t *)
        ((const uint8_t *) bundle->data + header->values_offset);

    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t m = input->ne[1];
    const int64_t r2 = input->ne[2] / weight->ne[2];
    const int64_t r3 = input->ne[3] / weight->ne[3];
    const int64_t total = n * m * input->ne[2] * input->ne[3];
    for (int64_t index = params->ith; index < total; index += params->nth) {
        int64_t rem = index;
        const int64_t row = rem % n; rem /= n;
        const int64_t token = rem % m; rem /= m;
        const int64_t i2 = rem % input->ne[2];
        const int64_t i3 = rem / input->ne[2];
        const int64_t w2 = i2 / r2;
        const int64_t w3 = i3 / r3;
        const uint8_t * w = (const uint8_t *) weight->data +
            row * weight->nb[1] + w2 * weight->nb[2] + w3 * weight->nb[3];
        const float * x = (const float *) ((const char *) input->data +
            token * input->nb[1] + i2 * input->nb[2] + i3 * input->nb[3]);
        const float scale = ggml_bf16_to_fp32(scales[row]);
        float sum = 0.0f;
        for (int64_t col = 0; col < k; ++col) {
            const float code = weight->type == GGML_TYPE_I8 ?
                (float) ((const int8_t *) w)[col] : ggml_e4m3_to_fp32(w[col]);
            const float value = ggml_bf16_to_fp32(ggml_fp32_to_bf16(code * scale));
            sum += value * x[col];
        }
        float * out = (float *) ((char *) dst->data +
            row * dst->nb[0] + token * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        *out = sum;
    }
}

static void ggml_compute_forward_mul_mat_f8_quantized_input(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input = dst->src[1];
    const struct ggml_tensor * weight_scale = dst->src[2];
    const struct ggml_tensor * input_scale = dst->src[3];
    GGML_ASSERT(weight->type == GGML_TYPE_F8_E4M3 && input->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);

    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t m = input->ne[1];
    const int64_t r2 = input->ne[2] / weight->ne[2];
    const int64_t r3 = input->ne[3] / weight->ne[3];
    const int64_t total = n * m * input->ne[2] * input->ne[3];
    const struct ggml_type_traits * f8 = ggml_get_type_traits(GGML_TYPE_F8_E4M3);

    for (int64_t index = params->ith; index < total; index += params->nth) {
        int64_t rem = index;
        const int64_t row = rem % n; rem /= n;
        const int64_t token = rem % m; rem /= m;
        const int64_t i2 = rem % input->ne[2];
        const int64_t i3 = rem / input->ne[2];
        const int64_t w2 = i2 / r2;
        const int64_t w3 = i3 / r3;
        const uint8_t * w = (const uint8_t *) ((const char *) weight->data +
            row * weight->nb[1] + w2 * weight->nb[2] + w3 * weight->nb[3]);
        const float * x = (const float *) ((const char *) input->data +
            token * input->nb[1] + i2 * input->nb[2] + i3 * input->nb[3]);

        float sx;
        if (input_scale->type == GGML_TYPE_F32) {
            sx = *(const float *) input_scale->data;
        } else {
            float max_abs = 0.0f;
            for (int64_t col = 0; col < k; ++col) {
                max_abs = MAX(max_abs, fabsf(x[col]));
            }
            int32_t marker;
            memcpy(&marker, input_scale->data, sizeof(marker));
            float upper_bound;
            memcpy(&upper_bound, &marker, sizeof(upper_bound));
            if (upper_bound > 0.0f) {
                max_abs = MIN(max_abs, upper_bound);
            }
            sx = max_abs / 448.0f;
        }
        const float inverse = sx == 0.0f ? 0.0f : 1.0f / sx;
        float sum = 0.0f;
        for (int64_t col = 0; col < k; ++col) {
            uint8_t q;
            float xq;
            float wf;
            const float normalized = x[col] * inverse;
            f8->from_float_ref(&normalized, &q, 1);
            f8->to_float(&q, &xq, 1);
            f8->to_float(w + col, &wf, 1);
            sum += wf * xq * sx;
        }
        float * out = (float *) ((char *) dst->data +
            row * dst->nb[0] + token * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        *out = weight_scale == NULL ? sum : sum * ggml_cpu_quant_scale_value(weight_scale, row);
    }
}

static void ggml_compute_forward_mul_mat_f8_channel(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input  = dst->src[1];
    const struct ggml_tensor * scale  = dst->src[2];
    GGML_ASSERT(weight->type == GGML_TYPE_F8_E4M3 && input->type == GGML_TYPE_F32 &&
        scale != NULL && (scale->type == GGML_TYPE_BF16 || scale->type == GGML_TYPE_F32) && dst->type == GGML_TYPE_F32 &&
        scale->ne[0] == weight->ne[1] && scale->ne[1] == 1 &&
        scale->ne[2] == 1 && scale->ne[3] == 1);

    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t m = input->ne[1];
    const int64_t r2 = input->ne[2] / weight->ne[2];
    const int64_t r3 = input->ne[3] / weight->ne[3];
    const int64_t total = n * m * input->ne[2] * input->ne[3];
    for (int64_t index = params->ith; index < total; index += params->nth) {
        int64_t rem = index;
        const int64_t row = rem % n; rem /= n;
        const int64_t token = rem % m; rem /= m;
        const int64_t i2 = rem % input->ne[2];
        const int64_t i3 = rem / input->ne[2];
        const int64_t w2 = i2 / r2;
        const int64_t w3 = i3 / r3;
        const uint8_t * w = (const uint8_t *) weight->data +
            row * weight->nb[1] + w2 * weight->nb[2] + w3 * weight->nb[3];
        const float * x = (const float *) ((const char *) input->data +
            token * input->nb[1] + i2 * input->nb[2] + i3 * input->nb[3]);
        float sum = 0.0f;
        for (int64_t col = 0; col < k; ++col) {
            sum += ggml_e4m3_to_fp32(w[col]) * x[col];
        }
        float * out = (float *) ((char *) dst->data +
            row * dst->nb[0] + token * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        *out = sum * ggml_cpu_quant_scale_value(scale, row);
    }
}

static void ggml_compute_forward_mul_mat_f8_block_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input  = dst->src[1];
    const struct ggml_tensor * scale  = dst->src[2];
    GGML_ASSERT(weight->type == GGML_TYPE_F8_E4M3 && input->type == GGML_TYPE_F32 &&
                scale != NULL && scale->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                weight->ne[0] % 128 == 0 && weight->ne[1] % 128 == 0 &&
                weight->ne[3] == 1 && input->ne[2] == weight->ne[2] && input->ne[3] == 1 &&
                scale->ne[0] == weight->ne[1] * weight->ne[2] / 128 &&
                scale->ne[1] == weight->ne[0] / 128 && scale->ne[2] == 1 && scale->ne[3] == 1);

    const int64_t k       = weight->ne[0];
    const int64_t n       = weight->ne[1];
    const int64_t batches = weight->ne[2];
    const int64_t m       = input->ne[1];
    const int64_t total   = n * m * batches;
    const int64_t n_blocks = n / 128;
    const int64_t all_n_blocks = n_blocks * batches;
    const float * scales = (const float *) scale->data;

    for (int64_t index = params->ith; index < total; index += params->nth) {
        int64_t rem = index;
        const int64_t row = rem % n; rem /= n;
        const int64_t token = rem % m; rem /= m;
        const int64_t batch = rem;
        const uint8_t * w = (const uint8_t *) weight->data +
            row * weight->nb[1] + batch * weight->nb[2];
        const float * x = (const float *) ((const char *) input->data +
            token * input->nb[1] + batch * input->nb[2]);

        float sum = 0.0f;
        for (int64_t col = 0; col < k; ++col) {
            const float block_scale = scales[
                (col / 128) * all_n_blocks + batch * n_blocks + row / 128];
            const float dequant = ggml_bf16_to_fp32(ggml_fp32_to_bf16(
                ggml_e4m3_to_fp32(w[col]) * block_scale));
            sum += dequant * x[col];
        }
        float * out = (float *) ((char *) dst->data +
            row * dst->nb[0] + token * dst->nb[1] + batch * dst->nb[2]);
        *out = sum;
    }
}

static void ggml_compute_forward_mul_mat_mxfp8_quantized_input(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input = dst->src[1];
    const struct ggml_tensor * weight_scale = dst->src[2];
    const struct ggml_tensor * marker = dst->src[3];
    GGML_ASSERT(weight->type == GGML_TYPE_F8_E4M3 && input->type == GGML_TYPE_F32 &&
                weight_scale != NULL && weight_scale->type == GGML_TYPE_I8 &&
                marker != NULL && marker->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);

    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t m = input->ne[1];
    const int64_t total = n * m;

    for (int64_t index = params->ith; index < total; index += params->nth) {
        const int64_t row = index % n;
        const int64_t token = index / n;
        const uint8_t * w = (const uint8_t *) weight->data + row * weight->nb[1];
        const uint8_t * sw = (const uint8_t *) weight_scale->data + row * weight_scale->nb[1];
        const float * x = (const float *) ((const char *) input->data + token * input->nb[1]);
        float sum = 0.0f;
        for (int64_t block = 0; block < k / 32; ++block) {
            float amax = 0.0f;
            for (int col = 0; col < 32; ++col) {
                amax = MAX(amax, fabsf(x[block * 32 + col]));
            }
            int exponent = amax > 0.0f ? (int) ceilf(log2f(amax / 448.0f)) + 127 : 0;
            exponent = MAX(0, MIN(254, exponent));
            const float input_scale = ldexpf(1.0f, exponent - 127);
            const float weight_scale_value = ldexpf(1.0f, (int) sw[block] - 127);
            for (int col = 0; col < 32; ++col) {
                const int64_t offset = block * 32 + col;
                const uint8_t qx = ggml_fp32_to_e4m3(x[offset] / input_scale);
                sum += ggml_e4m3_to_fp32(w[offset]) * weight_scale_value *
                       ggml_e4m3_to_fp32(qx) * input_scale;
            }
        }
        ((float *) ((char *) dst->data + token * dst->nb[1]))[row] = sum;
    }
}

static void ggml_compute_forward_mul_mat_grouped_fp8_quantized_input(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input = dst->src[1];
    const struct ggml_tensor * weight_scale = dst->src[2];
    const struct ggml_tensor * marker = dst->src[3];
    GGML_ASSERT(weight->type == GGML_TYPE_F8_E4M3 && input->type == GGML_TYPE_F32 &&
                weight_scale != NULL && weight_scale->type == GGML_TYPE_BF16 &&
                marker != NULL && marker->type == GGML_TYPE_I16 && dst->type == GGML_TYPE_F32);

    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t m = input->ne[1];
    const int64_t total = n * m;

    for (int64_t index = params->ith; index < total; index += params->nth) {
        const int64_t row = index % n;
        const int64_t token = index / n;
        const uint8_t * w = (const uint8_t *) weight->data + row * weight->nb[1];
        const ggml_bf16_t * sw = (const ggml_bf16_t *) ((const char *) weight_scale->data + row * weight_scale->nb[1]);
        const float * x = (const float *) ((const char *) input->data + token * input->nb[1]);
        float sum = 0.0f;
        for (int64_t block = 0; block < k / 32; ++block) {
            float amax = 0.0f;
            for (int col = 0; col < 32; ++col) {
                amax = MAX(amax, fabsf(x[block * 32 + col]));
            }
            const ggml_bf16_t input_scale_bf16 = ggml_fp32_to_bf16(amax / 448.0f);
            const float input_scale = ggml_bf16_to_fp32(input_scale_bf16);
            const float weight_scale_value = ggml_bf16_to_fp32(sw[block]);
            for (int col = 0; col < 32; ++col) {
                const int64_t offset = block * 32 + col;
                const uint8_t qx = ggml_fp32_to_e4m3(input_scale == 0.0f ? 0.0f : x[offset] / input_scale);
                sum += ggml_e4m3_to_fp32(w[offset]) * weight_scale_value *
                       ggml_e4m3_to_fp32(qx) * input_scale;
            }
        }
        ((float *) ((char *) dst->data + token * dst->nb[1]))[row] = sum;
    }
}

static uint32_t ggml_bnb_source_scale_block(
        const struct ggml_bnb_scale_header * header, uint32_t block) {
    if (header->layout == GGML_BNB_SCALE_LAYOUT_NONE) {
        return block;
    }

    GGML_ASSERT((header->layout == GGML_BNB_SCALE_LAYOUT_ROWS ||
                 header->layout == GGML_BNB_SCALE_LAYOUT_COLUMNS) &&
                header->layout_rows > 0 && header->layout_cols > 0 &&
                header->layout_cols % header->block_size == 0 &&
                header->layout_n_key_heads > 0 && header->layout_values_per_key > 0 &&
                header->layout_head_span > 0);
    const uint32_t row_blocks = header->layout_cols / header->block_size;
    const uint32_t row = block / row_blocks;
    const uint32_t col_block = block % row_blocks;
    if (header->layout == GGML_BNB_SCALE_LAYOUT_ROWS) {
        if (row < header->layout_prefix) {
            return block;
        }
        const uint32_t relative = row - header->layout_prefix;
        const uint32_t dst_head = relative / header->layout_head_span;
        const uint32_t lane = relative % header->layout_head_span;
        const uint32_t v = dst_head / header->layout_n_key_heads;
        const uint32_t k = dst_head % header->layout_n_key_heads;
        const uint32_t src_head = k * header->layout_values_per_key + v;
        return (header->layout_prefix + src_head * header->layout_head_span + lane) * row_blocks + col_block;
    }

    GGML_ASSERT(header->layout == GGML_BNB_SCALE_LAYOUT_COLUMNS);
    const uint32_t dst_head = col_block / header->layout_head_span;
    const uint32_t lane = col_block % header->layout_head_span;
    const uint32_t v = dst_head / header->layout_n_key_heads;
    const uint32_t k = dst_head % header->layout_n_key_heads;
    const uint32_t src_head = k * header->layout_values_per_key + v;
    return row * row_blocks + src_head * header->layout_head_span + lane;
}

static float ggml_bnb_block_scale(const struct ggml_bnb_scale_header * header, uint32_t block) {
    block = ggml_bnb_source_scale_block(header, block);
    GGML_ASSERT(block < header->n_blocks);
    const uint8_t * bundle = (const uint8_t *) header;
    if (header->nested_block_size == 0) {
        float value;
        memcpy(&value, bundle + header->absmax_offset + (size_t) block * sizeof(value), sizeof(value));
        return value;
    }
    const uint8_t code = bundle[header->absmax_offset + block];
    float nested_absmax;
    float nested_value;
    memcpy(&nested_absmax,
           bundle + header->nested_absmax_offset + (size_t) (block / header->nested_block_size) * sizeof(float),
           sizeof(nested_absmax));
    memcpy(&nested_value,
           bundle + header->nested_quant_map_offset + (size_t) code * sizeof(float), sizeof(nested_value));
    return nested_value * nested_absmax + header->nested_offset;
}

static void ggml_compute_forward_mul_mat_bnb4(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input = dst->src[1];
    const struct ggml_tensor * scale = dst->src[2];
    GGML_ASSERT((weight->type == GGML_TYPE_BNB_NF4 || weight->type == GGML_TYPE_BNB_FP4) &&
                input->type == GGML_TYPE_F32 && scale != NULL && scale->type == GGML_TYPE_I8 &&
                dst->type == GGML_TYPE_F32 && weight->ne[2] == 1 && weight->ne[3] == 1 &&
                input->ne[2] == 1 && input->ne[3] == 1);

    const struct ggml_bnb_scale_header * header = (const struct ggml_bnb_scale_header *) scale->data;
    GGML_ASSERT(header->magic == GGML_BNB_SCALE_MAGIC && header->version == 1 &&
                header->block_size == 64 && header->n_blocks == ggml_nelements(weight) / 64);
    const uint8_t * bundle = (const uint8_t *) scale->data;
    const float * codebook = (const float *) (bundle + header->quant_map_offset);
    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t m = input->ne[1];
    const int64_t total = n * m;

    for (int64_t index = params->ith; index < total; index += params->nth) {
        const int64_t row = index % n;
        const int64_t token = index / n;
        const uint8_t * packed = (const uint8_t *) weight->data + row * weight->nb[1];
        const float * x = (const float *) ((const char *) input->data + token * input->nb[1]);
        float sum = 0.0f;
        for (int64_t col = 0; col < k; ++col) {
            const uint8_t byte = packed[col / 2];
            const uint8_t code = (col & 1) ? (byte & 0x0f) : (byte >> 4);
            const uint32_t block = ((uint64_t) row * k + col) / header->block_size;
            // BitsAndBytes materializes 4-bit weights in the tensor's declared
            // compute dtype before GEMM.  Preserve that BF16 rounding contract
            // even though this reference path accumulates in FP32.
            const ggml_bf16_t value = ggml_fp32_to_bf16(
                codebook[code] * ggml_bnb_block_scale(header, block));
            sum += ggml_bf16_to_fp32(value) * x[col];
        }
        ((float *) ((char *) dst->data + token * dst->nb[1]))[row] = sum;
    }
}

static float ggml_gptq_ao_scale(
        const struct ggml_gptq_ao_header * header, uint32_t group, uint32_t row) {
    const uint8_t * bundle = (const uint8_t *) header;
    uint16_t bits;
    memcpy(&bits, bundle + header->scales_offset +
        ((size_t) group * header->rows + row) * sizeof(bits), sizeof(bits));
    if (header->scale_type == 1) {
        ggml_bf16_t value;
        memcpy(&value, &bits, sizeof(value));
        return ggml_bf16_to_fp32(value);
    }
    return ggml_fp16_to_fp32(bits);
}

static void ggml_compute_forward_mul_mat_gptq_ao(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input = dst->src[1];
    const struct ggml_tensor * auxiliary = dst->src[2];
    GGML_ASSERT(weight->type == GGML_TYPE_GPTQ_AO && input->type == GGML_TYPE_F32 &&
                auxiliary != NULL && auxiliary->type == GGML_TYPE_I8 && dst->type == GGML_TYPE_F32 &&
                weight->ne[2] == 1 && weight->ne[3] == 1 && input->ne[2] == 1 && input->ne[3] == 1);
    const struct ggml_gptq_ao_header * header =
        (const struct ggml_gptq_ao_header *) auxiliary->data;
    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t m = input->ne[1];
    GGML_ASSERT(header->magic == GGML_GPTQ_AO_MAGIC && header->version == 1 &&
                header->cols == (uint32_t) k && header->rows == (uint32_t) n &&
                (header->scale_type == 0 || header->scale_type == 1));
    const uint8_t * bundle = (const uint8_t *) header;
    const uint8_t * zeros = bundle + header->zeros_offset;
    const uint16_t * g_idx = (const uint16_t *) (bundle + header->g_idx_offset);
    const uint8_t * packed = (const uint8_t *) weight->data;
    const int64_t total = n * m;
    for (int64_t index = params->ith; index < total; index += params->nth) {
        const uint32_t row = index % n;
        const int64_t token = index / n;
        const float * x = (const float *) ((const char *) input->data + token * input->nb[1]);
        float sum = 0.0f;
        for (uint32_t col = 0; col < (uint32_t) k; ++col) {
            uint32_t word;
            memcpy(&word, packed + (((size_t) (col / 8) * n + row) * sizeof(word)), sizeof(word));
            const uint8_t code = (word >> (4 * (col % 8))) & 0x0f;
            const uint16_t group = g_idx[col];
            const uint8_t zero = zeros[(size_t) group * n + row];
            sum += ((float) code - zero) * ggml_gptq_ao_scale(header, group, row) * x[col];
        }
        ((float *) ((char *) dst->data + token * dst->nb[1]))[row] = sum;
    }
}

static void ggml_compute_forward_mul_mat_q4_a32_quantized_input(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input = dst->src[1];
    const struct ggml_tensor * input_scale = dst->src[3];
    GGML_ASSERT(weight->type == GGML_TYPE_Q4_A32 && input->type == GGML_TYPE_F32 &&
                dst->type == GGML_TYPE_F32 && input_scale != NULL);

    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t m = input->ne[1];
    const int64_t r2 = input->ne[2] / weight->ne[2];
    const int64_t r3 = input->ne[3] / weight->ne[3];
    const int64_t total = n * m * input->ne[2] * input->ne[3];

    for (int64_t index = params->ith; index < total; index += params->nth) {
        int64_t rem = index;
        const int64_t row = rem % n; rem /= n;
        const int64_t token = rem % m; rem /= m;
        const int64_t i2 = rem % input->ne[2];
        const int64_t i3 = rem / input->ne[2];
        const int64_t w2 = i2 / r2;
        const int64_t w3 = i3 / r3;
        const block_q4_a32 * blocks = (const block_q4_a32 *) ((const char *) weight->data +
            row * weight->nb[1] + w2 * weight->nb[2] + w3 * weight->nb[3]);
        const float * x = (const float *) ((const char *) input->data +
            token * input->nb[1] + i2 * input->nb[2] + i3 * input->nb[3]);

        const bool fp8_input = input_scale->type == GGML_TYPE_I16;
        float sx;
        if (input_scale->type == GGML_TYPE_F32) {
            sx = *(const float *) input_scale->data;
        } else {
            float max_abs = 0.0f;
            for (int64_t col = 0; col < k; ++col) {
                max_abs = MAX(max_abs, fabsf(x[col]));
            }
            sx = max_abs / (fp8_input ? 448.0f : 127.0f);
        }
        const float inverse = sx == 0.0f ? 0.0f : 1.0f / sx;
        float sum = 0.0f;
        for (int64_t col = 0; col < k; ++col) {
            const float rounded = fp8_input ?
                ggml_e4m3_to_fp32(ggml_fp32_to_e4m3(x[col] * inverse)) :
                MAX(-128.0f, MIN(127.0f, nearbyintf(x[col] * inverse)));
            const block_q4_a32 * block = &blocks[col / QK4_A32];
            const int offset = col % QK4_A32;
            const int group = offset / QG4_A32;
            const int code = (block->qs[offset / 2] >> (4 * (offset % 2))) & 0x0f;
            const int zero = (block->z[group / 2] >> (4 * (group % 2))) & 0x0f;
            const ggml_bf16_t db = { block->d[group] };
            sum += (float) (code - zero) * rounded * ggml_bf16_to_fp32(db);
        }
        float * out = (float *) ((char *) dst->data +
            row * dst->nb[0] + token * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        *out = sum * sx;
    }
}

static int8_t ggml_nearest_mxfp4_doubled(float value) {
    static const int8_t magnitudes[8] = { 0, 1, 2, 3, 4, 6, 8, 12 };
    const float magnitude = fabsf(value);
    int8_t best = magnitudes[0];
    float best_error = magnitude;
    for (int i = 1; i < 8; ++i) {
        const float error = fabsf(magnitude - 0.5f * magnitudes[i]);
        if (error < best_error) {
            best = magnitudes[i];
            best_error = error;
        }
    }
    return value < 0.0f ? -best : best;
}

static int8_t ggml_mxfp4_doubled(uint8_t code) {
    static const int8_t magnitudes[8] = { 0, 1, 2, 3, 4, 6, 8, 12 };
    return code < 8 ? magnitudes[code] : -magnitudes[code & 7];
}

static void ggml_compute_forward_mul_mat_mxfp4_quantized_input(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * weight = dst->src[0];
    const struct ggml_tensor * input = dst->src[1];
    const struct ggml_tensor * marker = dst->src[3];
    GGML_ASSERT(weight->type == GGML_TYPE_MXFP4 && input->type == GGML_TYPE_F32 &&
                dst->type == GGML_TYPE_F32 && marker != NULL && marker->type == GGML_TYPE_I32);

    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    const int64_t m = input->ne[1];
    const int64_t r2 = input->ne[2] / weight->ne[2];
    const int64_t r3 = input->ne[3] / weight->ne[3];
    const int64_t total = n * m * input->ne[2] * input->ne[3];

    for (int64_t index = params->ith; index < total; index += params->nth) {
        int64_t rem = index;
        const int64_t row = rem % n; rem /= n;
        const int64_t token = rem % m; rem /= m;
        const int64_t i2 = rem % input->ne[2];
        const int64_t i3 = rem / input->ne[2];
        const int64_t w2 = i2 / r2;
        const int64_t w3 = i3 / r3;
        const block_mxfp4 * blocks = (const block_mxfp4 *) ((const char *) weight->data +
            row * weight->nb[1] + w2 * weight->nb[2] + w3 * weight->nb[3]);
        const float * x = (const float *) ((const char *) input->data +
            token * input->nb[1] + i2 * input->nb[2] + i3 * input->nb[3]);

        float sum = 0.0f;
        for (int64_t block_index = 0; block_index < k / QK_MXFP4; ++block_index) {
            float max_abs = 0.0f;
            for (int col = 0; col < QK_MXFP4; ++col) {
                max_abs = MAX(max_abs, fabsf(x[block_index * QK_MXFP4 + col]));
            }
            int exponent = max_abs > 0.0f ? (int) nearbyintf(log2f(max_abs)) - 2 + 127 : 0;
            exponent = MAX(0, MIN(254, exponent));
            const float input_scale = ldexpf(1.0f, exponent - 127);
            const float weight_scale = GGML_E8M0_TO_FP32_HALF(blocks[block_index].e);
            int dot = 0;
            for (int col = 0; col < QK_MXFP4; ++col) {
                const int packed_index = col % (QK_MXFP4 / 2);
                const uint8_t code = col < QK_MXFP4 / 2 ?
                    blocks[block_index].qs[packed_index] & 0x0f :
                    blocks[block_index].qs[packed_index] >> 4;
                const int8_t qx = ggml_nearest_mxfp4_doubled(
                    x[block_index * QK_MXFP4 + col] / input_scale);
                dot += ggml_mxfp4_doubled(code) * qx;
            }
            sum += 0.5f * weight_scale * input_scale * dot;
        }
        float * out = (float *) ((char *) dst->data +
            row * dst->nb[0] + token * dst->nb[1] + i2 * dst->nb[2] + i3 * dst->nb[3]);
        *out = sum;
    }
}

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (ggml_type_is_exl3(src0->type)) {
        ggml_cpu_exl3_compute(params, dst);
        return;
    }

    if (src0->type == GGML_TYPE_F8_E4M3 && dst->src[2] != NULL &&
            dst->src[2]->type == GGML_TYPE_I8 && dst->src[3] != NULL) {
        ggml_compute_forward_mul_mat_mxfp8_quantized_input(params, dst);
        return;
    }
    if ((src0->type == GGML_TYPE_BNB_NF4 || src0->type == GGML_TYPE_BNB_FP4) &&
            dst->src[2] != NULL) {
        ggml_compute_forward_mul_mat_bnb4(params, dst);
        return;
    }
    if (src0->type == GGML_TYPE_GPTQ_AO && dst->src[2] != NULL) {
        ggml_compute_forward_mul_mat_gptq_ao(params, dst);
        return;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && dst->src[2] != NULL &&
            dst->src[2]->type == GGML_TYPE_BF16 && dst->src[3] != NULL &&
            dst->src[3]->type == GGML_TYPE_I16) {
        ggml_compute_forward_mul_mat_grouped_fp8_quantized_input(params, dst);
        return;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && dst->src[2] != NULL &&
            dst->src[2]->type == GGML_TYPE_F32 && dst->src[3] == NULL &&
            src0->ne[0] % 128 == 0 && src0->ne[1] % 128 == 0 &&
            src0->ne[3] == 1 && src1->ne[2] == src0->ne[2] && src1->ne[3] == 1 &&
            dst->src[2]->ne[0] == src0->ne[1] * src0->ne[2] / 128 &&
            dst->src[2]->ne[1] == src0->ne[0] / 128 &&
            dst->src[2]->ne[2] == 1 && dst->src[2]->ne[3] == 1) {
        ggml_compute_forward_mul_mat_f8_block_scale(params, dst);
        return;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && dst->src[3] != NULL) {
        ggml_compute_forward_mul_mat_f8_quantized_input(params, dst);
        return;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && dst->src[2] != NULL &&
            (dst->src[2]->type == GGML_TYPE_BF16 || dst->src[2]->type == GGML_TYPE_F32)) {
        ggml_compute_forward_mul_mat_f8_channel(params, dst);
        return;
    }
    if (src0->type == GGML_TYPE_Q4_A32 && dst->src[3] != NULL) {
        ggml_compute_forward_mul_mat_q4_a32_quantized_input(params, dst);
        return;
    }
    if (src0->type == GGML_TYPE_MXFP4 && dst->src[3] != NULL) {
        ggml_compute_forward_mul_mat_mxfp4_quantized_input(params, dst);
        return;
    }
    if ((src0->type == GGML_TYPE_I8 || src0->type == GGML_TYPE_F8_E4M3) &&
            dst->src[2] != NULL && dst->src[2]->type == GGML_TYPE_I8 &&
            dst->src[2]->ne[0] >= (int64_t) sizeof(struct ggml_w8a16_scale_header)) {
        ggml_compute_forward_mul_mat_w8a16(params, dst);
        return;
    }
    if (src0->type == GGML_TYPE_I8 && dst->src[2] != NULL) {
        ggml_compute_forward_mul_mat_i8_channel(params, dst);
        return;
    }

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    // If tiled is supported, it will execute the full op here and we return
    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type           const vec_dot_type         = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t        const from_float           = type_traits_cpu[vec_dot_type].from_float;
    int64_t                  const vec_dot_num_rows     = type_traits_cpu[src0->type].nrows;

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    // TODO: extract to "extra_op"
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);

    if (!params->use_ref && src1_cont) {
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        return;
    }
UseGgmlGemm1:;
#endif

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        const bool widen = src1->type != GGML_TYPE_F32;
        GGML_ASSERT(!widen || vec_dot_type == GGML_TYPE_F32);
        GGML_ASSERT(!widen || src1->type == GGML_TYPE_F16 || src1->type == GGML_TYPE_BF16);

    #if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                                ne10);
                }
            }
        }
    #else
        const int64_t bs = ggml_blck_size(vec_dot_type);

        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;

                    const int64_t ne10_block_size = (ne10_block_end - ne10_block_start) * bs;

                    if (src1->type == GGML_TYPE_F16) {
                        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) src1_row, (float *) wdata_row, ne10_block_size);
                    } else if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_fp32((const ggml_bf16_t *) src1_row, (float *) wdata_row, ne10_block_size);
                    } else {
                        from_float((const float *) src1_row, wdata_row, ne10_block_size);
                    }
                }
            }
        }
    #endif
    }

    if (ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
        atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
    }

    ggml_barrier(params->threadpool);

#if GGML_USE_LLAMAFILE
    if (!params->use_ref && src1->type != vec_dot_type) {
        const void* wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        return;
    }
UseGgmlGemm2:;
#endif

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
        chunk_size = 64;
    }

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    if (nchunk0 * nchunk1 < nth * 4 || ggml_numa_pins_threads()) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    // The number of elements in each chunk
    const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
    const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
    }
}

// ggml_compute_forward_mul_mat_id

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]
#define MOE_CACHE_MAX_TOPK 64

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t    const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;

    const ggml_vec_dot_batch_rows_t batch_rows = ggml_get_vec_dot_batch_rows(type);
    if (batch_rows) {
        for (int64_t first = ir1_start; first < ir1_end; first += 4) {
            const int nr = (int) MIN(4, ir1_end - first);
            const void * ys[4];
            float * outs[4];
            for (int r = 0; r < nr; ++r) {
                const struct mmid_row_mapping rm = MMID_MATRIX_ROW(cur_a, first + r);
                const int64_t i11 = rm.i1 % ne11;
                ys[r] = (const char *) wdata + (src1_cont || src1->type != vec_dot_type
                    ? (i11 + rm.i2 * ne11) * row_size : i11 * nb11 + rm.i2 * nb12);
                outs[r] = (float *) ((char *) dst->data + rm.i1 * nb1 + rm.i2 * nb2) + ir0_start;
            }
            batch_rows(ne00, outs, src0_cur + ir0_start * nb01, nb01, ys, nr, ir0_end - ir0_start);
        }
        return;
    }

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp[16];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const int64_t  i1 = id;  // selected expert index
                const int64_t  i2 = i12; // row

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                float * dst_col = (float *) ((char *) dst->data + (i1*nb1 + i2*nb2));

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                memcpy(&dst_col[iir0], tmp, (MIN(iir0 + blck_0, ir0_end) - iir0)*sizeof(float));
            }
        }
    }
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

#define GGML_MMID_GSS_MAX_CHUNKS 512

// guided self-scheduling over n rows: chunk c covers [*r0, *r1); returns the chunk count
// (c < 0 only counts). Each chunk takes 1/(2*nw) of the remaining rows, at least min_rows.
static int64_t ggml_mmid_gss_chunk(int64_t n, int nw, int min_rows, int64_t c, int64_t * r0, int64_t * r1) {
    int64_t start = 0;
    int64_t k = 0;
    while (start < n) {
        const int64_t size = MAX((int64_t) min_rows, (n - start + 2*nw - 1) / (2*nw));
        if (k == c) {
            *r0 = start;
            *r1 = MIN(start + size, n);
            return k + 1;
        }
        start += size;
        k++;
    }
    return k;
}

// t0_task (optional) launches GPU work that the caller collects on thread 0 afterwards. Like the
// node's own moe-cache hits, it runs on thread 0 after the row barrier, and thread 0 then takes
// no chunks unless the IQ panel path needs it.
struct ggml_mmid_schedule_config {
    int mult_paired;
    int mult_single;
    bool mult_batch;
    int gss_up;
    int gss_down;
    bool iqp_no_reserve;
};

// Resolved under the ggml_cpu_init critical section before graph workers run.
static struct ggml_mmid_schedule_config ggml_mmid_schedule;

static void ggml_mmid_schedule_init(void) {
    const char * e = getenv("GGML_MMID_CHUNK_MULT");
    const int mult = e && atoi(e) > 0 ? atoi(e) : 2;
    e = getenv("GGML_MMID_CHUNK_MULT_UP");
    ggml_mmid_schedule.mult_paired = e && atoi(e) > 0 ? atoi(e) : mult;
    e = getenv("GGML_MMID_CHUNK_MULT_DOWN");
    ggml_mmid_schedule.mult_single = e && atoi(e) > 0 ? atoi(e) : mult;
    e = getenv("GGML_MMID_CHUNK_MULT_BATCH");
    ggml_mmid_schedule.mult_batch = e ? atoi(e) > 0 : true;

    e = getenv("GGML_MMID_GSS");
    const int gss = e ? MAX(0, atoi(e)) : 8;
    const bool gss_set = e != NULL;
    ggml_mmid_schedule.gss_up = gss;
    e = getenv("GGML_MMID_GSS_DOWN");
    ggml_mmid_schedule.gss_down = e ? MAX(0, atoi(e)) : gss_set ? gss : 32;
    ggml_mmid_schedule.iqp_no_reserve = getenv("GGML_MMID_IQP_NO_RESERVE") != NULL;
}

static void ggml_compute_forward_mul_mat_id_impl(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst,
                            uint64_t row_mask,
                                bool use_row_mask,
                                bool allow_moe_cache,
                struct ggml_tensor * paired_dst,
                              void (*t0_task)(void *),
                                void * t0_arg) {

    if (use_row_mask && row_mask == 0) {
        return;
    }

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const int32_t mmid_lo      = ggml_mmid_window_lo(dst);
    const int32_t mmid_n_local = ggml_mmid_window_n_local(dst);
    GGML_ASSERT(!paired_dst || (!allow_moe_cache &&
        mmid_n_local == 0 && ggml_mmid_window_n_local(paired_dst) == 0));

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type    = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float      = type_traits_cpu[vec_dot_type].from_float;

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    // MoE expert cache state is used by thread 0 only.
    const int64_t moe_cache_n_rows = ids->ne[0] > 0 && ids->ne[1] > 0 &&
        ids->ne[0] <= INT64_MAX / ids->ne[1]
        ? ids->ne[0] * ids->ne[1] : INT64_MAX;
    const bool moe_cache_rows_fit =
        moe_cache_n_rows <= MOE_CACHE_MAX_TOPK;
    void *        moe_cache_node = NULL;
    int           moe_cache_n_hits = 0;
    int32_t       moe_cache_slot_idx[MOE_CACHE_MAX_TOPK];
    int32_t       moe_cache_compact[MOE_CACHE_MAX_TOPK];
    int32_t       moe_cache_experts[MOE_CACHE_MAX_TOPK];
    int32_t       moe_cache_ids[MOE_CACHE_MAX_TOPK];
    int32_t       moe_cache_tokens[MOE_CACHE_MAX_TOPK];
    const float * moe_cache_acts[MOE_CACHE_MAX_TOPK];
    float *       moe_cache_rows[MOE_CACHE_MAX_TOPK];

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    // one chunk counter per (expert, row part)
    const int n_parts = ggml_numa_expert_parts();
    const int n_ctr = n_as * n_parts;
    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_ctr + 1]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * (n_ctr + 1), CACHE_LINE_SIZE);

    // published by thread 0 before the row barrier
    int * t0_reserved = (int *) atomic_current_chunk[n_ctr];

    // The panel fallback and tiled path are mutually exclusive for each expert.
    const bool iqp = !params->use_ref && ggml_cpu_iqp_supports_mul_mat_id(dst);
    const size_t panel_size = ggml_cpu_iqp_supports_mul_mat_id(dst)
        ? nth * ggml_cpu_iqp_scratch_size(dst) : 0;
    const size_t tiled_size = ggml_tiled_wdata_size(nth, dst);
    char * tiled_scratch = incr_ptr_aligned(&wdata_cur, MAX(panel_size, tiled_size), 64);
    // a worker's panel lives inside its own tiled slot: one node mixes tiled experts
    // (cne1 >= 8) and panel experts on different threads at the same time
    const size_t iqp_stride = tiled_size > 0 ? (tiled_size - 64) / nth : panel_size / nth;
    GGML_ASSERT(iqp_stride >= panel_size / nth);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32);

#if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }
        }
#else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0),
                               (ne10_block_end - ne10_block_start) * bs);
                }
            }
        }
#endif
    }

    if (ith == 0) {
        ggml_backend_buffer_t src0_buffer =
            src0->view_src ? src0->view_src->buffer : src0->buffer;
        if (allow_moe_cache &&
            ggml_moe_cache.begin && ggml_moe_cache.plan &&
            ggml_moe_cache.dispatch && ggml_moe_cache.collect && ggml_moe_cache.end &&
            src0->op == GGML_OP_NONE && src0_buffer && mmid_n_local == 0 &&
            ggml_backend_buffer_is_host(src0_buffer) &&
            ggml_backend_buffer_get_usage(src0_buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            src1->type == GGML_TYPE_F32) {
            moe_cache_node = ggml_moe_cache.begin(src0->name, src0->data, nb02,
                                                  ne00, ne01, (int) type, ne02,
                                                  ids->ne[1], moe_cache_n_rows);
            if (moe_cache_node && !moe_cache_rows_fit) {
                ggml_moe_cache.end(moe_cache_node);
                moe_cache_node = NULL;
            } else if (moe_cache_node) {
                int32_t expert_ids[MOE_CACHE_MAX_TOPK];
                for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
                    for (int id = 0; id < n_ids; ++id) {
                        expert_ids[iid1*n_ids + id] = ggml_mmid_expert_index(*(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]), mmid_lo, mmid_n_local);
                    }
                }
                ggml_moe_cache.plan(moe_cache_node, expert_ids, n_ids * ids->ne[1], moe_cache_slot_idx);
            }
        }

        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));

        // group rows by src0 matrix
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int logical_row = (int) (iid1*n_ids + id);
                if (use_row_mask) {
                    GGML_ASSERT(logical_row < MOE_CACHE_MAX_TOPK);
                    if ((row_mask & (UINT64_C(1) << logical_row)) == 0) {
                        continue;
                    }
                }
                const int32_t i02 = ggml_mmid_expert_index(*(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]), mmid_lo, mmid_n_local);
                if (i02 < 0) {
                    // expert-parallel window: the expert lives on another device, the row is zero here
                    memset((char *) dst->data + iid1*nb2 + id*nb1, 0, ne0*sizeof(float));
                    if (paired_dst) {
                        memset((char *) paired_dst->data + iid1*paired_dst->nb[2] + id*paired_dst->nb[1],
                                0, ne0*sizeof(float));
                    }
                    continue;
                }

                assert(i02 >= 0 && i02 < n_as);

                if (moe_cache_node && moe_cache_slot_idx[iid1*n_ids + id] >= 0) {
                    const int64_t i11 = id % ne11;
                    moe_cache_compact[moe_cache_n_hits] = moe_cache_slot_idx[iid1*n_ids + id];
                    moe_cache_experts[moe_cache_n_hits] = i02;
                    moe_cache_ids[moe_cache_n_hits]     = id;
                    moe_cache_tokens[moe_cache_n_hits]  = iid1;
                    moe_cache_acts[moe_cache_n_hits]    = (const float *) ((const char *) src1->data + i11*nb11 + iid1*nb12);
                    moe_cache_rows[moe_cache_n_hits]    = (float *) ((char *) dst->data + iid1*nb2 + id*nb1);
                    moe_cache_n_hits++;
                    continue;
                }

                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }

        if (moe_cache_node && moe_cache_n_hits == 0) {
            ggml_moe_cache.end(moe_cache_node);
            moe_cache_node = NULL;
        }

        // GGML_MMID_IQP_NO_RESERVE=1: old behavior, an iq panel node keeps thread 0 as a worker
        *t0_reserved = nth > 1 && !(iqp && ggml_mmid_schedule.iqp_no_reserve) && (moe_cache_node || t0_task);
    }

    // reset current_chunk
    for (int ctr = ith; ctr < n_ctr; ctr += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + ctr);
        *current_chunk_ctr = nth;
    }

    ggml_barrier(params->threadpool);

    // Hit rows are dispatched only now, so the workers never wait on the launch.
    // A failed dispatch leaves them to thread 0 below, as a failed collect does.
    bool moe_cache_dispatched = false;
    if (ith == 0 && moe_cache_node) {
        moe_cache_dispatched = ggml_moe_cache.dispatch(moe_cache_node, (int) type, ne00, ne01,
                                                       moe_cache_n_hits, moe_cache_compact, moe_cache_acts);
    }

    if (ith == 0 && t0_task) {
        t0_task(t0_arg);
    }

    const bool reserved = *t0_reserved;

    // workers of the chunk schedule; thread 0 drops out while it serves the GPU
    const int nw = reserved ? nth - 1 : nth;
    const int iw = reserved ? ith - 1 : ith;
    // Expert tiled kernels have only thread-private scratch and no barriers.
    // Partition over the CPU workers, excluding the GPU dispatch worker.
    struct ggml_compute_params tiled_params = *params;
    tiled_params.nth = nw;
    tiled_params.ith = iw;

    // NUMA experts: a worker takes the chunks of its own node's row part of an expert first,
    // then helps with the other parts. Every chunk is then claimed from the part's counter.
    const int numa_node = n_parts > 1 ? ggml_numa_current_node() : 0;
    // chunks 0..n_static-1 are taken by worker index without the counter; the counter starts at nth
    const int n_static = n_parts > 1 ? 0 : nw;
    // a part's chunks are sized for one node's share of the workers
    const int nw_split = MAX(1, nw / n_parts);
    // disable for the NUMA strategies that pin threads
    const bool disable_chunking = ggml_numa_pins_threads();

    // chunks per worker, separately for the paired up/gate pass and the unpaired (down) pass: 2x evens
    // out the per-worker tail of a decode node (GGML_MMID_CHUNK_MULT[_UP|_DOWN]=1 restores 1x)
    const int mult = MAX(1, paired_dst ? ggml_mmid_schedule.mult_paired : ggml_mmid_schedule.mult_single);
    // finer chunks also for speculative verify batches (GGML_MMID_CHUNK_MULT_BATCH=0: single-token nodes only)
    const int nck = !disable_chunking && (ids->ne[1] == 1 || ggml_mmid_schedule.mult_batch) ? nw_split * mult : nw_split;
    // GGML_MMID_GSS=<min rows> (default 8) guided self-scheduling for single-token nodes: each chunk takes
    // 1/(2*nw_split) of the rows still unclaimed, down to min rows, so the tail chunks are small
    // GGML_MMID_GSS_DOWN=<min rows> (default 32, or GGML_MMID_GSS when set) for the unpaired (down) pass;
    // 0 = uniform chunks.
    const int gss_min = paired_dst ? ggml_mmid_schedule.gss_up : ggml_mmid_schedule.gss_down;
    const bool gss_node = gss_min > 0 && !disable_chunking && n_static == 0 && ids->ne[1] == 1;
    int64_t gss_bounds[GGML_MMID_GSS_MAX_CHUNKS + 1];
    int64_t gss_nr0 = -1;
    int64_t gss_n = 0;

    for (int cur_a = 0; cur_a < n_as && iw >= 0; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        if (ggml_compute_forward_mul_mat_id_tiled(&tiled_params, dst, cur_a, cne1,
                (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {
            if (paired_dst) {
                const bool computed = ggml_compute_forward_mul_mat_id_tiled(&tiled_params, paired_dst,
                    cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch);
                GGML_ASSERT(computed);
            }
            continue;
        }

        if (iqp && ggml_cpu_iqp_mul_mat_id_min_batch(cne1)) {
            void * panel = tiled_scratch + (size_t) iw * iqp_stride;
            ggml_compute_forward_mul_mat_id_iqp(&tiled_params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0),
                                                panel);
            if (paired_dst) {
                ggml_compute_forward_mul_mat_id_iqp(&tiled_params, paired_dst, cur_a, cne1,
                        (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), panel);
            }

            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);
        const int64_t nr1 = cne1;

        for (int pass = 0; pass < n_parts; ++pass) {
            const int part = (numa_node + pass) % n_parts;

            // the rows ggml_numa_place_experts homed on node `part`
            const int64_t r0 = ggml_numa_expert_part_row(ne01, part);
            const int64_t nr0 = ggml_numa_expert_part_row(ne01, part + 1) - r0;
            if (nr0 == 0) {
                continue;
            }

            int chunk_size = 16;
            if (nr0 == 1 || nr1 == 1) {
                chunk_size = 64;
            }

            int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
            int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

            if (nchunk0 * nchunk1 < nw_split * 4 || disable_chunking) {
                nchunk0 = nr0 > nr1 ? MIN(nck, nr0) : 1;
                nchunk1 = nr0 > nr1 ? 1 : MIN(nck, nr1);
            }
            const bool gss = gss_node && nr1 == 1;
            if (gss) {
                // every expert of the node shares nr0, so the chunk bounds are built once per part
                if (gss_nr0 != nr0) {
                    gss_nr0 = nr0;
                    gss_n = 0;
                    int64_t start = 0;
                    for (; start < nr0 && gss_n < GGML_MMID_GSS_MAX_CHUNKS; gss_n++) {
                        gss_bounds[gss_n] = start;
                        start += MAX((int64_t) gss_min, (nr0 - start + 2*nw_split - 1) / (2*nw_split));
                    }
                    gss_bounds[gss_n] = nr0;
                    if (start < nr0) {
                        gss_n = -1; // too many chunks for the table
                    }
                }
                if (gss_n > 0) {
                    nchunk0 = gss_n;
                } else {
                    int64_t u0, u1;
                    nchunk0 = ggml_mmid_gss_chunk(nr0, nw_split, gss_min, -1, &u0, &u1);
                }
                nchunk1 = 1;
            }

            const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
            const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

            atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a * n_parts + part);

            int current_chunk = n_static
                ? iw : atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed) - nth;

            while (current_chunk < nchunk0 * nchunk1) {
                const int64_t ith0 = current_chunk % nchunk0;
                const int64_t ith1 = current_chunk / nchunk0;

                int64_t ir0_start = r0 + dr0 * ith0;
                int64_t ir0_end = MIN(ir0_start + dr0, r0 + nr0);
                if (gss) {
                    if (gss_n > 0) {
                        ir0_start = gss_bounds[ith0];
                        ir0_end = gss_bounds[ith0 + 1];
                    } else {
                        ggml_mmid_gss_chunk(nr0, nw_split, gss_min, ith0, &ir0_start, &ir0_end);
                    }
                    ir0_start += r0;
                    ir0_end += r0;
                }

                const int64_t ir1_start = dr1 * ith1;
                const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

                ggml_compute_forward_mul_mat_id_one_chunk(
                    dst, src0, src1, ids, cur_a,
                    ir0_start, ir0_end, ir1_start, ir1_end,
                    src0_cur, matrix_rows, row_size, src1_cont, wdata
                );
                if (paired_dst) {
                    const struct ggml_tensor * paired_weight = paired_dst->src[0];
                    ggml_compute_forward_mul_mat_id_one_chunk(
                            paired_dst, paired_weight, src1, ids, cur_a,
                            ir0_start, ir0_end, ir1_start, ir1_end,
                            (const char *) paired_weight->data + cur_a*paired_weight->nb[2],
                            matrix_rows, row_size, src1_cont, wdata);
                }

                if (n_static >= nchunk0 * nchunk1) {
                    break;
                }

                current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed) -
                    (nth - n_static);
            }
        }
    }

    if (ith == 0 && moe_cache_node) {
        if (!moe_cache_dispatched ||
            !ggml_moe_cache.collect(moe_cache_node, moe_cache_n_hits, moe_cache_rows, ne0)) {
            const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
            const size_t row_size = ggml_row_size(vec_dot_type, ne10);
            for (int i = 0; i < moe_cache_n_hits; i++) {
                const int expert = moe_cache_experts[i];
                const int64_t row = matrix_row_counts[expert];
                MMID_MATRIX_ROW(expert, row) =
                    (struct mmid_row_mapping) {moe_cache_ids[i], moe_cache_tokens[i]};
                ggml_compute_forward_mul_mat_id_one_chunk(
                    dst, src0, src1, ids, expert,
                    0, ne01, row, row + 1,
                    (const char *) src0->data + expert * nb02,
                    matrix_rows, row_size, src1_cont, wdata);
            }
        }
        ggml_moe_cache.end(moe_cache_node);
    }
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    if (ggml_type_is_exl3(dst->src[0]->type)) {
        ggml_cpu_exl3_compute(params, dst);
        return;
    }
    ggml_compute_forward_mul_mat_id_impl(params, dst, 0, false, true, NULL, NULL, NULL);
}

struct moe_cache_fused_state {
    void * node;
    uint64_t hit_mask;
    int n_hits;
    int collect_ok;
    int skipped;
    int full;
    int acts_saved;
    int64_t n_out;
    int32_t ids[MOE_CACHE_MAX_TOPK];
    const float * acts[MOE_CACHE_MAX_TOPK];
    float * rows[MOE_CACHE_MAX_TOPK];
};

#define MOE_CACHE_FUSED_WORK_SIZE GGML_PAD(sizeof(struct moe_cache_fused_state), CACHE_LINE_SIZE)

/////////////////////////////////

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ADD1:
            {
                ggml_compute_forward_add1(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_INF:
            {
                ggml_compute_forward_diag_mask_inf(params, tensor);
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
            {
                ggml_compute_forward_diag_mask_zero(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                int32_t t = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(t == 0 || t == 1);
                bool masked = t != 0;
                ggml_compute_forward_flash_attn_back(params, masked, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_CONV_TREE:
            {
                ggml_compute_forward_ssm_conv_tree(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PARAMS:
            {
                ggml_compute_forward_dsv4_hc_params(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_MIX:
            {
                ggml_compute_forward_dsv4_hc_mix(params, tensor);
            } break;
        case GGML_OP_DFLASH2_CONV:
            {
                ggml_compute_forward_dflash2_conv(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET_TREE:
            {
                ggml_compute_forward_gated_delta_net_tree(params, tensor);
            } break;
        case GGML_OP_TURBO_WHT:
            {
                ggml_compute_forward_turbo_wht(params, tensor);
            } break;
        case GGML_OP_KQ_MASK_POS:
            {
                ggml_compute_forward_kq_mask_pos(params, tensor);
            } break;
        case GGML_OP_HOST_FEED:
            {
                ggml_compute_forward_host_feed(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Android's libc implementation "bionic" does not support setting affinity
#if defined(__gnu_linux__)
static void set_numa_thread_affinity(int thread_n) {
    if (!ggml_numa_pins_threads()) {
        return;
    }

    int node_num;
    int rv;
    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    switch(g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            // run thread on node_num thread_n / (threads per node)
            node_num = thread_n % g_state.numa.n_nodes;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            // run thread on current_node
            node_num = g_state.numa.current_node;
            break;
        case GGML_NUMA_STRATEGY_NUMACTL:
            // use the cpuset that numactl gave us
            rv = pthread_setaffinity_np(pthread_self(), setsize, &g_state.numa.cpuset);
            if (rv) {
                fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n",strerror(rv));
            }
            return;
        default:
            return;
    }

    rv = ggml_numa_pin_to_node(node_num);
    if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }
}

static void clear_numa_thread_affinity(void) {
    if (!ggml_numa_pins_threads()) {
        return;
    }

    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
        fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}
#else
// TODO: Windows etc.
// (the linux implementation may also work on BSD, someone should test)
static void set_numa_thread_affinity(int thread_n) { UNUSED(thread_n);  }
static void clear_numa_thread_affinity(void) {}
#endif

static int ggml_get_n_tasks(struct ggml_tensor * node, int n_threads) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
        case GGML_OP_HOST_FEED:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_GATED_DELTA_NET_TREE:
        case GGML_OP_TURBO_WHT:
        case GGML_OP_KQ_MASK_POS:
        case GGML_OP_DSV4_HC_PARAMS:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
        case GGML_OP_DSV4_HC_MIX:
        case GGML_OP_DFLASH2_CONV:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_OUT_PROD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
            {
                // Keep small/decode gathers single-threaded to avoid threadpool wakeup overhead;
                // parallelize large prefill gathers (e.g. offloaded PLE/Engram tables) for DRAM MLP and dequant.
                const int64_t nr = ggml_nelements(node->src[1]);
                const int64_t chunks = nr / 256;
                n_tasks = nr >= 512 ? (chunks < n_threads ? (int) chunks : n_threads) : 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                n_tasks = 1; //TODO
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_CONV_TREE:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

void ggml_threadpool_free(struct ggml_threadpool* threadpool) {
    if (!threadpool) return;

    const int n_threads = threadpool->n_threads;

#ifndef GGML_USE_OPENMP
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_threads; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    free(threadpool->moe_acts_copy);
    const size_t workers_size = sizeof(struct ggml_compute_state) * n_threads;
    ggml_aligned_free(threadpool->workers, workers_size);
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

#if defined(__wasi__)
    // WASI doesn't support parallelism yet
    n_threads = 1;
#endif

    size_t work_size = 0;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        const int n_tasks = ggml_get_n_tasks(node, n_threads);

        max_tasks = MAX(max_tasks, n_tasks);

        size_t cur = 0;

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                case GGML_OP_ADD1:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    {
                        if (ggml_type_is_exl3(node->src[0]->type)) {
                            cur = ggml_cpu_exl3_work_size(node, n_tasks);
                            break;
                        }
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;
                        if (node->src[1]->type != vec_dot_type) {
                            cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                        }
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                    } break;
                case GGML_OP_MUL_MAT_ID:
                    {
                        if (ggml_type_is_exl3(node->src[0]->type)) {
                            cur = ggml_cpu_exl3_work_size(node, n_tasks);
                            break;
                        }
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk + shared schedule line
                        cur += CACHE_LINE_SIZE*(n_as*ggml_numa_expert_parts() + 1) + CACHE_LINE_SIZE;
                        const size_t panel_size = ggml_cpu_iqp_supports_mul_mat_id(node)
                            ? n_tasks * ggml_cpu_iqp_scratch_size(node) : 0;
                        cur += MAX(panel_size, ggml_tiled_wdata_size(n_tasks, node)) + 64;
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if (node->src[0]->type == GGML_TYPE_F16 && node->type != GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SOFT_MAX:
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                            cur += sizeof(ggml_fp16_t)*ne10*ne11;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In
                        const int64_t ne13 = node->src[1]->ne[3]; // Batch

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;
                        cur += ggml_type_size(node->src[0]->type) * ne10 * ne11 * ne12 * ne13;

                    } break;
                case GGML_OP_TOP_K:
                    {
                        cur += sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + padding
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK)*n_tasks;

                        // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        size_t n_chunks = n_tasks;
                        size_t decode   = sizeof(float)*(neq2*n_chunks*(2+DV) + n_tasks*(DK + 2*DV));

                        cur += MAX(prefill, decode);
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v = node->src[2]->ne[0];
                        const int64_t K   = ggml_get_op_params_i32(node, 0);
                        const int64_t per_thread = S_v + (K > 1 ? S_v * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_GATED_DELTA_NET_TREE:
                    {
                        const int64_t S_v = node->src[2]->ne[0];
                        cur = S_v * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_TURBO_WHT:
        case GGML_OP_KQ_MASK_POS:
                    {
                        cur = 0;  // no extra workspace needed
                    } break;
                case GGML_OP_DSV4_HC_MIX:
                    {
                        cur = ggml_compute_forward_dsv4_hc_mix_work_size(node, n_tasks);
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                    } break;
                default:
                    break;
            }
        }

        work_size = MAX(work_size, cur);
    }

    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
        work_size += MOE_CACHE_FUSED_WORK_SIZE;
    }

    cplan.threadpool = threadpool;
    cplan.n_threads  = MIN(max_tasks, n_threads);
    cplan.work_size  = work_size;
    cplan.work_data  = NULL;

    return cplan;
}


// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=1), or 0 if no fusion was applied.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards

static bool ggml_moe_cache_weight_is_eligible(const struct ggml_tensor * weight) {
    if (!weight || weight->op != GGML_OP_NONE || !weight->data ||
        ggml_type_is_exl3(weight->type) ||
        weight->ne[0] <= 0 || weight->ne[1] <= 0 || weight->ne[2] <= 0 ||
        weight->nb[0] != ggml_type_size(weight->type)) {
        return false;
    }
    ggml_backend_buffer_t buffer = weight->view_src
        ? weight->view_src->buffer : weight->buffer;
    return buffer && ggml_backend_buffer_is_host(buffer) &&
        ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

struct ggml_moe_cache_fusion {
    struct ggml_tensor * up;
    struct ggml_tensor * gate;
    struct ggml_tensor * glu;
    struct ggml_tensor * down;
    float up_min;
    float up_max;
    float gate_min;
    float gate_max;
    int skipped;
    bool clamped;
};

static bool ggml_moe_cache_can_fuse(
        const struct ggml_cgraph * cgraph,
        int node_n,
        struct ggml_moe_cache_fusion * fusion) {
    if (!ggml_moe_cache.fused_plan || !ggml_moe_cache.fused_dispatch || !ggml_moe_cache.collect ||
        !ggml_moe_cache.end) {
        return false;
    }

    memset(fusion, 0, sizeof(*fusion));
    if (node_n + 4 < cgraph->n_nodes) {
        const enum ggml_op interleaved[] = {
            GGML_OP_MUL_MAT_ID,
            GGML_OP_CLAMP,
            GGML_OP_MUL_MAT_ID,
            GGML_OP_CLAMP,
            GGML_OP_GLU,
        };
        const enum ggml_op grouped[] = {
            GGML_OP_MUL_MAT_ID,
            GGML_OP_MUL_MAT_ID,
            GGML_OP_CLAMP,
            GGML_OP_CLAMP,
            GGML_OP_GLU,
        };
        const int output = node_n + 4;
        if (ggml_can_fuse_subgraph(cgraph, node_n, 5, interleaved, &output, 1) ||
            ggml_can_fuse_subgraph(cgraph, node_n, 5, grouped, &output, 1)) {
            struct ggml_tensor * result = cgraph->nodes[output];
            struct ggml_tensor * gate_clamp = result->src[0];
            struct ggml_tensor * up_clamp = result->src[1];
            if (ggml_get_glu_op(result) == GGML_GLU_OP_SWIGLU &&
                gate_clamp && up_clamp && gate_clamp != up_clamp &&
                gate_clamp->op == GGML_OP_CLAMP &&
                up_clamp->op == GGML_OP_CLAMP &&
                gate_clamp->src[0] && up_clamp->src[0] &&
                gate_clamp->src[0] != up_clamp->src[0] &&
                gate_clamp->src[0]->op == GGML_OP_MUL_MAT_ID &&
                up_clamp->src[0]->op == GGML_OP_MUL_MAT_ID) {
                fusion->gate = gate_clamp->src[0];
                fusion->up = up_clamp->src[0];
                fusion->glu = result;
                fusion->gate_min = ggml_get_op_params_f32(gate_clamp, 0);
                fusion->gate_max = ggml_get_op_params_f32(gate_clamp, 1);
                fusion->up_min = ggml_get_op_params_f32(up_clamp, 0);
                fusion->up_max = ggml_get_op_params_f32(up_clamp, 1);
                fusion->skipped = 4;
                fusion->clamped = true;
            }
        }
    }

    if (!fusion->glu && node_n + 2 < cgraph->n_nodes) {
        const enum ggml_op ops[] = {
            GGML_OP_MUL_MAT_ID,
            GGML_OP_MUL_MAT_ID,
            GGML_OP_GLU,
        };
        const int output = node_n + 2;
        if (ggml_can_fuse_subgraph(cgraph, node_n, 3, ops, &output, 1)) {
            struct ggml_tensor * first = cgraph->nodes[node_n];
            struct ggml_tensor * second = cgraph->nodes[node_n + 1];
            struct ggml_tensor * result = cgraph->nodes[output];
            const enum ggml_glu_op glu_op = ggml_get_glu_op(result);
            if ((glu_op == GGML_GLU_OP_SWIGLU || glu_op == GGML_GLU_OP_SWIGLU_CLAMP) &&
                result->src[0] && result->src[1] &&
                ((result->src[0] == first && result->src[1] == second) ||
                 (result->src[0] == second && result->src[1] == first))) {
                fusion->gate = result->src[0];
                fusion->up = result->src[1];
                fusion->glu = result;
                fusion->up_min = -INFINITY;
                fusion->up_max = INFINITY;
                fusion->gate_min = -INFINITY;
                fusion->gate_max = INFINITY;
                fusion->skipped = 2;
                if (glu_op == GGML_GLU_OP_SWIGLU_CLAMP) {
                    // The combined op clamps gate before SiLU, just like the
                    // older CLAMP + SWIGLU graph accepted above.
                    const float limit = ggml_get_op_params_f32(result, 3);
                    if (!isfinite(limit) || limit < 0.0f) {
                        return false;
                    }
                    fusion->up_min = -limit;
                    fusion->up_max = limit;
                    fusion->gate_max = limit;
                    fusion->clamped = true;
                }
            }
        }
    }

    if (!fusion->up || !fusion->gate || !fusion->glu ||
        isnan(fusion->up_min) || isnan(fusion->up_max) ||
        isnan(fusion->gate_min) || isnan(fusion->gate_max) ||
        fusion->up_min > fusion->up_max ||
        fusion->gate_min > fusion->gate_max) {
        return false;
    }

    const struct ggml_tensor * up_weight = fusion->up->src[0];
    const struct ggml_tensor * gate_weight = fusion->gate->src[0];
    const struct ggml_tensor * acts = fusion->up->src[1];
    const struct ggml_tensor * ids = fusion->up->src[2];
    if (!ggml_moe_cache_weight_is_eligible(up_weight) ||
        !ggml_moe_cache_weight_is_eligible(gate_weight) ||
        !acts || !ids || acts != fusion->gate->src[1] ||
        ids != fusion->gate->src[2] || acts->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] < 1 || ids->ne[1] < 1 ||
        ids->ne[0] > MOE_CACHE_MAX_TOPK ||
        ids->ne[1] > MOE_CACHE_MAX_TOPK / ids->ne[0] ||
        acts->ne[1] < 1 || acts->ne[2] != ids->ne[1] ||
        up_weight->type != gate_weight->type ||
        up_weight->ne[0] != gate_weight->ne[0] ||
        up_weight->ne[1] != gate_weight->ne[1] ||
        up_weight->ne[2] != gate_weight->ne[2] ||
        up_weight->nb[2] != gate_weight->nb[2] ||
        // The cache descriptors carry global expert IDs, not local windows.
        ggml_mmid_window_n_local(fusion->up) != 0 ||
        ggml_mmid_window_n_local(fusion->gate) != 0 ||
        ggml_cpu_iqp_supports_mul_mat_id(fusion->up) !=
            ggml_cpu_iqp_supports_mul_mat_id(fusion->gate) ||
        ggml_tiled_wdata_size(1, fusion->up) != ggml_tiled_wdata_size(1, fusion->gate) ||
        fusion->up->type != GGML_TYPE_F32 ||
        fusion->gate->type != GGML_TYPE_F32 ||
        fusion->glu->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(fusion->up, fusion->gate) ||
        !ggml_are_same_shape(fusion->up, fusion->glu) ||
        !ggml_is_contiguous_1(fusion->up) ||
        !ggml_is_contiguous_1(fusion->gate) ||
        !ggml_is_contiguous_1(fusion->glu) ||
        fusion->up->ne[1] != ids->ne[0] ||
        fusion->up->ne[2] != ids->ne[1] ||
        ggml_nrows(fusion->up) != ids->ne[0]*ids->ne[1] ||
        up_weight->ne[0] != acts->ne[0] ||
        up_weight->ne[1] != fusion->up->ne[0] ||
        up_weight->ne[2] <= 0) {
        return false;
    }

    int down_n = node_n + fusion->skipped + 1;
    if (down_n < cgraph->n_nodes) {
        struct ggml_tensor * down = cgraph->nodes[down_n];
        bool subgraph = false;
        if (fusion->skipped == 4) {
            const enum ggml_op interleaved[] = {
                GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP,
                GGML_OP_MUL_MAT_ID, GGML_OP_CLAMP,
                GGML_OP_GLU, GGML_OP_MUL_MAT_ID,
            };
            const enum ggml_op grouped[] = {
                GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID,
                GGML_OP_CLAMP, GGML_OP_CLAMP,
                GGML_OP_GLU, GGML_OP_MUL_MAT_ID,
            };
            subgraph =
                ggml_can_fuse_subgraph(cgraph, node_n, 6,
                        interleaved, &down_n, 1) ||
                ggml_can_fuse_subgraph(cgraph, node_n, 6,
                        grouped, &down_n, 1);
        } else {
            const enum ggml_op ops[] = {
                GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID,
                GGML_OP_GLU, GGML_OP_MUL_MAT_ID,
            };
            subgraph = ggml_can_fuse_subgraph(
                    cgraph, node_n, 4, ops, &down_n, 1);
        }
        if (subgraph && down && down->op == GGML_OP_MUL_MAT_ID &&
            ggml_mmid_window_n_local(down) == 0 &&
            down->src[1] == fusion->glu &&
            down->src[2] == fusion->up->src[2] &&
            ggml_moe_cache_weight_is_eligible(down->src[0]) &&
            down->type == GGML_TYPE_F32 &&
            ggml_is_contiguous_1(down) &&
            down->src[0]->ne[0] == fusion->glu->ne[0] &&
            down->src[0]->ne[1] == down->ne[0] &&
            down->src[0]->ne[2] == fusion->up->src[0]->ne[2] &&
            down->ne[1] == fusion->glu->ne[1] &&
            down->ne[2] == fusion->glu->ne[2] &&
            ggml_nrows(down) == ggml_nrows(fusion->glu)) {
            fusion->down = down;
        }
    }
    return true;
}

static void ggml_compute_forward_swiglu_masked(
        const struct ggml_compute_params * params,
        const struct ggml_tensor * gate,
        const struct ggml_tensor * up,
        struct ggml_tensor * dst,
        uint64_t row_mask,
        bool clamped,
        float up_min,
        float up_max,
        float gate_min,
        float gate_max) {
    const int64_t n_rows = ggml_nrows(dst);
    for (int64_t row = params->ith; row < n_rows; row += params->nth) {
        GGML_ASSERT(row < MOE_CACHE_MAX_TOPK);
        if ((row_mask & (UINT64_C(1) << row)) == 0) {
            continue;
        }
        float * dst_row =
            (float *)((char *)dst->data + row*dst->nb[1]);
        const float * gate_row =
            (const float *)((const char *)gate->data + row*gate->nb[1]);
        const float * up_row =
            (const float *)((const char *)up->data + row*up->nb[1]);
        if (!clamped) {
            ggml_vec_swiglu_f32(
                    (int)dst->ne[0], dst_row, gate_row, up_row);
            continue;
        }
        for (int64_t col = 0; col < dst->ne[0]; col++) {
            const float gate_value =
                MAX(MIN(gate_row[col], gate_max), gate_min);
            const float up_value =
                MAX(MIN(up_row[col], up_max), up_min);
            dst_row[col] = ggml_silu_f32(gate_value) * up_value;
        }
    }
}

static void ggml_moe_cache_fused_dispatch_task(void * arg) {
    ggml_moe_cache.fused_dispatch(((struct moe_cache_fused_state *) arg)->node);
}

// Thread 0 only. Dispatches the hits if no pass did yet; a failed dispatch is reported
// as a failed collect, so the hit rows are recomputed on the CPU.
static void ggml_moe_cache_fused_collect(struct moe_cache_fused_state * state) {
    state->collect_ok = ggml_moe_cache.fused_dispatch(state->node) &&
        ggml_moe_cache.collect(state->node, state->n_hits, state->rows, state->n_out);
    ggml_moe_cache.end(state->node);
    state->node = NULL;
}

static bool ggml_moe_cache_data_overlaps(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    const uintptr_t ap = (uintptr_t) a->data;
    const uintptr_t bp = (uintptr_t) b->data;
    return ap >= bp ? ap - bp < ggml_nbytes(b) : bp - ap < ggml_nbytes(a);
}

static struct ggml_moe_cache_tensor_desc ggml_moe_cache_desc(const struct ggml_tensor * weight) {
    struct ggml_moe_cache_tensor_desc desc = {
        weight->name,
        weight->data,
        weight->nb[2],
        weight->ne[0],
        weight->ne[1],
        weight->ne[2],
        (int32_t)weight->type,
    };
    return desc;
}

static void ggml_moe_cache_prepare_fusion(
        const struct ggml_moe_cache_fusion * fusion,
        struct ggml_tensor * down,
        struct moe_cache_fused_state * state) {
    struct ggml_tensor * glu = fusion->glu;
    const struct ggml_tensor * acts = fusion->up->src[1];
    const struct ggml_tensor * ids = fusion->up->src[2];
    const int n_ids = (int) ids->ne[0];
    const int n_tokens = (int) ids->ne[1];
    const int n_rows = n_ids * n_tokens;
    memset(state, 0, sizeof(*state));
    struct ggml_moe_cache_tensor_desc up_desc = ggml_moe_cache_desc(fusion->up->src[0]);
    struct ggml_moe_cache_tensor_desc gate_desc = ggml_moe_cache_desc(fusion->gate->src[0]);
    struct ggml_moe_cache_tensor_desc down_desc = { 0 };
    if (down) {
        down_desc = ggml_moe_cache_desc(down->src[0]);
    }
    for (int token = 0; token < n_tokens; token++) {
        for (int id = 0; id < n_ids; id++) {
            const int row = token*n_ids + id;
            state->ids[row] = *(const int32_t *)((const char *)ids->data + token*ids->nb[1] + id*ids->nb[0]);
            state->acts[row] = (const float *)((const char *)acts->data + token*acts->nb[2] + (id % acts->ne[1])*acts->nb[1]);
        }
    }
    // Planning without launching lets the workers start on the misses at once;
    // thread 0 then dispatches while they compute.
    state->node = ggml_moe_cache.fused_plan(
            &up_desc, &gate_desc, down ? &down_desc : NULL,
            (int)GGML_GLU_OP_SWIGLU,
            fusion->up_min, fusion->up_max,
            fusion->gate_min, fusion->gate_max,
            state->ids, n_rows, n_tokens,
            state->acts, &state->hit_mask);
    if (!state->node && down) {
        state->hit_mask = 0;
        state->node = ggml_moe_cache.fused_plan(
                &up_desc, &gate_desc, NULL,
                (int)GGML_GLU_OP_SWIGLU,
                fusion->up_min, fusion->up_max,
                fusion->gate_min, fusion->gate_max,
                state->ids, n_rows, n_tokens,
                state->acts, &state->hit_mask);
    } else if (state->node && down) {
        state->full = 1;
    }
    // Keep this publication immutable until the outer graph barrier: collect()
    // clears node while other workers may still be entering an all-hit fusion.
    state->skipped = state->node ? fusion->skipped + state->full : 0;
    if (state->node) {
        struct ggml_tensor * output = state->full ? down : glu;
        state->n_out = output->ne[0];
        for (int row = 0; row < n_rows; row++) {
            if (state->hit_mask & (UINT64_C(1) << row)) {
                state->rows[state->n_hits++] =
                    (float *)((char *)output->data + row*output->nb[1]);
            }
        }
    }
}

// Only pre-plan a closed FFN graph. A rejected or mixed plan is consumed by the
// normal worker path exactly once. An all-GPU plan still uses that same compute
// path (including its CPU recovery on a failed collect), but needs only thread 0.
static bool ggml_moe_cache_preplan_graph(struct ggml_threadpool * threadpool) {
    const struct ggml_cplan * cplan = threadpool->cplan;
    const struct ggml_cgraph * cgraph = threadpool->cgraph;
    struct ggml_moe_cache_fusion fusion;
    if ((cgraph->n_nodes != 4 && cgraph->n_nodes != 6) ||
        ggml_cpu_disable_fusion || cplan->use_ref || cplan->abort_callback ||
        !cplan->work_data || cplan->work_size < MOE_CACHE_FUSED_WORK_SIZE ||
        !ggml_moe_cache_can_fuse(cgraph, 0, &fusion) || !fusion.down ||
        cgraph->n_nodes != fusion.skipped + 2) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (!(cgraph->nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
            ggml_op_is_empty(cgraph->nodes[i]->op)) {
            return false;
        }
    }
    const struct ggml_tensor * acts = fusion.up->src[1];
    if (ggml_moe_cache_data_overlaps(acts, fusion.glu) ||
        ggml_moe_cache_data_overlaps(acts, fusion.down)) {
        return false;
    }
    struct moe_cache_fused_state * state = (struct moe_cache_fused_state *) cplan->work_data;
    ggml_moe_cache_prepare_fusion(&fusion, fusion.down, state);
    threadpool->moe_preplanned = true;
    const struct ggml_tensor * ids = fusion.up->src[2];
    const int n_rows = (int) (ids->ne[0] * ids->ne[1]);
    const uint64_t valid_mask = n_rows == MOE_CACHE_MAX_TOPK
        ? UINT64_MAX : (UINT64_C(1) << n_rows) - 1;
    return state->node && state->full && state->hit_mask == valid_mask;
}

// copies this thread's cache-line-aligned share of [src, src + size) to dst
static void ggml_moe_cache_copy_slice(const struct ggml_compute_params * params, void * dst, const void * src, size_t size) {
    const size_t slice = ((size + params->nth - 1) / params->nth + 63) & ~(size_t) 63;
    const size_t begin = MIN(size, slice * params->ith);
    const size_t end = MIN(size, begin + slice);
    if (end > begin) {
        memcpy((char *) dst + begin, (const char *) src + begin, end - begin);
    }
}

static int ggml_cpu_try_fuse_moe_cache(
        const struct ggml_cgraph * cgraph,
        int node_n,
        const struct ggml_compute_params * params) {
    struct ggml_moe_cache_fusion fusion;
    if (!ggml_moe_cache_can_fuse(cgraph, node_n, &fusion) ||
        !params->wdata || params->wsize < MOE_CACHE_FUSED_WORK_SIZE) {
        return 0;
    }

    struct ggml_tensor * up = fusion.up;
    struct ggml_tensor * gate = fusion.gate;
    struct ggml_tensor * glu = fusion.glu;
    struct ggml_tensor * down = fusion.down;
    struct moe_cache_fused_state * state =
        (struct moe_cache_fused_state *)params->wdata;
    const struct ggml_tensor * acts = up->src[1];
    const struct ggml_tensor * ids = up->src[2];
    // Failed GPU collection must still be able to recompute from the original
    // activations. These aliases are legal for the unfused graph, but not for
    // a fusion that may retry after writing its output.
    if (ggml_moe_cache_data_overlaps(acts, glu)) {
        return 0;
    }
    // The allocator may place down's output over the activations once up/gate
    // are done with them. The GPU copies its activations at dispatch, so a full
    // fusion stays legal if the hits are dispatched before down is written and
    // the activations are saved for the failed-collect recompute.
    const bool down_aliases_acts = down && ggml_moe_cache_data_overlaps(acts, down);
    const int n_ids = (int)ids->ne[0];
    const int n_tokens = (int)ids->ne[1];
    const int n_rows = n_ids*n_tokens;

    if (params->ith == 0) {
        struct ggml_threadpool * tp = params->threadpool;
        if (!tp->moe_preplanned) {
            ggml_moe_cache_prepare_fusion(&fusion, down, state);
        }
        tp->moe_preplanned = false;
        if (state->full && down_aliases_acts) {
            const size_t size = ggml_nbytes(acts);
            if (tp->moe_acts_copy_size < size) {
                void * copy = realloc(tp->moe_acts_copy, size);
                if (copy) {
                    tp->moe_acts_copy = copy;
                    tp->moe_acts_copy_size = size;
                }
            }
            if (tp->moe_acts_copy_size >= size) {
                state->acts_saved = 1; // all threads copy after the barrier
            } else {
                // No snapshot: fall back to the gate/up node and a separate down.
                ggml_moe_cache.end(state->node);
                state->hit_mask = 0;
                state->node = NULL;
                state->full = 0;
                ggml_moe_cache_prepare_fusion(&fusion, NULL, state);
            }
        }
    }

    ggml_barrier(params->threadpool);
    if (state->skipped == 0) {
        // The ordinary node reuses wdata. All workers must observe rejection
        // before any of them can overwrite this shared header.
        ggml_barrier(params->threadpool);
        return 0;
    }

    struct ggml_compute_params sub_params = *params;
    sub_params.wdata = (char *)params->wdata + MOE_CACHE_FUSED_WORK_SIZE;
    sub_params.wsize = params->wsize - MOE_CACHE_FUSED_WORK_SIZE;
    const uint64_t valid_mask = n_rows == MOE_CACHE_MAX_TOPK
        ? UINT64_MAX : (UINT64_C(1) << n_rows) - 1;
    const uint64_t miss_mask = valid_mask & ~state->hit_mask;

    if (state->acts_saved) {
        ggml_moe_cache_copy_slice(params, params->threadpool->moe_acts_copy, acts->data, ggml_nbytes(acts));
        if (miss_mask == 0) {
            // the collect below writes down's output over the activations
            ggml_barrier(params->threadpool);
        }
    }

    if (miss_mask != 0) {
        // Share conversion, routing metadata and the chunk schedule for up/gate.
        // Their dot products remain the existing kernels with unchanged numerics.
        // A full node's GPU work outlasts up/gate, so it is collected after down.
        ggml_compute_forward_mul_mat_id_impl(
                &sub_params, up, miss_mask, true, false, gate,
                ggml_moe_cache_fused_dispatch_task, state);
        if (params->ith == 0 && !state->full) {
            ggml_moe_cache_fused_collect(state);
        }
        ggml_barrier(params->threadpool);

        ggml_compute_forward_swiglu_masked(
                params, gate, up, glu, miss_mask,
                fusion.clamped, fusion.up_min, fusion.up_max,
                fusion.gate_min, fusion.gate_max);

        if (state->full) {
            // A full cache node may still cover only some routed rows. Finish the
            // uncached rows through down while the GPUs compute the cached rows;
            // collect() then writes only the complementary hit rows.
            if (params->ith == 0 && state->acts_saved) {
                // No-op if up/gate already dispatched; a failure surfaces in collect.
                ggml_moe_cache.fused_dispatch(state->node);
            }
            ggml_barrier(params->threadpool);
            // Up/gate already dispatched the whole GPU FFN. A second dispatch
            // task would only reserve thread 0 for an idempotent no-op here;
            // let it compute CPU misses until collection instead. This trades
            // early result collection for an extra CPU worker on the down rows.
            ggml_compute_forward_mul_mat_id_impl(
                    &sub_params, down, miss_mask, true, false, NULL,
                    NULL, NULL);
            if (params->ith == 0) {
                ggml_moe_cache_fused_collect(state);
            }
        }
    } else if (params->ith == 0) {
        ggml_moe_cache_fused_collect(state);
    }
    ggml_barrier(params->threadpool);

    if (!state->collect_ok) {
        // Down may reuse up/gate storage with a different row stride. Retrying
        // just the GPU rows could overwrite already-computed CPU down rows.
        // Recompute the complete FFN on this rare failure path.
        const uint64_t retry_mask = state->full ? valid_mask : state->hit_mask;
        if (state->acts_saved) {
            ggml_moe_cache_copy_slice(params, acts->data, params->threadpool->moe_acts_copy, ggml_nbytes(acts));
            ggml_barrier(params->threadpool);
        }
        ggml_compute_forward_mul_mat_id_impl(
                &sub_params, up, retry_mask, true, false, gate, NULL, NULL);
        ggml_barrier(params->threadpool);
        ggml_compute_forward_swiglu_masked(
                params, gate, up, glu, retry_mask,
                fusion.clamped, fusion.up_min, fusion.up_max,
                fusion.gate_min, fusion.gate_max);
        if (state->full) {
            ggml_barrier(params->threadpool);
            ggml_compute_forward_mul_mat_id_impl(
                    &sub_params, down, retry_mask, true, false, NULL, NULL, NULL);
        }
    }

    return state->skipped;
}

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_MUL_MAT_ID) {
        const int fused = ggml_cpu_try_fuse_moe_cache(cgraph, node_n, params);
        if (fused > 0) {
            return fused;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }
    }

    return 0;
}

static void ggml_cpu_pin_worker_core(const struct ggml_threadpool * threadpool, int ith);

static thread_ret_t ggml_graph_compute_thread(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif
    ggml_cpu_pin_worker_core(tp, state->ith);

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
    };

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    ggml_barrier(state->threadpool);

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

// Pin secondary worker ith to its own physical core, interleaving NUMA nodes; the main thread
// (which also drives the GPU backends and spawns helpers) stays unpinned (GGML_CPU_PIN_WORKERS=1),
// or is kept off the workers' cpus (GGML_CPU_PIN_WORKERS=2), and off their hyperthread siblings too
// (GGML_CPU_PIN_WORKERS=3). Unset, pool workers get mode 3 when each fits its own physical core
// (see ggml_cpu_pin_mode).
#if defined(__gnu_linux__)
static int ggml_cpu_pin_workers_policy;
// the first hardware thread of each physical core per node that the process may run on
static int ggml_cpu_pin_cores[GGML_NUMA_MAX_NODES][GGML_NUMA_MAX_CPUS];
static int ggml_cpu_pin_n_cores[GGML_NUMA_MAX_NODES];
// unset policy on a part without hybrid (P/E) cores, which leave placement to the scheduler
static bool ggml_cpu_pin_auto;
#endif

// cpu + 1 of each pinned worker, 0 while unpinned, -1 while it floats off reserved cores; and the
// core reservation generation (ggml_cpu_reserve_generation) it was placed for
static atomic_int ggml_cpu_worker_cpu[GGML_MAX_N_THREADS];
static atomic_int ggml_cpu_worker_gen[GGML_MAX_N_THREADS];

#if defined(__gnu_linux__)
// Returns the first hardware thread of cpu's core (-1 if unknown) and, when cpus is set,
// clears all of the core's hardware threads from it.
static int ggml_cpu_thread_siblings(int cpu, cpu_set_t * cpus) {
    char path[128];
    snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    FILE * f = fopen(path, "r");
    int first = -1, lo, hi, sep;
    while (f && fscanf(f, "%d", &lo) == 1) {
        hi = lo;
        first = first < 0 ? lo : first;
        sep = fgetc(f);
        if (sep == '-' && fscanf(f, "%d", &hi) == 1) {
            sep = fgetc(f);
        }
        for (int c = lo; cpus && c <= hi && c < CPU_SETSIZE; ++c) {
            CPU_CLR(c, cpus);
        }
        if (!cpus || sep != ',') {
            break;
        }
    }
    if (f) {
        fclose(f);
    }
    return first;
}

static bool ggml_cpu_cores_uniform(void) {
    struct stat st;
    if (stat("/sys/devices/cpu_atom", &st) == 0) {
        return false;
    }
    long first = -1;
    for (uint32_t cpu = 0; cpu < g_state.numa.total_cpus && cpu < CPU_SETSIZE; ++cpu) {
        char path[128];
        snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpu_capacity", cpu);
        FILE * f = fopen(path, "r");
        if (!f) {
            continue;
        }
        long capacity = -1;
        const bool ok = fscanf(f, "%ld", &capacity) == 1 && capacity >= 0;
        fclose(f);
        if (!ok) {
            continue;
        }
        if (first >= 0 && capacity != first) {
            return false;
        }
        first = capacity;
    }
    return true;
}
#endif

static void ggml_cpu_pin_workers_init(void) {
#if defined(__gnu_linux__)
    ggml_critical_section_start();
    static bool initialized = false;
    static bool topology = false;
    if (!initialized) {
        const char * env = getenv("GGML_CPU_PIN_WORKERS");
        ggml_cpu_pin_workers_policy = env ? atoi(env) : -1;
        initialized = true;
    }
    // a pool created before ggml_numa_init leaves the core table for a later pool to fill
    if (!topology && g_state.numa.n_nodes > 0) {
        ggml_cpu_pin_auto = ggml_cpu_pin_workers_policy < 0 && ggml_cpu_cores_uniform();
        for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
            const struct ggml_numa_node * nd = &g_state.numa.nodes[n];
            for (uint32_t i = 0; i < nd->n_cpus; ++i) {
                const int cpu = (int) nd->cpus[i];
                if (cpu < CPU_SETSIZE && CPU_ISSET(cpu, &g_state.numa.cpuset) && ggml_cpu_thread_siblings(cpu, NULL) == cpu) {
                    ggml_cpu_pin_cores[n][ggml_cpu_pin_n_cores[n]++] = cpu;
                }
            }
        }
        topology = true;
    }
    ggml_critical_section_end();
#endif
}

// The pin mode for a pool: the explicit policy, or under the unset policy mode 3 when no cpu mask
// or thread-placing NUMA strategy was requested, every node has a core for each worker
// interleaved onto it, and a core is left for the main thread; otherwise 0.
static int ggml_cpu_pin_mode(const struct ggml_threadpool_params * tpp) {
#if defined(__gnu_linux__)
    if (ggml_cpu_pin_workers_policy >= 0) {
        return ggml_cpu_pin_workers_policy;
    }
    const int n_nodes = (int) g_state.numa.n_nodes;
    // a NUMA strategy that places threads per graph (distribute, isolate, numactl) would undo the pins
    if (!ggml_cpu_pin_auto || n_nodes < 1 || ggml_numa_pins_threads() || ggml_thread_cpumask_is_valid(tpp->cpumask)) {
        return 0;
    }
    int need[GGML_NUMA_MAX_NODES] = { 0 };
    for (int ith = 1; ith < tpp->n_threads; ++ith) {
        need[(ith - 1) % n_nodes]++;
    }
    int total = 0;
    for (int n = 0; n < n_nodes; ++n) {
        if (need[n] > ggml_cpu_pin_n_cores[n]) {
            return 0;
        }
        total += ggml_cpu_pin_n_cores[n];
    }
    return total > tpp->n_threads - 1 ? 3 : 0;
#else
    GGML_UNUSED(tpp);
    return 0;
#endif
}

#if defined(__gnu_linux__)
// The (n_threads, mode) the calling thread is kept off the workers for, 0 while unrestricted, and
// its affinity from before the restriction. Worker cores depend only on ith and the pin mode, so
// pools that share the key (e.g. a disposable pool per graph) share the restriction.
static __thread int ggml_cpu_main_key;
static __thread int ggml_cpu_main_gen;
static __thread cpu_set_t ggml_cpu_main_affinity;
// the affinity installed for the key; a caller that has changed it since keeps its own
static __thread cpu_set_t ggml_cpu_main_installed;

// clears the reserved cores and their hyperthread siblings from cpus, or only the reserved
// cores themselves when the siblings are all that is left
static void ggml_cpu_main_clear_reserved(cpu_set_t * cpus) {
    if (ggml_cpu_reserve_generation() == 0) {
        return;
    }
    const cpu_set_t all = *cpus;
    for (int siblings = 1; siblings >= 0; --siblings) {
        *cpus = all;
        for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
            for (int i = 0; i < ggml_cpu_pin_n_cores[n]; ++i) {
                const int cpu = ggml_cpu_pin_cores[n][i];
                if (!ggml_cpu_core_reserved(cpu)) {
                    continue;
                }
                if (siblings) {
                    ggml_cpu_thread_siblings(cpu, cpus);
                } else {
                    CPU_CLR(cpu, cpus);
                }
            }
        }
        if (CPU_COUNT(cpus) > 0) {
            return;
        }
    }
    *cpus = all;
}

static void ggml_cpu_main_restore(void) {
    if (ggml_cpu_main_key != 0) {
        cpu_set_t cur;
        if (pthread_getaffinity_np(pthread_self(), sizeof(cur), &cur) == 0 && CPU_EQUAL(&cur, &ggml_cpu_main_installed)) {
            pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &ggml_cpu_main_affinity);
        }
        ggml_cpu_main_key = 0;
    }
}
#endif

// n_threads: the graph's team, the workers that are placed for it
static void ggml_cpu_main_avoid_workers(const struct ggml_threadpool * threadpool, int n_threads) {
#if defined(__gnu_linux__)
    const int mode = threadpool->pin_mode;
    const int key = mode < 2 ? 0 : n_threads * 4 + mode;
    const int gen = ggml_cpu_reserve_generation();
    if (key == ggml_cpu_main_key && (key == 0 || gen == ggml_cpu_main_gen)) {
        return;
    }
    if (key == 0) {
        ggml_cpu_main_restore();
        return;
    }
    for (int ith = 1; ith < n_threads; ++ith) {
        if (atomic_load_explicit(&ggml_cpu_worker_cpu[ith], memory_order_relaxed) == 0 ||
            atomic_load_explicit(&ggml_cpu_worker_gen[ith], memory_order_relaxed) != gen) {
            return; // not all workers placed yet, retry on the next graph
        }
    }
    ggml_cpu_main_restore();
    if (pthread_getaffinity_np(pthread_self(), sizeof(cpu_set_t), &ggml_cpu_main_affinity) != 0) {
        return;
    }
    cpu_set_t cpus = ggml_cpu_main_affinity;
    for (int ith = 1; ith < n_threads; ++ith) {
        const int cpu = atomic_load_explicit(&ggml_cpu_worker_cpu[ith], memory_order_relaxed) - 1;
        if (cpu < 0) {
            continue; // floats
        }
        CPU_CLR(cpu, &cpus);
        if (mode == 3) {
            // also keep off the workers' hyperthread siblings
            ggml_cpu_thread_siblings(cpu, &cpus);
        }
    }
    ggml_cpu_main_clear_reserved(&cpus);
    ggml_cpu_main_key = key;
    ggml_cpu_main_gen = gen;
    ggml_cpu_main_installed = ggml_cpu_main_affinity;
    // GGML_CPU_MAIN_CPUS=a,b,... replaces the computed set (e.g. to keep the moe-cache fill workers off main)
    const char * main_cpus = getenv("GGML_CPU_MAIN_CPUS");
    if (main_cpus && *main_cpus) {
        CPU_ZERO(&cpus);
        for (const char * p = main_cpus; *p;) {
            char * end = NULL;
            const long c = strtol(p, &end, 10);
            if (end == p) {
                break;
            }
            if (c >= 0 && c < CPU_SETSIZE) {
                CPU_SET((int) c, &cpus);
            }
            p = *end == ',' ? end + 1 : end;
        }
    }
    if (CPU_COUNT(&cpus) > 0) {
        const int rv = pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus);
        if (rv) {
            fprintf(stderr, "warning: main thread affinity failed: %s\n", strerror(rv));
        } else {
            ggml_cpu_main_installed = cpus;
        }
    }
#else
    GGML_UNUSED(threadpool);
    GGML_UNUSED(n_threads);
#endif
}

static void ggml_cpu_pin_worker_core(const struct ggml_threadpool * threadpool, int ith) {
#if defined(__gnu_linux__)
    // OpenMP calls this per graph; pin each team thread only once per ith
    // and again when cores get reserved
    static __thread int pinned_ith = -1;
    static __thread int pinned_gen = -1;
    const int n_nodes = (int) g_state.numa.n_nodes;
    const int gen = ggml_cpu_reserve_generation();
    if (ith < 1 || n_nodes < 1 || (pinned_ith == ith && pinned_gen == gen) || threadpool->pin_mode == 0) {
        return;
    }
    pinned_ith = ith;
    pinned_gen = gen;
    const int node = (ith - 1) % n_nodes;
    // the node's cores no device provider reserved
    int free_cores[GGML_NUMA_MAX_CPUS];
    int n_free = 0;
    for (int i = 0; i < ggml_cpu_pin_n_cores[node]; ++i) {
        if (!ggml_cpu_core_reserved(ggml_cpu_pin_cores[node][i])) {
            free_cores[n_free++] = ggml_cpu_pin_cores[node][i];
        }
    }
    if (n_free == 0 && gen == 0) {
        return;
    }
    const int slot = (ith - 1) / n_nodes;
    int cpu = -1;
    cpu_set_t cpus;
    if (gen == 0 || slot < n_free) {
        cpu = free_cores[slot % n_free];
        CPU_ZERO(&cpus);
        CPU_SET(cpu, &cpus);
    } else {
        // more workers than unreserved cores: float over every cpu off the reserved cores
        cpus = g_state.numa.cpuset;
        ggml_cpu_main_clear_reserved(&cpus);
    }
    const int rv = pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus);
    if (rv) {
        fprintf(stderr, "warning: worker %d core pin failed: %s\n", ith, strerror(rv));
    } else if (ith < GGML_MAX_N_THREADS) {
        atomic_store_explicit(&ggml_cpu_worker_cpu[ith], cpu >= 0 ? cpu + 1 : -1, memory_order_relaxed);
        atomic_store_explicit(&ggml_cpu_worker_gen[ith], gen, memory_order_relaxed);
    }
#else
    GGML_UNUSED(threadpool);
    GGML_UNUSED(ith);
#endif
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        // a graph that excludes this thread is not work: keep polling instead of
        // falling through to the cond wait, which costs a wakeup on the next graph
        return state->pending;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    // While a device provider owns host cores, idle workers sleep: polling only takes cpu from it.
    const uint64_t n_rounds = ggml_cpu_reserve_generation() != 0 ? 0 : 1024UL * 128 * threadpool->poll;

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }
    ggml_cpu_pin_worker_core(threadpool, state->ith);

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    int n_graph = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) >> GGML_THREADPOOL_N_THREADS_BITS;
    n_graph = ((n_graph + 1) << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
           ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
       }

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    // Publish the immutable policy before either persistent or OpenMP workers can pin.
    ggml_cpu_pin_workers_init();

    struct ggml_threadpool * threadpool =
        ggml_aligned_malloc(sizeof(struct ggml_threadpool));
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
        threadpool->moe_preplanned   = false;
        threadpool->moe_acts_copy    = NULL;
        threadpool->moe_acts_copy_size = 0;
        threadpool->pin_mode         = ggml_cpu_pin_mode(tpp);
    }
#if defined(__gnu_linux__)
    if (threadpool->pin_mode < 2) {
        // workers inherit the caller's affinity, not an earlier pool's main-thread restriction
        ggml_cpu_main_restore();
    }
#endif

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_aligned_malloc(workers_size);

    memset(workers, 0, workers_size);
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
    }

    threadpool->workers = workers;

#ifdef GGML_USE_OPENMP
    int32_t cpumask_iter = 0;

    // Compute CPU masks for each thread
    for (int j = 0; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
    }
#else // GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    // Place the main thread last (towards the higher numbered CPU cores).

    int32_t cpumask_iter = 0;

    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);

        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);
    }

    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
            ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
        }
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    threadpool->moe_preplanned = false;
    if (n_threads > 1 && ggml_moe_cache_preplan_graph(threadpool)) {
        n_threads = 1;
    }
    if (n_threads > 1 && ggml_cpu_reserve_generation() != 0) {
        // the team fits beside the reserved cores; 2 cpus stay for the threads driving the devices
        n_threads = MIN(n_threads, MAX(1, ggml_cpu_budget() - ggml_cpu_reserved_count() - 2));
    }
    ggml_cpu_main_avoid_workers(threadpool, n_threads);

#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[ith].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[ith].cpumask);
            }
            ggml_cpu_pin_worker_core(threadpool, ith);
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        // Preserve thread 0's explicit placement when replacing a team launch.
        if (threadpool->moe_preplanned) {
            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
            }
        }
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    // Kick all threads to start the new graph
    ggml_graph_compute_kickoff(threadpool, n_threads);

    // This is a work thread too
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

    // don't leave affinity set on the main thread
    clear_numa_thread_affinity();

    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((_Float16 *)&y[i], vy, vl);
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const _Float16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const _Float16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v_intrinsic) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v_intrinsic)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v_intrinsic)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme2(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME2)
    return 1;
#else
    return 0;
#endif
}

static void ggml_cpu_moe_cache_rows(enum ggml_type type, int n, float * const * dst,
        const void * w, size_t stride, int64_t rows, const void * const * act, int nr) {
    const ggml_vec_dot_batch_rows_t batch_rows = ggml_get_vec_dot_batch_rows(type);
    if (batch_rows) {
        batch_rows(n, dst, w, stride, act, nr, rows);
        return;
    }
    const ggml_vec_dot_t vec_dot = type_traits_cpu[type].vec_dot;
    for (int64_t i = 0; i < rows; ++i) {
        for (int r = 0; r < nr; ++r) {
            vec_dot(n, dst[r] + i, 0, (const char *) w + i*stride, 0, act[r], 0, 1);
        }
    }
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
        ggml_mmid_schedule_init();

        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
                ggml_table_f32_e4m3[i]  = ggml_e4m3_to_fp32(i);
            }

            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // set the time to wait before sleeping a thread
                // this is less aggressive than setting the wait policy to active, but should achieve similar results in most cases
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200"); // 200ms
#else
                setenv("KMP_BLOCKTIME", "200", 0); // 200ms
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
        }
        ggml_moe_cache_cpu_traits = ggml_get_type_traits_cpu;
        ggml_moe_cache_cpu_rows = ggml_cpu_moe_cache_rows;
        ggml_moe_cache_exl3_int8.supports = ggml_cpu_exl3_int8_supports;
        ggml_moe_cache_exl3_int8.prepare = ggml_cpu_exl3_int8_prepare;
        ggml_moe_cache_exl3_int8.dot = ggml_cpu_exl3_int8_dot;
        ggml_moe_cache_exl3_int8.dot_rows = ggml_cpu_exl3_int8_dot_rows;
        ggml_moe_cache_exl3_int8.finish = ggml_cpu_exl3_int8_finish;
        is_first_call = false;
    }

    ggml_critical_section_end();
}
