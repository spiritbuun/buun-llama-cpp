#include "host-feed.cuh"

// HIP pinned memory is not coherent by default, so a kernel could keep reading a stale flag: CUDA only
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

static constexpr int       host_feed_threads     = 1024;
static constexpr int       host_feed_unroll      = 4;
static constexpr long long host_feed_wait_cycles = 60000000000LL; // ~30 s: a seq that is never published

// one block: thread 0 waits until the producer publishes seq, the block copies the slot out of host memory,
// then thread 0 acknowledges seq so the producer may reuse the slot
static __global__ void k_host_feed(
        ggml_host_feed_ring * feed, const int32_t * seq_ptr, const char * data, const size_t slot_size, const int n_slot,
        float4 * dst, const int64_t n4, const int consumer) {
    __shared__ int32_t s_seq;
    if (threadIdx.x == 0) {
        const int32_t seq = *seq_ptr;
        const volatile int32_t * ready = feed->ready + seq % n_slot;
        const long long start = clock64();
        while (*ready != seq) {
#if __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
            __nanosleep(2000);
#endif
            if (clock64() - start > host_feed_wait_cycles) {
                printf("host feed: seq %d was never published\n", seq);
                __trap();
            }
        }
        __threadfence_system();
        s_seq = seq;
    }
    __syncthreads();

    const int32_t  seq = s_seq;
    const float4 * src = (const float4 *) (data + (size_t) (seq % n_slot)*slot_size);
    for (int64_t i0 = threadIdx.x; i0 < n4; i0 += host_feed_unroll*host_feed_threads) {
        float4 v[host_feed_unroll];
#pragma unroll
        for (int j = 0; j < host_feed_unroll; ++j) {
            const int64_t i = i0 + j*host_feed_threads;
            if (i < n4) {
                v[j] = __ldcv(src + i);
            }
        }
#pragma unroll
        for (int j = 0; j < host_feed_unroll; ++j) {
            const int64_t i = i0 + j*host_feed_threads;
            if (i < n4) {
                dst[i] = v[j];
            }
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        ((volatile int32_t *) feed->done)[consumer] = seq;
    }
}

bool ggml_cuda_host_feed_supported(const ggml_tensor * op) {
    if (op->src[0]->type != GGML_TYPE_I32 || op->ne[0] % 4 != 0) {
        return false;
    }
    // the kernel reads the feed through its host address, which needs pinned memory under unified addressing
    ggml_host_feed_ring * feed;
    memcpy(&feed, op->op_params, sizeof(feed));
    cudaPointerAttributes attributes;
    if (cudaPointerGetAttributes(&attributes, feed) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attributes.type == cudaMemoryTypeHost;
}

void ggml_cuda_op_host_feed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_host_feed_ring * feed;
    memcpy(&feed, dst->op_params, sizeof(feed));
    GGML_ASSERT(ctx.device < GGML_HOST_FEED_CPU);
    if (!feed->users[ctx.device]) {
        feed->users[ctx.device] = 1;
    }

    k_host_feed<<<1, host_feed_threads, 0, ctx.stream()>>>(
        feed, (const int32_t *) dst->src[0]->data, feed->data, feed->slot_size, feed->n_slot,
        (float4 *) dst->data, ggml_nelements(dst)/4, ctx.device);
    CUDA_CHECK(cudaGetLastError());
}

#else

bool ggml_cuda_host_feed_supported(const ggml_tensor * op) {
    GGML_UNUSED(op);
    return false;
}

void ggml_cuda_op_host_feed(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("host feed is not supported on this backend");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
