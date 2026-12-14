#pragma once

#include <sys/stat.h>
#include <cstdio>
#include <cstdlib>

// Shared across bit widths; use device memory, not CUDA's serialized constant
// loads. Each attention instantiation has its own copy, as does SET_ROWS.
#include "tcq-rank12.inc"

static __device__ __forceinline__ unsigned tcq_rank_state(const uint8_t * qs, int bit) {
    // At t=127 the three bytes end at qs[49] (3 bits) or qs[33] (2 bits).
    const uint8_t * p = qs + bit / 8;
    return ((unsigned(p[0]) | unsigned(p[1]) << 8 | unsigned(p[2]) << 16) >> (bit % 8)) & 4095;
}

static inline void tcq_rank_load() {
    static const char * common = getenv("TURBO_TCQ_CB");
    static const char * k = getenv("TURBO_TCQ_CB_K");
    static const char * v = getenv("TURBO_TCQ_CB_V");
    if (!common && !k && !v) {
        return;
    }
    static const bool hot = getenv("TURBO_TCQ_HOTSWAP") != nullptr;
    static bool loaded[GGML_CUDA_MAX_DEVICES] = {};
    static time_t stamps[GGML_CUDA_MAX_DEVICES][2] = {};
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (loaded[dev] && !hot) {
        return;
    }
    const char * paths[] = { k ? k : common, v ? v : common };
    for (int side = 0; side < 2; ++side) {
        const char * path = paths[side];
        if (!path) {
            continue;
        }
        struct stat st;
        GGML_ASSERT(stat(path, &st) == 0);
        if (loaded[dev] && stamps[dev][side] == st.st_mtime) {
            continue;
        }
        float labels[4096];
        FILE * f = fopen(path, "rb");
        if (!f || fread(labels, sizeof(float), 4096, f) != 4096 || fgetc(f) != EOF || ferror(f)) {
            GGML_ABORT("TCQ rank L12 requires exactly 4096 float32 labels: %s", path);
        }
        fclose(f);
        if (side) {
            CUDA_CHECK(cudaMemcpyToSymbol(d_tcq_rank_v, labels, sizeof(labels)));
        } else {
            CUDA_CHECK(cudaMemcpyToSymbol(d_tcq_rank_k, labels, sizeof(labels)));
        }
        stamps[dev][side] = st.st_mtime;
    }
    loaded[dev] = true;
}
