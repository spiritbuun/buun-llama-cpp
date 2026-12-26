#include "common.cuh"
#include "cp-async.cuh"
#include "mma.cuh"
#include "fattn-common.cuh"
#include "turbo-quant-cuda.cuh"

using namespace ggml_cuda_mma;

// Config options for the MMA kernel.
// Should not affect results, only speed/register pressure/shared memory use.
struct fattn_mma_config {
    int  nthreads;       // Number of threads per CUDA block.
    int  occupancy;      // Targeted occupancy for the MMA kernel.
    int  nbatch_fa;      // Number of KV rows per softmax rescaling of KQ rowsums and VKQ accumulators.
    int  nbatch_K2;      // Number of K half2 values in direction of DKQ to load in parallel.
    int  nbatch_V2;      // Number of V half2 values in direction of DV to load in parallel.
    int  nbatch_combine; // Number of VKQ half2 values in direction of DV to combine in parallel.
    int  nstages_target; // Number of pipeline stages to use ideally, 1 == always load data synchronously, 2 == preload data if there is hardware support.
    bool Q_in_reg;       // Whether the Q values should be kept permanently in registers.

    constexpr __host__ __device__ fattn_mma_config(
            int nthreads, int occupancy, int nbatch_fa, int nbatch_K2, int nbatch_V2, int nbatch_combine, int nstages_target, bool Q_in_reg) :
        nthreads(nthreads), occupancy(occupancy), nbatch_fa(nbatch_fa), nbatch_K2(nbatch_K2), nbatch_V2(nbatch_V2), nbatch_combine(nbatch_combine),
        nstages_target(nstages_target), Q_in_reg(Q_in_reg) {}
};

#define GGML_CUDA_FATTN_MMA_CONFIG_CASE(DKQ_, DV_, ncols_, nthreads_, occupancy_, nbatch_fa_, nbatch_K2_, nbatch_V2_, nbatch_combine_, nstages_target_, Q_in_reg_) \
    if (DKQ == (DKQ_) && DV == (DV_) && ncols == (ncols_)) {                                                                                                       \
        static_assert((nthreads_)       % 32 == 0 && (nthreads_)       <= 512, "bad nthreads");                                                                    \
        static_assert(                               (occupancy_)      <=   8, "bad occupancy");                                                                   \
        static_assert((nbatch_fa_)      % 32 == 0 && (nbatch_fa_)      <= 256, "bad nbatch_fa");                                                                   \
        static_assert((nbatch_K2_)      %  4 == 0 && (nbatch_K2_)      <= 512, "bad nbatch_K2");                                                                   \
        static_assert((nbatch_V2_)      %  4 == 0 && (nbatch_V2_)      <= 256, "bad nbatch_V2");                                                                   \
        static_assert((nbatch_combine_) %  4 == 0 && (nbatch_combine_) <= 128, "bad nbatch_combine");                                                              \
        static_assert((nstages_target_)      >= 1 && (nstages_target_) <=   2, "bad nstages_target");                                                              \
        return fattn_mma_config{(nthreads_), (occupancy_), (nbatch_fa_), (nbatch_K2_), (nbatch_V2_), (nbatch_combine_), (nstages_target_), (Q_in_reg_)};           \
    }                                                                                                                                                              \

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_ampere(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64,  8, 128, 2, 128,  32,  32,  32, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 16, 128, 2,  64,  32,  32,  32, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 32, 128, 2,  64,  32,  32,  32, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 64, 128, 2,  64,  32,  32,  32, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80,  8, 128, 2, 128,  40,  40,  40, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 16, 128, 2,  64,  40,  40,  40, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 32, 128, 2,  64,  40,  40,  40, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 64, 128, 2,  64,  40,  40,  40, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96,  8, 128, 2, 128,  48,  48,  48, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 16, 128, 2,  64,  48,  48,  48, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 32, 128, 2,  64,  48,  48,  48, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 64, 128, 2,  64,  48,  48,  48, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112,  8, 128, 2, 128,  56,  56,  56, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 16, 128, 2,  64,  56,  56,  56, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 32, 128, 2,  64,  56,  56,  56, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 64, 128, 2,  64,  56,  56,  56, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128,  8, 128, 2, 128,  64,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 16, 128, 2,  64,  64,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 32, 128, 2,  64,  64,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 64, 128, 2,  64,  64,  64,  64, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128,  8,  64, 4,  64,  96,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 16,  64, 4,  32,  96,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 32, 128, 2,  32,  96,  64,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 64, 128, 2,  32,  96,  64,  64, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8, 128, 2,  64, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16, 256, 1,  64, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 128, 2,  32, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 128, 2,  32, 128, 128, 128, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  32, 128, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8, 128, 2,  64, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16, 256, 1,  64, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 256, 1,  32, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  32, 128, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8,  64, 4,  32, 288, 256, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16,  64, 4,  32, 288, 256, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  32, 160, 128, 128, 1, false);

    return fattn_mma_config(32, 1, 0, 0, 0, 0, 0, false);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_turing(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8, 128, 2,  64, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16, 128, 2,  64, 128, 128, 128, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 128, 2,  64, 128, 128,  64, 2, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 128, 2,  64, 128, 128,  64, 2, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  32, 128, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 128, 2,  32, 128, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  32, 128, 128, 128, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16,  64, 4,  32,  96,  64, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128, 128, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  32, 160, 128, 128, 1, false);

    return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_volta(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 128, 128,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  32, 128, 128,  64, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8,  64, 4,  32, 256, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16,  64, 4,  32, 256, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 128, 2,  32, 128, 128,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  32, 128, 128,  64, 1, false);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8,  64, 4,  32, 288, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16,  64, 4,  32, 288, 256,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128,  64, 1, false);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  32, 160, 128,  64, 1, false);

    // TODO tune specifically for Volta
    return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_rdna(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64,  8, 128, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 16, 128, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 32, 128, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 64, 128, 2,  64,  32,  32,  32, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80,  8,  64, 2,  32,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 16,  64, 2,  32,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 32, 128, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 64, 128, 2,  64,  40,  40,  40, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96,  8,  64, 2,  32,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 16,  64, 2,  32,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 32, 128, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 64, 128, 2,  64,  48,  48,  48, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112,  8,  64, 2,  32,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 16,  64, 2,  32,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 32, 128, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 64, 128, 2,  64,  56,  56,  56, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128,  8,  64, 2,  32,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 16,  64, 2,  32,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 32, 128, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 64, 128, 2,  64,  64,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128,  8,  64, 2,  32,  96,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 16,  64, 2,  32,  96,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 32, 128, 2,  64,  96,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 64, 128, 2,  64,  96,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8,  64, 2,  32, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16,  64, 2,  32, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 256, 2,  64, 128, 128,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 256, 2,  64, 128, 128,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 128, 2,  32, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 128, 2,  32, 160, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 128, 2,  32, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 128, 2,  32, 128, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16, 128, 3,  64,  96,  64, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 128, 2,  32, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 128, 2,  32, 160, 128, 128, 1, true);

    return fattn_mma_config(32, 1, 0, 0, 0, 0, 0, false);
}

static constexpr __host__ __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config_cdna(const int DKQ, const int DV, const int ncols) {
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64,  8, 128, 1,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 16, 256, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 32, 256, 2,  64,  32,  32,  32, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 64,  64, 64, 256, 3,  64,  32,  32,  32, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80,  8, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 16, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 32, 256, 2,  64,  40,  40,  40, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 80,  80, 64, 256, 2,  64,  40,  40,  40, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96,  8, 256, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 16, 256, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 32, 256, 2,  64,  48,  48,  48, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE( 96,  96, 64, 256, 2,  64,  48,  48,  48, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112,  8, 256, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 16, 256, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 32, 256, 2,  64,  56,  56,  56, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(112, 112, 64, 256, 2,  64,  56,  56,  56, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128,  8, 256, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 16, 256, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 32, 256, 2,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(128, 128, 64, 256, 2,  64,  64,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128,  8, 256, 1,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 16, 256, 1,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 32, 256, 1,  64,  64,  64,  64, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(192, 128, 64, 512, 1,  64,  64,  64,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256,  8, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 16, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 32, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 512, 1,  64, 128, 128,  64, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 32, 256, 1,  64, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(320, 256, 64, 256, 1,  64, 160, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512,  8, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 16, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 32, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(512, 512, 64, 256, 1,  64, 128, 128, 128, 1, true);

    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512,  8, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 16, 256, 1,  64, 128, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 32, 256, 1,  64, 160, 128, 128, 1, true);
    GGML_CUDA_FATTN_MMA_CONFIG_CASE(576, 512, 64, 256, 1,  64, 160, 128, 128, 1, true);

    return fattn_mma_config(32, 1, 0, 0, 0, 0, 0, false);
}

static __host__ fattn_mma_config ggml_cuda_fattn_mma_get_config(const int DKQ, const int DV, const int ncols, const int cc) {
    if (ampere_mma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
    }
    if (turing_mma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_turing(DKQ, DV, ncols);
    }
    if (amd_mfma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_cdna(DKQ, DV, ncols);
    }
    if (amd_wmma_available(cc)) {
        return ggml_cuda_fattn_mma_get_config_rdna(DKQ, DV, ncols);
    }
    GGML_ASSERT(volta_mma_available(cc));
    return ggml_cuda_fattn_mma_get_config_volta(DKQ, DV, ncols);
}

static constexpr __device__ fattn_mma_config ggml_cuda_fattn_mma_get_config(const int DKQ, const int DV, const int ncols) {
#if defined(AMPERE_MMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_ampere(DKQ, DV, ncols);
#elif defined(TURING_MMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_turing(DKQ, DV, ncols);
#elif defined(AMD_MFMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_cdna(DKQ, DV, ncols);
#elif defined(VOLTA_MMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_volta(DKQ, DV, ncols);
#elif defined(AMD_WMMA_AVAILABLE)
    return ggml_cuda_fattn_mma_get_config_rdna(DKQ, DV, ncols);
#else
    GGML_UNUSED_VARS(DKQ, DV, ncols);
    return fattn_mma_config(32, 1, 0, 0, 0, 0, 0, false);
#endif // defined(AMPERE_MMA_AVAILABLE)
}

static __host__ int ggml_cuda_fattn_mma_get_nthreads(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nthreads;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nthreads(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nthreads;
}

// Typed nbatch_fa hook — an identity today, kept as the seam for per-type tile tuning.
// History (2026-07-02, 27B/3090 @32k): halving to 32 for turbo1_tcq was worth +10% while its
// loader was a latency-bound FWHT chain (needed the occupancy), and its warp-per-row LUT
// successor still needed it (27.75 @32 vs 25.46 @64). Moot once t1 moved to the row-per-thread
// generic-loader shape (28.94 @64) — which requires nbatch_fa >= nthreads to keep threads fed.
static constexpr __host__ __device__ int ggml_cuda_fattn_mma_nbatch_fa_typed_adjust(
        const int nbatch_fa, const int DKQ, const int DV, const ggml_type type_K, const ggml_type type_V) {
    GGML_UNUSED_VARS(DKQ, DV, type_K, type_V);
    return nbatch_fa;
}

static __host__ int ggml_cuda_fattn_mma_get_nbatch_fa_typed(
        const int DKQ, const int DV, const int ncols, const int cc, const ggml_type type_K, const ggml_type type_V) {
    return ggml_cuda_fattn_mma_nbatch_fa_typed_adjust(
        ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nbatch_fa, DKQ, DV, type_K, type_V);
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_fa_typed(
        const int DKQ, const int DV, const int ncols, const ggml_type type_K, const ggml_type type_V) {
    return ggml_cuda_fattn_mma_nbatch_fa_typed_adjust(
        ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nbatch_fa, DKQ, DV, type_K, type_V);
}

static __host__ int ggml_cuda_fattn_mma_get_occupancy(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).occupancy;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_occupancy(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).occupancy;
}

static __host__ int ggml_cuda_fattn_mma_get_nbatch_fa(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nbatch_fa;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_fa(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nbatch_fa;
}

static __host__ int ggml_cuda_fattn_mma_get_nbatch_K2(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nbatch_K2;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_K2(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nbatch_K2;
}

static __host__ int ggml_cuda_fattn_mma_get_nbatch_V2(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nbatch_V2;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_V2(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nbatch_V2;
}

static __host__ int ggml_cuda_fattn_mma_get_nbatch_combine(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nbatch_combine;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nbatch_combine(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nbatch_combine;
}

static __host__ int ggml_cuda_fattn_mma_get_nstages_target(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).nstages_target;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nstages_target(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).nstages_target;
}

static __host__ bool ggml_cuda_fattn_mma_get_Q_in_reg(const int DKQ, const int DV, const int ncols, const int cc) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols, cc).Q_in_reg;
}

static constexpr __device__ bool ggml_cuda_fattn_mma_get_Q_in_reg(const int DKQ, const int DV, const int ncols) {
    return ggml_cuda_fattn_mma_get_config(DKQ, DV, ncols).Q_in_reg;
}

static constexpr __device__ int get_cols_per_thread() {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    return 1; // AMD has a single column per thread.
#else
    return 2; // This is specifically KQ columns, Volta only has a single VKQ column.
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
}

static __host__ int get_cols_per_warp(const int cc) {
    if (turing_mma_available(cc) || amd_wmma_available(cc) || amd_mfma_available(cc)) {
        return 16;
    } else {
        // Volta
        return 32;
    }
}

static __host__ bool ggml_cuda_fattn_mma_get_swizzled(const int DKQ, const int DV, const int ncols, const int cc) {
    return turing_mma_available(cc) &&
        ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, ncols, cc) % 32 == 0 && ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, ncols, cc) % 32 == 0;
}

static constexpr __device__ bool ggml_cuda_fattn_mma_get_swizzled(const int DKQ, const int DV, const int ncols) {
#ifdef TURING_MMA_AVAILABLE
    return ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, ncols) % 32 == 0 && ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, ncols) % 32 == 0;
#else
    GGML_UNUSED_VARS(DKQ, DV, ncols);
    return false;
#endif // TURING_MMA_AVAILABLE
}

// Offsets and strides are in half2 elements. Combination reuses tile_Q while
// multi-stage iteration may still have readers in tile_V in another warp.
static constexpr __host__ __device__ bool ggml_cuda_fattn_mma_combine_needs_sync(
        const int nstages, const int combine_rows, const int combine_stride, const int v_offset) {
    return nstages > 1 && combine_rows*combine_stride > v_offset;
}

// DKQ=DV=256: equal row counts are unsafe after swizzling removes K padding.
static_assert( ggml_cuda_fattn_mma_combine_needs_sync(2, 64, 132, 64*128), "swizzled ncols16 overlap");
static_assert( ggml_cuda_fattn_mma_combine_needs_sync(2, 64, 132, 32*128), "wider combine retains existing barrier");
static_assert(!ggml_cuda_fattn_mma_combine_needs_sync(2, 64, 132, 64*132), "padded tiles do not overlap");
static_assert(!ggml_cuda_fattn_mma_combine_needs_sync(2, 64, 132, 16*132 + 64*128), "persistent Q offsets V");
static_assert(!ggml_cuda_fattn_mma_combine_needs_sync(2, 64, 68, 64*96), "unequal K/V widths use actual stride");
static_assert(!ggml_cuda_fattn_mma_combine_needs_sync(1, 64, 132, 0), "single-stage iteration already synchronizes");

// ------------------------------------------------------------------------------------------------------------------

static __host__ int ggml_cuda_fattn_mma_get_nstages(const int DKQ, const int DV, const int ncols1, const int ncols2, const int cc) {
    return cp_async_available(cc) && ncols2 >= 2 ? ggml_cuda_fattn_mma_get_nstages_target(DKQ, DV, ncols1*ncols2, cc) : 0;
}

static constexpr __device__ int ggml_cuda_fattn_mma_get_nstages(
        const int DKQ, const int DV, const int ncols1, const int ncols2, const bool use_sparse = false,
        const bool sparse_packed = false) {
#ifdef CP_ASYNC_AVAILABLE
    const int target = ncols2 >= 2 ? ggml_cuda_fattn_mma_get_nstages_target(DKQ, DV, ncols1*ncols2) : 0;
    // The dense-mask sparse gather loads its mask synchronously and runs single-stage; packed lists
    // (cell | query bits << 24, padded to whole tiles) pipeline like the dense kernel.
    return use_sparse && !sparse_packed && target > 1 ? 1 : target;
#else
    GGML_UNUSED_VARS(DKQ, DV, ncols1, ncols2, use_sparse, sparse_packed);
    return 0;
#endif // CP_ASYNC_AVAILABLE
}

// ------------------------------------------------------------------------------------------------------------------

template<int stride_tile, int nwarps, int nbatch_fa, bool use_cp_async, bool oob_check, bool use_sparse = false, bool packed = false>
static __device__ __forceinline__ void flash_attn_ext_f16_load_tile(
        const half2 * const __restrict__ KV, half2 * const __restrict__ tile_KV, const int D2, const int stride_KV,
        const int i_sup, const int k_VKQ_0 = 0, const int32_t * const __restrict__ indices = nullptr) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    // K/V data is loaded with decreasing granularity for D for better memory bandwidth.
    // The minimum granularity is 16 bytes.
    constexpr int chunk_size = 16;
    constexpr int h2_per_chunk = chunk_size / sizeof(half2);
    const int chunks_per_row = D2 / h2_per_chunk;
    if constexpr (use_cp_async) {
        static_assert(warp_size == 32, "bad warp_size");
        static_assert(!oob_check || use_sparse, "OOB check not compatible with cp_async");
        constexpr int preload = 64;

        const unsigned int tile_KV_32 = ggml_cuda_cvta_generic_to_shared(tile_KV);

        auto load = [&] __device__ (auto n) {
            const int stride_k = warp_size >> n;
            const int k0_start = stride_k == warp_size ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                             chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > nbatch_fa && i >= nbatch_fa) {
                    break;
                }

#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    int64_t row = i;
                    if constexpr (use_sparse) {
                        // Padding gathers row 0; its -inf mask removes the contribution.
                        const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                        row = packed ? (index & 0xFFFFFF) : (index >= 0 ? index : 0);
                    }
                    cp_async_cg_16<preload>(tile_KV_32 + swizzle<stride_tile*sizeof(half2), char>(i*stride_tile*sizeof(half2) + k*chunk_size, i), KV + row*stride_KV + k*h2_per_chunk);
                }
            }
        };
        // 1: max 32*16=512 bytes, 256 half
        // 2: max 16*16=256 bytes, 128 half
        // 3: max  8*16=128 bytes,  64 half
        // 4: max  4*16= 64 bytes,  32 half
        // 5: max  2*16= 32 bytes,  16 half
        // 6: max  1*16= 16 bytes,   8 half
        ggml_cuda_unroll<6>{}(load);
    } else {
        const half2 zero[4] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        auto load = [&] __device__ (const int n) {
            const int stride_k = 32 >> n;
            const int k0_start = stride_k == 32 ? 0 : chunks_per_row - chunks_per_row % (2*stride_k);
            const int k0_stop  =                      chunks_per_row - chunks_per_row % (1*stride_k);
            const int stride_i = warp_size / stride_k;

            if (k0_start == k0_stop) {
                return;
            }

#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += nwarps*stride_i) {
                const int i = i0 + threadIdx.y*stride_i + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                if (i0 + nwarps*stride_i > nbatch_fa && i >= nbatch_fa) {
                    break;
                }

#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const half2 * src;
                    if constexpr (use_sparse) {
                        const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                        src = packed ? KV + int64_t(index & 0xFFFFFF)*stride_KV + k*h2_per_chunk : (index >= 0 ? KV + int64_t(index)*stride_KV + k*h2_per_chunk : zero);
                    } else {
                        src = !oob_check || i < i_sup ? KV + i*stride_KV + k*h2_per_chunk : zero;
                    }
                    ggml_cuda_memcpy_1<16>(swizzle<stride_tile>(tile_KV, i*stride_tile + k*h2_per_chunk, i), src);
                }
            }
        };
        // 1: max 32*16=512 bytes, 256 half
        // 2: max 16*16=256 bytes, 128 half
        // 3: max  8*16=128 bytes,  64 half
        // 4: max  4*16= 64 bytes,  32 half
        // 5: max  2*16= 32 bytes,  16 half
        // 6: max  1*16= 16 bytes,   8 half
        ggml_cuda_unroll<6>{}(load);
    }
}

template<int ncols1, int nwarps, int nbatch_fa, bool use_cp_async, bool oob_check, bool use_sparse = false, bool packed = false>
static __device__ __forceinline__ void flash_attn_ext_f16_load_mask(
        const half * const __restrict__ mask_h, half * const __restrict__ tile_mask,
        const int stride_mask, const int i_sup, const int j0, const uint3 ne01,
        const int k_VKQ_0 = 0, const int32_t * const __restrict__ indices = nullptr,
        const uint32_t row_active_mask = 0xFFFFFFFFU) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    if constexpr (use_sparse && packed) {
        static_assert(ncols1 <= 8, "packed query bits hold 8 queries");
        GGML_UNUSED_VARS(mask_h, stride_mask, i_sup);
#pragma unroll
        for (int i0 = 0; i0 < nbatch_fa; i0 += warp_size) {
            const int i = i0 + threadIdx.x;
            if (i0 + warp_size > nbatch_fa && i >= nbatch_fa) {
                break;
            }
            const uint32_t qb = uint32_t(indices[k_VKQ_0 + i]) >> 24;
#pragma unroll
            for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
                const int j_sram = j1 + threadIdx.y;
                if (j1 + nwarps > ncols1 && j_sram >= ncols1) {
                    break;
                }
                const bool live = ((qb >> j_sram) & 1u) != 0 || j0 + j_sram >= int(ne01.z);
                tile_mask[j_sram*(nbatch_fa + 8) + i] = __ushort_as_half(live ? 0x0000u : 0xFC00u);
            }
        }
    } else if constexpr (use_cp_async) {
        static_assert(nbatch_fa <= 8*warp_size && nbatch_fa % 8 == 0, "bad nbatch_fa");
        static_assert(!oob_check, "OOB check incompatible with cp_async");
        static_assert(!use_sparse, "sparse mask gather requires synchronous loading");
        constexpr int preload = nbatch_fa >= 32 ? nbatch_fa * sizeof(half) : 64;
        constexpr int cols_per_warp = 8*warp_size/nbatch_fa;
        constexpr int stride_j = nwarps * cols_per_warp;

        const unsigned int tile_mask_32 = ggml_cuda_cvta_generic_to_shared(tile_mask);

#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += stride_j) {
            const int j_sram = j1 + threadIdx.y*cols_per_warp + threadIdx.x / (warp_size/cols_per_warp);
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + stride_j > ncols1 && j_sram >= ncols1) {
                break;
            }

            const int i = 8 * (threadIdx.x % (nbatch_fa/8));

            if (((row_active_mask >> j_sram) & 1u) == 0) {
                *reinterpret_cast<uint4 *>(tile_mask + j_sram*(nbatch_fa + 8) + i) =
                    make_uint4(0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u, 0xFC00FC00u);
            } else {
                cp_async_cg_16<preload>(tile_mask_32 + j_sram*(nbatch_fa*sizeof(half) + 16) + i*sizeof(half), mask_h + int64_t(j_vram)*stride_mask + i);
            }
        }
    } else if constexpr (oob_check || use_sparse) {
#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
            const int j_sram = j1 + threadIdx.y;
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + nwarps > ncols1 && j_sram >= ncols1) {
                break;
            }

#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += warp_size) {
                const int i = i0 + threadIdx.x;

                if constexpr (use_sparse) {
                    const int32_t index = i < i_sup ? indices[k_VKQ_0 + i] : -1;
                    tile_mask[j_sram*(nbatch_fa + 8) + i] = index >= 0 ? mask_h[int64_t(j_vram)*stride_mask + index] : half(-INFINITY);
                } else if (((row_active_mask >> j_sram) & 1u) == 0) {
                    tile_mask[j_sram*(nbatch_fa + 8) + i] = __ushort_as_half(0xFC00u);
                } else {
                    tile_mask[j_sram*(nbatch_fa + 8) + i] = i < i_sup ? mask_h[int64_t(j_vram)*stride_mask + i] : half(0.0f);
                }
            }
        }
    } else if constexpr (nbatch_fa < 2*warp_size) {
        constexpr int cols_per_warp = 2*warp_size/nbatch_fa;
        constexpr int stride_j = nwarps * cols_per_warp;
#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += stride_j) {
            const int j_sram = j1 + threadIdx.y*cols_per_warp + threadIdx.x / (warp_size/cols_per_warp);
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + stride_j > ncols1 && j_sram >= ncols1) {
                break;
            }

            const int i = threadIdx.x % (warp_size/cols_per_warp);

            if (((row_active_mask >> j_sram) & 1u) == 0) {
                const uint32_t neg_inf2 = 0xFC00FC00u;
                ggml_cuda_memcpy_1<sizeof(half2)>(tile_mask + j_sram*(nbatch_fa + 8) + 2*i, &neg_inf2);
            } else {
                ggml_cuda_memcpy_1<sizeof(half2)>(tile_mask + j_sram*(nbatch_fa + 8) + 2*i, mask_h + int64_t(j_vram)*stride_mask + 2*i);
            }
        }
    } else {
#pragma unroll
        for (int j1 = 0; j1 < ncols1; j1 += nwarps) {
            const int j_sram = j1 + threadIdx.y;
            const int j_vram = fastmodulo(j0 + j_sram, ne01);

            if (j1 + nwarps > ncols1 && j_sram >= ncols1) {
                break;
            }

            const bool row_live = ((row_active_mask >> j_sram) & 1u) != 0;
#pragma unroll
            for (int i0 = 0; i0 < nbatch_fa; i0 += 2*warp_size) {
                const int i = i0 + 2*threadIdx.x;

                if (!row_live) {
                    const uint32_t neg_inf2 = 0xFC00FC00u;
                    ggml_cuda_memcpy_1<sizeof(half2)>(tile_mask + j_sram*(nbatch_fa + 8) + i, &neg_inf2);
                } else {
                    ggml_cuda_memcpy_1<sizeof(half2)>(tile_mask + j_sram*(nbatch_fa + 8) + i, mask_h + int64_t(j_vram)*stride_mask + i);
                }
            }
        }
    }
}

// Turbo4 tile loader: reads raw turbo4_0 bytes from GMEM, dequants to half2, writes to shmem tile.
// Each row has D/128 turbo4 blocks (1 for D=128, 2 for D=256). Each block is 66 bytes
// (2-byte norm + 64-byte nibble-packed qs). Threads cooperatively process rows.
template<int D, int stride_tile, int nbatch_fa, int nthreads, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_turbo4_load_tile(
        const char * __restrict__ K_raw,
        half2      * __restrict__ tile_KV,
        const int stride_bytes,
        const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_row = D / 128;
    const int tid = threadIdx.y * warp_size + threadIdx.x;

    for (int row = tid; row < nbatch_fa; row += nthreads) {
        if (oob_check && row >= i_sup) {
#pragma unroll
            for (int b = 0; b < D/2; ++b) {
                tile_KV[row * stride_tile + b] = make_half2(0.0f, 0.0f);
            }
            continue;
        }

        const char * row_ptr = K_raw + (int64_t)row * stride_bytes;

#pragma unroll
        for (int blk_idx = 0; blk_idx < blocks_per_row; ++blk_idx) {
            const block_turbo4_0 * blk = (const block_turbo4_0 *)(row_ptr) + blk_idx;
            const float norm = __half2float(blk->norm);

            half cn_h[16];
#pragma unroll
            for (int c = 0; c < 16; c++) {
                cn_h[c] = __float2half(d_turbo_centroids_4bit_fattn[c] * norm);
            }

// RDNA4's full unroll of this 64-iteration loader exhausts VGPRs and spills heavily.
// Sixteen is the measured runtime optimum; it reduces or removes spills depending on shape.
#if defined(RDNA4)
#pragma unroll 16
#else
#pragma unroll
#endif
            for (int b = 0; b < 64; ++b) {
                const uint8_t byte = blk->qs[b];
                tile_KV[row * stride_tile + blk_idx * 64 + b] = __halves2half2(cn_h[byte & 0xF], cn_h[byte >> 4]);
            }
        }
    }
}

// Turbo8 tile loader: reads raw turbo8_0 bytes from GMEM, dequants to half2, writes to shmem tile.
// 1 byte per value (no nibble packing), 256-entry uniform centroid table read directly from
// constant memory (too large to precompute centroid*norm into registers). Each row has D/128
// turbo8 blocks (1 for D=128, 2 for D=256); each block is 130 bytes (2-byte norm + 128 qs bytes).
template<int D, int stride_tile, int nbatch_fa, int nthreads, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_turbo8_load_tile(
        const char * __restrict__ K_raw,
        half2      * __restrict__ tile_KV,
        const int stride_bytes,
        const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_row = D / 128;
    const int tid = threadIdx.y * warp_size + threadIdx.x;

    for (int row = tid; row < nbatch_fa; row += nthreads) {
        if (oob_check && row >= i_sup) {
#pragma unroll
            for (int b = 0; b < D/2; ++b) {
                tile_KV[row * stride_tile + b] = make_half2(0.0f, 0.0f);
            }
            continue;
        }

        const char * row_ptr = K_raw + (int64_t)row * stride_bytes;

#pragma unroll
        for (int blk_idx = 0; blk_idx < blocks_per_row; ++blk_idx) {
            const block_turbo8_0 * blk = (const block_turbo8_0 *)(row_ptr) + blk_idx;
            const float norm = __half2float(blk->norm);
            // Uniform centroid table is affine: centroid[q]*norm = (q-127.5)/127.5*norm
            // = q*s - norm, with s = norm/127.5. Skip the 256-entry constant-mem lookup
            // and dequant with a single FMA (matches Q8's tile-load cost).
            const float s = norm * (1.0f / 127.5f);
#pragma unroll
            for (int b = 0; b < 64; ++b) {
                const uint8_t q0 = blk->qs[2*b];
                const uint8_t q1 = blk->qs[2*b + 1];
                tile_KV[row * stride_tile + blk_idx * 64 + b] = __halves2half2(
                    __float2half(q0 * s - norm),
                    __float2half(q1 * s - norm));
            }
        }
    }
}

// TCQ2/3 packets are whole 32-bit words in global memory, never staged
// in shared memory. Let CUDA schedule these loads past shared tile stores.
static __device__ __forceinline__ uint32_t ggml_cuda_load_global_u32(const void * p) {
    uint32_t x;
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    memcpy(&x, p, sizeof(x));
#else
    asm("ld.global.u32 %0, [%1];" : "=r"(x) : "l"(p));
#endif
    return x;
}

// Generalized turbo tile loader for non-turbo4 types (turbo3_0, turbo2_0, turbo3_tcq, turbo2_tcq).
// Reads raw quantized bytes from K/V cache, dequants to half2 in shared memory tile.
// is_value selects V alpha (adaptive) vs K alpha (static) for TCQ types.
// ⚠ Two profile-motivated restructures were tried and REVERTED (2026-07-02, 27B/3090 @32k):
// (1) rotated column order (kills the measured 3.96x store-bank-conflict serialization but
//     breaks constant folding of the unrolled bit extraction): t2_tcq 28.3 -> 23.4 t/s;
// (2) warp-per-row + funnel-shift extraction (t1_tcq-style; conflict-free stores AND
//     loop-invariant offsets): t2_tcq 28.3 -> 25.3 t/s — row-per-thread's one-full-row-per-
//     thread single pass beats it at nbatch_fa=64. The store conflicts are real in wavefront
//     counters but NOT binding here; this shape is already well-tuned. Bit-exact both times.
// (3) half-typed smem codebook (bank rows 8 -> 4): +0.6% t/s for +0.29% PPL — reverted, the
//     LUT gather serialization is also not binding; and warp-per-row at its best config
//     (nbatch_fa=32 + half cb) reached only 27.6 vs the incumbent's 28.3-28.5.
template <ggml_type turbo_type, int D, int stride_tile, int nbatch_fa, int nthreads, bool oob_check, bool is_value, int ncols1, int ncols2>
static __device__ __forceinline__ void flash_attn_ext_turbo_load_tile(
        const char * __restrict__ raw,
        half2      * __restrict__ tile,
        const float * __restrict__ cb,
        const int stride_bytes,
        const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;

    if constexpr (turbo_type == GGML_TYPE_TURBO2_TCQ || turbo_type == GGML_TYPE_TURBO3_TCQ) {
        constexpr int bits = turbo_type == GGML_TYPE_TURBO2_TCQ ? 2 : 3;
        using packet = std::conditional_t<bits == 2, block_turbo2_tcq, block_turbo3_tcq>;
        // Ampere's 1x8 decode tile and the RDNA TCQ2 depth tile can
        // assign a whole 128-value packet to each of two adjacent lanes.
        constexpr bool dual = D == 256 && ncols2 == 8 && ((ncols1 == 2 && bits == 2) || ncols1 == 1);
        constexpr int lanes = dual ? 2 : 1;
        const float alpha = is_value ? d_tcq_decode_alpha_v_fattn : d_tcq_decode_alpha_k_fattn;
        for (int row = tid / lanes; row < nbatch_fa; row += nthreads / lanes) {
#pragma unroll
            for (int i = tid % lanes; i < D / 128; i += lanes) {
                half2 * out = tile + row * stride_tile + i * 64;
                if (oob_check && row >= i_sup) {
#pragma unroll
                    for (int b = 0; b < 64; ++b) out[b] = make_half2(0.f, 0.f);
                    continue;
                }
                const char * data = raw + int64_t(row) * stride_bytes + i * sizeof(packet);
                // The norm shares its word with the first code bits.
                const float norm = __half2float(__ushort_as_half(ggml_cuda_load_global_u32(data) & 0xffff)) * alpha;
                // Write four consecutive pairs per instruction on the
                // 1x8 tile to reduce shared-memory bank conflicts.
                constexpr int pairs = dual && ncols1 == 1 ? 4 : 1;
                static_assert(stride_tile % pairs == 0);
#pragma unroll 16
                for (int base = 0; base < 64; base += pairs) {
                    half2 values[pairs];
#pragma unroll
                    for (int j = 0; j < pairs; ++j) {
                        const int b = base + j;
                        // A pair spans 12 + bits bits. Count from the norm so
                        // word loads never run beyond the final packet word.
                        const int bp = 16 + 2 * b * bits;
                        const int shift = bp % 32;
                        const char * word = data + 4 * (bp / 32);
                        uint32_t pair = ggml_cuda_load_global_u32(word) >> shift;
                        if (shift + 12 + bits > 32) {
                            pair |= ggml_cuda_load_global_u32(word + 4) << (32 - shift);
                        }
                        values[j] = __floats2half2_rn(cb[pair & 4095] * norm, cb[(pair >> bits) & 4095] * norm);
                    }
                    memcpy(out + base, values, sizeof(values));
                }
            }
        }
        return;
    }

    for (int row = tid; row < nbatch_fa; row += nthreads) {
        if (oob_check && row >= i_sup) {
#pragma unroll
            for (int b = 0; b < D/2; ++b)
                tile[row * stride_tile + b] = make_half2(0.0f, 0.0f);
            continue;
        }
        const char * row_ptr = raw + (int64_t)row * stride_bytes;

        if constexpr (turbo_type == GGML_TYPE_TURBO3_0) {
            constexpr int blocks_per_row = D / QK_TURBO3;
#pragma unroll
            for (int blk_idx = 0; blk_idx < blocks_per_row; ++blk_idx) {
                const block_turbo3_0 * blk = (const block_turbo3_0 *)(row_ptr) + blk_idx;
                const float norm = __half2float(blk->norm);
                half cn_h[8];
#pragma unroll
                for (int c = 0; c < 8; c++)
                    cn_h[c] = __float2half(d_turbo_centroids_3bit_fattn[c] * norm);
#pragma unroll
                for (int b = 0; b < QK_TURBO3/2; ++b) {
                    const int j0 = b * 2;
                    const int j1 = j0 + 1;
                    const uint8_t low2_0 = (blk->qs[j0/4] >> ((j0%4)*2)) & 0x3;
                    const uint8_t hi1_0  = (blk->signs[j0/8] >> (j0%8)) & 0x1;
                    const uint8_t low2_1 = (blk->qs[j1/4] >> ((j1%4)*2)) & 0x3;
                    const uint8_t hi1_1  = (blk->signs[j1/8] >> (j1%8)) & 0x1;
#if TURBO3_SKEW_EXP >= 2
                    const float * t3ss = is_value ? d_turbo3_ss_v_fattn : d_turbo3_ss_k_fattn;
                    const int cj = (blk_idx * QK_TURBO3) % 128;
                    const half h0 = t3ss[cj + j0] < 0.0f ? __hneg(cn_h[low2_0 | (hi1_0 << 2)]) : cn_h[low2_0 | (hi1_0 << 2)];
                    const half h1 = t3ss[cj + j1] < 0.0f ? __hneg(cn_h[low2_1 | (hi1_1 << 2)]) : cn_h[low2_1 | (hi1_1 << 2)];
                    tile[row * stride_tile + blk_idx * (QK_TURBO3/2) + b] = __halves2half2(h0, h1);
#else
                    tile[row * stride_tile + blk_idx * (QK_TURBO3/2) + b] =
                        __halves2half2(cn_h[low2_0 | (hi1_0 << 2)], cn_h[low2_1 | (hi1_1 << 2)]);
#endif
                }
            }
        } else if constexpr (turbo_type == GGML_TYPE_TURBO2_0) {
            constexpr int blocks_per_row = D / QK_TURBO2;
#pragma unroll
            for (int blk_idx = 0; blk_idx < blocks_per_row; ++blk_idx) {
                const block_turbo2_0 * blk = (const block_turbo2_0 *)(row_ptr) + blk_idx;
                const float norm = __half2float(blk->norm);
                half cn_h[4];
#pragma unroll
                for (int c = 0; c < 4; c++)
                    cn_h[c] = __float2half(d_turbo_centroids_2bit_fattn[c] * norm);
#pragma unroll
                for (int b = 0; b < QK_TURBO2/2; ++b) {
                    const int j0 = b * 2;
                    const int j1 = j0 + 1;
                    const uint8_t idx0 = (blk->qs[j0/4] >> ((j0%4)*2)) & 0x3;
                    const uint8_t idx1 = (blk->qs[j1/4] >> ((j1%4)*2)) & 0x3;
                    tile[row * stride_tile + blk_idx * (QK_TURBO2/2) + b] =
                        __halves2half2(cn_h[idx0], cn_h[idx1]);
                }
            }
        } else if constexpr (turbo_type == GGML_TYPE_TURBO1_TCQ) {
            // turbo1_tcq in the row-per-thread shape that wins for all cheap LUT decodes —
            // unrolled b keeps the window byte/shift arithmetic compile-time constant. This
            // replaced the warp-per-row loader (needed only while the loader carried an
            // in-kernel FWHT): 27.75 -> 28.94 t/s @32k, ahead of t2_tcq, 0.2 behind f16.
            const float alpha = is_value ? d_tcq_decode_alpha_v_fattn : d_tcq_decode_alpha_k_fattn;
            constexpr int blocks_per_row = D / QK_TURBO1_TCQ;
#pragma unroll
            for (int blk_idx = 0; blk_idx < blocks_per_row; ++blk_idx) {
                const block_turbo1_tcq * blk = (const block_turbo1_tcq *)(row_ptr) + blk_idx;
                const float norm = __half2float(blk->norm) * alpha;
#pragma unroll
                for (int b = 0; b < QK_TURBO1_TCQ/2; ++b) {
                    const int t0 = b * 2;
                    const int t1 = t0 + 1;
                    const uint16_t raw0 = (uint16_t)blk->qs[t0/8] | ((uint16_t)blk->qs[t0/8+1] << 8);
                    const int state0 = (raw0 >> (t0%8)) & 0xFF;
                    const uint16_t raw1 = (uint16_t)blk->qs[t1/8] | ((uint16_t)blk->qs[t1/8+1] << 8);
                    const int state1 = (raw1 >> (t1%8)) & 0xFF;
                    tile[row * stride_tile + blk_idx * (QK_TURBO1_TCQ/2) + b] =
                        __halves2half2(__float2half(cb[state0] * norm),
                                       __float2half(cb[state1] * norm));
                }
            }
        }
    }
}

// bit-cast helpers for the conversion-free q8_0 tile loader
static __device__ __forceinline__ half2 ggml_cuda_u32_as_half2(const uint32_t x) {
    half2 r; memcpy(&r, &x, sizeof(r)); return r;
}

// Q8_0 tile loader for the fused mixed-KV MMA path (conversion-free).
// Each lane decodes eight consecutive values (four half2) per iteration and writes one
// 8-byte-aligned chunk (no tile swizzling in this tree, so 16B stores are not guaranteed
// by the +4 row padding). int8 -> half is done without I2F: the byte is XORed with 0x80
// (u = q+128, 0..255) and placed in the low byte of an fp16 word whose high byte is 0x64,
// which is exactly 1024+u in fp16 (ulp is 1 on [1024,2048)); subtracting 1152 (0x6480) is
// exact and gives q. The final d*q multiply is the same __hmul2 as the f16 dequant path, so
// the tile is bit-identical to d2 * make_half2(q0, q1).
template<int stride_tile, int nbatch_fa, int nthreads, int D2, bool oob_check>
static __device__ __forceinline__ void flash_attn_ext_q8_0_load_tile(
        const char * const __restrict__ KV_raw, half2 * const __restrict__ tile_KV,
        const int stride_bytes, const int i_sup) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.y * warp_size + threadIdx.x;
    constexpr int half2_per_chunk = 4;
    static_assert(D2 % half2_per_chunk == 0, "D2 must be a multiple of 4");
    constexpr int chunks_per_row = D2 / half2_per_chunk;
    constexpr int nchunks = nbatch_fa * chunks_per_row;

    const half2 bias = ggml_cuda_u32_as_half2(0x6480u | (0x6480u << 16));

    for (int linear = tid; linear < nchunks; linear += nthreads) {
        const int row = linear / chunks_per_row;
        const int col = (linear - row * chunks_per_row) * half2_per_chunk;
        if (oob_check && row >= i_sup) {
            for (int c = 0; c < half2_per_chunk; ++c) {
                tile_KV[row * stride_tile + col + c] = make_half2(0.0f, 0.0f);
            }
            continue;
        }

        const int i0 = 2 * col; // first of eight values, 8-aligned so inside one block
        const block_q8_0 & block = ((const block_q8_0 *) (KV_raw + (int64_t) row * stride_bytes))[i0 / QK8_0];
        const int iq = i0 % QK8_0;
        const half2 d2 = __half2half2(block.d);
        // block.qs + iq is 2-byte aligned (sizeof(block_q8_0) == 34, iq even)
        const uint16_t * qp = (const uint16_t *) (block.qs + iq);
        const uint32_t w0 = __byte_perm((uint32_t) qp[0], (uint32_t) qp[1], 0x5410) ^ 0x80808080u; // q0..q3 + 128
        const uint32_t w1 = __byte_perm((uint32_t) qp[2], (uint32_t) qp[3], 0x5410) ^ 0x80808080u; // q4..q7 + 128
        const uint32_t p0 = __byte_perm(w0, 0x64646464u, 0x5140); // (1024+q0..q3) high/low bytes
        const uint32_t p1 = __byte_perm(w0, 0x64646464u, 0x7362);
        const uint32_t p2 = __byte_perm(w1, 0x64646464u, 0x5140);
        const uint32_t p3 = __byte_perm(w1, 0x64646464u, 0x7362);
        tile_KV[row * stride_tile + col + 0] = d2 * __hsub2(ggml_cuda_u32_as_half2(p0), bias);
        tile_KV[row * stride_tile + col + 1] = d2 * __hsub2(ggml_cuda_u32_as_half2(p1), bias);
        tile_KV[row * stride_tile + col + 2] = d2 * __hsub2(ggml_cuda_u32_as_half2(p2), bias);
        tile_KV[row * stride_tile + col + 3] = d2 * __hsub2(ggml_cuda_u32_as_half2(p3), bias);
    }
}

static __device__ __forceinline__ float fwht128_butterfly_linear(float val, float * smem, const int tid) {
#pragma unroll
    for (int h = 1; h <= 16; h *= 2) {
        const float other = __shfl_xor_sync(0xFFFFFFFFULL, val, h);
        val = (tid & h) ? (other - val) : (val + other);
    }

    if (tid < 128) {
        smem[tid] = val;
    }
    __syncthreads();
    if (tid < 128) {
        val = (tid & 32) ? (smem[tid - 32] - val) : (val + smem[tid + 32]);
    }
    __syncthreads();

    if (tid < 128) {
        smem[tid] = val;
    }
    __syncthreads();
    if (tid < 128) {
        val = (tid & 64) ? (smem[tid - 64] - val) : (val + smem[tid + 64]);
    }
    __syncthreads();

    return val;
}


// Raw-byte staging of compressed KV tiles (GQA-packed fused instances, D=256): the packed
// tile rows are copied global->shared with cp.async one tile ahead and the loaders dequantize
// from shared memory, so DRAM latency overlaps the previous tile's MMA work. Port of the
// llamAmpere staging path (a0a53e354 + 338786fe8, see provenance in the commit message),
// re-derived for buun's loader chain (plain generic loads - no stream-load switch needed)
// and restricted to the pairs whose row codecs exist here. GGML_CUDA_NO_TURBO_STAGE
// disables it at compile time.
#ifndef GGML_CUDA_NO_TURBO_STAGE
#define GGML_CUDA_TURBO_STAGE 1
#else
#define GGML_CUDA_TURBO_STAGE 0
#endif
template<int DKQ, int DV, int ncols1, int ncols2, ggml_type type_K, ggml_type type_V>
static constexpr __host__ __device__ bool ggml_cuda_fattn_turbo_stage() {
    if (!(GGML_CUDA_TURBO_STAGE && ncols2 > 1 && DKQ == 256 && DV == 256)) {
        return false;
    }
    // Measured on RTX 3090, kv=100352, test-backend-ops perf, both KV layouts:
    //   q8_0 K / q8_0 V, ncols1 < 8:  -24..-29% staged (both layouts)
    //   q8_0 K / q8_0 V, (8,8):       +12..+16% (the wide tile already hides load latency)
    //   q8_0 K / turbo3 V:            interleaved -20..-24% (all widths), contiguous +0.3..+3.6%
    //                                 -> staged unconditionally: the interleaved KV-cache
    //                                 layout is what llama-server runs; a runtime layout gate
    //                                 would vary shmem per launch of one instance (the
    //                                 once-per-instance shared-memory attribute raise in the
    //                                 launcher cannot track that) and keep the staged branches
    //                                 register-live in the disabled mode (+45% measured).
    //   turbo4/turbo4:                +53..+140% (132 B rows: 4-byte fallback copies when
    //                                 contiguous, sector-misaligned rounded chunks when
    //                                 interleaved) -> never staged
    if (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q8_0) {
        return ncols1 < 8;
    }
    return type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_TURBO3_0;
}
template<int DKQ, ggml_type type_K>
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_k_row() {
    return type_K == GGML_TYPE_Q8_0     ? (DKQ/QK8_0)      * (int) sizeof(block_q8_0) :
           type_K == GGML_TYPE_TURBO4_0 ? (DKQ/QK_TURBO4)  * (int) sizeof(block_turbo4_0) : 0;
}
template<int DV, ggml_type type_V>
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_v_row() {
    return type_V == GGML_TYPE_Q8_0     ? (DV/QK8_0)       * (int) sizeof(block_q8_0) :
           type_V == GGML_TYPE_TURBO3_0 ? (DV/QK_TURBO3)   * (int) sizeof(block_turbo3_0) :
           type_V == GGML_TYPE_TURBO4_0 ? (DV/QK_TURBO4)   * (int) sizeof(block_turbo4_0) : 0;
}
// Shared-memory pitch of a staged row. Rows whose length is not a multiple of 16 (turbo4,
// 132 B) are copied as the 16-byte chunks covering [row start, row end) at the row's own
// alignment (0/4/8/12 mod 16 in the interleaved-head KV-cache layout), so the staged row
// needs room for up to 12 leading bytes: 132 -> 144; 272 (q8_0) and 112 (turbo3) stay.
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_pitch(const int row_bytes) {
    return row_bytes % 16 == 0 ? row_bytes : 16 * ((row_bytes + 12 + 15) / 16);
}
template<int DKQ, ggml_type type_K>
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_k_pitch() {
    return ggml_cuda_fattn_turbo_stage_pitch(ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>());
}
template<int DV, ggml_type type_V>
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_v_pitch() {
    return ggml_cuda_fattn_turbo_stage_pitch(ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>());
}
// nbatch_fa is a runtime value in the launcher, so it is a function argument here.
template<int DKQ, int DV, int ncols2, ggml_type type_K, ggml_type type_V>
static constexpr __host__ __device__ int ggml_cuda_fattn_turbo_stage_bytes(const int nbatch_fa) {
    return nbatch_fa * (ggml_cuda_fattn_turbo_stage_k_pitch<DKQ, type_K>() +
                        ggml_cuda_fattn_turbo_stage_v_pitch<DV, type_V>());
}
static constexpr __host__ __device__ int ggml_cuda_fattn_align16(const int x) { return (x + 15) & ~15; }

// Copy-shape selection, mirroring llamAmpere 338786fe8: rows that are 16-byte multiples copy
// row-wise with 16-byte chunks; contiguous tiles (pitch == row_bytes) whose row length is not
// a 16-byte multiple copy as one flat 16-byte-aligned range; interleaved KV-cache rows copy as
// the 16-byte chunks covering each row at its own alignment a = src mod 16 (identical for every
// row because the pitch is a multiple of 16), landing at offset a inside the staged pitch;
// anything else falls back to 4-byte cp.async.ca. Consumers recompute (pitch, off) from the
// same (src, stride) via flash_attn_ext_turbo_stage_layout.
template<int row_bytes>
static __device__ __forceinline__ bool flash_attn_ext_turbo_stage_is_flat(const char * src, const int stride_bytes, const int nrows) {
    // flat copies need a 16-byte multiple tile; the runtime row bound keeps issuer and
    // consumer on the same branch for the same tile (both see the same src/stride/nrows)
    return row_bytes % 16 != 0 && stride_bytes == row_bytes && ((uintptr_t) src & 15) == 0 &&
        (nrows * row_bytes) % 16 == 0;
}
template<int row_bytes>
static __device__ __forceinline__ bool flash_attn_ext_turbo_stage_is_rounded(const int stride_bytes) {
    return row_bytes % 16 != 0 && stride_bytes % 16 == 0 && stride_bytes >= row_bytes + 16;
}
template<int row_bytes>
static __device__ __forceinline__ void flash_attn_ext_turbo_stage_layout(const char * src, const int stride_bytes, const int nrows, int & pitch, int & off) {
    if (flash_attn_ext_turbo_stage_is_flat<row_bytes>(src, stride_bytes, nrows)) {
        pitch = row_bytes; off = 0;
    } else if (flash_attn_ext_turbo_stage_is_rounded<row_bytes>(stride_bytes)) {
        pitch = ggml_cuda_fattn_turbo_stage_pitch(row_bytes); off = (int) ((uintptr_t) src & 15);
    } else {
        pitch = ggml_cuda_fattn_turbo_stage_pitch(row_bytes); off = 0;
    }
}
// nrows is a RUNTIME bound (valid rows of this tile): the tail tile of an odd KV length stages
// only the rows that exist, so staging never reads past the K/V view (tight test allocations).
template<int nthreads, int row_bytes>
static __device__ __forceinline__ void flash_attn_ext_turbo_stage_issue(const unsigned int dst32, const char * src, const int stride_bytes, const int nrows) {
    constexpr int pitch = ggml_cuda_fattn_turbo_stage_pitch(row_bytes);
    const int tid = threadIdx.y * ggml_cuda_get_physical_warp_size() + threadIdx.x;
    if constexpr (row_bytes % 16 == 0) {
        constexpr int chunks_per_row = row_bytes / 16;
        for (int c = tid; c < nrows * chunks_per_row; c += nthreads) {
            const int row = c / chunks_per_row;
            const int off = (c - row * chunks_per_row) * 16;
            cp_async_cg_16<0>(dst32 + row * pitch + off, src + (int64_t) row * stride_bytes + off);
        }
        return;
    }
    if (flash_attn_ext_turbo_stage_is_flat<row_bytes>(src, stride_bytes, nrows)) {
        const int nbytes = nrows * row_bytes;
        for (int off = tid * 16; off < nbytes; off += nthreads * 16) {
            cp_async_cg_16<0>(dst32 + off, src + off);
        }
        return;
    }
    if (flash_attn_ext_turbo_stage_is_rounded<row_bytes>(stride_bytes)) {
        const int a = (int) ((uintptr_t) src & 15);           // 0, 4, 8 or 12: same for every row of the tile
        const char * base = src - a;                          // 16-byte aligned
        const int chunks_per_row = (a + row_bytes + 15) / 16; // <= pitch/16
        for (int c = tid; c < nrows * chunks_per_row; c += nthreads) {
            const int row = c / chunks_per_row;
            const int off = (c - row * chunks_per_row) * 16;
            cp_async_cg_16<0>(dst32 + row * pitch + off, base + (int64_t) row * stride_bytes + off);
        }
        return;
    }
    static_assert(row_bytes % 4 == 0, "packed rows are 4-byte multiples");
    constexpr int chunks_per_row = row_bytes / 4;
    for (int c = tid; c < nrows * chunks_per_row; c += nthreads) {
        const int row = c / chunks_per_row;
        const int off = (c - row * chunks_per_row) * 4;
        cp_async_ca_4(dst32 + row * pitch + off, src + (int64_t) row * stride_bytes + off);
    }
}


// a5: packed sparse lists stage each KV tile's entries in a 2-slot shared ring, fetched with cp.async two tiles
// ahead, so neither the mask fill nor the K/V gathers wait on a global load
template<int nbatch_fa>
static __device__ __forceinline__ void flash_attn_ext_a5_idx_issue(int32_t * const slot, const int32_t * const src) {
#ifdef CP_ASYNC_AVAILABLE
    static_assert(nbatch_fa % 4 == 0 && nbatch_fa/4 <= 32, "bad nbatch_fa");
    if (threadIdx.y == 0 && threadIdx.x < nbatch_fa/4) {
        cp_async_cg_16<0>(ggml_cuda_cvta_generic_to_shared(slot) + 16*threadIdx.x, src + 4*threadIdx.x);
    }
#else
    GGML_UNUSED_VARS(slot, src);
#endif
}

template<int DKQ, int DV, int ncols1, int ncols2, int nwarps,
    bool use_logit_softcap, bool V_is_K_view, bool needs_fixup, bool is_fixup, bool last_iter, bool oob_check,
    typename T_A_KQ, typename T_B_KQ, typename T_C_KQ, typename T_A_VKQ, typename T_B_VKQ, typename T_C_VKQ,
    ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, bool use_sparse = false, bool sparse_packed = false, bool sparse_mask = false>
static __device__ __forceinline__ void flash_attn_ext_f16_iter(
        const float2 * const __restrict__ Q_f2,
        const half2  * const __restrict__ K_h2,
        const half2  * const __restrict__ V_h2,
        const half   * const __restrict__ mask_h,
        const int32_t * const __restrict__ indices,
        float2       * const __restrict__ dstk,
        float2       * const __restrict__ dstk_fixup,
        const float scale,
        const float slope,
        const float logit_softcap,
        const uint3 ne01,
        const int ne02,
        const int stride_K,
        const int stride_V,
        const int stride_mask,
        half2        * const __restrict__ tile_Q,
        half2        * const __restrict__ tile_K,
        half2        * const __restrict__ tile_V,
        half         * const __restrict__ tile_mask,
        const float  * const __restrict__ smem_cb,
        const float  * const __restrict__ smem_cb_v,
        T_B_KQ       * const __restrict__ Q_B,
        T_C_VKQ      * const __restrict__ VKQ_C,
        float        * const __restrict__ KQ_max,
        float        * const __restrict__ KQ_rowsum,
        const int jt,
        const int kb0,
        const int k_VKQ_sup,
        const int ne11 = 0,
        char * const __restrict__ raw_K = nullptr,
        char * const __restrict__ raw_V = nullptr,
        int32_t * const __restrict__ a5_ring = nullptr,
        const uint32_t row_active_mask = 0xFFFFFFFFU,
        const int next_kb0 = -1,
        const uint32_t next_row_active_mask = 0xFFFFFFFFU) {
#if defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    constexpr int  warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int  ncols           = ncols1 * ncols2;
    constexpr int  cols_per_warp   = T_B_KQ::I;
    constexpr int  cols_per_thread = get_cols_per_thread();
    constexpr int  np              = cols_per_warp > ncols ? nwarps : nwarps * cols_per_warp/ncols; // Number of parallel CUDA warps per Q column.
    constexpr int  nbatch_fa       = ggml_cuda_fattn_mma_get_nbatch_fa_typed(DKQ, DV, ncols, type_K, type_V);
    constexpr int  nbatch_K2       = ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, ncols);
    constexpr int  nbatch_V2       = ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, ncols);
    constexpr bool Q_in_reg        = ggml_cuda_fattn_mma_get_Q_in_reg (DKQ, DV, ncols);
    // Per-side turbo flags gate the K/V tile-load chains independently: in an asymmetric
    // f16<->turbo pair each side takes its own loader (the f16 side must use the plain f16
    // tile load, which the turbo loaders below lack). is_turbo_kv is the combined property,
    // needed only to disable the multi-stage cp.async pipeline (which requires both sides f16).
    constexpr bool is_turbo_k      = (type_K != GGML_TYPE_F16);
    constexpr bool is_turbo_v      = (type_V != GGML_TYPE_F16);
    constexpr bool is_turbo_kv     = is_turbo_k || is_turbo_v;
    constexpr int  nstages         = is_turbo_kv ? 0 : ggml_cuda_fattn_mma_get_nstages(DKQ, DV, ncols1, ncols2, use_sparse, sparse_packed);

    // Turbo decoders produce padded, unswizzled tiles; only the F16 pair uses the swizzled loader.
    constexpr bool swz = !is_turbo_kv && ggml_cuda_fattn_mma_get_swizzled(DKQ, DV, ncols);
    constexpr int stride_tile_K = swz ? nbatch_K2 : nbatch_K2 + 4;
    constexpr int stride_tile_V = V_is_K_view ? stride_tile_K : (swz ? nbatch_V2 : nbatch_V2 + 4);

    const int k_VKQ_0 = kb0 * nbatch_fa;

    // cp.async staging of the packed KV tiles (see ggml_cuda_fattn_turbo_stage): active only
    // when process_tile handed us the staging buffers (GQA-packed, D=256, staged pairs).
    constexpr bool turbo_stage_c = ggml_cuda_fattn_turbo_stage<DKQ, DV, ncols1, ncols2, type_K, type_V>() && !oob_check;
    const bool turbo_stage = turbo_stage_c && raw_K != nullptr;
    // valid staged rows of THIS tile: the issuer bounded its copies the same way, so the
    // stage_layout branch selection below matches the copy shape that landed in shmem
    const int stage_rows = turbo_stage ? min(nbatch_fa, ne11 - k_VKQ_0) : 0;

#if defined(TURING_MMA_AVAILABLE)
    T_C_KQ KQ_C[nbatch_fa/(np*(cols_per_warp == 8 ? T_C_KQ::I : T_C_KQ::J))];
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    T_C_KQ KQ_C[nbatch_fa/(np*T_C_KQ::J)];
#else // Volta
    T_C_KQ KQ_C[nbatch_fa/(np*T_C_KQ::J)];
#endif // defined(TURING_MMA_AVAILABLE)

    if constexpr (nstages > 1) {
        static_assert(!oob_check, "OOB check incompatible with multi-stage pipeline");
        static_assert(!V_is_K_view, "K data reuse not implemented multi-stage loading");
        static_assert(nbatch_K2 == DKQ/2, "batching not implemented for multi stage loading");
        constexpr bool use_cp_async = true;
        cp_async_wait_all();
        __syncthreads();
        if constexpr (sparse_packed) {
            flash_attn_ext_f16_load_tile<stride_tile_V, nwarps, nbatch_fa, use_cp_async, oob_check, true, true>
                (V_h2, tile_V, nbatch_V2, stride_V, k_VKQ_sup, 0, a5_ring + (kb0 & 1)*nbatch_fa);
        } else {
            flash_attn_ext_f16_load_tile<stride_tile_V, nwarps, nbatch_fa, use_cp_async, oob_check>
                (V_h2 + int64_t(k_VKQ_0)*stride_V, tile_V, nbatch_V2, stride_V, k_VKQ_sup);
        }
    } else {
        constexpr bool use_cp_async = nstages == 1 && !use_sparse;
        if (ncols2 > 1 || mask_h) {
            flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                (mask_h + (use_sparse ? 0 : k_VKQ_0), tile_mask, stride_mask, k_VKQ_sup, jt*ncols1, ne01, k_VKQ_0, indices, row_active_mask);
        }
    }

    // For MLA K and V have the same data.
    // Therefore, iterate over K in reverse and later re-use the data if possible.
#pragma unroll
    for (int k0_start = (DKQ/2-1) - (DKQ/2-1) % nbatch_K2; k0_start >= 0; k0_start -= nbatch_K2) {
        const int k0_stop = k0_start + nbatch_K2 < DKQ/2 ? k0_start + nbatch_K2 : DKQ/2;

        if constexpr (nstages <= 1) {
            // f16 K (whether both sides f16 or the f16 side of an asymmetric pair) uses the plain
            // f16 tile load — the turbo loaders below have no F16 case. In turbo mode nstages == 0,
            // so use_cp_async is false and the load is synchronous; Q is left unrotated for f16 K at
            // dispatch (fused_k_original_domain), so the tile matches.
            if constexpr (!is_turbo_k) {
                const int k0_diff = k0_stop - k0_start;
                constexpr bool use_cp_async = nstages == 1;
                flash_attn_ext_f16_load_tile<stride_tile_K, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                    (K_h2 + (use_sparse ? 0 : int64_t(k_VKQ_0)*stride_K) + k0_start, tile_K, k0_diff, stride_K, k_VKQ_sup, k_VKQ_0, indices);
                if (use_cp_async) {
                    cp_async_wait_all();
                }
            } else if constexpr (type_K == GGML_TYPE_TURBO4_0) {
                const char * K_raw = (const char *)K_h2;
                constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
                if (turbo_stage) {
                    cp_async_wait_all();
                    __syncthreads();
                    int K_pitch, K_off;
                    flash_attn_ext_turbo_stage_layout<ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>()>(
                        K_raw + int64_t(k_VKQ_0) * stride_K, stride_K, stage_rows, K_pitch, K_off);
                    flash_attn_ext_turbo4_load_tile<DKQ, stride_tile_K, nbatch_fa, nthreads_turbo, oob_check>(
                        raw_K + K_off, tile_K, K_pitch, k_VKQ_sup);
                } else {
                    flash_attn_ext_turbo4_load_tile<DKQ, stride_tile_K, nbatch_fa, nthreads_turbo, oob_check>(
                        K_raw + int64_t(k_VKQ_0) * stride_K, tile_K, stride_K, k_VKQ_sup);
                }
            } else if constexpr (type_K == GGML_TYPE_TURBO8_0) {
                const char * K_raw = (const char *)K_h2;
                constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
                flash_attn_ext_turbo8_load_tile<DKQ, stride_tile_K, nbatch_fa, nthreads_turbo, oob_check>(
                    K_raw + int64_t(k_VKQ_0) * stride_K, tile_K, stride_K, k_VKQ_sup);
            } else if constexpr (type_K == GGML_TYPE_Q8_0) {
                // conversion-free q8_0 K: raw cache bytes dequanted in-tile (no I2F)
                const char * K_raw = (const char *)K_h2;
                constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
                if (turbo_stage) {
                    cp_async_wait_all();
                    __syncthreads();
                    int K_pitch, K_off;
                    flash_attn_ext_turbo_stage_layout<ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>()>(
                        K_raw + int64_t(k_VKQ_0) * stride_K, stride_K, stage_rows, K_pitch, K_off);
                    flash_attn_ext_q8_0_load_tile<stride_tile_K, nbatch_fa, nthreads_turbo, DKQ/2, oob_check>(
                        raw_K + K_off, tile_K, K_pitch, k_VKQ_sup);
                } else {
                    flash_attn_ext_q8_0_load_tile<stride_tile_K, nbatch_fa, nthreads_turbo, DKQ/2, oob_check>(
                        K_raw + int64_t(k_VKQ_0) * stride_K, tile_K, stride_K, k_VKQ_sup);
                }
            } else {
                static_assert(type_K == GGML_TYPE_TURBO4_0 || type_K == GGML_TYPE_TURBO8_0 || type_K == GGML_TYPE_Q8_0 ||
                    type_K == GGML_TYPE_TURBO3_0 || type_K == GGML_TYPE_TURBO2_0 ||
                    type_K == GGML_TYPE_TURBO3_TCQ || type_K == GGML_TYPE_TURBO2_TCQ || type_K == GGML_TYPE_TURBO1_TCQ,
                    "only q8_0, turbo1-4 and TCQ K supported on the compressed MMA path");
                const char * K_raw = (const char *)K_h2;
                constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
                flash_attn_ext_turbo_load_tile<type_K, DKQ, stride_tile_K, nbatch_fa, nthreads_turbo, oob_check, false, ncols1, ncols2>(
                    K_raw + int64_t(k_VKQ_0) * stride_K, tile_K, smem_cb, stride_K, k_VKQ_sup);
            }
            __syncthreads();
            if constexpr (turbo_stage_c) {
                if (turbo_stage && !last_iter) {
                    // raw_K is consumed; stage the next tile's packed K while this tile computes
                    constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
                    flash_attn_ext_turbo_stage_issue<nthreads_turbo, ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>()>(
                        ggml_cuda_cvta_generic_to_shared(raw_K),
                        (const char *) K_h2 + int64_t(k_VKQ_0 + nbatch_fa) * stride_K, stride_K,
                        min(nbatch_fa, ne11 - (k_VKQ_0 + nbatch_fa)));
                }
            }
        }

        // Calculate tile of KQ:
        if constexpr (Q_in_reg) {
#pragma unroll
            for (int i_KQ_00 = 0; i_KQ_00 < nbatch_fa; i_KQ_00 += np*T_A_KQ::I) {
                const int i_KQ_0 = i_KQ_00 + (threadIdx.y % np)*T_A_KQ::I;
#pragma unroll
                for (int k_KQ_0 = k0_start; k_KQ_0 < k0_stop; k_KQ_0 += T_A_KQ::J) {
                    T_A_KQ K_A;
                    load_ldmatrix_swizzled<stride_tile_K>(K_A, tile_K, i_KQ_0*stride_tile_K + k_KQ_0-k0_start);
                    if constexpr (cols_per_warp == 8) {
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[k_KQ_0/T_A_KQ::J]);
                    } else {
                        // Wide version of KQ_C is column-major
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                        // AMD matrix C is column-major.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[k_KQ_0/T_A_KQ::J]);
#else
                        // swap A and B for CUDA.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], Q_B[k_KQ_0/T_A_KQ::J], K_A);
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    }
                }
            }
        } else {
            constexpr int stride_tile_Q = DKQ/2 + 4;
#pragma unroll
            for (int k_KQ_0 = k0_start; k_KQ_0 < k0_stop; k_KQ_0 += T_A_KQ::J) {
                load_ldmatrix(Q_B[0], tile_Q + (threadIdx.y / np)*(T_B_KQ::I*stride_tile_Q) + k_KQ_0, stride_tile_Q);

#pragma unroll
                for (int i_KQ_00 = 0; i_KQ_00 < nbatch_fa; i_KQ_00 += np*T_A_KQ::I) {
                    const int i_KQ_0 = i_KQ_00 + (threadIdx.y % np)*T_A_KQ::I;

                    T_A_KQ K_A;
                    load_ldmatrix_swizzled<stride_tile_K>(K_A, tile_K, i_KQ_0*stride_tile_K + k_KQ_0-k0_start);

                    if constexpr (cols_per_warp == 8) {
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[0]);
                    } else {
                        // Wide version of KQ_C is column-major
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                        // AMD matrix C is column-major.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], K_A, Q_B[0]);
#else
                        // swap A and B for CUDA.
                        mma(KQ_C[i_KQ_00/(np*T_A_KQ::I)], Q_B[0], K_A);
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    }
                }
            }
        }

        if constexpr (nstages <= 1) {
            __syncthreads(); // Only needed if tile_K == tile_V.
        }
    }

    if (use_logit_softcap) {
        constexpr int stride = cols_per_warp == 8 ? np*T_C_KQ::I : np*T_C_KQ::J;
        static_assert(nbatch_fa % stride == 0, "bad loop size");
#pragma unroll
        for (int i = 0; i < nbatch_fa/stride; ++i) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                KQ_C[i].x[l] = logit_softcap*tanhf(KQ_C[i].x[l]);
            }
        }
    }

    float KQ_max_new[cols_per_thread];
#pragma unroll
    for (int col = 0; col < cols_per_thread; ++col) {
        KQ_max_new[col] = KQ_max[col];
    }
    float KQ_rowsum_add[cols_per_thread] = {0.0f};

    if constexpr (cols_per_warp == 8) {
        if (ncols2 > 1 || mask_h) {
#pragma unroll
            for (int i00 = 0; i00 < nbatch_fa; i00 += np*T_C_KQ::I) {
                const int i0 = i00 + (threadIdx.y % np)*T_C_KQ::I;
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    const int i = i0 + T_C_KQ::get_i(l);
                    const int j = ((threadIdx.y / np)*T_C_KQ::J + T_C_KQ::get_j(l)) / ncols2;

                    KQ_C[i00/(np*T_C_KQ::I)].x[l] += slope * __half2float(tile_mask[j*(nbatch_fa + 8) + i]);
                }
            }
        }

        // Calculate softmax for each KQ column using the current max. value.
        // The divisor is stored in KQ_rowsum and will be applied at the end.
        static_assert(nbatch_fa % (np*T_C_KQ::I) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::I) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::I + T_C_KQ::get_i(l) < k_VKQ_sup) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = l % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], KQ_C[k0/(np*T_C_KQ::I)].x[l] + FATTN_KQ_MAX_OFFSET);
                }
            }
        }

        // Values per KQ column are spread across 8 threads:
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = 16; offset >= 4; offset >>= 1) {
                KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor_sync(0xFFFFFFFFULL, KQ_max_new[col], offset, warp_size));
            }
        }

        static_assert(nbatch_fa % (np*T_C_KQ::I) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::I) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::I + T_C_KQ::get_i(l) < k_VKQ_sup) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = l % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_C[k0/(np*T_C_KQ::I)].x[l] = expf(KQ_C[k0/(np*T_C_KQ::I)].x[l] - KQ_max_new[KQ_idx]);
                    KQ_rowsum_add[KQ_idx] += KQ_C[k0/(np*T_C_KQ::I)].x[l];
                } else {
                    KQ_C[k0/(np*T_C_KQ::I)].x[l] = 0.0f;
                }
            }
        }
    } else { // not Turing mma or T_B_KQ::I > 8
        if (ncols2 > 1 || mask_h) {
#pragma unroll
            for (int i00 = 0; i00 < nbatch_fa; i00 += np*T_C_KQ::J) {
                const int i0 = i00 + (threadIdx.y % np)*T_C_KQ::J;

                // The mask is stored as 16 bit half values, loading them as 32 bit half2 values is preferred in terms of speed.
                // However, this is not possible for RDNA3 where 2 consecutive l indices are not consecutive in the mask memory layout.
#ifdef RDNA3
#pragma unroll
                for (int l = 0; l < T_C_KQ::ne; ++l) {
                    const int i = i0 + T_C_KQ::get_j(l);
                    const int j = ((threadIdx.y / np)*cols_per_warp + T_C_KQ::get_i(l)) / ncols2;

                    KQ_C[i00/(np*T_C_KQ::J)].x[l] += __half2float(tile_mask[j*(nbatch_fa + 8) + i]);
                }
#else
#pragma unroll
                for (int l0 = 0; l0 < T_C_KQ::ne; l0 += 2) {
                    const int i = (i0 + T_C_KQ::get_j(l0)) / 2;
                    const int j = ((threadIdx.y / np)*cols_per_warp + T_C_KQ::get_i(l0)) / ncols2;

                    const float2 tmp = __half22float2(((const half2 *)tile_mask)[j*(nbatch_fa/2 + 4) + i]);
                    KQ_C[i00/(np*T_C_KQ::J)].x[l0 + 0] += slope*tmp.x;
                    KQ_C[i00/(np*T_C_KQ::J)].x[l0 + 1] += slope*tmp.y;
                }
#endif // RDNA3
            }
        }

        // Calculate softmax for each KQ column using the current max. value.
        // The divisor is stored in KQ_rowsum and will be applied at the end.
        static_assert(nbatch_fa % (np*T_C_KQ::J) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::J + T_C_KQ::get_j(l) < k_VKQ_sup) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = (l/2) % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_max_new[KQ_idx] = fmaxf(KQ_max_new[KQ_idx], KQ_C[(k0/(np*T_C_KQ::J))].x[l] + FATTN_KQ_MAX_OFFSET);
                }
            }
        }

#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#if defined(TURING_MMA_AVAILABLE)
            // Values per KQ column are spread across 4 threads:
            constexpr int offset_first = 2;
            constexpr int offset_last  = 1;
#elif defined(AMD_MFMA_AVAILABLE)
            // MFMA: 4 threads per Q column (threadIdx.x % 16 == col, spaced by 16).
            constexpr int offset_first = 32;
            constexpr int offset_last  = 16;
#elif defined(AMD_WMMA_AVAILABLE)
            // Values per KQ column are spread across 2 threads:
            constexpr int offset_first = 16;
            constexpr int offset_last  = 16;
#else // Volta
            // Values per KQ column are spread across 2 threads:
            constexpr int offset_first = 2;
            constexpr int offset_last  = 2;
#endif // defined(TURING_MMA_AVAILABLE)
#pragma unroll
            for (int offset = offset_first; offset >= offset_last; offset >>= 1) {
                KQ_max_new[col] = fmaxf(KQ_max_new[col], __shfl_xor_sync(0xFFFFFFFFULL, KQ_max_new[col], offset, warp_size));
            }
        }

        static_assert(nbatch_fa % (np*T_C_KQ::J) == 0, "bad loop size");
#pragma unroll
        for (int k0 = 0; k0 < nbatch_fa; k0 += np*T_C_KQ::J) {
#pragma unroll
            for (int l = 0; l < T_C_KQ::ne; ++l) {
                if (!oob_check || k0 + (threadIdx.y % np)*T_C_KQ::J + T_C_KQ::get_j(l) < k_VKQ_sup) {
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    constexpr int KQ_idx = 0;
#else
                    // Turing + Volta:
                    const int KQ_idx = (l/2) % 2;
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    KQ_C[(k0/(np*T_C_KQ::J))].x[l] = expf(KQ_C[(k0/(np*T_C_KQ::J))].x[l] - KQ_max_new[KQ_idx]);
                    KQ_rowsum_add[KQ_idx] += KQ_C[(k0/(np*T_C_KQ::J))].x[l];
                } else {
                    KQ_C[(k0/(np*T_C_KQ::J))].x[l] = 0.0f;
                }
            }
        }
    }

    {
        float KQ_max_scale[cols_per_thread];
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            const float KQ_max_diff = KQ_max[col] - KQ_max_new[col];
            KQ_max_scale[col] = expf(KQ_max_diff);
            KQ_max[col] = KQ_max_new[col];

            *((uint32_t *) &KQ_max_scale[col]) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;

            // Scale previous KQ_rowsum to account for a potential increase in KQ_max:
            KQ_rowsum[col] = KQ_max_scale[col]*KQ_rowsum[col] + KQ_rowsum_add[col];
        }

#if defined(TURING_MMA_AVAILABLE)
        if constexpr (cols_per_warp == 8) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[cols_per_thread - 1]);
#pragma unroll
            for (int i = 0; i < DV/T_C_VKQ::I; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
#pragma unroll
            for (int col = 0; col < cols_per_thread; ++col) {
                const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
                for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                    for (int l0 = 0; l0 < T_C_VKQ::ne; l0 += 2) {
                        VKQ_C[i].x[l0 + col] *= KQ_max_scale_h2;
                    }
                }
            }
        }
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
        if constexpr (std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[0]);
#pragma unroll
            for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
            static_assert(std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>, "bad VKQ type");
#pragma unroll
            for (int i = 0; i < DV/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale[0];
                }
            }
        }
#else // Volta
        const half2 KQ_max_scale_h2 = make_half2(
            KQ_max_scale[(threadIdx.x / 2) % 2], KQ_max_scale[(threadIdx.x / 2) % 2]);
#pragma unroll
        for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale_h2;
            }
        }
#endif // defined(TURING_MMA_AVAILABLE)
    }

    // Convert KQ C tiles into B tiles for VKQ calculation:
    T_B_VKQ B[nbatch_fa/(np*2*T_B_VKQ::J)];
    static_assert(nbatch_fa % (np*2*T_B_VKQ::J) == 0, "bad loop size");
    if constexpr (cols_per_warp == 8) {
#pragma unroll
        for (int k = 0; k < nbatch_fa/(np*2*T_B_VKQ::J); ++k) {
            B[k] = get_transposed(get_half2(KQ_C[k]));
        }
    } else {
        for (int k = 0; k < nbatch_fa/(np*2*T_B_VKQ::J); ++k) {
            B[k] = get_half2(KQ_C[k]);
        }
    }

    if constexpr (nstages > 1) {
        static_assert(!V_is_K_view, "K data reuse not implemented multi-stage loading");
        // Preload K tile for next iteration:
        constexpr bool use_cp_async = true;
        cp_async_wait_all();
        __syncthreads();
        if (!last_iter) {
            if constexpr (sparse_packed) {
                int32_t * const slot_next = a5_ring + ((kb0 + 1) & 1)*nbatch_fa;
                flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, false, oob_check, true, true>
                    (mask_h, tile_mask, stride_mask, k_VKQ_sup, jt*ncols1, ne01, 0, slot_next);
                flash_attn_ext_f16_load_tile<stride_tile_K, nwarps, nbatch_fa, use_cp_async, oob_check, true, true>
                    (K_h2, tile_K, nbatch_K2, stride_K, k_VKQ_sup, 0, slot_next);
                if ((kb0 + 2)*nbatch_fa < ne11) {
                    flash_attn_ext_a5_idx_issue<nbatch_fa>(a5_ring + (kb0 & 1)*nbatch_fa, indices + (kb0 + 2)*nbatch_fa);
                }
            } else {
                const int next_k_VKQ_0 = (next_kb0 >= 0) ? (next_kb0 * nbatch_fa) : (k_VKQ_0 + nbatch_fa);
                if (ncols2 > 1 || mask_h) {
                    flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, use_cp_async, oob_check>
                        (mask_h + next_k_VKQ_0, tile_mask, stride_mask, k_VKQ_sup, jt*ncols1, ne01, 0, nullptr, next_row_active_mask);
                }
                flash_attn_ext_f16_load_tile<stride_tile_K, nwarps, nbatch_fa, use_cp_async, oob_check>
                    (K_h2 + int64_t(next_k_VKQ_0)*stride_K, tile_K, nbatch_K2, stride_K, k_VKQ_sup);
            }
        }
    }


    // Calculate VKQ tile, need to use logical rather than physical elements for i0 due to transposition of V:
#pragma unroll
    for (int i0_start = 0; i0_start < DV; i0_start += 2*nbatch_V2) {
        static_assert(DV % (2*nbatch_V2) == 0, "bad loop size");
        const int i0_stop = i0_start + 2*nbatch_V2;

        if constexpr (nstages <= 1) {
            // f16 V (both sides f16, or the f16 side of an asymmetric pair) uses the plain f16 tile
            // load — the turbo loaders below have no F16 case. V is stored in the original domain
            // (as is turbo V after decode), so no domain fix is needed.
            if constexpr (!is_turbo_v) {
                const int i0_diff = i0_stop - i0_start;
                if (!V_is_K_view || i0_stop > 2*nbatch_K2) {
                    constexpr bool use_cp_async = nstages == 1;
                    flash_attn_ext_f16_load_tile<stride_tile_V, nwarps, nbatch_fa, use_cp_async, oob_check, use_sparse>
                        (V_h2 + (use_sparse ? 0 : int64_t(k_VKQ_0)*stride_V) + i0_start/2, tile_V, i0_diff/2, stride_V, k_VKQ_sup, k_VKQ_0, indices);
                    if (use_cp_async) {
                        cp_async_wait_all();
                    }
                    __syncthreads();
                }
            } else if constexpr (type_V == GGML_TYPE_TURBO4_0) {
                const char * V_raw = (const char *)V_h2;
                constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
                if (turbo_stage) {
                    // landed with the K tile (cp_async_wait_all above covers both issues)
                    int V_pitch, V_off;
                    flash_attn_ext_turbo_stage_layout<ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>()>(
                        V_raw + int64_t(k_VKQ_0) * stride_V, stride_V, stage_rows, V_pitch, V_off);
                    flash_attn_ext_turbo4_load_tile<DV, stride_tile_V, nbatch_fa, nthreads_turbo, oob_check>(
                        raw_V + V_off, tile_V, V_pitch, k_VKQ_sup);
                } else {
                    flash_attn_ext_turbo4_load_tile<DV, stride_tile_V, nbatch_fa, nthreads_turbo, oob_check>(
                        V_raw + int64_t(k_VKQ_0) * stride_V, tile_V, stride_V, k_VKQ_sup);
                }
                __syncthreads();
            } else if constexpr (type_V == GGML_TYPE_TURBO8_0) {
                const char * V_raw = (const char *)V_h2;
                constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
                flash_attn_ext_turbo8_load_tile<DV, stride_tile_V, nbatch_fa, nthreads_turbo, oob_check>(
                    V_raw + int64_t(k_VKQ_0) * stride_V, tile_V, stride_V, k_VKQ_sup);
                __syncthreads();
            } else if constexpr (type_V == GGML_TYPE_Q8_0) {
                // conversion-free q8_0 V: raw cache bytes dequanted in-tile (no I2F)
                const char * V_raw = (const char *)V_h2;
                constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
                if (turbo_stage) {
                    int V_pitch, V_off;
                    flash_attn_ext_turbo_stage_layout<ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>()>(
                        V_raw + int64_t(k_VKQ_0) * stride_V, stride_V, stage_rows, V_pitch, V_off);
                    flash_attn_ext_q8_0_load_tile<stride_tile_V, nbatch_fa, nthreads_turbo, DV/2, oob_check>(
                        raw_V + V_off, tile_V, V_pitch, k_VKQ_sup);
                } else {
                    flash_attn_ext_q8_0_load_tile<stride_tile_V, nbatch_fa, nthreads_turbo, DV/2, oob_check>(
                        V_raw + int64_t(k_VKQ_0) * stride_V, tile_V, stride_V, k_VKQ_sup);
                }
                __syncthreads();
            } else {
                static_assert(type_V == GGML_TYPE_TURBO4_0 || type_V == GGML_TYPE_TURBO8_0 || type_V == GGML_TYPE_Q8_0 ||
                    type_V == GGML_TYPE_TURBO3_0 || type_V == GGML_TYPE_TURBO2_0 ||
                    type_V == GGML_TYPE_TURBO3_TCQ || type_V == GGML_TYPE_TURBO2_TCQ || type_V == GGML_TYPE_TURBO1_TCQ,
                    "only q8_0, turbo1-4 and TCQ V supported on the MMA turbo path");
                const char * V_raw = (const char *)V_h2;
                constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
                const char * V_base = V_raw + int64_t(k_VKQ_0) * stride_V;
                int V_pitch = stride_V;
                if constexpr (turbo_stage_c) {
                    if (turbo_stage) {
                        int V_off;
                        flash_attn_ext_turbo_stage_layout<ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>()>(
                            V_base, stride_V, stage_rows, V_pitch, V_off);
                        V_base = raw_V + V_off;
                    }
                }
                flash_attn_ext_turbo_load_tile<type_V, DV, stride_tile_V, nbatch_fa, nthreads_turbo, oob_check, true, ncols1, ncols2>(
                    V_base, tile_V, smem_cb_v, V_pitch, k_VKQ_sup);
                __syncthreads();
            }
            if constexpr (turbo_stage_c) {
                if (turbo_stage && !last_iter) {
                    // raw_V is consumed; stage the next tile's packed V while this tile computes
                    constexpr int nthreads_turbo = nwarps * ggml_cuda_get_physical_warp_size();
                    flash_attn_ext_turbo_stage_issue<nthreads_turbo, ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>()>(
                        ggml_cuda_cvta_generic_to_shared(raw_V),
                        (const char *) V_h2 + int64_t(k_VKQ_0 + nbatch_fa) * stride_V, stride_V,
                        min(nbatch_fa, ne11 - (k_VKQ_0 + nbatch_fa)));
                }
            }
        }
        const int tile_V_offset_i = !V_is_K_view || i0_stop > 2*nbatch_K2 ? 0 : i0_start/2;

#if defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
#pragma unroll
        for (int i_VKQ_0 = i0_start; i_VKQ_0 < i0_stop; i_VKQ_0 += T_A_VKQ::I) {
            static_assert((nbatch_fa/2) % (np*T_A_VKQ::J) == 0, "bad loop size");
#pragma unroll
            for (int k00 = 0; k00 < nbatch_fa/2; k00 += np*T_A_VKQ::J) {
                const int k0 = k00 + (threadIdx.y % np)*T_A_VKQ::J;

                T_A_VKQ A; // Transposed in SRAM but not in registers, gets transposed on load.
                load_ldmatrix_trans_swizzled<stride_tile_V>(A, tile_V, tile_V_offset_i + 2*k0*stride_tile_V + (i_VKQ_0 - i0_start)/2);
                if constexpr (T_B_KQ::I == 8) {
                    mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], A, B[k00/(np*T_A_VKQ::J)]);
                } else {
                    // Wide version of VKQ_C is column-major.
#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                    // AMD matrix C is column-major.
                    mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], A, B[k00/(np*T_A_VKQ::J)]);
#else
                    // swap A and B for CUDA.
                    mma(VKQ_C[i_VKQ_0/T_A_VKQ::I], B[k00/(np*T_A_VKQ::J)], A);
#endif // defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
                }
            }
        }
#else // Volta
        constexpr int i0_stride = 2*T_C_VKQ::J;
#pragma unroll
        for (int i_VKQ_0 = i0_start; i_VKQ_0 < i0_stop; i_VKQ_0 += i0_stride) {
            static_assert(nbatch_fa % (np*T_A_VKQ::I) == 0, "bad loop size");
            static_assert(2*T_B_VKQ::J == T_A_VKQ::I, "bad tile sizes");
#pragma unroll
            for (int k00 = 0; k00 < nbatch_fa; k00 += np*T_A_VKQ::I) {
                const int k0 = k00 + (threadIdx.y % np)*T_A_VKQ::I;

                T_A_VKQ A; // Transposed in both SRAM and registers, load normally.
                load_ldmatrix_swizzled<stride_tile_V>(A, tile_V, tile_V_offset_i + k0*stride_tile_V + (i_VKQ_0 - i0_start)/2);
                mma(VKQ_C[i_VKQ_0/i0_stride], B[k00/(np*T_A_VKQ::I)], A);
            }
        }
#endif // defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)

        if constexpr (nstages <= 1) {
            __syncthreads(); // Only needed if tile_K == tile_V.
        }
    }
#else
    GGML_UNUSED_VARS(Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup,
        scale, slope, logit_softcap, ne01, ne02,
        stride_K, stride_V, stride_mask,
        tile_Q, tile_K, tile_V, tile_mask,
        Q_B, VKQ_C, KQ_max, KQ_rowsum, kb0);
    NO_DEVICE_CODE;
#endif // defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
}

#if defined(TURING_MMA_AVAILABLE)
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
// If there are only 8 columns, use thinner B tiles to avoid wasting compute:
template<int DKQ> struct mma_tile_sizes<DKQ, 8> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
// For very large head sizes, use thinner B tiles to reduce register pressure:
template<> struct mma_tile_sizes<256, 16> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
template<> struct mma_tile_sizes<512, 16> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
template<> struct mma_tile_sizes<512, 32> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile< 8,  8, half2>; // column-major
    using T_C_KQ  = tile<16,  8, float>; // row-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile< 8,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  4, half2>; // row-major
};
#elif defined(AMD_WMMA_AVAILABLE)
#ifdef RDNA3
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<32,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
};
template<int ncols> struct mma_tile_sizes<80, ncols> {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
};
template<int ncols> struct mma_tile_sizes<112, ncols> {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // column-major
    using T_C_VKQ = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;          // column-major
};
#else
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR>;           // row-major
    using T_B_KQ  = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR>;           // column-major
    using T_C_KQ  = tile<16, 16, float, DATA_LAYOUT_I_MAJOR>;           // column-major
    using T_A_VKQ = tile<32,  8, half2, DATA_LAYOUT_I_MAJOR>;           // row-major
    using T_B_VKQ = tile<16,  8, half2, DATA_LAYOUT_I_MAJOR>;           // column-major
    using T_C_VKQ = tile<16, 16, half2, DATA_LAYOUT_I_MAJOR_SCRAMBLED>; // column-major
};
template<int ncols> struct mma_tile_sizes<80, ncols> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
template<int ncols> struct mma_tile_sizes<112, ncols> {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16,  8, half2>; // column-major
};
#endif // RDNA3
#elif defined(AMD_MFMA_AVAILABLE)
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile<16,  8, half2>; // row-major
    using T_B_KQ  = tile<16,  8, half2>; // column-major
    using T_C_KQ  = tile<16, 16, float>; // column-major
    using T_A_VKQ = tile<16,  8, half2>; // row-major
    using T_B_VKQ = tile<16,  8, half2>; // column-major
    using T_C_VKQ = tile<16, 16, float>; // column-major
};
#else // Volta
template<int DKQ, int ncols> struct mma_tile_sizes {
    using T_A_KQ  = tile< 8,  4, half2, DATA_LAYOUT_I_MAJOR_MIRRORED>; // row-major
    using T_B_KQ  = tile<32,  4, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_C_KQ  = tile<32,  8, float, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_A_VKQ = tile< 8,  4, half2, DATA_LAYOUT_J_MAJOR_MIRRORED>; // column-major
    using T_B_VKQ = tile<32,  4, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
    using T_C_VKQ = tile<32,  4, half2, DATA_LAYOUT_I_MAJOR>;          // column-major
};
#endif // defined(TURING_MMA_AVAILABLE)

// A block can process three fixup specializations. Allocate its tables
// once, not once per specialization.
static __device__ __forceinline__ float * tcq_rank_tile_tables() {
    __shared__ float labels[2 * 4096];
    return labels;
}

template<int DKQ, int DV, int ncols1, int ncols2, int nwarps, bool use_logit_softcap, bool V_is_K_view, bool needs_fixup, bool is_fixup, bool sparse_mask,
    ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, bool use_sparse = false, bool stage_rank = false>
static __device__ __forceinline__ void flash_attn_ext_f16_process_tile(
        const float2 * const __restrict__ Q_f2,
        const half2  * const __restrict__ K_h2,
        const half2  * const __restrict__ V_h2,
        const half   * const __restrict__ mask_h,
        const int32_t * const __restrict__ indices,
        const float  * const __restrict__ sinks_f,
        float2       * const __restrict__ dstk,
        float2       * const __restrict__ dstk_fixup,
        const float scale,
        const float slope,
        const float logit_softcap,
        const uint3 ne01,
        const int ne02,
        const int gqa_ratio,
        const int ne11,
        const int stride_Q1,
        const int stride_Q2,
        const int stride_K,
        const int stride_V,
        const int stride_mask,
        const int jt,
        const int zt_gqa,
        const int kb0_start,
        const int kb0_stop,
        const uint32_t * const __restrict__ tile_bmp = nullptr,
        const int tile_bmp_stride = 0) {
#if defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    //In this kernel Q, K, V are matrices while i, j, k are matrix indices.

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ncols = ncols1 * ncols2;
    using     T_A_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_A_KQ;
    using     T_B_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_B_KQ;
    using     T_C_KQ    = typename mma_tile_sizes<DKQ, ncols>::T_C_KQ;
    using     T_A_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_A_VKQ;
    using     T_B_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_B_VKQ;
    using     T_C_VKQ   = typename mma_tile_sizes<DKQ, ncols>::T_C_VKQ;

    constexpr int  cols_per_warp   = T_B_KQ::I;
    constexpr int  cols_per_thread = get_cols_per_thread();
    constexpr int  np              = cols_per_warp > ncols ? nwarps : nwarps * cols_per_warp/ncols; // Number of parallel CUDA warps per Q column.
    constexpr int  nbatch_fa       = ggml_cuda_fattn_mma_get_nbatch_fa_typed(DKQ, DV, ncols, type_K, type_V);
    constexpr int  nbatch_K2       = ggml_cuda_fattn_mma_get_nbatch_K2     (DKQ, DV, ncols);
    constexpr int  nbatch_V2       = ggml_cuda_fattn_mma_get_nbatch_V2     (DKQ, DV, ncols);
    constexpr int  nbatch_combine  = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ, DV, ncols);
    constexpr bool Q_in_reg        = ggml_cuda_fattn_mma_get_Q_in_reg      (DKQ, DV, ncols);
    constexpr bool is_turbo_kv     = (type_K != GGML_TYPE_F16 || type_V != GGML_TYPE_F16);
    constexpr bool sparse_packed   = use_sparse && sparse_mask;
    constexpr int  nstages         = is_turbo_kv ? 0 : ggml_cuda_fattn_mma_get_nstages(DKQ, DV, ncols1, ncols2, use_sparse, sparse_packed);

    if (cols_per_warp > ncols) {
        NO_DEVICE_CODE;
        return;
    }

    static_assert(nwarps * (cols_per_warp/ncols2) % ncols1 == 0, "bad nwarps");

    constexpr int stride_tile_Q = DKQ/2     + 4;
    constexpr bool swz = !is_turbo_kv && ggml_cuda_fattn_mma_get_swizzled(DKQ, DV, ncols);
    constexpr int stride_tile_K = swz ? nbatch_K2 : nbatch_K2 + 4;
    constexpr int stride_tile_V = V_is_K_view ? stride_tile_K : (swz ? nbatch_V2 : nbatch_V2 + 4);
    constexpr int stride_tile_KV_max = stride_tile_K > stride_tile_V ? stride_tile_K : stride_tile_V;

    extern __shared__ half2 tile_Q[];
    __shared__ int32_t a5_ring[sparse_packed ? 2*nbatch_fa : 1];
    half2 * tile_K    = Q_in_reg              ? tile_Q                             : tile_Q + ncols     * stride_tile_Q;
    half2 * tile_V    =           nstages > 1 ? tile_K + nbatch_fa * stride_tile_K : tile_K;
    half  * tile_mask = (half *) (nstages > 1 ? tile_V + nbatch_fa * stride_tile_V : tile_V + nbatch_fa * stride_tile_KV_max);

    // raw compressed-tile staging buffers after the Q/KV/mask region; the offset expression
    // must match the launcher (ggml_cuda_flash_attn_ext_mma_turbo_case, fattn-mma-turbo.cuh).
    // Purely compile-time per instance: the launcher's once-per-instance shared-memory
    // attribute raise requires a constant shmem size per instance.
    constexpr bool turbo_stage = ggml_cuda_fattn_turbo_stage<DKQ, DV, ncols1, ncols2, type_K, type_V>();
    constexpr int  stage_off   = ggml_cuda_fattn_align16((int) (
        (Q_in_reg ? (nbatch_fa * stride_tile_KV_max + ncols1 * (nbatch_fa/2 + 4) > ncols * stride_tile_Q ?
                     nbatch_fa * stride_tile_KV_max + ncols1 * (nbatch_fa/2 + 4) : ncols * stride_tile_Q)
                  : ncols * stride_tile_Q + nbatch_fa * stride_tile_KV_max + ncols1 * (nbatch_fa/2 + 4)) * sizeof(half2)));
    char * raw_K = turbo_stage ? (char *) tile_Q + stage_off : nullptr;
    char * raw_V = turbo_stage ? raw_K + nbatch_fa * ggml_cuda_fattn_turbo_stage_k_pitch<DKQ, type_K>() : nullptr;
    static_assert(!turbo_stage || (nbatch_fa * ggml_cuda_fattn_turbo_stage_k_pitch<DKQ, type_K>()) % 16 == 0,
                  "raw_V must stay 16-byte aligned");
    if constexpr (turbo_stage) {
        // Zero the staging region once: a tail tile whose valid-row bound is below nbatch_fa
        // leaves the trailing staged rows at their previous contents, and the FIRST tile's
        // trailing rows would be uninitialized shmem - arbitrary bits can decode to NaN norms
        // and poison the softmax (mask -inf does not kill NaN). Zero blocks decode to zero.
        constexpr int stage_total = nbatch_fa * (ggml_cuda_fattn_turbo_stage_k_pitch<DKQ, type_K>() +
                                                 ggml_cuda_fattn_turbo_stage_v_pitch<DV, type_V>());
        const int tid_z = threadIdx.y * warp_size + threadIdx.x;
        for (int i = tid_z*4; i < stage_total; i += nwarps * warp_size * 4) {
            *reinterpret_cast<int *>(raw_K + i) = 0;
        }
        __syncthreads();
    }

    // The small TCQ1 books are always staged.
    constexpr bool stage_k = type_K == GGML_TYPE_TURBO1_TCQ;
    constexpr bool stage_v = type_V == GGML_TYPE_TURBO1_TCQ;
    __shared__ float small_k[stage_k ? 256 : 1];
    __shared__ float small_v[stage_v ? 256 : 1];
    if constexpr (stage_k || stage_v) {
        for (int i = threadIdx.y * warp_size + threadIdx.x; i < 256; i += nwarps * warp_size) {
            if constexpr (stage_k) small_k[i] = d_turbo1_tcq_codebook[i];
            if constexpr (stage_v) small_v[i] = d_turbo1_tcq_codebook_v[i];
        }
        __syncthreads();
    }
    const float * smem_cb   = stage_k ? small_k : d_tcq_rank_k;
    const float * smem_cb_v = stage_v ? small_v : d_tcq_rank_v;
    if constexpr (stage_rank) {
        float * labels = tcq_rank_tile_tables();
        for (int i = threadIdx.y * warp_size + threadIdx.x; i < 4096; i += nwarps * warp_size) {
            labels[i]        = d_tcq_rank_k[i];
            labels[i + 4096] = d_tcq_rank_v[i];
        }
        __syncthreads();
        smem_cb   = labels;
        smem_cb_v = labels + 4096;
    }

    T_B_KQ    Q_B[(Q_in_reg ? DKQ/(2*T_B_KQ::J) : 1)];
#if defined(TURING_MMA_AVAILABLE)
    T_C_VKQ VKQ_C[cols_per_warp == 8 ? DV/T_C_VKQ::I : DV/(2*T_C_VKQ::J)];
#elif defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)
    T_C_VKQ VKQ_C[DV % 32 != 0       ? DV/T_C_VKQ::J : DV/(2*T_C_VKQ::J)];
#elif defined(AMD_MFMA_AVAILABLE)
    T_C_VKQ VKQ_C[                                     DV/T_C_VKQ::J];
#elif defined(AMD_WMMA_AVAILABLE)
    T_C_VKQ VKQ_C[                                     DV/(2*T_C_VKQ::J)];
#else // Volta
    T_C_VKQ VKQ_C[                                     DV/(2*T_C_VKQ::J)];
#endif // defined(TURING_MMA_AVAILABLE)

    float KQ_rowsum[cols_per_thread] = {0.0f};
    float KQ_max[cols_per_thread];
#pragma unroll
    for (int col = 0; col < cols_per_thread; ++col) {
        KQ_max[col] = -FLT_MAX/2.0f;
    }

    // Load Q data into tile_Q, either temporarily or permanently.
    // Q in registers is faster, but register pressure is the biggest bottleneck.
    // The loading is done with decreasing granularity for D for better memory bandwidth.
    const half2 scale_h2 = make_half2(scale, scale);
#pragma unroll
    for (int stride_k : {warp_size, warp_size/2, warp_size/4, warp_size/8}) {
        const int k0_start  = stride_k == warp_size ? 0 : DKQ/2 - (DKQ/2) % (2*stride_k);
        const int k0_stop   =                             DKQ/2 - (DKQ/2) % (1*stride_k);
        const int stride_jc = warp_size / stride_k;

        if (k0_start == k0_stop) {
            continue;
        }

#pragma unroll
        for (int jc0 = 0; jc0 < ncols; jc0 += nwarps*stride_jc) {
            const int jc = jc0 + threadIdx.y*stride_jc + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

            if (jc0 + nwarps*stride_jc > ncols && jc >= ncols) {
                break;
            }

            const int j = jc / ncols2;
            const int c = jc % ncols2;

            if ((ncols1 == 1 || jt*ncols1 + j < int(ne01.z)) && (ncols2 == 1 || zt_gqa*ncols2 + c < gqa_ratio)) {
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    const float2 tmp = Q_f2[(jt*ncols1 + j)*stride_Q1 + c*stride_Q2 + k];
                    tile_Q[jc*stride_tile_Q + k] = scale_h2 * make_half2(tmp.x, tmp.y);
                }
            } else {
#pragma unroll
                for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                    const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                    tile_Q[jc*stride_tile_Q + k] = make_half2(0.0f, 0.0f);
                }
            }
        }
    }

    __syncthreads();

    if (Q_in_reg) {
        const int j0 = (threadIdx.y / np) * cols_per_warp;

#pragma unroll
        for (int k0 = 0; k0 < DKQ/2; k0 += T_B_KQ::J) {
            load_ldmatrix(Q_B[k0/T_B_KQ::J], tile_Q + j0*stride_tile_Q + k0, stride_tile_Q);
        }
    }

    __syncthreads();

    int kb0 = kb0_start;

#if defined(GGML_USE_HIP)
    constexpr bool use_sparse_bitmap = false;
#else
    constexpr bool use_sparse_bitmap = !(ncols2 == 1 || use_sparse) && sparse_mask &&
                                       ((V_is_K_view && DKQ == 512) || (!V_is_K_view && DKQ == 256 && DV == 256)) &&
                                       ncols1 == 8 && ncols2 == 8 && nbatch_fa == 32 && warp_size == 32 &&
                                       (ncols1 % nwarps == 0);
#endif

    // Preload mask and K data for first iteration when using cp_async with multiple stages:
    // (For use_sparse_bitmap, the first ACTIVE tile is preloaded inside the sparse loop below.)
    if constexpr (nstages > 1 && !use_sparse_bitmap) {
        static_assert(nbatch_K2 == DKQ/2, "batching not implemented for multi-stage pipeline");
        constexpr bool use_cp_async = true;
        constexpr bool oob_check    = false;
        constexpr int  k_VKQ_sup    = nbatch_fa;
        if constexpr (sparse_packed) {
            static_assert(nbatch_fa <= 32, "one warp stages a tile's entries");
            if (threadIdx.y == 0 && threadIdx.x < nbatch_fa) {
                a5_ring[(kb0 & 1)*nbatch_fa + threadIdx.x] = indices[kb0*nbatch_fa + threadIdx.x];
            }
            if ((kb0 + 1)*nbatch_fa < ne11) {
                flash_attn_ext_a5_idx_issue<nbatch_fa>(a5_ring + ((kb0 + 1) & 1)*nbatch_fa, indices + (kb0 + 1)*nbatch_fa);
            }
            __syncthreads();
            flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, false, oob_check, true, true>
                (mask_h, tile_mask, stride_mask, k_VKQ_sup, jt*ncols1, ne01, 0, a5_ring + (kb0 & 1)*nbatch_fa);
            flash_attn_ext_f16_load_tile<stride_tile_K, nwarps, nbatch_fa, use_cp_async, oob_check, true, true>
                (K_h2, tile_K, nbatch_K2, stride_K, k_VKQ_sup, 0, a5_ring + (kb0 & 1)*nbatch_fa);
        } else {
            if (ncols2 > 1 || mask_h) {
                flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, use_cp_async, oob_check>
                    (mask_h + kb0*nbatch_fa, tile_mask, stride_mask, k_VKQ_sup, jt*ncols1, ne01);
            }
            flash_attn_ext_f16_load_tile<stride_tile_K, nwarps, nbatch_fa, use_cp_async, oob_check>
                (K_h2 + int64_t(kb0)*nbatch_fa*stride_K, tile_K, nbatch_K2, stride_K, k_VKQ_sup);
        }
    }

    // stage the first tile's packed K/V rows (consumed by the first iter's load site)
    if constexpr (turbo_stage) {
        constexpr int nthreads_turbo = nwarps * warp_size;
        const int rows0 = min(nbatch_fa, ne11 - kb0_start*nbatch_fa);
        flash_attn_ext_turbo_stage_issue<nthreads_turbo, ggml_cuda_fattn_turbo_stage_k_row<DKQ, type_K>()>(
            ggml_cuda_cvta_generic_to_shared(raw_K), (const char *) K_h2 + int64_t(kb0_start)*nbatch_fa*stride_K, stride_K, rows0);
        flash_attn_ext_turbo_stage_issue<nthreads_turbo, ggml_cuda_fattn_turbo_stage_v_row<DV, type_V>()>(
            ggml_cuda_cvta_generic_to_shared(raw_V), (const char *) V_h2 + int64_t(kb0_start)*nbatch_fa*stride_V, stride_V, rows0);
    }

    // kb0_start is always < kb0_stop so the last iter can be executed unconditionally.
    if constexpr (ncols2 == 1 || use_sparse) {
        constexpr bool oob_check = !sparse_packed;
        for (; kb0 < kb0_stop-1; ++kb0) {
            constexpr bool last_iter = false;
            constexpr int  k_VKQ_sup = nbatch_fa;
            flash_attn_ext_f16_iter
                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, last_iter, oob_check,
                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, use_sparse, sparse_packed>
                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, smem_cb, smem_cb_v, Q_B, VKQ_C,
                 KQ_max, KQ_rowsum, jt, kb0, k_VKQ_sup, ne11, nullptr, nullptr, a5_ring);
        }
        constexpr bool last_iter = true;
        const     int  k_VKQ_sup = sparse_packed ? nbatch_fa : ne11 - kb0*nbatch_fa;
        flash_attn_ext_f16_iter
            <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, last_iter, oob_check,
              T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, use_sparse, sparse_packed>
            (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
             ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, smem_cb, smem_cb_v, Q_B, VKQ_C,
             KQ_max, KQ_rowsum, jt, kb0, k_VKQ_sup, ne11, nullptr, nullptr, a5_ring);
    } else {
        constexpr bool oob_check = false;
        if constexpr (use_sparse_bitmap) {
            // Scan 32 KV tiles at a time. Each warp covers ncols1/nwarps query rows and each lane
            // covers one KV row, producing a 32-bit occupied-tile bitmap.
            // Wave 42: When nstages > 1 (e.g. DKQ=DV=256, ncols=64 on Ampere+/Blackwell),
            // double-buffer V loads with QK MMA and next-active-tile K+mask loads with PV MMA!
            constexpr int rows_per_warp = ncols1 / nwarps;
            const int i = threadIdx.x;
            int  j_vram[rows_per_warp];
            bool j_valid[rows_per_warp];
#pragma unroll
            for (int r = 0; r < rows_per_warp; ++r) {
                const int j = threadIdx.y + r * nwarps;
                j_valid[r] = (jt * ncols1 + j < int(ne01.z));
                j_vram[r]  = fastmodulo(jt * ncols1 + j, ne01);
            }

            if constexpr (nstages > 1) {
                __shared__ uint32_t s_sparse_vote[2 * nwarps];
                int chunk_parity = 0;
                int chunk_base   = kb0;
                uint32_t active_tiles = 0u;
                uint32_t my_row_word  = 0xFFFFFFFFU;
                bool use_bmp_chunk    = false;

                auto fetch_next_active = [&](int & out_tile, uint32_t & out_row_mask) -> bool {
                    while (active_tiles == 0u) {
                        if (kb0 >= kb0_stop) {
                            return false;
                        }
                        chunk_base    = kb0;
                        use_bmp_chunk = (tile_bmp != nullptr);
                        const int chunk_stop = use_bmp_chunk
                            ? min((kb0 | 31) + 1, kb0_stop)
                            : min(kb0 + 32, kb0_stop);
                        if (use_bmp_chunk) {
                            const int word_idx = kb0 >> 5;
                            const int bit_off  = kb0 & 31;
                            my_row_word = 0u;
                            if (threadIdx.x < ncols1) {
                                const int j = threadIdx.x;
                                if (jt * ncols1 + j < int(ne01.z)) {
                                    const int jv = fastmodulo(jt * ncols1 + j, ne01);
                                    my_row_word = tile_bmp[int64_t(jv) * tile_bmp_stride + word_idx] >> bit_off;
                                }
                            }
                            uint32_t rw = my_row_word;
                            rw |= __shfl_xor_sync(0xFFFFFFFFU, rw, 4);
                            rw |= __shfl_xor_sync(0xFFFFFFFFU, rw, 2);
                            rw |= __shfl_xor_sync(0xFFFFFFFFU, rw, 1);
                            active_tiles = __shfl_sync(0xFFFFFFFFU, rw, 0);
                            const int valid_bits = chunk_stop - kb0;
                            if (valid_bits < 32) {
                                active_tiles &= (1U << valid_bits) - 1U;
                            }
                        } else if (mask_h) {
                            active_tiles = 0u;
                            my_row_word  = 0xFFFFFFFFU;
#pragma unroll
                            for (int r = 0; r < rows_per_warp; ++r) {
                                if (j_valid[r]) {
                                    const half * mask_row = mask_h + int64_t(j_vram[r]) * stride_mask;
                                    for (int tile = kb0; tile < chunk_stop; ++tile) {
                                        const uint16_t bits = __half_as_ushort(mask_row[tile * nbatch_fa + i]);
                                        active_tiles |= uint32_t((bits & 0x7FFFU) != 0x7C00U) << (tile - kb0);
                                    }
                                }
                            }
#pragma unroll
                            for (int offset = warp_size/2; offset > 0; offset >>= 1) {
                                active_tiles |= __shfl_xor_sync(0xFFFFFFFFULL, active_tiles, offset, warp_size);
                            }
                            uint32_t * vote_u32 = s_sparse_vote + chunk_parity * nwarps;
                            if (threadIdx.x == 0) {
                                vote_u32[threadIdx.y] = active_tiles;
                            }
                            __syncthreads();
                            if (threadIdx.y == 0 && threadIdx.x == 0) {
                                uint32_t combined = vote_u32[0];
#pragma unroll
                                for (int warp = 1; warp < nwarps; ++warp) {
                                    combined |= vote_u32[warp];
                                }
                                vote_u32[0] = combined;
                            }
                            __syncthreads();
                            active_tiles = vote_u32[0];
                            chunk_parity ^= 1;
                        } else {
                            my_row_word  = 0xFFFFFFFFU;
                            active_tiles = chunk_stop - kb0 == 32 ? 0xFFFFFFFFU : (1U << (chunk_stop - kb0)) - 1U;
                        }
                        kb0 = chunk_stop;
                    }
                    const int bit = __ffs(active_tiles) - 1;
                    active_tiles &= active_tiles - 1;
                    out_tile      = chunk_base + bit;
                    out_row_mask  = use_bmp_chunk
                        ? __ballot_sync(0xFFFFFFFFU, threadIdx.x < ncols1 && (((my_row_word >> bit) & 1u) != 0))
                        : 0xFFFFFFFFU;
                    return true;
                };

                int cur_tile = -1;
                uint32_t cur_row_mask = 0xFFFFFFFFU;
                if (fetch_next_active(cur_tile, cur_row_mask)) {
                    static_assert(nbatch_K2 == DKQ/2, "batching not implemented for multi-stage pipeline");
                    constexpr bool use_cp_async = true;
                    constexpr int  k_VKQ_sup    = nbatch_fa;
                    if (ncols2 > 1 || mask_h) {
                        flash_attn_ext_f16_load_mask<ncols1, nwarps, nbatch_fa, use_cp_async, oob_check>
                            (mask_h + cur_tile * nbatch_fa, tile_mask, stride_mask, k_VKQ_sup, jt*ncols1, ne01, 0, nullptr, cur_row_mask);
                    }
                    flash_attn_ext_f16_load_tile<stride_tile_K, nwarps, nbatch_fa, use_cp_async, oob_check>
                        (K_h2 + int64_t(cur_tile) * nbatch_fa * stride_K, tile_K, nbatch_K2, stride_K, k_VKQ_sup);

                    for (;;) {
                        int next_tile = -1;
                        uint32_t next_row_mask = 0xFFFFFFFFU;
                        const bool has_next = fetch_next_active(next_tile, next_row_mask);
                        if (has_next) {
                            constexpr bool last_iter = false;
                            flash_attn_ext_f16_iter
                                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, last_iter, oob_check,
                                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, use_sparse, false, sparse_mask>
                                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, smem_cb, smem_cb_v, Q_B, VKQ_C,
                                 KQ_max, KQ_rowsum, jt, cur_tile, k_VKQ_sup, ne11, raw_K, raw_V, nullptr, cur_row_mask, next_tile, next_row_mask);
                            cur_tile     = next_tile;
                            cur_row_mask = next_row_mask;
                        } else {
                            constexpr bool last_iter = true;
                            flash_attn_ext_f16_iter
                                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, last_iter, oob_check,
                                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, use_sparse, false, sparse_mask>
                                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, smem_cb, smem_cb_v, Q_B, VKQ_C,
                                 KQ_max, KQ_rowsum, jt, cur_tile, k_VKQ_sup, ne11, raw_K, raw_V, nullptr, cur_row_mask, -1, 0xFFFFFFFFU);
                            break;
                        }
                    }
                    __syncthreads();
                }
            } else {
                int chunk_parity = 0;
                while (kb0 < kb0_stop) {
                    const bool use_bmp_chunk = (tile_bmp != nullptr);
                    // Align bitmap chunks to 32-tile word boundaries so arbitrary Stream-K kb0_start
                    // reads only a single uint32_t word per row without ever falling back to mask_h.
                    const int chunk_stop = use_bmp_chunk
                        ? min((kb0 | 31) + 1, kb0_stop)
                        : min(kb0 + 32, kb0_stop);
                    uint32_t active_tiles = 0;
                    uint32_t my_row_word  = 0xFFFFFFFFU;
                    if (use_bmp_chunk) {
                        const int word_idx = kb0 >> 5;
                        const int bit_off  = kb0 & 31;
                        my_row_word = 0u;
                        if (threadIdx.x < ncols1) {
                            const int j = threadIdx.x;
                            if (jt * ncols1 + j < int(ne01.z)) {
                                const int jv = fastmodulo(jt * ncols1 + j, ne01);
                                my_row_word = tile_bmp[int64_t(jv) * tile_bmp_stride + word_idx] >> bit_off;
                            }
                        }
                        uint32_t rw = my_row_word;
                        rw |= __shfl_xor_sync(0xFFFFFFFFU, rw, 4);
                        rw |= __shfl_xor_sync(0xFFFFFFFFU, rw, 2);
                        rw |= __shfl_xor_sync(0xFFFFFFFFU, rw, 1);
                        active_tiles = __shfl_sync(0xFFFFFFFFU, rw, 0);
                        const int valid_bits = chunk_stop - kb0;
                        if (valid_bits < 32) {
                            active_tiles &= (1U << valid_bits) - 1U;
                        }
                    } else if (mask_h) {
#pragma unroll
                        for (int r = 0; r < rows_per_warp; ++r) {
                            if (j_valid[r]) {
                                const half * mask_row = mask_h + int64_t(j_vram[r]) * stride_mask;
                                for (int tile = kb0; tile < chunk_stop; ++tile) {
                                    const uint16_t bits = __half_as_ushort(mask_row[tile * nbatch_fa + i]);
                                    active_tiles |= uint32_t((bits & 0x7FFFU) != 0x7C00U) << (tile - kb0);
                                }
                            }
                        }
#pragma unroll
                        for (int offset = warp_size/2; offset > 0; offset >>= 1) {
                            active_tiles |= __shfl_xor_sync(0xFFFFFFFFULL, active_tiles, offset, warp_size);
                        }
                        uint32_t * tile_mask_u32 = ((uint32_t *) tile_mask) + chunk_parity * nwarps;
                        if (threadIdx.x == 0) {
                            tile_mask_u32[threadIdx.y] = active_tiles;
                        }
                        __syncthreads();
                        if (threadIdx.y == 0 && threadIdx.x == 0) {
                            uint32_t combined = tile_mask_u32[0];
#pragma unroll
                            for (int warp = 1; warp < nwarps; ++warp) {
                                combined |= tile_mask_u32[warp];
                            }
                            tile_mask_u32[0] = combined;
                        }
                        __syncthreads();
                        active_tiles = tile_mask_u32[0];
                        chunk_parity ^= 1;
                    } else {
                        active_tiles = chunk_stop - kb0 == 32 ? 0xFFFFFFFFU : (1U << (chunk_stop - kb0)) - 1U;
                    }

                    while (active_tiles) {
                        const int bit  = __ffs(active_tiles) - 1;
                        active_tiles  &= active_tiles - 1;
                        const int tile = kb0 + bit;
                        const uint32_t row_active_mask = use_bmp_chunk
                            ? __ballot_sync(0xFFFFFFFFU, threadIdx.x < ncols1 && (((my_row_word >> bit) & 1u) != 0))
                            : 0xFFFFFFFFU;
                        constexpr int k_VKQ_sup = nbatch_fa;
                        if (tile + 1 == kb0_stop) {
                            constexpr bool last_iter = true;
                            flash_attn_ext_f16_iter
                                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, last_iter, oob_check,
                                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, use_sparse, false, sparse_mask>
                                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, smem_cb, smem_cb_v, Q_B, VKQ_C,
                                 KQ_max, KQ_rowsum, jt, tile, k_VKQ_sup, ne11, raw_K, raw_V, nullptr, row_active_mask);
                        } else {
                            constexpr bool last_iter = false;
                            flash_attn_ext_f16_iter
                                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, last_iter, oob_check,
                                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, use_sparse, false, sparse_mask>
                                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, smem_cb, smem_cb_v, Q_B, VKQ_C,
                                 KQ_max, KQ_rowsum, jt, tile, k_VKQ_sup, ne11, raw_K, raw_V, nullptr, row_active_mask);
                        }
                    }
                    kb0 = chunk_stop;
                }
                __syncthreads();
            }
        } else {
            for (; kb0 < kb0_stop-1; ++kb0) {
                constexpr bool last_iter = false;
                constexpr int  k_VKQ_sup = nbatch_fa;
                flash_attn_ext_f16_iter
                    <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, last_iter, oob_check,
                     T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, use_sparse>
                    (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                     ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, smem_cb, smem_cb_v, Q_B, VKQ_C,
                     KQ_max, KQ_rowsum, jt, kb0, k_VKQ_sup, ne11, raw_K, raw_V);
            }
            constexpr bool last_iter = true;
            constexpr int  k_VKQ_sup = nbatch_fa;
            flash_attn_ext_f16_iter
                <DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, last_iter, oob_check,
                 T_A_KQ, T_B_KQ, T_C_KQ, T_A_VKQ, T_B_VKQ, T_C_VKQ, type_K, type_V, use_sparse>
                (Q_f2, K_h2, V_h2, mask_h, indices, dstk, dstk_fixup, scale, slope, logit_softcap,
                 ne01, ne02, stride_K, stride_V, stride_mask, tile_Q, tile_K, tile_V, tile_mask, smem_cb, smem_cb_v, Q_B, VKQ_C,
                 KQ_max, KQ_rowsum, jt, kb0, k_VKQ_sup, ne11, raw_K, raw_V);
        }
    }

    // With multi-stage loading there is no final iteration barrier. Compare
    // storage footprints: swizzled K rows are narrower than padded combine rows,
    // so equal row counts can still overwrite V before another warp finishes.
    constexpr int v_offset = (Q_in_reg ? 0 : ncols*stride_tile_Q) + nbatch_fa*stride_tile_K;
    if constexpr (ggml_cuda_fattn_mma_combine_needs_sync(
            nstages, nwarps*cols_per_warp, nbatch_combine + 4, v_offset)) {
        __syncthreads();
    }

    // Finally, sum up partial KQ rowsums.
    {
#if defined(TURING_MMA_AVAILABLE)
        // The partial sums are spread across 8/4 threads.
        constexpr int offset_first = cols_per_warp == 8 ? 16 : 2;
        constexpr int offset_last  = cols_per_warp == 8 ?  4 : 1;
#elif defined(AMD_MFMA_AVAILABLE)
        // The partial sums are spread across 4 threads (wavefront64, 16 cols).
        constexpr int offset_first = 32;
        constexpr int offset_last  = 16;
#elif defined(AMD_WMMA_AVAILABLE)
        // The partial sums are spread across 2 threads.
        constexpr int offset_first = 16;
        constexpr int offset_last  = 16;
#else // Volta
        // The partial sums are spread across 2 threads.
        constexpr int offset_first = 2;
        constexpr int offset_last  = 2;
#endif // defined(TURING_MMA_AVAILABLE)
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
#pragma unroll
            for (int offset = offset_first; offset >= offset_last; offset >>= 1) {
                KQ_rowsum[col] += __shfl_xor_sync(0xFFFFFFFFULL, KQ_rowsum[col], offset, warp_size);
            }
        }
    }

    // If attention sinks are used, potentially re-scale if KQ_max is small.
    // Also add the sink as a value to KQ_rowsum, this is done after synchronization of KQ_rowsum
    //     so it's being done unconditionally for every thread.
    if (!is_fixup && (np == 1 || threadIdx.y % np == 0) && sinks_f) {
        float KQ_max_scale[cols_per_thread];
#pragma unroll
        for (int col = 0; col < cols_per_thread; ++col) {
            const int jc = (threadIdx.y/np)*cols_per_warp + (cols_per_warp == 8 ? T_C_KQ::get_j(col) : T_C_KQ::get_i(2*col));
            const float sink = sinks_f[jc % ncols2];

            const float KQ_max_new = fmaxf(KQ_max[col], sink);
            const float KQ_max_diff = KQ_max[col] - KQ_max_new;
            KQ_max_scale[col] = expf(KQ_max_diff);
            KQ_max[col] = KQ_max_new;

            *((uint32_t *) &KQ_max_scale[col]) *= KQ_max_diff >= SOFTMAX_FTZ_THRESHOLD;

            const float KQ_max_add = expf(sink - KQ_max_new);
            KQ_rowsum[col] = KQ_max_scale[col]*KQ_rowsum[col] + KQ_max_add;
        }

#if defined(TURING_MMA_AVAILABLE)
        if constexpr (cols_per_warp == 8) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[cols_per_thread - 1]);
#pragma unroll
            for (int i = 0; i < DV/T_C_VKQ::I; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
#pragma unroll
            for (int col = 0; col < cols_per_thread; ++col) {
                const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
                for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                    for (int l0 = 0; l0 < T_C_VKQ::ne; l0 += 2) {
                        VKQ_C[i].x[l0 + col] *= KQ_max_scale_h2;
                    }
                }
            }
        }
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
        if constexpr (std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>) {
            const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[0], KQ_max_scale[0]);
#pragma unroll
            for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale_h2;
                }
            }
        } else {
            static_assert(std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>, "bad VKQ type");
#pragma unroll
            for (int i = 0; i < DV/T_C_VKQ::J; ++i) {
#pragma unroll
                for (int l = 0; l < T_C_VKQ::ne; ++l) {
                    VKQ_C[i].x[l] *= KQ_max_scale[0];
                }
            }
        }
#else // Volta
        const int col = (threadIdx.x / 2) % 2;
        const half2 KQ_max_scale_h2 = make_half2(KQ_max_scale[col], KQ_max_scale[col]);
#pragma unroll
        for (int i = 0; i < (DV/2)/T_C_VKQ::J; ++i) {
#pragma unroll
            for (int l = 0; l < T_C_VKQ::ne; ++l) {
                VKQ_C[i].x[l] *= KQ_max_scale_h2;
            }
        }
#endif // defined(TURING_MMA_AVAILABLE)
    }

    // Combine VKQ accumulator values if np > 1.
    // Release downstream fixup / wo after KV reads finish so wo preloads weights during
    // SMEM combine + global store without contending on DRAM with FA's KV loop.
    if constexpr (ncols1 == 1) {
        ggml_cuda_pdl_lc();
    }
    // It's also faster to do small writes to shared memory, then large write to VRAM than to do small writes to VRAM.
    // So also write VKQ accumulators to shared memory in column-major format if np == 1.

    constexpr int tile_stride = nbatch_combine + 4;
    static_assert((DV/2) % nbatch_combine == 0, "bad nbatch_combine");

    if constexpr (cols_per_warp == 8) {
        const int jc_cwmo = (threadIdx.x % (2*T_C_VKQ::J)) / T_C_VKQ::J; // jc combine write meta offset
        const int jc_cwm = threadIdx.y*(2*T_C_VKQ::J) + 2*T_C_VKQ::get_j(-1) + jc_cwmo; // jc combine write meta
        const float2 KQ_cmr = make_float2(KQ_max[jc_cwmo], KQ_rowsum[jc_cwmo]); // KQ combine max rowsum

        if (((!needs_fixup && !is_fixup) || np > 1) && threadIdx.x < 2*T_C_VKQ::J) {
            // Use the 16 bytes of padding in each row to store the meta data: KQ max, KQ rowsum, KQ max scale.
            ((float2 *) tile_Q)[jc_cwm*(tile_stride/2) + nbatch_combine/2] = KQ_cmr;
        }

        __syncthreads();

        if (np == 1) {
            // No combination is needed, the meta data can be directly written from registers to VRAM.
            if (needs_fixup && threadIdx.x < T_B_KQ::I) {
                float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
            if (is_fixup && threadIdx.x < T_B_KQ::I) {
                float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
        }
    } else {
        // jc_cwm = jc combine write meta
        // KQ_cmr = KQ combine max rowsum
        // Use the 16 bytes of padding in each Q column to store the meta data: KQ max, KQ rowsum, KQ max scale.
#if defined(TURING_MMA_AVAILABLE)
        const int jc_cwm = threadIdx.y*cols_per_warp + T_C_VKQ::get_i(threadIdx.x % 4);
        const float2 KQ_cmr = make_float2(KQ_max[threadIdx.x % cols_per_thread], KQ_rowsum[threadIdx.x % cols_per_thread]);
        const bool thread_should_write = threadIdx.x % 4 < cols_per_thread;
#elif defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
        const int jc_cwm = threadIdx.y*cols_per_warp + T_C_VKQ::get_i(0);
        const float2 KQ_cmr = make_float2(KQ_max[0], KQ_rowsum[0]);
        const bool thread_should_write = threadIdx.x / 16 < cols_per_thread;
#else // Volta
        const int jc_cwm = threadIdx.y*cols_per_warp + T_C_KQ::get_i(threadIdx.x & 2);
        const float2 KQ_cmr = make_float2(KQ_max[(threadIdx.x & 2) / 2], KQ_rowsum[(threadIdx.x & 2) / 2]);
        const bool thread_should_write = T_C_KQ::J == 8 || T_C_KQ::get_j(threadIdx.x & 2) < 8;
#endif // defined(TURING_MMA_AVAILABLE)

        if (((!needs_fixup && !is_fixup) || np > 1) && thread_should_write) {
            ((float2 *) tile_Q)[jc_cwm*(tile_stride/2) + nbatch_combine/2] = KQ_cmr;
        }

        __syncthreads();

        if (np == 1) {
            // No combination is needed, the meta data can be directly written from registers to VRAM.
            if (needs_fixup && thread_should_write) {
                float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
            if (is_fixup && thread_should_write) {
                float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                dstk_fixup_meta[jc_cwm] = KQ_cmr;
            }
        }
    }

    if (np > 1) {
        constexpr int nmeta = np*cols_per_warp >= warp_size ? np*cols_per_warp/warp_size : 1;

        float KQ_cmn;
        float KQ_cms[nmeta];
        float KQ_crs;

        const int jc_meta = threadIdx.y*cols_per_warp + (np*cols_per_warp < warp_size ? threadIdx.x % (np*cols_per_warp) : threadIdx.x);
        float2 * const meta_ptr = ((float2 *) tile_Q) + jc_meta*(tile_stride/2) + nbatch_combine/2;

        if (threadIdx.y % np == 0) {
            // Combine the meta data for parallel warps via shared memory.
            float2 meta[nmeta];
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                meta[imeta] = meta_ptr[imeta * warp_size * tile_stride/2];
            }

            KQ_cmn = meta[0].x; // KQ combine max new, max between all parallel warps.
#pragma unroll
            for (int imeta = 1; imeta < nmeta; ++imeta) {
                KQ_cmn = fmaxf(KQ_cmn, meta[imeta].x);
            }
#pragma unroll
            for (int offset = np*cols_per_warp/2; offset >= cols_per_warp; offset >>= 1) {
                if (offset < warp_size) {
                    KQ_cmn = fmaxf(KQ_cmn, __shfl_xor_sync(0xFFFFFFFFULL, KQ_cmn, offset, warp_size));
                }
            }

#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                KQ_cms[imeta] = expf(meta[imeta].x - KQ_cmn);
            }

            KQ_crs = KQ_cms[0]*meta[0].y; // KQ combine rowsum, scaled sum of all parallel warps.
#pragma unroll
            for (int imeta = 1; imeta < nmeta; ++imeta) {
                KQ_crs += KQ_cms[imeta]*meta[imeta].y;
            }
#pragma unroll
            for (int offset = np*cols_per_warp/2; offset >= cols_per_warp; offset >>= 1) {
                if (offset < warp_size) {
                    KQ_crs += __shfl_xor_sync(0xFFFFFFFFULL, KQ_crs, offset, warp_size);
                }
            }
        }

        __syncthreads();

        if (threadIdx.y % np == 0) {
            // Write back combined meta data:
#pragma unroll
            for (int imeta = 0; imeta < nmeta; ++imeta) {
                if (np*cols_per_warp >= warp_size || threadIdx.x < np*cols_per_warp) {
                    // Combined KQ max scale + rowsum.
                    meta_ptr[imeta * warp_size * tile_stride/2] = make_float2(KQ_cms[imeta], KQ_crs);
                }
            }

            // Combined KQ max + rowsum.
            static_assert(cols_per_warp <= warp_size);
            if (needs_fixup && (cols_per_warp == warp_size || threadIdx.x < cols_per_warp)) {
                float2 * dstk_fixup_meta = dstk_fixup + blockIdx.x*ncols;
                dstk_fixup_meta[(threadIdx.y/np)*cols_per_warp + threadIdx.x] = make_float2(KQ_cmn, KQ_crs);
            }
            if (is_fixup && (cols_per_warp == warp_size || threadIdx.x < cols_per_warp)) {
                float2 * dstk_fixup_meta = dstk_fixup + (gridDim.x + blockIdx.x)*ncols;
                dstk_fixup_meta[(threadIdx.y/np)*cols_per_warp + threadIdx.x] = make_float2(KQ_cmn, KQ_crs);
            }
        }
    }

#pragma unroll
    for (int k00 = 0; k00 < DV/2; k00 += nbatch_combine) {
        if constexpr (cols_per_warp == 8) {
            static_assert(std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>, "bad VKQ type");
            const int jc_cwd = threadIdx.y*T_B_KQ::I + T_B_KQ::get_i(-1); // jc combine write data
#pragma unroll
            for (int k1 = 0; k1 < nbatch_combine; k1 += T_B_KQ::J) {
                const T_B_KQ B = get_transposed(VKQ_C[(k00 + k1)/T_B_KQ::J]); // Conversion of C to B matrix puts it in column-major format.

#pragma unroll
                for (int l = 0; l < T_B_KQ::ne; ++l) {
                    const int k = k1 + T_B_KQ::get_j(l);

                    tile_Q[jc_cwd*tile_stride + k] = B.x[l];
                }
            }
        } else {
            const int j0 = threadIdx.y*cols_per_warp;
            if constexpr (std::is_same_v<decltype(T_C_VKQ::x), half2[T_C_VKQ::ne]>) {
                if constexpr (T_C_VKQ::dl == DATA_LAYOUT_I_MAJOR) {
#pragma unroll
                    for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J) {
#pragma unroll
                        for (int l = 0; l < T_C_VKQ::ne; ++l) {
                            const int j = j0 + T_C_VKQ::get_i(l);
                            const int k = k1 + T_C_VKQ::get_j(l);

                            tile_Q[j*tile_stride + k] = VKQ_C[(k00 + k1)/T_C_VKQ::J].x[l];
                        }
                    }
                } else {
                    static_assert(T_C_VKQ::dl == DATA_LAYOUT_I_MAJOR_SCRAMBLED, "bad T_C_VKQ data layout");
                    using T_C_VKQ_us = tile<T_C_VKQ::I, T_C_VKQ::J, half2, DATA_LAYOUT_I_MAJOR>; // us == unscrambled
#pragma unroll
                    for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J) {
                        const T_C_VKQ_us VKQ_C_us = unscramble(VKQ_C[(k00 + k1)/T_C_VKQ::J]);
#pragma unroll
                        for (int l = 0; l < T_C_VKQ_us::ne; ++l) {
                            const int j = j0 + T_C_VKQ_us::get_i(l);
                            const int k = k1 + T_C_VKQ_us::get_j(l);

                            tile_Q[j*tile_stride + k] = VKQ_C_us.x[l];
                        }
                    }
                }
            } else {
                static_assert(std::is_same_v<decltype(T_C_VKQ::x), float[T_C_VKQ::ne]>, "bad VKQ type");
                half * tile_Q_h = (half *) tile_Q;
#pragma unroll
                for (int k1 = 0; k1 < nbatch_combine; k1 += T_C_VKQ::J/2) {
#pragma unroll
                    for (int l = 0; l < T_C_VKQ::ne; ++l) {
                        const int j = j0 + T_C_VKQ::get_i(l);
                        const int k = 2*k1 + T_C_VKQ::get_j(l);

                        tile_Q_h[j*(2*tile_stride) + k] = VKQ_C[(k00 + k1)/(T_C_VKQ::J/2)].x[l];
                    }
                }
            }
        }

        __syncthreads();

        if (np == 1 || threadIdx.y % np == 0) {
            // The first 2*2*gridDim.x*ncols floats in dstk_fixup are for storing max. values and row sums.
            // The values after that are for the partial results of the individual blocks.
            float2 * dstk_fixup_data = dstk_fixup + gridDim.x*(2*ncols) + blockIdx.x*(ncols*(DV/2));

#pragma unroll
            for (int stride_k : {warp_size, warp_size/2, warp_size/4, warp_size/8}) {
                const int k0_start  = stride_k == warp_size ? 0 : nbatch_combine - nbatch_combine % (2*stride_k);
                const int k0_stop   =                             nbatch_combine - nbatch_combine % (1*stride_k);
                const int stride_jc = warp_size / stride_k;

                if (k0_start == k0_stop) {
                    continue;
                }

#pragma unroll
                for (int jc0_dst = 0; jc0_dst < ncols; jc0_dst += (nwarps/np)*stride_jc) {
                    const int jc_dst = jc0_dst + (threadIdx.y/np)*stride_jc + (stride_k == warp_size ? 0 : threadIdx.x / stride_k);

                    if (jc0_dst + (nwarps/np)*stride_jc > ncols && jc_dst >= ncols) {
                        break;
                    }

                    const int jc_tile_K = (jc_dst/cols_per_warp)*(np*cols_per_warp) + jc_dst % cols_per_warp;

                    const int j_dst = jc_dst / ncols2;
                    const int c_dst = jc_dst % ncols2;

                    if (!is_fixup && ((ncols1 > 1 && jt*ncols1 + j_dst >= int(ne01.z)) || (ncols2 > 1 && zt_gqa*ncols2 + c_dst >= gqa_ratio))) {
                        continue;
                    }

                    const float * meta_j = (const float *) tile_Q + jc_tile_K*tile_stride + nbatch_combine;
#pragma unroll
                    for (int k0 = k0_start; k0 < k0_stop; k0 += stride_k) {
                        const int k = k0 + (stride_k == warp_size ? threadIdx.x : threadIdx.x % stride_k);

                        float2 dstk_val = make_float2(0.0f, 0.0f);
#pragma unroll
                        for (int ip = 0; ip < np; ++ip) {
                            const float KQ_crs = np == 1 ? 1.0f : meta_j[ip*cols_per_warp * tile_stride + 0];
                            const float2 dstk_val_add = __half22float2(tile_Q[(jc_tile_K + ip*cols_per_warp) * tile_stride + k]);
                            dstk_val.x += dstk_val_add.x*KQ_crs;
                            dstk_val.y += dstk_val_add.y*KQ_crs;
                        }

                        if (!needs_fixup && !is_fixup) {
                            const float KQ_rowsum_j = meta_j[1];
                            if (KQ_rowsum_j == 0.0f) {
                                dstk_val.x = 0.0f;
                                dstk_val.y = 0.0f;
                            } else {
                                dstk_val.x /= KQ_rowsum_j;
                                dstk_val.y /= KQ_rowsum_j;
                            }
                        }

                        if (is_fixup) {
                            dstk_fixup_data[jc_dst*(DV/2) + k00 + k] = dstk_val;
                        } else {
                            dstk[((jt*ncols1 + j_dst)*ne02 + c_dst)*(DV/2) + k00 + k] = dstk_val;
                        }
                    }
                }
            }
        }
        if (np > 1) {
            __syncthreads();
        }
    }
#else
    GGML_UNUSED_VARS(Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dstk_fixup,
        scale, slope, logit_softcap, ne01, ne02, gqa_ratio,
        stride_Q1, stride_Q2, stride_K, stride_V, stride_mask,
        jt, kb0_start, kb0_stop);
    NO_DEVICE_CODE;
#endif // defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
}

static constexpr __host__ __device__ bool ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(
        const int DKQ, const int DV, const int ncols1, const int ncols2) {
    return (DKQ == 512 && DV == 512 && ncols1 == 1 && ncols2 == 8) ||
           (DKQ == 576 && DV == 512 && ncols1 == 1 && ncols2 == 16) ||
           (DKQ == 256 && DV == 256 && ncols1 == 1 && ncols2 == 8) ||
           (DKQ == 256 && DV == 256 && ncols1 == 8 && ncols2 == 8) ||
           (DKQ == 256 && DV == 256 && ncols1 == 4 && ncols2 == 8); // a5: packed 4-query lists only
}

template<int DKQ, int DV, int ncols1, int ncols2, bool use_logit_softcap, bool V_is_K_view, bool sparse_mask,
    ggml_type type_K = GGML_TYPE_F16, ggml_type type_V = GGML_TYPE_F16, bool use_sparse = false,
    bool ordered_indices = false, bool stage_rank = false>
__launch_bounds__(ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols1*ncols2), ggml_cuda_fattn_mma_get_occupancy(DKQ, DV, ncols1*ncols2))
static __global__ void flash_attn_ext_f16(
        const char * Q_ptr,
        const char * K_ptr,
        const char * V_ptr,
        const char * mask_ptr,
        const char * sinks_ptr,
        const int  * KV_max_ptr,
        float      * dst_ptr,
        float2     * dst_meta_ptr,
        const float scale,
        const float max_bias,
        const float m0,
        const float m1,
        const uint32_t n_head_log2,
        const float logit_softcap,
        const int32_t ne00, const uint3   ne01, const int32_t ne02, const int32_t ne03,
                            const int32_t nb01, const int32_t nb02, const int32_t nb03,
        const int32_t ne10, const int32_t ne11, const int32_t ne12, const int32_t ne13,
                            const int32_t nb11, const int32_t nb12, const int64_t nb13,
                            const int32_t nb21, const int32_t nb22, const int64_t nb23,
                            const int32_t ne31, const int32_t ne32, const int32_t ne33,
                            const int32_t nb31, const int32_t nb32, const int64_t nb33,
        const fattn_bias_indexed bias) {
    GGML_UNUSED(bias);
    ggml_cuda_pdl_sync(); // TODO optimize placement
#if defined(FLASH_ATTN_AVAILABLE) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE))
    const char * GGML_CUDA_RESTRICT Q        = Q_ptr;
    const char * GGML_CUDA_RESTRICT K        = K_ptr;
    const char * GGML_CUDA_RESTRICT V        = V_ptr;
    const char * GGML_CUDA_RESTRICT mask     = mask_ptr;
    const char * GGML_CUDA_RESTRICT sinks    = sinks_ptr;
    constexpr bool indexed = use_sparse || ordered_indices;
    const int  * GGML_CUDA_RESTRICT KV_max   = indexed ? nullptr : KV_max_ptr;
    const int  * GGML_CUDA_RESTRICT sparse_indices = indexed ? KV_max_ptr : nullptr;
    float      * GGML_CUDA_RESTRICT dst      = dst_ptr;
    float2     * GGML_CUDA_RESTRICT dst_meta = dst_meta_ptr;

    // Skip unused kernel variants for faster compilation:
    // with use_sparse, sparse_mask selects the packed list (cell | query bits << 24, see ggml_cuda_a5_fa_sparse)
    static_assert(!indexed || (type_K == GGML_TYPE_F16 && type_V == GGML_TYPE_F16 && (!sparse_mask || !ordered_indices)),
        "finite-mask gather uses the F16 loader, independently of the sparse bitmap");
    static_assert(!ordered_indices || (!use_sparse && DKQ == 256 && DV == 256 && ncols1 == 1 && ncols2 == 8),
        "ordered indexing serves one query per sequence and has no appended count array");
    if (use_sparse && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, ncols1, ncols2)) {
        NO_DEVICE_CODE;
        return;
    }
    if (use_logit_softcap && !(DKQ == 128 || DKQ == 256 || DKQ == 512)) {
        NO_DEVICE_CODE;
        return;
    }
    if (DKQ == 192 && ncols2 != 8 && ncols2 != 16) {
        NO_DEVICE_CODE;
        return;
    }
#ifdef VOLTA_MMA_AVAILABLE
    if (ncols1*ncols2 < 32) {
        NO_DEVICE_CODE;
        return;
    }
#endif // VOLTA_MMA_AVAILABLE

#if __CUDA_ARCH__ == GGML_CUDA_CC_TURING
    if (ncols1*ncols2 > 32) {
        NO_DEVICE_CODE;
        return;
    }
#endif // __CUDA_ARCH__ == GGML_CUDA_CC_TURING

#if defined(AMD_WMMA_AVAILABLE)
    // Upstream capped RDNA WMMA fattn at DKQ<=128 (PR #22880). Lifted here to try D=256 (gemma4)
    // on the fused turbo path — the RDNA config table already has D=256 entries.
    if (ncols1*ncols2 < 16 || ncols2 == 1) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(AMD_WMMA_AVAILABLE)

#if defined(AMD_MFMA_AVAILABLE)
    if (ncols1*ncols2 < 16 || (DKQ > 256 && ncols1*ncols2 < 32)) {
        NO_DEVICE_CODE;
        return;
    }
#endif // defined(AMD_MFMA_AVAILABLE)

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int ncols     = ncols1 * ncols2;
    constexpr int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa_typed(DKQ, DV, ncols, type_K, type_V);
    constexpr int nthreads  = ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols);
    constexpr int nwarps    = nthreads / warp_size;

    const int gqa_ratio = ne02 / ne12; // With grouped query attention there are > 1 Q matrices per K, V matrix.

    const int stride_Q1   = nb01 / sizeof(float2);
    const int stride_Q2   = nb02 / sizeof(float2);
    // Stride unit is PER SIDE, keyed on each side's own type rather than a combined Turbo flag.
    // Turbo loaders cast to char* and want the raw byte stride; the f16 loader indexes a half2*
    // and wants the half2-element stride. In an asymmetric f16<->t8 pair each side takes its own
    // path, so a single is_turbo_kv-based stride mis-indexes the f16 side (VBR entry-band garbage).
    const int stride_K    = (type_K != GGML_TYPE_F16) ? nb11 : nb11 / sizeof(half2);
    const int stride_mask = nb31 / sizeof(half);

    const int stride_V = V_is_K_view ? stride_K : ((type_V != GGML_TYPE_F16) ? nb21 : nb21 / sizeof(half2));

    const int iter_k     = (ne11      + (nbatch_fa - 1)) / nbatch_fa;
    const int iter_j     = (ne01.z    + (ncols1    - 1)) / ncols1;
    const int iter_z_gqa = (gqa_ratio + (ncols2    - 1)) / ncols2;

    if (use_sparse) {
        KV_max = KV_max_ptr + int64_t(iter_j)*ne33*ne11;
    }

    // kbc == k block continuous, current index in continuous ijk space.
    int       kbc      = int64_t(blockIdx.x + 0)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;
    const int kbc_stop = int64_t(blockIdx.x + 1)*(iter_k*iter_j*iter_z_gqa*ne12*ne03) / gridDim.x;

    // If the seams of 2 CUDA blocks fall within an output tile their results need to be combined.
    // For this we need to track both the block that starts the tile (needs_fixup) and the block that finishes the tile (is_fixup).
    // In the most general case >2 seams can fall into the same tile.

    // kb0 == k start index when in the output tile.
    int kb0_start = kbc % iter_k;
    int kb0_stop  = min(iter_k, kb0_start + kbc_stop - kbc);

    while (kbc < kbc_stop && kb0_stop == iter_k) {
        // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index
        const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
        const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
        const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
        const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

        const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

        const float2 * Q_f2   = (const float2 *) (Q + nb03*sequence + nb02*zt_Q);
        const half2  * K_h2   = (const half2  *) (K + nb13*sequence + nb12*z_KV);
        const half   * mask_h = ncols2 == 1 && !mask ? nullptr :
            (const half *) (mask + nb33*(sequence % ne33) + nb32*(zt_Q % ne32));
        float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);

        const half2 * V_h2 = V_is_K_view ? K_h2 : (const half2 *) (V + nb23*sequence + nb22*z_KV);
        const float * sinks_f = sinks ? (const float *) sinks + zt_Q : nullptr;
        const int32_t * indices = indexed ? sparse_indices + (int64_t(sequence % ne33)*iter_j + jt)*ne11 : nullptr;

        const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, zt_Q, n_head_log2, m0, m1) : 1.0f;

        if (use_sparse) {
            kb0_stop = min(kb0_stop, (KV_max[(sequence % ne33)*iter_j + jt] + nbatch_fa - 1) / nbatch_fa);
        } else if (KV_max) {
            kb0_stop = min(kb0_stop, KV_max[sequence*iter_j + jt] / nbatch_fa);
        }
        constexpr bool is_fixup = false; // All but (potentially) the last iterations write their data to dst rather than the fixup buffer.
        if (kb0_start == 0) {
            constexpr bool needs_fixup = false; // CUDA block is working on an entire tile.
            flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, sparse_mask, type_K, type_V, indexed, stage_rank>
                (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
                 ne01, ne02, gqa_ratio, ne11, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa, kb0_start, kb0_stop,
                 bias.tile_bmp, bias.tile_bmp_stride);
        } else {
            constexpr bool needs_fixup = true; // CUDA block is missing the beginning of a tile.
            flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, sparse_mask, type_K, type_V, indexed, stage_rank>
                (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
                 ne01, ne02, gqa_ratio, ne11, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa, kb0_start, kb0_stop,
                 bias.tile_bmp, bias.tile_bmp_stride);
        }

        kbc += iter_k;
        kbc -= kbc % iter_k;

        kb0_start = 0;
        kb0_stop  = min(iter_k, kbc_stop - kbc);
    }

    if (kbc >= kbc_stop) {
        return;
    }

    // z_KV == K/V head index, zt_gqa = Q head start index per K/V head, jt = token position start index.
    const int sequence =  kbc /(iter_k*iter_j*iter_z_gqa*ne12);
    const int z_KV     = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence)/(iter_k*iter_j*iter_z_gqa);
    const int zt_gqa   = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV)/(iter_k*iter_j);
    const int jt       = (kbc - iter_k*iter_j*iter_z_gqa*ne12 * sequence - iter_k*iter_j*iter_z_gqa * z_KV - iter_k*iter_j * zt_gqa) / iter_k;

    const int zt_Q = z_KV*gqa_ratio + zt_gqa*ncols2; // Global Q head start index.

    const float2 * Q_f2   = (const float2 *) (Q + nb03*sequence + nb02*zt_Q);
    const half2  * K_h2   = (const half2  *) (K + nb13*sequence + nb12*z_KV);
    const half   * mask_h = ncols2 == 1 && !mask ? nullptr :
        (const half *) (mask + nb33*(sequence % ne33) + nb32*(zt_Q % ne32));
    float2       * dstk   = ((float2 *) dst) + (sequence*ne01.z*ne02 + zt_Q) * (DV/2);

    const half2 * V_h2 = V_is_K_view ? K_h2 : (const half2 *) (V + nb23*sequence + nb22*z_KV);
    const float * sinks_f = sinks ? (const float *) sinks + zt_Q : nullptr;
    const int32_t * indices = indexed ? sparse_indices + (int64_t(sequence % ne33)*iter_j + jt)*ne11 : nullptr;

    const float slope = ncols2 == 1 ? get_alibi_slope(max_bias, zt_Q, n_head_log2, m0, m1) : 1.0f;

    if (use_sparse) {
        kb0_stop = min(kb0_stop, (KV_max[(sequence % ne33)*iter_j + jt] + nbatch_fa - 1) / nbatch_fa);
    } else if (KV_max) {
        kb0_stop = min(kb0_stop, KV_max[sequence*iter_j + jt] / nbatch_fa);
    }

    constexpr bool is_fixup = true; // Last index writes its data to fixup buffer to avoid data races with other blocks.
    constexpr bool needs_fixup = false;
    flash_attn_ext_f16_process_tile<DKQ, DV, ncols1, ncols2, nwarps, use_logit_softcap, V_is_K_view, needs_fixup, is_fixup, sparse_mask, type_K, type_V, indexed, stage_rank>
        (Q_f2, K_h2, V_h2, mask_h, indices, sinks_f, dstk, dst_meta, scale, slope, logit_softcap,
         ne01, ne02, gqa_ratio, ne11, stride_Q1, stride_Q2, stride_K, stride_V, stride_mask, jt, zt_gqa, kb0_start, kb0_stop,
         bias.tile_bmp, bias.tile_bmp_stride);
#else
    GGML_UNUSED_VARS(Q_ptr, K_ptr, V_ptr, mask_ptr, sinks_ptr, KV_max_ptr, dst_ptr, dst_meta_ptr, scale,
        max_bias, m0, m1, n_head_log2, logit_softcap,
        ne00, ne01, ne02, ne03,
              nb01, nb02, nb03,
        ne10, ne11, ne12, ne13,
              nb11, nb12, nb13,
              nb21, nb22, nb23,
              ne31, ne32, ne33,
              nb31, nb32, nb33);
    NO_DEVICE_CODE;
#endif // defined(FLASH_ATTN_AVAILABLE) && (defined(VOLTA_MMA_AVAILABLE) || defined(TURING_MMA_AVAILABLE) || defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE))
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2);

template <int DKQ, int DV, int ncols1, int ncols2, bool V_is_K_view = (DKQ == 576), bool ordered_indices = false>
void ggml_cuda_flash_attn_ext_mma_f16_case(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const int32_t * ordered_ids = nullptr) {
    const ggml_tensor * KQV = dst;
    const int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;

    // Vanilla-book override: THIS instance TU's __constant__ copies feed the turbo tile loader.
    turbo_vanilla_cb_load_fattn();

    constexpr int ncols = ncols1 * ncols2;

    const int  nthreads       = ggml_cuda_fattn_mma_get_nthreads      (DKQ, DV, ncols, cc);
    const int  nbatch_fa      = ggml_cuda_fattn_mma_get_nbatch_fa     (DKQ, DV, ncols, cc);
    const int  nbatch_K2      = ggml_cuda_fattn_mma_get_nbatch_K2     (DKQ, DV, ncols, cc);
    const int  nbatch_V2      = ggml_cuda_fattn_mma_get_nbatch_V2     (DKQ, DV, ncols, cc);
    const int  nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ, DV, ncols, cc);
    const bool Q_in_reg       = ggml_cuda_fattn_mma_get_Q_in_reg      (DKQ, DV, ncols, cc);

    constexpr bool sparse_eligible =
        (V_is_K_view && DKQ == 512 && ncols1 == 8 && ncols2 == 8) ||
        (!V_is_K_view && DKQ == 256 && DV == 256 && ncols1 == 8 && ncols2 == 8);
    bool sparse_mask = false;
    if constexpr (sparse_eligible) {
        if constexpr (V_is_K_view && DKQ == 512) {
            sparse_mask = ggml_flash_attn_ext_get_sparse_mask(KQV);
        } else {
            static const bool disable_sparse_mask = []() {
                const char * v = getenv("GGML_CUDA_NO_FATTN_SPARSE_MASK");
                return v && atoi(v) != 0;
            }();
            const ggml_tensor * Q_t    = KQV->src[0];
            const ggml_tensor * K_t    = KQV->src[1];
            const ggml_tensor * mask_t = KQV->src[3];
            sparse_mask = !disable_sparse_mask && !ordered_indices &&
                          mask_t != nullptr && mask_t->ne[2] == 1 &&
                          K_t->ne[1] >= 512 && Q_t->ne[1] >= 128;
        }
    }

    const int  nstages_raw    = ggml_cuda_fattn_mma_get_nstages       (DKQ, DV, ncols1, ncols2, cc);
    const int  nstages        = nstages_raw;

    const int cols_per_warp = std::min(ncols, get_cols_per_warp(cc));
    const int warp_size_host = ggml_cuda_info().devices[ctx.device].warp_size;
    const int nwarps         = nthreads / warp_size_host;

    const bool swz = ggml_cuda_fattn_mma_get_swizzled(DKQ, DV, ncols, cc);
    const int stride_tile_K = swz ? nbatch_K2 : nbatch_K2 + 4;
    const int stride_tile_V = V_is_K_view ? stride_tile_K : (swz ? nbatch_V2 : nbatch_V2 + 4);
    const size_t nbytes_shared_KV_1stage = nbatch_fa * std::max(stride_tile_K, stride_tile_V) * sizeof(half2);
    const size_t nbytes_shared_KV_2stage = nbatch_fa * (stride_tile_K + stride_tile_V) * sizeof(half2);
    const size_t nbytes_shared_Q         = ncols                * (DKQ/2 + 4)                             * sizeof(half2);
    const size_t nbytes_shared_mask      = ncols1               * (nbatch_fa/2 + 4)                       * sizeof(half2);
    const size_t nbytes_shared_combine   = nwarps*cols_per_warp * (nbatch_combine + 4)                    * sizeof(half2);

    const size_t nbytes_shared_KV = nstages <= 1 ? nbytes_shared_KV_1stage : nbytes_shared_KV_2stage;

    const size_t nbytes_shared_total = std::max(nbytes_shared_combine, Q_in_reg ?
        std::max(nbytes_shared_Q,  nbytes_shared_KV + nbytes_shared_mask) :
                 nbytes_shared_Q + nbytes_shared_KV + nbytes_shared_mask);

    float logit_softcap;
    memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

    fattn_kernel_t fattn_kernel;
    bool use_sparse = false;
    bool sparse_packed = false;
    GGML_UNUSED(sparse_packed);
    if (logit_softcap == 0.0f) {
        constexpr bool use_logit_softcap = false;
        if constexpr (sparse_eligible) {
            fattn_kernel = sparse_mask
                ? flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, true>
                : flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, false>;
        } else {
            fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, false>;
        }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, ncols1, ncols2)) {
            use_sparse = ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, ncols1, ncols2);
            if (use_sparse) {
                fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, V_is_K_view, false,
                    GGML_TYPE_F16, GGML_TYPE_F16, true>;
                // a5: packed lists (cell | query bits << 24) with the 2-stage pipeline, see launch_fattn
                if constexpr (DKQ == 256 && DV == 256 && (ncols1 == 8 || ncols1 == 4) && ncols2 == 8 && !V_is_K_view) {
                    if (ggml_cuda_a5_fa_sparse_packed<DV, ncols1, ncols2>(V_is_K_view, KQV->src[1]->ne[1])) {
                        fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, V_is_K_view, true,
                            GGML_TYPE_F16, GGML_TYPE_F16, true>;
                        sparse_packed = true;
                    }
                }
            }
        }
#endif
#if !defined(GGML_USE_MUSA)
        const int variant = use_sparse ? (sparse_packed ? 3 : 2) : int(sparse_mask);
        static bool shared_memory_limit_raised[4][GGML_CUDA_MAX_DEVICES] = {};
        if (!shared_memory_limit_raised[variant][id]) {
            ggml_cuda_set_max_dynamic_smem(fattn_kernel, nbytes_shared_total);
            shared_memory_limit_raised[variant][id] = true;
        }
#endif // !defined(GGML_USE_MUSA)
    } else {
        constexpr bool use_logit_softcap = true;
        if constexpr (sparse_eligible) {
            fattn_kernel = sparse_mask
                ? flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, true>
                : flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, false>;
        } else {
            fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, use_logit_softcap, V_is_K_view, false>;
        }

#if !defined(GGML_USE_MUSA)
        static bool shared_memory_limit_raised[2][GGML_CUDA_MAX_DEVICES] = {};
        if (!shared_memory_limit_raised[sparse_mask][id]) {
            ggml_cuda_set_max_dynamic_smem(fattn_kernel, nbytes_shared_total);
            shared_memory_limit_raised[sparse_mask][id] = true;
        }
#endif // !defined(GGML_USE_MUSA)
    }

    fattn_kernel_t schedule_kernel = nullptr;
    if constexpr (ordered_indices) {
        GGML_ASSERT(ordered_ids && logit_softcap == 0.0f && !use_sparse);
        // Preserve the materialized kernel's stream-K partition, even if the
        // indexed variant's register usage changes occupancy on a later build.
        schedule_kernel = fattn_kernel;
        fattn_kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, V_is_K_view, false,
            GGML_TYPE_F16, GGML_TYPE_F16, false, true>;
#if !defined(GGML_USE_MUSA)
        static bool ordered_shared_raised[GGML_CUDA_MAX_DEVICES] = {};
        if (!ordered_shared_raised[id]) {
            ggml_cuda_set_max_dynamic_smem(fattn_kernel, nbytes_shared_total);
            ordered_shared_raised[id] = true;
        }
#endif
    }
    static const bool force_sparse_streamk = []() {
        const char * v = getenv("GGML_CUDA_FATTN_SPARSE_STREAMK");
        return v && atoi(v) != 0;
    }();
    const bool prefer_whole_tiles_hint =
        sparse_mask && !use_sparse && !V_is_K_view && DKQ == 256 && DV == 256 && !force_sparse_streamk;
    launch_fattn<DV, ncols1, ncols2>
        (ctx, dst, fattn_kernel, nwarps, nbytes_shared_total, nbatch_fa, true, true, true, use_sparse,
         warp_size_host, ordered_ids, schedule_kernel, nstages == 2 && !use_sparse && !ordered_indices,
         prefer_whole_tiles_hint);
}


#define DECL_FATTN_MMA_F16_CASE_VKV(DKQ, DV, ncols1, ncols2, VKV)                 \
    template void ggml_cuda_flash_attn_ext_mma_f16_case                           \
    <DKQ, DV, ncols1, ncols2, VKV>(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int32_t * ordered_ids) \

#define DECL_FATTN_MMA_F16_CASE(DKQ, DV, ncols1, ncols2) \
    DECL_FATTN_MMA_F16_CASE_VKV(DKQ, DV, ncols1, ncols2, (DKQ == 576))

#define DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(DKQ, DV, ncols)   \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 1,  1); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 2,  2); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 4,  4); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/ 8,  8); \
    extern DECL_FATTN_MMA_F16_CASE(DKQ, DV, (ncols)/16, 16); \

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,   8)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 80,  80,   8)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 96,  96,   8)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(112, 112,   8)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,   8)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,   8)

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,  16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 80,  80,  16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 96,  96,  16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(112, 112,  16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,  16)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,  16)

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,  32)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 80,  80,  32)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 96,  96,  32)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(112, 112,  32)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,  32)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,  32)

DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 64,  64,  64)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 80,  80,  64)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2( 96,  96,  64)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(112, 112,  64)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(128, 128,  64)
DECL_FATTN_MMA_F16_CASE_ALL_NCOLS2(256, 256,  64)

extern DECL_FATTN_MMA_F16_CASE(512, 512,  4,  2);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  8,  2);
extern DECL_FATTN_MMA_F16_CASE(512, 512, 16,  2);
extern DECL_FATTN_MMA_F16_CASE(512, 512, 32,  2);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  2,  4);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  4,  4);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  8,  4);
extern DECL_FATTN_MMA_F16_CASE(512, 512, 16,  4);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  1,  8);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  2,  8);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  4,  8);
extern DECL_FATTN_MMA_F16_CASE(512, 512,  8,  8);

// DSV4: V == K (K-only attention, DeepSeek V4 Flash), K data reuse in the PV phase.
// DSV4's GQA ratio selects ncols2 = 8; other ratios use the ordinary F16 kernels.
extern DECL_FATTN_MMA_F16_CASE_VKV(512, 512,  1,  8, true);
extern DECL_FATTN_MMA_F16_CASE_VKV(512, 512,  2,  8, true);
extern DECL_FATTN_MMA_F16_CASE_VKV(512, 512,  4,  8, true);
extern DECL_FATTN_MMA_F16_CASE_VKV(512, 512,  8,  8, true);

// The number of viable configurations for Deepseek is very limited:
extern DECL_FATTN_MMA_F16_CASE(576, 512, 1, 16);
extern DECL_FATTN_MMA_F16_CASE(576, 512, 2, 16);
extern DECL_FATTN_MMA_F16_CASE(576, 512, 4, 16);

// Mistral Small 4 (DKQ=320, DV=256), GQA=32-only build:
extern DECL_FATTN_MMA_F16_CASE(320, 256,  1, 32);
extern DECL_FATTN_MMA_F16_CASE(320, 256,  2, 32);

// For GLM 4.7 Flash
extern DECL_FATTN_MMA_F16_CASE(576, 512,  4,  4);
extern DECL_FATTN_MMA_F16_CASE(576, 512,  8,  4);
extern DECL_FATTN_MMA_F16_CASE(576, 512, 16,  4);
extern DECL_FATTN_MMA_F16_CASE(576, 512,  1, 32);
extern DECL_FATTN_MMA_F16_CASE(576, 512,  2, 32);
