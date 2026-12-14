#pragma once
// Route vendor headers (cuda_runtime, cuda_fp16) through the shim for
// CUDA/HIP portability — see ggml-cuda/vendors/{cuda,hip}.h.
#if defined(GGML_USE_HIP)
#include "vendors/hip.h"
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#endif
#include "ggml-common.h"
#include "ggml-turbo-meansub.h"
#include <atomic>
#include <mutex>

// === InnerQ per-channel equalization ===
// Scale K channels before L2 norm + FWHT to reduce quantization error on anisotropic distributions.
// Inverse scale applied to Q in FA kernel to preserve dot products.
// Calibration: accumulate per-channel K^2, then set scale[i] = 1/sqrt(mean(K_i^2) * 128).
static __device__ float d_innerq_channel_scale[128];     // per-channel K scale (init to 1.0)
static __device__ float d_innerq_channel_scale_inv[128]; // per-channel Q inverse scale (init to 1.0)
static __device__ float d_innerq_channel_sq[128];        // calibration accumulator: sum of K_i^2
static __device__ float d_innerq_channel_max[128];       // calibration accumulator: max of |K_i| (for paper's formula)
static __device__ int   d_innerq_count;                  // calibration token count
static __device__ int   d_innerq_calibrate;              // 1 = accumulate stats, 0 = apply scales
static __device__ int   d_innerq_is_k;                   // 1 = current set_rows is K cache, 0 = V cache

// === Track B probe: post-FWHT per-bin statistics (KVarN channel-axis gate, #135) ===
// During InnerQ calibration (identity scale), accumulate K-only post-rotation bin stats to test
// whether our FWHT leaves material per-bin std imbalance / DC offset (= KVarN's per-channel lever).
static __device__ float d_postfwht_bin_sum[128];         // sum of post-FWHT bin value (K only) → mean/DC
static __device__ float d_postfwht_bin_sq[128];          // sum of post-FWHT bin value^2 (K only) → std
static __device__ int   d_postfwht_count;                // K group count for the probe

// === PFHEAD probe: RAW per-(layer,channel) K/V mean/std (per-head mean trick gate) ===
// #135 pooled bins across heads+layers, which cancels per-head DC offsets (the TorQuant-cert
// pooled-centering trap). This probe keys channel stats by (kv, layer, channel) so per-head
// means survive, and accumulates PRE-norm PRE-rotation raw values: subtracting a per-head mean
// at encode is softmax-neutral for K only when done in the raw domain (post-norm the missing
// term picks up each token's group norm and stops being a uniform logit shift).
// Enabled by TURBO_PFHEAD_DUMP=<path> during InnerQ calibration (TURBO_INNERQ=1, -ctk/-ctv turbo3).
#define PFHEAD_MAX_L GGML_TURBO_MEANSUB_MAX_L
#define PFHEAD_MAX_C GGML_TURBO_MEANSUB_MAX_C
static __device__ float * d_pfhead_sum = nullptr;        // [2][PFHEAD_MAX_L][PFHEAD_MAX_C] kv-major
static __device__ float * d_pfhead_sq  = nullptr;
static __device__ int   * d_pfhead_cnt = nullptr;        // [2][PFHEAD_MAX_L] row counts
// NOTE: the layer index is passed as a KERNEL ARGUMENT (pf_layer), never a device symbol —
// a per-launch symbol write races with queued kernels on the non-blocking compute stream
// and misattributes samples across layers (discovered 2026-06-12: l63 absorbed 8x rows).

// Forward declaration: fattn compilation unit has its own copy of inverse scales
extern void turbo_innerq_update_fattn_scales(const float * scale_inv);
extern void turbo_innerq_init_fattn();
extern void turbo_q_calibrate_init();
extern void turbo_q_calibrate_finalize();

// TCQ error dump: save post-FWHT normalized values and output symbols for autocorrelation analysis
static __device__ float   * d_tcq_dump_x_buf   = nullptr; // [max_groups][128] original values
static __device__ uint8_t * d_tcq_dump_out_buf  = nullptr; // [max_groups][128] output symbols
static __device__ int       d_tcq_dump_max      = 0;       // max groups to dump (0 = disabled)

// === Post-FWHT data extraction for empirical codebook computation ===
// Enabled by TURBO_EXTRACT=<max_samples> env var (e.g. TURBO_EXTRACT=2000000)
// Dumps post-rotation normalized values to /tmp/turbo_postrot.bin (float32)
// Device-visible extraction state
static __device__ float * d_extract_buf_ptr = nullptr;
static __device__ int   * d_extract_pos_ptr = nullptr;
static __device__ int     d_extract_max_val = 0;
// Optional per-record tag (layer*1000 + kvsel*100 + group), -1 = untagged source.
// Parallel file /tmp/turbo_postrot_tags.bin, one int32 per 128-float record.
static __device__ int   * d_extract_tag_ptr = nullptr;
// TURBO_EXTRACT_STRIDE=N keeps every Nth record so the corpus spans more text
// (default 1 = old behavior: buffer fills within the first prefill chunk).
static __device__ int   * d_extract_seen_ptr = nullptr;
static __device__ int     d_extract_stride_val = 1;

// Host-side management
static float * h_extract_gpu_buf = nullptr;
static int   * h_extract_gpu_tags = nullptr;
static int   * h_extract_gpu_pos = nullptr;
static int   * h_extract_gpu_seen = nullptr;
static int     h_extract_max = 0;
static int     h_extract_state = 0;  // 0=uninit, 1=collecting, 2=done
static std::once_flag h_extract_init_flag;
static std::mutex     h_extract_check_mutex;

static void turbo_extract_init(int max_samples) {
	int cur_device;
	cudaGetDevice(&cur_device);
	int device_count;
	cudaGetDeviceCount(&device_count);
	cudaMalloc(&h_extract_gpu_buf, (size_t)max_samples * sizeof(float));
	cudaMalloc(&h_extract_gpu_tags, (size_t)(max_samples / 128) * sizeof(int));
	cudaMalloc(&h_extract_gpu_pos, sizeof(int));
	cudaMalloc(&h_extract_gpu_seen, sizeof(int));
	int zero = 0;
	cudaMemcpy(h_extract_gpu_pos, &zero, sizeof(int), cudaMemcpyHostToDevice);
	cudaMemcpy(h_extract_gpu_seen, &zero, sizeof(int), cudaMemcpyHostToDevice);
	const char * stride_env = getenv("TURBO_EXTRACT_STRIDE");
	int stride = stride_env ? atoi(stride_env) : 1;
	if (stride < 1) stride = 1;
	for (int id = 0; id < device_count; id++) {
		cudaSetDevice(id);
		cudaMemcpyToSymbol(d_extract_buf_ptr, &h_extract_gpu_buf, sizeof(float *));
		cudaMemcpyToSymbol(d_extract_tag_ptr, &h_extract_gpu_tags, sizeof(int *));
		cudaMemcpyToSymbol(d_extract_pos_ptr, &h_extract_gpu_pos, sizeof(int *));
		cudaMemcpyToSymbol(d_extract_seen_ptr, &h_extract_gpu_seen, sizeof(int *));
		cudaMemcpyToSymbol(d_extract_stride_val, &stride, sizeof(int));
		cudaMemcpyToSymbol(d_extract_max_val, &max_samples, sizeof(int));
		if (id != cur_device) {
			cudaDeviceEnablePeerAccess(cur_device, 0);
		}
	}
	cudaSetDevice(cur_device);
	h_extract_max = max_samples;
	h_extract_state = 1;
	fprintf(stderr, "TURBO_EXTRACT: collecting up to %d post-rotation samples\n", max_samples);
}

static void turbo_extract_check_done() {
	if (h_extract_state != 1) return;
	int pos;
	cudaMemcpy(&pos, h_extract_gpu_pos, sizeof(int), cudaMemcpyDeviceToHost);
	if (pos < h_extract_max) return;
	// Buffer full — dump to disk
	if (pos > h_extract_max) pos = h_extract_max;
	float * host_buf = (float *)malloc((size_t)pos * sizeof(float));
	cudaMemcpy(host_buf, h_extract_gpu_buf, (size_t)pos * sizeof(float), cudaMemcpyDeviceToHost);
	const char * path = "/tmp/turbo_postrot.bin";
	FILE * fp = fopen(path, "wb");
	if (fp) {
		fwrite(host_buf, sizeof(float), pos, fp);
		fclose(fp);
		fprintf(stderr, "TURBO_EXTRACT: wrote %d samples to %s (%.1f MB)\n",
				pos, path, (float)pos * sizeof(float) / (1024*1024));
	}
	free(host_buf);
	{
		const int n_rec = pos / 128;
		int * tag_buf = (int *)malloc((size_t)n_rec * sizeof(int));
		cudaMemcpy(tag_buf, h_extract_gpu_tags, (size_t)n_rec * sizeof(int), cudaMemcpyDeviceToHost);
		FILE * tfp = fopen("/tmp/turbo_postrot_tags.bin", "wb");
		if (tfp) {
			fwrite(tag_buf, sizeof(int), n_rec, tfp);
			fclose(tfp);
			fprintf(stderr, "TURBO_EXTRACT: wrote %d tags to /tmp/turbo_postrot_tags.bin\n", n_rec);
		}
		free(tag_buf);
	}
	// Disable extraction (set device pointers to null) on all devices
	float * null_ptr = nullptr;
	int   * null_iptr = nullptr;
	int     zero_max = 0;
	int cur_dev;
	cudaGetDevice(&cur_dev);
	int dev_count;
	cudaGetDeviceCount(&dev_count);
	for (int id = 0; id < dev_count; id++) {
		cudaSetDevice(id);
		cudaMemcpyToSymbol(d_extract_buf_ptr, &null_ptr, sizeof(float *));
		cudaMemcpyToSymbol(d_extract_tag_ptr, &null_iptr, sizeof(int *));
		cudaMemcpyToSymbol(d_extract_pos_ptr, &null_iptr, sizeof(int *));
		cudaMemcpyToSymbol(d_extract_seen_ptr, &null_iptr, sizeof(int *));
		cudaMemcpyToSymbol(d_extract_max_val, &zero_max, sizeof(int));
	}
	cudaSetDevice(cur_dev);
	cudaFree(h_extract_gpu_buf); h_extract_gpu_buf = nullptr;
	cudaFree(h_extract_gpu_tags); h_extract_gpu_tags = nullptr;
	cudaFree(h_extract_gpu_pos); h_extract_gpu_pos = nullptr;
	cudaFree(h_extract_gpu_seen); h_extract_gpu_seen = nullptr;
	h_extract_state = 2;
	// Also finalize Q² calibration if running
	turbo_q_calibrate_finalize();
}

// Device-side: append 128 post-rotation values to extraction buffer
static __device__ void turbo_extract_append(const float * x, int tag = -1) {
	if (!d_extract_buf_ptr || !d_extract_pos_ptr) return;
	if (d_extract_stride_val > 1 && d_extract_seen_ptr) {
		if (atomicAdd(d_extract_seen_ptr, 1) % d_extract_stride_val != 0) return;
	}
	int base = atomicAdd(d_extract_pos_ptr, 128);
	if (base + 128 <= d_extract_max_val) {
		for (int j = 0; j < 128; j++) d_extract_buf_ptr[base + j] = x[j];
		if (d_extract_tag_ptr) d_extract_tag_ptr[base / 128] = tag;
	}
}

// Host-side init: set identity scales, zero accumulators (all devices)
static void turbo_innerq_init() {
    float ones[128];
    for (int i = 0; i < 128; i++) ones[i] = 1.0f;
    float zeros[128] = {};
    int zero = 0;
    int cur_device;
    cudaGetDevice(&cur_device);
    int device_count;
    cudaGetDeviceCount(&device_count);
    for (int id = 0; id < device_count; id++) {
        cudaSetDevice(id);
        cudaMemcpyToSymbol(d_innerq_channel_scale, ones, sizeof(ones));
        cudaMemcpyToSymbol(d_innerq_channel_scale_inv, ones, sizeof(ones));
        cudaMemcpyToSymbol(d_innerq_channel_sq, zeros, sizeof(zeros));
        cudaMemcpyToSymbol(d_innerq_channel_max, zeros, sizeof(zeros));
        cudaMemcpyToSymbol(d_innerq_count, &zero, sizeof(zero));
        cudaMemcpyToSymbol(d_innerq_calibrate, &zero, sizeof(zero));
        cudaMemcpyToSymbol(d_innerq_is_k, &zero, sizeof(zero));
        cudaMemcpyToSymbol(d_postfwht_bin_sum, zeros, sizeof(zeros));
        cudaMemcpyToSymbol(d_postfwht_bin_sq, zeros, sizeof(zeros));
        cudaMemcpyToSymbol(d_postfwht_count, &zero, sizeof(zero));
    }
    cudaSetDevice(cur_device);
    turbo_innerq_init_fattn();
    turbo_q_calibrate_init();
}

// Host-side: set K/V flag before kernel launch (called from set-rows.cu)
static void turbo_innerq_set_is_k(int is_k) {
    cudaMemcpyToSymbol(d_innerq_is_k, &is_k, sizeof(int));
}

// PFHEAD probe host state (current device only — probe runs are single-GPU)
static float * h_pfhead_sum_ptr = nullptr;
static float * h_pfhead_sq_ptr  = nullptr;
static int   * h_pfhead_cnt_ptr = nullptr;

// Host-side: allocate + arm the PFHEAD probe if TURBO_PFHEAD_DUMP is set
static void turbo_pfhead_start() {
    const char * path = getenv("TURBO_PFHEAD_DUMP");
    if (!path || !path[0] || h_pfhead_sum_ptr) return;
    const size_t n = (size_t) 2 * PFHEAD_MAX_L * PFHEAD_MAX_C;
    cudaMalloc(&h_pfhead_sum_ptr, n * sizeof(float));
    cudaMalloc(&h_pfhead_sq_ptr,  n * sizeof(float));
    cudaMalloc(&h_pfhead_cnt_ptr, 2 * PFHEAD_MAX_L * sizeof(int));
    cudaMemset(h_pfhead_sum_ptr, 0, n * sizeof(float));
    cudaMemset(h_pfhead_sq_ptr,  0, n * sizeof(float));
    cudaMemset(h_pfhead_cnt_ptr, 0, 2 * PFHEAD_MAX_L * sizeof(int));
    cudaMemcpyToSymbol(d_pfhead_sum, &h_pfhead_sum_ptr, sizeof(h_pfhead_sum_ptr));
    cudaMemcpyToSymbol(d_pfhead_sq,  &h_pfhead_sq_ptr,  sizeof(h_pfhead_sq_ptr));
    cudaMemcpyToSymbol(d_pfhead_cnt, &h_pfhead_cnt_ptr, sizeof(h_pfhead_cnt_ptr));
    fprintf(stderr, "PFHEAD probe: armed, raw per-(layer,channel) K/V stats -> %s\n", path);
}

// === K-mean subtraction (per-head mean trick, K-only) ===
// TURBO_KMEAN_SUB=<PFH1 dump> loads per-(layer,channel) raw K means (sum/cnt, kv=0 slab) and
// subtracts them from K at encode, PRE-norm PRE-rotation. No decode change needed: the missing
// q·mu term is a per-head constant across positions, so softmax is shift-invariant to it.
// Channels from layers with cnt<100 get mu=0 (no-op). V is NOT subtracted (V means survive the
// weighted sum and would need a decode add-back).
static float * h_kmean_dev[GGML_CUDA_MAX_DEVICES][GGML_TURBO_MEANSUB_MAX_MODELS] = {};
static std::atomic<bool> h_kmean_checked[GGML_CUDA_MAX_DEVICES][GGML_TURBO_MEANSUB_MAX_MODELS] = {};
// Dense source slabs are immutable and model-keyed. Serialize first use across devices/models;
// CUDA pointers remain cached independently for each pair.
static std::mutex h_kmean_mutex;
static float * h_vmean_dev[GGML_CUDA_MAX_DEVICES][GGML_TURBO_MEANSUB_MAX_MODELS] = {};
static std::atomic<bool> h_vmean_checked[GGML_CUDA_MAX_DEVICES][GGML_TURBO_MEANSUB_MAX_MODELS] = {};
static std::mutex h_vmean_mutex;

static float * turbo_meansub_upload(int device, cudaStream_t stream, const float * host, size_t bytes) {
    ggml_cuda_set_device(device);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    cudaStreamCaptureStatus capture_status;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
    GGML_ASSERT(capture_status == cudaStreamCaptureStatusNone);
#endif

    float * dev = nullptr;
    CUDA_CHECK(cudaMalloc(&dev, bytes));
    CUDA_CHECK(cudaMemcpyAsync(dev, host, bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return dev;
}

// Shared PFH1 mean-table loader. kvsel: 0 = K slab (TURBO_KMEAN_SUB), 1 = V slab
// (TURBO_VMEAN_SUB; encode half of the V tap — the graph-level add restores mu_V at decode).
static float * turbo_meansub_load(
        int device, cudaStream_t stream, int model_id, int kvsel, const char * env_name) {
    if (getenv("TURBO_MEANSUB_OFF")) return nullptr;   // explicit disable (A/B + opt-out)
    if (model_id < 0 || model_id >= GGML_TURBO_MEANSUB_MAX_MODELS) return nullptr;
    const char * path = getenv(env_name);
    if (!path || !path[0]) {
        // No env override -> use the binary-baked per-architecture means (tap default-on).
        int bL = 0, bC = 0, blive = 0;
        const float * baked = ggml_turbo_meansub_table(model_id, kvsel, &bL, &bC, &blive);
        if (baked && bL == PFHEAD_MAX_L && bC == PFHEAD_MAX_C && blive > 0) {
            const size_t nk = (size_t) PFHEAD_MAX_L * PFHEAD_MAX_C;
            float * dev = turbo_meansub_upload(device, stream, baked, nk * sizeof(float));
            fprintf(stderr, "TURBO meansub (device %d): %s-mean BAKED table (%d live layers)\n",
                    device, kvsel == 0 ? "K" : "V", blive);
            return dev;
        }
        return nullptr;
    }
    FILE * f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "%s: cannot open %s\n", env_name, path); return nullptr; }
    int32_t hdr[4];
    const size_t n = (size_t) 2 * PFHEAD_MAX_L * PFHEAD_MAX_C;
    if (fread(hdr, sizeof(int32_t), 4, f) != 4 || hdr[0] != 0x50464831 ||
        hdr[1] != 2 || hdr[2] != PFHEAD_MAX_L || hdr[3] != PFHEAD_MAX_C) {
        fprintf(stderr, "%s: bad header in %s\n", env_name, path); fclose(f); return nullptr;
    }
    const size_t nk = (size_t) PFHEAD_MAX_L * PFHEAD_MAX_C;
    float * sums = (float *) malloc(nk * sizeof(float));
    int   * cnts = (int *)   malloc(2 * PFHEAD_MAX_L * sizeof(int));
    bool ok = fseek(f, (long) (16 + (size_t) kvsel * nk * sizeof(float)), SEEK_SET) == 0 &&
              fread(sums, sizeof(float), nk, f) == nk &&
              fseek(f, (long) (16 + 2 * n * sizeof(float)), SEEK_SET) == 0 &&
              fread(cnts, sizeof(int), 2 * PFHEAD_MAX_L, f) == (size_t) 2 * PFHEAD_MAX_L;
    fclose(f);
    if (!ok) { fprintf(stderr, "%s: short read in %s\n", env_name, path); free(sums); free(cnts); return nullptr; }
    float * mu = (float *) calloc(nk, sizeof(float));
    int layers_live = 0;
    for (int l = 0; l < PFHEAD_MAX_L; l++) {
        const int c = cnts[kvsel * PFHEAD_MAX_L + l];
        if (c < 100) continue;
        layers_live++;
        for (int j = 0; j < PFHEAD_MAX_C; j++) {
            mu[(size_t) l * PFHEAD_MAX_C + j] = sums[(size_t) l * PFHEAD_MAX_C + j] / c;
        }
    }
    free(sums); free(cnts);
    float * dev = turbo_meansub_upload(device, stream, mu, nk * sizeof(float));
    free(mu);
    fprintf(stderr, "%s (device %d): %s-mean table loaded from %s (%d live layers)\n",
            env_name, device, kvsel == 0 ? "K" : "V", path, layers_live);
    return dev;
}

// Set true (around a set_rows call) to suppress the encode mean-sub tap. Used by the VBR transcode
// re-encode: its f32 input is already in stored domain (V - mu_V), so re-subtracting mu would double
// it. Defined in set-rows.cu; shared so the choke-point lookups below see it across TUs.
extern bool g_turbo_meansub_suppress;

static float * turbo_kmean_table(int device, cudaStream_t stream, int model_id) {
    if (g_turbo_meansub_suppress) return nullptr;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES ||
            model_id < 0 || model_id >= GGML_TURBO_MEANSUB_MAX_MODELS) return nullptr;
    if (h_kmean_checked[device][model_id].load(std::memory_order_acquire)) return h_kmean_dev[device][model_id];
    std::lock_guard<std::mutex> lock(h_kmean_mutex);
    if (!h_kmean_checked[device][model_id].load(std::memory_order_relaxed)) {
        h_kmean_dev[device][model_id] = turbo_meansub_load(device, stream, model_id, 0, "TURBO_KMEAN_SUB");
        h_kmean_checked[device][model_id].store(true, std::memory_order_release);
    }
    return h_kmean_dev[device][model_id];
}

static float * turbo_vmean_table_enc(int device, cudaStream_t stream, int model_id) {
    if (g_turbo_meansub_suppress) return nullptr;
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES ||
            model_id < 0 || model_id >= GGML_TURBO_MEANSUB_MAX_MODELS) return nullptr;
    if (h_vmean_checked[device][model_id].load(std::memory_order_acquire)) return h_vmean_dev[device][model_id];
    std::lock_guard<std::mutex> lock(h_vmean_mutex);
    if (!h_vmean_checked[device][model_id].load(std::memory_order_relaxed)) {
        h_vmean_dev[device][model_id] = turbo_meansub_load(device, stream, model_id, 1, "TURBO_VMEAN_SUB");
        h_vmean_checked[device][model_id].store(true, std::memory_order_release);
    }
    return h_vmean_dev[device][model_id];
}

// Host-side: copy back + write the PFHEAD dump (PFH1: hdr, sums, sqs, counts)
static void turbo_pfhead_dump() {
    if (!h_pfhead_sum_ptr) return;
    cudaDeviceSynchronize();   // drain in-flight set_rows kernels before reading accumulators
    const char * path = getenv("TURBO_PFHEAD_DUMP");
    const size_t n = (size_t) 2 * PFHEAD_MAX_L * PFHEAD_MAX_C;
    float * sum = (float *) malloc(n * sizeof(float));
    float * sq  = (float *) malloc(n * sizeof(float));
    int   * cnt = (int *)   malloc(2 * PFHEAD_MAX_L * sizeof(int));
    cudaMemcpy(sum, h_pfhead_sum_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(sq,  h_pfhead_sq_ptr,  n * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnt, h_pfhead_cnt_ptr, 2 * PFHEAD_MAX_L * sizeof(int), cudaMemcpyDeviceToHost);
    FILE * f = fopen(path, "wb");
    if (f) {
        const int32_t hdr[4] = { 0x50464831 /*PFH1*/, 2, PFHEAD_MAX_L, PFHEAD_MAX_C };
        fwrite(hdr, sizeof(int32_t), 4, f);
        fwrite(sum, sizeof(float), n, f);
        fwrite(sq,  sizeof(float), n, f);
        fwrite(cnt, sizeof(int), 2 * PFHEAD_MAX_L, f);
        fclose(f);
        int layers_seen = 0;
        long total_rows = 0;
        for (int l = 0; l < PFHEAD_MAX_L; l++) {
            if (cnt[l] > 0) { layers_seen++; total_rows += cnt[l]; }
        }
        fprintf(stderr, "PFHEAD probe: wrote %s (%d K layers seen, %ld K rows)\n", path, layers_seen, total_rows);
    } else {
        fprintf(stderr, "PFHEAD probe: FAILED to open %s\n", path);
    }
    free(sum); free(sq); free(cnt);
}

// Host-side: enable calibration mode (all devices)
static void turbo_innerq_start_calibration() {
    float zeros[128] = {};
    int zero = 0, one = 1;
    int cur_device;
    cudaGetDevice(&cur_device);
    int device_count;
    cudaGetDeviceCount(&device_count);
    for (int id = 0; id < device_count; id++) {
        cudaSetDevice(id);
        cudaMemcpyToSymbol(d_innerq_channel_sq, zeros, sizeof(zeros));
        cudaMemcpyToSymbol(d_innerq_channel_max, zeros, sizeof(zeros));
        cudaMemcpyToSymbol(d_innerq_count, &zero, sizeof(zero));
        cudaMemcpyToSymbol(d_postfwht_bin_sum, zeros, sizeof(zeros));
        cudaMemcpyToSymbol(d_postfwht_bin_sq, zeros, sizeof(zeros));
        cudaMemcpyToSymbol(d_postfwht_count, &zero, sizeof(zero));
        cudaMemcpyToSymbol(d_innerq_calibrate, &one, sizeof(one));
    }
    cudaSetDevice(cur_device);
    turbo_pfhead_start();
}

// Host-side: finalize calibration — compute scales from accumulated stats
static void turbo_innerq_finalize_calibration() {
    int cur_device;
    cudaGetDevice(&cur_device);
    int device_count;
    cudaGetDeviceCount(&device_count);

    int zero = 0;
    for (int id = 0; id < device_count; id++) {
        cudaSetDevice(id);
        cudaMemcpyToSymbol(d_innerq_calibrate, &zero, sizeof(zero));
    }
    cudaSetDevice(cur_device);

    float sq[128], ch_max[128];
    int count;
    cudaMemcpyFromSymbol(sq, d_innerq_channel_sq, sizeof(sq));
    cudaMemcpyFromSymbol(ch_max, d_innerq_channel_max, sizeof(ch_max));
    cudaMemcpyFromSymbol(&count, d_innerq_count, sizeof(count));

    // Track B probe (#135): report post-FWHT per-bin std imbalance + DC offset (K-only).
    // Flat std (~<1.3x) + zero-mean => KVarN's per-channel machinery (Sinkhorn + affine zp) is null here.
    {
        float pf_sum[128], pf_sq[128];
        int pf_count = 0;
        cudaMemcpyFromSymbol(pf_sum, d_postfwht_bin_sum, sizeof(pf_sum));
        cudaMemcpyFromSymbol(pf_sq, d_postfwht_bin_sq, sizeof(pf_sq));
        cudaMemcpyFromSymbol(&pf_count, d_postfwht_count, sizeof(pf_count));
        if (pf_count > 0) {
            float std_min = 1e30f, std_max = 0.0f, std_sum = 0.0f;
            float max_abs_mean = 0.0f, bin0_mean = 0.0f, bin0_std = 0.0f;
            int imax = -1;
            for (int j = 0; j < 128; j++) {
                float mean = pf_sum[j] / pf_count;
                float ex2  = pf_sq[j] / pf_count;
                float var  = ex2 - mean * mean;
                float sd   = var > 0.0f ? sqrtf(var) : 0.0f;
                std_sum += sd;
                if (sd < std_min) std_min = sd;
                if (sd > std_max) { std_max = sd; imax = j; }
                if (fabsf(mean) > max_abs_mean) max_abs_mean = fabsf(mean);
                if (j == 0) { bin0_mean = mean; bin0_std = sd; }
            }
            float mean_std = std_sum / 128.0f;
            float std_ratio = std_min > 1e-12f ? std_max / std_min : 0.0f;
            fprintf(stderr,
                "PostFWHT probe (#135, K-only, %d groups): per-bin std min=%.5f max=%.5f mean=%.5f "
                "RATIO=%.3f (max bin=%d) | max|mean|=%.5f (vs mean_std %.5f) | bin0 mean=%.5f std=%.5f\n",
                pf_count, std_min, std_max, mean_std, std_ratio, imax,
                max_abs_mean, mean_std, bin0_mean, bin0_std);
        }
    }

    turbo_pfhead_dump();

    if (count == 0) return;

    // Mode: 0=RMS-based (default), 1=max-based (paper's formula: sqrt(max|K_i|))
    static const char * mode_env = getenv("TURBO_INNERQ_MODE");
    int mode = mode_env ? atoi(mode_env) : 0;

    static const char * strength_env = getenv("TURBO_INNERQ_STRENGTH");
    float strength = strength_env ? atof(strength_env) : 0.5f;
    float max_clamp = 2.0f;

    float scale[128], scale_inv[128];
    float max_ratio = 1.0f;

    if (mode == 1) {
        // Paper's formula: scale[i] = 1/sqrt(max(|K_{:,i}|))
        // This normalizes each channel so its max value becomes sqrt(max_val)
        fprintf(stderr, "InnerQ mode=1 (paper's max-based formula)\n");
        for (int i = 0; i < 128; i++) {
            if (ch_max[i] > 1e-10f) {
                float s = 1.0f / sqrtf(ch_max[i]);
                // Normalize so mean scale = 1 (preserve overall magnitude)
                scale[i] = s;
            } else {
                scale[i] = 1.0f;
            }
        }
        // Normalize scales to have geometric mean ≈ 1
        float log_sum = 0.0f;
        for (int i = 0; i < 128; i++) log_sum += logf(scale[i]);
        float geo_mean = expf(log_sum / 128.0f);
        for (int i = 0; i < 128; i++) {
            scale[i] /= geo_mean;
            if (scale[i] > max_clamp) scale[i] = max_clamp;
            if (scale[i] < 1.0f / max_clamp) scale[i] = 1.0f / max_clamp;
            scale_inv[i] = 1.0f / scale[i];
            float ratio = fmaxf(scale[i], 1.0f / scale[i]);
            if (ratio > max_ratio) max_ratio = ratio;
        }
    } else {
        // RMS-based: scale = (mean_rms/channel_rms)^strength
        float total_rms = 0.0f;
        float channel_rms[128];
        for (int i = 0; i < 128; i++) {
            channel_rms[i] = sqrtf(sq[i] / count);
            total_rms += channel_rms[i];
        }
        float mean_rms = total_rms / 128.0f;

        for (int i = 0; i < 128; i++) {
            if (channel_rms[i] > 1e-10f) {
                float raw = mean_rms / channel_rms[i];
                float s = powf(raw, strength);
                if (s > max_clamp) s = max_clamp;
                if (s < 1.0f / max_clamp) s = 1.0f / max_clamp;
                scale[i] = s;
                scale_inv[i] = 1.0f / s;
            } else {
                scale[i] = 1.0f;
                scale_inv[i] = 1.0f;
            }
            float ratio = fmaxf(scale[i], 1.0f / scale[i]);
            if (ratio > max_ratio) max_ratio = ratio;
        }
    }

    fprintf(stderr, "InnerQ calibration: %d tokens, mode=%d, strength=%.2f, max scale ratio: %.3f (clamped to %.1f)\n",
            count, mode, strength, max_ratio, max_clamp);

    // Fail-loud (2026-07-05 audit): the cross-TU scale push reaches set-rows.cu + fattn.cu only.
    // The fused-MMA template TUs and any other decode instantiations keep their compile-time
    // identity copies — the fattn-common.cuh promise to "gate the fused turbo1_tcq path off if
    // calibration is ever revived" was never implemented. Until it is, armed non-identity scales
    // make fused turbo1_tcq decode silently wrong (identity inv-scale on scaled-domain K).
    if (max_ratio >= 1.2f) {
        // (defined in set-rows.cu)
        extern bool g_turbo_innerq_calibrated;
        // the fused turbo1_tcq decode path is NOT scale-aware (per-TU symbol never updated);
        // g_turbo_innerq_calibrated makes the fattn dispatch route turbo1_tcq off the fused
        // path onto the materialize path (which uses the pushed scales) while calibrated
        g_turbo_innerq_calibrated = true;
        fprintf(stderr, "InnerQ: non-identity scales armed — turbo1_tcq decode will use the "
                "materialize path instead of the fused kernel (fused is not scale-aware)\n");
    }

    // Auto-detect: if channels are already well-balanced, InnerQ won't help — skip.
    // TURBO_INNERQ_FORCE=1 bypasses this PPL-era heuristic so low-strength scales
    // (e.g. strength 0.2 → ratio<1.2) can be measured on KLD/hazard/trajectory.
    static const char * force_env = getenv("TURBO_INNERQ_FORCE");
    bool force = force_env && atoi(force_env) > 0;
    if (max_ratio < 1.2f && !force) {
        fprintf(stderr, "InnerQ: max ratio %.3f < 1.2 — channels already balanced, disabling (would hurt quality)\n", max_ratio);
        float ones[128];
        for (int i = 0; i < 128; i++) ones[i] = 1.0f;
        for (int id = 0; id < device_count; id++) {
            cudaSetDevice(id);
            cudaMemcpyToSymbol(d_innerq_channel_scale, ones, sizeof(ones));
            cudaMemcpyToSymbol(d_innerq_channel_scale_inv, ones, sizeof(ones));
        }
        cudaSetDevice(cur_device);
        turbo_innerq_update_fattn_scales(ones);
        return;
    }

    // Print top-5 most affected channels
    float scale_copy[128];
    for (int i = 0; i < 128; i++) scale_copy[i] = scale[i];
    for (int k = 0; k < 5; k++) {
        float best = 0; int best_i = -1;
        for (int i = 0; i < 128; i++) {
            float r = fabsf(logf(scale_copy[i]));
            if (r > best) { best = r; best_i = i; }
        }
        if (best_i >= 0) {
            fprintf(stderr, "  channel %d: scale=%.4f (max=%.6f, rms=%.6f)\n",
                    best_i, scale[best_i], ch_max[best_i], sqrtf(sq[best_i] / count));
            scale_copy[best_i] = 1.0f; // mark as printed
        }
    }

    for (int id = 0; id < device_count; id++) {
        cudaSetDevice(id);
        cudaMemcpyToSymbol(d_innerq_channel_scale, scale, sizeof(scale));
        cudaMemcpyToSymbol(d_innerq_channel_scale_inv, scale_inv, sizeof(scale_inv));
    }
    cudaSetDevice(cur_device);
    turbo_innerq_update_fattn_scales(scale_inv);
}

// === Shared constants ===
#if TURBO3_SKEW_EXP == 1
// data-retrained symmetric Lloyd-8 (pooled 27B post-FWHT K+V rows, cert_dump_27b)
static __constant__ float d_turbo_centroids_3bit[8] = {
    -0.187204f, -0.117719f, -0.066485f, -0.021602f,
     0.021602f,  0.066485f,  0.117719f,  0.187204f
};
static __constant__ float d_turbo_mid_3bit[7] = {
    -0.152461f, -0.092102f, -0.044044f, 0.0f, 0.044044f, 0.092102f, 0.152461f
};
#elif TURBO3_SKEW_EXP == 2
// skew-sign-aligned asymmetric Lloyd-8 (same calibration, coords aligned by ss tables below)
static __constant__ float d_turbo_centroids_3bit[8] = {
    -0.186344f, -0.117092f, -0.065915f, -0.021100f,
     0.022043f,  0.066992f,  0.118394f,  0.188239f
};
static __constant__ float d_turbo_mid_3bit[7] = {
    -0.151718f, -0.091504f, -0.043508f, 0.000471f, 0.044518f, 0.092693f, 0.153316f
};
#else // 0 = stock, 3 = oracle (stock book, variant-2 code paths)
static __constant__ float d_turbo_centroids_3bit[8] = {
    -0.190685f, -0.117832f, -0.065717f, -0.021460f,
     0.021460f,  0.065717f,  0.117832f,  0.190685f
};
static __constant__ float d_turbo_mid_3bit[7] = {
    -0.154259f, -0.091775f, -0.043589f, 0.0f, 0.043589f, 0.091775f, 0.154259f
};
#endif
#if TURBO3_SKEW_EXP == 2
// per-side global skew signs: sign of median train-split skew per post-FWHT coordinate
static __constant__ float d_turbo3_ss_k[128] = {
    -1,+1,+1,+1,-1,+1,-1,-1,-1,+1,-1,+1,+1,-1,-1,+1,-1,-1,+1,+1,+1,-1,-1,+1,+1,-1,-1,-1,+1,-1,+1,-1,
    -1,+1,-1,-1,+1,+1,+1,+1,+1,+1,+1,+1,-1,+1,+1,+1,-1,-1,+1,-1,+1,+1,-1,-1,+1,-1,-1,-1,-1,-1,-1,-1,
    +1,-1,-1,+1,-1,-1,-1,+1,+1,+1,-1,-1,-1,-1,+1,+1,-1,-1,-1,-1,+1,+1,-1,+1,-1,-1,+1,-1,-1,-1,-1,-1,
    -1,-1,+1,-1,+1,+1,-1,+1,-1,+1,-1,-1,-1,+1,-1,+1,+1,+1,-1,+1,-1,+1,+1,+1,+1,+1,+1,+1,-1,+1,+1,-1};
static __constant__ float d_turbo3_ss_v[128] = {
    +1,+1,-1,+1,-1,-1,+1,+1,-1,-1,+1,+1,+1,+1,-1,+1,+1,+1,-1,+1,-1,+1,-1,-1,+1,+1,-1,-1,-1,+1,+1,+1,
    +1,-1,+1,-1,+1,+1,-1,-1,-1,-1,-1,-1,-1,-1,+1,-1,-1,-1,-1,+1,+1,+1,+1,-1,+1,-1,+1,+1,-1,+1,+1,-1,
    -1,-1,+1,+1,-1,+1,-1,+1,+1,-1,-1,+1,-1,-1,-1,+1,-1,-1,+1,+1,-1,-1,-1,+1,-1,+1,-1,-1,+1,+1,+1,-1,
    -1,+1,-1,-1,-1,-1,+1,-1,+1,+1,+1,+1,-1,-1,-1,+1,+1,-1,+1,+1,-1,-1,+1,-1,-1,+1,+1,-1,+1,-1,-1,-1};
#elif TURBO3_SKEW_EXP == 3
static __constant__ float d_turbo3_ss_k[128] = {
    +1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,
    +1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,
    +1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,
    +1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1};
static __constant__ float d_turbo3_ss_v[128] = {
    +1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,
    +1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,
    +1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,
    +1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1,+1};
#endif

// === TURBO2: 2-bit codebook (Lloyd-Max for N(0, 1/128)) ===
static __constant__ float d_turbo_centroids_2bit[4] = {
    -0.133462f, -0.039994f, 0.039994f, 0.133462f
};
static __constant__ float d_turbo_mid_2bit[3] = {
    -0.086728f, 0.0f, 0.086728f
};

// === TURBO4: 4-bit codebook (Lloyd-Max for N(0, 1/sqrt(128))) ===
static __constant__ float d_turbo_centroids_4bit[16] = {
    -0.241556f, -0.182907f, -0.143047f, -0.111065f,
    -0.083317f, -0.058069f, -0.034311f, -0.011353f,
     0.011353f,  0.034311f,  0.058069f,  0.083317f,
     0.111065f,  0.143047f,  0.182907f,  0.241556f,
};
static __constant__ float d_turbo_mid_4bit[15] = {
    -0.212232f, -0.162977f, -0.127056f, -0.097191f, -0.070693f,
    -0.046190f, -0.022832f,  0.000000f,  0.022832f,  0.046190f,
     0.070693f,  0.097191f,  0.127056f,  0.162977f,  0.212232f,
};

// Runtime vanilla-book override (encode-side twin of turbo_vanilla_cb_load_fattn; see
// fattn-common.cuh). Overriding turbo8 also arms d_turbo8_cb_override: the stock encoder is
// a uniform-grid round which never consults the book, so a companded book switches encode to
// a binary search over d_turbo_mid_8bit.
static __constant__ float d_turbo_mid_8bit[255] = {};
static __constant__ int   d_turbo8_cb_override = 0;

// === TURBO8: 8-bit codebook (uniform grid centroid[i]=(i-127.5)/127.5 in [-1,1]; per-block absmax scale in norm) ===
static __constant__ float d_turbo_centroids_8bit[256] = {
    -1.00000000f, -0.99215686f, -0.98431373f, -0.97647059f, -0.96862745f, -0.96078431f, -0.95294118f, -0.94509804f,
    -0.93725490f, -0.92941176f, -0.92156863f, -0.91372549f, -0.90588235f, -0.89803922f, -0.89019608f, -0.88235294f,
    -0.87450980f, -0.86666667f, -0.85882353f, -0.85098039f, -0.84313725f, -0.83529412f, -0.82745098f, -0.81960784f,
    -0.81176471f, -0.80392157f, -0.79607843f, -0.78823529f, -0.78039216f, -0.77254902f, -0.76470588f, -0.75686275f,
    -0.74901961f, -0.74117647f, -0.73333333f, -0.72549020f, -0.71764706f, -0.70980392f, -0.70196078f, -0.69411765f,
    -0.68627451f, -0.67843137f, -0.67058824f, -0.66274510f, -0.65490196f, -0.64705882f, -0.63921569f, -0.63137255f,
    -0.62352941f, -0.61568627f, -0.60784314f, -0.60000000f, -0.59215686f, -0.58431373f, -0.57647059f, -0.56862745f,
    -0.56078431f, -0.55294118f, -0.54509804f, -0.53725490f, -0.52941176f, -0.52156863f, -0.51372549f, -0.50588235f,
    -0.49803922f, -0.49019608f, -0.48235294f, -0.47450980f, -0.46666667f, -0.45882353f, -0.45098039f, -0.44313725f,
    -0.43529412f, -0.42745098f, -0.41960784f, -0.41176471f, -0.40392157f, -0.39607843f, -0.38823529f, -0.38039216f,
    -0.37254902f, -0.36470588f, -0.35686275f, -0.34901961f, -0.34117647f, -0.33333333f, -0.32549020f, -0.31764706f,
    -0.30980392f, -0.30196078f, -0.29411765f, -0.28627451f, -0.27843137f, -0.27058824f, -0.26274510f, -0.25490196f,
    -0.24705882f, -0.23921569f, -0.23137255f, -0.22352941f, -0.21568627f, -0.20784314f, -0.20000000f, -0.19215686f,
    -0.18431373f, -0.17647059f, -0.16862745f, -0.16078431f, -0.15294118f, -0.14509804f, -0.13725490f, -0.12941176f,
    -0.12156863f, -0.11372549f, -0.10588235f, -0.09803922f, -0.09019608f, -0.08235294f, -0.07450980f, -0.06666667f,
    -0.05882353f, -0.05098039f, -0.04313725f, -0.03529412f, -0.02745098f, -0.01960784f, -0.01176471f, -0.00392157f,
    0.00392157f, 0.01176471f, 0.01960784f, 0.02745098f, 0.03529412f, 0.04313725f, 0.05098039f, 0.05882353f,
    0.06666667f, 0.07450980f, 0.08235294f, 0.09019608f, 0.09803922f, 0.10588235f, 0.11372549f, 0.12156863f,
    0.12941176f, 0.13725490f, 0.14509804f, 0.15294118f, 0.16078431f, 0.16862745f, 0.17647059f, 0.18431373f,
    0.19215686f, 0.20000000f, 0.20784314f, 0.21568627f, 0.22352941f, 0.23137255f, 0.23921569f, 0.24705882f,
    0.25490196f, 0.26274510f, 0.27058824f, 0.27843137f, 0.28627451f, 0.29411765f, 0.30196078f, 0.30980392f,
    0.31764706f, 0.32549020f, 0.33333333f, 0.34117647f, 0.34901961f, 0.35686275f, 0.36470588f, 0.37254902f,
    0.38039216f, 0.38823529f, 0.39607843f, 0.40392157f, 0.41176471f, 0.41960784f, 0.42745098f, 0.43529412f,
    0.44313725f, 0.45098039f, 0.45882353f, 0.46666667f, 0.47450980f, 0.48235294f, 0.49019608f, 0.49803922f,
    0.50588235f, 0.51372549f, 0.52156863f, 0.52941176f, 0.53725490f, 0.54509804f, 0.55294118f, 0.56078431f,
    0.56862745f, 0.57647059f, 0.58431373f, 0.59215686f, 0.60000000f, 0.60784314f, 0.61568627f, 0.62352941f,
    0.63137255f, 0.63921569f, 0.64705882f, 0.65490196f, 0.66274510f, 0.67058824f, 0.67843137f, 0.68627451f,
    0.69411765f, 0.70196078f, 0.70980392f, 0.71764706f, 0.72549020f, 0.73333333f, 0.74117647f, 0.74901961f,
    0.75686275f, 0.76470588f, 0.77254902f, 0.78039216f, 0.78823529f, 0.79607843f, 0.80392157f, 0.81176471f,
    0.81960784f, 0.82745098f, 0.83529412f, 0.84313725f, 0.85098039f, 0.85882353f, 0.86666667f, 0.87450980f,
    0.88235294f, 0.89019608f, 0.89803922f, 0.90588235f, 0.91372549f, 0.92156863f, 0.92941176f, 0.93725490f,
    0.94509804f, 0.95294118f, 0.96078431f, 0.96862745f, 0.97647059f, 0.98431373f, 0.99215686f, 1.00000000f,
};
// === FWHT rotation sign arrays (from turbo-wht.h, seed=42 rotation, seed=1042 QJL) ===
static __constant__ float d_turbo_wht_signs1[128] = {
    -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f};
static __constant__ float d_turbo_wht_signs2[128] = {
    1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f, -1.0f, 1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f, 1.0f, -1.0f};
// QJL sign arrays removed — turbo4 now uses pure 4-bit PolarQuant (no QJL correction)

// Encode-side runtime vanilla-book override: TURBO_CB_T2/T3/T4/T8 (raw f32, ascending, exact
// count 4/8/16/256). Updates THIS TU's centroid + midpoint __constant__ copies; for turbo8 it
// also uploads 255 mids and arms d_turbo8_cb_override (stock encode is a uniform round that
// never reads the book). static inline per-TU, same pattern as turbo_tcq_load_kv_encode.
static inline void turbo_vanilla_cb_load_encode() {
    static const char * p2 = getenv("TURBO_CB_T2");
    static const char * p3 = getenv("TURBO_CB_T3");
    static const char * p4 = getenv("TURBO_CB_T4");
    static const char * p8 = getenv("TURBO_CB_T8");
    if (!p2 && !p3 && !p4 && !p8) return;
    int dev = 0; cudaGetDevice(&dev);
    static bool done[GGML_CUDA_MAX_DEVICES] = {};
    if (done[dev]) return;
    done[dev] = true;
    auto load = [](const char * p, const void * cent_sym, const void * mid_sym, int n, const char * name) {
        if (!p || !p[0]) return false;
        float buf[256], mids[255];
        FILE * f = fopen(p, "rb");
        if (!f) { fprintf(stderr, "TURBO_CB: cannot open %s\n", p); return false; }
        const bool ok = fread(buf, sizeof(float), n, f) == (size_t) n;
        // optional trailing n-1 EXACT mids (else computed midpoints; a 5e-7 boundary shift is
        // quality-neutral but breaks bit-compat with the compiled tables via KV chaos)
        const bool mids_in_file = ok && fread(mids, sizeof(float), n - 1, f) == (size_t) (n - 1);
        fclose(f);
        if (!ok) { fprintf(stderr, "TURBO_CB: short file %s (need %d f32)\n", p, n); return false; }
        if (!mids_in_file) {
            for (int i = 0; i + 1 < n; i++) mids[i] = 0.5f * (buf[i] + buf[i + 1]);
        }
        cudaMemcpyToSymbol(cent_sym, buf, n * sizeof(float));
        if (mid_sym) cudaMemcpyToSymbol(mid_sym, mids, (n - 1) * sizeof(float));
        fprintf(stderr, "TURBO_CB: %s encode book <- %s (mids %s)\n", name, p, mids_in_file ? "from file" : "computed");
        return true;
    };
    load(p2, d_turbo_centroids_2bit, d_turbo_mid_2bit, 4,  "turbo2");
    load(p3, d_turbo_centroids_3bit, d_turbo_mid_3bit, 8,  "turbo3");
    load(p4, d_turbo_centroids_4bit, d_turbo_mid_4bit, 16, "turbo4");
    if (load(p8, d_turbo_centroids_8bit, d_turbo_mid_8bit, 256, "turbo8")) {
        const int one = 1;
        cudaMemcpyToSymbol(d_turbo8_cb_override, &one, sizeof(int));
    }
}

// === FWHT rotation functions ===
static __device__ __forceinline__
void turbo_fwht_128_cuda(float * x) {
    for (int h = 1; h < 128; h *= 2) {
        for (int i = 0; i < 128; i += h * 2) {
            for (int j = i; j < i + h; j++) {
                float a = x[j], b = x[j + h];
                x[j] = a + b; x[j + h] = a - b;
            }
        }
    }
    const float inv_sqrt_128 = 0.08838834764831845f;
    for (int i = 0; i < 128; i++) x[i] *= inv_sqrt_128;
}

// Forward rotation: signs1 → FWHT → signs2
static __device__ __forceinline__
void turbo_rotate_forward_cuda(float * x, const float * s1, const float * s2) {
    for (int i = 0; i < 128; i++) x[i] *= s1[i];
    turbo_fwht_128_cuda(x);
    for (int i = 0; i < 128; i++) x[i] *= s2[i];
}

static __device__ __forceinline__
uint8_t turbo_find_nearest_3bit(float val) {
    if      (val < d_turbo_mid_3bit[0]) return 0;
    else if (val < d_turbo_mid_3bit[1]) return 1;
    else if (val < d_turbo_mid_3bit[2]) return 2;
    else if (val < d_turbo_mid_3bit[3]) return 3;
    else if (val < d_turbo_mid_3bit[4]) return 4;
    else if (val < d_turbo_mid_3bit[5]) return 5;
    else if (val < d_turbo_mid_3bit[6]) return 6;
    else                                return 7;
}

static __device__ __forceinline__
uint8_t turbo_find_nearest_4bit(float val) {
    // Binary search over 15 midpoints for 16 centroids
    if (val < d_turbo_mid_4bit[7]) {
        if (val < d_turbo_mid_4bit[3]) {
            if (val < d_turbo_mid_4bit[1]) {
                return val < d_turbo_mid_4bit[0] ? 0 : 1;
            } else {
                return val < d_turbo_mid_4bit[2] ? 2 : 3;
            }
        } else {
            if (val < d_turbo_mid_4bit[5]) {
                return val < d_turbo_mid_4bit[4] ? 4 : 5;
            } else {
                return val < d_turbo_mid_4bit[6] ? 6 : 7;
            }
        }
    } else {
        if (val < d_turbo_mid_4bit[11]) {
            if (val < d_turbo_mid_4bit[9]) {
                return val < d_turbo_mid_4bit[8] ? 8 : 9;
            } else {
                return val < d_turbo_mid_4bit[10] ? 10 : 11;
            }
        } else {
            if (val < d_turbo_mid_4bit[13]) {
                return val < d_turbo_mid_4bit[12] ? 12 : 13;
            } else {
                return val < d_turbo_mid_4bit[14] ? 14 : 15;
            }
        }
    }
}

// === TURBO3: SET_ROWS kernel ===
template<typename idx_t>
static __global__ void k_set_rows_turbo3(
        const float * __restrict__ src0, const idx_t * __restrict__ src1,
        block_turbo3_0 * __restrict__ dst, const int64_t ne_total_groups,
        const int64_t ne00, const int64_t ne01, const int64_t ne02,
        const int64_t ne10, const int64_t ne11, const int64_t ne12, const int64_t ne13,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s10, const int64_t s11, const int64_t s12,
        const int innerq_is_k, const float * __restrict__ kmean_mu, const int pf_layer,
        const int64_t s1,  const int64_t s2,  const int64_t s3,
        const uint3 ne00_fd, const uint3 ne01_fd, const uint3 ne02_fd,
        const uint3 ne11_fd, const uint3 ne12_fd) {
    const int64_t i = int64_t(blockDim.x) * blockIdx.x + threadIdx.x;
    if (i >= ne_total_groups) return;
    const int64_t i_base = i * QK_TURBO3_GROUP;
    uint32_t tmp = (uint32_t)i_base; uint2 div_mod;
    div_mod = fast_div_modulo(tmp, ne00_fd); const int64_t i00 = div_mod.y; tmp = div_mod.x;
    div_mod = fast_div_modulo(tmp, ne01_fd); const int64_t i01 = div_mod.y; tmp = div_mod.x;
    div_mod = fast_div_modulo(tmp, ne02_fd); const int64_t i02 = div_mod.y; const int64_t i03 = div_mod.x;
    const int64_t i12 = fastmodulo((uint32_t)i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t)i02, ne11_fd);
    const int64_t dst_row = *(src1 + i01*s10 + i11*s11 + i12*s12);
    const float * grp_src = src0 + i01*s01 + i02*s02 + i03*s03 + i00;
    block_turbo3_0 * dst_row_ptr = (block_turbo3_0 *)((char *)dst + dst_row*s1 + i02*s2 + i03*s3);
    const int grp_idx = i00 / QK_TURBO3_GROUP;
    const int blocks_per_group = QK_TURBO3_GROUP / QK_TURBO3;
    float x[128]; float norm_sq = 0.0f;
    for (int j = 0; j < 128; j++) { x[j] = grp_src[j]; norm_sq += x[j] * x[j]; }
    // InnerQ: calibrate from both K and V, apply scaling to both
    if (d_innerq_calibrate) {
        for (int j = 0; j < 128; j++) {
            atomicAdd(&d_innerq_channel_sq[j], x[j] * x[j]);
            float abs_val = fabsf(x[j]);
            // atomicMax for float: CAS loop (no native float atomicMax)
            unsigned int * addr = (unsigned int *)&d_innerq_channel_max[j];
            unsigned int old_val = __float_as_uint(abs_val);
            unsigned int assumed;
            do {
                assumed = *addr;
                if (__uint_as_float(assumed) >= abs_val) break;
            } while (atomicCAS(addr, assumed, old_val) != assumed);
        }
        atomicAdd(&d_innerq_count, 1);
        // PFHEAD probe: raw (pre-norm, pre-rotation) per-(kv,layer,channel) stats
        if (d_pfhead_sum != nullptr && pf_layer >= 0 && pf_layer < PFHEAD_MAX_L && i00 + 128 <= PFHEAD_MAX_C) {
            const int kvsel = innerq_is_k ? 0 : 1;
            const size_t base = ((size_t) kvsel * PFHEAD_MAX_L + pf_layer) * PFHEAD_MAX_C + i00;
            for (int j = 0; j < 128; j++) {
                atomicAdd(&d_pfhead_sum[base + j], x[j]);
                atomicAdd(&d_pfhead_sq[base + j],  x[j] * x[j]);
            }
            if (i00 == 0) atomicAdd(&d_pfhead_cnt[kvsel * PFHEAD_MAX_L + pf_layer], 1);
        }
    }
    // K-mean subtract (raw domain; probe above intentionally sees PRE-subtract values)
    if (kmean_mu != nullptr) {
        for (int j = 0; j < 128; j++) x[j] -= kmean_mu[i00 + j];
    }
    for (int j = 0; j < 128; j++) x[j] *= d_innerq_channel_scale[j];
    norm_sq = 0.0f;
    for (int j = 0; j < 128; j++) norm_sq += x[j] * x[j];
    float grp_norm = sqrtf(norm_sq);
    float inv_norm = grp_norm > 1e-10f ? 1.0f / grp_norm : 0.0f;
    for (int j = 0; j < 128; j++) x[j] *= inv_norm;
    turbo_rotate_forward_cuda(x, d_turbo_wht_signs1, d_turbo_wht_signs2);
    // Track B probe (#135): K-only post-FWHT per-bin stats during InnerQ calibration (identity scale).
    if (d_innerq_calibrate && innerq_is_k) {
        for (int j = 0; j < 128; j++) {
            atomicAdd(&d_postfwht_bin_sum[j], x[j]);
            atomicAdd(&d_postfwht_bin_sq[j], x[j] * x[j]);
        }
        atomicAdd(&d_postfwht_count, 1);
    }
    // Post-rotation extraction (if enabled); tag = layer*1000 + kvsel*100 + group
    turbo_extract_append(x, pf_layer >= 0
        ? pf_layer * 1000 + (innerq_is_k ? 0 : 100) + (int)(i00 / 128) : -1);
    // Quantize and accumulate reconstruction norm for correction
#if TURBO3_SKEW_EXP >= 2
    const float * t3ss = innerq_is_k ? d_turbo3_ss_k : d_turbo3_ss_v;
#endif
    float recon_norm_sq = 0.0f;
    for (int b = 0; b < blocks_per_group; b++) {
        block_turbo3_0 & blk = dst_row_ptr[grp_idx * blocks_per_group + b];
        const int off = b * QK_TURBO3;
        for (int j = 0; j < QK_TURBO3 / 4; j++) blk.qs[j] = 0;
        for (int j = 0; j < QK_TURBO3 / 8; j++) blk.signs[j] = 0;
        for (int j = 0; j < QK_TURBO3; j++) {
#if TURBO3_SKEW_EXP >= 2
            uint8_t idx = turbo_find_nearest_3bit(x[off + j] * t3ss[off + j]);
#else
            uint8_t idx = turbo_find_nearest_3bit(x[off + j]);
#endif
            blk.qs[j / 4] |= (idx & 0x3) << ((j % 4) * 2);
            if (idx & 0x4) blk.signs[j / 8] |= (1 << (j % 8));
            float c = d_turbo_centroids_3bit[idx];
            recon_norm_sq += c * c;
        }
    }
    // Norm correction: store corrected norm so dequant(x) has exact original L2 norm
    float recon_norm = sqrtf(recon_norm_sq);
    float corrected_norm = (recon_norm > 1e-10f) ? grp_norm / recon_norm : grp_norm;
    for (int b = 0; b < blocks_per_group; b++) {
        dst_row_ptr[grp_idx * blocks_per_group + b].norm = __float2half(corrected_norm);
    }
}

// === TURBO3: GET_ROWS dequantize ===
#define QR_TURBO3_0 2
static __device__ __forceinline__
void dequantize_turbo3_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_turbo3_0 * x = (const block_turbo3_0 *)vx;
    const float norm = __half2float(x[ib].norm);
    { const int j = iqs;
      const uint8_t low2 = (x[ib].qs[j/4] >> ((j%4)*2)) & 0x3;
      const uint8_t hi1  = (x[ib].signs[j/8] >> (j%8)) & 0x1;
      v.x = d_turbo_centroids_3bit[low2 | (hi1 << 2)] * norm; }
    { const int j = iqs + 16;
      const uint8_t low2 = (x[ib].qs[j/4] >> ((j%4)*2)) & 0x3;
      const uint8_t hi1  = (x[ib].signs[j/8] >> (j%8)) & 0x1;
      v.y = d_turbo_centroids_3bit[low2 | (hi1 << 2)] * norm; }
}

// === TURBO3: per-128-group quantize (for the ragged roundtrip harness) ===
// Mirrors k_set_rows_turbo3's math on a single 128-coord group (= QK_TURBO3_GROUP =
// head_dim = 4 sub-blocks of QK_TURBO3). No innerq atomics (read-only channel scale,
// identity by default) so it never mutates calibration globals.
static __device__ __forceinline__
void quantize_f32_turbo3_0_block(const float * src, block_turbo3_0 * dst, const int is_k = 1) {
    GGML_UNUSED(is_k);
    // NOTE: no InnerQ channel-scale here. d_innerq_channel_scale is only initialized
    // (to 1.0) by turbo_innerq_init(), which runs only when a turbo KV type is active.
    // The ragged injector runs with -ctk f16, so that global stays zero-initialized;
    // multiplying by it would zero the reconstruction. InnerQ is never calibrated in
    // these sweeps, so identity (no scale) is the faithful turbo3 behavior here.
    float x[128];
    for (int j = 0; j < 128; j++) x[j] = src[j];
    float norm_sq = 0.0f;
    for (int j = 0; j < 128; j++) norm_sq += x[j] * x[j];
    const float grp_norm = sqrtf(norm_sq);
    const float inv_norm = grp_norm > 1e-10f ? 1.0f / grp_norm : 0.0f;
    for (int j = 0; j < 128; j++) x[j] *= inv_norm;
    turbo_rotate_forward_cuda(x, d_turbo_wht_signs1, d_turbo_wht_signs2);
#if TURBO3_SKEW_EXP >= 2
    const float * t3ss = is_k ? d_turbo3_ss_k : d_turbo3_ss_v;
#endif
    const int blocks_per_group = QK_TURBO3_GROUP / QK_TURBO3;
    float recon_norm_sq = 0.0f;
    for (int b = 0; b < blocks_per_group; b++) {
        block_turbo3_0 & blk = dst[b];
        const int off = b * QK_TURBO3;
        for (int j = 0; j < QK_TURBO3 / 4; j++) blk.qs[j] = 0;
        for (int j = 0; j < QK_TURBO3 / 8; j++) blk.signs[j] = 0;
        for (int j = 0; j < QK_TURBO3; j++) {
#if TURBO3_SKEW_EXP >= 2
            uint8_t idx = turbo_find_nearest_3bit(x[off + j] * t3ss[off + j]);
#else
            uint8_t idx = turbo_find_nearest_3bit(x[off + j]);
#endif
            blk.qs[j / 4] |= (idx & 0x3) << ((j % 4) * 2);
            if (idx & 0x4) blk.signs[j / 8] |= (1 << (j % 8));
            const float c = d_turbo_centroids_3bit[idx];
            recon_norm_sq += c * c;
        }
    }
    const float recon_norm = sqrtf(recon_norm_sq);
    const float corrected_norm = (recon_norm > 1e-10f) ? grp_norm / recon_norm : grp_norm;
    for (int b = 0; b < blocks_per_group; b++) dst[b].norm = __float2half(corrected_norm);
}

// Temperature scaling for turbo4. KLD-optimal: α=1.0 (any scaling hurts KLD).
// Override via TURBO4_ALPHA env var.
static __constant__ float d_turbo4_alpha = 1.0f;

// === TURBO4: SET_ROWS quantize (4-bit PolarQuant, no QJL) ===
static __device__ __forceinline__
void quantize_f32_turbo4_0_block(const float * src, block_turbo4_0 * dst) {
    float norm_sq = 0.0f;
    for (int j = 0; j < 128; j++) norm_sq += src[j] * src[j];
    float norm = sqrtf(norm_sq);
    float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
    float x[128];
    for (int j = 0; j < 128; j++) x[j] = src[j] * inv_norm;
    // Forward FWHT rotation before quantization
    turbo_rotate_forward_cuda(x, d_turbo_wht_signs1, d_turbo_wht_signs2);
    // Post-rotation extraction (if enabled)
    turbo_extract_append(x);
    // 4-bit quantization: find nearest of 16 centroids, pack 2 per byte
    for (int j = 0; j < 128; j += 2) {
        uint8_t idx0 = turbo_find_nearest_4bit(x[j]);
        uint8_t idx1 = turbo_find_nearest_4bit(x[j + 1]);
        dst->qs[j / 2] = (idx1 << 4) | idx0;
    }
    // Norm correction: compute reconstruction norm in rotated space
    float recon_sq = 0.0f;
    for (int j = 0; j < 128; j++) {
        uint8_t idx = (j & 1) ? (dst->qs[j / 2] >> 4) : (dst->qs[j / 2] & 0xF);
        float r = d_turbo_centroids_4bit[idx];
        recon_sq += r * r;
    }
    float recon_norm = sqrtf(recon_sq);
    float corrected = (recon_norm > 1e-10f) ? norm / recon_norm : norm;
    dst->norm = __float2half(corrected * d_turbo4_alpha);
}

// === TURBO4: GET_ROWS dequantize ===
#define QR_TURBO4_0 2
static __device__ __forceinline__
void dequantize_turbo4_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_turbo4_0 * x = (const block_turbo4_0 *)vx;
    const float norm = __half2float(x[ib].norm);
    { const int j = iqs;
      uint8_t idx = (j & 1) ? (x[ib].qs[j / 2] >> 4) : (x[ib].qs[j / 2] & 0xF);
      v.x = d_turbo_centroids_4bit[idx] * norm; }
    { const int j = iqs + 64;
      uint8_t idx = (j & 1) ? (x[ib].qs[j / 2] >> 4) : (x[ib].qs[j / 2] & 0xF);
      v.y = d_turbo_centroids_4bit[idx] * norm; }
}

// === TURBO8: SET_ROWS quantize (8-bit PolarQuant, no QJL) ===
static __device__ __forceinline__
void quantize_f32_turbo8_0_block(const float * src, block_turbo8_0 * dst) {
    float norm_sq = 0.0f;
    for (int j = 0; j < 128; j++) norm_sq += src[j] * src[j];
    float norm = sqrtf(norm_sq);
    float inv_norm = norm > 1e-10f ? 1.0f / norm : 0.0f;
    float x[128];
    for (int j = 0; j < 128; j++) x[j] = src[j] * inv_norm;
    // Forward FWHT rotation before quantization
    turbo_rotate_forward_cuda(x, d_turbo_wht_signs1, d_turbo_wht_signs2);
    // Post-rotation extraction (if enabled)
    turbo_extract_append(x);
    // 8-bit quantization: rotated-Q8 = per-block absmax scale + uniform 256-level grid.
    // The Hadamard rotation suppresses outlier coordinates, so a uniform grid in the
    // rotated domain beats a fixed-Gaussian codebook (no tail clamping). Scale is stored
    // in dst->norm; centroids are the fixed uniform [-1,1] table.
    float absmax = 0.0f;
    for (int j = 0; j < 128; j++) absmax = fmaxf(absmax, fabsf(x[j]));
    float scale = absmax > 1e-10f ? absmax : 1e-10f;
    float inv_scale = 1.0f / scale;
    if (d_turbo8_cb_override) {
        // Companded book (TURBO_CB_T8): nearest centroid via lower-bound over the 255 mids
        // (the uniform round below assumes the stock evenly-spaced grid).
        for (int j = 0; j < 128; j++) {
            const float v = x[j] * inv_scale;
            int idx = 0;
            #pragma unroll
            for (int step = 128; step >= 1; step >>= 1) {
                const int cand = idx + step;
                if (cand <= 255 && d_turbo_mid_8bit[cand - 1] < v) idx = cand;
            }
            dst->qs[j] = (uint8_t)idx;
        }
    } else {
        for (int j = 0; j < 128; j++) {
            int idx = (int)lrintf(x[j] * inv_scale * 127.5f + 127.5f);
            idx = idx < 0 ? 0 : (idx > 255 ? 255 : idx);
            dst->qs[j] = (uint8_t)idx;
        }
    }
    dst->norm = __float2half(norm * scale);
}

// === TURBO8: GET_ROWS dequantize ===
#define QR_TURBO8_0 2
static __device__ __forceinline__
void dequantize_turbo8_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_turbo8_0 * x = (const block_turbo8_0 *)vx;
    const float norm = __half2float(x[ib].norm);
    v.x = d_turbo_centroids_8bit[x[ib].qs[iqs]]      * norm;
    v.y = d_turbo_centroids_8bit[x[ib].qs[iqs + 64]] * norm;
}

// === RAGGED reconstruct-to-fp16 quality harness (EXP-16) ===
// A static (position, layer, K/V) -> precision-tier schedule, applied at KV write.
// Degraded rows are round-tripped quant->dequant and stored as f16; protected rows
// stay exact f16. No ragged storage / no mixed-dtype fattn — this measures the
// QUALITY (KLD) cost of per-row precision only. tier codes: 16=f16 (lossless),
// 8=turbo8, 4=turbo4, 3=t3, 2=t2, 11=t1tcq, 22=t2tcq, 33=t3tcq.
// kv: 0=any, 1=K-only, 2=V-only. Last matching band wins.
#define RAGGED_MAX_BANDS 768
struct ragged_band { int pos_lo, pos_hi, lay_lo, lay_hi, cb_lo, cb_hi, kv, tier; };
static __constant__ ragged_band d_ragged_bands[RAGGED_MAX_BANDS];
static __constant__ int d_ragged_nbands = 0;
static __constant__ int d_ragged_default_tier = 16;

// Content/token axis (EXP-15d): optional per-(window,position) tier mask in global
// memory. d_ragged_window = current KLD chunk index (set per-chunk from perplexity).
// A non-zero mask byte seeds the tier (overriding default); positional bands below
// still override it (last-match-wins) so wall bands protect sink/recent on top.
static __device__ const unsigned char * d_ragged_cmask = nullptr;
static __constant__ int d_ragged_cmask_nctx = 0;
static __constant__ int d_ragged_window      = 0;

static __device__ __forceinline__
int ragged_lookup_tier(int64_t pos, int layer, int is_k, int cb) {
    int tier = d_ragged_default_tier;
    if (d_ragged_cmask != nullptr && d_ragged_cmask_nctx > 0 && pos < d_ragged_cmask_nctx) {
        const unsigned char ct = d_ragged_cmask[(int64_t) d_ragged_window * d_ragged_cmask_nctx + pos];
        if (ct) tier = ct;
    }
    for (int i = 0; i < d_ragged_nbands; i++) {
        const ragged_band b = d_ragged_bands[i];
        if (pos < b.pos_lo || pos >= b.pos_hi) continue;
        if (layer < b.lay_lo || layer > b.lay_hi) continue;
        if (cb < b.cb_lo || cb >= b.cb_hi) continue;
        if (b.kv == 1 && !is_k) continue;
        if (b.kv == 2 &&  is_k) continue;
        tier = b.tier;
    }
    return tier;
}

// Quantize one 128-coord block to `tier`, then dequantize back to ORIGINAL space
// (inverse FWHT = forward rotation with the sign arrays swapped, since the
// normalized FWHT is an involution). Storing the original-space reconstruction as
// f16 makes a standard f16 Q.K reproduce the real rotated-space turbo score:
// Q . R^-1(norm*c) == (HQ) . (norm*c).
static __device__ __forceinline__
void turbo_roundtrip_block_to_orig(const float * src, float * out, int tier, int is_k) {
    float xr[128];
    float post_norm = 1.0f;
    if (tier == 8) {
        block_turbo8_0 blk;
        quantize_f32_turbo8_0_block(src, &blk);
        post_norm = __half2float(blk.norm);
        for (int j = 0; j < 128; j++) {
            xr[j] = d_turbo_centroids_8bit[blk.qs[j]];
        }
    } else if (tier == 4) {
        block_turbo4_0 blk;
        quantize_f32_turbo4_0_block(src, &blk);
        post_norm = __half2float(blk.norm);
        for (int j = 0; j < 128; j++) {
            const uint8_t idx = (j & 1) ? (blk.qs[j / 2] >> 4) : (blk.qs[j / 2] & 0xF);
            xr[j] = d_turbo_centroids_4bit[idx];
        }
    } else if (tier == 2) { // 2-bit, shared 128-group norm (mirror of the turbo2 set_rows kernel,
                            // inlined here because turbo_find_nearest_2bit is defined further down).
        float x2[128];
        float nsq = 0.0f;
        for (int j = 0; j < 128; j++) { x2[j] = src[j]; nsq += x2[j] * x2[j]; }
        const float gnorm = sqrtf(nsq);
        const float invn = gnorm > 1e-10f ? 1.0f / gnorm : 0.0f;
        for (int j = 0; j < 128; j++) x2[j] *= invn;
        turbo_rotate_forward_cuda(x2, d_turbo_wht_signs1, d_turbo_wht_signs2);
        uint8_t idxs[128];
        float rnsq = 0.0f;
        for (int j = 0; j < 128; j++) {
            const float val = x2[j];
            const uint8_t idx = (val < d_turbo_mid_2bit[0]) ? 0 :
                                (val < d_turbo_mid_2bit[1]) ? 1 :
                                (val < d_turbo_mid_2bit[2]) ? 2 : 3;
            idxs[j] = idx;
            const float c = d_turbo_centroids_2bit[idx];
            rnsq += c * c;
        }
        const float rnorm = sqrtf(rnsq);
        const float cnorm = (rnorm > 1e-10f) ? gnorm / rnorm : gnorm;
        post_norm = cnorm;
        for (int j = 0; j < 128; j++) xr[j] = d_turbo_centroids_2bit[idxs[j]];
    } else { // tier == 3 (4 sub-blocks of QK_TURBO3, shared group norm)
        block_turbo3_0 blk[QK_TURBO3_GROUP / QK_TURBO3];
        quantize_f32_turbo3_0_block(src, blk, is_k);
        post_norm = __half2float(blk[0].norm);
#if TURBO3_SKEW_EXP >= 2
        const float * t3ss = is_k ? d_turbo3_ss_k : d_turbo3_ss_v;
#endif
        for (int ib = 0; ib < QK_TURBO3_GROUP / QK_TURBO3; ib++) {
            for (int j = 0; j < QK_TURBO3; j++) {
                const uint8_t low2 = (blk[ib].qs[j / 4] >> ((j % 4) * 2)) & 0x3;
                const uint8_t hi1  = (blk[ib].signs[j / 8] >> (j % 8)) & 0x1;
#if TURBO3_SKEW_EXP >= 2
                xr[ib * QK_TURBO3 + j] = d_turbo_centroids_3bit[low2 | (hi1 << 2)] * t3ss[ib * QK_TURBO3 + j];
#else
                xr[ib * QK_TURBO3 + j] = d_turbo_centroids_3bit[low2 | (hi1 << 2)];
#endif
            }
        }
    }
    turbo_rotate_forward_cuda(xr, d_turbo_wht_signs2, d_turbo_wht_signs1);
    for (int j = 0; j < 128; j++) {
        const float v = xr[j] * post_norm;
        out[j] = is_k ? v * d_innerq_channel_scale_inv[j] : v;
    }
}

// === TURBO2: find nearest 2-bit centroid ===
static __device__ __forceinline__
uint8_t turbo_find_nearest_2bit(float val) {
    if      (val < d_turbo_mid_2bit[0]) return 0;
    else if (val < d_turbo_mid_2bit[1]) return 1;
    else if (val < d_turbo_mid_2bit[2]) return 2;
    else                                return 3;
}

// === TURBO2: GET_ROWS dequantize ===
#define QR_TURBO2_0 2
static __device__ __forceinline__
void dequantize_turbo2_0(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_turbo2_0 * x = (const block_turbo2_0 *)vx;
    const float norm = __half2float(x[ib].norm);
    { const int j = iqs;
      const uint8_t idx = (x[ib].qs[j/4] >> ((j%4)*2)) & 0x3;
      v.x = d_turbo_centroids_2bit[idx] * norm; }
    { const int j = iqs + 16;
      const uint8_t idx = (x[ib].qs[j/4] >> ((j%4)*2)) & 0x3;
      v.y = d_turbo_centroids_2bit[idx] * norm; }
}

#include "tcq-rank12.cuh"

// TCQ norm alpha: K alpha = 1.0 (no scaling), V alpha = 1.04 (optimal at 2K context).
// Override via TURBO_TCQ_ALPHA (K) and TURBO_TCQ_ALPHA_V (V) env vars.
// Alpha is applied at encode time (baked into fp16 norm) — this outperforms decode-time application.
static __constant__ float d_tcq_norm_alpha = 1.0f;
static __constant__ float d_tcq_norm_alpha_v = 1.04f;

#include <sys/stat.h>

// GET_ROWS extracts pairs separated by half a block in the rotated domain.
template<int bits, bool is_v>
static __device__ __forceinline__ void dequantize_tcq_rank(
        const void * vx, const int64_t ib, const int iqs, float2 & v) {
    using packet = std::conditional_t<bits == 2, block_turbo2_tcq, block_turbo3_tcq>;
    const packet & blk = static_cast<const packet *>(vx)[ib];
    const float norm = __half2float(blk.norm);
    const float * cb = is_v ? d_tcq_rank_v : d_tcq_rank_k;
    v.x = cb[tcq_rank_state(blk.qs, iqs * bits)] * norm;
    v.y = cb[tcq_rank_state(blk.qs, (iqs + 64) * bits)] * norm;
}

// =====================================================================================
// TURBO1_TCQ: 1-bit Trellis-Coded Quantization (k=1, L=8, 256 states, free initial state)
// Encode uses the k=1 right-shift recurrence
// ns = (prev >> 1) | (out << 7): 2 predecessors sharing sid's low 7 bits, 1 output bit/step.
// Bitstream = 7 init-prefix bits + 128 1-bit outputs = 135 bits = 17 bytes. Separate K/V
// 256-state codebooks (TURBO1_TCQ_CB_K / TURBO1_TCQ_CB_V); cold-start = turbo2_tcq anchor.
// Decode = per-row inverse FWHT (k_turbo1_tcq_dequant_f16 in fattn.cu).
// =====================================================================================
// Baked-in turbo1_tcq codebooks (tail-GLA k=1/L=8, TCQ_TAIL_W=6, trained on real post-FWHT Qwen3.6-27B KV).
// K = r1K_tail_s5/iter300, V = r1V_tail_s11/iter300 (box-2 finalists 2026-07-04; dorei re-confirm 2026-07-12:
// median KLD 0.027913/0.024851/0.024283/0.024715 @2k/8k/16k/32k = -6.8/-7.7/-7.8/-3.3% vs prior s5i135/s1i490).
// Literals are bit-exact round-trips of the .bin sources (9 sig digits).
// TURBO1_TCQ_CB_K/_V env still override these at runtime for future sweeps.
static __constant__ float d_turbo1_tcq_codebook[256]   = {  // K encode
    -0.153683484f, +0.0932431519f, -0.0284221377f, -0.0213323738f, -0.0918863863f, -0.0834758952f, +0.0542073846f, +0.0542073846f,
    -0.128483802f, -0.0949096978f, +0.0436351784f, +0.0444926955f, -0.177975088f, +0.132742643f, -0.0365675129f, -0.00663438998f,
    +0.0619110875f, +0.0619110875f, -0.176081076f, -0.0222552121f, -0.0675581396f, -0.0675581396f, +0.0479601882f, +0.0701695681f,
    +0.0259720646f, +0.0664564744f, +0.0030253143f, +0.167568222f, -0.0674274117f, -0.0624906905f, +0.0593295284f, +0.0716510117f,
    +0.00550817279f, +0.00762284314f, +0.123896576f, +0.14741008f, -0.0566166341f, -0.0527233072f, -0.132352635f, +0.00985434558f,
    -0.0692158043f, -0.0692158043f, +0.054607287f, +0.054607287f, +0.13614215f, +0.19078669f, +0.00156285148f, +0.00209119194f,
    -0.188667893f, -0.0470676497f, -0.116242573f, -0.0126988571f, +0.00894579757f, +0.150882706f, +0.0449662991f, +0.0545337871f,
    +0.0826691911f, +0.0982875451f, -0.0603181981f, -0.0603181981f, +0.0555567369f, +0.0555567369f, -0.110769883f, -0.0770125017f,
    -0.0724448115f, -0.0724448115f, +0.0754566267f, +0.0754566267f, -0.11218828f, -0.0535744801f, +0.0575145707f, +0.0575145707f,
    +0.119879454f, +0.152365059f, -0.0423310474f, -0.0423310474f, -0.034485355f, -0.034485355f, -0.0241647139f, +0.0743408874f,
    +0.0647695139f, +0.0677786916f, -0.0567673519f, -0.0567673519f, +0.0939702094f, +0.142256647f, -0.0456033908f, -0.0456033908f,
    +0.0414441153f, +0.0414441153f, -0.116412848f, -0.0563932136f, +0.0463487506f, +0.118106365f, -0.147341222f, -0.0630168244f,
    -0.0628485903f, -0.0628485903f, +0.0281294063f, +0.0281294063f, +0.157495975f, +0.157495975f, -0.0421977639f, -0.0421977639f,
    +0.0308154635f, +0.0308154635f, -0.0292343032f, -0.0292343032f, -0.125520885f, -0.125520885f, +0.0718865544f, +0.0718865544f,
    +0.0689959824f, +0.0689959824f, -0.081269294f, -0.081269294f, -0.0909179002f, -0.0909179002f, +0.0190163292f, +0.173722342f,
    -0.0671347827f, -0.0671347827f, +0.0800654069f, +0.0800654069f, +0.0816404521f, +0.0816404521f, -0.0624779612f, -0.0624779612f,
    -0.0195930507f, -0.0195930507f, +0.138596535f, +0.138596535f, +0.0451605618f, +0.0459208488f, -0.109351009f, -0.109351009f,
    +0.0349098034f, +0.0685105473f, -0.124482363f, -0.124482363f, -0.0191877317f, -0.0191877317f, +0.0745684579f, +0.186214373f,
    -0.0670050532f, -0.0248501189f, +0.00614000158f, +0.127290398f, +0.0596978553f, +0.0726318583f, -0.0574334636f, -0.0574334636f,
    -0.0218063109f, -0.0218063109f, -0.176524386f, +0.0025834043f, +0.0332166888f, +0.0332166888f, -0.0316858068f, -0.0316858068f,
    -0.16282168f, -0.160597652f, -0.0151454788f, -0.000276063627f, +0.00815063529f, +0.00815063529f, +0.0220920816f, +0.197730258f,
    +0.0771044195f, +0.0771044195f, -0.0734175146f, -0.0734175146f, +0.00178386632f, +0.0152899409f, -0.15694806f, -0.15694806f,
    -0.00759414956f, +0.0315586925f, +0.0653701797f, +0.163669571f, -0.144907251f, +0.00212525437f, -0.048506137f, -0.0196365472f,
    -0.0620619431f, -0.0620619431f, +0.0959848315f, +0.0959848315f, -0.073461324f, -0.0689062104f, +0.0647197068f, +0.0647197068f,
    +0.0735893846f, +0.0735893846f, -0.0616040565f, -0.0610223711f, +0.0637794361f, +0.0996553302f, -0.0651129931f, -0.0651129931f,
    -0.0469228663f, -0.0452931263f, +0.113321088f, +0.113321088f, +0.0841016918f, +0.0841016918f, -0.194901869f, -0.0528107621f,
    -0.0684252232f, -0.0684252232f, +0.0722951591f, +0.0722951591f, -0.042255573f, -0.042255573f, +0.118550412f, +0.118550412f,
    -0.139325529f, -0.0234075822f, +0.0242734887f, +0.0253605284f, -0.146457925f, -0.0543592274f, +0.0258371048f, +0.0723357424f,
    +0.0426197089f, +0.0518061668f, -0.121822171f, -0.121822171f, -0.0367406197f, -0.0367406197f, +0.0920659974f, +0.0920659974f,
    -0.105211377f, -0.0984823778f, +0.0756842345f, +0.0756842345f, +0.0151738664f, +0.0239403863f, -0.0424663946f, -0.0277856514f,
    -0.0687293857f, -0.0687293857f, +0.0550689697f, +0.0550689697f, +0.0518884808f, +0.0518884808f, -0.163815364f, -0.0187361594f,
    +0.06937702f, +0.105992272f, -0.0624594353f, -0.0624594353f, -0.0639030039f, -0.0639030039f, +0.11936225f, +0.11936225f,
};
static __constant__ float d_turbo1_tcq_codebook_v[256] = {  // V encode
    -0.119549245f, -0.119549245f, +0.04884452f, +0.04884452f, +0.112512514f, +0.112512514f, -0.0753565952f, -0.0124196028f,
    -0.0542244501f, -0.0454595797f, +0.113282755f, +0.113282755f, -0.0478299409f, -0.00588486949f, -0.156662762f, +0.0177723076f,
    +0.0502630547f, +0.0751912221f, -0.0732487515f, -0.0363520756f, -0.0878284127f, -0.0833693445f, +0.0655872673f, +0.0655872673f,
    -0.177922264f, +0.147200137f, -0.00281362329f, -0.00281362329f, -0.0236557927f, -0.00629976951f, +0.0262224339f, +0.0262224339f,
    -0.122524828f, -0.121980354f, +0.0355546959f, +0.0355546959f, -0.0892947987f, -0.0783565268f, +0.0634978563f, +0.0634978563f,
    +0.100714654f, +0.116031229f, -0.0382292345f, -0.0382292345f, +0.0700735897f, +0.0700735897f, -0.0744145215f, -0.0744145215f,
    +0.0285345633f, +0.0285345633f, -0.137101039f, -0.0669855997f, +0.0462302938f, +0.0955360904f, -0.0378546566f, -0.0378546566f,
    -0.00299687427f, +0.0354520716f, +0.158731595f, +0.159036174f, -0.00417822506f, -0.00417822506f, -0.169665679f, -0.101989843f,
    +0.0885970294f, +0.174134374f, -0.0419115685f, -0.0374047682f, -0.0866785944f, -0.0649861544f, +0.0656950325f, +0.0656950325f,
    -0.161553636f, -0.145003155f, +0.0255606212f, +0.0260413494f, -0.184533074f, -0.0552854389f, +0.0322727412f, +0.0322727412f,
    -0.0823699087f, -0.0823699087f, +0.0553851724f, +0.0553851724f, +0.0966504067f, +0.0966504067f, -0.0494570695f, -0.0411219671f,
    -0.0437131599f, -0.0437131599f, +0.124873698f, +0.166997984f, +0.0439662524f, +0.0628898293f, -0.169980094f, -0.0406379513f,
    +0.0272835698f, +0.0272835698f, -0.102720782f, -0.0547375381f, -0.104257204f, -0.0429750308f, +0.0265545268f, +0.171791926f,
    -0.0853084773f, -0.0853084773f, +0.0476404428f, +0.0476404428f, +0.0900258943f, +0.0900258943f, -0.054219868f, -0.054219868f,
    -0.0479668193f, -0.0429475419f, +0.131989121f, +0.131989121f, +0.0447537825f, +0.0447537825f, -0.0831433907f, -0.078851141f,
    +0.0472813472f, +0.0472813472f, -0.120939665f, -0.120939665f, -0.146120414f, -0.0148609718f, +0.0725838169f, +0.0725838169f,
    +0.0397478864f, +0.0397478864f, -0.0799675956f, -0.0799675956f, -0.0573435687f, -0.037379805f, +0.0547020584f, +0.169056475f,
    +0.0825577676f, +0.0825577676f, -0.0486915782f, -0.0486915782f, +0.0708708912f, +0.164926067f, -0.0399483964f, -0.0399483964f,
    -0.0932579115f, -0.066275239f, +0.0614030398f, +0.119138196f, +0.0609519258f, +0.0609519258f, -0.087209031f, -0.0788605884f,
    -0.0137468651f, -0.0137468651f, -0.170376986f, +0.0652351379f, +0.0180841498f, +0.0180841498f, -0.0360591412f, -0.0360591412f,
    +0.032522019f, +0.032522019f, -0.157200888f, -0.157200888f, +0.0732334927f, +0.0732334927f, -0.0809531361f, -0.0801029429f,
    -0.0435965359f, -0.0396991074f, +0.124063686f, +0.124063686f, -0.06837219f, -0.06837219f, +0.0630521029f, +0.0643705279f,
    -0.0663868934f, +0.186983824f, +0.00707759568f, +0.0534422286f, -0.0711288378f, -0.0526081622f, +0.0910681486f, +0.0910681486f,
    -0.181568101f, -0.0869468525f, -0.00884238817f, -0.00884238817f, +0.116818011f, +0.116818011f, +0.00558634428f, +0.0387513824f,
    -0.0515811332f, -0.0300675891f, +0.0699146464f, +0.0728352666f, +0.048193451f, +0.0833275244f, -0.0958049595f, -0.0958049595f,
    +0.0172887873f, +0.0292257778f, -0.148785338f, -0.148785338f, -0.000765698263f, +0.0509745441f, +0.0231456049f, +0.172527939f,
    +0.0573678799f, +0.0582933389f, -0.0823828951f, -0.0823828951f, -0.0570469573f, -0.0570469573f, +0.0781005844f, +0.111567542f,
    +0.10178373f, +0.10178373f, -0.0412749536f, -0.0412749536f, -0.0953622833f, -0.0633069724f, +0.0198892411f, +0.124936409f,
    -0.0825958773f, +0.186329335f, +0.0161208287f, +0.0615422241f, +0.0401945598f, +0.0468487293f, -0.164305717f, -0.0166916698f,
    +0.0545916557f, +0.0545916557f, -0.0917867944f, -0.0917867944f, -0.0585476533f, -0.0585476533f, +0.0977485031f, +0.0977485031f,
    +0.0931819826f, +0.0931819826f, -0.0435980707f, -0.0435980707f, -0.0865197331f, -0.0865197331f, +0.0579762831f, +0.0579762831f,
    -0.0325509906f, -0.0325509906f, +0.0279718302f, +0.0279718302f, +0.0218467899f, +0.18708235f, -0.0869560316f, -0.085878171f,
};

static inline void turbo1_tcq_load_kv_encode() {
    auto load_file = [](const char * p, float * out) -> bool {
        FILE * f = fopen(p, "rb"); if (!f) return false;
        bool ok = fread(out, sizeof(float), 256, f) == 256; fclose(f); return ok;
    };
    auto file_mtime = [](const char * p) -> long { struct stat st; return (p && stat(p, &st) == 0) ? (long)st.st_mtime : 0; };
    int dev = 0; cudaGetDevice(&dev);
    static int hot = -1; if (hot < 0) hot = getenv("TURBO1_TCQ_HOTSWAP") ? 1 : 0;
    static bool init[GGML_CUDA_MAX_DEVICES] = {};
    static long mk[GGML_CUDA_MAX_DEVICES] = {}, mv[GGML_CUDA_MAX_DEVICES] = {};
    const char * cb = getenv("TURBO1_TCQ_CB");
    const char * kp = getenv("TURBO1_TCQ_CB_K"); if (!kp) kp = cb;
    const char * vp = getenv("TURBO1_TCQ_CB_V"); if (!vp) vp = cb;
    const bool first = !init[dev];
    const long nk = (hot || first) ? file_mtime(kp) : mk[dev];
    const long nv = (hot || first) ? file_mtime(vp) : mv[dev];
    const bool do_k = first || (hot && nk != mk[dev]);
    const bool do_v = first || (hot && nv != mv[dev]);
    if (!do_k && !do_v) return;
    float buf[256];
    // cold-start default = baked-in best codebook (seed5/iter135 K, seed1/iter490 V); only env overrides it.
    if (do_k && kp && load_file(kp, buf)) { cudaMemcpyToSymbol(d_turbo1_tcq_codebook,   buf, 256*sizeof(float)); mk[dev] = nk; }
    if (do_v && vp && load_file(vp, buf)) { cudaMemcpyToSymbol(d_turbo1_tcq_codebook_v, buf, 256*sizeof(float)); mv[dev] = nv; }
    init[dev] = true;
}

// 1-bit TCQ SET_ROWS encode: Viterbi optimal path with right-shift trellis (k=1, L=8).
// Stores FWHT-rotated trellis codes; decode (k_turbo1_tcq_dequant_f16) does the inverse FWHT.
template<typename idx_t>
// minBlocks=3: same sync-latency reasoning as turbo3_tcq (256 threads leave headroom for 3).
static __global__ void __launch_bounds__(256, 3) k_set_rows_turbo1_tcq(
        const float * __restrict__ src0, const idx_t * __restrict__ src1,
        block_turbo1_tcq * __restrict__ dst, const int64_t ne_total_groups,
        uint8_t * __restrict__ bt_buf,
        const int use_shared_bt,
        const int iq_is_k, const float * __restrict__ kvmean_mu,
        const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t s10, const int64_t s11, const int64_t s12,
        const int64_t s1, const int64_t s2, const int64_t s3,
        const uint3 ne00_fd, const uint3 ne01_fd, const uint3 ne02_fd,
        const uint3 ne11_fd, const uint3 ne12_fd) {

    const int grp = blockIdx.x;
    if (grp >= ne_total_groups) return;
    const int sid = threadIdx.x; // 0..255 = trellis state

    const int64_t i_base = int64_t(grp) * QK_TURBO1_TCQ;
    uint32_t tmp = (uint32_t)i_base; uint2 div_mod;
    div_mod = fast_div_modulo(tmp, ne00_fd); const int64_t i00 = div_mod.y; tmp = div_mod.x;
    div_mod = fast_div_modulo(tmp, ne01_fd); const int64_t i01 = div_mod.y; tmp = div_mod.x;
    div_mod = fast_div_modulo(tmp, ne02_fd); const int64_t i02 = div_mod.y; const int64_t i03 = div_mod.x;
    const int64_t i12 = fastmodulo((uint32_t)i03, ne12_fd);
    const int64_t i11 = fastmodulo((uint32_t)i02, ne11_fd);
    const int64_t dst_row = *(src1 + i01*s10 + i11*s11 + i12*s12);
    if (dst_row < 0) return;
    const float * grp_src = src0 + i01*s01 + i02*s02 + i03*s03 + i00;
    block_turbo1_tcq * dst_blk = (block_turbo1_tcq *)((char *)dst + dst_row*s1 + i02*s2 + i03*s3)
                               + (i00 / QK_TURBO1_TCQ);

    extern __shared__ uint8_t bt_shared[];
    __shared__ float x[128];
    __shared__ float cost[256];
    __shared__ float cost_b[256];        // double-buffering for Viterbi
    __shared__ int   warp_min_idx[8];
    __shared__ float warp_min_cost[8];
    __shared__ int   shared_initial_state;

    if (sid < 128) {
        x[sid] = grp_src[sid];
        // Affine tap: raw-domain mean subtract (mu pre-offset to this layer on host);
        // same-thread element, so it folds into the load under one barrier
        if (kvmean_mu != nullptr) {
            x[sid] -= kvmean_mu[i00 + sid];
        }
    }
    __syncthreads();

    // Norm reduction
    cost[sid] = (sid < 128) ? x[sid] * x[sid] : 0.0f;
    __syncthreads();
    for (int stride = 128; stride >= 32; stride >>= 1) {
        if (sid < stride) cost[sid] += cost[sid + stride];
        __syncthreads();
    }
    if (sid < 32) {
        float v = cost[sid];
        v += __shfl_down_sync(0xFFFFFFFFULL, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFULL, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFULL, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFULL, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFULL, v, 1);
        if (sid == 0) cost[0] = v;
    }
    __syncthreads();
    float grp_norm = sqrtf(cost[0]);
    float inv_norm = grp_norm > 1e-10f ? 1.0f / grp_norm : 0.0f;

    if (sid < 128) x[sid] *= inv_norm;
    __syncthreads();

    // FWHT: signs1 -> butterfly -> inv_sqrt_128 -> signs2 (same as turbo2_tcq encode).
    if (sid < 128) {
        float v = x[sid] * d_turbo_wht_signs1[sid];
        const int lane = sid & 31;
#pragma unroll
        for (int h = 1; h < 32; h <<= 1) {
            const float other = __shfl_xor_sync(0xFFFFFFFFULL, v, h);
            v = (lane & h) ? (other - v) : (v + other);
        }
        x[sid] = v;
    }
    __syncthreads();
    if (sid < 64) {
        const int j = ((sid >> 5) << 6) + (sid & 31);
        float a = x[j], b = x[j + 32];
        x[j] = a + b; x[j + 32] = a - b;
    }
    __syncthreads();
    if (sid < 64) {
        float a = x[sid], b = x[sid + 64];
        x[sid] = a + b; x[sid + 64] = a - b;
    }
    __syncthreads();
    constexpr float inv_sqrt_128 = 0.08838834764831845f;
    if (sid < 128) x[sid] *= inv_sqrt_128 * d_turbo_wht_signs2[sid];
    __syncthreads();

    if (sid == 0) turbo_extract_append(x, iq_is_k ? 0 : 100);   // post-FWHT harvest, tagged K=0/V=100
    if (sid == 0) cost[0] = grp_norm;
    __syncthreads();
    float saved_norm = cost[0];

    // Viterbi forward pass: double-buffered cost (1 sync/step)
    uint8_t * bt = use_shared_bt ? bt_shared : bt_buf + (int64_t)blockIdx.x * (128 * 128);
    cost[sid] = 0.0f;
    __syncthreads();

    // ONE barrier per step (same transform as k_set_rows_turbo2_tcq): each thread does its own
    // 2-way predecessor scan from the read buffer — bit-exact, half the barriers, and the
    // loop-invariant codebook value is hoisted out of the loop (cbk itself is still used by the
    // recon pass below).
    const float * cbk = iq_is_k ? d_turbo1_tcq_codebook : d_turbo1_tcq_codebook_v;
    const float cb_sid = cbk[sid];
    for (int t = 0; t < 128; t++) {
        float * cost_rd = (t & 1) ? cost_b : cost;
        float * cost_wr = (t & 1) ? cost   : cost_b;

        float xt = x[t];

        // Right-shift trellis (k=1, L=8): ns = (prev >> 1) | (out << 7); the best predecessor
        // depends only on sid's low 7 bits.
        const int pred_idx = sid & 0x7F;
        const int base_prev = pred_idx << 1;
        float best = cost_rd[base_prev];
        int best_p = 0;
        float c1 = cost_rd[base_prev | 1];
        if (c1 < best) { best = c1; best_p = 1; }
        if (sid < 128) {
            bt[t * 128 + sid] = (uint8_t) best_p; // pred_idx == sid here
        }

        float dist = xt - cb_sid;
        dist = dist * dist;

        cost_wr[sid] = best + dist;
        __syncthreads();
    }
    // After 128 steps (even count): final costs in cost[]

    // Warp argmin over 256 costs
    {
        float my_cost = cost[sid];
        int my_idx = sid;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other_cost = __shfl_xor_sync(0xFFFFFFFFULL, my_cost, offset);
            int other_idx = __shfl_xor_sync(0xFFFFFFFFULL, my_idx, offset);
            if (other_cost < my_cost) { my_cost = other_cost; my_idx = other_idx; }
        }
        if (sid % 32 == 0) {
            warp_min_cost[sid / 32] = my_cost;
            warp_min_idx[sid / 32] = my_idx;
        }
    }
    __syncthreads();
    if (sid < 32) {
        float best = (sid < 8) ? warp_min_cost[sid] : 3.4028234663852886e38f;
        int best_idx = (sid < 8) ? warp_min_idx[sid] : 0;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other_cost = __shfl_down_sync(0xFFFFFFFFULL, best, offset);
            int other_idx = __shfl_down_sync(0xFFFFFFFFULL, best_idx, offset);
            if (other_cost < best) { best = other_cost; best_idx = other_idx; }
        }
        if (sid == 0) shared_initial_state = best_idx;
    }
    __syncthreads();

    // Backtrack (sequential): emit 1 output bit/step
    uint8_t * outputs = (uint8_t *)x;
    if (sid == 0) {
        int state = shared_initial_state;
        for (int t = 127; t >= 0; t--) {
            outputs[t] = (uint8_t)(state >> 7);
            int p = bt[t * 128 + (state & 0x7F)];
            state = ((state & 0x7F) << 1) | p;
        }
        shared_initial_state = state;
    }
    __syncthreads();

    // Parallel recon norm: state at step sid = 8 outputs (1 bit each); sid<7 walk from initial
    float my_recon_sq = 0.0f;
    if (sid < 128) {
        int cur_state;
        if (sid < 7) {
            cur_state = shared_initial_state;
            for (int t = 0; t <= sid; t++)
                cur_state = (cur_state >> 1) | (((int)outputs[t]) << 7);
        } else {
            cur_state = 0;
#pragma unroll
            for (int b = 0; b < 8; b++)
                cur_state |= ((int)outputs[sid - 7 + b] & 0x1) << b;
        }
        float c = cbk[cur_state];
        my_recon_sq = c * c;
    }
    cost[sid] = my_recon_sq;
    __syncthreads();
    for (int stride = 128; stride >= 32; stride >>= 1) {
        if (sid < stride) cost[sid] += cost[sid + stride];
        __syncthreads();
    }
    if (sid < 32) {
        float v = cost[sid];
        v += __shfl_down_sync(0xFFFFFFFFULL, v, 16);
        v += __shfl_down_sync(0xFFFFFFFFULL, v, 8);
        v += __shfl_down_sync(0xFFFFFFFFULL, v, 4);
        v += __shfl_down_sync(0xFFFFFFFFULL, v, 2);
        v += __shfl_down_sync(0xFFFFFFFFULL, v, 1);
        if (sid == 0) cost[0] = v;
    }
    __syncthreads();
    float recon_norm = sqrtf(cost[0]);
    float corrected_norm = (recon_norm > 1e-10f) ? saved_norm / recon_norm : saved_norm;

    // Parallel bitpack: 7 init-state bits then 128 1-bit output symbols (17 bytes).
    if (sid < 17) {
        const int init_bits = (shared_initial_state >> 1) & 0x7F;  // 7 bits
        uint8_t packed = 0;
#pragma unroll
        for (int bit = 0; bit < 8; bit++) {
            const int pos = sid * 8 + bit;
            int v = 0;
            if (pos < 7) {
                v = (init_bits >> pos) & 1;
            } else {
                const int sym_idx = pos - 7;
                if (sym_idx < 128) v = outputs[sym_idx] & 1;
            }
            packed |= (uint8_t)(v << bit);
        }
        dst_blk->qs[sid] = packed;
    }
    if (sid == 0) dst_blk->norm = __float2half(corrected_norm);
}

// === TURBO1_TCQ: GET_ROWS dequantize (rotated-domain trellis lookup; not used for KV) ===
#define QR_TURBO1_TCQ 2
static __device__ __forceinline__
void dequantize_turbo1_tcq(const void * vx, const int64_t ib, const int iqs, float2 & v) {
    const block_turbo1_tcq * x = (const block_turbo1_tcq *)vx;
    const float norm = __half2float(x[ib].norm);
    { const int bp = iqs;      const uint16_t raw = (uint16_t)x[ib].qs[bp>>3] | ((uint16_t)x[ib].qs[(bp>>3)+1] << 8);
      v.x = norm * d_turbo1_tcq_codebook[(raw >> (bp & 7)) & 0xFF]; }
    { const int bp = iqs + 64; const uint16_t raw = (uint16_t)x[ib].qs[bp>>3] | ((uint16_t)x[ib].qs[(bp>>3)+1] << 8);
      v.y = norm * d_turbo1_tcq_codebook[(raw >> (bp & 7)) & 0xFF]; }
}
