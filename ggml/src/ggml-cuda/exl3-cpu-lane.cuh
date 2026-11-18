#pragma once

// CPU miss lane for device-routed EXL3 expert launches (EXP, GGML_EXL3_CPU_LANE=<host fraction>).
// A routed launch copies its host-resident experts over the bus before it can read them. With the
// lane on, the stage plan splits such a matrix by output block: the bus copies the first blocks,
// and the host computes the outputs of the rest from its own copy of the weights with the CPU's
// int8 kernel, at about the speed of one more link. Output blocks are independent (each has its
// own tile stream and Hadamard), so the two halves only meet in the launch's output rows.
// The plan publishes the jobs to mapped host memory; a fetch kernel after the launch waits for
// the host and writes its columns over the device's.

#include "common.cuh"

static constexpr int exl3_lane_max_jobs = 16;   // split (pair, expert) rows per launch
static constexpr int exl3_lane_max_dim  = 8192; // widest k or n the lane takes
// per job, in mapped memory: x [max_dim] F32, suh [max_dim] F16, svh [max_dim] F16
static constexpr size_t exl3_lane_in_bytes = size_t(exl3_lane_max_dim) * 8;

// Mapped host memory, one per device. The GPU writes the jobs then seq; the host writes y then done.
struct exl3_lane_box {
    volatile uint32_t seq;
    uint32_t pad0[31];
    volatile uint32_t done;
    uint32_t pad1[31];
    int32_t n_job;
    int32_t type;
    int32_t k;
    int32_t n;
    const void * w[exl3_lane_max_jobs];  // the expert's weights in host memory
    int32_t block0[exl3_lane_max_jobs];  // first output block the host computes
};

// Device memory, written by the stage plan and read by the fetch.
struct exl3_lane_state {
    uint32_t ticket;
    uint32_t misses;
    int32_t n_job;
    int32_t pair[exl3_lane_max_jobs];
    int32_t expert[exl3_lane_max_jobs];
    int32_t block0[exl3_lane_max_jobs];
};

// The lane's view for one launch; box is null when the lane does not take it.
struct exl3_lane_args {
    exl3_lane_box * box = nullptr;
    exl3_lane_state * st = nullptr;
    char * in = nullptr;        // job inputs
    const float * y = nullptr;  // job outputs, max_dim apart
    const float * x = nullptr;  // the launch's activations and their strides (elements)
    size_t x_nb1 = 0, x_nb2 = 0;
    int ne11 = 1;
    const uint16_t * suh = nullptr;
    const uint16_t * svh = nullptr;
    int k = 0;
    int type = 0;
    int link_num = 256;         // of 256: the share of a split matrix's output blocks the bus copies
    int land_every = 0;         // every land_every-th miss is copied whole instead (it may land in the cache); 0 = none
    int32_t * census = nullptr; // EXP: [0] launches so far, then a ring of staged-miss counts per launch
    // Peer lane (EXP, GGML_EXL3_PEER_LANE=1): the next device serves the jobs in place of the host.
    // Every launch then publishes (also with no jobs) and waits for its peer, so the devices' tickets
    // advance together. peer_*: the mailbox of the device this one serves.
    bool always = false;
    const exl3_lane_box * peer_box = nullptr;
    const char * peer_in = nullptr;
    float * peer_y = nullptr;
};

static constexpr int exl3_census_ring = 1 << 16;
// EXP: GGML_EXL3_MISS_CENSUS=1 logs how the staged misses of each decode launch split across devices.
int32_t * ggml_cuda_exl3_miss_census(int device);

exl3_lane_args ggml_cuda_exl3_lane_begin(int device, ggml_type type, int k, int n, size_t expert_size);

// After the launch into y ([pair][n]): the host's columns replace the device's.
void ggml_cuda_exl3_lane_fetch(const exl3_lane_args & lane, float * y, int n, cudaStream_t stream);
