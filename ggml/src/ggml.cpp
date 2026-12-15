#include "ggml-impl.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <thread>

static std::terminate_handler previous_terminate_handler;

GGML_NORETURN static void ggml_uncaught_exception() {
    ggml_print_backtrace();
    if (previous_terminate_handler) {
        previous_terminate_handler();
    }
    abort(); // unreachable unless previous_terminate_handler was nullptr
}

static bool ggml_uncaught_exception_init = []{
    const char * GGML_NO_BACKTRACE = getenv("GGML_NO_BACKTRACE");
    if (GGML_NO_BACKTRACE) {
        return false;
    }
    const auto prev{std::get_terminate()};
    GGML_ASSERT(prev != ggml_uncaught_exception);
    previous_terminate_handler = prev;
    std::set_terminate(ggml_uncaught_exception);
    return true;
}();

// Parallel EXL3 n-gram gathers can race on first use. Publish the immutable
// table through C++ local-static initialization, once for all row formats.
const float * ggml_exl3_mul1_lut(void) {
    static const auto lut = [] {
        std::array<float, 4 * 255 + 1> values;
        const float k_inv  = GGML_FP16_TO_FP32(0x1eee);
        const float k_bias = GGML_FP16_TO_FP32(0xc931);
        for (size_t s = 0; s < values.size(); ++s) {
            const float h = (float) (1024 + s);
            values[s] = GGML_FP16_TO_FP32(GGML_FP32_TO_FP16(h * k_inv + k_bias));
        }
        return values;
    }();
    return lut.data();
}

// host feed (GGML_OP_HOST_FEED): waits on another host thread or a device, so it yields first and then
// sleeps; false after ~30 s
template <typename F>
static bool ggml_host_feed_spin(F && ok) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; !ok(); ++i) {
        if (i < 256) {
            std::this_thread::yield();
            continue;
        }
        if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(30)) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::microseconds(20));
    }
    return true;
}

size_t ggml_host_feed_size(size_t slot_size, int n_slot) {
    return GGML_PAD(sizeof(ggml_host_feed_ring), 256) + (size_t) n_slot*GGML_PAD(slot_size, 256);
}

ggml_host_feed_ring * ggml_host_feed_init(void * mem, size_t slot_size, int n_slot) {
    GGML_ASSERT(n_slot >= 2 && n_slot <= GGML_HOST_FEED_MAX_SLOTS);
    auto * feed = (ggml_host_feed_ring *) mem;
    memset(mem, 0, sizeof(ggml_host_feed_ring));
    feed->n_slot    = n_slot;
    feed->slot_size = GGML_PAD(slot_size, 256);
    feed->data      = (char *) mem + GGML_PAD(sizeof(ggml_host_feed_ring), 256);
    return feed;
}

void * ggml_host_feed_acquire(ggml_host_feed_ring * feed, int32_t seq) {
    GGML_ASSERT(seq > 0);
    const int32_t prev = seq - feed->n_slot; // the seq this slot held before
    const auto consumed = [feed, prev](int c) { return !feed->users[c] || feed->done[c] >= prev; };
    const bool ok = prev <= 0 || ggml_host_feed_spin([&] {
        for (int c = 0; c < GGML_HOST_FEED_MAX_CONSUMERS; ++c) {
            if (!consumed(c)) {
                return false;
            }
        }
        return true;
    });
    if (!ok) {
        // a graph that was never computed, or a consumer that stopped running the op: forget the consumer
        // instead of stalling every later seq
        for (int c = 0; c < GGML_HOST_FEED_MAX_CONSUMERS; ++c) {
            if (!consumed(c)) {
                GGML_LOG_WARN("%s: consumer %d never acknowledged seq %d, dropping it\n", __func__, c, prev);
                feed->users[c] = 0;
            }
        }
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return feed->data + (size_t) (seq % feed->n_slot)*feed->slot_size;
}

void ggml_host_feed_publish(ggml_host_feed_ring * feed, int32_t seq) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    feed->ready[seq % feed->n_slot] = seq;
}

const void * ggml_host_feed_wait(ggml_host_feed_ring * feed, int consumer, int32_t seq) {
    feed->users[consumer] = 1;
    const int slot = seq % feed->n_slot;
    if (!ggml_host_feed_spin([feed, slot, seq] { return feed->ready[slot] == seq; })) {
        GGML_ABORT("host feed: seq %d was never published", seq);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    return feed->data + (size_t) slot*feed->slot_size;
}

void ggml_host_feed_ack(ggml_host_feed_ring * feed, int consumer, int32_t seq) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    feed->done[consumer] = seq;
}
