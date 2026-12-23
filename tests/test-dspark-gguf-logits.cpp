// Manual cross-runtime check with the Inkling-2 Mini target and upstream DSpark
// drafter. Build against either this tree or llama.cpp 3b72f5d93 (-DUPSTREAM).
// Arguments: target.gguf draft.gguf logits.f32 [upstream.f32]. The optional
// oracle checks every greedy draft position without requiring identical kernels.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char * why) {
    if (!ok) throw std::runtime_error(why);
}

int main(int argc, char ** argv) {
    if (argc != 4 && argc != 5) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * target = llama_model_load_from_file(argv[1], mp);
    auto * draft = llama_model_load_from_file(argv[2], mp);
    check(target && draft, "load models");
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = 32;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.offload_kqv = false;
    cp.op_offload = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto * target_ctx = llama_init_from_model(target, cp);
    check(target_ctx, "target context");
    cp.ctx_other = target_ctx;
    auto * ctx = llama_init_from_model(draft, cp);
    check(ctx, "draft context");
    llama_set_causal_attn(ctx, false);

    constexpr int n_ctx_rows = 4, n_block = 8, width = 2304, taps = 4;
    std::vector<float> raw(n_ctx_rows * width * taps);
    uint32_t rng = 123;
    for (float & v : raw) {
        rng = rng * 1664525u + 1013904223u;
        v = float(rng >> 8) / 8388608.0f - 1.0f;
    }
#ifdef UPSTREAM
    auto * batch = llama_batch_ext_init(ctx);
    llama_set_embeddings_nextn(ctx, true, false);
    for (int i = 0; i < n_ctx_rows; ++i) {
        const int idx = llama_batch_ext_add_embd(batch, 0, {raw.data() + i*width*taps, 1, width*taps});
        check(idx == i && llama_batch_ext_set_pos(batch, idx, &i), "inject row");
    }
    check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "inject");
    float * last = llama_get_embeddings_nextn_ith(ctx, n_ctx_rows - 1);
    check(last, "missing context mix");
    std::vector<float> state(n_block * width);
    std::copy_n(last, width, state.data());
    llama_batch_ext_clear(batch);
    for (int i = 0; i < n_block; ++i) {
        const int pos = i + n_ctx_rows;
        const int idx = llama_batch_ext_add_token(batch, 0, i ? 0 : 100);
        check(idx == i && llama_batch_ext_set_pos(batch, idx, &pos) &&
              llama_batch_ext_set_embd_state(batch, idx, {state.data() + i*width, 1, width}) &&
              llama_batch_ext_set_output_logits(batch, idx, true), "draft token");
    }
    check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "draft");
    llama_batch_ext_free(batch);
#else
    llama_set_dflash_fused_inject(ctx, true);
    auto run = [&](int count, bool inject) {
        auto batch = llama_batch_init(count, inject ? width*taps : 0, 1);
        batch.n_tokens = count;
        if (inject) std::copy(raw.begin(), raw.end(), batch.embd);
        for (int i = 0; i < count; ++i) {
            if (!inject) batch.token[i] = i ? 0 : 100;
            batch.pos[i] = inject ? i : i + n_ctx_rows;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = !inject;
        }
        check(llama_decode(ctx, batch) == 0, "decode");
        llama_batch_free(batch);
    };
    run(n_ctx_rows, true);
    run(n_block, false);
#endif
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(draft));
    std::ofstream out(argv[3], std::ios::binary);
    std::ifstream oracle;
    std::vector<float> expected(vocab);
    if (argc == 5) oracle.open(argv[4], std::ios::binary);
    for (int i = 1; i < n_block; ++i) {
        float * row = llama_get_logits_ith(ctx, i);
        check(row && std::all_of(row, row+vocab, [](float v) { return std::isfinite(v); }), "invalid logits");
        if (argc == 5) {
            check(bool(oracle.read(reinterpret_cast<char *>(expected.data()), vocab*sizeof(float))), "missing oracle row");
            check(std::max_element(row, row + vocab) - row ==
                  std::max_element(expected.begin(), expected.end()) - expected.begin(), "draft token differs from upstream");
        }
        out.write(reinterpret_cast<const char *>(row), vocab*sizeof(float));
    }
    out.close();
    if (argc == 5) check(oracle.peek() == std::ifstream::traits_type::eof(), "extra oracle rows");
    check(!out.fail(), "write logits");
    llama_free(ctx);
    llama_free(target_ctx);
    llama_model_free(draft);
    llama_model_free(target);
    llama_backend_free();
}
