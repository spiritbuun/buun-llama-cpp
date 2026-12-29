#include "llama-model.h"

#include "ggml-turbo-meansub.h"
#include "llama-arch.h"
#include "llama-ext.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "llama-cparams.h"
#include "llama-model-loader.h"
#include "llama-sha256.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-vram-demand.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"

#include "llama.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-moe-store.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cassert>
#include <cfloat>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static llama_model * llama_model_mapping(llm_arch arch, const llama_model_params & params) {
    switch (arch) {
        case LLM_ARCH_CLIP:
            return new llama_model_clip(params);
        case LLM_ARCH_LLAMA:
            return new llama_model_llama(params);
        case LLM_ARCH_LLAMA4:
            return new llama_model_llama4(params);
        case LLM_ARCH_LLAMA_EMBED:
            return new llama_model_llama_embed(params);
        case LLM_ARCH_MAINCODER:
            return new llama_model_maincoder(params);
        case LLM_ARCH_TALKIE:
            return new llama_model_talkie(params);
        case LLM_ARCH_DECI:
            return new llama_model_deci(params);
        case LLM_ARCH_BAICHUAN:
            return new llama_model_baichuan(params);
        case LLM_ARCH_FALCON:
            return new llama_model_falcon(params);
        case LLM_ARCH_GROK:
            return new llama_model_grok(params);
        case LLM_ARCH_STARCODER:
            return new llama_model_starcoder(params);
        case LLM_ARCH_REFACT:
            return new llama_model_refact(params);
        case LLM_ARCH_BERT:
            return new llama_model_bert(params);
        case LLM_ARCH_JINA_BERT_V2:
            return new llama_model_jina_bert_v2(params);
        case LLM_ARCH_JINA_BERT_V3:
            return new llama_model_jina_bert_v3(params);
        case LLM_ARCH_NOMIC_BERT:
            return new llama_model_nomic_bert(params);
        case LLM_ARCH_NOMIC_BERT_MOE:
            return new llama_model_nomic_bert_moe(params);
        case LLM_ARCH_MODERN_BERT:
            return new llama_model_modern_bert(params);
        case LLM_ARCH_NEO_BERT:
            return new llama_model_neo_bert(params);
        case LLM_ARCH_EUROBERT:
            return new llama_model_eurobert(params);
        case LLM_ARCH_BLOOM:
            return new llama_model_bloom(params);
        case LLM_ARCH_MPT:
            return new llama_model_mpt(params);
        case LLM_ARCH_STABLELM:
            return new llama_model_stablelm(params);
        case LLM_ARCH_MELLUM:
            return new llama_model_mellum(params);
        case LLM_ARCH_NANBEIGE:
            return new llama_model_nanbeige(params);
        case LLM_ARCH_QWEN:
            return new llama_model_qwen(params);
        case LLM_ARCH_QWEN2:
            return new llama_model_qwen2(params);
        case LLM_ARCH_DREAM:
            return new llama_model_dream(params);
        case LLM_ARCH_LLADA:
            return new llama_model_llada(params);
        case LLM_ARCH_LLADA_MOE:
            return new llama_model_llada_moe(params);
        case LLM_ARCH_RND1:
            return new llama_model_rnd1(params);
        case LLM_ARCH_QWEN2VL:
            return new llama_model_qwen2vl(params);
        case LLM_ARCH_QWEN2MOE:
            return new llama_model_qwen2moe(params);
        case LLM_ARCH_QWEN3:
            return new llama_model_qwen3(params);
        case LLM_ARCH_QWEN3MOE:
            return new llama_model_qwen3moe(params);
        case LLM_ARCH_QWEN3VL:
            return new llama_model_qwen3vl(params);
        case LLM_ARCH_QWEN3VLMOE:
            return new llama_model_qwen3vlmoe(params);
        case LLM_ARCH_QWEN3TTS:
            return new llama_model_qwen3tts(params);
        case LLM_ARCH_POCKETTTS:
            return new llama_model_pockettts(params);
        case LLM_ARCH_PHI2:
            return new llama_model_phi2(params);
        case LLM_ARCH_PHI3:
            return new llama_model_phi3(params);
        case LLM_ARCH_PHIMOE:
            return new llama_model_phimoe(params);
        case LLM_ARCH_PLAMO:
            return new llama_model_plamo(params);
        case LLM_ARCH_PLAMO2:
            return new llama_model_plamo2(params);
        case LLM_ARCH_PLAMO3:
            return new llama_model_plamo3(params);
        case LLM_ARCH_GPT2:
            return new llama_model_gpt2(params);
        case LLM_ARCH_CODESHELL:
            return new llama_model_codeshell(params);
        case LLM_ARCH_ORION:
            return new llama_model_orion(params);
        case LLM_ARCH_INTERNLM2:
            return new llama_model_internlm2(params);
        case LLM_ARCH_MINICPM3:
            return new llama_model_minicpm3(params);
        case LLM_ARCH_GEMMA:
            return new llama_model_gemma(params);
        case LLM_ARCH_GEMMA2:
            return new llama_model_gemma2(params);
        case LLM_ARCH_GEMMA3:
            return new llama_model_gemma3(params);
        case LLM_ARCH_GEMMA3N:
            return new llama_model_gemma3n(params);
        case LLM_ARCH_GEMMA4:
            return new llama_model_gemma4(params);
        case LLM_ARCH_GEMMA4_ASSISTANT:
            return new llama_model_gemma4_assistant(params);
        case LLM_ARCH_GEMMA_EMBEDDING:
            return new llama_model_gemma_embedding(params);
        case LLM_ARCH_GEMMA_EMBEDDING2:
            return new llama_model_gemma_embedding2(params);
        case LLM_ARCH_STARCODER2:
            return new llama_model_starcoder2(params);
        case LLM_ARCH_MAMBA:
            return new llama_model_mamba(params);
        case LLM_ARCH_MAMBA2:
            return new llama_model_mamba2(params);
        case LLM_ARCH_MAPLE:
            return new llama_model_maple(params);
        case LLM_ARCH_JAMBA:
            return new llama_model_jamba(params);
        case LLM_ARCH_XVERSE:
            return new llama_model_xverse(params);
        case LLM_ARCH_COMMAND_R:
            return new llama_model_command_r(params);
        case LLM_ARCH_COHERE2:
            return new llama_model_cohere2(params);
        case LLM_ARCH_COHERE2MOE:
            return new llama_model_cohere2moe(params);
        case LLM_ARCH_DBRX:
            return new llama_model_dbrx(params);
        case LLM_ARCH_OLMO:
            return new llama_model_olmo(params);
        case LLM_ARCH_OLMO2:
            return new llama_model_olmo2(params);
        case LLM_ARCH_OLMOE:
            return new llama_model_olmoe(params);
        case LLM_ARCH_MUSE_GLIMMER:
            return new llama_model_muse_glimmer(params);
        case LLM_ARCH_OPENELM:
            return new llama_model_openelm(params);
        case LLM_ARCH_GPTNEOX:
            return new llama_model_gptneox(params);
        case LLM_ARCH_ARCTIC:
            return new llama_model_arctic(params);
        case LLM_ARCH_DEEPSEEK:
            return new llama_model_deepseek(params);
        case LLM_ARCH_DEEPSEEK2:
            return new llama_model_deepseek2(params);
        case LLM_ARCH_DEEPSEEK2OCR:
            return new llama_model_deepseek2ocr(params);
        case LLM_ARCH_DEEPSEEK32:
            return new llama_model_deepseek32(params);
        case LLM_ARCH_DOTS3NOTE:
            return new llama_model_dots3note(params);
        case LLM_ARCH_DEEPSEEK4:
            return new llama_model_deepseek4(params);
        case LLM_ARCH_DEEPSEEK41:
            return new llama_model_deepseek41(params);
        case LLM_ARCH_GLM_DSA:
            return new llama_model_glm_dsa(params);
        case LLM_ARCH_MISTRAL4:
            return new llama_model_mistral4(params);
        case LLM_ARCH_NEMOCHONK:
            return new llama_model_nemochonk(params);
        case LLM_ARCH_CHATGLM:
            return new llama_model_chatglm(params);
        case LLM_ARCH_GLM4:
            return new llama_model_glm4(params);
        case LLM_ARCH_GLM4_MOE:
            return new llama_model_glm4_moe(params);
        case LLM_ARCH_BITNET:
            return new llama_model_bitnet(params);
        case LLM_ARCH_T5:
            return new llama_model_t5(params);
        case LLM_ARCH_T5ENCODER:
            return new llama_model_t5encoder(params);
        case LLM_ARCH_JAIS:
            return new llama_model_jais(params);
        case LLM_ARCH_JAIS2:
            return new llama_model_jais2(params);
        case LLM_ARCH_NEMOTRON:
            return new llama_model_nemotron(params);
        case LLM_ARCH_NEMOTRON_H:
            return new llama_model_nemotron_h(params);
        case LLM_ARCH_NEMOTRON_H_MOE:
            return new llama_model_nemotron_h_moe(params);
        case LLM_ARCH_EXAONE:
            return new llama_model_exaone(params);
        case LLM_ARCH_EXAONE4:
            return new llama_model_exaone4(params);
        case LLM_ARCH_EXAONE_MOE:
            return new llama_model_exaone_moe(params);
        case LLM_ARCH_RWKV6:
            return new llama_model_rwkv6(params);
        case LLM_ARCH_RWKV6QWEN2:
            return new llama_model_rwkv6qwen2(params);
        case LLM_ARCH_RWKV7:
            return new llama_model_rwkv7(params);
        case LLM_ARCH_ARWKV7:
            return new llama_model_arwkv7(params);
        case LLM_ARCH_GRANITE:
            return new llama_model_granite(params);
        case LLM_ARCH_GRANITE_MOE:
            return new llama_model_granite_moe(params);
        case LLM_ARCH_GRANITE_SWITCH:
            return new llama_model_granite_switch(params);
        case LLM_ARCH_MINICPM:
            return new llama_model_minicpm(params);
        case LLM_ARCH_GRANITE_HYBRID:
            return new llama_model_granite_hybrid(params);
        case LLM_ARCH_GRANITE_SWA:
            return new llama_model_granite_swa(params);
        case LLM_ARCH_CHAMELEON:
            return new llama_model_chameleon(params);
        case LLM_ARCH_WAVTOKENIZER_DEC:
            return new llama_model_wavtokenizer_dec(params);
        case LLM_ARCH_PLM:
            return new llama_model_plm(params);
        case LLM_ARCH_BAILINGMOE:
            return new llama_model_bailingmoe(params);
        case LLM_ARCH_BAILINGMOE2:
            return new llama_model_bailingmoe2(params);
        case LLM_ARCH_BAILINGMOE3:
            return new llama_model_bailingmoe3(params);
        case LLM_ARCH_SEED_OSS:
            return new llama_model_seed_oss(params);
        case LLM_ARCH_DOTS1:
            return new llama_model_dots1(params);
        case LLM_ARCH_ARCEE:
            return new llama_model_arcee(params);
        case LLM_ARCH_AFMOE:
            return new llama_model_afmoe(params);
        case LLM_ARCH_LAGUNA:
            return new llama_model_laguna(params);
        case LLM_ARCH_ERNIE4_5:
            return new llama_model_ernie4_5(params);
        case LLM_ARCH_ERNIE4_5_MOE:
            return new llama_model_ernie4_5_moe(params);
        case LLM_ARCH_PADDLEOCR:
            return new llama_model_paddleocr(params);
        case LLM_ARCH_HUNYUAN_MOE:
            return new llama_model_hunyuan_moe(params);
        case LLM_ARCH_HUNYUAN_VL:
            return new llama_model_hunyuan_vl(params);
        case LLM_ARCH_HUNYUAN_DENSE:
            return new llama_model_hunyuan_dense(params);
        case LLM_ARCH_HY_V3:
            return new llama_model_hy_v3(params);
        case LLM_ARCH_HY_V4:
            return new llama_model_hy_v4(params);
        case LLM_ARCH_SMOLLM3:
            return new llama_model_smollm3(params);
        case LLM_ARCH_OPENAI_MOE:
            return new llama_model_openai_moe(params);
        case LLM_ARCH_FALCON_H1:
            return new llama_model_falcon_h1(params);
        case LLM_ARCH_INKLING2:
            return new llama_model_inkling2(params);
        case LLM_ARCH_INKLING2_LOOP:
            return new llama_model_inkling2_loop(params);
        case LLM_ARCH_LFM2:
            return new llama_model_lfm2(params);
        case LLM_ARCH_LFM2MOE:
            return new llama_model_lfm2moe(params);
        case LLM_ARCH_SMALLTHINKER:
            return new llama_model_smallthinker(params);
        case LLM_ARCH_GROVEMOE:
            return new llama_model_grovemoe(params);
        case LLM_ARCH_APERTUS:
            return new llama_model_apertus(params);
        case LLM_ARCH_MINIMAX_01:
            return new llama_model_minimax_01(params);
        case LLM_ARCH_MINIMAX_M2:
            return new llama_model_minimax_m2(params);
        case LLM_ARCH_MINIMAX_M3:
            return new llama_model_minimax_m3(params);
        case LLM_ARCH_HRM_TEXT:
            return new llama_model_hrm_text(params);
        case LLM_ARCH_COGVLM:
            return new llama_model_cogvlm(params);
        case LLM_ARCH_PANGU_EMBED:
            return new llama_model_pangu_embed(params);
        case LLM_ARCH_QWEN3NEXT:
            return new llama_model_qwen3next(params);
        case LLM_ARCH_QWEN35:
            return new llama_model_qwen35(params);
        case LLM_ARCH_QWEN35MOE:
            return new llama_model_qwen35moe(params);
        case LLM_ARCH_CLEF:
            return new llama_model_clef(params);
        case LLM_ARCH_QWEN4EXP:
            return new llama_model_qwen4exp(params);
        case LLM_ARCH_MISTRAL3:
            return new llama_model_mistral3(params);
        case LLM_ARCH_EAGLE3:
            return new llama_model_eagle3(params);
        case LLM_ARCH_DFLASH:
            return new llama_model_dflash(params);
        case LLM_ARCH_MIMO2:
            return new llama_model_mimo2(params);
        case LLM_ARCH_KIMI_LINEAR:
            return new llama_model_kimi_linear(params);
        case LLM_ARCH_KIMI_K3:
            return new llama_model_kimi_k3(params);
        case LLM_ARCH_GLM5_NEXT:
            return new llama_model_glm5_next(params);
        case LLM_ARCH_STEP35:
            return new llama_model_step35(params);
        case LLM_ARCH_SPARK2_5:
            return new llama_model_spark2_5(params);
        case LLM_ARCH_DFLASH_DRAFT:
            return new llama_model_dflash_draft(params);
        case LLM_ARCH_K2_HORIZON:
            return new llama_model_k2_horizon(params);
        case LLM_ARCH_GEMMA4_DFLASH_DRAFT:
            return new llama_model_gemma4_dflash_draft(params);
        default:
            throw std::runtime_error(std::string("unsupported model architecture: '") + llm_arch_name(arch) + "'");
    }

}

llama_model * llama_model_create(llm_arch arch, const llama_model_params & params) {
    llama_model * model = llama_model_mapping(arch, params);

    if (model != nullptr) {
        model->arch = arch;
        if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR && !llm_arch_supports_sm_tensor(arch)) {
            throw std::runtime_error(std::string("LLAMA_SPLIT_MODE_TENSOR not implemented for architecture '") + llm_arch_name(arch) + "'");
        }
    }

    return model;
}

llama_model * llama_model_create(llama_model_loader & ml, const llama_model_params & params) {
    llm_arch arch = ml.get_arch();
    if (arch == LLM_ARCH_UNKNOWN) {
        throw std::runtime_error("unknown model architecture: '" + ml.get_arch_name() + "'");
    }

    return llama_model_create(arch, params);
}

struct ggml_backend_meta_split_state llama_meta_device_get_split_state(const struct ggml_tensor * tensor, void * userdata) {
    const llama_meta_device_get_split_state_userdata * ud = (const llama_meta_device_get_split_state_userdata *) userdata;
    const llama_hparams & hparams = ud->model->hparams;
    const std::string tensor_name = tensor->name;
    // EXL3 sign/scale vectors must follow the exact shard of their owning weight,
    // including repeated segments and rank rotation. Expert vectors are [dim, expert]
    // while the packed weights are [K, N, expert]. Other quant formats keep their
    // existing scale-grid rules below.
    const size_t suffix_pos = tensor_name.rfind('.');
    const std::string suffix = suffix_pos == std::string::npos ? "" : tensor_name.substr(suffix_pos + 1);
    if (suffix == "scale" || suffix == "input_scale") {
        const ggml_tensor * weight = ud->model->get_tensor((tensor_name.substr(0, suffix_pos + 1) + "weight").c_str());
        if (weight != nullptr && ggml_type_is_exl3(weight->type)) {
            auto split = llama_meta_device_get_split_state(weight, userdata);
            const int vector_axis = suffix == "input_scale" ? 0 : 1;
            if (split.axis == vector_axis) {
                split.axis = GGML_BACKEND_SPLIT_AXIS_0;
                return split;
            }
            if (split.axis == GGML_BACKEND_SPLIT_AXIS_2) {
                split.axis = GGML_BACKEND_SPLIT_AXIS_1;
                return split;
            }
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
    }
    // A LoRA pair must follow the exact shard of the weight it adapts: lora_a [n_in, r] on the weight's input
    // axis, lora_b [r, n_out] on its output axis. The other half is mirrored, as are both halves when whole
    // experts are assigned to devices (LLAMA_SPLIT_EXPERTS=parallel).
    if (suffix == "lora_a" || suffix == "lora_b") {
        const ggml_tensor * weight = ud->model->get_tensor(tensor_name.substr(0, suffix_pos).c_str());
        if (weight != nullptr) {
            const auto split = llama_meta_device_get_split_state(weight, userdata);
            if (split.axis == (suffix == "lora_a" ? GGML_BACKEND_SPLIT_AXIS_0 : GGML_BACKEND_SPLIT_AXIS_1)) {
                return split;
            }
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    }
    const bool is_dsv4 = ud->model->arch == LLM_ARCH_DEEPSEEK4 || ud->model->arch == LLM_ARCH_DEEPSEEK41 ||
        (ud->model->arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0);
    const bool is_glm5_next = ud->model->arch == LLM_ARCH_GLM5_NEXT;
    const bool is_qwen_hybrid = ud->model->arch == LLM_ARCH_QWEN3NEXT ||
        ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE ||
        ud->model->arch == LLM_ARCH_QWEN4EXP || ud->model->arch == LLM_ARCH_CLEF;

    static const std::regex pattern_q_weight        ("blk\\.\\d*\\.attn_q.weight");
    static const std::regex pattern_kv_weight       ("blk\\.\\d*\\.attn_(k|v).weight");
    static const std::regex pattern_v_exps_weight   ("blk\\.\\d*\\.attn_v_exps.weight"); // K2 Horizon MoVA
    static const std::regex pattern_qkv_weight      ("blk\\.\\d*\\.attn_qkv(_gate)?\\.weight");
    static const std::regex pattern_q_scale         ("blk\\.\\d*\\.attn_q.scale");
    static const std::regex pattern_kv_scale        ("blk\\.\\d*\\.attn_(k|v).scale");
    static const std::regex pattern_qkv_scale       ("blk\\.\\d*\\.attn_qkv(_gate)?\\.scale");
    static const std::regex pattern_q_bias          ("blk\\.\\d*\\.attn_q\\.bias");
    static const std::regex pattern_kv_bias         ("blk\\.\\d*\\.attn_(k|v)\\.bias");
    static const std::regex pattern_qkv_bias        ("blk\\.\\d*\\.attn_qkv.bias");
    static const std::regex pattern_qk_norm         ("blk\\.\\d*\\.attn_(q|k)_norm\\.weight");
    // cache tensors carry the per-model meansub id since the multi-model isolation work
    // (cache_k_l0_ms0). Composite cache tags precede k/v (cache_idx_k_l0_ms0);
    // a full-match without the suffix silently demotes the KV cache to
    // MIRRORED on the meta device, and set_rows then asserts against axis-0 K/V values
    // (test-llama-archs abort; the -sm tensor abort in task #27 is the same break).
    static const std::regex pattern_kv_cache        ("cache_([a-z0-9]+_)?(k|v)_l\\d+(_ms\\d+)?");
    static const std::regex pattern_idx_cache       ("cache_idx_(k|v)_l\\d+(_ms\\d+)?");
    static const std::regex pattern_dsv4_state      ("dsv4_(csa|hca|lid)_state_(kv|score)_l\\d*");
    static const std::regex pattern_attn_sinks      ("blk\\.\\d*\\.attn_sinks.weight");
    static const std::regex pattern_attn_out_weight ("blk\\.\\d*\\.attn_output.weight");
    static const std::regex pattern_attn_out_bias   ("blk\\.\\d*\\.attn_output.bias");
    static const std::regex pattern_attn_out_a_weight("blk\\.\\d*\\.attn_output_a\\.weight");
    static const std::regex pattern_attn_out_b_weight("blk\\.\\d*\\.attn_output_b\\.weight");
    static const std::regex pattern_attn_q_b_weight ("blk\\.\\d*\\.attn_q_b\\.weight");
    static const std::regex pattern_attn_out_a_scale ("blk\\.\\d*\\.attn_output_a\\.scale");
    static const std::regex pattern_attn_out_b_scale ("blk\\.\\d*\\.attn_output_b\\.scale");
    static const std::regex pattern_attn_q_b_scale   ("blk\\.\\d*\\.attn_q_b\\.scale");
    static const std::regex pattern_attn_gate_weight("blk\\.\\d*\\.attn_gate.weight");
    static const std::regex pattern_attn_gate_scale ("blk\\.\\d*\\.attn_gate.scale");

    static const std::regex pattern_ssm_dt          ("blk\\.\\d*\\.ssm_dt.bias");
    static const std::regex pattern_ssm_a           ("blk\\.\\d*\\.ssm_a");
    static const std::regex pattern_ssm_alpha       ("blk\\.\\d*\\.ssm_alpha.weight");
    static const std::regex pattern_ssm_beta        ("blk\\.\\d*\\.ssm_beta.weight");
    static const std::regex pattern_ssm_beta_alpha  ("blk\\.\\d*\\.ssm_ba.weight");
    static const std::regex pattern_ssm_beta_alpha_cat("blk\\.\\d*\\.ssm_beta_alpha\\.weight");
    static const std::regex pattern_r_cache         ("cache_r_l\\d*");
    static const std::regex pattern_ple_r_cache     ("cache_ple_r_l\\d*");
    static const std::regex pattern_s_cache         ("cache_s_l\\d*");
    // DFlash GDN rollback tape (llama_context::allocate_tape_gpu): shards must line up
    // with the GDN input tensors the graph-embedded copies slice from — k plain per-head,
    // v/gate/beta in qwen35's k-group-interleaved v-head order, qkv in conv channel layout.
    // static: this callback runs per tensor on every split-state cache rebuild — don't
    // recompile the NFAs each call
    static const std::regex pattern_tape_k   ("dflash_tape_k_l\\d+");
    static const std::regex pattern_tape_vgb ("dflash_tape_(v|g|b)_l\\d+");
    static const std::regex pattern_tape_qkv ("dflash_tape_qkv_l\\d+");
    static const std::regex pattern_ssm_conv1d      ("blk\\.\\d*\\.ssm_conv1d.weight");
    static const std::regex pattern_ssm_out_weight  ("blk\\.\\d*\\.ssm_out.weight");
    static const std::regex pattern_glm_kda_conv    ("blk\\.\\d*\\.ssm_conv1d_(q|k|v)\\.weight");
    static const std::regex pattern_glm_kda_gate_b  ("blk\\.\\d*\\.ssm_(f|g)_b\\.weight");
    static const std::regex pattern_glm_mla_kv_b    ("blk\\.\\d*\\.attn_(k|v)_b\\.weight");

    static const std::regex pattern_ffn_up_weight     ("blk\\.\\d*\\.ffn_up(_exps)?.weight");
    static const std::regex pattern_ffn_up_scale      ("blk\\.\\d*\\.ffn_up.scale");
    static const std::regex pattern_ffn_up_bias       ("blk\\.\\d*\\.ffn_up(_exps)?.bias");
    static const std::regex pattern_ffn_gate_weight   ("blk\\.\\d*\\.ffn_gate(_exps)?.weight");
    static const std::regex pattern_ffn_gate_scale    ("blk\\.\\d*\\.ffn_gate.scale");
    static const std::regex pattern_ffn_gate_bias     ("blk\\.\\d*\\.ffn_gate(_exps)?.bias");
    static const std::regex pattern_ffn_gate_up_weight("blk\\.\\d*\\.ffn_gate_up(_exps)?.weight");
    static const std::regex pattern_ffn_gate_up_scale ("blk\\.\\d*\\.ffn_gate_up.scale");
    static const std::regex pattern_ffn_down_weight   ("blk\\.\\d*\\.ffn_down(_exps)?.weight");
    static const std::regex pattern_ffn_down_bias         ("blk\\.\\d*\\.ffn_down.bias");
    static const std::regex pattern_ffn_down_exps_bias    ("blk\\.\\d*\\.ffn_down_exps.bias");
    static const std::regex pattern_ffn_up_exps_any      ("blk\\.\\d*\\.ffn_up_exps\\.(weight|scale|input_scale)");
    static const std::regex pattern_ffn_gate_exps_any    ("blk\\.\\d*\\.ffn_gate_exps\\.(weight|scale|input_scale)");
    static const std::regex pattern_ffn_gate_up_exps_any ("blk\\.\\d*\\.ffn_gate_up_exps\\.(weight|scale|input_scale)");
    static const std::regex pattern_ffn_down_exps_any    ("blk\\.\\d*\\.ffn_down_exps\\.(weight|scale|input_scale)");
    // Expert parallelism needs every routed row to stay on one device between the up/gate projection and
    // the down projection; per-expert biases (added on all devices as partial sums) would break that, so
    // models with expert biases keep the sliced layout until the bias add learns the expert window.
    // Slicing decodes faster on the models measured, so expert parallelism is opt-in (LLAMA_SPLIT_EXPERTS=parallel).
    static const bool expert_parallel_env = [] {
        const char * env = std::getenv("LLAMA_SPLIT_EXPERTS");
        return env != nullptr && std::string(env) == "parallel";
    }();
    const bool expert_parallel = expert_parallel_env &&
        ud->model->get_tensor("blk.0.ffn_down_exps.bias") == nullptr &&
        ud->model->get_tensor("blk.0.ffn_up_exps.bias") == nullptr &&
        ud->model->get_tensor("blk.0.ffn_gate_exps.bias") == nullptr;
    static const std::regex pattern_ffn_up_shexp_weight   ("blk\\.\\d*\\.ffn_up_shexp.weight");
    static const std::regex pattern_ffn_gate_shexp_weight ("blk\\.\\d*\\.ffn_gate_shexp.weight");
    static const std::regex pattern_ffn_down_shexp_weight ("blk\\.\\d*\\.ffn_down_shexp.weight");
    static const std::regex pattern_ffn_up_shexp_scale    ("blk\\.\\d*\\.ffn_up_shexp.scale");
    static const std::regex pattern_ffn_gate_shexp_scale  ("blk\\.\\d*\\.ffn_gate_shexp.scale");
    static const std::regex pattern_ffn_down_shexp_scale  ("blk\\.\\d*\\.ffn_down_shexp.scale");

    static const std::regex pattern_output_weight("output\\.weight");
    static const std::regex pattern_output_scale ("output\\.scale");
    static const std::regex pattern_output_bias  ("output\\.bias");

    struct tensor_config {
        ggml_backend_meta_split_axis axis;

        const ggml_tensor * tensor_axis_0;

        uint32_t il;
        size_t   rotation; // when assigning tensor slices, rotate how the rounding is done for more even allocation
    };

    // the layers in a tensor can be inhomogeneous, if the pattern is cleanly divided by the number of GPUs there can be aliasing effects,
    //     count only the same type of previous layers to avoid this
    auto get_il_eff = [&](const size_t il){
        size_t ret = 0;
        const bool il_is_recr = hparams.is_recr(il);
        const bool il_is_swa  = hparams.is_swa(il);
        for (size_t il_prev = 0; il_prev < il; il_prev++) {
            ret += hparams.is_recr(il_prev) == il_is_recr && hparams.is_swa(il_prev) == il_is_swa;
        }
        return ret;
    };

    auto get_tensor_config_impl = [&](
                const ggml_backend_meta_split_axis axis, const std::string & suffix = "", const std::string & suffix_fallback = "") -> tensor_config {
        uint32_t il;
        std::string prefix;
        // NOTE: the per-layer rotation spreads shard bytes evenly across devices regardless of
        // tensor_split; common/fit.cpp's SPLIT_MODE_TENSOR capacity math (n_devs x the tightest
        // device) assumes exactly this placement policy
        size_t rotation;
        if (tensor_name.substr(0, 4) == "blk.") {
            const size_t length_prefix = tensor_name.find('.', 4);
            GGML_ASSERT(length_prefix != std::string::npos);
            prefix = tensor_name.substr(0, length_prefix + 1);
            il = std::stoull(tensor_name.substr(4, length_prefix));
            rotation = get_il_eff(il) % ud->n_devices;
        } else if (tensor_name.substr(0, 6) == "cache_" || tensor_name.substr(0, 12) == "dflash_tape_") {
            const size_t layer_index_start = tensor_name.rfind("_l");
            GGML_ASSERT(layer_index_start != std::string::npos);
            il = std::stoull(tensor_name.substr(layer_index_start + 2));
            prefix = "blk." + std::to_string(il) + ".";
            rotation = get_il_eff(il) % ud->n_devices;
        } else {
            il = 0;
            rotation = hparams.n_layer() % ud->n_devices;
        }
        const ggml_tensor * tensor_axis_0 = suffix.empty() ? tensor : ud->model->get_tensor((prefix + suffix).c_str());
        if (tensor_axis_0 == nullptr) {
            GGML_ASSERT(!suffix_fallback.empty());
            tensor_axis_0 = ud->model->get_tensor((prefix + suffix_fallback).c_str());
        }
        GGML_ASSERT(tensor_axis_0 != nullptr);
        return {axis, tensor_axis_0, il, rotation};
    };
    // Quantization scales follow their weight's output rows: a per-channel scale is a vector (rows on
    // axis 0) while a group-wise scale grid is [group, row] (rows on axis 1).
    auto scale_rows_axis = [](const ggml_tensor * t) {
        return t->ne[1] > 1 ? GGML_BACKEND_SPLIT_AXIS_1 : GGML_BACKEND_SPLIT_AXIS_0;
    };

    auto get_tensor_config = [&]() -> tensor_config {
        if (ud->model->arch == LLM_ARCH_HRM_TEXT) {
            // aliased cache slots cannot satisfy the meta-split invariants, so replicate all tensors
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, tensor, 0, 0};
        }
        if (is_dsv4) {
            if (std::regex_match(tensor_name, pattern_kv_cache) ||
                    std::regex_match(tensor_name, pattern_dsv4_state)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output_a.weight");
            }
            if (ggml_nelements(tensor) > 1 && std::regex_match(tensor_name, pattern_attn_q_b_scale)) {
                return get_tensor_config_impl(scale_rows_axis(tensor), "attn_q_b.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2);
            }
            if (ggml_nelements(tensor) > 1 && std::regex_match(tensor_name, pattern_attn_out_a_scale)) {
                return get_tensor_config_impl(scale_rows_axis(tensor), "attn_output_a.weight");
            }
            if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
            }
            if (ggml_nelements(tensor) > 1 && std::regex_match(tensor_name, pattern_attn_out_b_scale)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output_b.weight");
            }
        }
        if (is_glm5_next) {
            // the MLA cache holds one shared latent head, so every device needs all of it
            if (std::regex_match(tensor_name, pattern_kv_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            // KDA: every per-channel and per-head tensor follows the head split of qkv/attn_output
            if (std::regex_match(tensor_name, pattern_glm_kda_conv)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_glm_kda_gate_b) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
            }
            // MLA: q_b, the absorbed k_b/v_b and attn_output split by head
            if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
            }
            if (ggml_nelements(tensor) > 1 && std::regex_match(tensor_name, pattern_attn_q_b_scale)) {
                return get_tensor_config_impl(scale_rows_axis(tensor), "attn_output.weight");
            }
            if (std::regex_match(tensor_name, pattern_glm_mla_kv_b)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2, "attn_output.weight");
            }
        }
        if (is_dsv4 || is_glm5_next || ud->model->arch == LLM_ARCH_QWEN4EXP) {
            if (std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                    std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down_shexp.weight");
            }
            if (ggml_nelements(tensor) > 1 && (std::regex_match(tensor_name, pattern_ffn_up_shexp_scale) ||
                    std::regex_match(tensor_name, pattern_ffn_gate_shexp_scale))) {
                return get_tensor_config_impl(scale_rows_axis(tensor), "ffn_down_shexp.weight");
            }
            if (std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down_shexp.weight");
            }
            if (tensor->ne[1] > 1 && std::regex_match(tensor_name, pattern_ffn_down_shexp_scale)) {
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down_shexp.weight");
            }
        }

        // the qsa indexer has one key head and its projections are mirrored, so its cache cannot be split
        if (std::regex_match(tensor_name, pattern_idx_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // the PLE table is model-level and its conv is mirrored, so every device runs the whole conv and needs the whole history
        if (std::regex_match(tensor_name, pattern_ple_r_cache)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        // standard attention
        if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        // routed value experts {n_embd, n_embd_v_gqa, n_expert} produce V, so they split like attn_v
        if (std::regex_match(tensor_name, pattern_v_exps_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_q_bias) || std::regex_match(tensor_name, pattern_kv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qkv_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        // FP8 channel scales multiply the matmul output. When the weight is
        // sharded by output rows, shard its scale vector identically so each
        // device can apply the scale without first gathering the activation.
        if (tensor->ne[0] > 1 &&
                (std::regex_match(tensor_name, pattern_q_scale) || std::regex_match(tensor_name, pattern_kv_scale))) {
            return get_tensor_config_impl(scale_rows_axis(tensor), "attn_output.weight", "ssm_out.weight");
        }
        if (tensor->ne[0] > 1 && std::regex_match(tensor_name, pattern_qkv_scale)) {
            return get_tensor_config_impl(scale_rows_axis(tensor), "attn_output.weight", "ssm_out.weight");
        }
        if ( std::regex_match(tensor_name, pattern_qkv_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_qk_norm)) {
            return get_tensor_config_impl(tensor->ne[1] == 1 ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_kv_cache) || std::regex_match(tensor_name, pattern_attn_sinks)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "attn_output.weight");
        }
        if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }
        if (std::regex_match(tensor_name, pattern_attn_out_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }

        if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "attn_output.weight", "ssm_out.weight");
        }
        if (tensor->ne[0] > 1 && std::regex_match(tensor_name, pattern_attn_gate_scale)) {
            return get_tensor_config_impl(scale_rows_axis(tensor), "attn_output.weight", "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                std::regex_match(tensor_name, pattern_ssm_beta_alpha) || std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_r_cache) || std::regex_match(tensor_name, pattern_s_cache)) {
            if (ud->model->arch == LLM_ARCH_LFM2 || ud->model->arch == LLM_ARCH_LFM2MOE) {
                // the LFM2 shortconv block runs fully mirrored, so its conv state must be mirrored too
                return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED, "");
            }
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_tape_k) || std::regex_match(tensor_name, pattern_tape_vgb)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_tape_qkv)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_conv1d)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ssm_out.weight");
        }
        if (std::regex_match(tensor_name, pattern_ssm_out_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // FFN
        // Stacked expert tensors: expert parallelism (LLAMA_SPLIT_EXPERTS=parallel) keeps whole experts per
        // device (split on the expert axis) instead of slicing every expert across all devices; the MUL_MAT_ID
        // nodes get a per-device expert window and the expert outputs are reduced once per layer.
        if (expert_parallel && tensor->ne[2] > 1 &&
                (std::regex_match(tensor_name, pattern_ffn_up_exps_any) || std::regex_match(tensor_name, pattern_ffn_gate_exps_any) ||
                 std::regex_match(tensor_name, pattern_ffn_gate_up_exps_any) || std::regex_match(tensor_name, pattern_ffn_down_exps_any))) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_2, "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_gate_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (tensor->ne[0] > 1 &&
                (std::regex_match(tensor_name, pattern_ffn_up_scale) || std::regex_match(tensor_name, pattern_ffn_gate_scale))) {
            return get_tensor_config_impl(scale_rows_axis(tensor), "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_up_bias) || std::regex_match(tensor_name, pattern_ffn_gate_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (tensor->ne[0] > 1 && std::regex_match(tensor_name, pattern_ffn_gate_up_scale)) {
            return get_tensor_config_impl(scale_rows_axis(tensor), "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_weight)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0, "ffn_down.weight", "ffn_down_exps.weight");
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        if (std::regex_match(tensor_name, pattern_ffn_down_exps_bias)) {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_PARTIAL, "ffn_down_exps.weight");
        }

        // output
        // DSv4 included: a draft model sharing this head gets its own contiguous copy (llama_model_share_tensors)
        if (std::regex_match(tensor_name, pattern_output_weight) || tensor_name == "dflash2.draft_head") {
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_1);
        }
        if (tensor->ne[0] > 1 && (std::regex_match(tensor_name, pattern_output_scale) || tensor_name == "dflash2.draft_head.scale")) {
            return get_tensor_config_impl(scale_rows_axis(tensor));
        }
        if (std::regex_match(tensor_name, pattern_output_bias)) {
            const ggml_tensor * output_weight = ud->model->get_tensor("output.weight");
            GGML_ASSERT(output_weight != nullptr);
            return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_0);
        }

        // everything else
        return get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
    };

    // if a model has fused tensors they need to be separated into "segments", see the comments on ggml_backend_meta_split_state struct
    auto get_split_segments = [&](int axis, uint32_t il) -> std::vector<std::pair<int64_t, uint32_t>> {
        // expert parallelism: stacked expert tensors split on the expert axis move whole experts
        if (axis == GGML_BACKEND_SPLIT_AXIS_2 && tensor->ne[2] > 1 &&
                (std::regex_match(tensor_name, pattern_ffn_up_exps_any) || std::regex_match(tensor_name, pattern_ffn_gate_exps_any) ||
                 std::regex_match(tensor_name, pattern_ffn_gate_up_exps_any) || std::regex_match(tensor_name, pattern_ffn_down_exps_any))) {
            return {{tensor->ne[2], 1}};
        }
        if (is_glm5_next && hparams.is_recr(il)) {
            // KDA fuses q/k/v (and keeps their three conv states) as equal d_inner blocks
            const int64_t d_inner = int64_t(hparams.n_head()) * hparams.n_embd_head_kda;
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_scale)) {
                GGML_ASSERT(tensor->ne[axis] == 3*d_inner);
                return {{d_inner, 3}};
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                return {{(hparams.ssm_d_conv - 1) * d_inner, 3}};
            }
        }
        if ((!hparams.is_recr(il) || !is_qwen_hybrid) &&
                (std::regex_match(tensor_name, pattern_qkv_weight) ||
                 std::regex_match(tensor_name, pattern_qkv_scale) ||
                 std::regex_match(tensor_name, pattern_qkv_bias))) {
            int64_t q_rows = hparams.n_head(il) * hparams.n_embd_head_k(il);
            const int64_t k_rows = hparams.n_embd_k_gqa(il);
            const int64_t v_rows = hparams.n_embd_v_gqa(il);
            // Native sidecars can have an ungated Q projection even when the
            // target architecture normally interleaves a gate with each Q head.
            if (is_qwen_hybrid && tensor->ne[axis] == 2*q_rows + k_rows + v_rows) {
                q_rows *= 2;
            }
            GGML_ASSERT(tensor->ne[axis] == q_rows + k_rows + v_rows);
            if (k_rows == v_rows) {
                return {{q_rows, 1}, {k_rows, 2}};
            }
            return {{q_rows, 1}, {k_rows, 1}, {v_rows, 1}};
        }
        if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE ||
                ud->model->arch == LLM_ARCH_QWEN4EXP || ud->model->arch == LLM_ARCH_CLEF) {

            const int64_t head_k_dim = hparams.ssm_d_state;
            const int64_t head_v_dim = hparams.ssm_d_state;
            const int64_t n_k_heads  = hparams.ssm_n_group;
            const int64_t n_v_heads  = hparams.ssm_dt_rank;
            const int64_t key_dim    = head_k_dim * n_k_heads;
            const int64_t value_dim  = head_v_dim * n_v_heads;


            // both Qwen 3 Next and Qwen 3.5 support n_v_heads > n_k_heads but the broadcasting pattern is different:
            //   - Qwen 3 Next: [k0_v0, k0_v1, k1_v2, k1_v3] (this is the default split pattern)
            //   - Qwen 3.5:    [k0_v0, k1_v1, k0_v2, k1_v3] (needs segmenting of V on the scale of K to get the correct pattern)
            if (ud->model->arch == LLM_ARCH_QWEN3NEXT) {
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_scale) ||
                        std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    // native checkpoints fuse the z gate behind qkv (qkvz): one more value_dim block
                    if (tensor->ne[axis] == 2*key_dim + 2*value_dim) {
                        return {{key_dim, 2}, {value_dim, 1}, {value_dim, 1}};
                    }
                    if (tensor->ne[axis] != 2*key_dim + value_dim) {
                        LLAMA_LOG_ERROR("%s: tensor split: %s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] axis=%d expected %" PRId64 " on that axis\n",
                                __func__, tensor_name.c_str(), tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3], axis, 2*key_dim + value_dim);
                        GGML_ABORT("tensor split: unexpected fused-qkv row count");
                    }
                    return {{key_dim, 2}, {value_dim, 1}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2}, {value_dim * (hparams.ssm_d_conv - 1), 1}};
                }
            } else {
                const int64_t head_ratio = n_v_heads / n_k_heads;
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_scale) ||
                        std::regex_match(tensor_name, pattern_ssm_conv1d)) {
                    // native checkpoints fuse the z gate behind qkv (qkvz): z is laid out like v
                    if (tensor->ne[axis] == 2*key_dim + 2*value_dim) {
                        return {{key_dim, 2 + 2*head_ratio}};
                    }
                    if (tensor->ne[axis] != 2*key_dim + value_dim) {
                        LLAMA_LOG_ERROR("%s: tensor split: %s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] axis=%d expected %" PRId64 " on that axis\n",
                                __func__, tensor_name.c_str(), tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3], axis, 2*key_dim + value_dim);
                        GGML_ABORT("tensor split: unexpected fused-qkv row count");
                    }
                    return {{key_dim, 2 + head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_attn_gate_weight) || std::regex_match(tensor_name, pattern_attn_gate_scale) ||
                        std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                    return {{key_dim, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                        std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                    return {{n_k_heads, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                    return {{n_k_heads, 2 * head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    return {{key_dim * (hparams.ssm_d_conv - 1), 2 + head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_s_cache)) {
                    return {{n_k_heads * head_v_dim * head_v_dim, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_tape_k)) {
                    return {{n_k_heads, 1}};
                }
                if (std::regex_match(tensor_name, pattern_tape_vgb)) {
                    return {{n_k_heads, head_ratio}};
                }
                if (std::regex_match(tensor_name, pattern_tape_qkv)) {
                    if (tensor->ne[axis] != 2*key_dim + value_dim) {
                        LLAMA_LOG_ERROR("%s: tensor split: %s ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] axis=%d expected %" PRId64 " on that axis\n",
                                __func__, tensor_name.c_str(), tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3], axis, 2*key_dim + value_dim);
                        GGML_ABORT("tensor split: unexpected fused-qkv row count");
                    }
                    return {{key_dim, 2 + head_ratio}};
                }
            }

            // the FFN is the same for Qwen 3 Next and Qwen 3.5:
            if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight) || std::regex_match(tensor_name, pattern_ffn_gate_up_scale)) {
                const int64_t n_ff_exp = hparams.n_ff_exp(il);
                GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
                return {{n_ff_exp, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }

        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_bias)) {
            const int64_t n_ff = hparams.n_ff(il);
            // some models such as Phi 3 have fused up + gate tensors named "up" tensors, which need to be segmented
            if (tensor->ne[axis] == 2*n_ff) {
                return {{n_ff, 2}};
            }
            return {{tensor->ne[axis], 1}};
        }
        if (std::regex_match(tensor_name, pattern_ffn_gate_up_weight) || std::regex_match(tensor_name, pattern_ffn_gate_up_scale)) {
            const int64_t n_ff_exp = hparams.n_ff_exp(il);
            GGML_ASSERT(tensor->ne[axis] == 2*n_ff_exp);
            return {{n_ff_exp, 2}};
        }
        return {{tensor->ne[axis], 1}};
    };

    int split_axis_for_granularity = -1;
    auto get_split_granularity = [&](int64_t blck_size, uint32_t il, const std::vector<std::pair<int64_t, uint32_t>> & segments) -> std::vector<int64_t> {
        if (split_axis_for_granularity == GGML_BACKEND_SPLIT_AXIS_2 && tensor->ne[2] > 1 &&
                (std::regex_match(tensor_name, pattern_ffn_up_exps_any) || std::regex_match(tensor_name, pattern_ffn_gate_exps_any) ||
                 std::regex_match(tensor_name, pattern_ffn_gate_up_exps_any) || std::regex_match(tensor_name, pattern_ffn_down_exps_any))) {
            return std::vector<int64_t>(segments.size(), 1); // whole experts
        }
        if (is_glm5_next) {
            const int64_t blck_size_perf = std::lcm(blck_size, 128);
            if (hparams.is_recr(il)) {
                const int64_t head_dim = hparams.n_embd_head_kda;
                const int64_t g        = std::lcm(blck_size_perf, head_dim); // channels of whole heads
                if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_scale) ||
                        std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_kv_weight) ||
                        std::regex_match(tensor_name, pattern_q_scale) || std::regex_match(tensor_name, pattern_kv_scale) ||
                        std::regex_match(tensor_name, pattern_glm_kda_conv) || std::regex_match(tensor_name, pattern_glm_kda_gate_b) ||
                        std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_attn_out_weight)) {
                    return std::vector<int64_t>(segments.size(), g);
                }
                if (std::regex_match(tensor_name, pattern_ssm_a) || std::regex_match(tensor_name, pattern_ssm_beta)) {
                    return {g / head_dim};
                }
                if (std::regex_match(tensor_name, pattern_r_cache)) {
                    return std::vector<int64_t>(segments.size(), g * (hparams.ssm_d_conv - 1));
                }
                if (std::regex_match(tensor_name, pattern_s_cache)) {
                    return {g * head_dim};
                }
            } else {
                const int64_t head_k  = hparams.n_embd_head_k_mla();
                const int64_t head_v  = hparams.n_embd_head_v_mla();
                const int64_t g_heads = std::lcm(std::lcm(blck_size_perf, head_k) / head_k, std::lcm(blck_size_perf, head_v) / head_v);
                if (std::regex_match(tensor_name, pattern_attn_q_b_weight) || std::regex_match(tensor_name, pattern_attn_q_b_scale)) {
                    return {g_heads * head_k};
                }
                if (std::regex_match(tensor_name, pattern_glm_mla_kv_b)) {
                    return {g_heads};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                    return {g_heads * head_v};
                }
            }
        }
        // for better performance it may make sense to round up blck_size to a higher power of 2 so that more efficient kernels can be used
        if (hparams.is_recr(il)) {
            // linear attention
            const int64_t head_dim        = hparams.ssm_d_state;
            const int64_t blck_size_perf  = std::lcm(blck_size, 128);
            const int64_t granularity_qkv = std::lcm(blck_size_perf, head_dim);
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_scale) ||
                    std::regex_match(tensor_name, pattern_attn_gate_weight) || std::regex_match(tensor_name, pattern_attn_gate_scale) ||
                    std::regex_match(tensor_name, pattern_ssm_conv1d) || std::regex_match(tensor_name, pattern_ssm_out_weight)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
            if (std::regex_match(tensor_name, pattern_ssm_dt) || std::regex_match(tensor_name, pattern_ssm_a) ||
                    std::regex_match(tensor_name, pattern_ssm_alpha) || std::regex_match(tensor_name, pattern_ssm_beta) ||
                    std::regex_match(tensor_name, pattern_ssm_beta_alpha_cat)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
            if (std::regex_match(tensor_name, pattern_ssm_beta_alpha)) {
                return std::vector<int64_t>(segments.size(), 2 * (granularity_qkv / head_dim));
            }
            if (std::regex_match(tensor_name, pattern_r_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * (hparams.ssm_d_conv - 1));
            }
            if (std::regex_match(tensor_name, pattern_s_cache)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv * head_dim);
            }
            if (std::regex_match(tensor_name, pattern_tape_k) || std::regex_match(tensor_name, pattern_tape_vgb)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv / head_dim);
            }
            if (std::regex_match(tensor_name, pattern_tape_qkv)) {
                return std::vector<int64_t>(segments.size(), granularity_qkv);
            }
        } else {
            // regular attention
            const uint32_t n_gqa    = hparams.n_gqa(il);
            const uint32_t n_embd_q = n_gqa * hparams.n_embd_head_k(il);

            // to handle head sizes like 80, only increase granularity while it doesn't cause underutilization
            int64_t blck_size_perf = blck_size;
            while (blck_size_perf < 128 && blck_size_perf*ud->n_devices < n_embd_q) {
                blck_size_perf *= 2;
            }

            const int64_t granularity_q    = std::lcm(n_embd_q, blck_size_perf);
            const int64_t granularity_head = granularity_q / hparams.n_embd_head_k(il); // for tensors with one value per head
            if (std::regex_match(tensor_name, pattern_attn_sinks)) {
                GGML_ASSERT(segments.size() == 1);
                if (is_dsv4) {
                    return {hparams.n_head(il) / hparams.dsv4_o_group_count};
                }
                return {granularity_head};
            }

            if (is_dsv4) {
                if (std::regex_match(tensor_name, pattern_attn_q_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the grouped output projection requires each device to hold whole groups of heads
                    const int64_t n_head_group = hparams.n_head(il) / hparams.dsv4_o_group_count;
                    return {n_head_group * hparams.n_embd_head_k(il)};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_a_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    return {1};
                }
                if (std::regex_match(tensor_name, pattern_attn_out_b_weight)) {
                    GGML_ASSERT(segments.size() == 1);
                    // the boundaries must align with wo_a's per-group split, so quant blocks must not straddle groups
                    GGML_ASSERT(hparams.dsv4_o_lora_rank % blck_size == 0);
                    return {hparams.dsv4_o_lora_rank};
                }
            }
            if (std::regex_match(tensor_name, pattern_q_weight) || std::regex_match(tensor_name, pattern_q_scale) ||
                    std::regex_match(tensor_name, pattern_q_bias)) {
                GGML_ASSERT(segments.size() == 1);
                // some models have Q gate tensors, for those cases the granularity needs to be doubled:
                // TODO: deduplicate condition [TAG_SPLIT_QGATE_QWEN]
                if (ud->model->arch == LLM_ARCH_QWEN3NEXT || ud->model->arch == LLM_ARCH_QWEN35 || ud->model->arch == LLM_ARCH_QWEN35MOE || ud->model->arch == LLM_ARCH_CLEF ||
                        ud->model->arch == LLM_ARCH_QWEN4EXP) {
                    return {std::lcm(2*n_embd_q, blck_size_perf)};
                }
                return {granularity_q};
            }
            if (std::regex_match(tensor_name, pattern_attn_out_weight)) {
                GGML_ASSERT(segments.size() == 1);
                return {granularity_head * hparams.n_embd_head_v(il)};
            }
            if (std::regex_match(tensor_name, pattern_attn_gate_weight)) {
                GGML_ASSERT(segments.size() == 1);
                if (tensor->ne[1] == hparams.n_head(il)) {
                    return {granularity_head};
                }
                return {granularity_q};
            }

            const int64_t granularity_kv = granularity_q / n_gqa;
            // the V head size can differ from the K head size (e.g. MiMo d_k=192 d_v=128):
            // align V tensors to whole V heads at the same head-index scale as Q and K so all
            // three stay in lockstep per device
            const int64_t heads_kv       = granularity_kv / hparams.n_embd_head_k(il);
            const int64_t granularity_v  = heads_kv * hparams.n_embd_head_v(il);
            if (std::regex_match(tensor_name, pattern_kv_cache)) {
                GGML_ASSERT(segments.size() == 1);
                // whole heads at the cache's stored head width, which a turbo cache pads to a multiple of 128
                return {heads_kv * (tensor->ne[0] / hparams.n_head_kv(il))};
            }
            if (std::regex_match(tensor_name, pattern_kv_weight) ||
                std::regex_match(tensor_name, pattern_kv_scale) ||
                std::regex_match(tensor_name, pattern_v_exps_weight) ||
                std::regex_match(tensor_name, pattern_kv_bias)) {
                GGML_ASSERT(segments.size() == 1);
                const bool is_v = tensor_name.find("attn_v") != std::string::npos;
                return {is_v ? granularity_v : granularity_kv};
            }
            if (std::regex_match(tensor_name, pattern_qkv_weight) || std::regex_match(tensor_name, pattern_qkv_scale) ||
                    std::regex_match(tensor_name, pattern_qkv_bias)) {
                GGML_ASSERT(segments.size() == 2 || segments.size() == 3);
                // a q block twice the head size carries the per-head q gate interleaved: double the granularity
                const bool gated_q = segments[0].first == 2 * (int64_t) hparams.n_head(il) * hparams.n_embd_head_k(il);
                const int64_t q_granularity = gated_q ? std::lcm(2*n_embd_q, blck_size_perf) : granularity_q;
                if (segments.size() == 3) {
                    return {q_granularity, granularity_kv, granularity_v};
                }
                return {q_granularity, granularity_kv};
            }
        }

        // FFN
        if (std::regex_match(tensor_name, pattern_ffn_up_weight) || std::regex_match(tensor_name, pattern_ffn_up_scale) ||
                std::regex_match(tensor_name, pattern_ffn_up_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_weight) || std::regex_match(tensor_name, pattern_ffn_gate_scale) ||
                std::regex_match(tensor_name, pattern_ffn_gate_bias) ||
                std::regex_match(tensor_name, pattern_ffn_gate_up_weight) || std::regex_match(tensor_name, pattern_ffn_gate_up_scale) ||
                std::regex_match(tensor_name, pattern_ffn_down_weight) ||
                std::regex_match(tensor_name, pattern_ffn_up_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_up_shexp_scale) ||
                std::regex_match(tensor_name, pattern_ffn_gate_shexp_weight) ||
                std::regex_match(tensor_name, pattern_ffn_gate_shexp_scale) ||
                std::regex_match(tensor_name, pattern_ffn_down_shexp_weight)) {
            const int64_t blck_size_perf = std::lcm(blck_size, 128);
            GGML_ASSERT(segments.size() == 1);
            return {blck_size_perf};
        }

        // everything else
        GGML_ASSERT(segments.size() == 1);
        return {1};
    };

    ggml_backend_meta_split_state split_state;
    memset(&split_state, 0, sizeof(split_state));

    // GLM DSA owner placement: an owned DSA layer (MLA + its own indexer and both caches) lives whole on one
    // device, round-robin over the DSA layers, instead of mirroring its latent caches on every device.
    // Its output projection splits on axis 0, so the layer ends in the usual partial-sum all-reduce.
    static const std::regex pattern_glm_dsa_attn(
        "blk\\.\\d+\\.(attn_(q_a_norm|kv_a_norm|q_a|q_b|kv_a_mqa|k_b|v_b)\\.(weight|scale|input_scale)|indexer[._].*)");
    const int32_t n_attn_owned = ud->n_attn_owned;
    if (n_attn_owned > 0 && ud->n_devices > 1 && llama_model_n_attn_ownable(ud->model) > 0) {
        // pattern_kv_cache also matches the indexer caches
        const bool cache = std::regex_match(tensor_name, pattern_kv_cache);
        const bool out = !cache && std::regex_match(tensor_name, pattern_attn_out_weight);
        if (cache || out || std::regex_match(tensor_name, pattern_glm_dsa_attn)) {
            const tensor_config tc = get_tensor_config_impl(GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            if (!hparams.is_recr(tc.il) && get_il_eff(tc.il) < size_t(n_attn_owned)) {
                // rotation counts the DSA layers before this one, so it is the owner
                // (the axis only matters for the output projection and for the EXL3 vectors that follow it)
                const bool axis_0 = cache || out || tensor->ne[1] == 1;
                split_state.axis = axis_0 ? GGML_BACKEND_SPLIT_AXIS_0 :
                    tensor->ne[2] > 1 ? GGML_BACKEND_SPLIT_AXIS_2 : GGML_BACKEND_SPLIT_AXIS_1;
                split_state.ne[tc.rotation] = tensor->ne[split_state.axis];
                split_state.nr[0] = 1;
                split_state.n_segments = 1;
                return split_state;
            }
        }
    }

    tensor_config tc = get_tensor_config();
    split_state.axis = tc.axis;
    if (split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
        const int64_t blck_size = ggml_blck_size(tc.tensor_axis_0->type);
        const float * tensor_split = ud->model->tensor_split();
        std::vector<float> tensor_split_scan;
        tensor_split_scan.reserve(ud->n_devices);
        for (size_t j = 0; j < ud->n_devices; j++) {
            tensor_split_scan.push_back(tensor_split == nullptr ? 0.0f : tensor_split[(j + tc.rotation) % ud->n_devices]);
            if (j > 0) {
                tensor_split_scan[j] += tensor_split_scan[j - 1];
            }
        }
        const std::vector<std::pair<int64_t, uint32_t>> segments = get_split_segments(split_state.axis, tc.il);
        split_axis_for_granularity = split_state.axis;
        const std::vector<int64_t> granularity = get_split_granularity(blck_size, tc.il, segments);
        for (size_t is = 0; is < segments.size(); is++) {
            const int64_t  ne_s = segments[is].first;
            const uint32_t nr_s = segments[is].second;
            // Keep complete 128-value Hadamard blocks on both matrix axes.
            const int64_t g_s = ggml_type_is_exl3(tensor->type) && split_state.axis < GGML_BACKEND_SPLIT_AXIS_2 ?
                std::lcm(granularity[is], int64_t(128)) : granularity[is];
            int64_t low = 0;
            size_t j = 0;
            const float scan_n = tensor_split_scan.back();
            for (; j < ud->n_devices - 1; j++) {
                int64_t high;
                if (scan_n == 0.0f) {
                    high = ne_s * (j+1)/ud->n_devices;
                } else if (ne_s % g_s == 0) {
                    // whole granules round alike across tensors that split in lockstep (a projection and its padded cache)
                    high = int64_t(ne_s/g_s * tensor_split_scan[j]/scan_n) * g_s;
                } else {
                    high = int64_t(ne_s * tensor_split_scan[j]/scan_n);
                }
                if (high % g_s != 0) {
                    high -= high % g_s;
                }
                split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = high - low;
                low = high;
            }
            split_state.ne[is*ud->n_devices + (j + tc.rotation) % ud->n_devices] = ne_s - low;
            split_state.nr[is] = nr_s;
        }
        split_state.n_segments = segments.size();
    } else {
        memset(split_state.ne, 0, sizeof(split_state.ne));
        split_state.nr[0] = 1;
        split_state.n_segments = 1;
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            GGML_ASSERT(tc.tensor_axis_0 != tensor);
            const ggml_backend_meta_split_state source_split_state = llama_meta_device_get_split_state(tc.tensor_axis_0, userdata);
            GGML_ASSERT(source_split_state.axis >= 0 && source_split_state.axis < GGML_MAX_DIMS);
            for (size_t j = 0; j < ud->n_devices; j++) {
                for (size_t is = 0; is < source_split_state.n_segments; is++) {
                    split_state.ne[j] += source_split_state.ne[is*ud->n_devices + j] * source_split_state.nr[is];
                }
            }
        }
    }
    return split_state;
    GGML_UNUSED(userdata);
}

const char * llm_type_name(llm_type type) {
    switch (type) {
        case LLM_TYPE_14M:           return "14M";
        case LLM_TYPE_17M:           return "17M";
        case LLM_TYPE_22M:           return "22M";
        case LLM_TYPE_33M:           return "33M";
        case LLM_TYPE_47M:           return "47M";
        case LLM_TYPE_60M:           return "60M";
        case LLM_TYPE_70M:           return "70M";
        case LLM_TYPE_80M:           return "80M";
        case LLM_TYPE_109M:          return "109M";
        case LLM_TYPE_137M:          return "137M";
        case LLM_TYPE_140M:          return "140M";
        case LLM_TYPE_149M:          return "149M";
        case LLM_TYPE_160M:          return "160M";
        case LLM_TYPE_190M:          return "190M";
        case LLM_TYPE_220M:          return "220M";
        case LLM_TYPE_230M:          return "230M";
        case LLM_TYPE_250M:          return "250M";
        case LLM_TYPE_256M:          return "256M";
        case LLM_TYPE_270M:          return "270M";
        case LLM_TYPE_335M:          return "335M";
        case LLM_TYPE_350M:          return "350M";
        case LLM_TYPE_360M:          return "360M";
        case LLM_TYPE_395M:          return "395M";
        case LLM_TYPE_410M:          return "410M";
        case LLM_TYPE_450M:          return "450M";
        case LLM_TYPE_475M:          return "475M";
        case LLM_TYPE_558M:          return "558M";
        case LLM_TYPE_700M:          return "700M";
        case LLM_TYPE_770M:          return "770M";
        case LLM_TYPE_780M:          return "780M";
        case LLM_TYPE_950M:          return "950M";
        case LLM_TYPE_0_3B:          return "0.3B";
        case LLM_TYPE_0_5B:          return "0.5B";
        case LLM_TYPE_0_6B:          return "0.6B";
        case LLM_TYPE_0_8B:          return "0.8B";
        case LLM_TYPE_1B:            return "1B";
        case LLM_TYPE_1_2B:          return "1.2B";
        case LLM_TYPE_1_3B:          return "1.3B";
        case LLM_TYPE_1_4B:          return "1.4B";
        case LLM_TYPE_1_5B:          return "1.5B";
        case LLM_TYPE_1_6B:          return "1.6B";
        case LLM_TYPE_1_7B:          return "1.7B";
        case LLM_TYPE_1_8B:          return "1.8B";
        case LLM_TYPE_2B:            return "2B";
        case LLM_TYPE_2_6B:          return "2.6B";
        case LLM_TYPE_2_8B:          return "2.8B";
        case LLM_TYPE_2_9B:          return "2.9B";
        case LLM_TYPE_3B:            return "3B";
        case LLM_TYPE_4B:            return "4B";
        case LLM_TYPE_6B:            return "6B";
        case LLM_TYPE_6_9B:          return "6.9B";
        case LLM_TYPE_7B:            return "7B";
        case LLM_TYPE_8B:            return "8B";
        case LLM_TYPE_9B:            return "9B";
        case LLM_TYPE_11B:           return "11B";
        case LLM_TYPE_12B:           return "12B";
        case LLM_TYPE_13B:           return "13B";
        case LLM_TYPE_14B:           return "14B";
        case LLM_TYPE_15B:           return "15B";
        case LLM_TYPE_16B:           return "16B";
        case LLM_TYPE_20B:           return "20B";
        case LLM_TYPE_26B:           return "26B";
        case LLM_TYPE_27B:           return "27B";
        case LLM_TYPE_30B:           return "30B";
        case LLM_TYPE_31B:           return "31B";
        case LLM_TYPE_32B:           return "32B";
        case LLM_TYPE_34B:           return "34B";
        case LLM_TYPE_35B:           return "35B";
        case LLM_TYPE_36B:           return "36B";
        case LLM_TYPE_40B:           return "40B";
        case LLM_TYPE_65B:           return "65B";
        case LLM_TYPE_70B:           return "70B";
        case LLM_TYPE_120B:          return "120B";
        case LLM_TYPE_142B:          return "142B";
        case LLM_TYPE_236B:          return "236B";
        case LLM_TYPE_290B:          return "290B";
        case LLM_TYPE_314B:          return "314B";
        case LLM_TYPE_405B:          return "405B";
        case LLM_TYPE_456B:          return "456B";
        case LLM_TYPE_671B:          return "671B";
        case LLM_TYPE_SMALL:         return "0.1B";
        case LLM_TYPE_MEDIUM:        return "0.4B";
        case LLM_TYPE_LARGE:         return "0.8B";
        case LLM_TYPE_XL:            return "1.5B";
        case LLM_TYPE_A1_7B:         return "A1.7B";
        case LLM_TYPE_A2_7B:         return "A2.7B";
        case LLM_TYPE_8x7B:          return "8x7B";
        case LLM_TYPE_8x22B:         return "8x22B";
        case LLM_TYPE_16x12B:        return "16x12B";
        case LLM_TYPE_16x3_8B:       return "16x3.8B";
        case LLM_TYPE_10B_128x3_66B: return "10B+128x3.66B";
        case LLM_TYPE_57B_A14B:      return "57B.A14B";
        case LLM_TYPE_17B_16E:       return "17Bx16E (Scout)";
        case LLM_TYPE_17B_128E:      return "17Bx128E (Maverick)";
        case LLM_TYPE_A13B:          return "A13B";
        case LLM_TYPE_1B_A400M:      return "1B.A400M";
        case LLM_TYPE_3B_A800M:      return "3B.A800M";
        case LLM_TYPE_7B_A1B:        return "7B.A1B";
        case LLM_TYPE_8B_A1B:        return "8B.A1B";
        case LLM_TYPE_7_9B_A1_3B:    return "7.9B.A1.3B";
        case LLM_TYPE_12B_A2_5B:     return "12B.A2.5B";
        case LLM_TYPE_16B_A1B:       return "16B.A1B";
        case LLM_TYPE_21B_A3B:       return "21B.A3B";
        case LLM_TYPE_24B_A2B:       return "24B.A2B";
        case LLM_TYPE_26B_A4B:       return "26B.A4B";
        case LLM_TYPE_30B_A3B:       return "30B.A3B";
        case LLM_TYPE_31B_A3_5B:     return "31B.A3.5B";
        case LLM_TYPE_32B_A9B:       return "32B.A9B";
        case LLM_TYPE_35B_A3B:       return "35B.A3B";
        case LLM_TYPE_48B_A3B:       return "48B.A3B";
        case LLM_TYPE_75B_A9B:       return "75B.A9B";
        case LLM_TYPE_80B_A3B:       return "80B.A3B";
        case LLM_TYPE_A3B:           return "A3B";
        case LLM_TYPE_100B_A6B:      return "100B.A6B";
        case LLM_TYPE_102B_A12B:     return "102B.A12B";
        case LLM_TYPE_106B_A12B:     return "106B.A12B";
        case LLM_TYPE_118B_A8B:      return "118B.A8B";
        case LLM_TYPE_120B_A12B:     return "120B.A12B";
        case LLM_TYPE_122B_A10B:     return "122B.A10B";
        case LLM_TYPE_124B_A5_1B:    return "124B.A5.1B";
        case LLM_TYPE_196B_A11B:     return "196B.A11B";
        case LLM_TYPE_230B_A10B:     return "230B.A10B";
        case LLM_TYPE_428B_A23B:     return "428B.A23B";
        case LLM_TYPE_235B_A22B:     return "235B.A22B";
        case LLM_TYPE_288B_A19B:     return "288B.A19B";
        case LLM_TYPE_300B_A47B:     return "300B.A47B";
        case LLM_TYPE_310B_A15B:     return "310B.A15B";
        case LLM_TYPE_355B_A32B:     return "355B.A32B";
        case LLM_TYPE_397B_A17B:     return "397B.A17B";
        case LLM_TYPE_685B_A37B:     return "685B.A37B";
        case LLM_TYPE_744B_A40B:     return "744B.A40B";
        case LLM_TYPE_2_8T_A50B:     return "2.8T.A50B";
        case LLM_TYPE_320B_A18B:     return "320B.A18B";
        case LLM_TYPE_E2B:           return "E2B";
        case LLM_TYPE_E4B:           return "E4B";
        default:                     return "?B";
    }
}

static const char * llama_expert_gating_func_name(llama_expert_gating_func_type type) {
    switch (type) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX: return "softmax";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID: return "sigmoid";
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS: return "sqrtsoftplus";
        default:                                    return "unknown";
    }
}

static const std::map<llama_rope_scaling_type, const char *> LLAMA_ROPE_SCALING_TYPES = {
    { LLAMA_ROPE_SCALING_TYPE_NONE,       "none"       },
    { LLAMA_ROPE_SCALING_TYPE_LINEAR,     "linear"     },
    { LLAMA_ROPE_SCALING_TYPE_YARN,       "yarn"       },
    { LLAMA_ROPE_SCALING_TYPE_LONGROPE,   "longrope"   },
};

std::string llama_rope_scaling_type_name(llama_rope_scaling_type rope_scaling_type) {
    return LLAMA_ROPE_SCALING_TYPES.at(rope_scaling_type);
}

static llama_rope_scaling_type llama_rope_scaling_type_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SCALING_TYPES) {
        if (kv.second == name) {
            return (llama_rope_scaling_type) kv.first;
        }
    }

    return LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED;
}

static const std::map<llama_rope_section_order, const char *> LLAMA_ROPE_SECTION_ORDERS = {
    { LLAMA_ROPE_SECTION_ORDER_TYXZ, "tyxz" },
    { LLAMA_ROPE_SECTION_ORDER_ZYXT, "zyxt" },
};

std::string llama_rope_section_order_name(llama_rope_section_order rope_section_order) {
    return LLAMA_ROPE_SECTION_ORDERS.at(rope_section_order);
}

static llama_rope_section_order llama_rope_section_order_from_string(const std::string & name) {
    for (const auto & kv : LLAMA_ROPE_SECTION_ORDERS) {
        if (kv.second == name) {
            return kv.first;
        }
    }

    return LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED;
}

// Maps the GGUF `<arch>.hidden_activation` string to the FFN op type used by the
// graph builders. Only gated activations that map cleanly to llm_ffn_op_type are
// listed; unrecognized values fall back to GeGLU, which matches the historical
// default for ModernBert-style architectures.
static const std::map<std::string, llm_ffn_op_type> LLM_FFN_OP_TYPES_FROM_STRING = {
    { "gelu",   LLM_FFN_GEGLU  },
    { "geglu",  LLM_FFN_GEGLU  },
    { "silu",   LLM_FFN_SWIGLU },
    { "swish",  LLM_FFN_SWIGLU },
    { "swiglu", LLM_FFN_SWIGLU },
    { "relu",   LLM_FFN_RELU   },
    { "reglu",  LLM_FFN_REGLU  },
};

llm_ffn_op_type llm_ffn_op_type_from_string(const std::string & name, llm_ffn_op_type fallback) {
    const auto it = LLM_FFN_OP_TYPES_FROM_STRING.find(name);
    if (it != LLM_FFN_OP_TYPES_FROM_STRING.end()) {
        return it->second;
    }
    return fallback;
}

// CPU: ACCEL -> GPU host -> CPU extra -> CPU
static buft_list_t make_cpu_buft_list(const std::vector<llama_device> & devices, bool use_extra_bufts, bool no_host) {
    buft_list_t buft_list;

    // add ACCEL buffer types
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            auto * buft = ggml_backend_dev_buffer_type(dev);
            // skip
            if (buft != ggml_backend_cpu_buffer_type()) {
                buft_list.emplace_back(dev, buft);
            }
        }
    }

    // add a host buffer type
    // storing the tensors in a host buffer is useful when the processing of large batches
    // is offloaded to a GPU device, since it reduces the time spent on data transfers
    // generally, this will be done using the first device in the list
    // a better approach would be to handle this on a weight-by-weight basis using the offload_op
    // function of the device to determine if it would benefit from being stored in a host buffer
    if (!no_host) {
        for (const auto & dev : devices) {
            ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev.dev);
            if (buft) {
                buft_list.emplace_back(dev.dev, buft);
                break;
            }
        }
    }

    // add extra buffer types
    if (use_extra_bufts) {
        auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error(format("%s: no CPU backend found", __func__));
        }

        auto * cpu_reg = ggml_backend_dev_backend_reg(cpu_dev);
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_dev_get_extra_bufts");
        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(cpu_dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(cpu_dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    // add the CPU buffer type
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));
        }
    }

    return buft_list;
}

// GPU: split if LLAMA_SPLIT_MODE_ROW -> GPU
static buft_list_t make_gpu_buft_list(ggml_backend_dev_t dev, llama_split_mode split_mode, const float * tensor_split) {
    buft_list_t buft_list;

    // add the device split buffer type if requested and available
    if (split_mode == LLAMA_SPLIT_MODE_ROW) {
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto ggml_backend_split_buffer_type_fn = (ggml_backend_split_buffer_type_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_split_buffer_type");
        if (ggml_backend_split_buffer_type_fn) {
            size_t dev_index = [&]() {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                for (size_t i = 0; i < ggml_backend_reg_dev_count(reg); ++i) {
                    if (ggml_backend_reg_dev_get(reg, i) == dev) {
                        return i;
                    }
                }
                throw std::runtime_error(format("device %s not found in its backend reg", ggml_backend_dev_name(dev)));
            }();
            auto * buft = ggml_backend_split_buffer_type_fn(dev_index, tensor_split);
            if (buft != nullptr) {
                buft_list.emplace_back(dev, buft);
            }
        } else {
            throw std::runtime_error(format("device %s does not support split buffers", ggml_backend_dev_name(dev)));
        }
    }

    // add the device default buffer type
    buft_list.emplace_back(dev, ggml_backend_dev_buffer_type(dev));

    // add the device extra buffer type (if any)
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg) {
        auto ggml_backend_dev_get_extra_bufts_fn = (ggml_backend_dev_get_extra_bufts_t)
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");

        if (ggml_backend_dev_get_extra_bufts_fn) {
            ggml_backend_buffer_type_t * extra_bufts = ggml_backend_dev_get_extra_bufts_fn(dev);
            while (extra_bufts && *extra_bufts) {
                buft_list.emplace_back(dev, *extra_bufts);
                ++extra_bufts;
            }
        }
    }

    return buft_list;
}

struct llama_model::impl {
    impl() = default;
    ~impl() = default;

    uint64_t n_elements = 0;

    size_t n_bytes = 0;

    std::string desc_str;

    llama_ftype ftype = LLAMA_FTYPE_ALL_F32;

    // model memory mapped files
    llama_mmaps mappings;

    // objects representing data potentially being locked in memory
    llama_mlocks mlock_bufs;
    llama_mlocks mlock_mmaps;

    // contexts where the model tensors metadata is stored as well as the corresponding buffers:
    std::vector<std::pair<ggml_context_ptr, std::vector<ggml_backend_buffer_ptr>>> ctxs_bufs;

    buft_list_t cpu_buft_list;
    std::map<ggml_backend_dev_t, buft_list_t> gpu_buft_list;

    struct layer_dev {
        ggml_backend_dev_t dev;
        buft_list_t * buft_list;
    };

    layer_dev dev_input = {};
    layer_dev dev_output = {};
    std::vector<layer_dev> dev_layer;

    bool has_tensor_overrides;

    std::vector<float> tensor_split_owned;
    // Effective, non-cumulative split weights in the physical device order.
    // Unlike params.tensor_split, this is populated for automatic placement too.
    std::vector<float> tensor_split_resolved;

    // residual stream rows handed between layer-split contexts, keyed by the boundary layer
    std::mutex hop_mutex;
    std::map<int, std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> hops;
};

bool llama_prec_policy::apply(ggml_tensor * res) const {
    if (!res || !res->src[0]) {
        return false;
    }

    const auto it = prec_src1.find(res->src[0]);
    if (it == prec_src1.end()) {
        return false;
    }

    return ggml_prec_set_src(res, it->second, 1);
}

void llama_prec_policy::load(llama_model_loader & ml, const llama_model & model) {
    std::vector<std::string> tensor_names;
    if (!ml.get_arr(LLM_KV_GENERAL_TENSOR_EXTRA_NAME, tensor_names, false)) {
        return;
    }

    const gguf_context * ctx = ml.metadata;
    const std::string key = ml.llm_kv(LLM_KV_GENERAL_TENSOR_EXTRA_PREC_A4);
    const int kid = gguf_find_key(ctx, key.c_str());
    if (kid < 0 || gguf_get_kv_type(ctx, kid) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, kid) != GGUF_TYPE_BOOL) {
        throw std::runtime_error(format("%s must be a bool array", key.c_str()));
    }

    const size_t n_values = gguf_get_arr_n(ctx, kid);
    if (n_values != tensor_names.size()) {
        throw std::runtime_error(format(
            "%s tensor/value length mismatch (%zu vs %zu)",
            key.c_str(), tensor_names.size(), n_values));
    }

    // tensors that can not use 4-bit activations, keep src1 at higher precision
    const int8_t * values = (const int8_t *) gguf_get_arr_data(ctx, kid);
    std::unordered_set<std::string> want;
    for (size_t i = 0; i < n_values; ++i) {
        if (values[i] == 0) {
            want.insert(tensor_names[i]);
        }
    }

    // resolve names to tensor pointers
    for (const auto & [name, w] : model.tensors_by_name) {
        if (want.count(name)) {
            prec_src1.emplace(w, GGML_PREC_Q8);
        }
    }
}

llama_model::llama_model(const llama_model_params & params) : params(params), pimpl(std::make_unique<impl>()) {
    if (params.tensor_split != nullptr) {
        // llama_model_params stores tensor_split as a borrowed pointer, but the model
        // may need it later for tensor-parallel KV-cache split metadata.
        pimpl->tensor_split_owned.assign(params.tensor_split, params.tensor_split + llama_max_devices());
        this->params.tensor_split = pimpl->tensor_split_owned.data();
    }
    // overrides that only move tensors between devices keep every layer on a device
    pimpl->has_tensor_overrides = false;
    for (const auto * o = params.tensor_buft_overrides; o && o->pattern; ++o) {
        if (ggml_backend_buft_is_host(o->buft)) {
            pimpl->has_tensor_overrides = true;
            break;
        }
    }
}

llama_model::~llama_model() {
    for (auto * lora : loras) {
        delete lora;
    }
}

void llama_model_base::load_stats(llama_model_loader & ml) {
    pimpl->n_elements = ml.n_elements;
    pimpl->n_bytes = ml.n_bytes;
}

void llama_model_base::load_hparams(llama_model_loader & ml) {
    const gguf_context * ctx = ml.metadata;

    // get metadata as string
    for (int i = 0; i < gguf_get_n_kv(ctx); i++) {
        gguf_type type = gguf_get_kv_type(ctx, i);
        if (type == GGUF_TYPE_ARRAY) {
            continue;
        }
        const char * name = gguf_get_key(ctx, i);
        const std::string value = gguf_kv_to_str(ctx, i);
        gguf_kv.emplace(name, value);
    }

    uint32_t hadamard_version = 0;
    if (ml.get_key("prism.hadamard.version", hadamard_version, false)) {
        if (hadamard_version != 1) {
            throw std::runtime_error(format("unsupported prism.hadamard.version: %u", hadamard_version));
        }

        uint32_t block_size = 0;
        std::string transform;
        std::string axis;
        std::string sign_mode;
        std::vector<std::string> weight_names;

        ml.get_key("prism.hadamard.block_size", block_size);
        ml.get_key("prism.hadamard.transform", transform);
        ml.get_key("prism.hadamard.axis", axis);
        ml.get_key("prism.hadamard.sign_mode", sign_mode);
        ml.get_arr("prism.hadamard.weight_names", weight_names);

        if (block_size == 0 || (block_size & (block_size - 1)) != 0) {
            throw std::runtime_error(format("invalid prism.hadamard.block_size: %u", block_size));
        }
        if (transform != "normalized-sylvester-walsh-hadamard") {
            throw std::runtime_error(format("unsupported prism.hadamard.transform: %s", transform.c_str()));
        }
        if (axis != "input-last-dimension") {
            throw std::runtime_error(format("unsupported prism.hadamard.axis: %s", axis.c_str()));
        }
        if (sign_mode != "identity" && sign_mode != "explicit") {
            throw std::runtime_error(format("unsupported prism.hadamard.sign_mode: %s", sign_mode.c_str()));
        }
        if (weight_names.empty()) {
            throw std::runtime_error("prism.hadamard.weight_names is empty");
        }

        if (sign_mode == "explicit") {
            std::vector<int32_t> sign_widths;
            std::vector<int32_t> sign_values;
            ml.get_arr("prism.hadamard.sign_widths", sign_widths);
            ml.get_arr("prism.hadamard.sign_values", sign_values);
            // explicit mode with no widths would leave the sign table empty, which reads
            // as identity later and silently changes the model function
            if (sign_widths.empty()) {
                throw std::runtime_error("prism.hadamard.sign_mode is explicit but sign_widths is empty");
            }
            size_t off = 0;
            for (const int32_t width : sign_widths) {
                if (width <= 0 || (uint32_t) width % block_size != 0 || off + width > sign_values.size()) {
                    throw std::runtime_error(format("invalid prism.hadamard sign width: %d", width));
                }
                auto inserted = hadamard_sign_data.emplace(width, std::vector<int32_t>{});
                if (!inserted.second) {
                    throw std::runtime_error(format("duplicate prism.hadamard sign width: %d", width));
                }
                auto & vec = inserted.first->second;
                vec.assign(sign_values.begin() + off, sign_values.begin() + off + width);
                for (const int32_t v : vec) {
                    if (v != 1 && v != -1) {
                        throw std::runtime_error("prism.hadamard sign values must be +/-1");
                    }
                }
                off += width;
            }
            if (off != sign_values.size()) {
                throw std::runtime_error("prism.hadamard.sign_values length mismatch");
            }
        }

        ml.get_key("prism.hadamard.gdn_v_grouped", hadamard_gdn_v_grouped, false);

        // the activation-side transform is applied only by build_lora_mm/build_lora_mm_id;
        // refuse to load folded weights for architectures or tensor kinds that are not
        // verified to route every matmul through those helpers, rather than run wrong math
        switch (arch) {
            case LLM_ARCH_LLAMA:
            case LLM_ARCH_QWEN3:
            case LLM_ARCH_QWEN3MOE:
            case LLM_ARCH_QWEN35:
            case LLM_ARCH_QWEN35MOE:
            case LLM_ARCH_QWEN3NEXT:
                break;
            default:
                throw std::runtime_error(format(
                    "prism.hadamard: arch '%s' is not verified to apply the activation transform to all folded weights",
                    llm_arch_name(arch)));
        }

        const auto is_foldable_weight = [](const std::string & name) {
            static const char * kinds[] = {
                "attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_output",
                "ffn_gate", "ffn_up", "ffn_down",
                "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_up_exps",
                "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
                "ssm_out",
            };
            if (name == "output.weight") {
                return true; // the output head is built through build_lora_mm in every arch
            }
            if (name.compare(0, 4, "blk.") != 0) {
                return false;
            }
            size_t pos = 4;
            while (pos < name.size() && isdigit((unsigned char) name[pos])) {
                pos++;
            }
            if (pos == 4 || pos >= name.size() || name[pos] != '.') {
                return false;
            }
            pos++;
            for (const char * kind : kinds) {
                const std::string suffix = std::string(kind) + ".weight";
                if (name.compare(pos, std::string::npos, suffix) == 0) {
                    return true;
                }
            }
            return false;
        };

        for (const auto & weight_name : weight_names) {
            if (!is_foldable_weight(weight_name)) {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not on a verified Hadamard-aware matmul path", weight_name.c_str()));
            }
            if (!hadamard_weight_blocks.emplace(weight_name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard weight: %s", weight_name.c_str()));
            }
        }

        // tensors consumed by row lookup store latent rows and need the
        // inverse transform applied to the lookup result instead
        std::vector<std::string> inverse_names;
        if (gguf_find_key(ctx, "prism.hadamard.inverse_weight_names") >= 0) {
            ml.get_arr("prism.hadamard.inverse_weight_names", inverse_names);
        }
        for (const auto & name : inverse_names) {
            // the graph applies the inverse only to the token-embedding lookup; any
            // other latent table would load and silently stay rotated
            if (name != "token_embd.weight") {
                throw std::runtime_error(format(
                    "prism.hadamard: weight '%s' is not a verified inverse-after-lookup table", name.c_str()));
            }
            if (hadamard_weight_blocks.count(name) || !hadamard_inverse_blocks.emplace(name, block_size).second) {
                throw std::runtime_error(format("duplicate prism.hadamard inverse weight: %s", name.c_str()));
            }
        }
    }

    // Mooney's per-weight segmented folds use the same activation-transform
    // machinery as prism.hadamard, but not its per-width sign convention.
    uint32_t segmented_version = 0;
    if (ml.get_key("lowbitflash.rot.version", segmented_version, false)) {
        if (segmented_version != 1 || arch != LLM_ARCH_QWEN4EXP) {
            throw std::runtime_error("unsupported lowbitflash.rot version or model architecture");
        }
        std::vector<std::string> names, inverse_names;
        ml.get_arr("lowbitflash.rot.weight_names", names);
        if (gguf_find_key(ctx, "lowbitflash.rot.inverse_names") >= 0) {
            ml.get_arr("lowbitflash.rot.inverse_names", inverse_names);
        }
        // Initial coverage is the three routed expert projections in Mooney.
        // Reject other folds explicitly instead of loading untransformed bytes.
        if (names.empty() || !inverse_names.empty()) {
            throw std::runtime_error("lowbitflash.rot requires expert weights and no inverse lookup folds");
        }
        for (const auto & weight_name : names) {
            size_t pos = 4;
            while (pos < weight_name.size() && isdigit((unsigned char) weight_name[pos])) {
                ++pos;
            }
            const std::string suffix = weight_name.substr(std::min(pos, weight_name.size()));
            if (weight_name.compare(0, 4, "blk.") != 0 || pos == 4 ||
                    (suffix != ".ffn_up_exps.weight" && suffix != ".ffn_gate_exps.weight" &&
                     suffix != ".ffn_down_exps.weight")) {
                throw std::runtime_error(format("unsupported lowbitflash.rot weight: %s", weight_name.c_str()));
            }
            if (hadamard_weight_blocks.count(weight_name) || hadamard_inverse_blocks.count(weight_name)) {
                throw std::runtime_error(format("duplicate rotation metadata for %s", weight_name.c_str()));
            }
            segmented_rotation_spec spec;
            ml.get_arr("lowbitflash.rot.blocks." + weight_name, spec.blocks);
            ml.get_arr("lowbitflash.rot.signs." + weight_name, spec.signs);
            int64_t width = 0;
            for (int32_t block : spec.blocks) {
                if (block < 128 || block > 8192 || (block & (block - 1))) {
                    throw std::runtime_error(format("invalid lowbitflash.rot block for %s", weight_name.c_str()));
                }
                width += block;
            }
            if (!width || size_t(width) != spec.signs.size() ||
                    std::any_of(spec.signs.begin(), spec.signs.end(), [](int32_t sign) { return sign != -1 && sign != 1; })) {
                throw std::runtime_error(format("invalid lowbitflash.rot signs for %s", weight_name.c_str()));
            }
            if (!segmented_rotation_specs.emplace(weight_name, std::move(spec)).second) {
                throw std::runtime_error(format("duplicate lowbitflash.rot weight: %s", weight_name.c_str()));
            }
        }
    }

    // get general kv
    ml.get_key(LLM_KV_GENERAL_NAME, name, false);

    // everything past this point is not vocab-related
    // for CLIP models, we only need to load tensors, no hparams
    if (hparams.vocab_only || ml.get_arch() == LLM_ARCH_CLIP) {
        return;
    }

    ml.get_key(LLM_KV_CONTEXT_LENGTH,          hparams.n_ctx_train);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH,        hparams.n_embd);
    ml.get_key(LLM_KV_EMBEDDING_LENGTH_OUT,    hparams.n_embd_out_impl, false);
    ml.get_key(LLM_KV_ATTENTION_CAUSAL,        hparams.causal_attn,     false);
    ml.get_key(LLM_KV_POOLING_TYPE,            hparams.pooling_type,    false);
    ml.get_key(LLM_KV_CLASSIFIER_POOLING_TYPE, hparams.pooling_type_cls, false);
    ml.get_key(LLM_KV_BLOCK_COUNT,             hparams.n_layer_all);
    GGML_ASSERT(hparams.n_layer_all > 0 && hparams.n_layer_all <= LLAMA_MAX_LAYERS);

    ml.get_key(LLM_KV_NEXTN_PREDICT_LAYERS,    hparams.n_layer_nextn,   false);
    GGML_ASSERT(hparams.n_layer_nextn <= hparams.n_layer_all);

    // Baked means describe the target trunk, not appended MTP blocks. Resolve
    // before load_arch_hparams() repurposes n_embd for the qwen35 hybrid.
    // A tensor split shards the KV cache by head while the encoders index the mean row from the
    // shard's first channel, so the tap stays off there.
    hparams.turbo_meansub_id = split_mode() == LLAMA_SPLIT_MODE_TENSOR ? 0 : ggml_turbo_meansub_model_id(
            arch_name().c_str(), (int) hparams.n_layer(), (int) hparams.n_embd);

    ml.get_key(LLM_KV_EXPERT_COUNT,            hparams.n_expert,        false);
    hparams.n_expert_used_arr.fill(0);
    ml.get_key_or_arr(LLM_KV_EXPERT_USED_COUNT, hparams.n_expert_used_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_COUNT,      hparams.n_expert_groups, false);
    ml.get_key(LLM_KV_EXPERT_GROUP_USED_COUNT, hparams.n_group_used,    false);

    if (arch == LLM_ARCH_HUNYUAN_VL || arch == LLM_ARCH_HUNYUAN_DENSE) {
        if (hparams.n_expert <= 1) {
            hparams.n_expert      = 0;
            hparams.n_expert_used_arr.fill(0);
        }
    }

    if (arch == LLM_ARCH_WAVTOKENIZER_DEC) {
        ml.get_key(LLM_KV_FEATURES_LENGTH,  hparams.n_embd);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH, hparams.n_embd_out_impl);

        ml.get_key(LLM_KV_POSNET_EMBEDDING_LENGTH, hparams.posnet.n_embd);
        ml.get_key(LLM_KV_POSNET_BLOCK_COUNT,      hparams.posnet.n_layer);

        ml.get_key(LLM_KV_CONVNEXT_EMBEDDING_LENGTH, hparams.convnext.n_embd);
        ml.get_key(LLM_KV_CONVNEXT_BLOCK_COUNT,      hparams.convnext.n_layer);

        GGML_ASSERT(hparams.posnet.n_layer   <= hparams.n_layer_all);
        GGML_ASSERT(hparams.convnext.n_layer <= hparams.n_layer_all);
    }

    const uint32_t n_expert_used_max = hparams.n_expert_used_max();
    if (hparams.n_expert > LLAMA_MAX_EXPERTS || n_expert_used_max > hparams.n_expert ||
            (hparams.n_expert > 0 && n_expert_used_max == 0)) {
        throw std::runtime_error(format("invalid expert count: %u experts, %u used", hparams.n_expert, n_expert_used_max));
    }
    if (hparams.n_expert > 0) {
        GGML_ASSERT(hparams.n_expert_groups < hparams.n_expert);
        if (hparams.n_expert_groups > 1) {
            GGML_ASSERT(hparams.n_expert % hparams.n_expert_groups == 0);
            GGML_ASSERT(hparams.n_group_used > 0);
            GGML_ASSERT(hparams.n_group_used < hparams.n_expert_groups);
        }
    } else {
        GGML_ASSERT(hparams.n_expert_groups == 0);
    }

    std::fill(hparams.n_head_arr.begin(),    hparams.n_head_arr.end(),    0);
    std::fill(hparams.n_head_kv_arr.begin(), hparams.n_head_kv_arr.end(), 0);
    std::fill(hparams.n_ff_arr.begin(),      hparams.n_ff_arr.end(),      0);
    hparams.n_ff_exp_arr.fill(0);

    std::fill(hparams.rope_sections.begin(), hparams.rope_sections.end(), 0);
    std::fill(hparams.rope_pattern.begin(),  hparams.rope_pattern.end(), 1);
    std::fill(hparams.is_swa_impl.begin(),   hparams.is_swa_impl.end(), 0);
    std::fill(hparams.is_recr_impl.begin(),  hparams.is_recr_impl.end(),  llm_arch_is_recurrent(ml.get_arch()) ? 1 : 0);
    std::fill(hparams.is_indexer_full_impl.begin(), hparams.is_indexer_full_impl.end(), 0);

    std::fill(hparams.xielu_alpha_n.begin(), hparams.xielu_alpha_n.end(), 0.0f);
    std::fill(hparams.xielu_alpha_p.begin(), hparams.xielu_alpha_p.end(), 0.0f);
    std::fill(hparams.xielu_beta.begin(),    hparams.xielu_beta.end(), 0.0f);
    std::fill(hparams.xielu_eps.begin(),     hparams.xielu_eps.end(), 0.0f);

    std::fill(hparams.swiglu_clamp_exp.begin(),   hparams.swiglu_clamp_exp.end(),   0.0f);
    std::fill(hparams.swiglu_clamp_shexp.begin(), hparams.swiglu_clamp_shexp.end(), 0.0f);

    ml.get_key_or_arr(LLM_KV_FEED_FORWARD_LENGTH,  hparams.n_ff_arr,   hparams.n_layer_all, false);
    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT, hparams.n_head_arr, hparams.n_layer_all, false);

    // Populate deepstack_mapping_arr - initialized to -1 (no deepstack)
    std::fill(hparams.deepstack_mapping_arr.begin(), hparams.deepstack_mapping_arr.end(), -1);

    // n_head_kv is optional, default to n_head
    hparams.n_head_kv_arr = hparams.n_head_arr;

    ml.get_key_or_arr(LLM_KV_ATTENTION_HEAD_COUNT_KV, hparams.n_head_kv_arr, hparams.n_layer_all, false);

    bool rope_finetuned = false;
    ml.get_key(LLM_KV_ROPE_SCALING_FINETUNED, rope_finetuned, false);
    hparams.rope_finetuned = rope_finetuned;

    hparams.n_ctx_orig_yarn = hparams.n_ctx_train;
    ml.get_key(LLM_KV_ROPE_SCALING_ORIG_CTX_LEN, hparams.n_ctx_orig_yarn, false);

    // rope_freq_base (optional)
    hparams.rope_freq_base_train = 10000.0f;
    ml.get_key(LLM_KV_ROPE_FREQ_BASE, hparams.rope_freq_base_train, false);

    std::string rope_scaling("linear");
    ml.get_key(LLM_KV_ROPE_SCALING_TYPE, rope_scaling, false);
    hparams.rope_scaling_type_train = llama_rope_scaling_type_from_string(rope_scaling);
    GGML_ASSERT(hparams.rope_scaling_type_train != LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED);

    std::string rope_section_order("tyxz");
    ml.get_key(LLM_KV_ROPE_SECTION_ORDER, rope_section_order, false);
    hparams.rope_section_order = llama_rope_section_order_from_string(rope_section_order);
    if (hparams.rope_section_order == LLAMA_ROPE_SECTION_ORDER_UNSPECIFIED) {
        throw std::runtime_error("unknown rope section order: " + rope_section_order);
    }

    // TODO: Handle SWA metadata similarly when models start implementing it
    // rope_freq_scale (inverse of the kv) is optional
    float ropescale = 0.0f;
    if (!ml.get_key(LLM_KV_ROPE_SCALING_FACTOR, ropescale, false)) {
        // try the old key name
        ml.get_key(LLM_KV_ROPE_SCALE_LINEAR, ropescale, false);
    }
    hparams.rope_freq_scale_train = ropescale == 0.0f ? 1.0f : 1.0f/ropescale;

    ml.get_key(LLM_KV_ROPE_SCALING_ATTN_FACTOR, hparams.rope_attn_factor, false);
    ml.get_key(LLM_KV_ROPE_SCALING_ALPHA,       hparams.rope_scaling_alpha, false);

    // non-transformer models do not have attention heads
    if (hparams.n_head() > 0) {
        // gpt-neox n_rot = rotary_pct * (n_embd / n_head)
        // gpt-j n_rot = rotary_dim

        hparams.n_embd_head_k_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH, hparams.n_embd_head_k_full, false);

        hparams.n_embd_head_v_full = hparams.n_embd / hparams.n_head();
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH, hparams.n_embd_head_v_full, false);

        // sanity check for n_rot (optional)
        hparams.n_rot_full = hparams.n_embd_head_k_full;

        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT, hparams.n_rot_full, false);

        if (arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_DECI || arch == LLM_ARCH_FALCON || arch == LLM_ARCH_LLAMA_EMBED) {
            if (hparams.n_rot_full != hparams.n_embd_head_k_full) {
                throw std::runtime_error(format("invalid n_rot: %u, expected %u", hparams.n_rot_full, hparams.n_embd_head_k_full));
            }
        }
    } else {
        hparams.n_rot_full = 0;
        hparams.n_embd_head_k_full = 0;
        hparams.n_embd_head_v_full = 0;
    }

    // head size and n_rot for SWA layers
    {
        hparams.n_embd_head_k_swa = hparams.n_embd_head_k_full;
        hparams.n_embd_head_v_swa = hparams.n_embd_head_v_full;
        ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_SWA, hparams.n_embd_head_k_swa, false);
        ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_SWA, hparams.n_embd_head_v_swa, false);

        hparams.n_rot_swa = hparams.n_rot_full;
        ml.get_key(LLM_KV_ROPE_DIMENSION_COUNT_SWA, hparams.n_rot_swa, false);
    }

    // for classifier models
    ml.get_arr(LLM_KV_CLASSIFIER_OUTPUT_LABELS, classifier_labels, false);
    if (!classifier_labels.empty()) {
        hparams.n_cls_out = classifier_labels.size();
    }

    // per-arch hparams
    load_arch_hparams(ml);

    // The calibration is per post-RoPE channel. Reject custom trunk layouts
    // that share the model size but not its layer map or GQA geometry.
    if (hparams.turbo_meansub_id && (arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN4EXP)) {
        const uint32_t nq = arch == LLM_ARCH_QWEN35 ? 24 : 16;
        const uint32_t nk = arch == LLM_ARCH_QWEN35 ? 4 : 2;
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            const bool full = (il + 1) % 4 == 0;
            if (hparams.is_recr(il) == full ||
                (full && (hparams.n_head(il) != nq || hparams.n_head_kv(il) != nk ||
                          hparams.n_embd_head_k(il) != 256 || hparams.n_embd_head_v(il) != 256))) {
                hparams.turbo_meansub_id = 0;
                break;
            }
        }
    }

    pimpl->n_bytes = ml.n_bytes;

    pimpl->desc_str = arch_name() + " " + type_name() + " " + ml.ftype_name();

    pimpl->ftype = ml.ftype;

    if (hparams.f_max_alibi_bias > 0.0f) {
        hparams.use_alibi = true;
    }

    hparams.rope_type = llama_model_rope_type(this);

    if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ && hparams.n_pos_per_embd() != 4) {
        throw std::runtime_error("rope section order " + llama_rope_section_order_name(hparams.rope_section_order) + " requires M-RoPE");
    }
}

void llama_model_base::load_vocab(llama_model_loader & ml) {
    const auto kv = LLM_KV(arch);

    vocab.load(ml, kv);
}

bool llama_model_base::load_tensors(llama_model_loader & ml) {
    const auto & split_mode   = params.split_mode;
    const bool use_mlock      = params.load_mode == LLAMA_LOAD_MODE_MLOCK || params.load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK;
    const auto & tensor_split = params.tensor_split;

    const int n_layer_all = hparams.n_layer_all;
    const int n_gpu_layers = this->n_gpu_layers();

    const bool use_mmap_buffer = true;

    this->ml = &ml; // to be used by create_tensor() and load_arch_tensors()

    if (ml.use_mmap && params.load_mode == LLAMA_LOAD_MODE_AUTO) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.use_mmap = false;
                break;
            }
        }
    }

    // AUTO lazy placement must respect the selected backends' mmap capability.
    // Explicit ON remains an explicit placement choice.
    if (ml.lazy.mode == LLAMA_LAZY_MODE_AUTO) {
        for (const auto & dev : devices) {
            ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev.dev, &props);
            if (!props.caps.mmap_support) {
                ml.lazy.mode = LLAMA_LAZY_MODE_OFF;
                break;
            }
        }
    }

    const char * load_mode_name = params.load_mode == LLAMA_LOAD_MODE_AUTO
        ? llama_load_mode_name(ml.use_mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE)
        : llama_load_mode_name(params.load_mode);

    LLAMA_LOG_INFO("%s: loading model tensors, this can take a while... (load_mode = %s)\n",
        __func__, load_mode_name);

    // build a list of buffer types for the CPU and GPU devices
    pimpl->cpu_buft_list = make_cpu_buft_list(devices, params.use_extra_bufts, params.no_host);
    for (const auto & dev : devices) {
        buft_list_t buft_list = make_gpu_buft_list(dev.dev, split_mode, tensor_split);
        // add CPU buffer types as a fallback
        buft_list.insert(buft_list.end(), pimpl->cpu_buft_list.begin(), pimpl->cpu_buft_list.end());
        pimpl->gpu_buft_list.emplace(dev.dev, std::move(buft_list));
    }

    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (cpu_dev == nullptr) {
        throw std::runtime_error(format("%s: no CPU backend found", __func__));
    }

    // calculate the split points
    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + n_devices(), [](float x) { return x == 0.0f; });
    std::vector<float> splits(n_devices());
    if (all_zero) {
        // default split, by free memory
        for (size_t i = 0; i < n_devices(); ++i) {
            ggml_backend_dev_t dev = devices[i].dev;
            size_t total;
            size_t free;
            ggml_backend_dev_memory(dev, &free, &total);

            // devices can return 0 bytes for free and total memory if they do not
            // have any to report. in this case, we will use the host memory as a fallback
            // fixes: https://github.com/ggml-org/llama.cpp/issues/18577
            if (free == 0 && total == 0) {
                ggml_backend_dev_memory(cpu_dev, &free, &total);
            }
            splits[i] = free;
        }
    } else {
        std::copy(tensor_split, tensor_split + n_devices(), splits.begin());
    }

    if (split_mode == LLAMA_SPLIT_MODE_TENSOR) {
        // Tensor parallelism exposes one meta device to the model loader. Its
        // split callback, however, distributes rows across the physical
        // devices recorded here and treats an all-zero user split as equal.
        const size_t n_split_devices = get_split_state_ud.n_devices;
        pimpl->tensor_split_resolved.resize(n_split_devices, 1.0f);
        if (tensor_split != nullptr &&
            std::any_of(tensor_split, tensor_split + n_split_devices,
                        [](float x) { return x != 0.0f; })) {
            std::copy(tensor_split, tensor_split + n_split_devices,
                      pimpl->tensor_split_resolved.begin());
        }
    } else {
        pimpl->tensor_split_resolved = splits;
    }

    // sum and normalize the splits to get the split points
    float split_sum = 0.0f;
    for (size_t i = 0; i < n_devices(); ++i) {
        split_sum += splits[i];
        splits[i] = split_sum;
    }
    for (size_t i = 0; i < n_devices(); ++i) {
        splits[i] /= split_sum;
    }

    const int n_layer_w = n_layer_weight();
    const int i_gpu_start = std::max(n_layer_w + 1 - n_gpu_layers, 0);
    const int act_gpu_layers = devices.empty() ? 0 : std::min(n_gpu_layers, n_layer_w + 1);
    auto get_layer_buft_list = [&](int il) -> llama_model::impl::layer_dev {
        const bool is_swa = il < n_layer_all && hparams.is_swa(il);
        if (il < i_gpu_start || (il - i_gpu_start) >= act_gpu_layers) {
            LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(cpu_dev), is_swa);
            return {cpu_dev, &pimpl->cpu_buft_list};
        }
        const int layer_gpu = std::upper_bound(splits.begin(), splits.begin() + n_devices(), float(il - i_gpu_start)/act_gpu_layers) - splits.begin();
        auto * dev = devices.at(layer_gpu).dev;
        LLAMA_LOG_DEBUG("load_tensors: layer %3d assigned to device %s, is_swa = %d\n", il, ggml_backend_dev_name(dev), is_swa);
        return {dev, &pimpl->gpu_buft_list.at(dev)};
    };

    // assign the input layer
    // keep on CPU by default for partial offload or tight VRAM, but offload to GPU when all layers
    // are on GPU and ample VRAM is free (eliminates per-pass CPU GET_ROWS + pageable H2D copies).
    pimpl->dev_input = { cpu_dev, &pimpl->cpu_buft_list };
    if (!devices.empty() && act_gpu_layers == n_layer_w + 1) {
        size_t free_mem = 0, total_mem = 0;
        ggml_backend_dev_memory(devices[0].dev, &free_mem, &total_mem);
        if (free_mem > (4ULL << 30)) {
            pimpl->dev_input = get_layer_buft_list(0);
        }
        // On high-VRAM single-GPU full-offload setups (>= 64 GiB, e.g. RTX PRO 6000 / H100 / B200),
        // keep large lookup tables (like Qwen4 PLE ~19 GiB) in VRAM under AUTO lazy mode to avoid
        // splitting CUDA graphs with a per-step CPU GET_ROWS + H2D sync.
        if (ml.lazy.mode == LLAMA_LAZY_MODE_AUTO && n_devices() == 1 && free_mem >= (64ULL << 30)) {
            ml.lazy.auto_min_size = std::max(ml.lazy.auto_min_size, free_mem / 3);
        }
    }

    // assign the repeating layers to the devices according to the splits
    // looped architectures share physical weights across later virtual visit slots
    pimpl->dev_layer.resize(n_layer_all);
    for (int il = 0; il < n_layer_w; ++il) {
        pimpl->dev_layer[il] = get_layer_buft_list(il);
    }
    for (int il = n_layer_w; il < n_layer_all; ++il) {
        pimpl->dev_layer[il] = pimpl->dev_layer[layer_weight_idx(il)];
    }

    // assign the output layer
    pimpl->dev_output = get_layer_buft_list(n_layer_w);

    const auto TENSOR_NOT_REQUIRED = llama_model_loader::TENSOR_NOT_REQUIRED;

    // create tensors for the weights
    {
        // TODO: move to a separate function
        const auto tn = LLM_TN(arch);

        const int64_t n_expert = hparams.n_expert;

        if (n_expert > 0 && hparams.n_expert_used_max() == 0) {
            throw std::runtime_error("model has expert layers but no expert layers are used");
        }

        layers.resize(n_layer_all);

        // call the per-model loading function
        load_arch_tensors(ml);

        // EXL3 carries a per-input-channel sign vector in the input_scale slot; every other
        // format stores a scalar there.
        const auto input_scale_ne = [&](const LLM_TN_IMPL & name) -> int64_t {
            ggml_type type = GGML_TYPE_COUNT;
            std::array<int64_t, GGML_MAX_DIMS> ne{};
            return ml.get_tensor_info(name.str().c_str(), type, ne) && type == GGML_TYPE_F16 ? ne[0] : 1;
        };
        // Only the formats whose executors consume a static activation scale / sign vector get the
        // optional input_scale side tensor (mirrors build_lora_mm); synthetic sources would otherwise
        // materialize one for plain F32/F16 weights and the graph would reject it.
        const auto create_input_scale = [&](const LLM_TN_IMPL & name, const ggml_tensor * weight) -> ggml_tensor * {
            if (weight == nullptr) {
                return nullptr;
            }
            const ggml_type t = weight->type;
            const bool takes_input_scale = t == GGML_TYPE_F8_E4M3 || t == GGML_TYPE_I8 || t == GGML_TYPE_Q4_A32 ||
                                           t == GGML_TYPE_MXFP4 || ggml_type_is_exl3(t);
            if (!takes_input_scale) {
                return nullptr;
            }
            return create_tensor(name, {input_scale_ne(name)}, TENSOR_NOT_REQUIRED);
        };
        // per-expert side tensors: scalar per expert, or an F16 vector per expert (EXL3 svh/suh)
        const auto expert_side_vec = [&](const LLM_TN_IMPL & name, int64_t n_exp) -> int64_t {
            ggml_type type = GGML_TYPE_COUNT;
            std::array<int64_t, GGML_MAX_DIMS> ne{};
            return ml.get_tensor_info(name.str().c_str(), type, ne) && type == GGML_TYPE_F16 && ne[1] == n_exp ? ne[0] : 0;
        };
        const auto create_expert_side = [&](const LLM_TN_IMPL & name, int64_t n_exp) -> ggml_tensor * {
            const int64_t vec = expert_side_vec(name, n_exp);
            return vec ? create_tensor(name, {vec, n_exp}, TENSOR_NOT_REQUIRED)
                       : create_tensor(name, {n_exp}, TENSOR_NOT_REQUIRED);
        };
        const auto load_weight_scale = [&](const LLM_TN_IMPL & scale_name, ggml_tensor * weight) {
            const std::string scale_tensor_name = scale_name.str();
            const bool f8_scaled = weight->type == GGML_TYPE_F8_E4M3;
            const bool i8_scaled = weight->type == GGML_TYPE_I8;
            const bool bnb_scaled = weight->type == GGML_TYPE_BNB_NF4 || weight->type == GGML_TYPE_BNB_FP4;
            const bool gptq_ao_scaled = weight->type == GGML_TYPE_GPTQ_AO;
            const bool exl3_scaled = ggml_type_is_exl3(weight->type);
            ggml_type scale_type = GGML_TYPE_COUNT;
            std::array<int64_t, GGML_MAX_DIMS> scale_ne{};
            const bool quant_scaled = f8_scaled || i8_scaled || bnb_scaled || gptq_ao_scaled || exl3_scaled;
            const bool has_scale = quant_scaled &&
                ml.get_tensor_info(scale_tensor_name.c_str(), scale_type, scale_ne);
            const bool weight_only_8bit = has_scale && scale_type == GGML_TYPE_I8 &&
                scale_ne[0] == static_cast<int64_t>(sizeof(ggml_w8a16_scale_header) +
                    weight->ne[1] * sizeof(uint16_t));
            const bool f8_channel = f8_scaled && has_scale &&
                scale_ne[0] == weight->ne[1] && scale_ne[1] == 1 && scale_ne[2] == 1 && scale_ne[3] == 1;
            const bool f8_block = f8_scaled && has_scale && scale_type == GGML_TYPE_F32 && !f8_channel;
            const bool f8_mxfp8 = f8_scaled && has_scale && scale_type == GGML_TYPE_I8 && !weight_only_8bit;
            const bool f8_group = f8_scaled && has_scale && scale_type == GGML_TYPE_BF16 && scale_ne[1] > 1;
            ggml_tensor * scale = create_tensor(
                scale_name,
                (f8_block || f8_mxfp8 || f8_group) ?
                    std::initializer_list<int64_t>{ scale_ne[0], scale_ne[1] } :
                    std::initializer_list<int64_t>{ has_scale ? scale_ne[0] : 1 },
                quant_scaled ? 0 : TENSOR_NOT_REQUIRED);
            if (f8_scaled && !f8_block && !f8_mxfp8 && !weight_only_8bit &&
                    scale->type != GGML_TYPE_BF16 && scale->type != GGML_TYPE_F32) {
                throw std::runtime_error(format(
                    "channel scale '%s' for F8 weight '%s' must be BF16 or F32", scale->name, weight->name));
            }
            if (f8_block && (scale->type != GGML_TYPE_F32 || weight->ne[0] % 128 != 0 ||
                             weight->ne[1] % 128 != 0 || scale->ne[0] != weight->ne[1] / 128 ||
                             scale->ne[1] != weight->ne[0] / 128)) {
                throw std::runtime_error(format(
                    "block scale '%s' does not match the 128x128 F8 weight '%s'", scale->name, weight->name));
            }
            if (f8_mxfp8 && (weight->ne[0] % 32 != 0 ||
                             scale->ne[0] != weight->ne[0] / 32 || scale->ne[1] != weight->ne[1])) {
                throw std::runtime_error(format(
                    "MXFP8 scale '%s' does not match the 32-value groups of weight '%s'", scale->name, weight->name));
            }
            if (f8_group && (weight->ne[0] % 32 != 0 ||
                             scale->ne[0] != weight->ne[0] / 32 || scale->ne[1] != weight->ne[1])) {
                throw std::runtime_error(format(
                    "grouped FP8 scale '%s' does not match the 32-value groups of weight '%s'", scale->name, weight->name));
            }
            const bool w8a16_scale = (i8_scaled || f8_scaled) && scale->type == GGML_TYPE_I8 &&
                scale->ne[0] >= static_cast<int64_t>(sizeof(ggml_w8a16_scale_header));
            if (i8_scaled && !w8a16_scale && scale->type != GGML_TYPE_F32 &&
                    scale->type != GGML_TYPE_F16 && scale->type != GGML_TYPE_BF16) {
                throw std::runtime_error(format(
                    "channel scale '%s' for I8 weight '%s' must be F32, F16, or BF16", scale->name, weight->name));
            }
            if (bnb_scaled && (scale->type != GGML_TYPE_I8 || scale->ne[0] <
                    static_cast<int64_t>(sizeof(ggml_bnb_scale_header)))) {
                throw std::runtime_error(format(
                    "BitsAndBytes weight '%s' requires its packed scale bundle", weight->name));
            }
            if (gptq_ao_scaled && (scale->type != GGML_TYPE_I8 || scale->ne[0] <
                    static_cast<int64_t>(sizeof(ggml_gptq_ao_header)))) {
                throw std::runtime_error(format(
                    "GPTQ act-order weight '%s' requires its packed auxiliary bundle", weight->name));
            }
            return scale;
        };
        const auto validate_weight_scale = [&](ggml_tensor * weight, ggml_tensor * scale) {
            if (weight == nullptr ||
                    (weight->type != GGML_TYPE_F8_E4M3 && weight->type != GGML_TYPE_I8 &&
                     weight->type != GGML_TYPE_BNB_NF4 && weight->type != GGML_TYPE_BNB_FP4 &&
                     weight->type != GGML_TYPE_GPTQ_AO)) {
                return;
            }
            if (weight->type == GGML_TYPE_BNB_NF4 || weight->type == GGML_TYPE_BNB_FP4) {
                if (scale == nullptr || scale->type != GGML_TYPE_I8 ||
                    scale->ne[0] < static_cast<int64_t>(sizeof(ggml_bnb_scale_header))) {
                    throw std::runtime_error(format(
                        "BitsAndBytes weight '%s' has no compatible scale bundle", weight->name));
                }
                return;
            }
            if (weight->type == GGML_TYPE_GPTQ_AO) {
                if (scale == nullptr || scale->type != GGML_TYPE_I8 ||
                    scale->ne[0] < static_cast<int64_t>(sizeof(ggml_gptq_ao_header))) {
                    throw std::runtime_error(format(
                        "GPTQ act-order weight '%s' has no compatible auxiliary bundle", weight->name));
                }
                return;
            }
            const bool channel_type = weight->type == GGML_TYPE_F8_E4M3 ?
                scale != nullptr && (scale->type == GGML_TYPE_BF16 || scale->type == GGML_TYPE_F32) :
                scale != nullptr && (scale->type == GGML_TYPE_F32 ||
                                     scale->type == GGML_TYPE_F16 || scale->type == GGML_TYPE_BF16);
            const bool w8a16 = (weight->type == GGML_TYPE_I8 || weight->type == GGML_TYPE_F8_E4M3) &&
                               scale != nullptr &&
                               scale->type == GGML_TYPE_I8 &&
                               scale->ne[0] == static_cast<int64_t>(sizeof(ggml_w8a16_scale_header) +
                                   weight->ne[1] * sizeof(uint16_t));
            const bool channel = channel_type &&
                                 scale->ne[0] == weight->ne[1] && scale->ne[1] == 1 &&
                                 scale->ne[2] == 1 && scale->ne[3] == 1;
            const bool tensor = weight->type == GGML_TYPE_F8_E4M3 &&
                                scale != nullptr && scale->type == GGML_TYPE_BF16 &&
                                scale->ne[0] == 1 && scale->ne[1] == 1 &&
                                scale->ne[2] == 1 && scale->ne[3] == 1;
            const bool block = weight->type == GGML_TYPE_F8_E4M3 &&
                               scale != nullptr && scale->type == GGML_TYPE_F32 &&
                               weight->ne[0] % 128 == 0 && weight->ne[1] % 128 == 0 &&
                               scale->ne[0] == weight->ne[1] / 128 && scale->ne[1] == weight->ne[0] / 128 &&
                               scale->ne[2] == 1 && scale->ne[3] == 1;
            const bool mxfp8 = weight->type == GGML_TYPE_F8_E4M3 &&
                               scale != nullptr && scale->type == GGML_TYPE_I8 &&
                               weight->ne[0] % 32 == 0 &&
                               scale->ne[0] == weight->ne[0] / 32 && scale->ne[1] == weight->ne[1] &&
                               scale->ne[2] == 1 && scale->ne[3] == 1;
            const bool group = weight->type == GGML_TYPE_F8_E4M3 &&
                               scale != nullptr && scale->type == GGML_TYPE_BF16 &&
                               weight->ne[0] % 32 == 0 &&
                               scale->ne[0] == weight->ne[0] / 32 && scale->ne[1] == weight->ne[1] &&
                               scale->ne[2] == 1 && scale->ne[3] == 1;
            if (block) {
                weight->flags |= GGML_TENSOR_FLAG_BLOCK_FP8;
            }
            if (!tensor && !channel && !block && !mxfp8 && !group && !w8a16) {
                throw std::runtime_error(format(
                    "channel-scaled weight '%s' requires a compatible scale with %" PRId64 " values",
                    weight->name, weight->ne[1]));
            }
        };

        // generic pass: load optional per-tensor/per-expert ".scale" tensors (e.g. NVFP4 scale2)
        // this avoids having to add scale loading to every architecture
        for (int i = 0; i < n_layer_all; ++i) {
            auto & layer = layers[i];

            // NVFP4 uses one post-matmul scalar. Channel-scaled E4M3 uses one
            // value per output row; ggml_mul broadcasts that vector over tokens.
            if (!layer.wq_s && layer.wq) {
                layer.wq_s = load_weight_scale(tn(LLM_TENSOR_ATTN_Q, "scale", i), layer.wq);
            }
            if (!layer.wk_s && layer.wk) {
                layer.wk_s = load_weight_scale(tn(LLM_TENSOR_ATTN_K, "scale", i), layer.wk);
            }
            if (!layer.wv_s && layer.wv) {
                layer.wv_s = load_weight_scale(tn(LLM_TENSOR_ATTN_V, "scale", i), layer.wv);
            }
            if (!layer.wo_s && layer.wo) {
                layer.wo_s = load_weight_scale(tn(LLM_TENSOR_ATTN_OUT, "scale", i), layer.wo);
            }
            if (!layer.wqkv_s && layer.wqkv) {
                layer.wqkv_s = load_weight_scale(tn(LLM_TENSOR_ATTN_QKV, "scale", i), layer.wqkv);
            }
            if (!layer.wqkv_gate_s && layer.wqkv_gate) {
                layer.wqkv_gate_s = load_weight_scale(tn(LLM_TENSOR_ATTN_GATE, "scale", i), layer.wqkv_gate);
            }
            if (!layer.wg_s && layer.wg) {
                layer.wg_s = load_weight_scale(tn(LLM_TENSOR_ATTN_GATE, "scale", i), layer.wg);
            }

            // MLA low-rank projections (EXL3; DeepSeek-V4 presets wq_a_s/wq_b_s
            // via its own block-FP8 path, so the guard leaves those untouched)
            if (!layer.wq_a_s && layer.wq_a) {
                layer.wq_a_s = load_weight_scale(tn(LLM_TENSOR_ATTN_Q_A, "scale", i), layer.wq_a);
            }
            if (!layer.wq_b_s && layer.wq_b) {
                layer.wq_b_s = load_weight_scale(tn(LLM_TENSOR_ATTN_Q_B, "scale", i), layer.wq_b);
            }
            if (!layer.wkv_a_mqa_s && layer.wkv_a_mqa) {
                layer.wkv_a_mqa_s = load_weight_scale(tn(LLM_TENSOR_ATTN_KV_A_MQA, "scale", i), layer.wkv_a_mqa);
            }
            if (!layer.attn_rel_s && layer.attn_rel) {
                layer.attn_rel_s = load_weight_scale(tn(LLM_TENSOR_ATTN_REL, "scale", i), layer.attn_rel);
            }

            // dense FFN weight scales (per-tensor, shape {1})
            if (!layer.ffn_gate_s && layer.ffn_gate) {
                layer.ffn_gate_s = load_weight_scale(tn(LLM_TENSOR_FFN_GATE, "scale", i), layer.ffn_gate);
            }
            if (!layer.ffn_up_s && layer.ffn_up) {
                layer.ffn_up_s = load_weight_scale(tn(LLM_TENSOR_FFN_UP, "scale", i), layer.ffn_up);
            }
            if (!layer.ffn_down_s && layer.ffn_down) {
                layer.ffn_down_s = load_weight_scale(tn(LLM_TENSOR_FFN_DOWN, "scale", i), layer.ffn_down);
            }
            if (!layer.ffn_gate_shexp_s && layer.ffn_gate_shexp) {
                layer.ffn_gate_shexp_s = load_weight_scale(
                    tn(LLM_TENSOR_FFN_GATE_SHEXP, "scale", i), layer.ffn_gate_shexp);
            }
            if (!layer.ffn_down_shexp_s && layer.ffn_down_shexp) {
                layer.ffn_down_shexp_s = load_weight_scale(
                    tn(LLM_TENSOR_FFN_DOWN_SHEXP, "scale", i), layer.ffn_down_shexp);
            }
            if (!layer.ffn_up_shexp_s && layer.ffn_up_shexp) {
                layer.ffn_up_shexp_s = load_weight_scale(
                    tn(LLM_TENSOR_FFN_UP_SHEXP, "scale", i), layer.ffn_up_shexp);
            }
            if (!layer.ffn_latent_down_s && layer.ffn_latent_down) {
                layer.ffn_latent_down_s = load_weight_scale(
                    tn(LLM_TENSOR_FFN_LATENT_DOWN, "scale", i), layer.ffn_latent_down);
            }
            if (!layer.ffn_latent_up_s && layer.ffn_latent_up) {
                layer.ffn_latent_up_s = load_weight_scale(
                    tn(LLM_TENSOR_FFN_LATENT_UP, "scale", i), layer.ffn_latent_up);
            }

            // MoE expert weight scales (per-expert, shape {n_expert})
            if (!layer.ffn_gate_exps_s && layer.ffn_gate_exps) {
                layer.ffn_gate_exps_s = create_expert_side(tn(LLM_TENSOR_FFN_GATE_EXPS, "scale", i), n_expert);
            }
            if (!layer.ffn_down_exps_s && layer.ffn_down_exps) {
                layer.ffn_down_exps_s = create_expert_side(tn(LLM_TENSOR_FFN_DOWN_EXPS, "scale", i), n_expert);
            }
            if (!layer.ffn_up_exps_s && layer.ffn_up_exps) {
                layer.ffn_up_exps_s = create_expert_side(tn(LLM_TENSOR_FFN_UP_EXPS, "scale", i), n_expert);
                if (layer.ffn_up_exps_s && layer.ffn_gate_up_exps) {
                    throw std::runtime_error(format("ffn_up_exps.scale and ffn_gate_up_exps.weight both exist for layer %d", i));
                }
            }
            if (!layer.ffn_up_exps_s && layer.ffn_gate_up_exps) {
                layer.ffn_up_exps_s = create_expert_side(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "scale", i), n_expert);
            }

            // recurrent / linear-attention weight scales (per-tensor, shape {1})
            if (!layer.ssm_in_s && layer.ssm_in) {
                layer.ssm_in_s = load_weight_scale(tn(LLM_TENSOR_SSM_IN, "scale", i), layer.ssm_in);
            }
            if (!layer.ssm_out_s && layer.ssm_out) {
                layer.ssm_out_s = load_weight_scale(tn(LLM_TENSOR_SSM_OUT, "scale", i), layer.ssm_out);
            }
            if (!layer.ssm_alpha_s && layer.ssm_alpha) {
                layer.ssm_alpha_s = load_weight_scale(tn(LLM_TENSOR_SSM_ALPHA, "scale", i), layer.ssm_alpha);
            }
            if (!layer.ssm_beta_s && layer.ssm_beta) {
                layer.ssm_beta_s = load_weight_scale(tn(LLM_TENSOR_SSM_BETA, "scale", i), layer.ssm_beta);
            }
            if (!layer.nextn.eh_proj_s && layer.nextn.eh_proj) {
                layer.nextn.eh_proj_s = load_weight_scale(tn(LLM_TENSOR_NEXTN_EH_PROJ, "scale", i), layer.nextn.eh_proj);
            }
            if (!layer.nextn.eh_proj_embd_s && layer.nextn.eh_proj_embd) {
                layer.nextn.eh_proj_embd_s = load_weight_scale(tn(LLM_TENSOR_NEXTN_EH_PROJ_EMBD, "scale", i), layer.nextn.eh_proj_embd);
            }
            if (!layer.nextn.eh_proj_hidden_s && layer.nextn.eh_proj_hidden) {
                layer.nextn.eh_proj_hidden_s = load_weight_scale(tn(LLM_TENSOR_NEXTN_EH_PROJ_HIDDEN, "scale", i), layer.nextn.eh_proj_hidden);
            }
            if (!layer.index_q_proj_s && layer.index_q_proj) {
                layer.index_q_proj_s = load_weight_scale(tn(LLM_TENSOR_INDEXER_Q_PROJ, "scale", i), layer.index_q_proj);
            }
            if (!layer.index_k_proj_s && layer.index_k_proj) {
                layer.index_k_proj_s = load_weight_scale(tn(LLM_TENSOR_INDEXER_K_PROJ, "scale", i), layer.index_k_proj);
            }
            if (!layer.nextn.shared_head_head_s && layer.nextn.shared_head_head) {
                layer.nextn.shared_head_head_s = load_weight_scale(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "scale", i), layer.nextn.shared_head_head);
            }
            if (!layer.hc_attn_down_s && layer.hc_attn_down && layer.hc_attn_down->type == GGML_TYPE_F8_E4M3) {
                layer.hc_attn_down_s = load_weight_scale(tn(LLM_TENSOR_HC_ATTN_DOWN, "scale", i), layer.hc_attn_down);
            }
            if (!layer.hc_attn_up_s && layer.hc_attn_up && layer.hc_attn_up->type == GGML_TYPE_F8_E4M3) {
                layer.hc_attn_up_s = load_weight_scale(tn(LLM_TENSOR_HC_ATTN_UP, "scale", i), layer.hc_attn_up);
            }
            if (!layer.hc_attn_inject_s && layer.hc_attn_inject && layer.hc_attn_inject->type == GGML_TYPE_F8_E4M3) {
                layer.hc_attn_inject_s = load_weight_scale(tn(LLM_TENSOR_HC_ATTN_INJECT, "scale", i), layer.hc_attn_inject);
            }
            if (!layer.hc_ffn_down_s && layer.hc_ffn_down && layer.hc_ffn_down->type == GGML_TYPE_F8_E4M3) {
                layer.hc_ffn_down_s = load_weight_scale(tn(LLM_TENSOR_HC_FFN_DOWN, "scale", i), layer.hc_ffn_down);
            }
            if (!layer.hc_ffn_up_s && layer.hc_ffn_up && layer.hc_ffn_up->type == GGML_TYPE_F8_E4M3) {
                layer.hc_ffn_up_s = load_weight_scale(tn(LLM_TENSOR_HC_FFN_UP, "scale", i), layer.hc_ffn_up);
            }
            if (!layer.hc_ffn_inject_s && layer.hc_ffn_inject && layer.hc_ffn_inject->type == GGML_TYPE_F8_E4M3) {
                layer.hc_ffn_inject_s = load_weight_scale(tn(LLM_TENSOR_HC_FFN_INJECT, "scale", i), layer.hc_ffn_inject);
            }
            if (!layer.ple_key_s && layer.ple_key && layer.ple_key->type == GGML_TYPE_F8_E4M3) {
                layer.ple_key_s = load_weight_scale(tn(LLM_TENSOR_PLE_KEY, "scale", i), layer.ple_key);
            }
            if (!layer.ple_value_s && layer.ple_value && layer.ple_value->type == GGML_TYPE_F8_E4M3) {
                layer.ple_value_s = load_weight_scale(tn(LLM_TENSOR_PLE_VALUE, "scale", i), layer.ple_value);
            }

            validate_weight_scale(layer.wq, layer.wq_s);
            validate_weight_scale(layer.wk, layer.wk_s);
            validate_weight_scale(layer.wv, layer.wv_s);
            validate_weight_scale(layer.wo, layer.wo_s);
            validate_weight_scale(layer.wqkv, layer.wqkv_s);
            validate_weight_scale(layer.wqkv_gate, layer.wqkv_gate_s);
            validate_weight_scale(layer.wg, layer.wg_s);
            validate_weight_scale(layer.ffn_latent_down, layer.ffn_latent_down_s);
            validate_weight_scale(layer.ffn_latent_up, layer.ffn_latent_up_s);
            validate_weight_scale(layer.ffn_gate, layer.ffn_gate_s);
            validate_weight_scale(layer.ffn_down, layer.ffn_down_s);
            validate_weight_scale(layer.ffn_up, layer.ffn_up_s);
            validate_weight_scale(layer.ffn_gate_shexp, layer.ffn_gate_shexp_s);
            validate_weight_scale(layer.ffn_down_shexp, layer.ffn_down_shexp_s);
            validate_weight_scale(layer.ffn_up_shexp, layer.ffn_up_shexp_s);
            validate_weight_scale(layer.ffn_gate_exps, layer.ffn_gate_exps_s);
            validate_weight_scale(layer.ffn_down_exps, layer.ffn_down_exps_s);
            validate_weight_scale(layer.ffn_up_exps, layer.ffn_up_exps_s);
            if (layer.ffn_gate_up_exps) {
                validate_weight_scale(layer.ffn_gate_up_exps, layer.ffn_up_exps_s);
            }
            validate_weight_scale(layer.ssm_in, layer.ssm_in_s);
            validate_weight_scale(layer.ssm_out, layer.ssm_out_s);
            validate_weight_scale(layer.ssm_alpha, layer.ssm_alpha_s);
            validate_weight_scale(layer.ssm_beta, layer.ssm_beta_s);
            validate_weight_scale(layer.nextn.eh_proj, layer.nextn.eh_proj_s);
            validate_weight_scale(layer.nextn.eh_proj_embd, layer.nextn.eh_proj_embd_s);
            validate_weight_scale(layer.nextn.eh_proj_hidden, layer.nextn.eh_proj_hidden_s);
            validate_weight_scale(layer.nextn.shared_head_head, layer.nextn.shared_head_head_s);

            // input scales
            if (!layer.wq_in_s && layer.wq) {
                layer.wq_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_Q, "input_scale", i), layer.wq);
            }
            if (!layer.wk_in_s && layer.wk) {
                layer.wk_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_K, "input_scale", i), layer.wk);
            }
            if (!layer.wv_in_s && layer.wv) {
                layer.wv_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_V, "input_scale", i), layer.wv);
            }
            if (!layer.wo_in_s && layer.wo) {
                layer.wo_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_OUT, "input_scale", i), layer.wo);
            }
            if (!layer.wqkv_in_s && layer.wqkv) {
                layer.wqkv_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_QKV, "input_scale", i), layer.wqkv);
            }
            if (!layer.wqkv_gate_in_s && layer.wqkv_gate) {
                layer.wqkv_gate_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_GATE, "input_scale", i), layer.wqkv_gate);
            }
            if (!layer.wg_in_s && layer.wg) {
                layer.wg_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_GATE, "input_scale", i), layer.wg);
            }
            if (!layer.ffn_latent_down_in_s && layer.ffn_latent_down) {
                layer.ffn_latent_down_in_s = create_input_scale(tn(LLM_TENSOR_FFN_LATENT_DOWN, "input_scale", i), layer.ffn_latent_down);
            }
            if (!layer.ffn_latent_up_in_s && layer.ffn_latent_up) {
                layer.ffn_latent_up_in_s = create_input_scale(tn(LLM_TENSOR_FFN_LATENT_UP, "input_scale", i), layer.ffn_latent_up);
            }
            if (!layer.wq_a_in_s && layer.wq_a) {
                layer.wq_a_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_Q_A, "input_scale", i), layer.wq_a);
            }
            if (!layer.wq_b_in_s && layer.wq_b) {
                layer.wq_b_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_Q_B, "input_scale", i), layer.wq_b);
            }
            if (!layer.wkv_a_mqa_in_s && layer.wkv_a_mqa) {
                layer.wkv_a_mqa_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_KV_A_MQA, "input_scale", i), layer.wkv_a_mqa);
            }
            if (!layer.attn_rel_in_s && layer.attn_rel) {
                layer.attn_rel_in_s = create_input_scale(tn(LLM_TENSOR_ATTN_REL, "input_scale", i), layer.attn_rel);
            }
            if (!layer.ffn_gate_in_s && layer.ffn_gate) {
                layer.ffn_gate_in_s = create_input_scale(tn(LLM_TENSOR_FFN_GATE, "input_scale", i), layer.ffn_gate);
            }
            if (!layer.ffn_down_in_s && layer.ffn_down) {
                layer.ffn_down_in_s = create_input_scale(tn(LLM_TENSOR_FFN_DOWN, "input_scale", i), layer.ffn_down);
            }
            if (!layer.ffn_up_in_s && layer.ffn_up) {
                layer.ffn_up_in_s = create_input_scale(tn(LLM_TENSOR_FFN_UP, "input_scale", i), layer.ffn_up);
            }
            if (!layer.ffn_gate_exps_in_s && layer.ffn_gate_exps) {
                layer.ffn_gate_exps_in_s = create_expert_side(tn(LLM_TENSOR_FFN_GATE_EXPS, "input_scale", i), n_expert);
            }
            if (!layer.ffn_down_exps_in_s && layer.ffn_down_exps) {
                layer.ffn_down_exps_in_s = create_expert_side(tn(LLM_TENSOR_FFN_DOWN_EXPS, "input_scale", i), n_expert);
            }
            if (!layer.ffn_up_exps_in_s && layer.ffn_up_exps) {
                layer.ffn_up_exps_in_s = create_expert_side(tn(LLM_TENSOR_FFN_UP_EXPS, "input_scale", i), n_expert);
            }
            if (!layer.ffn_up_exps_in_s && layer.ffn_gate_up_exps) {
                layer.ffn_up_exps_in_s = create_expert_side(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "input_scale", i), n_expert);
            }
            if (!layer.ffn_gate_shexp_in_s && layer.ffn_gate_shexp) {
                layer.ffn_gate_shexp_in_s = create_input_scale(tn(LLM_TENSOR_FFN_GATE_SHEXP, "input_scale", i), layer.ffn_gate_shexp);
            }
            if (!layer.ffn_down_shexp_in_s && layer.ffn_down_shexp) {
                layer.ffn_down_shexp_in_s = create_input_scale(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "input_scale", i), layer.ffn_down_shexp);
            }
            if (!layer.ffn_up_shexp_in_s && layer.ffn_up_shexp) {
                layer.ffn_up_shexp_in_s = create_input_scale(tn(LLM_TENSOR_FFN_UP_SHEXP, "input_scale", i), layer.ffn_up_shexp);
            }
            if (!layer.ssm_in_in_s && layer.ssm_in) {
                layer.ssm_in_in_s = create_input_scale(tn(LLM_TENSOR_SSM_IN, "input_scale", i), layer.ssm_in);
            }
            if (!layer.ssm_out_in_s && layer.ssm_out) {
                layer.ssm_out_in_s = create_input_scale(tn(LLM_TENSOR_SSM_OUT, "input_scale", i), layer.ssm_out);
            }
            if (!layer.ssm_alpha_in_s && layer.ssm_alpha) {
                layer.ssm_alpha_in_s = create_input_scale(tn(LLM_TENSOR_SSM_ALPHA, "input_scale", i), layer.ssm_alpha);
            }
            if (!layer.ssm_beta_in_s && layer.ssm_beta) {
                layer.ssm_beta_in_s = create_input_scale(tn(LLM_TENSOR_SSM_BETA, "input_scale", i), layer.ssm_beta);
            }
            if (!layer.index_q_proj_in_s && layer.index_q_proj) {
                layer.index_q_proj_in_s = create_input_scale(tn(LLM_TENSOR_INDEXER_Q_PROJ, "input_scale", i), layer.index_q_proj);
            }
            if (!layer.index_k_proj_in_s && layer.index_k_proj) {
                layer.index_k_proj_in_s = create_input_scale(tn(LLM_TENSOR_INDEXER_K_PROJ, "input_scale", i), layer.index_k_proj);
            }
            if (!layer.nextn.eh_proj_in_s && layer.nextn.eh_proj) {
                layer.nextn.eh_proj_in_s = create_input_scale(tn(LLM_TENSOR_NEXTN_EH_PROJ, "input_scale", i), layer.nextn.eh_proj);
            }
            if (!layer.nextn.eh_proj_embd_in_s && layer.nextn.eh_proj_embd) {
                layer.nextn.eh_proj_embd_in_s = create_input_scale(tn(LLM_TENSOR_NEXTN_EH_PROJ_EMBD, "input_scale", i), layer.nextn.eh_proj_embd);
            }
            if (!layer.nextn.eh_proj_hidden_in_s && layer.nextn.eh_proj_hidden) {
                layer.nextn.eh_proj_hidden_in_s = create_input_scale(tn(LLM_TENSOR_NEXTN_EH_PROJ_HIDDEN, "input_scale", i), layer.nextn.eh_proj_hidden);
            }
            if (!layer.nextn.shared_head_head_in_s && layer.nextn.shared_head_head) {
                layer.nextn.shared_head_head_in_s = create_input_scale(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "input_scale", i), layer.nextn.shared_head_head);
            }
        }
        // DFlash's feature projection uses the same native quantization side
        // tensors as decoder projections (EXL3 signs/scales, FP8 scales, etc.).
        if (fc && arch == LLM_ARCH_DFLASH) {
            if (!fc_s) fc_s = load_weight_scale(tn(LLM_TENSOR_FC, "scale"), fc);
            if (!fc_in_s) fc_in_s = create_input_scale(tn(LLM_TENSOR_FC, "input_scale"), fc);
            validate_weight_scale(fc, fc_s);
        }
        // output scales (when output is borrowed from model_shared, inherit its scales directly
        // instead of probing the sidecar file; llama_model_share_tensors later attaches transforms)
        if (ml.model_shared && output != nullptr && output == ml.model_shared->output) {
            output_s    = ml.model_shared->output_s;
            output_in_s = ml.model_shared->output_in_s;
        } else if (output && (output->type == GGML_TYPE_NVFP4 || output->type == GGML_TYPE_F8_E4M3 ||
                       output->type == GGML_TYPE_I8 ||
                       ggml_type_is_exl3(output->type))) {
            // weight scale
            if (!output_s) {
                output_s = load_weight_scale(tn(LLM_TENSOR_OUTPUT, "scale"), output);
            }
            // input scale
            if (!output_in_s) {
                output_in_s = create_input_scale(tn(LLM_TENSOR_OUTPUT, "input_scale"), output);
            }
        }
        validate_weight_scale(output, output_s);
        if (!hc_head_down_s && hc_head_down && hc_head_down->type == GGML_TYPE_F8_E4M3) {
            hc_head_down_s = load_weight_scale(tn(LLM_TENSOR_HC_HEAD_DOWN, "scale"), hc_head_down);
        }
        if (!hc_head_up_s && hc_head_up && hc_head_up->type == GGML_TYPE_F8_E4M3) {
            hc_head_up_s = load_weight_scale(tn(LLM_TENSOR_HC_HEAD_UP, "scale"), hc_head_up);
        }
        post_arch_tensors(ml);
    }

    ml.done_getting_tensors();

    // Tied NVFP4 output is valid when no separate LM-head scale tensors are present.
    // If sidecar scales exist, the output weight must be an actual output tensor.
    GGML_ASSERT(!(output && tok_embd &&
            strcmp(output->name, tok_embd->name) == 0 &&
            output->type == GGML_TYPE_NVFP4 &&
            (output_s || output_in_s)));
    // populate tensors_by_name
    for (auto & [_, ctx_ptr] : ml.ctx_map) {
        for (auto * cur = ggml_get_first_tensor(ctx_ptr.get()); cur != NULL; cur = ggml_get_next_tensor(ctx_ptr.get(), cur)) {
            tensors_by_name.emplace_back(ggml_get_name(cur), cur);
        }
    }

    prec_policy.load(ml, *this);

    ml.init_mappings(params.mmap_prefetch, use_mlock ? &pimpl->mlock_mmaps : nullptr,
                     params.progress_callback, params.progress_callback_user_data);
    pimpl->mappings.reserve(ml.mappings.size());

    // lookup tables read from file pages get a per-ubatch readahead of their gathered rows
    std::vector<ggml_tensor *> lookup_tables = { per_layer_tok_embd };
    for (const auto & layer : layers) {
        lookup_tables.push_back(layer.engram_embd);
        lookup_tables.push_back(layer.engram_embd_s);
    }

    // create the backend buffers
    std::vector<std::pair<ggml_context *, llama_buf_map>> ctx_buf_maps;
    ctx_buf_maps.reserve(ml.ctx_map.size());

    // Ensure we have enough capacity for the maximum backend buffer we will potentially create
    const size_t n_max_backend_buffer = ml.ctx_map.size() * ml.files.size();
    pimpl->ctxs_bufs.reserve(n_max_backend_buffer);

    for (auto & [ctx_key, ctx_ptr] : ml.ctx_map) {
        ggml_backend_buffer_type_t buft = ctx_key.buft;
        ggml_context * ctx = ctx_ptr.get();

        // skip contexts without tensors
        if (ggml_get_first_tensor(ctx) == nullptr) {
            continue;
        }

        llama_buf_map buf_map;
        buf_map.reserve(n_max_backend_buffer);

        const auto dev = llama_model_loader::mmap_buffer_device(buft);

        std::vector<ggml_backend_buffer_ptr> bufs;

        // a lazy context is mapped whatever the load mode, but the memory-fit pass maps nothing
        const bool is_lazy_mapped = ctx_key.lazy && !ml.no_alloc;

        const bool mapped_context = ml.tensor_source ? ctx_key.source_mapped : (ml.use_mmap || is_lazy_mapped);
        if (mapped_context && !ml.no_alloc && use_mmap_buffer && dev) {
            GGML_ASSERT(!ml.no_alloc);
            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                // only the mmap region containing the tensors in the model is mapped to the backend buffer
                // this is important for metal with apple silicon: if the entire model could be mapped to a metal buffer,
                //     then we could just use metal for all layers
                // this allows using partial offloading when the model size exceeds the metal buffer size, but not the RAM size
                void * addr = nullptr;
                size_t first, last; // NOLINT
                ml.get_mapping_range(&first, &last, &addr, idx, ctx);
                if (first >= last) {
                    continue;
                }
                // Safetensors header/data offsets need not align like GGUF.
                // The buffer base must align; individual tensor spans keep their
                // validated file offsets and sizes inside that buffer.
                first -= first % ggml_backend_buft_get_alignment(buft);
                const size_t max_size = ggml_get_max_tensor_size(ctx);
                ggml_backend_buffer_t buf = ggml_backend_dev_buffer_from_host_ptr(dev, (char *) addr + first, last - first, max_size);
                if (buf == nullptr) {
                    throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
                }
                bufs.emplace_back(buf);
                buf_map.emplace(idx, buf);
            }
            for (ggml_tensor * t : lookup_tables) {
                if (t && ggml_get_tensor(ctx, t->name) == t) {
                    LLAMA_LOG_INFO("%s: enabling prefetch for '%s'\n", __func__, t->name);

                    can_prefetch.insert(t);
                }
            }
        } else {
            ggml_backend_buffer_t buf;
            if (ml.no_alloc) {
                buf = ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0); // dummy buffer
                for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                    t->buffer = buf; // set dummy buffer for weights so that the backend scheduler won't try to allocate them
                }
            } else {
                // co-tenancy hold-aware alloc: a resident VBR donor may free room within
                // the ledger's bounded patience (no ledger/donors = one short clean wait)
                buf = llama_vram_hold_alloc_ctx_tensors(ctx, buft);
            }
            if (buf == nullptr) {
                throw std::runtime_error(format("unable to allocate %s buffer", ggml_backend_buft_name(buft)));
            }
            if (use_mlock && ggml_backend_buffer_is_host(buf)) {
                pimpl->mlock_bufs.emplace_back(new llama_mlock);
                auto & mlock_buf = pimpl->mlock_bufs.back();
                mlock_buf->init   (ggml_backend_buffer_get_base(buf));
                mlock_buf->grow_to(ggml_backend_buffer_get_size(buf));
            }
            bufs.emplace_back(buf);
            for (uint32_t idx = 0; idx < ml.files.size(); idx++) {
                buf_map.emplace(idx, buf);
            }
        }

        for (auto & buf : bufs) {
            // indicate that this buffer contains weights
            // this is used by ggml_backend_sched to improve op scheduling: ops that use a weight are preferably scheduled to the backend that contains the weight
            ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        }

        pimpl->ctxs_bufs.emplace_back(std::move(ctx_ptr), std::move(bufs));

        ctx_buf_maps.emplace_back(ctx, buf_map);
    }

    if (llama_supports_gpu_offload()) {
        const int n_gpu = std::min(n_gpu_layers, n_layer_all);

        int n_repeating = n_gpu;
        if (n_repeating > 0) {
            LLAMA_LOG_INFO("%s: offloading output layer to GPU\n", __func__);
            n_repeating--;
        }
        LLAMA_LOG_INFO("%s: offloading %d repeating layers to GPU\n", __func__, n_repeating);

        const int max_backend_supported_layers = n_layer_all + 1;
        const int max_offloadable_layers       = n_layer_all + 1;

        LLAMA_LOG_INFO("%s: offloaded %d/%d layers to GPU\n", __func__, std::min(n_gpu_layers, max_offloadable_layers), max_backend_supported_layers);
    }

    // print memory requirements per buffer type
    for (auto & [_, bufs] : pimpl->ctxs_bufs) {
        for (auto & buf: bufs) {
            LLAMA_LOG_INFO("%s: %12s model buffer size = %8.2f MiB\n",
                __func__, ggml_backend_buffer_name(buf.get()), ggml_backend_buffer_get_size(buf.get()) / 1024.0 / 1024.0);
        }
    }

    if (!ml.no_alloc) {
        // GGUF non-host uploads need temporary staging. Load those contexts before
        // host weights; native sources keep their own load/binding order.
        if (!ml.use_mmap && !ml.files.empty() && !ml.tensor_source) {
            std::stable_partition(ctx_buf_maps.begin(), ctx_buf_maps.end(), [](const auto & ctx_buf_map) {
                const auto & buf_map = ctx_buf_map.second;
                return !buf_map.empty() && !ggml_backend_buffer_is_host(buf_map.begin()->second);
            });
        }

        for (auto & [ctx, buf_map] : ctx_buf_maps) {
            if (!ml.load_all_data(ctx, buf_map, use_mlock ? &pimpl->mlock_mmaps : NULL, params.progress_callback, params.progress_callback_user_data)) {
                return false;
            }
        }
        ml.validate_source_complete();

        // A lookup table gathers a few random rows per token. When it is small, copy it to anonymous memory,
        // where page-cache reclaim cannot evict it, instead of reading rows back from the file every ubatch.
        static const bool resident = !getenv("LLAMA_RESIDENT_TABLES") || atoi(getenv("LLAMA_RESIDENT_TABLES")) != 0;
        const size_t room = ggml_moe_store_host_room();
        if (resident && !use_mlock && room != SIZE_MAX) {
            const int64_t t_start = ggml_time_us();
            size_t total = 0;
            for (ggml_tensor * t : lookup_tables) {
                const size_t n = t ? ggml_nbytes(t) : 0;
                if (!t || !can_prefetch.count(t) || n > room/32 || total + n > room/16) {
                    continue;
                }
                for (size_t idx = 0; idx < ml.mappings.size(); ++idx) {
                    const auto & m = ml.mappings[idx];
                    const size_t off = (const char *) t->data - (const char *) m->addr();
                    if ((const char *) t->data >= (const char *) m->addr() && off + n <= m->size()) {
                        if (m->make_resident(ml.files[idx].get(), off, off + n)) {
                            can_prefetch.erase(t);
                            total += n;
                        }
                        break;
                    }
                }
            }
            if (total > 0) {
                LLAMA_LOG_INFO("%s: %.2f GiB of lookup tables copied to resident memory in %.2f s\n",
                        __func__, total / 1073741824.0, (ggml_time_us() - t_start) / 1e6);
            }
        }

        if (use_mmap_buffer) {
            for (auto & mapping : ml.mappings) {
                pimpl->mappings.emplace_back(std::move(mapping));
            }
        }
    }

    // Mapped weights acquire their tensor buffers during load_all_data above.
    // Dry loads already have dummy buffers and must also build the transforms.
    if (!hadamard_weight_blocks.empty() || !hadamard_inverse_blocks.empty() || !segmented_rotation_specs.empty()) {
        struct hadamard_rotation {
            uint32_t block_size;
            ggml_backend_buffer_type_t buft;
            ggml_tensor * tensor;
        };

        std::vector<hadamard_rotation> rotations;
        std::map<std::pair<uint32_t, ggml_backend_buffer_type_t>, ggml_tensor *> sign_tensors;

        const std::pair<const std::unordered_map<std::string, uint32_t> *, llama_hadamard_rotations *> groups[] = {
            { &hadamard_weight_blocks,  &hadamard_rotations },
            { &hadamard_inverse_blocks, &hadamard_inverses  },
        };
        // Put the lookup-side transform with its consumer, the first layer,
        // rather than with a CPU-mapped embedding table or an arbitrary weight.
        const auto inverse_buft = ggml_backend_dev_buffer_type(dev_layer(0));

        // Fit probes need the same descriptors and graph as real loads, but
        // must not allocate or upload their data. Retain the contexts in both
        // cases so memory_breakdown() includes these permanent weights.
        const auto new_transform = [&](ggml_backend_buffer_type_t buft, uint32_t width, uint32_t rows,
                                       const std::string & name) {
            ggml_context_ptr ctx { ggml_init({ ggml_tensor_overhead(), nullptr, true }) };
            if (!ctx) {
                throw std::runtime_error("failed to create Hadamard context");
            }
            auto * tensor = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, rows);
            ggml_set_name(tensor, name.c_str());
            ggml_backend_buffer_ptr buffer { ml.no_alloc
                ? ggml_backend_buft_alloc_buffer(buft, 0)
                : ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft) };
            if (!buffer) {
                throw std::runtime_error(format("unable to allocate %s Hadamard buffer", ggml_backend_buft_name(buft)));
            }
            if (ml.no_alloc) {
                tensor->buffer = buffer.get();
            }
            ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            std::vector<ggml_backend_buffer_ptr> buffers;
            buffers.emplace_back(std::move(buffer));
            pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(buffers));
            return tensor;
        };

        const auto get_rotation = [&](uint32_t block_size, ggml_backend_buffer_type_t buft) {
            for (const auto & rotation : rotations) {
                if (rotation.block_size == block_size && rotation.buft == buft) {
                    return rotation.tensor;
                }
            }
            auto * rotation = new_transform(buft, block_size, block_size, format("hadamard.%u", block_size));
            if (!ml.no_alloc) {
                std::vector<float> data(size_t(block_size) * block_size);
                const float scale = 1.0f / sqrtf(float(block_size));
                for (uint32_t row = 0; row < block_size; ++row) {
                    for (uint32_t col = 0; col < block_size; ++col) {
                        uint32_t parity = row & col;
                        parity ^= parity >> 16;
                        parity ^= parity >> 8;
                        parity ^= parity >> 4;
                        parity ^= parity >> 2;
                        parity ^= parity >> 1;
                        data[size_t(row) * block_size + col] = (parity & 1) ? -scale : scale;
                    }
                }
                ggml_backend_tensor_set(rotation, data.data(), 0, data.size() * sizeof(float));
            }
            rotations.push_back({ block_size, buft, rotation });
            return rotation;
        };

        for (const auto & [weight_name, spec] : segmented_rotation_specs) {
            // Target-only loads deliberately omit an embedded MTP block.
            // Only the loader may exempt a weight; unknown names still fail.
            if (ml.skipped_tensors.count(weight_name)) {
                continue;
            }
            const auto * weight = get_tensor(weight_name.c_str());
            if (!weight || !weight->buffer || weight->ne[0] != int64_t(spec.signs.size())) {
                throw std::runtime_error(format("lowbitflash.rot weight geometry mismatch: %s", weight_name.c_str()));
            }
            // Experts may live in RAM, but their activation transform belongs
            // with the layer's dense compute. This also keeps cache hits on GPU.
            const size_t dot = weight_name.find('.', 4);
            const int layer = std::stoi(weight_name.substr(4, dot - 4));
            if (layer < 0 || size_t(layer) >= layers.size()) {
                throw std::runtime_error("lowbitflash.rot layer out of range");
            }
            const auto buft = ggml_backend_dev_buffer_type(dev_layer(layer));
            llama_hadamard_transform transform {};
            int64_t offset = 0;
            for (int32_t block : spec.blocks) {
                auto * rotation = get_rotation(block, buft);
                auto * signs = new_transform(buft, block, 1, format("lbf.signs.%s.%lld", weight_name.c_str(), (long long) offset));
                if (!ml.no_alloc) {
                    std::vector<float> data(spec.signs.begin() + offset, spec.signs.begin() + offset + block);
                    ggml_backend_tensor_set(signs, data.data(), 0, data.size() * sizeof(float));
                }
                transform.segments.push_back({ rotation, signs, offset });
                offset += block;
            }
            hadamard_rotations.emplace(weight, std::move(transform));
        }

        for (const auto & [blocks, target] : groups)
        for (const auto & entry : *blocks) {
            const std::string & weight_name = entry.first;
            const uint32_t block_size = entry.second;
            const ggml_tensor * weight = get_tensor(weight_name.c_str());
            if (weight == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight not found: %s", weight_name.c_str()));
            }
            if (weight->ne[0] % block_size != 0) {
                throw std::runtime_error(format(
                    "prism.hadamard block size %u does not divide input dimension %lld for %s",
                    block_size, (long long) weight->ne[0], weight_name.c_str()));
            }
            if (weight->buffer == nullptr) {
                throw std::runtime_error(format("prism.hadamard weight has no buffer: %s", weight_name.c_str()));
            }

            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(weight->buffer);
            if (target == &hadamard_inverses) {
                buft = inverse_buft;
            }
            ggml_tensor * rotation = get_rotation(block_size, buft);

            ggml_tensor * sign_tensor = nullptr;
            if (!hadamard_sign_data.empty()) {
                const uint32_t width = (uint32_t) weight->ne[0];
                const auto sd = hadamard_sign_data.find(width);
                if (sd == hadamard_sign_data.end()) {
                    throw std::runtime_error(format(
                        "prism.hadamard has no sign vector for width %u (%s)", width, weight_name.c_str()));
                }
                const auto key = std::make_pair(width, buft);
                auto st = sign_tensors.find(key);
                if (st == sign_tensors.end()) {
                    ggml_tensor * signs = new_transform(buft, width, 1, format("prism.hadamard.signs.%u", width));
                    if (!ml.no_alloc) {
                        const std::vector<float> data(sd->second.begin(), sd->second.end());
                        ggml_backend_tensor_set(signs, data.data(), 0, data.size() * sizeof(float));
                    }
                    st = sign_tensors.emplace(key, signs).first;
                }
                sign_tensor = st->second;
            }

            llama_hadamard_transform transform { rotation, sign_tensor };
            if (hadamard_gdn_v_grouped && weight_name.find(".ssm_out.") != std::string::npos) {
                const int64_t n_v = hparams.ssm_dt_rank;
                const int64_t n_k = hparams.ssm_n_group;
                if (n_k <= 0 || n_v <= 0 || n_v % n_k != 0 || weight->ne[0] % n_v != 0) {
                    throw std::runtime_error(format("prism.hadamard: bad GDN head geometry for %s", weight_name.c_str()));
                }
                transform.perm_hd  = weight->ne[0] / n_v;
                transform.perm_nk  = n_k;
                transform.perm_rep = n_v / n_k;
            }
            target->emplace(weight, transform);
        }

        LLAMA_LOG_INFO("%s: loaded %zu Hadamard-folded weight(s) (%zu inverse-lookup) using %zu rotation(s) and %zu sign vector(s)\n",
                __func__, hadamard_rotations.size() + hadamard_inverses.size(), hadamard_inverses.size(),
                rotations.size(), sign_tensors.size());
    }

    // Strictly opt-in on-GPU row-scaled FP8 E4M3 quantization of Qwen4exp target BF16 dense
    // projections (GGML_QWEN4_DENSE_FP8=1). Default mode leaves all target weights untouched BF16.
    if (arch == LLM_ARCH_QWEN4EXP && !ml.no_alloc && !devices.empty() && devices[0].dev) {
        const char * dense_fp8_env = std::getenv("GGML_QWEN4_DENSE_FP8");
        if (dense_fp8_env && std::strcmp(dense_fp8_env, "1") == 0) {
            using quant_fn_t = bool (*)(const void *, void *, void *, int64_t, int64_t);
            quant_fn_t quant_fn = nullptr;
            if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(devices[0].dev)) {
                quant_fn = (quant_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_quantize_bf16_to_fp8_row");
            }
            if (quant_fn) {
                struct q_slot {
                    ggml_tensor ** w;
                    ggml_tensor ** s;
                };
                std::vector<q_slot> slots;
                auto add_slot = [&](ggml_tensor *& w, ggml_tensor *& s, ggml_tensor * in_s, int64_t min_rows = 16) {
                    if (w && !s && !in_s && w->type == GGML_TYPE_BF16 &&
                            ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1 &&
                            w->ne[0] >= 128 && (w->ne[0] % 64) == 0 && w->ne[1] >= min_rows &&
                            w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
                            hadamard_rotations.count(w) == 0) {
                        slots.push_back({ &w, &s });
                    }
                };
                // Optionally keep lm_head BF16 if GGML_QWEN4_DENSE_FP8_KEEP_HEAD=1
                const char * keep_head_env = std::getenv("GGML_QWEN4_DENSE_FP8_KEEP_HEAD");
                if (!keep_head_env || std::strcmp(keep_head_env, "1") != 0) {
                    add_slot(output, output_s, output_in_s);
                }
                const char * hc_fp8_env = std::getenv("GGML_QWEN4_HC_FP8");
                const bool quant_hc = (!hc_fp8_env || std::strcmp(hc_fp8_env, "0") != 0);
                if (quant_hc) {
                    add_slot(hc_head_down, hc_head_down_s, nullptr);
                    add_slot(hc_head_up,   hc_head_up_s,   nullptr);
                }
                const uint32_t n_trunk = std::min<uint32_t>(hparams.n_layer(), (uint32_t) layers.size());
                for (uint32_t il = 0; il < n_trunk; ++il) {
                    auto & l = layers[il];
                    add_slot(l.wq, l.wq_s, l.wq_in_s);
                    add_slot(l.wk, l.wk_s, l.wk_in_s);
                    add_slot(l.wv, l.wv_s, l.wv_in_s);
                    add_slot(l.wo, l.wo_s, l.wo_in_s);
                    add_slot(l.wqkv, l.wqkv_s, l.wqkv_in_s);
                    add_slot(l.wqkv_gate, l.wqkv_gate_s, l.wqkv_gate_in_s);
                    add_slot(l.ssm_out, l.ssm_out_s, l.ssm_out_in_s);
                    add_slot(l.index_q_proj, l.index_q_proj_s, l.index_q_proj_in_s);
                    add_slot(l.index_k_proj, l.index_k_proj_s, l.index_k_proj_in_s);
                    add_slot(l.ffn_gate_shexp, l.ffn_gate_shexp_s, l.ffn_gate_shexp_in_s);
                    add_slot(l.ffn_up_shexp,   l.ffn_up_shexp_s,   l.ffn_up_shexp_in_s);
                    add_slot(l.ffn_down_shexp, l.ffn_down_shexp_s, l.ffn_down_shexp_in_s);
                    add_slot(l.ple_key,   l.ple_key_s,   nullptr);
                    add_slot(l.ple_value, l.ple_value_s, nullptr);
                    if (quant_hc && !l.hc_attn_down_inject && l.hc_attn_down && l.hc_attn_up && l.hc_attn_inject) {
                        add_slot(l.hc_attn_down,   l.hc_attn_down_s,   nullptr);
                        add_slot(l.hc_attn_up,     l.hc_attn_up_s,     nullptr);
                        add_slot(l.hc_attn_inject, l.hc_attn_inject_s, nullptr, 4);
                    }
                    if (quant_hc && !l.hc_ffn_down_inject && l.hc_ffn_down && l.hc_ffn_up && l.hc_ffn_inject) {
                        add_slot(l.hc_ffn_down,    l.hc_ffn_down_s,    nullptr);
                        add_slot(l.hc_ffn_up,      l.hc_ffn_up_s,      nullptr);
                        add_slot(l.hc_ffn_inject,  l.hc_ffn_inject_s,  nullptr, 4);
                    }
                }
                if (!slots.empty()) {
                    ggml_backend_buffer_type_t q_buft = ggml_backend_dev_buffer_type(devices[0].dev);
                    ggml_init_params qip = { (2 * slots.size() + 4) * ggml_tensor_overhead(), nullptr, true };
                    ggml_context_ptr qctx_ptr { ggml_init(qip) };
                    ggml_context * qctx = qctx_ptr.get();
                    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> qpairs;
                    qpairs.reserve(slots.size());
                    size_t orig_bytes = 0;
                    for (const auto & sl : slots) {
                        ggml_tensor * src_w = *sl.w;
                        orig_bytes += ggml_nbytes(src_w);
                        ggml_tensor * qw = ggml_new_tensor_2d(qctx, GGML_TYPE_F8_E4M3, src_w->ne[0], src_w->ne[1]);
                        ggml_set_name(qw, (std::string(src_w->name) + ".fp8").c_str());
                        ggml_tensor * qs = ggml_new_tensor_1d(qctx, GGML_TYPE_F32, src_w->ne[1]);
                        ggml_set_name(qs, (std::string(src_w->name) + ".fp8_s").c_str());
                        qpairs.emplace_back(qw, qs);
                    }
                    ggml_backend_buffer_t qbuf = ggml_backend_alloc_ctx_tensors_from_buft(qctx, q_buft);
                    if (qbuf) {
                        ggml_backend_buffer_set_usage(qbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        bool all_ok = true;
                        for (size_t si = 0; si < slots.size(); ++si) {
                            const ggml_tensor * src_w = *slots[si].w;
                            if (!quant_fn(src_w->data, qpairs[si].first->data, qpairs[si].second->data,
                                    src_w->ne[1], src_w->ne[0])) {
                                all_ok = false;
                                break;
                            }
                        }
                        if (all_ok) {
                            for (size_t si = 0; si < slots.size(); ++si) {
                                *slots[si].w = qpairs[si].first;
                                *slots[si].s = qpairs[si].second;
                            }
                            adopt_buffer(std::move(qctx_ptr), ggml_backend_buffer_ptr(qbuf));
                            LLAMA_LOG_WARN("%s: GGML_QWEN4_DENSE_FP8=1: quantized %zu target BF16 dense projections to row-scaled FP8 (%.1f MiB -> %.1f MiB on %s)\n",
                                    __func__, slots.size(),
                                    orig_bytes / (1024.0 * 1024.0),
                                    ggml_backend_buffer_get_size(qbuf) / (1024.0 * 1024.0),
                                    ggml_backend_buft_name(q_buft));
                        } else {
                            ggml_backend_buffer_free(qbuf);
                        }
                    }
                }
            }
        }
    }

    return true;
}

ggml_tensor * llama_model_base::create_tensor(llama_model_loader & ml, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    const buft_list_t * buft_list_layer = nullptr;
    if (tn.bid != -1) {
        // blocks that are not model layers (e.g. the blocks of a head) go with the output
        buft_list_layer = (size_t) tn.bid < pimpl->dev_layer.size() ? pimpl->dev_layer.at(tn.bid).buft_list : pimpl->dev_output.buft_list;
    }
    return ml.create_tensor(
        hparams, &pimpl->cpu_buft_list, pimpl->dev_input.buft_list, pimpl->dev_output.buft_list, buft_list_layer,
        tn, ne, flags);
}

std::string llama_model::arch_name() const {
    return llm_arch_name(arch);
}

std::string llama_model::type_name() const {
    return llm_type_name(type);
}

std::string llama_model::desc() const {
    return pimpl->desc_str;
}

llama_ftype llama_model::ftype() const {
    return pimpl->ftype;
}

size_t llama_model::size() const {
    return pimpl->n_bytes;
}

size_t llama_model::n_tensors() const {
    return tensors_by_name.size();
}

size_t llama_model::n_devices() const {
    return devices.size();
}

void llama_model::adopt_buffer(ggml_context_ptr ctx, ggml_backend_buffer_ptr buf) {
    std::vector<ggml_backend_buffer_ptr> bufs;
    bufs.push_back(std::move(buf));
    pimpl->ctxs_bufs.emplace_back(std::move(ctx), std::move(bufs));
}

const float * llama_model::tensor_split() const {
    return params.tensor_split;
}

const std::vector<float> & llama_model::resolved_tensor_split() const {
    return pimpl->tensor_split_resolved;
}

uint32_t llama_model::n_gpu_layers() const {
    // note: plus 1 for the "output" layer
    return params.n_gpu_layers >= 0 ? params.n_gpu_layers : hparams.n_layer_all + 1;
}

llama_split_mode llama_model::split_mode() const {
    return params.split_mode;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_model::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, bufs] : pimpl->ctxs_bufs) {
        if (hparams.no_alloc) {
            GGML_ASSERT(bufs.size() == 1);
            ggml_backend_buffer_t buf = bufs[0].get();
            GGML_ASSERT(ggml_backend_buffer_get_base(buf) == nullptr);
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            for (const auto & buf : bufs) {
                // GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) != nullptr); // multi_buffer does not have a defined base
                ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
            }
        }
    }
    return ret;
}

uint64_t llama_model::n_elements() const {
    return pimpl->n_elements;
}

void llama_model::print_info() const {
    const std::string rope_scaling_type = llama_rope_scaling_type_name(hparams.rope_scaling_type_train);

    auto print_f = [](const std::function<int32_t(uint32_t)> & f, uint32_t n) {
        bool is_var = false;

        std::vector<int32_t> v;
        for (uint32_t i = 0; i < n; ++i) {
            v.push_back(f(i));
            if (v[i] != v[0]) {
                is_var = true;
            }
        }

        std::stringstream ss;

        if (is_var) {
            ss << "[";
            for (uint32_t i = 0; i < n; ++i) {
                ss << v[i];
                if (i < n - 1) {
                    ss << ", ";
                }
            }
            ss << "]";
        } else {
            ss << v[0];
        }

        return ss.str();
    };

    // hparams
    LLAMA_LOG_INFO("%s: arch                  = %s\n",     __func__, arch_name().c_str());
    LLAMA_LOG_INFO("%s: vocab_only            = %d\n",     __func__, hparams.vocab_only);
    LLAMA_LOG_INFO("%s: no_alloc              = %d\n",     __func__, hparams.no_alloc);

    if (!hparams.vocab_only) {
        LLAMA_LOG_INFO("%s: n_ctx_train           = %u\n",     __func__, hparams.n_ctx_train);
        LLAMA_LOG_INFO("%s: n_embd_inp            = %u\n",     __func__, hparams.n_embd_inp());
        LLAMA_LOG_INFO("%s: n_embd                = %u\n",     __func__, hparams.n_embd);
        LLAMA_LOG_INFO("%s: n_embd_out            = %u\n",     __func__, hparams.n_embd_out());
        LLAMA_LOG_INFO("%s: n_layer               = %u\n",     __func__, hparams.n_layer());
        LLAMA_LOG_INFO("%s: n_layer_all           = %u\n",     __func__, hparams.n_layer_all);
        LLAMA_LOG_INFO("%s: n_head                = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head(il);    }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_head_kv             = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_head_kv(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_rot                 = %u\n",     __func__, hparams.n_rot_full);
        LLAMA_LOG_INFO("%s: n_swa                 = %u\n",     __func__, hparams.n_swa);
        LLAMA_LOG_INFO("%s: is_swa_any            = %u\n",     __func__, hparams.is_swa_any());
        LLAMA_LOG_INFO("%s: non_causal_type       = %d\n",     __func__, hparams.non_causal_type);
        LLAMA_LOG_INFO("%s: n_embd_head_k         = %u\n",     __func__, hparams.n_embd_head_k_full);
        LLAMA_LOG_INFO("%s: n_embd_head_v         = %u\n",     __func__, hparams.n_embd_head_v_full);
        LLAMA_LOG_INFO("%s: n_gqa                 = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_gqa(il);        }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_k_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_k_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_embd_v_gqa          = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_embd_v_gqa(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: f_norm_eps            = %.1e\n",   __func__, hparams.f_norm_eps);
        LLAMA_LOG_INFO("%s: f_norm_rms_eps        = %.1e\n",   __func__, hparams.f_norm_rms_eps);
        LLAMA_LOG_INFO("%s: f_clamp_kqv           = %.1e\n",   __func__, hparams.f_clamp_kqv);
        LLAMA_LOG_INFO("%s: f_max_alibi_bias      = %.1e\n",   __func__, hparams.f_max_alibi_bias);
        LLAMA_LOG_INFO("%s: f_logit_scale         = %.1e\n",   __func__, hparams.f_logit_scale);
        LLAMA_LOG_INFO("%s: f_attn_scale          = %.1e\n",   __func__, hparams.f_attention_scale);
        LLAMA_LOG_INFO("%s: f_attn_value_scale    = %.4f\n",   __func__, hparams.f_attn_value_scale);
        LLAMA_LOG_INFO("%s: n_ff                  = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_expert              = %u\n",     __func__, hparams.n_expert);
        LLAMA_LOG_INFO("%s: n_expert_used         = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_expert_used(il); }, hparams.n_layer_all).c_str());
        LLAMA_LOG_INFO("%s: n_expert_groups       = %d\n",     __func__, hparams.n_expert_groups);
        LLAMA_LOG_INFO("%s: n_group_used          = %d\n",     __func__, hparams.n_group_used);
        LLAMA_LOG_INFO("%s: causal attn           = %d\n",     __func__, hparams.causal_attn);
        LLAMA_LOG_INFO("%s: pooling type          = %d\n",     __func__, hparams.pooling_type);
        LLAMA_LOG_INFO("%s: rope type             = %d\n",     __func__, hparams.rope_type);
        LLAMA_LOG_INFO("%s: rope scaling          = %s\n",     __func__, rope_scaling_type.c_str());
        LLAMA_LOG_INFO("%s: freq_base_train       = %.1f\n",   __func__, hparams.rope_freq_base_train);
        LLAMA_LOG_INFO("%s: freq_scale_train      = %g\n",     __func__, hparams.rope_freq_scale_train);
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            LLAMA_LOG_INFO("%s: freq_base_swa         = %.1f\n",   __func__, hparams.rope_freq_base_train_swa);
            LLAMA_LOG_INFO("%s: freq_scale_swa        = %g\n",     __func__, hparams.rope_freq_scale_train_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_k_swa     = %u\n",     __func__, hparams.n_embd_head_k_swa);
            LLAMA_LOG_INFO("%s: n_embd_head_v_swa     = %u\n",     __func__, hparams.n_embd_head_v_swa);
            LLAMA_LOG_INFO("%s: n_rot_swa             = %u\n",     __func__, hparams.n_rot_swa);
        }
        LLAMA_LOG_INFO("%s: n_ctx_orig_yarn       = %u\n",     __func__, hparams.n_ctx_orig_yarn);
        LLAMA_LOG_INFO("%s: rope_yarn_log_mul     = %.4f\n",   __func__, hparams.rope_yarn_log_mul);
        LLAMA_LOG_INFO("%s: rope_finetuned        = %s\n",     __func__, hparams.rope_finetuned ? "yes" : "unknown");
        if (arch == LLM_ARCH_GRANITE &&
            std::any_of(hparams.deepstack_mapping_arr.begin(),
                        hparams.deepstack_mapping_arr.end(),
                        [](const auto & entry) { return entry >= 0; })) {
            LLAMA_LOG_INFO("%s: deepstack_mapping_arr = %s\n", __func__,
                           print_f([&](uint32_t il) { return hparams.deepstack_mapping_arr[il]; },
                           hparams.n_layer_all).c_str());
        }
        // MRoPE (Multi-axis Rotary Position Embedding) sections
        if (const auto & s = hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
            LLAMA_LOG_INFO("%s: mrope sections        = [%d, %d, %d, %d]\n", __func__, s[0], s[1], s[2], s[3]);
        }
        if (hparams.rope_section_order != LLAMA_ROPE_SECTION_ORDER_TYXZ) {
            LLAMA_LOG_INFO("%s: rope section order    = %s\n", __func__, llama_rope_section_order_name(hparams.rope_section_order).c_str());
        }
        if (!classifier_labels.empty()) {
            LLAMA_LOG_INFO("%s: n_cls_out             = %u\n", __func__, hparams.n_cls_out);

            size_t i = 0;
            for (const auto & label : classifier_labels) {
                LLAMA_LOG_INFO("%s: cls_label[%2zu]         = %s\n", __func__, i++, label.c_str());
            }
        }

        if (arch == LLM_ARCH_MAMBA ||
                arch == LLM_ARCH_MAMBA2 ||
                arch == LLM_ARCH_JAMBA ||
                arch == LLM_ARCH_FALCON_H1 ||
                arch == LLM_ARCH_PLAMO2 ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_QWEN3NEXT ||
                arch == LLM_ARCH_QWEN35 ||
                arch == LLM_ARCH_QWEN35MOE ||
                arch == LLM_ARCH_NEMOTRON_H ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: ssm_d_conv            = %u\n",     __func__, hparams.ssm_d_conv);
            LLAMA_LOG_INFO("%s: ssm_d_inner           = %u\n",     __func__, hparams.ssm_d_inner);
            LLAMA_LOG_INFO("%s: ssm_d_state           = %u\n",     __func__, hparams.ssm_d_state);
            LLAMA_LOG_INFO("%s: ssm_dt_rank           = %u\n",     __func__, hparams.ssm_dt_rank);
            LLAMA_LOG_INFO("%s: ssm_n_group           = %u\n",     __func__, hparams.ssm_n_group);
            LLAMA_LOG_INFO("%s: ssm_dt_b_c_rms        = %d\n",     __func__, hparams.ssm_dt_b_c_rms);
        }

        LLAMA_LOG_INFO("%s: model type            = %s\n",     __func__, type_name().c_str());
        if (pimpl->n_elements >= 1e12) {
            LLAMA_LOG_INFO("%s: model params          = %.2f T\n", __func__, pimpl->n_elements*1e-12);
        } else if (pimpl->n_elements >= 1e9) {
            LLAMA_LOG_INFO("%s: model params          = %.2f B\n", __func__, pimpl->n_elements*1e-9);
        } else if (pimpl->n_elements >= 1e6) {
            LLAMA_LOG_INFO("%s: model params          = %.2f M\n", __func__, pimpl->n_elements*1e-6);
        } else {
            LLAMA_LOG_INFO("%s: model params          = %.2f K\n", __func__, pimpl->n_elements*1e-3);
        }

        // general kv
        LLAMA_LOG_INFO("%s: general.name          = %s\n",    __func__, name.c_str());

        if (arch == LLM_ARCH_DEEPSEEK) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff_exp(il); }, hparams.n_layer_all).c_str());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
        }

        if (arch == LLM_ARCH_DEEPSEEK2 || arch == LLM_ARCH_DEEPSEEK2OCR ||
                arch == LLM_ARCH_DEEPSEEK32 || arch == LLM_ARCH_GLM_DSA ||
                arch == LLM_ARCH_DOTS3NOTE || arch == LLM_ARCH_MISTRAL4 ||
                arch == LLM_ARCH_HY_V4) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_lora_q              = %d\n",     __func__, hparams.n_lora_q);
            LLAMA_LOG_INFO("%s: n_lora_kv             = %d\n",     __func__, hparams.n_lora_kv);
            LLAMA_LOG_INFO("%s: n_embd_head_k_mla     = %d\n",     __func__, hparams.n_embd_head_k_mla());
            LLAMA_LOG_INFO("%s: n_embd_head_v_mla     = %d\n",     __func__, hparams.n_embd_head_v_mla());
            LLAMA_LOG_INFO("%s: n_ff_exp              = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff_exp(il); }, hparams.n_layer_all).c_str());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_QWEN2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff_exp(il); }, hparams.n_layer_all).c_str());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_MELLUM ||
                arch == LLM_ARCH_COHERE2MOE ||
                arch == LLM_ARCH_QWEN3MOE ||
                arch == LLM_ARCH_OPENAI_MOE ||
                arch == LLM_ARCH_QWEN3VLMOE ||
                arch == LLM_ARCH_RND1) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff_exp(il); }, hparams.n_layer_all).c_str());
        }

        if (arch == LLM_ARCH_MINICPM ||
                arch == LLM_ARCH_GRANITE ||
                arch == LLM_ARCH_GRANITE_MOE ||
                arch == LLM_ARCH_GRANITE_HYBRID ||
                arch == LLM_ARCH_GRANITE_SWITCH ||
                arch == LLM_ARCH_NEMOTRON_H_MOE) {
            LLAMA_LOG_INFO("%s: f_embedding_scale     = %f\n", __func__, hparams.f_embedding_scale);
            LLAMA_LOG_INFO("%s: f_residual_scale      = %f\n", __func__, hparams.f_residual_scale);
            LLAMA_LOG_INFO("%s: f_attention_scale     = %f\n", __func__, hparams.f_attention_scale);
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n", __func__, hparams.n_ff_shexp);
        }

        if (arch == LLM_ARCH_BAILINGMOE) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff_exp(il); }, hparams.n_layer_all).c_str());
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
        }

        if (arch == LLM_ARCH_BAILINGMOE2 || arch == LLM_ARCH_BAILINGMOE3) {
            LLAMA_LOG_INFO("%s: n_layer_dense_lead    = %d\n",     __func__, hparams.n_layer_dense_lead);
            LLAMA_LOG_INFO("%s: n_ff_exp              = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff_exp(il); }, hparams.n_layer_all).c_str());
            LLAMA_LOG_INFO("%s: n_ff_shexp            = %d\n",     __func__, hparams.n_ff_shexp);
            LLAMA_LOG_INFO("%s: n_expert_shared       = %d\n",     __func__, hparams.n_expert_shared);
            LLAMA_LOG_INFO("%s: expert_weights_scale  = %.1f\n",   __func__, hparams.expert_weights_scale);
            LLAMA_LOG_INFO("%s: expert_weights_norm   = %d\n",     __func__, hparams.expert_weights_norm);
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
            LLAMA_LOG_INFO("%s: n_layer_nextn         = %d\n",     __func__, hparams.n_layer_nextn);
        }

        if (arch == LLM_ARCH_SMALLTHINKER || arch == LLM_ARCH_LFM2MOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff_exp(il); }, hparams.n_layer_all).c_str());
            LLAMA_LOG_INFO("%s: expert_gating_func    = %s\n",     __func__, llama_expert_gating_func_name((llama_expert_gating_func_type) hparams.expert_gating_func));
        }

        if (arch == LLM_ARCH_GROVEMOE) {
            LLAMA_LOG_INFO("%s: n_ff_exp              = %s\n",     __func__, print_f([&](uint32_t il) { return hparams.n_ff_exp(il); }, hparams.n_layer_all).c_str());
            LLAMA_LOG_INFO("%s: n_ff_chexp            = %d\n",     __func__, hparams.n_ff_chexp);
            LLAMA_LOG_INFO("%s: n_group_experts       = %d\n",     __func__, hparams.n_group_experts);
            LLAMA_LOG_INFO("%s: expert_group_scale    = %.2f\n",   __func__, hparams.expert_group_scale);
        }
    }

    vocab.print_info();
}

ggml_backend_dev_t llama_model::dev_layer(int il) const {
    return pimpl->dev_layer.at(il).dev;
}

ggml_tensor * llama_model::get_layer_hop(int il, int64_t n_rows) const {
    std::lock_guard<std::mutex> lock(pimpl->hop_mutex);

    auto it = pimpl->hops.find(il);
    if (it != pimpl->hops.end()) {
        ggml_tensor * hop = ggml_get_first_tensor(it->second.first.get());
        if (hop->ne[1] < n_rows) {
            throw std::runtime_error(format("layer %d hop holds %" PRId64 " rows, %" PRId64 " needed", il, hop->ne[1], n_rows));
        }
        return hop;
    }

    // the receiving half reads it, so it lives with the boundary layer
    ggml_backend_dev_t dev = dev_layer(il);
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();

    ggml_init_params ip = { ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor * hop = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, (int64_t) hparams.n_embd * std::max(1u, hparams.dsv4_hc_mult), n_rows);
    ggml_format_name(hop, "layer_hop_%d", il);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    if (!buf) {
        throw std::runtime_error(format("failed to allocate the layer %d hop", il));
    }
    ggml_backend_buffer_clear(buf.get(), 0);

    pimpl->hops.emplace(il, std::make_pair(std::move(ctx), std::move(buf)));
    return hop;
}

ggml_backend_dev_t llama_model::dev_output() const {
    return pimpl->dev_output.dev;
}

template<typename F>
static bool buft_supported(ggml_backend_buffer_type_t buft, ggml_backend_dev_t dev, F & fn) {
    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead()*8,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx { ggml_init(params) };
    if (!ctx) {
        throw std::runtime_error(format("failed to create ggml context"));
    }

    ggml_backend_buffer_ptr buf { ggml_backend_buft_alloc_buffer(buft, 0) };
    ggml_tensor * op_tensor = fn(ctx.get());
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op_tensor->src[i] != nullptr) {
            assert(op_tensor->src[i]->buffer == nullptr);
            op_tensor->src[i]->buffer = buf.get();
        }
    }

    bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);

    return op_supported;
}

template<typename F>
static ggml_backend_buffer_type_t select_buft(const buft_list_t & buft_list, const F & fn) {
    for (const auto & cur : buft_list) {
        ggml_backend_dev_t cur_dev = cur.first;
        ggml_backend_buffer_type_t cur_buft = cur.second;
        if (buft_supported(cur_buft, cur_dev, fn)) {
            return cur_buft;
        }
    }

    throw std::runtime_error(format("no suitable buffer type found"));
}

ggml_backend_buffer_type_t llama_model::select_buft(int il) const {
    return ::select_buft(
            *pimpl->dev_layer.at(il).buft_list,
            [&](ggml_context * ctx) {
                ggml_tensor * cur = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                ggml_tensor * layer_dir = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hparams.n_embd);
                return ggml_add(ctx, cur, layer_dir);
            });
}

bool llama_model::has_tensor_overrides() const {
    return pimpl->has_tensor_overrides;
}

const ggml_tensor * llama_model::get_tensor(const char * name) const {
    auto it = std::find_if(tensors_by_name.begin(), tensors_by_name.end(),
            [name](const std::pair<std::string, ggml_tensor *> & it) {
                return it.first == name;
            });
    if (it == tensors_by_name.end()) {
        return nullptr;
    }

    return it->second;
}

float llama_model::get_rope_freq_base (const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_base_train_swa : cparams.rope_freq_base;
}

float llama_model::get_rope_freq_scale(const llama_cparams & cparams, int il) const {
    return hparams.is_swa(il) ? hparams.rope_freq_scale_train_swa : cparams.rope_freq_scale;
}

ggml_tensor * llama_model::get_rope_factors(const llama_cparams & cparams, int il) const {
    const uint32_t n_ctx_seq = cparams.n_ctx_seq;

    // choose long/short freq factors based on the context size
    if (layers[il].rope_freqs != nullptr) {
        return layers[il].rope_freqs;
    }

    if (n_ctx_seq > hparams.n_ctx_orig_yarn) {
        return layers[il].rope_long;
    }

    return layers[il].rope_short;
}

bool llama_model::supports_classic_vbr() const {
    return arch == LLM_ARCH_BAILINGMOE3;
}

bool llama_model::supports_mtp_draft_chain() const {
    return (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_GLM5_NEXT || arch == LLM_ARCH_NEMOCHONK) &&
            split_mode() != LLAMA_SPLIT_MODE_TENSOR && hparams.n_layer_nextn == 1;
}

bool llama_model::supports_turbo_vbr() const {
    // DSV4 owns a specialized, safe Q8-capped interpretation of Turbo VBR.
    if (arch == LLM_ARCH_DEEPSEEK4) {
        return true;
    }

    // These target contexts use specialized cache owners that do not consume the
    // ordinary VBR parameters. Do not advertise a dynamic ladder merely because
    // their metadata happens to contain a compatible attention head dimension.
    switch (arch) {
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_DFLASH:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_DFLASH_DRAFT:
        case LLM_ARCH_GEMMA4_DFLASH_DRAFT:
            return false;
        default:
            break;
    }

    bool has_kv = false;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        if (!hparams.has_kv(il) || hparams.n_head_kv(il) == 0) {
            continue;
        }
        has_kv = true;

        // Dynamic Turbo pads K and V to one common head width, like static Turbo.
        if (!hparams.turbo_head_supported(il)) {
            return false;
        }
        if (arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
            // Indexed FA on CUDA currently supports head width 128 only under Turbo padding.
            if (hparams.turbo_head_pad(il) != 128u) {
                return false;
            }
        }
    }
    return has_kv;
}

llama_memory_i * llama_model::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    llama_memory_i * res;

    // Allocation padding is independent of the cache's model-scoped attention
    // read padding, so small contexts remain valid under tensor splitting.
    const uint32_t attn_n_pad = 1;

    // TurboQuant dynamic-VBR inputs for the attention KV caches (no-op unless armed);
    // recurrent/DSA caches do not take them
    const llama_memory_vbr_params vbr = {
        /*.dynamic               =*/ cparams.vbr_dynamic,
        /*.codec                 =*/ cparams.vbr_codec,
        /*.budget_bytes          =*/ cparams.vbr_vram_budget_bytes,
        /*.min_bits              =*/ cparams.vbr_min_bits,
        /*.min_bits_explicit     =*/ cparams.vbr_min_bits_explicit,
        /*.budget_explicit       =*/ cparams.vbr_budget_explicit,
        /*.growth_headroom_bytes =*/ cparams.vbr_growth_headroom_bytes,
        /*.device_share          =*/ 1.0,
        /*.pin_k                 =*/ cparams.vbr_pin_k,
        /*.pin_v                 =*/ cparams.vbr_pin_v,
        /*.trace_label           =*/ nullptr,
        /*.compute_backend_for_buft =*/ params.compute_backend_for_buft,
    };

    // MTP draft context whose NextN block attends densely: plain attention cache over the nextn layer(s) only
    auto create_nextn_kv_cache = [&]() {
        return new llama_kv_cache(
                *this,
                hparams,
                params.type_k,
                params.type_v,
                !cparams.flash_attn,
                cparams.offload_kqv,
                cparams.kv_unified,
                cparams.n_ctx_seq,
                cparams.n_seq_max,
                attn_n_pad,
                hparams.n_swa,
                hparams.swa_type,
                nullptr,
                [&](uint32_t il) { return il >= hparams.n_layer(); },
                nullptr,
                nullptr);
    };

    switch (arch) {
        // Models that need specific instantiation should be handled in the
        // switch statement
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_DREAM:
            {
                res = new llama_kv_cache(
                        *this,
                        hparams,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        attn_n_pad,
                        hparams.n_swa,
                        hparams.swa_type,
                        nullptr,
                        nullptr,
                        nullptr,
                        nullptr,
                        vbr);
            } break;
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_DFLASH_DRAFT:
        case LLM_ARCH_GEMMA4_DFLASH_DRAFT:
        case LLM_ARCH_CLEF:
            {
                res = nullptr;
            } break;
        case LLM_ARCH_MINIMAX_M3:
            {
                // sparse (MSA) layers carry an indexer key cache, but leading dense layers do not
                llama_kv_cache::layer_filter_cb filter_idx =
                    [&](int32_t il) { return (uint32_t) il >= hparams.n_layer_dense_lead; };

                res = new llama_kv_cache_msa(
                        *this,
                        params.type_k,
                        params.type_v,
                        !cparams.flash_attn,
                        cparams.offload_kqv,
                        cparams.kv_unified,
                        cparams.n_ctx_seq,
                        cparams.n_seq_max,
                        attn_n_pad,
                        hparams.n_swa,
                        hparams.swa_type,
                        nullptr,
                        filter_idx,
                        nullptr);
            } break;
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_DEEPSEEK32:
            {
                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && hparams.n_layer_nextn > 0) {
                    // The NextN/MTP draft head runs dense MLA (no DSA indexer)
                    res = create_nextn_kv_cache();
                } else {
                    // Main context: DSA cache for the trunk layers only - the nextn
                    // layer(s) are never attended by the trunk graph.
                    llama_kv_cache::layer_filter_cb filter_mla = nullptr;
                    if (hparams.n_layer_nextn > 0) {
                        filter_mla = [&](uint32_t il) { return il < hparams.n_layer(); };
                    }
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return il < hparams.n_layer() && (arch != LLM_ARCH_GLM_DSA || hparams.is_indexer_full(il)); };

                    res = new llama_kv_cache_dsa(
                            *this,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            attn_n_pad,
                            hparams.n_swa,
                            hparams.swa_type,
                            filter_mla,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_GLM5_NEXT:
            {
                // The NextN draft block attends densely, so the MTP context holds only its MLA cache.
                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && hparams.n_layer_nextn > 0) {
                    res = create_nextn_kv_cache();
                    break;
                }

                // KDA layers are recurrent, the DSA layers use a K-only MLA cache plus an indexer cache.
                // The Nextn block is never attended by the trunk graph, a layer-split context keeps its range only
                const auto in_range = [&](uint32_t il) {
                    return (int32_t) il >= cparams.layer_begin && (int32_t) il < cparams.layer_end;
                };
                llama_memory_hybrid_idx::layer_filter_cb filter_attn = [&](uint32_t il) {
                    return in_range(il) && !hparams.is_recr(il);
                };
                llama_memory_hybrid_idx::layer_filter_cb filter_idx = [&](uint32_t il) {
                    return in_range(il) && !hparams.is_recr(il) && hparams.is_indexer_full(il);
                };
                llama_memory_hybrid_idx::layer_filter_cb filter_recr = [&](uint32_t il) {
                    return in_range(il) && hparams.is_recr(il);
                };

                res = new llama_memory_hybrid_idx(
                    /* model             */ *this,
                    /* attn_type_k       */ params.type_k,
                    /* attn_type_v       */ params.type_v,
                    /* attn_v_trans      */ !cparams.flash_attn,
                    /* attn_kv_size      */ cparams.n_ctx_seq,
                    /* attn_n_pad        */ 1,
                    /* attn_n_swa        */ hparams.n_swa,
                    /* attn_swa_type     */ hparams.swa_type,
                    /* recurrent_type_r  */ GGML_TYPE_F32,
                    /* recurrent_type_s  */ GGML_TYPE_F32,
                    /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                    /* n_seq_max         */ cparams.n_seq_max,
                    /* n_rs_seq          */ cparams.n_rs_seq,
                    /* offload           */ cparams.offload_kqv,
                    /* unified           */ cparams.kv_unified,
                    /* filter_attn       */ std::move(filter_attn),
                    /* filter_recr       */ std::move(filter_recr),
                    /* filter_idx        */ std::move(filter_idx),
                    /* vbr               */ vbr,
                    /* type_idx          */ params.type_idx);
            } break;
        case LLM_ARCH_HY_V4:
            {
                if (hparams.indexer_top_k == 0) {
                    // full-attention checkpoint: no indexer, so no indexer key cache
                    res = new llama_kv_cache(
                            *this,
                            hparams,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            attn_n_pad,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr);
                } else {
                    // only "full" layers own an indexer, so the shared layers need no indexer cache
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return hparams.is_indexer_full(il); };

                    res = new llama_kv_cache_dsa(
                            *this,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            attn_n_pad,
                            hparams.n_swa,
                            hparams.swa_type,
                            nullptr,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_DOTS3NOTE:
            {
                GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && hparams.n_layer_nextn > 0) {
                    res = create_nextn_kv_cache();
                } else {
                    // main context: DSA cache for the trunk full-attention layers plus a window-sized SWA cache
                    llama_kv_cache::layer_filter_cb filter_mla = nullptr;
                    if (hparams.n_layer_nextn > 0) {
                        filter_mla = [&](uint32_t il) { return il < hparams.n_layer(); };
                    }
                    llama_kv_cache::layer_filter_cb filter_lid = [&](uint32_t il) { return il < hparams.n_layer() && hparams.is_indexer_full(il); };

                    res = new llama_kv_cache_dsa_iswa(
                            *this,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            1,
                            filter_mla,
                            filter_lid,
                            nullptr);
                }
            } break;
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_DEEPSEEK4:
            {
                GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                    const llama_memory_i::layer_filter_cb filter_mtp = [&](int32_t il) {
                        return il >= (int32_t) hparams.n_layer();
                    };

                    res = new llama_kv_cache_iswa(
                            *this,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            1,
                            nullptr,
                            filter_mtp,
                            nullptr,
                            nullptr);
                } else {
                    res = new llama_kv_cache_dsv4(
                            *this,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            1,
                            cparams.n_rs_seq,
                            nullptr,
                            nullptr,
                            vbr);
                }
            } break;
        case LLM_ARCH_DFLASH:
            {
                // DSV4 DSpark stages store a single MLA-style K per position (window = the draft ring)
                if (hparams.dsv4_hc_mult > 0) {
                    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE);

                    res = new llama_kv_cache_iswa(
                            *this,
                            params.type_k,
                            params.type_v,
                            !cparams.flash_attn,
                            cparams.offload_kqv,
                            params.swa_full,
                            cparams.kv_unified,
                            cparams.n_ctx_seq,
                            cparams.n_seq_max,
                            cparams.n_ubatch,
                            1,
                            nullptr,
                            nullptr,
                            nullptr,
                            nullptr);
                    break;
                }
            }
            [[fallthrough]];
        // Models that need standard caching should rely on recurrent/hybrid
        // checks
        default:
            {
                const bool qwen4_mtp_indexed = arch == LLM_ARCH_QWEN4EXP && hparams.n_layer_nextn > 0 &&
                    layers[hparams.n_layer()].index_k_proj && hparams.dsv4_compress_ratios[hparams.n_layer()] > 0;
                // Legacy dense MTP heads keep their plain attention cache; QSA
                // draft heads need the indexed wrapper with an empty recurrent child.
                const bool mtp_on_hybrid_qwen =
                    params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                    (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE ||
                     (arch == LLM_ARCH_QWEN4EXP && !qwen4_mtp_indexed) || arch == LLM_ARCH_BAILINGMOE3);

                const bool mtp_on_hybrid_nemotron =
                    params.ctx_type == LLAMA_CONTEXT_TYPE_MTP && arch == LLM_ARCH_NEMOTRON_H_MOE;

                if (llm_arch_is_recurrent(arch)) {
                    res = new llama_memory_recurrent(
                            *this,
                            GGML_TYPE_F32,
                            GGML_TYPE_F32,
                            cparams.offload_kqv,
                            std::max((uint32_t) 1, cparams.n_seq_max),
                            cparams.n_seq_max,
                            cparams.n_rs_seq,
                            nullptr);
                } else if (llm_arch_is_hybrid(arch) && !mtp_on_hybrid_qwen && !mtp_on_hybrid_nemotron) {
                    // The main difference between hybrid architectures is the
                    // layer filters, so pick the right one here
                    llama_memory_hybrid::layer_filter_cb filter_attn = nullptr;
                    llama_memory_hybrid::layer_filter_cb filter_recr = nullptr;
                    // only the sparse-attention architectures use llama_memory_hybrid_idx
                    // a null filter_idx means the GGUF has no indexer tensors
                    llama_memory_hybrid::layer_filter_cb filter_idx  = nullptr;
                    const bool needs_mem_idx = (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_NEMOCHONK);
                    if (arch == LLM_ARCH_FALCON_H1 || arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP) {
                        filter_attn = [&](uint32_t) { return true; };
                        filter_recr = [&](uint32_t) { return true; };
                    } else if (arch == LLM_ARCH_NEMOTRON_H || arch == LLM_ARCH_NEMOTRON_H_MOE) {
                        filter_attn = [&](uint32_t il) {
                            return !hparams.is_recr(il) && hparams.n_ff(il) == 0;
                        };
                        filter_recr = [&](uint32_t il) {
                            return hparams.is_recr(il) && hparams.n_ff(il) == 0;
                        };
                    } else if (arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_MINIMAX_01 || arch == LLM_ARCH_NEMOCHONK) {
                        filter_attn = [&](uint32_t il) {
                            return il < hparams.n_layer() && !hparams.is_recr(il);
                        };
                        filter_recr = [&](uint32_t il) {
                            return il < hparams.n_layer() && hparams.is_recr(il);
                        };

                        if (needs_mem_idx && hparams.indexer_head_size > 0) {
                            // sparse attention indexer runs on the dense-attention layers only
                            filter_idx = filter_attn;
                        }

                        // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
                        if (needs_mem_idx && params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                            filter_attn = [&](uint32_t il) { return il >= hparams.n_layer(); };
                            filter_recr = [&](uint32_t)    { return false; };
                            if (filter_idx) {
                                filter_idx = [&](uint32_t il) { return il >= hparams.n_layer(); };
                            }
                        }
                    }

                    if (needs_mem_idx) {
                        // Sparse attention owns a separate per-token indexer cache. The ordinary
                        // attention child is the sole Turbo/VBR owner; the indexed child is fixed
                        // F16 and the recurrent child remains fixed-layout. Artifact collection
                        // still refuses this three-child topology until QSA index state has a
                        // typed companion, so enabling live execution cannot publish an
                        // attention-only artifact.
                        res = new llama_memory_hybrid_idx(
                            /* model             */ *this,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_pad        */ attn_n_pad,
                            /* attn_n_swa        */ hparams.n_swa,
                            /* attn_swa_type     */ hparams.swa_type,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ GGML_TYPE_F32,
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* filter_idx        */ std::move(filter_idx),
                            /* vbr               */ vbr,
                            /* type_idx          */ params.type_idx);
                    } else if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        // Use hybrid-iswa for hybrid models with SWA
                        res = new llama_memory_hybrid_iswa(
                            /* model             */ *this,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_swa_full     */ params.swa_full,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_ubatch     */ cparams.n_ubatch,
                            /* attn_n_pad        */ attn_n_pad,
                            /* recurrent_type_r  */ GGML_TYPE_F32,
                            /* recurrent_type_s  */ GGML_TYPE_F32,
                            /* recurrent_rs_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* vbr               */ vbr);
                    } else {
                        res = new llama_memory_hybrid(
                            /* model             */ *this,
                            /* attn_type_k       */ params.type_k,
                            /* attn_type_v       */ params.type_v,
                            /* attn_v_trans      */ !cparams.flash_attn,
                            /* attn_kv_size      */ cparams.n_ctx_seq,
                            /* attn_n_pad        */ attn_n_pad,
                            /* attn_n_swa        */ hparams.n_swa,
                            /* attn_swa_type     */ hparams.swa_type,
                            /* recurrent_type_k  */ GGML_TYPE_F32,
                            /* recurrent_type_v  */ GGML_TYPE_F32,
                            /* recurrent_kv_size */ std::max((uint32_t) 1, cparams.n_seq_max),
                            /* n_seq_max         */ cparams.n_seq_max,
                            /* n_rs_seq          */ cparams.n_rs_seq,
                            /* offload           */ cparams.offload_kqv,
                            /* unified           */ cparams.kv_unified,
                            /* filter_attn       */ std::move(filter_attn),
                            /* filter_recr       */ std::move(filter_recr),
                            /* vbr               */ vbr);
                    }
                } else {
                    llama_kv_cache::layer_filter_cb filter = nullptr;
                    llama_memory_i::layer_reuse_cb reuse = nullptr;
                    llama_kv_cache::layer_share_cb share = nullptr;

                    if (arch == LLM_ARCH_GEMMA3N || arch == LLM_ARCH_GEMMA4) {
                        reuse = [&](uint32_t il) {
                            GGML_ASSERT(hparams.n_layer_kv_from_start >= 2);

                            if (il >= (uint32_t)hparams.n_layer_kv_from_start) {
                                return hparams.n_layer_kv_from_start - (hparams.is_swa(il) ? 2 : 1);
                            }

                            return -1;
                        };
                    }

                    if (mtp_on_hybrid_qwen || mtp_on_hybrid_nemotron) {
                        filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                    }

                    // Router layers belong to the trunk; all-NextN models have no trunk to exclude.
                    if (hparams.n_layer_nextn > 0 && hparams.n_layer() > 0 && hparams.router_layer < 0) {
                        if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                            filter = [&](uint32_t il) { return il >= hparams.n_layer(); };
                        } else {
                            filter = [&](uint32_t il) { return il <  hparams.n_layer(); };
                        }
                    }

                    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
                        GGML_ASSERT(hparams.is_swa_any());

                        if (arch == LLM_ARCH_GEMMA4_ASSISTANT) {
                            llama_memory_t mem_other = llama_get_memory(cparams.ctx_other);

                            share = [&](int32_t il) {
                                const llama_model * model_other = llama_get_model(cparams.ctx_other);

                                if (hparams.is_swa(il)) {
                                    return llama_model_n_layer(model_other) - 2;
                                }

                                return llama_model_n_layer(model_other) - 1;
                            };

                            res = new llama_kv_cache_iswa(
                                    *this,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    params.swa_full,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    cparams.n_ubatch,
                                    1,
                                    mem_other,
                                    filter,
                                    reuse,
                                    share,
                                    vbr);
                        } else {
                            res = new llama_kv_cache_iswa(
                                    *this,
                                    params.type_k,
                                    params.type_v,
                                    !cparams.flash_attn,
                                    cparams.offload_kqv,
                                    params.swa_full,
                                    cparams.kv_unified,
                                    cparams.n_ctx_seq,
                                    cparams.n_seq_max,
                                    cparams.n_ubatch,
                                    1,
                                    nullptr,
                                    filter,
                                    reuse,
                                    share,
                                    vbr);
                        }
                    } else {
                        GGML_ASSERT(!hparams.is_swa_any());

                        res = new llama_kv_cache(
                                *this,
                                hparams,
                                params.type_k,
                                params.type_v,
                                !cparams.flash_attn,
                                cparams.offload_kqv,
                                cparams.kv_unified,
                                cparams.n_ctx_seq,
                                cparams.n_seq_max,
                                attn_n_pad,
                                hparams.n_swa,
                                hparams.swa_type,
                                nullptr,
                                filter,
                                nullptr,
                                nullptr,
                                vbr);
                    }
                }
            }
    }

    return res;
}

ggml_cgraph * llama_model::build_graph(const llm_graph_params & params) const {
    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);

    // add on pooling layer
    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);

    // add backend sampling layers (if any)
    llm->build_sampling();

    // A speculative target can request raw greedy token IDs for every output
    // row, or the top-K raw candidates when the sampler only bans tokens. This
    // is intentionally separate from the DFlash drafter sampler: target
    // verification has already proved that the sampled token is among them.
    const int32_t target_k = llm->cparams.dflash_target_argmax_k;
    if (target_k > 0 && llm->res->t_logits) {
        GGML_ASSERT(llm->res->t_logits_argmax == nullptr);
        if (split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            llm->res->t_logits_argmax = ggml_topk_ext(llm->ctx0, llm->res->t_logits, target_k, 0.0f, 0);
            llm->res->t_logits_argmax->op_params[3] = -target_k;
        } else {
            llm->res->t_logits_argmax = target_k == 1 ?
                    ggml_argmax(llm->ctx0, llm->res->t_logits) :
                    ggml_topk_ext(llm->ctx0, llm->res->t_logits, target_k, 0.0f, 0);
        }
        ggml_build_forward_expand(llm->gf, llm->res->t_logits_argmax);
    }

    // if the gguf model was converted with --sentence-transformers-dense-modules
    // there will be two additional dense projection layers
    // dense linear projections are applied after pooling
    // TODO: move reranking logic here and generalize
    llm->build_dense_out(dense_2_out_layers, dense_2_out_layers_b, dense_3_out_layers);

    // Permit the backend to fuse an unobserved projection into greedy argmax.
    // Don't mark it OUTPUT or leave a lazy-readback pointer to elided storage.
    if (params.cparams.dflash_target_ids_only && llm->res->t_logits_argmax != nullptr &&
            split_mode() != LLAMA_SPLIT_MODE_TENSOR) {
        llm->res->t_logits = nullptr;
    }
    llm->res->set_outputs(params);

    // On Ampere, narrow DFlash2 verification batches can run faster through
    // MMQ than CUDA's ordinary quantized-matmul dispatch. The server only sets
    // this exact width while submitting a pure DFlash2 verification batch.
    if (params.cparams.dflash_target_mmq_batch > 0 &&
            params.ubatch.n_tokens == (uint32_t) params.cparams.dflash_target_mmq_batch &&
            params.n_outputs == params.ubatch.n_tokens) {
        for (int i = 0; i < ggml_graph_n_nodes(llm->gf); ++i) {
            ggml_tensor * node = ggml_graph_node(llm->gf, i);
            if (node->op == GGML_OP_MUL_MAT && node->src[0] && ggml_is_quantized(node->src[0]->type)) {
                ggml_mul_mat_set_hint(node, GGML_HINT_FORCE_MMQ);
            }
        }
    }

    return llm->res->get_gf();
}


//
// interface implementation
//

llama_model_params llama_model_default_params() {
    llama_model_params result = {
        /*.devices                     =*/ nullptr,
        /*.tensor_buft_overrides       =*/ nullptr,
        /*.n_gpu_layers                =*/ -1,
        /*.split_mode                  =*/ LLAMA_SPLIT_MODE_LAYER,
        /*.load_mode                   =*/ LLAMA_LOAD_MODE_AUTO,
        /*.lazy_mode                   =*/ LLAMA_LAZY_MODE_AUTO,
        /*.mmap_prefetch               =*/ LLAMA_MMAP_PREFETCH_MODE_AUTO,
        /*.repack_cache                =*/ nullptr,
        /*.main_gpu                    =*/ 0,
        /*.n_attn_owned                =*/ -1,
        /*.tensor_split                =*/ nullptr,
        /*.progress_callback           =*/ nullptr,
        /*.progress_callback_user_data =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.model_shared                =*/ nullptr,
        /*.vocab_only                  =*/ false,
        /*.check_tensors               =*/ false,
        /*.use_extra_bufts             =*/ true,
        /*.no_host                     =*/ false,
        /*.no_alloc                    =*/ false,
        /*.load_mtp                    =*/ false,
    };

    return result;
}

const llama_vocab * llama_model_get_vocab(const llama_model * model) {
    return &model->vocab;
}

void llama_free_model(llama_model * model) {
    llama_model_free(model);
}

void llama_model_free(llama_model * model) {
    delete model;
}

int32_t llama_model_n_ctx_train(const llama_model * model) {
    return model->hparams.n_ctx_train;
}

int32_t llama_model_n_ctx_orig_yarn(const llama_model * model) {
    return model->hparams.n_ctx_orig_yarn;
}

int32_t llama_model_n_embd(const llama_model * model) {
    return model->hparams.n_embd;
}

int32_t llama_model_n_embd_inp(const llama_model * model) {
    return model->hparams.n_embd_inp();
}

int32_t llama_model_n_embd_out(const llama_model * model) {
    return model->hparams.n_embd_out();
}

int32_t llama_model_n_layer(const llama_model * model) {
    return model->hparams.n_layer();
}

int32_t llama_model_n_layer_nextn(const llama_model * model) {
    return model->hparams.n_layer_nextn;
}

bool llama_model_has_mtp(const llama_model * model) {
    return model->hparams.has_mtp();
}

bool llama_model_set_draft_vocab(llama_model * model, const int32_t * ids, int32_t n_ids) {
    const ggml_tensor * src = model->output;
    const int64_t n_vocab = model->vocab.n_tokens();
    // only the qwen4exp MTP graph maps a trimmed shared head back through d2t
    if (model->arch != LLM_ARCH_QWEN4EXP ||
            src == nullptr || model->d2t != nullptr || model->output_s != nullptr || model->output_in_s != nullptr ||
            model->hparams.n_layer_nextn == 0 || model->hparams.no_alloc || n_ids <= 0 || n_ids >= n_vocab ||
            ggml_n_dims(src) != 2 || src->ne[1] != n_vocab || !ggml_is_contiguous(src)) {
        LLAMA_LOG_WARN("%s: this model's LM head cannot be trimmed to a draft vocabulary\n", __func__);
        return false;
    }
    for (int32_t i = 0; i < n_ids; ++i) {
        if (ids[i] < 0 || ids[i] >= n_vocab || (i > 0 && ids[i] <= ids[i - 1])) {
            LLAMA_LOG_WARN("%s: draft vocabulary ids must be ascending target token ids\n", __func__);
            return false;
        }
    }

    // the trimmed head lives where the drafter computes its logits
    ggml_backend_dev_t dev = model->dev_output();
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_buffer_type(dev) : ggml_backend_cpu_buffer_type();

    ggml_init_params ip = { /*.mem_size =*/ 2*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context_ptr ctx_ptr { ggml_init(ip) };
    ggml_tensor * head = ggml_new_tensor_2d(ctx_ptr.get(), src->type, src->ne[0], n_ids);
    ggml_tensor * d2t  = ggml_new_tensor_1d(ctx_ptr.get(), GGML_TYPE_I32, n_ids);
    ggml_set_name(head, "output.weight.draft_vocab");
    ggml_set_name(d2t, "d2t");
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx_ptr.get(), buft);
    if (buf == nullptr) {
        LLAMA_LOG_WARN("%s: failed to allocate the trimmed LM head on %s\n", __func__, ggml_backend_buft_name(buft));
        return false;
    }
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    // copy runs of consecutive ids at once; get_tensor also reassembles meta-split heads
    const size_t row = src->nb[1];
    std::vector<uint8_t> host((size_t) n_ids * row);
    for (int32_t i = 0; i < n_ids; ) {
        int32_t j = i + 1;
        while (j < n_ids && ids[j] == ids[j - 1] + 1) {
            ++j;
        }
        ggml_backend_tensor_get(src, host.data() + (size_t) i * row, (size_t) ids[i] * row, (size_t) (j - i) * row);
        i = j;
    }
    ggml_backend_tensor_set(head, host.data(), 0, host.size());
    ggml_backend_tensor_set(d2t, ids, 0, (size_t) n_ids * sizeof(int32_t));

    model->output = head;
    model->d2t    = d2t;
    model->adopt_buffer(std::move(ctx_ptr), ggml_backend_buffer_ptr(buf));

    LLAMA_LOG_INFO("%s: LM head trimmed to %d of %" PRId64 " tokens on %s (%.1f MiB)\n",
            __func__, n_ids, n_vocab, ggml_backend_buft_name(buft), ggml_nbytes(head) / 1024.0 / 1024.0);
    return true;
}

int32_t llama_model_dflash_selector_top_k(const llama_model * model) {
    return model->hparams.dflash_selector_top_k;
}

int32_t llama_model_n_head(const llama_model * model) {
    return model->hparams.n_head();
}

int32_t llama_model_n_head_kv(const llama_model * model) {
    return model->hparams.n_head_kv();
}

bool llama_model_kv_cache_types_coupled(const llama_model * model) {
    return model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41;
}

bool llama_model_supports_vbr_codec(const llama_model * model, llama_vbr_codec codec) {
    switch (codec) {
        case LLAMA_VBR_CODEC_TURBO:   return model->supports_turbo_vbr();
        case LLAMA_VBR_CODEC_CLASSIC: return model->supports_classic_vbr();
    }
    return false;
}

int32_t llama_model_n_swa(const llama_model * model) {
    // dsv4 kv-cache has SWA but it cannot be used as a rollback because of
    // other compression ratios, so we return 0 here
    if (model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) {
        return 0;
    }
    return model->hparams.n_swa;
}


uint32_t llama_model_n_cls_out(const struct llama_model * model) {
    return model->hparams.n_cls_out;
}

const char * llama_model_cls_label(const struct llama_model * model, uint32_t i) {
    if (i < model->classifier_labels.size()) {
        return model->classifier_labels[i].c_str();
    }

    return nullptr;
}

// deprecated
int32_t llama_n_ctx_train(const llama_model * model) {
    return llama_model_n_ctx_train(model);
}

// deprecated
int32_t llama_n_embd(const llama_model * model) {
    return llama_model_n_embd(model);
}

// deprecated
int32_t llama_n_layer(const llama_model * model) {
    return llama_model_n_layer(model);
}

// deprecated
int32_t llama_n_head(const llama_model * model) {
    return llama_model_n_head(model);
}

llama_rope_type llama_model_rope_type(const llama_model * model) {
    switch (model->arch) {
        // these models do not use RoPE
        case LLM_ARCH_CLIP:
        case LLM_ARCH_GPT2:
        case LLM_ARCH_GPTJ:
        case LLM_ARCH_MPT:
        case LLM_ARCH_REFACT:
        case LLM_ARCH_BLOOM:
        case LLM_ARCH_MAMBA:
        case LLM_ARCH_MAMBA2:
        case LLM_ARCH_JAMBA:
        case LLM_ARCH_JINA_BERT_V2:
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_JAIS:
        case LLM_ARCH_RWKV6:
        case LLM_ARCH_RWKV6QWEN2:
        case LLM_ARCH_RWKV7:
        case LLM_ARCH_ARWKV7:
        case LLM_ARCH_WAVTOKENIZER_DEC:
        case LLM_ARCH_NEMOCHONK:
        case LLM_ARCH_NEMOTRON_H:
        case LLM_ARCH_NEMOTRON_H_MOE:
        case LLM_ARCH_KIMI_LINEAR:
        case LLM_ARCH_KIMI_K3:
        case LLM_ARCH_GLM5_NEXT:
        case LLM_ARCH_INKLING2:
        case LLM_ARCH_INKLING2_LOOP:
            return LLAMA_ROPE_TYPE_NONE;

        // use what we call a normal RoPE, operating on pairs of consecutive head values
        case LLM_ARCH_LLAMA:
        case LLM_ARCH_LLADA:
        case LLM_ARCH_LLAMA4:
        case LLM_ARCH_DECI:
        case LLM_ARCH_BAICHUAN:
        case LLM_ARCH_STARCODER:
        case LLM_ARCH_INTERNLM2:
        case LLM_ARCH_MINICPM:
        case LLM_ARCH_XVERSE:
        case LLM_ARCH_COMMAND_R:
        case LLM_ARCH_COHERE2:
        case LLM_ARCH_COHERE2MOE:
        case LLM_ARCH_OLMO:
        case LLM_ARCH_ARCTIC:
        case LLM_ARCH_DEEPSEEK:
        case LLM_ARCH_DEEPSEEK2:
        case LLM_ARCH_DEEPSEEK2OCR:
        case LLM_ARCH_DEEPSEEK32:
        case LLM_ARCH_DEEPSEEK4:
        case LLM_ARCH_DEEPSEEK41:
        case LLM_ARCH_PLM:
        case LLM_ARCH_CHATGLM:
        case LLM_ARCH_GRANITE:
        case LLM_ARCH_GRANITE_MOE:
        case LLM_ARCH_GRANITE_HYBRID:
        case LLM_ARCH_GRANITE_SWITCH:
        case LLM_ARCH_GRANITE_SWA:
        case LLM_ARCH_CHAMELEON:
        case LLM_ARCH_BAILINGMOE:
        case LLM_ARCH_NEO_BERT:
        case LLM_ARCH_SMOLLM3:
        case LLM_ARCH_ARCEE:
        case LLM_ARCH_ERNIE4_5:
        case LLM_ARCH_ERNIE4_5_MOE:
        case LLM_ARCH_MISTRAL3:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_MISTRAL4:
        case LLM_ARCH_LLAMA_EMBED:
        case LLM_ARCH_MAINCODER:
        case LLM_ARCH_GLM_DSA:
        case LLM_ARCH_DOTS3NOTE:
        case LLM_ARCH_NANBEIGE:
        case LLM_ARCH_POCKETTTS:
        case LLM_ARCH_HY_V4:
            return LLAMA_ROPE_TYPE_NORM;

        case LLM_ARCH_BAILINGMOE3:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;

        case LLM_ARCH_MUSE_GLIMMER:
            return model->hparams.muse_glimmer_rope_neox ? LLAMA_ROPE_TYPE_NEOX : LLAMA_ROPE_TYPE_NORM;

        // the pairs of head values are offset by n_rot/2
        case LLM_ARCH_FALCON:
        case LLM_ARCH_FALCON_H1:
        case LLM_ARCH_GROK:
        case LLM_ARCH_DBRX:
        case LLM_ARCH_BERT:
        case LLM_ARCH_JINA_BERT_V3:
        case LLM_ARCH_MODERN_BERT:
        case LLM_ARCH_NOMIC_BERT:
        case LLM_ARCH_NOMIC_BERT_MOE:
        case LLM_ARCH_EUROBERT:
        case LLM_ARCH_STABLELM:
        case LLM_ARCH_BITNET:
        case LLM_ARCH_QWEN:
        case LLM_ARCH_QWEN2:
        case LLM_ARCH_DREAM:
        case LLM_ARCH_QWEN2MOE:
        case LLM_ARCH_QWEN3:
        case LLM_ARCH_QWEN3MOE:
        case LLM_ARCH_LLADA_MOE:
        case LLM_ARCH_RND1:
        case LLM_ARCH_OLMO2:
        case LLM_ARCH_OLMOE:
        case LLM_ARCH_PHI2:
        case LLM_ARCH_PHI3:
        case LLM_ARCH_PHIMOE:
        case LLM_ARCH_PLAMO:
        case LLM_ARCH_PLAMO2:
        case LLM_ARCH_PLAMO3:
        case LLM_ARCH_GEMMA:
        case LLM_ARCH_GEMMA2:
        case LLM_ARCH_GEMMA3:
        case LLM_ARCH_GEMMA3N:
        case LLM_ARCH_GEMMA4:
        case LLM_ARCH_GEMMA4_ASSISTANT:
        case LLM_ARCH_GEMMA_EMBEDDING:
        case LLM_ARCH_GEMMA_EMBEDDING2:
        case LLM_ARCH_STARCODER2:
        case LLM_ARCH_OPENELM:
        case LLM_ARCH_GPTNEOX:
        case LLM_ARCH_CODESHELL:
        case LLM_ARCH_ORION:
        case LLM_ARCH_NEMOTRON:
        case LLM_ARCH_EXAONE:
        case LLM_ARCH_EXAONE4:
        case LLM_ARCH_EXAONE_MOE:
        case LLM_ARCH_MINICPM3:
        case LLM_ARCH_BAILINGMOE2:
        case LLM_ARCH_DOTS1:
        case LLM_ARCH_HUNYUAN_MOE:
        case LLM_ARCH_JAIS2:
        case LLM_ARCH_OPENAI_MOE:
        case LLM_ARCH_HUNYUAN_DENSE:
        case LLM_ARCH_HY_V3:
        case LLM_ARCH_LFM2:
        case LLM_ARCH_LFM2MOE:
        case LLM_ARCH_SMALLTHINKER:
        case LLM_ARCH_SEED_OSS:
        case LLM_ARCH_GROVEMOE:
        case LLM_ARCH_APERTUS:
        case LLM_ARCH_MINIMAX_01:
        case LLM_ARCH_MINIMAX_M2:
        case LLM_ARCH_MINIMAX_M3:
        case LLM_ARCH_COGVLM:
        case LLM_ARCH_PANGU_EMBED:
        case LLM_ARCH_AFMOE:
        case LLM_ARCH_LAGUNA:
        case LLM_ARCH_QWEN3NEXT:
        case LLM_ARCH_MIMO2:
        case LLM_ARCH_STEP35:
        case LLM_ARCH_DFLASH_DRAFT:
        case LLM_ARCH_GEMMA4_DFLASH_DRAFT:
        case LLM_ARCH_TALKIE:
        case LLM_ARCH_K2_HORIZON:
        case LLM_ARCH_MELLUM:
        case LLM_ARCH_MAPLE:
        case LLM_ARCH_SPARK2_5:
        case LLM_ARCH_HRM_TEXT:
            return LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_DFLASH:
            // drafts for M-RoPE targets carry rope sections and follow the target's temporal dim
            if (const auto & s = model->hparams.rope_sections; s[0] || s[1] || s[2] || s[3]) {
                return LLAMA_ROPE_TYPE_MROPE;
            }
            // DSV4 DSpark drafters use DeepSeek-V4's normal RoPE; legacy DFlash backbones are NeoX
            return model->hparams.dsv4_hc_mult > 0 ? LLAMA_ROPE_TYPE_NORM : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_QWEN2VL:
        case LLM_ARCH_PADDLEOCR:
            return LLAMA_ROPE_TYPE_MROPE;
        case LLM_ARCH_QWEN3VL:
        case LLM_ARCH_QWEN3VLMOE:
        case LLM_ARCH_QWEN35:
        case LLM_ARCH_QWEN35MOE:
        case LLM_ARCH_CLEF:
        case LLM_ARCH_QWEN4EXP:
        case LLM_ARCH_QWEN3TTS:
            return LLAMA_ROPE_TYPE_IMROPE;

        case LLM_ARCH_GLM4:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NORM;
        case LLM_ARCH_GLM4_MOE:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        case LLM_ARCH_HUNYUAN_VL:
            return model->hparams.use_mrope() ? LLAMA_ROPE_TYPE_MROPE : LLAMA_ROPE_TYPE_NEOX;

        // all model arches should be listed explicitly here
        case LLM_ARCH_UNKNOWN:
            GGML_ABORT("unknown architecture");
    }

    return LLAMA_ROPE_TYPE_NONE;
}

float llama_model_rope_freq_scale_train(const llama_model * model) {
    return model->hparams.rope_freq_scale_train;
}

void llama_model_share_tensors(llama_model * dst, const llama_model * src) {
    // Only normalize tensors that this drafter actually shares with the target:
    // omitted tensors have not been attached yet, while borrowed tensors already
    // alias the target. A self-contained drafter can have a different embedding
    // width and must retain its own tensors.
    const bool share_embd = src->tok_embd != nullptr &&
        (dst->tok_embd == nullptr || dst->tok_embd == src->tok_embd);
    const bool share_tok_norm = share_embd && src->tok_norm != nullptr &&
        (dst->tok_norm == nullptr || dst->tok_norm == src->tok_norm);
    const bool share_out = src->output != nullptr &&
        (dst->output == nullptr || dst->output == src->output);
    if (!share_embd && !share_out) {
        return;
    }

    // A quantized head is a weight plus its auxiliary tensors. Apply the same
    // placement rules to every member, including when only an auxiliary needs
    // gathering. A self-contained drafter keeps its own head and auxiliaries.
    struct attachment {
        ggml_tensor ** dst;
        ggml_tensor * src;
        bool share;
    };
    std::vector<attachment> attachments = {
        { &dst->tok_embd,    src->tok_embd,    share_embd     },
        { &dst->tok_norm,    src->tok_norm,    share_tok_norm },
        { &dst->output,      src->output,      share_out      },
        { &dst->output_s,    src->output_s,    share_out      },
        { &dst->output_in_s, src->output_in_s, share_out      },
    };

    // Folded weights must carry their transforms into the draft graph. Treat
    // rotations/signs like the other auxiliaries: even a host-resident weight
    // can have a transform on a device that the drafter cannot schedule.
    struct shared_transform {
        ggml_tensor ** weight;
        llama_hadamard_rotations * map;
        llama_hadamard_transform transform;
    };
    std::vector<shared_transform> transforms;
    for (const auto & a : attachments) {
        if (!a.share || !a.src) {
            continue;
        }
        for (const auto & maps : {
                std::make_pair(&src->hadamard_rotations, &dst->hadamard_rotations),
                std::make_pair(&src->hadamard_inverses,  &dst->hadamard_inverses) }) {
            const auto it = maps.first->find(a.src);
            if (it != maps.first->end()) {
                transforms.push_back({ a.dst, maps.second, it->second });
            }
        }
    }
    // Finish growing transforms before taking pointers into its elements.
    for (auto & t : transforms) {
        attachments.push_back({ &t.transform.rot,   t.transform.rot,   true });
        attachments.push_back({ &t.transform.signs, t.transform.signs, true });
    }
    const auto attach_transforms = [&]() {
        for (const auto & t : transforms) {
            // A copied weight has a new identity; the draft graph looks up that
            // pointer, not the source model's tensor pointer.
            t.map->insert_or_assign(*t.weight, t.transform);
        }
    };

    // a target tensor can be shared by pointer only if the drafter can schedule it: host
    // buffers and buffers on one of the drafter's own devices. Meta (tensor-sharded)
    // buffers and foreign devices (e.g. -sm layer target whose output.weight sits on the
    // last GPU while the drafter is pinned elsewhere) need a materialized copy.
    auto needs_copy = [dst](const ggml_tensor * t) {
        if (t == nullptr || t->buffer == nullptr) {
            return false;
        }
        if (ggml_backend_buffer_is_meta(t->buffer)) {
            if (!dst->devices.empty() && dst->devices[0].is_meta && dst->devices[0].dev != nullptr &&
                    ggml_backend_dev_supports_buft(dst->devices[0].dev, ggml_backend_buffer_get_type(t->buffer))) {
                return false;
            }
            return true;
        }
        if (ggml_backend_buffer_is_host(t->buffer)) {
            return false;
        }
        auto * buft = ggml_backend_buffer_get_type(t->buffer);
        auto * dev  = buft ? ggml_backend_buft_get_device(buft) : nullptr;
        if (dev == nullptr) {
            return false;
        }
        for (const auto & d : dst->devices) {
            if (d.dev == dev) {
                return false;
            }
        }
        return true;
    };
    bool copying = false;
    for (const auto & a : attachments) {
        copying |= a.share && needs_copy(a.src);
    }
    auto finish_dspark_shared = [&]() {
        if (share_out && dst->output != nullptr) {
            const int64_t n_vocab_src = (int64_t) src->vocab.n_tokens();
            if (n_vocab_src > 0 && n_vocab_src <= dst->output->ne[1]) {
                dst->dspark_real_vocab = n_vocab_src;
            }
        }
        // Build a target-lossless narrowed DFlash2 draft LM head for Qwen4-style BPE-ordered
        // vocabularies (default 32,768 base + 512 dynamic OOV supplement = 33,280 rows:
        // 0..32735 top BPE merges + 248044..248075 core special tokens + 512 dynamic OOV slots
        // initialized to 32736..33247) and optionally quantize DFlash2 draft-only weights to
        // row-scaled FP8 on GPU (target verification always uses full 248,320-row lm_head).
        const bool out_is_bf16 = dst->output != nullptr &&
            dst->output->type == GGML_TYPE_BF16 && dst->output_s == nullptr;
        const bool out_is_fp8  = dst->output != nullptr &&
            dst->output->type == GGML_TYPE_F8_E4M3 && dst->output_s != nullptr &&
            dst->output_s->type == GGML_TYPE_F32;
        const bool out_is_quant = dst->output != nullptr &&
            dst->output_s == nullptr && ggml_is_quantized(dst->output->type) &&
            ggml_is_contiguous(dst->output);
        if (share_out && dst->output != nullptr && dst->dflash2_selector_hidden != nullptr &&
                !dst->hparams.no_alloc) {
            using quant_fn_t = bool (*)(const void *, void *, void *, int64_t, int64_t);
            using quant_rows_fn_t = bool (*)(const void *, const int32_t *, void *, void *, int64_t, int64_t);
            using copy_fp8_scatter_fn_t = bool (*)(const void *, const void *, const int32_t *, const int32_t *, void *, void *, int64_t, int64_t);
            using copy_bytes_scatter_fn_t = bool (*)(const void *, const int32_t *, const int32_t *, void *, int64_t, int64_t);
            quant_fn_t quant_fn = nullptr;
            quant_rows_fn_t quant_rows_fn = nullptr;
            copy_fp8_scatter_fn_t copy_fp8_scatter_fn = nullptr;
            copy_bytes_scatter_fn_t copy_bytes_scatter_fn = nullptr;
            ggml_backend_dev_t gpu_proc_dev = nullptr;
            for (const auto & d : dst->devices) {
                if (d.dev && !d.is_meta) {
                    gpu_proc_dev = d.dev;
                    break;
                }
                if (d.dev && d.is_meta && ggml_backend_meta_dev_n_devs(d.dev) > 0) {
                    gpu_proc_dev = ggml_backend_meta_dev_simple_dev(d.dev, 0);
                    break;
                }
            }
            if (gpu_proc_dev) {
                if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(gpu_proc_dev)) {
                    quant_fn = (quant_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_quantize_bf16_to_fp8_row");
                    quant_rows_fn = (quant_rows_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_quantize_bf16_rows_to_fp8_row");
                    copy_fp8_scatter_fn = (copy_fp8_scatter_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_copy_fp8_rows_scatter");
                    copy_bytes_scatter_fn = (copy_bytes_scatter_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_copy_bytes_rows_scatter");
                }
            }
            const char * fp8_dft_env = std::getenv("GGML_DFLASH_FP8");
            const bool allow_dft_fp8 = (!fp8_dft_env || std::strcmp(fp8_dft_env, "0") != 0);

            const char * full_env = std::getenv("GGML_DFLASH_FULL_HEAD");
            const bool use_full = full_env && std::strcmp(full_env, "1") == 0;
            const bool out_on_gpu = dst->output->buffer && !ggml_backend_buffer_is_host(dst->output->buffer);
            const bool head_quant = out_is_quant && out_on_gpu && !dst->devices.empty() && copy_bytes_scatter_fn != nullptr;
            const bool can_narrow_head = dst->dflash2_draft_head == nullptr &&
                dst->output_in_s == nullptr && dst->hadamard_rotations.count(dst->output) == 0 &&
                dst->output->ne[1] == 248320 &&
                (out_is_bf16 || (out_is_fp8 && out_on_gpu && copy_fp8_scatter_fn) || head_quant);
            if (!use_full && can_narrow_head) {
                int64_t base_vocab_n = 32768;
                if (const char * v_env = std::getenv("GGML_DFLASH_DRAFT_VOCAB")) {
                    const int64_t v = std::atoll(v_env);
                    if (v >= 4096 && v < 247500 && (v % 256) == 0) {
                        base_vocab_n = v;
                    }
                }
                constexpr int64_t kSpecialBase  = 248044;
                constexpr int64_t kSpecialCount = 32;
                const char * supp_env = std::getenv("GGML_DFLASH_DRAFT_SUPP");
                int64_t supp_cap = 512;
                if (supp_env) {
                    const int64_t s = std::atoll(supp_env);
                    if (s == 0 || (s >= 64 && s <= 4096 && (s % 64) == 0)) {
                        supp_cap = s;
                    }
                }
                const int64_t n_embd = dst->output->ne[0];
                const bool head_fp8 = out_on_gpu && (n_embd % 64) == 0 && !dst->devices.empty() &&
                    ((out_is_bf16 && allow_dft_fp8 && quant_rows_fn) ||
                     (out_is_fp8 && copy_fp8_scatter_fn));
                if (!head_fp8 && !head_quant) {
                    supp_cap = 0; // dynamic GPU scatter requires FP8 or quantized head on GPU
                }

                const int64_t bpe_count     = base_vocab_n - kSpecialCount;
                const int64_t draft_vocab_n = base_vocab_n + supp_cap;

                ggml_backend_buffer_type_t head_buft = dst->devices.empty()
                    ? ggml_backend_cpu_buffer_type()
                    : ggml_backend_dev_buffer_type(dst->devices[0].dev);

                std::vector<int32_t> vocab_host((size_t) draft_vocab_n);
                for (int64_t i = 0; i < bpe_count; ++i) {
                    vocab_host[(size_t) i] = (int32_t) i;
                }
                for (int64_t i = 0; i < kSpecialCount; ++i) {
                    vocab_host[(size_t) (bpe_count + i)] = (int32_t) (kSpecialBase + i);
                }
                // Initialize supplement slots with the next distinct BPE tokens (zero duplicate IDs).
                for (int64_t i = 0; i < supp_cap; ++i) {
                    vocab_host[(size_t) (base_vocab_n + i)] = (int32_t) (bpe_count + i);
                }

                ggml_init_params dip = { 4 * ggml_tensor_overhead(), nullptr, true };
                ggml_context_ptr dctx_ptr { ggml_init(dip) };
                ggml_context * dctx = dctx_ptr.get();

                const ggml_type head_type = head_fp8 ? GGML_TYPE_F8_E4M3 : (head_quant ? dst->output->type : GGML_TYPE_BF16);
                ggml_tensor * draft_head = ggml_new_tensor_2d(
                        dctx, head_type, n_embd, draft_vocab_n);
                ggml_set_name(draft_head, "dflash2.draft_head");
                ggml_tensor * draft_head_s = head_fp8
                    ? ggml_new_tensor_1d(dctx, GGML_TYPE_F32, draft_vocab_n)
                    : nullptr;
                if (draft_head_s) {
                    ggml_set_name(draft_head_s, "dflash2.draft_head.scale");
                }

                // Keep dynamically-updated OOV vocab/scratch metadata in a separate non-WEIGHTS
                // buffer so ggml_backend_tensor_set() during llama_model_dflash2_draft_vocab_ingest()
                // does not bump ggml_cuda_weight_buffer_epoch() and invalidate cached CUDA graphs.
                ggml_init_params vip = { 4 * ggml_tensor_overhead(), nullptr, true };
                ggml_context_ptr vctx_ptr { ggml_init(vip) };
                ggml_context * vctx = vctx_ptr.get();

                ggml_tensor * draft_vocab = ggml_new_tensor_1d(vctx, GGML_TYPE_I32, draft_vocab_n);
                ggml_set_name(draft_vocab, "dflash2.draft_vocab");
                ggml_tensor * scratch_ids = supp_cap > 0
                    ? ggml_new_tensor_1d(vctx, GGML_TYPE_I32, 2 * supp_cap)
                    : nullptr;
                if (scratch_ids) {
                    ggml_set_name(scratch_ids, "dflash2.draft_supp_scratch");
                }

                ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors_from_buft(dctx, head_buft);
                ggml_backend_buffer_t vbuf = dbuf ? ggml_backend_alloc_ctx_tensors_from_buft(vctx, head_buft) : nullptr;
                if (dbuf && vbuf) {
                    const bool meta_head_path =
                        ggml_backend_buffer_is_meta(dbuf) || ggml_backend_buffer_is_meta(dst->output->buffer);
                    // When meta_ingest updates OOV supplement rows in draft_head via ggml_backend_tensor_set(),
                    // leaving dbuf as USAGE_ANY avoids bumping ggml_cuda_weight_buffer_epoch() and invalidating
                    // both target and draft cached CUDA step graphs on every OOV token!
                    if (!(meta_head_path && supp_cap > 0)) {
                        ggml_backend_buffer_set_usage(dbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                    }
                    ggml_backend_tensor_set(draft_vocab, vocab_host.data(), 0, vocab_host.size() * sizeof(int32_t));
                    bool ok = false;
                    if (meta_head_path) {
                        const size_t src_rb = dst->output->nb[1];
                        std::vector<uint8_t> raw_rows((size_t) draft_vocab_n * src_rb);
                        ggml_backend_tensor_get(dst->output, raw_rows.data(), 0, (size_t) bpe_count * src_rb);
                        ggml_backend_tensor_get(dst->output, raw_rows.data() + (size_t) bpe_count * src_rb,
                                (size_t) kSpecialBase * src_rb, (size_t) kSpecialCount * src_rb);
                        if (supp_cap > 0) {
                            ggml_backend_tensor_get(dst->output, raw_rows.data() + (size_t) base_vocab_n * src_rb,
                                    (size_t) bpe_count * src_rb, (size_t) supp_cap * src_rb);
                        }
                        if (head_fp8 && out_is_fp8) {
                            std::vector<float> raw_s((size_t) draft_vocab_n);
                            ggml_backend_tensor_get(dst->output_s, raw_s.data(), 0, (size_t) bpe_count * sizeof(float));
                            ggml_backend_tensor_get(dst->output_s, raw_s.data() + bpe_count,
                                    (size_t) kSpecialBase * sizeof(float), (size_t) kSpecialCount * sizeof(float));
                            if (supp_cap > 0) {
                                ggml_backend_tensor_get(dst->output_s, raw_s.data() + base_vocab_n,
                                        (size_t) bpe_count * sizeof(float), (size_t) supp_cap * sizeof(float));
                            }
                            ggml_backend_tensor_set(draft_head,   raw_rows.data(), 0, raw_rows.size());
                            ggml_backend_tensor_set(draft_head_s, raw_s.data(),    0, raw_s.size() * sizeof(float));
                            ok = true;
                        } else if (head_fp8 && out_is_bf16) {
                            const auto * bf16_tr = ggml_get_type_traits(GGML_TYPE_BF16);
                            const auto * fp8_tr  = ggml_get_type_traits(GGML_TYPE_F8_E4M3);
                            std::vector<uint8_t> q_rows((size_t) draft_vocab_n * (size_t) n_embd);
                            std::vector<float>   q_s((size_t) draft_vocab_n);
                            std::vector<float>   fbuf((size_t) n_embd);
                            for (int64_t r = 0; r < draft_vocab_n; ++r) {
                                bf16_tr->to_float(raw_rows.data() + (size_t) r * src_rb, fbuf.data(), n_embd);
                                float amax = 0.0f;
                                for (int64_t c = 0; c < n_embd; ++c) {
                                    amax = std::max(amax, std::fabs(fbuf[(size_t) c]));
                                }
                                const float sc = amax > 0.0f ? (amax / 448.0f) : 0.0f;
                                const float inv_s = sc > 0.0f ? (1.0f / sc) : 0.0f;
                                q_s[(size_t) r] = sc;
                                for (int64_t c = 0; c < n_embd; ++c) {
                                    fbuf[(size_t) c] *= inv_s;
                                }
                                fp8_tr->from_float_ref(fbuf.data(), q_rows.data() + (size_t) r * (size_t) n_embd, n_embd);
                            }
                            ggml_backend_tensor_set(draft_head,   q_rows.data(), 0, q_rows.size());
                            ggml_backend_tensor_set(draft_head_s, q_s.data(),    0, q_s.size() * sizeof(float));
                            ok = true;
                        } else if (head_quant || out_is_bf16) {
                            ggml_backend_tensor_set(draft_head, raw_rows.data(), 0, raw_rows.size());
                            ok = true;
                        }
                    } else if (head_fp8 && out_is_bf16) {
                        ok = quant_rows_fn(dst->output->data, vocab_host.data(),
                                draft_head->data, draft_head_s->data, draft_vocab_n, n_embd);
                    } else if (head_fp8 && out_is_fp8) {
                        ok = copy_fp8_scatter_fn(dst->output->data, dst->output_s->data,
                                (const int32_t *) draft_vocab->data, nullptr,
                                draft_head->data, draft_head_s->data, draft_vocab_n, n_embd);
                    } else if (head_quant) {
                        ok = copy_bytes_scatter_fn(dst->output->data,
                                (const int32_t *) draft_vocab->data, nullptr,
                                draft_head->data, draft_vocab_n, (int64_t) dst->output->nb[1]);
                    } else if (out_is_bf16) {
                        std::vector<ggml_backend_ptr> copy_backends;
                        std::vector<ggml_backend_t>   sched_backends;
                        std::vector<ggml_backend_buffer_type_t> sched_bufts;
                        for (const auto & d : dst->devices) {
                            if (d.dev && !d.is_meta) {
                                ggml_backend_t b = ggml_backend_dev_init(d.dev, nullptr);
                                if (b) {
                                    sched_backends.push_back(b);
                                    sched_bufts.push_back(ggml_backend_get_default_buffer_type(b));
                                    copy_backends.emplace_back(b);
                                }
                            }
                        }
                        {
                            ggml_backend_t b_cpu = ggml_backend_cpu_init();
                            sched_backends.push_back(b_cpu);
                            sched_bufts.push_back(ggml_backend_cpu_buffer_type());
                            copy_backends.emplace_back(b_cpu);
                        }
                        ggml_backend_sched_ptr sched {
                            ggml_backend_sched_new(sched_backends.data(), sched_bufts.data(), (int) sched_backends.size(), 64, false, true)
                        };
                        std::vector<uint8_t> gmem(ggml_tensor_overhead() * 32 + ggml_graph_overhead());
                        ggml_init_params gip = { gmem.size(), gmem.data(), true };
                        ggml_context_ptr gctx_ptr { ggml_init(gip) };
                        ggml_context * gctx = gctx_ptr.get();
                        ggml_cgraph * gf = ggml_new_graph(gctx);

                        const size_t row_bytes = dst->output->nb[1];
                        ggml_tensor * src_bpe  = ggml_view_2d(gctx, dst->output, n_embd, bpe_count, row_bytes, 0);
                        ggml_tensor * dst_bpe  = ggml_view_2d(gctx, draft_head,  n_embd, bpe_count, row_bytes, 0);
                        ggml_tensor * src_spec = ggml_view_2d(gctx, dst->output, n_embd, kSpecialCount, row_bytes, (size_t) kSpecialBase * row_bytes);
                        ggml_tensor * dst_spec = ggml_view_2d(gctx, draft_head,  n_embd, kSpecialCount, row_bytes, (size_t) bpe_count * row_bytes);
                        ggml_build_forward_expand(gf, ggml_cpy(gctx, src_bpe,  dst_bpe));
                        ggml_build_forward_expand(gf, ggml_cpy(gctx, src_spec, dst_spec));
                        if (ggml_backend_sched_alloc_graph(sched.get(), gf) &&
                                ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS) {
                            ggml_backend_sched_synchronize(sched.get());
                            ok = true;
                        }
                    }
                    if (ok) {
                        dst->dflash2_draft_head   = draft_head;
                        dst->dflash2_draft_head_s = draft_head_s;
                        dst->dflash2_draft_vocab  = draft_vocab;
                        if (supp_cap > 0) {
                            auto & sp = dst->dflash2_supp;
                            sp.src_output    = dst->output;
                            sp.src_output_s  = dst->output_s;
                            sp.scratch_ids   = scratch_ids;
                            sp.base_bpe_n    = bpe_count;
                            sp.special_base  = kSpecialBase;
                            sp.special_count = kSpecialCount;
                            sp.supp_offset   = base_vocab_n;
                            sp.supp_cap      = supp_cap;
                            sp.ring_pos      = 0;
                            sp.slot_tok.resize((size_t) supp_cap);
                            sp.tok_to_slot.clear();
                            sp.tok_to_slot.reserve((size_t) supp_cap * 2);
                            for (int64_t i = 0; i < supp_cap; ++i) {
                                const int32_t tid = (int32_t) (bpe_count + i);
                                sp.slot_tok[(size_t) i] = tid;
                                sp.tok_to_slot[tid] = (int32_t) i;
                            }
                        }
                        dst->adopt_buffer(std::move(dctx_ptr), ggml_backend_buffer_ptr(dbuf));
                        dst->adopt_buffer(std::move(vctx_ptr), ggml_backend_buffer_ptr(vbuf));
                        LLAMA_LOG_INFO("%s: DFlash2 narrowed draft head [%" PRId64 ", %" PRId64 "] %s (base=%" PRId64 "+supp=%" PRId64 ", %.1f MiB on %s; target uses full 248320)\n",
                                __func__, n_embd, draft_vocab_n, ggml_type_name(head_type),
                                base_vocab_n, supp_cap,
                                ggml_backend_buffer_get_size(dbuf) / (1024.0 * 1024.0),
                                ggml_backend_buft_name(head_buft));
                    } else {
                        ggml_backend_buffer_free(vbuf);
                        ggml_backend_buffer_free(dbuf);
                    }
                } else {
                    if (vbuf) {
                        ggml_backend_buffer_free(vbuf);
                    }
                    if (dbuf) {
                        ggml_backend_buffer_free(dbuf);
                    }
                }
            }

            // Quantize DFlash2 draft-only BF16 dense projections on GPU to row-scaled FP8 E4M3.
            // Target verification remains 100% lossless BF16.
            if (allow_dft_fp8 && quant_fn && !dst->devices.empty() && dst->devices[0].dev) {
                struct q_slot {
                    ggml_tensor ** w;
                    ggml_tensor ** s;
                    ggml_tensor *  w_in_s;
                };
                std::vector<q_slot> slots;
                auto add_slot = [&](ggml_tensor *& w, ggml_tensor *& s, ggml_tensor * in_s) {
                    if (w && !s && !in_s && w->type == GGML_TYPE_BF16 &&
                            ggml_is_contiguous(w) && w->ne[2] == 1 && w->ne[3] == 1 &&
                            w->ne[0] >= 128 && (w->ne[0] % 64) == 0 && w->ne[1] >= 16 &&
                            w->buffer && !ggml_backend_buffer_is_host(w->buffer) &&
                            dst->hadamard_rotations.count(w) == 0) {
                        slots.push_back({ &w, &s, in_s });
                    }
                };
                add_slot(dst->fc, dst->fc_s, dst->fc_in_s);
                add_slot(dst->dflash2_selector_hidden, dst->dflash2_selector_hidden_s, nullptr);
                for (auto & l : dst->layers) {
                    add_slot(l.dflash2_attn_conv_proj, l.dflash2_attn_conv_proj_s, nullptr);
                    add_slot(l.dflash2_ffn_conv_proj,  l.dflash2_ffn_conv_proj_s,  nullptr);
                    add_slot(l.wq, l.wq_s, l.wq_in_s);
                    add_slot(l.wk, l.wk_s, l.wk_in_s);
                    add_slot(l.wv, l.wv_s, l.wv_in_s);
                    add_slot(l.wo, l.wo_s, l.wo_in_s);
                    add_slot(l.ffn_gate, l.ffn_gate_s, l.ffn_gate_in_s);
                    add_slot(l.ffn_up,   l.ffn_up_s,   l.ffn_up_in_s);
                    add_slot(l.ffn_down, l.ffn_down_s, l.ffn_down_in_s);
                }
                if (!slots.empty()) {
                    ggml_backend_buffer_type_t q_buft = ggml_backend_dev_buffer_type(dst->devices[0].dev);
                    ggml_init_params qip = { (2 * slots.size() + 4) * ggml_tensor_overhead(), nullptr, true };
                    ggml_context_ptr qctx_ptr { ggml_init(qip) };
                    ggml_context * qctx = qctx_ptr.get();
                    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> qpairs;
                    qpairs.reserve(slots.size());
                    for (const auto & sl : slots) {
                        ggml_tensor * src_w = *sl.w;
                        ggml_tensor * qw = ggml_new_tensor_2d(qctx, GGML_TYPE_F8_E4M3, src_w->ne[0], src_w->ne[1]);
                        // Keep canonical weight/scale tensor names so meta split rules shard
                        // qw and qs identically to src_w under SPLIT_MODE_TENSOR.
                        ggml_set_name(qw, src_w->name);
                        std::string sname(src_w->name);
                        const std::string w_suf = ".weight";
                        if (sname.size() >= w_suf.size() &&
                                sname.compare(sname.size() - w_suf.size(), w_suf.size(), w_suf) == 0) {
                            sname.replace(sname.size() - w_suf.size(), w_suf.size(), ".scale");
                        } else {
                            sname += ".scale";
                        }
                        ggml_tensor * qs = ggml_new_tensor_1d(qctx, GGML_TYPE_F32, src_w->ne[1]);
                        ggml_set_name(qs, sname.c_str());
                        qpairs.emplace_back(qw, qs);
                    }
                    ggml_backend_buffer_t qbuf = ggml_backend_alloc_ctx_tensors_from_buft(qctx, q_buft);
                    if (qbuf) {
                        ggml_backend_buffer_set_usage(qbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                        bool all_ok = true;
                        if (ggml_backend_buffer_is_meta(qbuf)) {
                            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(qbuf);
                            for (size_t si = 0; si < slots.size() && all_ok; ++si) {
                                const ggml_tensor * src_w = *slots[si].w;
                                if (!ggml_backend_buffer_is_meta(src_w->buffer) ||
                                        ggml_backend_meta_buffer_n_bufs(src_w->buffer) != n_bufs) {
                                    all_ok = false;
                                    break;
                                }
                                for (size_t j = 0; j < n_bufs; ++j) {
                                    const ggml_tensor * st_src = ggml_backend_meta_buffer_simple_tensor(src_w, j);
                                    ggml_tensor * st_qw = ggml_backend_meta_buffer_simple_tensor(qpairs[si].first, j);
                                    ggml_tensor * st_qs = ggml_backend_meta_buffer_simple_tensor(qpairs[si].second, j);
                                    if (!st_src || !st_qw || !st_qs || st_src->ne[0] != st_qw->ne[0] ||
                                            st_src->ne[1] != st_qw->ne[1] || st_qs->ne[0] != st_qw->ne[1]) {
                                        all_ok = false;
                                        break;
                                    }
                                    if (st_src->ne[0] == 0 || st_src->ne[1] == 0) {
                                        continue;
                                    }
                                    if (!quant_fn(st_src->data, st_qw->data, st_qs->data,
                                            st_src->ne[1], st_src->ne[0])) {
                                        all_ok = false;
                                        break;
                                    }
                                }
                            }
                        } else {
                            for (size_t si = 0; si < slots.size(); ++si) {
                                const ggml_tensor * src_w = *slots[si].w;
                                if (!quant_fn(src_w->data, qpairs[si].first->data, qpairs[si].second->data,
                                        src_w->ne[1], src_w->ne[0])) {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if (all_ok) {
                            for (size_t si = 0; si < slots.size(); ++si) {
                                *slots[si].w = qpairs[si].first;
                                *slots[si].s = qpairs[si].second;
                            }
                            dst->adopt_buffer(std::move(qctx_ptr), ggml_backend_buffer_ptr(qbuf));
                            LLAMA_LOG_INFO("%s: quantized %zu DFlash2 draft projections to row-scaled FP8 (%.1f MiB on %s)\n",
                                    __func__, slots.size(),
                                    ggml_backend_buffer_get_size(qbuf) / (1024.0 * 1024.0),
                                    ggml_backend_buft_name(q_buft));
                        } else {
                            ggml_backend_buffer_free(qbuf);
                        }
                    }
                }
            }
        }
        // Pre-fold lm_head[:n_vocab_real] @ hidden_out (+ bias) once on the drafter's
        // device so each recurrent Markov step does a [rank, n_vocab_real] GEMV instead
        // of [n_embd, n_vocab_real] (9x faster for Inkling-2-Mini: rank=256 vs n_embd=2304).
        if (!share_out || dst->output == nullptr || dst->dspark_hidden_out == nullptr ||
                dst->dspark_fold_w != nullptr || dst->hparams.no_alloc ||
                dst->output_s != nullptr || dst->output_in_s != nullptr ||
                dst->hadamard_rotations.count(dst->output) > 0) {
            return;
        }
        const int64_t n_embd = dst->output->ne[0];
        const int64_t n_vocab_real = dst->dspark_real_vocab > 0 ? dst->dspark_real_vocab : dst->output->ne[1];
        const int64_t rank = dst->dspark_hidden_out->ne[0];
        if (dst->dspark_hidden_out->ne[1] != n_embd || rank <= 0 || n_vocab_real <= 0) {
            return;
        }

        ggml_backend_buffer_type_t fold_buft = dst->devices.empty()
            ? ggml_backend_cpu_buffer_type()
            : ggml_backend_dev_buffer_type(dst->devices[0].dev);

        ggml_init_params fip = { 4 * ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr fctx_ptr { ggml_init(fip) };
        ggml_context * fctx = fctx_ptr.get();

        ggml_tensor * fold_w = ggml_new_tensor_2d(fctx, GGML_TYPE_BF16, rank, n_vocab_real);
        ggml_set_name(fold_w, "dspark.fold_w");
        ggml_tensor * fold_b = nullptr;
        if (dst->dspark_hidden_out_b != nullptr) {
            fold_b = ggml_new_tensor_1d(fctx, GGML_TYPE_F32, n_vocab_real);
            ggml_set_name(fold_b, "dspark.fold_b");
        }
        ggml_backend_buffer_t fbuf = ggml_backend_alloc_ctx_tensors_from_buft(fctx, fold_buft);
        if (!fbuf) {
            LLAMA_LOG_WARN("%s: failed to allocate folded DSpark Markov projection (%.1f MiB); falling back to unfolded\n",
                    __func__, (rank * n_vocab_real * 2 + n_vocab_real * 4) / (1024.0 * 1024.0));
            return;
        }

        // Build and execute a 2-node compute graph on the drafter's backend (+ CPU fallback)
        std::vector<ggml_backend_ptr> fold_backends;
        std::vector<ggml_backend_t>   sched_backends;
        std::vector<ggml_backend_buffer_type_t> sched_bufts;
        for (const auto & d : dst->devices) {
            if (d.dev && !d.is_meta) {
                ggml_backend_t b = ggml_backend_dev_init(d.dev, nullptr);
                if (b) {
                    sched_backends.push_back(b);
                    sched_bufts.push_back(ggml_backend_get_default_buffer_type(b));
                    fold_backends.emplace_back(b);
                }
            }
        }
        {
            ggml_backend_t b_cpu = ggml_backend_cpu_init();
            sched_backends.push_back(b_cpu);
            sched_bufts.push_back(ggml_backend_cpu_buffer_type());
            fold_backends.emplace_back(b_cpu);
        }

        ggml_backend_sched_ptr sched {
            ggml_backend_sched_new(sched_backends.data(), sched_bufts.data(), (int) sched_backends.size(), 128, false, true)
        };
        std::vector<uint8_t> gmem(ggml_tensor_overhead() * 64 + ggml_graph_overhead());
        ggml_init_params gip = { gmem.size(), gmem.data(), true };
        ggml_context_ptr gctx_ptr { ggml_init(gip) };
        ggml_context * gctx = gctx_ptr.get();
        ggml_cgraph * gf = ggml_new_graph(gctx);

        ggml_tensor * out_slice = n_vocab_real < dst->output->ne[1]
            ? ggml_view_2d(gctx, dst->output, n_embd, n_vocab_real, dst->output->nb[1], 0)
            : dst->output;
        ggml_tensor * h_f32 = ggml_cast(gctx, dst->dspark_hidden_out, GGML_TYPE_F32);
        ggml_tensor * h_t   = ggml_cont(gctx, ggml_transpose(gctx, h_f32)); // [n_embd, rank]
        ggml_tensor * w_vr  = ggml_mul_mat(gctx, out_slice, h_t);            // [n_vocab_real, rank]
        if (dst->output_s != nullptr) {
            w_vr = ggml_mul(gctx, w_vr, dst->output_s);
        }
        ggml_tensor * w_rv = ggml_cont(gctx, ggml_transpose(gctx, w_vr));    // [rank, n_vocab_real]
        ggml_build_forward_expand(gf, ggml_cpy(gctx, w_rv, fold_w));

        if (fold_b != nullptr) {
            ggml_tensor * b_f32 = ggml_cast(gctx, dst->dspark_hidden_out_b, GGML_TYPE_F32);
            ggml_tensor * b_v   = ggml_mul_mat(gctx, out_slice, ggml_reshape_2d(gctx, b_f32, n_embd, 1));
            if (dst->output_s != nullptr) {
                b_v = ggml_mul(gctx, b_v, dst->output_s);
            }
            ggml_build_forward_expand(gf, ggml_cpy(gctx, ggml_reshape_1d(gctx, b_v, n_vocab_real), fold_b));
        }

        if (ggml_backend_sched_alloc_graph(sched.get(), gf) &&
                ggml_backend_sched_graph_compute(sched.get(), gf) == GGML_STATUS_SUCCESS) {
            ggml_backend_sched_synchronize(sched.get());
            dst->dspark_fold_w = fold_w;
            dst->dspark_fold_b = fold_b;
            dst->adopt_buffer(std::move(fctx_ptr), ggml_backend_buffer_ptr(fbuf));
            LLAMA_LOG_INFO("%s: folded DSpark Markov projection [%" PRId64 ", %" PRId64 "] BF16 (%.1f MiB on %s)\n",
                    __func__, rank, n_vocab_real,
                    ggml_backend_buffer_get_size(fbuf) / (1024.0 * 1024.0),
                    ggml_backend_buft_name(fold_buft));
        } else {
            LLAMA_LOG_WARN("%s: failed to compute folded DSpark Markov projection; falling back to unfolded\n", __func__);
            ggml_backend_buffer_free(fbuf);
        }
    };

    if (!copying) {
        for (const auto & a : attachments) {
            if (a.share) {
                *a.dst = a.src;
            }
        }
        attach_transforms();
        finish_dspark_shared();
        return;
    }

    // materialize contiguous copies on the drafter's own device instead of sharing pointers
    // (for meta buffers, get_tensor reassembles the canonical bytes across shards);
    // schedulable tensors are still shared as-is. A device-less drafter gathers to host.
    ggml_backend_buffer_type_t buft = dst->devices.empty()
        ? ggml_backend_cpu_buffer_type()
        : ggml_backend_dev_buffer_type(dst->devices[0].dev);

    ggml_init_params ip = { /*.mem_size =*/ attachments.size()*ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context_ptr ctx_ptr { ggml_init(ip) };
    ggml_context * ctx = ctx_ptr.get();

    // Deduplicate tied weights (and any shared auxiliaries) by tensor identity.
    std::map<const ggml_tensor *, ggml_tensor *> copies;
    for (const auto & a : attachments) {
        if (a.share && needs_copy(a.src) && copies.count(a.src) == 0) {
            ggml_tensor * out = ggml_new_tensor(ctx, a.src->type, ggml_n_dims(a.src), a.src->ne);
            ggml_set_name(out, a.src->name);
            copies.emplace(a.src, out);
        }
    }
    const size_t copy_bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);

    ggml_backend_buffer_t buf;
    if (dst->hparams.no_alloc) {
        // Fit probes need the real placement and byte accounting without allocating
        // or copying the weights. This is the same dummy-buffer contract used by
        // llama_model::load_tensors() under no_alloc.
        buf = ggml_backend_buft_alloc_buffer(buft, 0);
        for (const auto & copy : copies) {
            copy.second->buffer = buf;
        }
    } else {
        buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    }
    if (buf == nullptr) {
        GGML_ABORT("failed to allocate device-local shared tensor copies for the drafter "
                   "(the target's tensors are not schedulable on the drafter device)");
    }

    auto gather = [&](const ggml_tensor * s, ggml_tensor * d) {
        std::vector<uint8_t> host(ggml_nbytes(s));
        ggml_backend_tensor_get(s, host.data(), 0, host.size());
        ggml_backend_tensor_set(d, host.data(), 0, host.size());
    };
    if (!dst->hparams.no_alloc) {
        for (const auto & copy : copies) {
            gather(copy.first, copy.second);
        }
    }

    for (const auto & a : attachments) {
        if (a.share) {
            auto copy = copies.find(a.src);
            *a.dst = copy != copies.end() ? copy->second : a.src;
        }
    }
    attach_transforms();

    dst->adopt_buffer(std::move(ctx_ptr), ggml_backend_buffer_ptr(buf));

    finish_dspark_shared();

    LLAMA_LOG_INFO("%s: target tensors not drafter-schedulable — %s %zu shared tensors on %s (%.1f MiB)\n",
            __func__,
            dst->hparams.no_alloc ? "projected" : "gathered",
            copies.size(),
            ggml_backend_buft_name(buft),
            copy_bytes / 1024.0 / 1024.0);
}

int32_t llama_model_dflash_block_size(const llama_model * model) {
    return (int32_t) model->hparams.dflash_block_size;
}

int32_t llama_model_dflash_mask_token_id(const llama_model * model) {
    return (int32_t) model->hparams.dflash_mask_token_id;
}

int32_t llama_model_dflash_n_target_layers(const llama_model * model) {
    return (int32_t) model->hparams.dflash_n_target_layers;
}

int32_t llama_model_dflash_n_target_features(const llama_model * model) {
    return (int32_t) model->hparams.dflash_n_target_features;
}

int32_t llama_model_dflash_target_layer_ids(const llama_model * model, int32_t * layer_ids, int32_t capacity) {
    int32_t n = (int32_t) model->hparams.dflash_n_target_layers;
    if (n > capacity) n = capacity;
    for (int32_t i = 0; i < n; ++i) {
        layer_ids[i] = (int32_t) model->hparams.dflash_target_layer_ids[i];
    }
    return n;
}

bool llama_model_dspark_has_markov_head(const llama_model * model) {
    return model->dspark_markov_w1 != nullptr;
}

bool llama_model_dspark_has_dflare(const llama_model * model) {
    return model->dspark_fuse_weight != nullptr || model->dspark_markov_ctx_mix != nullptr;
}

bool llama_model_dspark_has_rnn_markov(const llama_model * model) {
    return model->dspark_rnn_proj_state != nullptr || model->dspark_joint_proj != nullptr;
}

extern "C" LLAMA_API bool llama_model_dflash2_has_selector(const llama_model * model) {
    return model->dflash2_selector_hidden != nullptr;
}

bool llama_model_dflash_dsv4_backbone(const llama_model * model) {
    return model->hparams.dsv4_hc_mult > 0;
}

int32_t llama_model_meta_val_str(const llama_model * model, const char * key, char * buf, size_t buf_size) {
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_meta_count(const llama_model * model) {
    return (int)model->gguf_kv.size();
}

const char * llama_model_meta_key_str(llama_model_meta_key key) {
    switch (key) {
        case LLAMA_MODEL_META_KEY_SAMPLING_SEQUENCE:        return "general.sampling.sequence";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_K:           return "general.sampling.top_k";
        case LLAMA_MODEL_META_KEY_SAMPLING_TOP_P:           return "general.sampling.top_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIN_P:           return "general.sampling.min_p";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_PROBABILITY: return "general.sampling.xtc_probability";
        case LLAMA_MODEL_META_KEY_SAMPLING_XTC_THRESHOLD:   return "general.sampling.xtc_threshold";
        case LLAMA_MODEL_META_KEY_SAMPLING_TEMP:            return "general.sampling.temp";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_LAST_N:  return "general.sampling.penalty_last_n";
        case LLAMA_MODEL_META_KEY_SAMPLING_PENALTY_REPEAT:  return "general.sampling.penalty_repeat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT:        return "general.sampling.mirostat";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_TAU:    return "general.sampling.mirostat_tau";
        case LLAMA_MODEL_META_KEY_SAMPLING_MIROSTAT_ETA:    return "general.sampling.mirostat_eta";
        default:                                            return nullptr;
    }
}

int32_t llama_model_meta_key_by_index(const llama_model * model, int i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->first.c_str());
}

int32_t llama_model_meta_val_str_by_index(const llama_model * model, int32_t i, char * buf, size_t buf_size) {
    if (i < 0 || i >= (int)model->gguf_kv.size()) {
        if (buf_size > 0) {
            buf[0] = '\0';
        }
        return -1;
    }
    auto it = model->gguf_kv.begin();
    std::advance(it, i);
    return snprintf(buf, buf_size, "%s", it->second.c_str());
}

int32_t llama_model_desc(const llama_model * model, char * buf, size_t buf_size) {
    return snprintf(buf, buf_size, "%s", model->desc().c_str());
}

llama_ftype llama_model_ftype(const llama_model * model) {
    return model->ftype();
}

uint64_t llama_model_size(const llama_model * model) {
    return model->size();
}

bool llama_model_semantic_family_digest(
        const llama_model * model,
        uint8_t digest[32]) {
    if (!model || !digest) {
        return false;
    }
    llama_sha256_writer writer;
    static constexpr char domain[] = "llama.model.semantic-family/v4";
    writer.string(domain, sizeof(domain) - 1);
    const auto & hp = model->hparams;
    // Appended MTP layers are a drafter head: the target context never
    // allocates or serializes them, so a checkpoint shipped with and without
    // its MTP head (stock vs. a fine-tune that stripped it) is one family.
    // Granite Switch router layers and all-NextN sidecars are trunk state and
    // stay bound.
    const bool     mtp_excluded   = hp.has_mtp() && hp.n_layer() > 0;
    const uint32_t n_layer_family = mtp_excluded ? hp.n_layer() : hp.n_layer_all;
    const auto write_f32 = [&](float value) {
        uint32_t bits = 0;
        static_assert(sizeof(bits) == sizeof(value));
        memcpy(&bits, &value, sizeof(bits));
        writer.u32(bits);
    };
    // `turbo_meansub_id` is intentionally absent: it is a build-local
    // registry ordinal derived solely from arch/layer/embedding geometry,
    // which is already bound below. The runtime identity separately binds
    // the build revision, so hashing the ordinal would add instability rather
    // than semantic-family authority.
    writer.u32(uint32_t(model->arch));
    writer.u32(hp.n_embd);
    writer.u32(hp.n_embd_inp());
    writer.u32(hp.n_embd_out());
    writer.u32(n_layer_family);
    writer.u32(mtp_excluded ? 0u : hp.n_layer_nextn);
    writer.u32(uint32_t(hp.n_layer_kv_from_start));
    writer.u32(uint32_t(hp.router_layer));
    writer.u32(hp.n_expert);
    writer.u32(hp.n_rel_attn_bkts);
    writer.u32(hp.n_embd_head_k_full);
    writer.u32(hp.n_embd_head_v_full);
    writer.u32(hp.n_embd_head_k_swa);
    writer.u32(hp.n_embd_head_v_swa);
    writer.u32(hp.n_embd_head_k_mla_impl);
    writer.u32(hp.n_embd_head_v_mla_impl);
    writer.u32(hp.posnet.n_embd);
    writer.u32(hp.posnet.n_layer);
    writer.u32(hp.convnext.n_embd);
    writer.u32(hp.convnext.n_layer);
    writer.u32(hp.use_par_res ? 1u : 0u);
    writer.u32(hp.swin_norm ? 1u : 0u);
    writer.u32(hp.norm_before_residual ? 1u : 0u);
    writer.u32(hp.norm_before_fc ? 1u : 0u);
    writer.u32(hp.n_layer_dense_lead);
    writer.u32(hp.n_lora_q);
    writer.u32(hp.n_lora_kv);
    writer.u32(hp.n_ff_shexp);
    writer.u32(hp.n_ff_chexp);
    writer.u32(hp.n_expert_shared);
    writer.u32(hp.n_norm_groups);
    writer.u32(hp.n_expert_groups);
    writer.u32(hp.n_group_used);
    writer.u32(hp.n_group_experts);
    writer.u32(hp.n_lora_kv_swa);
    writer.u32(hp.n_embd_head_k_mla_swa);
    writer.u32(hp.n_embd_head_v_mla_swa);
    write_f32(hp.expert_group_scale);
    write_f32(hp.expert_weights_scale);
    writer.u32(hp.expert_weights_norm ? 1u : 0u);
    writer.u32(hp.expert_gating_func);
    writer.u32(hp.moe_every_n_layers);
    writer.u32(hp.moe_latent_size);
    write_f32(hp.f_norm_eps);
    write_f32(hp.f_norm_rms_eps);
    write_f32(hp.f_norm_group_eps);
    write_f32(hp.f_attn_logit_softcapping);
    write_f32(hp.f_router_logit_softcapping);
    write_f32(hp.f_final_logit_softcapping);
    writer.u32(hp.rope_finetuned ? 1u : 0u);
    writer.u32(hp.n_rot_full);
    writer.u32(hp.n_rot_swa);
    writer.u32(uint32_t(hp.rope_type));
    writer.u32(uint32_t(hp.rope_scaling_type_train));
    write_f32(hp.rope_freq_base_train);
    write_f32(hp.rope_freq_base_train_swa);
    write_f32(hp.rope_freq_scale_train);
    write_f32(hp.rope_freq_scale_train_swa);
    write_f32(hp.rope_scaling_alpha);
    write_f32(hp.rope_attn_factor);
    // Context length and original YaRN context are runtime-resolved from an
    // explicit override or model fallback. They are bound by the slot runtime
    // identity so equal explicit overrides remain family-compatible across
    // models with different training-context metadata.
    write_f32(hp.rope_yarn_log_mul);
    write_f32(hp.yarn_ext_factor);
    write_f32(hp.yarn_attn_factor);
    write_f32(hp.yarn_beta_fast);
    write_f32(hp.yarn_beta_slow);
    for (const int section : hp.rope_sections) {
        writer.u32(uint32_t(section));
    }
    writer.u32(uint32_t(hp.swa_type));
    writer.u32(uint32_t(hp.non_causal_type));
    writer.u32(hp.n_swa);
    writer.u32(hp.n_embd_r());
    writer.u32(hp.n_embd_s());
    writer.u32(hp.n_shortconv_l_cache);
    writer.u32(hp.ssm_d_conv);
    writer.u32(hp.ssm_d_inner);
    writer.u32(hp.ssm_d_state);
    writer.u32(hp.ssm_dt_rank);
    writer.u32(hp.ssm_n_group);
    writer.u32(hp.ssm_dt_b_c_rms ? 1u : 0u);
    writer.u32(hp.n_embd_head_la);
    writer.u32(hp.n_embd_head_kda);
    writer.u32(hp.kda_safe_gate ? 1u : 0u);
    writer.u32(hp.n_expert_latent);
    writer.u32(hp.attn_res_block_size);
    write_f32(hp.kda_gate_lower_bound);
    write_f32(hp.situ_beta);
    write_f32(hp.situ_linear_beta);
    writer.u32(hp.rescale_every_n_layers);
    writer.u32(hp.time_mix_extra_dim);
    writer.u32(hp.time_decay_extra_dim);
    writer.u32(hp.wkv_head_size);
    writer.u32(hp.token_shift_count);
    writer.u32(hp.n_lora_decay);
    writer.u32(hp.n_lora_iclr);
    writer.u32(hp.n_lora_value_res_mix);
    writer.u32(hp.n_lora_gate);
    writer.u32(hp.dflash_conv_kernel_size);
    writer.u32(hp.dflash_conv_group_size);
    writer.u32(hp.dflash_selector_rank);
    writer.u32(hp.dflash_selector_top_k);
    writer.u32(hp.dflash2_conv_kernel_size);
    writer.u32(hp.dflash2_conv_group_size);
    writer.u32(hp.dflash2_selector_rank);
    writer.u32(hp.dflash2_selector_top_k);
    writer.u32(hp.dflash_block_size);
    writer.u32(hp.dflash_mask_token_id);
    writer.u32(hp.dflash_n_target_features);
    writer.u32(hp.dflash_n_target_layers);
    for (uint32_t i = 0;
            i < std::min<uint32_t>(hp.dflash_n_target_layers, 8); ++i) {
        writer.u32(hp.dflash_target_layer_ids[i]);
    }
    write_f32(hp.f_clamp_kqv);
    write_f32(hp.f_max_alibi_bias);
    write_f32(hp.f_logit_scale);
    write_f32(hp.f_residual_scale);
    write_f32(hp.f_embedding_scale);
    write_f32(hp.f_attention_scale);
    write_f32(hp.f_attn_out_scale);
    writer.u32(hp.attn_temp_length);
    write_f32(hp.f_attn_value_scale);
    writer.u32(hp.causal_attn ? 1u : 0u);
    writer.u32(hp.use_alibi ? 1u : 0u);
    writer.u32(hp.attn_soft_cap ? 1u : 0u);
    writer.u32(hp.use_kq_norm ? 1u : 0u);
    writer.u32(hp.n_cls_out);
    writer.u32(hp.n_embd_inp_enc());
    writer.u32(hp.n_moe_layer_step);
    writer.u32(hp.n_no_rope_layer_step);
    writer.u32(hp.n_attn_temp_floor_scale);
    write_f32(hp.f_attn_temp_scale);
    write_f32(hp.f_attn_temp_offset);
    writer.u32(hp.n_altup);
    writer.u32(hp.i_altup_act);
    writer.u32(hp.laurel_rank);
    writer.u32(hp.n_embd_altup);
    writer.u32(hp.dense_2_feat_in);
    writer.u32(hp.dense_2_feat_out);
    writer.u32(hp.dense_3_feat_in);
    writer.u32(hp.dense_3_feat_out);
    writer.u32(hp.indexer_n_head);
    writer.u32(hp.indexer_head_size);
    writer.u32(hp.indexer_top_k);
    writer.u32(hp.indexer_block_size);
    writer.u32(hp.indexer_local_blocks);
    // Pooling changes both cached rows and the attention history that produced
    // them. Extend only active pooled families; ordinary v4 identities retain
    // their exact byte stream (including inert/default pool settings).
    if (hp.indexer_kpool > 0) {
        static constexpr char pool_domain[] = "indexer-pool-semantics/v1";
        writer.string(pool_domain, sizeof(pool_domain) - 1);
        writer.u32(hp.indexer_kpool);
        writer.u32(hp.indexer_kpool_row);
        writer.u32(hp.indexer_kpool_by_order ? 1u : 0u);
        writer.u32(hp.indexer_kpool_select_tail ? 1u : 0u);
    }
    if (hp.n_value_expert > 0) {
        static constexpr char value_domain[] = "attention-value-experts/v1";
        writer.string(value_domain, sizeof(value_domain) - 1);
        writer.u32(hp.n_value_expert);
        writer.u32(hp.n_value_expert_used);
    }
    if (hp.n_layer_decision > 0) {
        static constexpr char decision_domain[] = "decision-head-layers/v1";
        writer.string(decision_domain, sizeof(decision_domain) - 1);
        writer.u32(hp.n_layer_decision);
    }
    // Before configurable classifier pooling, ModernBERT used MEAN and the
    // other classifier graphs used CLS. Preserve those existing identities.
    const auto legacy_classifier_pooling = model->arch == LLM_ARCH_MODERN_BERT ?
            LLAMA_POOLING_TYPE_MEAN : LLAMA_POOLING_TYPE_CLS;
    if (hp.pooling_type_cls != LLAMA_POOLING_TYPE_UNSPECIFIED &&
            hp.pooling_type_cls != legacy_classifier_pooling) {
        static constexpr char classifier_domain[] = "classifier-pooling/v1";
        writer.string(classifier_domain, sizeof(classifier_domain) - 1);
        writer.u32(uint32_t(hp.pooling_type_cls));
    }
    writer.u32(hp.dsv4_o_group_count);
    writer.u32(hp.dsv4_o_lora_rank);
    writer.u32(hp.dsv4_hc_mult);
    writer.u32(hp.dsv4_hc_sinkhorn_iters);
    writer.u32(hp.dsv4_hash_layer_count);
    write_f32(hp.dsv4_compress_rope_base);
    write_f32(hp.dsv4_hc_eps);
    write_f32(hp.hc_magnitude);
    writer.u32(hp.hc_low_rank);
    writer.u32(hp.ple_ngram_size);
    writer.u32(hp.ple_heads_per_ngram);
    writer.u32(hp.ple_conv_kernel);
    writer.u32(hp.ple_n_heads);
    writer.u32(hp.ple_head_dim);
    writer.u32(hp.ple_eos_token_id);
    writer.u32(hp.ple_image_token_id);
    for (uint32_t i = 0;
            i < std::min<uint32_t>(hp.ple_ngram_size, LLAMA_MAX_PLE_NGRAM); ++i) {
        writer.u64(hp.ple_layer_multipliers[i]);
    }
    for (uint32_t i = 0;
            i < std::min<uint32_t>(hp.ple_n_heads, LLAMA_MAX_PLE_HEADS); ++i) {
        writer.u32(hp.ple_head_offsets[i]);
        writer.u32(hp.ple_head_vocab_sizes[i]);
    }
    writer.u32(hp.n_deepstack_layers);
    writer.u32(hp.n_embd_per_layer);
    writer.u32(uint32_t(hp.dec_start_token_id));
    writer.u32(hp.dec_n_layer);
    writer.u32(uint32_t(hp.pooling_type));
    writer.u32(uint32_t(hp.llm_ffn_op));
    for (uint32_t il = 0; il < n_layer_family; ++il) {
        writer.u32(hp.is_recr(il) ? 1u : 0u);
        writer.u32(hp.is_swa(il) ? 1u : 0u);
        // The indexer role is defined only for target layers; router and
        // all-NextN layers beyond n_layer() must not be passed to the
        // target-only indexer accessor.
        writer.u32(il < hp.n_layer() && hp.is_indexer_full(il) ? 1u : 0u);
        writer.u32(hp.rope_pattern[il]);
        writer.u32(hp.n_head(il));
        writer.u32(hp.n_head_kv(il));
        writer.u32(hp.n_ff(il));
        writer.u32(hp.n_ff_exp(il));
        writer.u32(hp.n_expert_used(il));
        writer.u32(hp.n_embd_head_k(il));
        writer.u32(hp.n_embd_head_v(il));
        writer.u32(hp.n_embd_k_gqa(il));
        writer.u32(hp.n_embd_v_gqa(il));
        write_f32(hp.xielu_alpha_n[il]);
        write_f32(hp.xielu_alpha_p[il]);
        write_f32(hp.xielu_beta[il]);
        write_f32(hp.xielu_eps[il]);
        write_f32(hp.swiglu_clamp_exp[il]);
        write_f32(hp.swiglu_clamp_shexp[il]);
        writer.u32(hp.dsv4_compress_ratios[il]);
        writer.u32(uint32_t(hp.deepstack_mapping_arr[il]));
        writer.u32(hp.is_ple(il) ? 1u : 0u);
    }
    const auto & vocab = model->vocab;
    if (vocab.get_type() == LLAMA_VOCAB_TYPE_NONE) {
        return false;
    }
    writer.u32(uint32_t(vocab.get_type()));
    writer.u32(uint32_t(vocab.get_pre_type()));
    writer.u32(vocab.n_tokens());
    writer.u32(vocab.n_token_types());
    const auto tokenizer_model = vocab.get_tokenizer_model();
    const auto tokenizer_pre = vocab.get_tokenizer_pre();
    writer.string(tokenizer_model.data(), tokenizer_model.size());
    writer.string(tokenizer_pre.data(), tokenizer_pre.size());
    for (uint32_t id = 0; id < vocab.n_tokens(); ++id) {
        const auto & token = vocab.get_token_data(llama_token(id));
        writer.string(token.text.data(), token.text.size());
        uint32_t score_bits = 0;
        static_assert(sizeof(score_bits) == sizeof(token.score));
        memcpy(&score_bits, &token.score, sizeof(score_bits));
        writer.u32(score_bits);
        writer.u32(uint32_t(token.attr));
    }
    // The pad token id is absent: it never enters a sequence or its KV, and
    // fine-tune exports routinely reassign it.
    for (const llama_token token : {
            vocab.token_bos(), vocab.token_eos(), vocab.token_eot(),
            vocab.token_eom(), vocab.token_unk(), vocab.token_sep(),
            vocab.token_nl(), vocab.token_mask() }) {
        writer.u32(uint32_t(token));
    }
    writer.u32(vocab.get_add_space_prefix() ? 1u : 0u);
    writer.u32(vocab.get_add_bos() ? 1u : 0u);
    writer.u32(vocab.get_add_eos() ? 1u : 0u);
    writer.u32(vocab.get_ignore_merges() ? 1u : 0u);
    writer.u32(vocab.get_clean_spaces() ? 1u : 0u);
    writer.u32(vocab.get_remove_extra_whitespaces() ? 1u : 0u);
    writer.u32(vocab.get_escape_whitespaces() ? 1u : 0u);
    writer.u32(vocab.get_treat_whitespace_as_suffix() ? 1u : 0u);
    const auto & normalizer = vocab.get_normalizer_opts();
    writer.u32(normalizer.lowercase ? 1u : 0u);
    writer.u32(normalizer.strip_accents ? 1u : 0u);
    const auto & suppressed = vocab.get_suppress_tokens();
    writer.u64(suppressed.size());
    for (const llama_token token : suppressed) {
        writer.u32(uint32_t(token));
    }
    const auto merges = vocab.get_bpe_merges();
    writer.u64(merges.size());
    for (const auto & merge : merges) {
        writer.string(merge.data(), merge.size());
    }
    const auto charsmap = vocab.get_precompiled_charsmap();
    writer.string(charsmap.data(), charsmap.size());
    writer.u32(uint32_t(vocab.max_token_len()));
    const auto value = writer.finish();
    memcpy(digest, value.data(), value.size());
    return true;
}

const char * llama_model_chat_template(const llama_model * model, const char * name) {
    const auto key = name ? LLM_KV(model->arch, name)(LLM_KV_TOKENIZER_CHAT_TEMPLATE)
        : LLM_KV(model->arch)(LLM_KV_TOKENIZER_CHAT_TEMPLATE);
    const auto & it = model->gguf_kv.find(key);
    if (it == model->gguf_kv.end()) {
        // one-off fix for very popular models (so we are not flooded with issues)
        // do not extend this list unless absolutely necessary
        // Mistral-Small-2503 does not have built-in chat template
        llama_vocab_pre_type pre_type = model->vocab.get_pre_type();
        if (!name && pre_type == LLAMA_VOCAB_PRE_TYPE_TEKKEN && model->layers.size() == 40) {
            return "mistral-v7-tekken";
        }

        return nullptr;
    }

    return it->second.c_str();
}

uint64_t llama_model_n_params(const llama_model * model) {
    return model->n_elements();
}

bool llama_model_has_encoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5:
        case LLM_ARCH_T5ENCODER:
        case LLM_ARCH_EAGLE3:
        case LLM_ARCH_DFLASH:    return true;
        default:                 return false;
    }
}

bool llama_model_has_decoder(const llama_model * model) {
    switch (model->arch) {
        case LLM_ARCH_T5ENCODER: return false;
        default:                 return true;
    }
}

llama_token llama_model_decoder_start_token(const llama_model * model) {
    return model->hparams.dec_start_token_id;
}

void llama_model_dflash2_draft_vocab_ingest(
        struct llama_model * model,
        const llama_token  * tokens,
        int32_t              n_tokens) {
    if (!model || !tokens || n_tokens <= 0) {
        return;
    }
    auto & sp = model->dflash2_supp;
    const bool head_is_fp8 = model->dflash2_draft_head && model->dflash2_draft_head->type == GGML_TYPE_F8_E4M3;
    if (sp.supp_cap <= 0 || !sp.src_output || !sp.scratch_ids ||
            !model->dflash2_draft_head || (head_is_fp8 && !model->dflash2_draft_head_s) || !model->dflash2_draft_vocab) {
        return;
    }
    const int64_t n_vocab = sp.src_output->ne[1];
    // Lock-free fast filter: skip immediately if every token is already in the fixed base vocab.
    bool any_oov = false;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int64_t t = (int64_t) tokens[i];
        if (t >= sp.base_bpe_n && t < n_vocab &&
                !(t >= sp.special_base && t < sp.special_base + sp.special_count)) {
            any_oov = true;
            break;
        }
    }
    if (!any_oov) {
        return;
    }

    std::lock_guard<std::mutex> lock(sp.mtx);
    std::vector<int32_t> src_rows;
    std::vector<int32_t> dst_slots;
    // Scan in reverse if n_tokens > supp_cap so the most recent OOV tokens win,
    // or forward when small (deduped via tok_to_slot).
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int64_t t64 = (int64_t) tokens[i];
        if (t64 < sp.base_bpe_n || t64 >= n_vocab ||
                (t64 >= sp.special_base && t64 < sp.special_base + sp.special_count)) {
            continue;
        }
        const int32_t tid = (int32_t) t64;
        if (sp.tok_to_slot.find(tid) != sp.tok_to_slot.end()) {
            continue;
        }
        const int32_t slot = (int32_t) sp.ring_pos;
        sp.ring_pos = (sp.ring_pos + 1) % sp.supp_cap;
        const int32_t old_tid = sp.slot_tok[(size_t) slot];
        auto it_old = sp.tok_to_slot.find(old_tid);
        if (it_old != sp.tok_to_slot.end() && it_old->second == slot) {
            sp.tok_to_slot.erase(it_old);
        }
        sp.slot_tok[(size_t) slot] = tid;
        sp.tok_to_slot[tid] = slot;
        src_rows.push_back(tid);
        dst_slots.push_back((int32_t) (sp.supp_offset + slot));
    }
    if (src_rows.empty()) {
        return;
    }
    // If more than supp_cap unique OOV tokens arrived in one call, keep only the final supp_cap writes
    // (latest slot assignment wins).
    if ((int64_t) src_rows.size() > sp.supp_cap) {
        const size_t drop = src_rows.size() - (size_t) sp.supp_cap;
        src_rows.erase(src_rows.begin(), src_rows.begin() + drop);
        dst_slots.erase(dst_slots.begin(), dst_slots.begin() + drop);
    }
    const int64_t n_upd  = (int64_t) src_rows.size();
    const int64_t n_embd = sp.src_output->ne[0];

    // Upload the updated supplement vocab slice (2 KB) or single slot.
    ggml_backend_tensor_set(
            model->dflash2_draft_vocab,
            sp.slot_tok.data(),
            (size_t) sp.supp_offset * sizeof(int32_t),
            (size_t) sp.supp_cap * sizeof(int32_t));

    const bool meta_ingest =
        (model->dflash2_draft_head->buffer && ggml_backend_buffer_is_meta(model->dflash2_draft_head->buffer)) ||
        (sp.src_output->buffer && ggml_backend_buffer_is_meta(sp.src_output->buffer));
    if (meta_ingest) {
        const size_t src_rb = sp.src_output->nb[1];
        const size_t dst_rb = model->dflash2_draft_head->nb[1];
        std::vector<uint8_t> raw_row(src_rb);
        std::vector<float>   fbuf;
        std::vector<uint8_t> q_row;
        for (int64_t u = 0; u < n_upd; ++u) {
            const int64_t srow = (int64_t) src_rows[(size_t) u];
            const int64_t drow = (int64_t) dst_slots[(size_t) u];
            ggml_backend_tensor_get(sp.src_output, raw_row.data(), (size_t) srow * src_rb, src_rb);
            if (head_is_fp8 && sp.src_output->type == GGML_TYPE_F8_E4M3 && sp.src_output_s != nullptr) {
                float sc = 0.0f;
                ggml_backend_tensor_get(sp.src_output_s, &sc, (size_t) srow * sizeof(float), sizeof(float));
                ggml_backend_tensor_set(model->dflash2_draft_head,   raw_row.data(), (size_t) drow * dst_rb, dst_rb);
                ggml_backend_tensor_set(model->dflash2_draft_head_s, &sc,            (size_t) drow * sizeof(float), sizeof(float));
            } else if (head_is_fp8 && sp.src_output->type == GGML_TYPE_BF16) {
                fbuf.resize((size_t) n_embd);
                q_row.resize((size_t) n_embd);
                ggml_get_type_traits(GGML_TYPE_BF16)->to_float(raw_row.data(), fbuf.data(), n_embd);
                float amax = 0.0f;
                for (int64_t c = 0; c < n_embd; ++c) {
                    amax = std::max(amax, std::fabs(fbuf[(size_t) c]));
                }
                const float sc = amax > 0.0f ? (amax / 448.0f) : 0.0f;
                const float inv_s = sc > 0.0f ? (1.0f / sc) : 0.0f;
                for (int64_t c = 0; c < n_embd; ++c) {
                    fbuf[(size_t) c] *= inv_s;
                }
                ggml_get_type_traits(GGML_TYPE_F8_E4M3)->from_float_ref(fbuf.data(), q_row.data(), n_embd);
                ggml_backend_tensor_set(model->dflash2_draft_head,   q_row.data(), (size_t) drow * dst_rb, dst_rb);
                ggml_backend_tensor_set(model->dflash2_draft_head_s, &sc,          (size_t) drow * sizeof(float), sizeof(float));
            } else if (model->dflash2_draft_head->type == sp.src_output->type) {
                ggml_backend_tensor_set(model->dflash2_draft_head, raw_row.data(), (size_t) drow * dst_rb, dst_rb);
            }
        }
        return;
    }

    ggml_backend_tensor_set(
            sp.scratch_ids,
            src_rows.data(),
            0,
            (size_t) n_upd * sizeof(int32_t));
    ggml_backend_tensor_set(
            sp.scratch_ids,
            dst_slots.data(),
            (size_t) sp.supp_cap * sizeof(int32_t),
            (size_t) n_upd * sizeof(int32_t));

    if (!model->devices.empty() && model->devices[0].dev) {
        if (ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(model->devices[0].dev)) {
            const int32_t * d_src = (const int32_t *) sp.scratch_ids->data;
            const int32_t * d_dst = d_src + sp.supp_cap;
            if (sp.src_output->type == GGML_TYPE_BF16) {
                using q_scatter_t = bool (*)(const void *, const int32_t *, const int32_t *, void *, void *, int64_t, int64_t);
                auto fn = (q_scatter_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_quantize_bf16_rows_scatter_to_fp8_row");
                if (fn) {
                    fn(sp.src_output->data, d_src, d_dst,
                       model->dflash2_draft_head->data, model->dflash2_draft_head_s->data, n_upd, n_embd);
                }
            } else if (sp.src_output->type == GGML_TYPE_F8_E4M3 && sp.src_output_s != nullptr) {
                using c_scatter_t = bool (*)(const void *, const void *, const int32_t *, const int32_t *, void *, void *, int64_t, int64_t);
                auto fn = (c_scatter_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_copy_fp8_rows_scatter");
                if (fn) {
                    fn(sp.src_output->data, sp.src_output_s->data, d_src, d_dst,
                       model->dflash2_draft_head->data, model->dflash2_draft_head_s->data, n_upd, n_embd);
                }
            } else if (model->dflash2_draft_head->type == sp.src_output->type &&
                       ggml_is_quantized(sp.src_output->type)) {
                using cb_scatter_t = bool (*)(const void *, const int32_t *, const int32_t *, void *, int64_t, int64_t);
                auto fn = (cb_scatter_t) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_copy_bytes_rows_scatter");
                if (fn) {
                    fn(sp.src_output->data, d_src, d_dst,
                       model->dflash2_draft_head->data, n_upd, (int64_t) sp.src_output->nb[1]);
                }
            }
        }
    }
}

bool llama_model_is_recurrent(const llama_model * model) {
    return llm_arch_is_recurrent(model->arch);
}

bool llama_model_is_hybrid(const llama_model * model) {
    return llm_arch_is_hybrid(model->arch);
}

bool llama_model_supports_rs_rollback(const llama_model * model) {
    return llm_arch_supports_rs_rollback(model->arch);
}

bool llama_model_is_diffusion(const llama_model * model) {
    return llm_arch_is_diffusion(model->arch);
}

const std::vector<std::pair<std::string, ggml_tensor *>> & llama_internal_get_tensor_map(const llama_model * model) {
    return model->tensors_by_name;
}

ggml_tensor * llama_internal_get_shared_tensor(const llama_model * model, llm_tensor tensor) {
    GGML_ASSERT(model != nullptr);
    switch (tensor) {
        case LLM_TENSOR_TOKEN_EMBD:  return model->tok_embd;
        case LLM_TENSOR_OUTPUT:      return model->output;
        default:                     return nullptr;
    }
}

int32_t llama_model_n_expert(const struct llama_model * model) {
    return model->hparams.n_expert;
}

int32_t llama_model_n_expert_used(const struct llama_model * model) {
    return model->hparams.n_expert_used_max();
}

// block index of a "blk.<il>." tensor, -1 for other tensors
static int64_t llama_model_tensor_layer(const std::string & name) {
    if (name.compare(0, 4, "blk.") != 0) {
        return -1;
    }
    char * end = nullptr;
    const long parsed = strtol(name.c_str() + 4, &end, 10);
    return end != name.c_str() + 4 ? parsed : -1;
}

static bool llama_model_is_routed_expert_weight(
        const std::string & name, const ggml_tensor * tensor) {
    if (!tensor) {
        return false;
    }
    // mixed-precision expert banks store each precision group as <base>.g<i>.weight
    static const std::regex routed(R"(_(ch)?exps(\.g[0-9]+)?\.weight$)");
    return std::regex_search(name, routed) && name.find(".ffn_") != std::string::npos &&
        tensor->ne[3] == 1 && tensor->ne[0] > 0 && // single-expert groups are [K,N,1]
        tensor->ne[1] > 0 && tensor->ne[2] > 0 && tensor->nb[2] != 0;
}

size_t llama_model_get_moe_tensor_info(
        const llama_model * model,
        llama_moe_tensor_info * info,
        size_t capacity) {
    size_t count = 0;
    for (const auto & entry : model->tensors_by_name) {
        const std::string & name = entry.first;
        const ggml_tensor * tensor = entry.second;
        if (!llama_model_is_routed_expert_weight(name, tensor)) {
            continue;
        }

        const int64_t layer = llama_model_tensor_layer(name);
        if (info && count < capacity) {
            info[count] = {
                tensor->type,
                tensor->nb[2],
                tensor->ne[0],
                tensor->ne[1],
                tensor->ne[2],
                layer,
            };
        }
        count++;
    }
    return count;
}

llama_split_mode llama_model_split_mode(const llama_model * model) {
    return model->split_mode();
}

bool llama_model_has_host_moe_weights(const llama_model * model) {
    if (!model) {
        return false;
    }
    for (const auto & entry : model->tensors_by_name) {
        const std::string & name = entry.first;
        const ggml_tensor * tensor = entry.second;
        if (!llama_model_is_routed_expert_weight(name, tensor)) {
            continue;
        }
        const ggml_tensor * storage = tensor->view_src ? tensor->view_src : tensor;
        if (storage->buffer && ggml_backend_buffer_is_host(storage->buffer)) {
            return true;
        }
    }
    return false;
}

// token_embd, per_layer_token_embd, Engram tables: read by row lookup, never multiplied
static bool is_token_embd_table(const std::string & name) {
    return name.find("token_embd") != std::string::npos || name.find("engram_embd") != std::string::npos;
}

size_t llama_model_host_offload_weight_bytes(const llama_model * model) {
    // MTP blocks run only in the draft context, never in a target batch
    const int64_t il_draft = model->hparams.has_mtp() ? (int64_t) model->hparams.n_layer() : INT64_MAX;
    size_t bytes = 0;
    for (const auto & [name, tensor] : model->tensors_by_name) {
        if (llama_model_tensor_layer(name) >= il_draft) {
            continue;
        }
        // token embeddings are row lookups, which stay on the host
        if (tensor->view_src == nullptr && tensor->buffer && ggml_backend_buffer_is_host(tensor->buffer) &&
                !is_token_embd_table(name)) {
            bytes += ggml_nbytes(tensor);
        }
    }
    return bytes;
}

uint64_t llama_model_n_lookup_params(const llama_model * model) {
    uint64_t n = 0;
    for (const auto & [name, tensor] : model->tensors_by_name) {
        if (tensor->view_src == nullptr && is_token_embd_table(name)) {
            n += ggml_nelements(tensor);
        }
    }
    return n;
}

bool llama_model_has_offloadable_tok_embd(const llama_model * model) {
    if (!model || !model->tok_embd || !model->output) {
        return false;
    }
    const ggml_tensor * embd = model->tok_embd->view_src ? model->tok_embd->view_src : model->tok_embd;
    const ggml_tensor * out  = model->output->view_src   ? model->output->view_src   : model->output;
    if (embd == out || strcmp(embd->name, "token_embd.weight") != 0 || strcmp(out->name, embd->name) == 0) {
        return false;
    }
    if (!embd->buffer || ggml_backend_buffer_is_host(embd->buffer)) {
        return false;
    }
    if (ggml_type_is_exl3(embd->type)) {
        return false;
    }
    return true;
}

bool llama_model_largest_block_weight(
        const llama_model * model, ggml_type * type, int64_t * ne0, int64_t * ne1) {
    const ggml_tensor * best = nullptr;
    for (const auto & [name, tensor] : model->tensors_by_name) {
        if (name.compare(0, 4, "blk.") == 0 && ggml_n_dims(tensor) == 2 && !is_token_embd_table(name) &&
                (best == nullptr || ggml_nbytes(tensor) > ggml_nbytes(best))) {
            best = tensor;
        }
    }
    if (best == nullptr) {
        return false;
    }
    *type = best->type;
    *ne0  = best->ne[0];
    *ne1  = best->ne[1];
    return true;
}

bool llama_model_supports_split_tensor(const llama_model * model) {
    return llm_arch_supports_sm_tensor(model->arch);
}

int32_t llama_model_n_attn_ownable(const struct llama_model * model) {
    if (model->arch != LLM_ARCH_GLM5_NEXT) {
        return 0;
    }
    // a layer that reuses the previous layer's top-k selection would have to share its device, so require full indexers
    const llama_hparams & hparams = model->hparams;
    int32_t n = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; il++) {
        if (hparams.is_recr(il)) {
            continue;
        }
        if (il < hparams.n_layer() && !hparams.is_indexer_full(il)) {
            return 0;
        }
        n++;
    }
    return n;
}

int32_t llama_model_n_devices(const struct llama_model * model) {
    return (int32_t)model->devices.size();
}

size_t llama_model_resolved_tensor_split(
        const struct llama_model * model,
        float * weights,
        size_t capacity) {
    if (model == nullptr) {
        return 0;
    }
    const auto & resolved = model->resolved_tensor_split();
    const size_t n = std::min(capacity, resolved.size());
    if (weights != nullptr && n > 0) {
        std::copy_n(resolved.data(), n, weights);
    }
    return resolved.size();
}

ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i) {
    if (i < 0 || i >= (int)model->devices.size()) {
        return nullptr;
    }
    return model->devices[i].dev;
}

//
// llama_model_base
//

llama_model_base::llama_model_base(const struct llama_model_params & params) : llama_model(params), model(this), tn(model->arch),
    TENSOR_DUPLICATED     (llama_model_loader::TENSOR_DUPLICATED),
    TENSOR_NOT_REQUIRED   (llama_model_loader::TENSOR_NOT_REQUIRED),
    TENSOR_SKIP           (llama_model_loader::TENSOR_SKIP),
    TENSOR_SKIP_IF_VIRTUAL(llama_model_loader::TENSOR_SKIP_IF_VIRTUAL),
    TENSOR_ALLOW_RESHAPE  (llama_model_loader::TENSOR_ALLOW_RESHAPE),
    TENSOR_READ_LAZY      (llama_model_loader::TENSOR_READ_LAZY) {}

ggml_tensor * llama_model_base::create_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags) {
    GGML_ASSERT(ml != nullptr);
    return create_tensor(*ml, tn, ne, flags);
}

void llama_model_base::create_expert_bank(llm_tensor tid, int bid, int64_t k, int64_t n, int64_t experts, int flags,
        ggml_tensor * & weight, ggml_tensor * & scale, ggml_tensor * & input_scale) {
    const auto sizes = ml->tensor_source ? ml->tensor_source->expert_group_sizes(tn(tid, "weight", bid)) :
        std::vector<int64_t>{};
    if (sizes.empty()) {
        weight = create_tensor(tn(tid, "weight", bid), {k, n, experts}, flags);
        return;
    }
    if (params.split_mode == LLAMA_SPLIT_MODE_TENSOR || params.split_mode == LLAMA_SPLIT_MODE_ROW) {
        throw std::runtime_error("mixed-precision expert banks require layer split (or a single device)");
    }
    int64_t total = 0;
    for (auto size : sizes) {
        if (size <= 0 || size > experts - total) throw std::runtime_error("invalid mixed expert partition");
        total += size;
    }
    if (total != experts) throw std::runtime_error("incomplete mixed expert partition");
    std::vector<llama_expert_group> groups;
    for (size_t i = 0; i < sizes.size(); ++i) {
        const auto prefix = "g" + std::to_string(i) + ".";
        llama_expert_group group;
        group.weight = create_tensor(tn(tid, (prefix + "weight").c_str(), bid), {k, n, sizes[i]}, flags);
        group.scale = create_tensor(tn(tid, (prefix + "scale").c_str(), bid), {n, sizes[i]}, flags);
        group.input_scale = create_tensor(tn(tid, (prefix + "input_scale").c_str(), bid), {k, sizes[i]}, flags);
        group.ids = create_tensor(tn(tid, (prefix + "expert_map").c_str(), bid), {1, experts}, flags);
        groups.push_back(group);
    }
    if (flags & TENSOR_SKIP) return;
    weight = groups.front().weight;
    scale = groups.front().scale;
    input_scale = groups.front().input_scale;
    expert_banks.emplace(weight, std::move(groups));
}

void llama_model_base::create_tensor_gate_up_exps(llama_layer & layer, int bid, int64_t n_embd_, int64_t n_ff_, int64_t n_expert_, int flags) {
    if (flags & TENSOR_SKIP) {
        const int skip = flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL;
        create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid), {n_embd_, n_ff_ * 2, n_expert_}, skip);
        create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS,    "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      "weight", bid), {n_embd_, n_ff_,     n_expert_}, skip);
        return;
    }

    layer.ffn_gate_up_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_UP_EXPS, "weight", bid),
            {n_embd_, n_ff_ * 2, n_expert_}, TENSOR_NOT_REQUIRED);
    if (layer.ffn_gate_up_exps == nullptr) {
        layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
        layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", bid), {n_embd_, n_ff_, n_expert_}, flags);
    }
}

void llama_model_base::create_tensor_qkv(llama_layer & layer, int bid,
        int64_t n_embd_, int64_t n_embd_q_, int64_t n_embd_k_, int64_t n_embd_v_,
        int flags) {
    const int64_t n_embd_qkv = n_embd_q_ + n_embd_k_ + n_embd_v_;

    if (flags & TENSOR_SKIP) {
        const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;

        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias",   bid), {n_embd_qkv},          skip | TENSOR_SKIP_IF_VIRTUAL);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", bid), {n_embd_, n_embd_q_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", bid), {n_embd_, n_embd_k_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", bid), {n_embd_, n_embd_v_},  skip);
        create_tensor(tn(LLM_TENSOR_ATTN_Q,   "bias",   bid), {n_embd_q_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_K,   "bias",   bid), {n_embd_k_},           skip);
        create_tensor(tn(LLM_TENSOR_ATTN_V,   "bias",   bid), {n_embd_v_},           skip);
        return;
    }

    // GGUF and native tensor sources may expose fused QKV or three canonical
    // projections. Probe the fused form first and fall back to split Q/K/V.
    // synthetic (virtual) sources answer "present" for every optional name; there the split form is
    // authoritative, otherwise the fused projection would shadow wq/wk/wv and leave them null
    layer.wqkv = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "weight", bid), {n_embd_, n_embd_qkv}, TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
    if (layer.wqkv) {
        layer.wqkv_b = create_tensor(tn(LLM_TENSOR_ATTN_QKV, "bias", bid), {n_embd_qkv}, TENSOR_NOT_REQUIRED);
        // Fused weights may coexist with separate biases in legacy or custom checkpoints.
        if (!layer.wqkv_b) {
            layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
            layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
            layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
        }
    } else {
        layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q, "weight", bid), {n_embd_, n_embd_q_}, flags);
        layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K, "weight", bid), {n_embd_, n_embd_k_}, flags);
        layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V, "weight", bid), {n_embd_, n_embd_v_}, flags);
        layer.wq_b = create_tensor(tn(LLM_TENSOR_ATTN_Q, "bias", bid), {n_embd_q_}, TENSOR_NOT_REQUIRED);
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K, "bias", bid), {n_embd_k_}, TENSOR_NOT_REQUIRED);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V, "bias", bid), {n_embd_v_}, TENSOR_NOT_REQUIRED);
    }
}

void llama_model_base::load_swa_pattern(llama_model_loader & ml, uint32_t n_pattern, bool dense_first) {
    if (ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl, false)) {
        return;
    }

    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, n_pattern, false);
    hparams.set_swa_pattern(n_pattern, dense_first);
}

const int32_t * llama_model_target_layer_ids(const struct llama_model * model) {
    const auto & v = model->target_layer_ids;
    return v.empty() ? nullptr : v.data();
}

uint32_t llama_model_target_layer_ids_n(const struct llama_model * model) {
    return (uint32_t) model->target_layer_ids.size();
}

uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out) {
    if (model->vocab.n_tokens() == 0 || model->tok_embd == nullptr) {
        return 0;
    }

    const ggml_tensor * tensor = model->tok_embd;
    const size_t nelements = ggml_nelements(tensor);
    GGML_ASSERT(nelements <= UINT32_MAX); // for the return type

    if (out == nullptr) {
        return (uint32_t) nelements;
    }

    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, out, 0, nelements * sizeof(float));
        return (uint32_t) nelements;
    }

    std::vector<uint8_t> buf(ggml_nbytes(tensor));
    ggml_backend_tensor_get(tensor, buf.data(), 0, buf.size());

    const ggml_type_traits * traits = ggml_get_type_traits(tensor->type);
    if (tensor->type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row((const ggml_fp16_t *) buf.data(), out, nelements);
    } else if (tensor->type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row((const ggml_bf16_t *) buf.data(), out, nelements);
    } else if (ggml_is_quantized(tensor->type) && traits->to_float != nullptr) {
        traits->to_float(buf.data(), out, nelements);
    } else {
        GGML_ABORT("unsupported tensor type for dequantization: %s", ggml_type_name(tensor->type));
    }

    return (uint32_t) nelements;
}
