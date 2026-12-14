#include "common.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-arch.h"
#include "../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static constexpr uint32_t N_VOCAB  = 128;
static constexpr uint32_t N_EMBD   = 128;
static constexpr uint32_t N_HEAD   = 2;
static constexpr uint32_t N_FF     = 192;
static constexpr uint32_t N_LAYER  = 2;
static constexpr uint32_t D_STATE  = 64;
static constexpr uint32_t D_INNER  = 128;
static constexpr uint32_t D_CONV   = 4;
static constexpr uint32_t N_GROUP  = 2;
static constexpr uint32_t DT_RANK  = 2;

static void fill_tensor(ggml_tensor * t, std::mt19937 & gen) {
    const std::string name = t->name;
    std::normal_distribution<float> norm(0.0f, 0.1f);
    std::vector<float> vals(ggml_nelements(t));
    for (float & v : vals) {
        v = norm(gen);
        if (name.find("norm") != std::string::npos) {
            v = 1.0f + std::fabs(v);
        } else if (name.find("ssm_a") != std::string::npos) {
            v = -std::exp(std::fabs(v));
        } else if (name.find("ssm_dt") != std::string::npos) {
            v = 0.1f * v;
        }
    }
    ggml_backend_tensor_set(t, vals.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr make_model(bool qwen4exp) {
    const llm_arch arch = qwen4exp ? LLM_ARCH_QWEN4EXP : LLM_ARCH_QWEN35;
    const std::string arch_name = llama_arch_name(arch);

    gguf_context_ptr gguf(gguf_init_empty());
    if (!gguf) {
        throw std::runtime_error("failed to create gguf context");
    }

    auto kv = [&](llm_kv key, uint32_t v) {
        gguf_set_val_u32(gguf.get(), llama_arch_kv_name(arch, key).c_str(), v);
    };
    auto kv_f = [&](llm_kv key, float v) {
        gguf_set_val_f32(gguf.get(), llama_arch_kv_name(arch, key).c_str(), v);
    };
    auto kv_u32_arr = [&](llm_kv key, std::initializer_list<uint32_t> vals) {
        gguf_set_arr_data(gguf.get(), llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, vals.begin(), vals.size());
    };
    auto kv_u64_arr = [&](llm_kv key, std::initializer_list<uint64_t> vals) {
        gguf_set_arr_data(gguf.get(), llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, vals.begin(), vals.size());
    };

    gguf_set_val_str(gguf.get(), "general.architecture", arch_name.c_str());
    kv(LLM_KV_VOCAB_SIZE, N_VOCAB);
    kv(LLM_KV_CONTEXT_LENGTH, 256);
    kv(LLM_KV_EMBEDDING_LENGTH, N_EMBD);
    kv(LLM_KV_BLOCK_COUNT, N_LAYER);
    kv(LLM_KV_FEED_FORWARD_LENGTH, N_FF);
    kv(LLM_KV_ATTENTION_HEAD_COUNT, N_HEAD);
    kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, N_HEAD);
    kv(LLM_KV_ATTENTION_KEY_LENGTH, N_EMBD / N_HEAD);
    kv(LLM_KV_ATTENTION_VALUE_LENGTH, N_EMBD / N_HEAD);
    kv(LLM_KV_ROPE_DIMENSION_COUNT, N_EMBD / N_HEAD);
    kv_u32_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, {16, 16, 16, 16});
    kv_f(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, 1e-6f);
    kv(LLM_KV_FULL_ATTENTION_INTERVAL, 2);
    kv(LLM_KV_SSM_CONV_KERNEL, D_CONV);
    kv(LLM_KV_SSM_INNER_SIZE, D_INNER);
    kv(LLM_KV_SSM_STATE_SIZE, D_STATE);
    kv(LLM_KV_SSM_TIME_STEP_RANK, DT_RANK);
    kv(LLM_KV_SSM_GROUP_COUNT, N_GROUP);

    if (qwen4exp) {
        kv(LLM_KV_HYPER_CONNECTION_COUNT, 4);
        kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, 8);
        kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, 4);
        kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, 64);
        kv(LLM_KV_ATTENTION_INDEXER_TOP_K, 128);
        kv_u32_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, {4, 4});
        kv_u32_arr(LLM_KV_PLE_LAYERS, {0});
        kv(LLM_KV_PLE_NGRAM_SIZE, 3);
        kv(LLM_KV_PLE_HEADS_PER_NGRAM, 2);
        kv(LLM_KV_PLE_CONV_KERNEL, 4);
        kv(LLM_KV_PLE_EOS_TOKEN_ID, 0);
        kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, 32);
        kv_u64_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, {1, 3, 5});
        kv_u64_arr(LLM_KV_PLE_HEAD_OFFSETS, {0, 128, 256, 384});
        kv_u64_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, {128, 128, 128, 128});
    }

    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "test");
    std::vector<std::string> tokens(N_VOCAB);
    std::vector<const char *> token_ptrs(N_VOCAB);
    for (uint32_t i = 0; i < N_VOCAB; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
        token_ptrs[i] = tokens[i].c_str();
    }
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", token_ptrs.data(), N_VOCAB);

    auto add = [&](const char * name, std::initializer_list<int64_t> dims) {
        ggml_tensor t;
        memset(&t, 0, sizeof(t));
        t.type = GGML_TYPE_F32;
        int i = 0;
        for (int64_t d : dims) {
            t.ne[i++] = d;
        }
        snprintf(t.name, sizeof(t.name), "%s", name);
        gguf_add_tensor(gguf.get(), &t);
    };

    add("token_embd.weight", {N_EMBD, N_VOCAB});
    add("output.weight", {N_EMBD, N_VOCAB});
    if (qwen4exp) {
        add("output_hc_norm.weight", {N_EMBD, 4});
        add("output_hc_down.weight", {4 * N_EMBD, 8});
        add("output_hc_up.weight", {8, 4 * N_EMBD});
        add("per_layer_token_embd.weight", {32, 4 * N_VOCAB});
    } else {
        add("output_norm.weight", {N_EMBD});
    }

    for (uint32_t il = 0; il < N_LAYER; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        if (qwen4exp) {
            add((p + "hc_attn_norm.weight").c_str(), {N_EMBD, 4});
            add((p + "hc_attn_up.weight").c_str(), {8, 4 * N_EMBD});
            add((p + "hc_attn_down.weight").c_str(), {4 * N_EMBD, 8});
            add((p + "hc_attn_inject.weight").c_str(), {4 * N_EMBD, 4});
            add((p + "hc_ffn_norm.weight").c_str(), {N_EMBD, 4});
            add((p + "hc_ffn_up.weight").c_str(), {8, 4 * N_EMBD});
            add((p + "hc_ffn_down.weight").c_str(), {4 * N_EMBD, 8});
            add((p + "hc_ffn_inject.weight").c_str(), {4 * N_EMBD, 4});
        } else {
            add((p + "attn_norm.weight").c_str(), {N_EMBD});
            add((p + "post_attention_norm.weight").c_str(), {N_EMBD});
        }

        if (il == 0) {
            add((p + "attn_qkv.weight").c_str(), {N_EMBD, 3 * D_INNER});
            add((p + "attn_gate.weight").c_str(), {N_EMBD, D_INNER});
            add((p + "ssm_conv1d.weight").c_str(), {D_CONV, 3 * D_INNER});
            add((p + "ssm_dt.bias").c_str(), {DT_RANK});
            add((p + "ssm_a").c_str(), {DT_RANK});
            add((p + "ssm_beta.weight").c_str(), {N_EMBD, DT_RANK});
            add((p + "ssm_alpha.weight").c_str(), {N_EMBD, DT_RANK});
            add((p + "ssm_norm.weight").c_str(), {D_STATE});
            add((p + "ssm_out.weight").c_str(), {D_INNER, N_EMBD});
            if (qwen4exp) {
                add((p + "ple_key.weight").c_str(), {N_EMBD, 4 * N_EMBD});
                add((p + "ple_value.weight").c_str(), {N_EMBD, N_EMBD});
                add((p + "ple_norm_key.weight").c_str(), {N_EMBD, 4});
                add((p + "ple_norm_query.weight").c_str(), {N_EMBD, 4});
                add((p + "ple_norm_conv.weight").c_str(), {N_EMBD, 4});
                add((p + "ple_conv1d.weight").c_str(), {4, 1, 4 * N_EMBD});
            }
        } else {
            add((p + "attn_q.weight").c_str(), {N_EMBD, qwen4exp ? 2 * N_EMBD : N_EMBD});
            add((p + "attn_k.weight").c_str(), {N_EMBD, N_EMBD});
            add((p + "attn_v.weight").c_str(), {N_EMBD, N_EMBD});
            add((p + "attn_output.weight").c_str(), {N_EMBD, N_EMBD});
            add((p + "attn_q_norm.weight").c_str(), {N_EMBD / N_HEAD});
            add((p + "attn_k_norm.weight").c_str(), {N_EMBD / N_HEAD});
            if (qwen4exp) {
                add((p + "indexer.q_proj.weight").c_str(), {N_EMBD, 4 * 64});
                add((p + "indexer.k_proj.weight").c_str(), {N_EMBD, 64});
                add((p + "indexer.q_norm.weight").c_str(), {64});
                add((p + "indexer.k_norm.weight").c_str(), {64});
            }
        }
        add((p + "ffn_gate.weight").c_str(), {N_EMBD, N_FF});
        add((p + "ffn_down.weight").c_str(), {N_FF, N_EMBD});
        add((p + "ffn_up.weight").c_str(), {N_EMBD, N_FF});
    }

    llama_model_params mparams = llama_model_default_params();
    std::mt19937 gen(42);
    struct filler_ctx {
        std::mt19937 * gen;
    } ctx{&gen};

    llama_model * raw = llama_model_init_from_user(
            gguf.get(),
            [](ggml_tensor * t, void * ud) {
                auto * c = (filler_ctx *) ud;
                fill_tensor(t, *c->gen);
            },
            &ctx, mparams);
    if (!raw) {
        throw std::runtime_error("failed to init synthetic model");
    }
    return llama_model_ptr(raw);
}

static llama_context_ptr make_ctx(llama_model * model, uint32_t n_rs_seq, bool force_mtp_off) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx         = 256;
    cparams.n_batch       = 64;
    cparams.n_ubatch      = 64;
    cparams.n_seq_max     = 1;
    cparams.n_rs_seq      = n_rs_seq;
    cparams.force_mtp_off = force_mtp_off;
    cparams.n_threads     = 2;
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create context");
    }
    return ctx;
}

static void eval_tokens(llama_context * ctx, const std::vector<llama_token> & toks, llama_pos pos0, bool last_logits) {
    common_batch batch(ctx);
    for (size_t i = 0; i < toks.size(); ++i) {
        batch.add(toks[i], pos0 + (llama_pos) i, 0, last_logits && i + 1 == toks.size());
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        throw std::runtime_error("llama_process failed");
    }
}

static std::vector<uint8_t> save_state(llama_context * ctx, llama_seq_id seq_id) {
    const size_t size = llama_state_seq_get_size_ext(ctx, seq_id, 0);
    if (size == 0) {
        throw std::runtime_error("failed to get state size");
    }
    std::vector<uint8_t> buf(size);
    if (llama_state_seq_get_data_ext(ctx, buf.data(), size, seq_id, 0) != size) {
        throw std::runtime_error("failed to get state data");
    }
    return buf;
}

static void check_logits_close(const float * a, const float * b, const char * label) {
    float max_diff = 0.0f;
    for (uint32_t i = 0; i < N_VOCAB; ++i) {
        max_diff = std::max(max_diff, std::fabs(a[i] - b[i]));
    }
    if (!(max_diff < 1e-4f)) {
        fprintf(stderr, "%s: logits mismatch, max diff = %g\n", label, max_diff);
        exit(1);
    }
    printf("PASS: %s (max diff = %g)\n", label, max_diff);
}

static void run_tests(llama_model * model, const char * arch_label) {
    const std::vector<llama_token> base(20, 7);
    const std::vector<llama_token> tail = {11, 22, 33};
    const llama_token next_tok = 44;

    {
        auto ctx_mtp = make_ctx(model, 4, false);
        eval_tokens(ctx_mtp.get(), base, 0, false);
        eval_tokens(ctx_mtp.get(), tail, 20, false);
        const auto blob = save_state(ctx_mtp.get(), 0);

        auto ctx_ref = make_ctx(model, 0, false);
        eval_tokens(ctx_ref.get(), base, 0, false);
        eval_tokens(ctx_ref.get(), tail, 20, false);
        eval_tokens(ctx_ref.get(), {next_tok}, 23, true);
        const float * ref_logits = llama_get_logits_ith(ctx_ref.get(), -1);

        auto ctx_off = make_ctx(model, 0, false);
        const size_t n_off = llama_state_seq_set_data_ext(ctx_off.get(), blob.data(), blob.size(), 0, 0);
        if (n_off != 0 || llama_memory_seq_pos_max(llama_get_memory(ctx_off.get()), 0) != -1) {
            fprintf(stderr, "%s default-off: expected restore failure without force_mtp_off\n", arch_label);
            exit(1);
        }
        printf("PASS: %s default-off rejects rs_replay blob\n", arch_label);

        auto ctx_conv = make_ctx(model, 0, true);
        const size_t n_conv = llama_state_seq_set_data_ext(ctx_conv.get(), blob.data(), blob.size(), 0, 0);
        if (n_conv != blob.size()) {
            fprintf(stderr, "%s force-mtp-off: failed to load rs_replay blob\n", arch_label);
            exit(1);
        }
        const uint32_t rewind = llama_context_get_restore_rewind(ctx_conv.get());
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_conv.get()), 0);
        if (rewind != 3 || pos_max != 19) {
            fprintf(stderr, "%s force-mtp-off: expected rewind=3 pos_max=19, got rewind=%u pos_max=%d\n", arch_label, rewind, pos_max);
            exit(1);
        }
        eval_tokens(ctx_conv.get(), tail, 20, false);
        eval_tokens(ctx_conv.get(), {next_tok}, 23, true);
        check_logits_close(llama_get_logits_ith(ctx_conv.get(), -1), ref_logits, "pending-token rewind matches reference");
    }

    {
        auto ctx_mtp = make_ctx(model, 4, false);
        std::vector<llama_token> all = base;
        all.insert(all.end(), tail.begin(), tail.end());
        eval_tokens(ctx_mtp.get(), all, 0, false);
        const auto blob = save_state(ctx_mtp.get(), 0);

        auto ctx_ref = make_ctx(model, 0, false);
        eval_tokens(ctx_ref.get(), all, 0, false);
        eval_tokens(ctx_ref.get(), {next_tok}, 23, true);
        const float * ref_logits = llama_get_logits_ith(ctx_ref.get(), -1);

        auto ctx_conv = make_ctx(model, 0, true);
        if (llama_state_seq_set_data_ext(ctx_conv.get(), blob.data(), blob.size(), 0, 0) != blob.size()) {
            fprintf(stderr, "%s force-mtp-off: failed to load committed blob\n", arch_label);
            exit(1);
        }
        const uint32_t rewind = llama_context_get_restore_rewind(ctx_conv.get());
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_conv.get()), 0);
        if (rewind != 0 || pos_max != 22) {
            fprintf(stderr, "%s force-mtp-off: expected rewind=0 pos_max=22, got rewind=%u pos_max=%d\n", arch_label, rewind, pos_max);
            exit(1);
        }
        eval_tokens(ctx_conv.get(), {next_tok}, 23, true);
        check_logits_close(llama_get_logits_ith(ctx_conv.get(), -1), ref_logits, "committed state matches reference");
    }

    {
        auto ctx_mtp = make_ctx(model, 4, false);
        eval_tokens(ctx_mtp.get(), base, 0, false);
        eval_tokens(ctx_mtp.get(), {11, 22}, 20, false);
        const auto blob = save_state(ctx_mtp.get(), -1);

        auto ctx_ref = make_ctx(model, 0, false);
        eval_tokens(ctx_ref.get(), base, 0, false);
        eval_tokens(ctx_ref.get(), {11, 22}, 20, false);
        eval_tokens(ctx_ref.get(), {next_tok}, 22, true);
        const float * ref_logits = llama_get_logits_ith(ctx_ref.get(), -1);

        auto ctx_conv = make_ctx(model, 0, true);
        if (llama_state_seq_set_data_ext(ctx_conv.get(), blob.data(), blob.size(), -1, 0) != blob.size()) {
            fprintf(stderr, "%s force-mtp-off: failed whole-cache restore\n", arch_label);
            exit(1);
        }
        if (llama_context_get_restore_rewind(ctx_conv.get()) != 2 ||
                llama_memory_seq_pos_max(llama_get_memory(ctx_conv.get()), 0) != 19) {
            fprintf(stderr, "%s force-mtp-off: wrong whole-cache rewind\n", arch_label);
            exit(1);
        }
        eval_tokens(ctx_conv.get(), {11, 22}, 20, false);
        eval_tokens(ctx_conv.get(), {next_tok}, 22, true);
        check_logits_close(llama_get_logits_ith(ctx_conv.get(), -1), ref_logits, "whole-cache restore matches reference");
    }
}

int main() {
    llama_backend_init();
    {
        auto model = make_model(false);
        run_tests(model.get(), "qwen35");
    }
    {
        auto model = make_model(true);
        run_tests(model.get(), "qwen4exp");
    }
    llama_backend_free();
    return 0;
}
