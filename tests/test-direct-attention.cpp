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

static constexpr uint32_t N_VOCAB = 128;
static constexpr uint32_t N_EMBD  = 128;
static constexpr uint32_t N_HEAD  = 2;
static constexpr uint32_t N_FF    = 192;
static constexpr uint32_t D_STATE = 64;
static constexpr uint32_t D_INNER = 128;

static llama_model_ptr make_model() {
    const llm_arch arch = LLM_ARCH_QWEN4EXP;
    gguf_context_ptr gguf(gguf_init_empty());
    if (!gguf) {
        throw std::runtime_error("failed to create gguf context");
    }

    auto kv = [&](llm_kv key, uint32_t v) {
        gguf_set_val_u32(gguf.get(), llama_arch_kv_name(arch, key).c_str(), v);
    };
    auto kv_arr = [&](llm_kv key, std::initializer_list<uint32_t> vals) {
        gguf_set_arr_data(gguf.get(), llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT32, vals.begin(), vals.size());
    };
    auto kv_arr64 = [&](llm_kv key, std::initializer_list<uint64_t> vals) {
        gguf_set_arr_data(gguf.get(), llama_arch_kv_name(arch, key).c_str(), GGUF_TYPE_UINT64, vals.begin(), vals.size());
    };

    gguf_set_val_str(gguf.get(), "general.architecture", "qwen4exp");
    kv(LLM_KV_VOCAB_SIZE, N_VOCAB);
    kv(LLM_KV_CONTEXT_LENGTH, 256);
    kv(LLM_KV_EMBEDDING_LENGTH, N_EMBD);
    kv(LLM_KV_BLOCK_COUNT, 2);
    kv(LLM_KV_FEED_FORWARD_LENGTH, N_FF);
    kv(LLM_KV_ATTENTION_HEAD_COUNT, N_HEAD);
    kv(LLM_KV_ATTENTION_HEAD_COUNT_KV, N_HEAD);
    kv(LLM_KV_ATTENTION_KEY_LENGTH, N_EMBD / N_HEAD);
    kv(LLM_KV_ATTENTION_VALUE_LENGTH, N_EMBD / N_HEAD);
    kv(LLM_KV_ROPE_DIMENSION_COUNT, N_EMBD / N_HEAD);
    kv_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, {16, 16, 16, 16});
    gguf_set_val_f32(gguf.get(), llama_arch_kv_name(arch, LLM_KV_ATTENTION_LAYERNORM_RMS_EPS).c_str(), 1e-6f);
    kv(LLM_KV_FULL_ATTENTION_INTERVAL, 2);
    kv(LLM_KV_SSM_CONV_KERNEL, 4);
    kv(LLM_KV_SSM_INNER_SIZE, D_INNER);
    kv(LLM_KV_SSM_STATE_SIZE, D_STATE);
    kv(LLM_KV_SSM_TIME_STEP_RANK, 2);
    kv(LLM_KV_SSM_GROUP_COUNT, 2);
    kv(LLM_KV_HYPER_CONNECTION_COUNT, 4);
    kv(LLM_KV_HYPER_CONNECTION_LOW_RANK, 8);
    kv(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, 4);
    kv(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, 64);
    kv(LLM_KV_ATTENTION_INDEXER_TOP_K, 128);
    kv_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, {4, 4});
    kv_arr(LLM_KV_PLE_LAYERS, {0});
    kv(LLM_KV_PLE_NGRAM_SIZE, 3);
    kv(LLM_KV_PLE_HEADS_PER_NGRAM, 2);
    kv(LLM_KV_PLE_CONV_KERNEL, 4);
    kv(LLM_KV_PLE_EOS_TOKEN_ID, 0);
    kv(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, 32);
    kv_arr64(LLM_KV_PLE_LAYER_MULTIPLIERS, {1, 3, 5});
    kv_arr64(LLM_KV_PLE_HEAD_OFFSETS, {0, 128, 256, 384});
    kv_arr64(LLM_KV_PLE_HEAD_VOCAB_SIZES, {128, 128, 128, 128});

    gguf_set_val_str(gguf.get(), "tokenizer.ggml.model", "test");
    std::vector<std::string> tokens(N_VOCAB);
    std::vector<const char *> ptrs(N_VOCAB);
    for (uint32_t i = 0; i < N_VOCAB; ++i) {
        tokens[i] = "tok_" + std::to_string(i);
        ptrs[i] = tokens[i].c_str();
    }
    gguf_set_arr_str(gguf.get(), "tokenizer.ggml.tokens", ptrs.data(), N_VOCAB);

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
    add("output_hc_norm.weight", {N_EMBD, 4});
    add("output_hc_down.weight", {4 * N_EMBD, 8});
    add("output_hc_up.weight", {8, 4 * N_EMBD});
    add("per_layer_token_embd.weight", {32, 4 * N_VOCAB});

    for (uint32_t il = 0; il < 2; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add((p + "hc_attn_norm.weight").c_str(), {N_EMBD, 4});
        add((p + "hc_attn_up.weight").c_str(), {8, 4 * N_EMBD});
        add((p + "hc_attn_down.weight").c_str(), {4 * N_EMBD, 8});
        add((p + "hc_attn_inject.weight").c_str(), {4 * N_EMBD, 4});
        add((p + "hc_ffn_norm.weight").c_str(), {N_EMBD, 4});
        add((p + "hc_ffn_up.weight").c_str(), {8, 4 * N_EMBD});
        add((p + "hc_ffn_down.weight").c_str(), {4 * N_EMBD, 8});
        add((p + "hc_ffn_inject.weight").c_str(), {4 * N_EMBD, 4});
        if (il == 0) {
            add((p + "attn_qkv.weight").c_str(), {N_EMBD, 3 * D_INNER});
            add((p + "attn_gate.weight").c_str(), {N_EMBD, D_INNER});
            add((p + "ssm_conv1d.weight").c_str(), {4, 3 * D_INNER});
            add((p + "ssm_dt.bias").c_str(), {2});
            add((p + "ssm_a").c_str(), {2});
            add((p + "ssm_beta.weight").c_str(), {N_EMBD, 2});
            add((p + "ssm_alpha.weight").c_str(), {N_EMBD, 2});
            add((p + "ssm_norm.weight").c_str(), {D_STATE});
            add((p + "ssm_out.weight").c_str(), {D_INNER, N_EMBD});
            add((p + "ple_key.weight").c_str(), {N_EMBD, 4 * N_EMBD});
            add((p + "ple_value.weight").c_str(), {N_EMBD, N_EMBD});
            add((p + "ple_norm_key.weight").c_str(), {N_EMBD, 4});
            add((p + "ple_norm_query.weight").c_str(), {N_EMBD, 4});
            add((p + "ple_norm_conv.weight").c_str(), {N_EMBD, 4});
            add((p + "ple_conv1d.weight").c_str(), {4, 1, 4 * N_EMBD});
        } else {
            add((p + "attn_q.weight").c_str(), {N_EMBD, 2 * N_EMBD});
            add((p + "attn_k.weight").c_str(), {N_EMBD, N_EMBD});
            add((p + "attn_v.weight").c_str(), {N_EMBD, N_EMBD});
            add((p + "attn_output.weight").c_str(), {N_EMBD, N_EMBD});
            add((p + "attn_q_norm.weight").c_str(), {N_EMBD / N_HEAD});
            add((p + "attn_k_norm.weight").c_str(), {N_EMBD / N_HEAD});
            add((p + "indexer.q_proj.weight").c_str(), {N_EMBD, 4 * 64});
            add((p + "indexer.k_proj.weight").c_str(), {N_EMBD, 64});
            add((p + "indexer.q_norm.weight").c_str(), {64});
            add((p + "indexer.k_norm.weight").c_str(), {64});
        }
        add((p + "ffn_gate.weight").c_str(), {N_EMBD, N_FF});
        add((p + "ffn_down.weight").c_str(), {N_FF, N_EMBD});
        add((p + "ffn_up.weight").c_str(), {N_EMBD, N_FF});
    }

    llama_model_params mparams = llama_model_default_params();
    std::mt19937 gen(7);
    struct ctx_t { std::mt19937 * gen; } ctx{&gen};
    llama_model * raw = llama_model_init_from_user(gguf.get(), [](ggml_tensor * t, void * ud) {
        auto * c = (ctx_t *) ud;
        const std::string name = t->name;
        std::normal_distribution<float> norm(0.0f, 0.1f);
        std::vector<float> vals(ggml_nelements(t));
        for (float & v : vals) {
            v = norm(*c->gen);
            if (name.find("norm") != std::string::npos) {
                v = 1.0f + std::fabs(v);
            } else if (name.find("ssm_a") != std::string::npos) {
                v = -std::exp(std::fabs(v));
            }
        }
        ggml_backend_tensor_set(t, vals.data(), 0, ggml_nbytes(t));
    }, &ctx, mparams);
    if (!raw) {
        throw std::runtime_error("failed to init qwen4exp model");
    }
    return llama_model_ptr(raw);
}

static llama_context_ptr make_ctx(llama_model * model) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx     = 256;
    cparams.n_batch   = 256;
    cparams.n_ubatch  = 64;
    cparams.n_seq_max = 1;
    cparams.n_threads = 2;
    return llama_context_ptr(llama_init_from_model(model, cparams));
}

static void eval_range(llama_context * ctx, llama_pos p0, llama_pos p1, bool logits) {
    common_batch batch(ctx);
    for (llama_pos p = p0; p < p1; ++p) {
        batch.add((llama_token) ((p * 7 + 3) % N_VOCAB), p, 0, logits && p + 1 == p1);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        throw std::runtime_error("llama_process failed");
    }
}

static std::vector<float> get_logits(llama_context * ctx) {
    const float * l = llama_get_logits_ith(ctx, -1);
    return std::vector<float>(l, l + N_VOCAB);
}

static float max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float d = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return INFINITY;
        }
        d = std::max(d, std::fabs(a[i] - b[i]));
    }
    return d;
}

int main() {
    llama_backend_init();
    auto model = make_model();

    {
        auto ctx1 = make_ctx(model.get());
        eval_range(ctx1.get(), 0, 128, true);
        const auto full = get_logits(ctx1.get());

        auto * mem = llama_get_memory(ctx1.get());
        if (!llama_memory_seq_rm_attn(mem, 0, 32, 96)) {
            fprintf(stderr, "seq_rm_attn failed\n");
            return 1;
        }

        const size_t size = llama_state_seq_get_size_ext(ctx1.get(), 0, 0);
        std::vector<uint8_t> blob(size);
        if (llama_state_seq_get_data_ext(ctx1.get(), blob.data(), size, 0, 0) != size) {
            fprintf(stderr, "failed to save pruned state\n");
            return 1;
        }

        eval_range(ctx1.get(), 128, 129, true);
        const auto pruned = get_logits(ctx1.get());
        if (max_diff(full, pruned) < 1e-4f) {
            fprintf(stderr, "pruning attention did not change logits\n");
            return 1;
        }

        auto ctx2 = make_ctx(model.get());
        if (llama_state_seq_set_data_ext(ctx2.get(), blob.data(), size, 0, 0) != size) {
            fprintf(stderr, "failed to restore pruned state\n");
            return 1;
        }
        eval_range(ctx2.get(), 128, 129, true);
        const float d = max_diff(pruned, get_logits(ctx2.get()));
        if (d > 1e-4f) {
            fprintf(stderr, "pruned state roundtrip mismatch: %g\n", d);
            return 1;
        }
        printf("PASS: attention-only prune + save/restore roundtrip (diff = %g)\n", d);
    }

    {
        auto ctx_a = make_ctx(model.get());
        eval_range(ctx_a.get(), 0, 64, false);
        eval_range(ctx_a.get(), 64, 128, false);
        if (!llama_memory_seq_add_attn(llama_get_memory(ctx_a.get()), 0, 64, 128, 64)) {
            fprintf(stderr, "seq_add_attn failed\n");
            return 1;
        }
        eval_range(ctx_a.get(), 192, 193, true);

        auto ctx_b = make_ctx(model.get());
        eval_range(ctx_b.get(), 0, 64, false);
        common_batch batch(ctx_b.get());
        for (llama_pos p = 64; p < 128; ++p) {
            batch.add((llama_token) ((p * 7 + 3) % N_VOCAB), p + 64, 0, false);
        }
        if (llama_process(ctx_b.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            fprintf(stderr, "ctx_b decode failed\n");
            return 1;
        }
        eval_range(ctx_b.get(), 192, 193, true);

        const float d = max_diff(get_logits(ctx_a.get()), get_logits(ctx_b.get()));
        if (d > 5e-2f) {
            fprintf(stderr, "K-shift vs native RoPE mismatch: %g\n", d);
            return 1;
        }
        printf("PASS: text M-RoPE attention K-shift matches native RoPE (diff = %g)\n", d);
    }

    {
        auto ctx_src = make_ctx(model.get());
        eval_range(ctx_src.get(), 0, 128, false);
        const size_t size = llama_state_seq_get_size_ext(ctx_src.get(), 0, 0);
        std::vector<uint8_t> blob(size);
        if (llama_state_seq_get_data_ext(ctx_src.get(), blob.data(), size, 0, 0) != size) {
            fprintf(stderr, "failed to save source blob\n");
            return 1;
        }

        auto ctx_da = make_ctx(model.get());
        const llama_da_span spans[2] = { {0, 32, 0}, {96, 128, 32} };
        if (llama_state_seq_set_data_da(ctx_da.get(), blob.data(), size, 0, spans, 2) != size) {
            fprintf(stderr, "llama_state_seq_set_data_da failed\n");
            return 1;
        }
        eval_range(ctx_da.get(), 192, 193, true);

        auto ctx_ref = make_ctx(model.get());
        if (llama_state_seq_set_data_ext(ctx_ref.get(), blob.data(), size, 0, 0) != size) {
            fprintf(stderr, "ctx_ref restore failed\n");
            return 1;
        }
        auto * mem_ref = llama_get_memory(ctx_ref.get());
        if (!llama_memory_seq_rm_attn(mem_ref, 0, 32, 96) ||
                !llama_memory_seq_add_attn(mem_ref, 0, 96, 128, 32)) {
            fprintf(stderr, "ctx_ref prune/shift failed\n");
            return 1;
        }
        eval_range(ctx_ref.get(), 192, 193, true);

        const float d = max_diff(get_logits(ctx_da.get()), get_logits(ctx_ref.get()));
        if (d > 5e-2f) {
            fprintf(stderr, "DA selective restore mismatch: %g\n", d);
            return 1;
        }
        printf("PASS: DA selective restore (skipped bytes + shifted span) matches prune+shift (diff = %g)\n", d);
    }

    llama_backend_free();
    return 0;
}
