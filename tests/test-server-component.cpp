#include "../src/llama-turn-rows.h"
#include "../tools/server/server-turn-rows.h"
#include "testing.h"

#include "../tools/server/server-chat.h"
#include "../tools/server/server-common.h"
#include "../tools/server/server-decision.h"
#include "../tools/server/server-queue.h"
#include "../tools/server/server-schema.h"
#include "../tools/server/server-slot-sched.h"
#include "../tools/server/server-task.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// unit tests for server internal components, no model required
// NOTE: end-to-end tests live in tools/server/tests
// see skills/code-review/SKILL.md for more

//
// server_tokens (text only, has_mtmd = false)
//

static void test_server_tokens_basic(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    t.assert_equal("size", (size_t) 3, st.size());
    t.assert_true("not empty", !st.empty());
    t.assert_equal("operator[]", 2, st[1]);

    st.push_back(4);
    t.assert_equal("push_back", (size_t) 4, st.size());
    t.assert_true("get_tokens", st.get_tokens() == llama_tokens({1, 2, 3, 4}));

    st.insert({5, 6});
    t.assert_true("insert appends", st.get_tokens() == llama_tokens({1, 2, 3, 4, 5, 6}));

    st.set_token(0, 9);
    t.assert_equal("set_token", 9, st[0]);

    bool thrown = false;
    try {
        st.push_back(LLAMA_TOKEN_NULL);
    } catch (const std::exception &) {
        thrown = true;
    }
    t.assert_true("push_back(LLAMA_TOKEN_NULL) throws", thrown);
    t.assert_equal("size unchanged after throw", (size_t) 6, st.size());

    st.clear();
    t.assert_true("clear", st.empty());
}

static void test_server_tokens_pos(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    t.assert_equal("pos_next()", (llama_pos) 5, st.pos_next());
    t.assert_equal("pos_next(0)", (llama_pos) 0, st.pos_next(0));
    t.assert_equal("pos_next(3)", (llama_pos) 3, st.pos_next(3));

    t.assert_equal("size_up_to_pos(0)", (size_t) 0, st.size_up_to_pos(0));
    t.assert_equal("size_up_to_pos(3)", (size_t) 3, st.size_up_to_pos(3));
    t.assert_equal("size_up_to_pos clamps", (size_t) 5, st.size_up_to_pos(100));
}

static void test_server_tokens_keep_first(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3, 4, 5}, false);
    st.keep_first(5);
    t.assert_equal("keep all", (size_t) 5, st.size());
    st.keep_first(2);
    t.assert_true("keep 2", st.get_tokens() == llama_tokens({1, 2}));
    st.keep_first(0);
    t.assert_true("keep 0", st.empty());
}

static void test_server_tokens_common_prefix(testing & t) {
    server_tokens a(llama_tokens{1, 2, 3, 4}, false);
    server_tokens empty(llama_tokens{}, false);

    t.assert_equal("both empty",  (size_t) 0, empty.get_common_prefix(empty));
    t.assert_equal("one empty",   (size_t) 0, a.get_common_prefix(empty));
    t.assert_equal("identical",   (size_t) 4, a.get_common_prefix(a));
    t.assert_equal("diverge at 2", (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 9, 4}, false)));
    t.assert_equal("diverge at 0", (size_t) 0, a.get_common_prefix(server_tokens(llama_tokens{9, 2, 3, 4}, false)));
    t.assert_equal("b is prefix",  (size_t) 2, a.get_common_prefix(server_tokens(llama_tokens{1, 2}, false)));
    t.assert_equal("a is prefix",  (size_t) 4, a.get_common_prefix(server_tokens(llama_tokens{1, 2, 3, 4, 5, 6}, false)));
}

static void test_server_tokens_serialize(testing & t) {
    // same packing as slot save/restore in server-context.cpp
    auto pack = [](const std::vector<char> & data) {
        llama_tokens packed(data.size() / sizeof(llama_token));
        memcpy(packed.data(), data.data(), data.size());
        return packed;
    };

    t.test("roundtrip", [&](testing & t) {
        server_tokens st(llama_tokens{10, 20, 30}, false);
        std::vector<char> data = st.serialize();
        t.assert_equal("aligned to llama_token", (size_t) 0, data.size() % sizeof(llama_token));

        server_tokens restored = server_tokens::deserialize(pack(data), false);
        t.assert_true("tokens", restored.get_tokens() == st.get_tokens());
    });

    t.test("roundtrip empty", [&](testing & t) {
        server_tokens st(llama_tokens{}, false);
        server_tokens restored = server_tokens::deserialize(pack(st.serialize()), false);
        t.assert_true("empty", restored.empty());
    });

    t.test("legacy plain token list", [&](testing & t) {
        server_tokens restored = server_tokens::deserialize(llama_tokens{7, 8, 9}, false);
        t.assert_true("tokens", restored.get_tokens() == llama_tokens({7, 8, 9}));
    });

    auto expect_throw = [](testing & t, const std::string & msg, const llama_tokens & packed) {
        bool thrown = false;
        try {
            server_tokens::deserialize(packed, false);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true(msg, thrown);
    };

    t.test("corrupted", [&](testing & t) {
        llama_tokens good = pack(server_tokens(llama_tokens{10, 20, 30}, false).serialize());

        llama_tokens bad_version = good;
        bad_version[1] = 999;
        expect_throw(t, "bad version", bad_version);

        llama_tokens truncated = good;
        truncated.pop_back();
        expect_throw(t, "truncated", truncated);

        llama_tokens trailing = good;
        trailing.push_back(42);
        expect_throw(t, "trailing data", trailing);

        llama_tokens huge_count = good;
        huge_count[2] = 0x7fffffff;
        expect_throw(t, "huge token count", huge_count);

        expect_throw(t, "marker only", llama_tokens{LLAMA_TOKEN_NULL});
    });
}

static void test_server_tokens_clone(testing & t) {
    server_tokens st(llama_tokens{1, 2, 3}, false);
    server_tokens cl = st.clone();
    cl.push_back(4);
    t.assert_equal("original untouched", (size_t) 3, st.size());
    t.assert_equal("clone grew", (size_t) 4, cl.size());
    t.assert_true("get_text_tokens", cl.get_text_tokens() == llama_tokens({1, 2, 3, 4}));
}

static void test_server_tokens_prefix_hashes(testing & t) {
    const size_t n_blk = server_tokens::hash_block_size;

    auto make_tokens = [](size_t n) {
        llama_tokens res(n);
        for (size_t i = 0; i < n; i++) {
            res[i] = 100 + (llama_token) i;
        }
        return res;
    };

    {
        server_tokens a(make_tokens(3 * n_blk + 10), false);
        t.assert_equal("full blocks only", (size_t) 3, a.get_prefix_hashes().size());
        t.assert_equal("same tokens", 3 * n_blk, a.get_common_prefix_lower(a.clone().get_prefix_hashes()));
        t.assert_equal("no hashes",   (size_t) 0, a.get_common_prefix_lower({}));

        // the exact value is 2 * n_blk + 5
        llama_tokens toks = make_tokens(3 * n_blk + 10);
        toks[2 * n_blk + 5] = 7;
        server_tokens b(toks, false);
        t.assert_equal("diverge in block 2", 2 * n_blk, a.get_common_prefix_lower(b.get_prefix_hashes()));
        t.assert_equal("exact, diverge in block 2", 2 * n_blk + 5, a.get_common_prefix(b));
        t.assert_equal("exact, same tokens",        3 * n_blk + 10, a.get_common_prefix(a.clone()));
        t.assert_equal("b is shorter",       1 * n_blk, a.get_common_prefix_lower(server_tokens(make_tokens(n_blk + 3), false).get_prefix_hashes()));

        toks[0] = 7;
        t.assert_equal("diverge in block 0", (size_t) 0, a.get_common_prefix_lower(server_tokens(toks, false).get_prefix_hashes()));
    }

    {
        server_tokens a(make_tokens(3 * n_blk), false);
        const auto hashes = a.get_prefix_hashes();

        server_tokens b = a.clone();
        b.set_token(n_blk + 1, 7);
        t.assert_equal("set_token", n_blk, b.get_common_prefix_lower(hashes));

        b = a.clone();
        b.keep_first(n_blk + 1);
        for (size_t i = n_blk + 1; i < 3 * n_blk; i++) {
            b.push_back(7);
        }
        t.assert_equal("keep_first + push_back", n_blk, b.get_common_prefix_lower(hashes));

        b.clear();
        t.assert_equal("clear", (size_t) 0, b.get_prefix_hashes().size());
    }

    {
        // the image chunk starts in block 0 and ends in a later block
        mtmd::input_chunks chunks(mtmd_test_create_input_chunks());
        const mtmd_input_chunk * image = chunks[1];
        const size_t n_image = mtmd_input_chunk_get_n_tokens(image);
        const size_t i_image = n_blk - 4;

        auto make_mtmd = [&](bool with_image, llama_token last) {
            server_tokens res(make_tokens(i_image), true);
            if (with_image) {
                res.push_back(image);
            }
            while (res.size() < i_image + n_image) {
                res.push_back(5);
            }
            res.push_back(last);
            return res;
        };

        server_tokens a = make_mtmd(true, 1);
        t.assert_true("image is longer than a block", n_image > n_blk);
        t.assert_equal("exact value", i_image + n_image, a.get_common_prefix(make_mtmd(true, 2)));
        t.assert_equal("block ends inside the image", i_image, a.get_common_prefix_lower(make_mtmd(true, 2).get_prefix_hashes()));
        t.assert_equal("text in place of the image",  (size_t) 0, a.get_common_prefix_lower(make_mtmd(false, 1).get_prefix_hashes()));
    }
}

//
// server_prompt_cache_disk
//

// the prompts share the first n_tokens - 1 tokens when only "last" differs
static server_prompt_cache_state make_cache_state(size_t n_tokens, llama_token last, size_t size_main) {
    llama_tokens toks(n_tokens);
    for (size_t i = 0; i < n_tokens; i++) {
        toks[i] = 100 + (llama_token) i;
    }
    toks.back() = last;

    server_prompt_cache_state res;
    res.prompt.tokens = server_tokens(toks, false);
    res.data.main.assign(size_main, (uint8_t) last);
    res.data.drft.assign(3, 7);

    auto ckpt = std::make_shared<common_prompt_checkpoint>();
    ckpt->n_tokens  = n_tokens / 2;
    ckpt->pos_min   = 1;
    ckpt->pos_max   = (llama_pos) n_tokens / 2;
    ckpt->data_tgt  = { 1, 2, 3, 4 };
    ckpt->data_spec = { 5 };
    res.prompt.checkpoints.push_back(std::move(ckpt));

    return res;
}

static void test_server_prompt_cache_disk(testing & t) {
    namespace fs = std::filesystem;

    const size_t n_blk = server_tokens::hash_block_size;
    const size_t n_tok = 2 * n_blk + 10;

    const fs::path dir = fs::temp_directory_path() / ("test-server-cache-disk-" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);

    const std::string quant    = "Q4_0";
    const std::string config   = "arch=llama slots=1 n_ctx=8192 kv_unified=0 cache_k=f16 cache_v=f16 rs_seq=0";
    const std::string compat   = "0123456789abcdef";
    const auto        state    = make_cache_state(n_tok, 1, 1000);
    const auto &      tokens   = state.prompt.tokens;

    {
        const auto other = make_cache_state(n_tok, 2, 1000);
        t.assert_true("get_hash, same tokens",      tokens.get_hash(n_tok) == tokens.clone().get_hash(n_tok));
        t.assert_true("get_hash, same prefix",      tokens.get_hash(n_tok - 1) == other.prompt.tokens.get_hash(n_tok - 1));
        t.assert_true("get_hash, other last token", tokens.get_hash(n_tok) != other.prompt.tokens.get_hash(n_tok));
        t.assert_true("get_hash, other length",     tokens.get_hash(n_tok) != tokens.get_hash(n_tok - 1));
        t.assert_true("get_hash, not a chain hash", tokens.get_hash(n_blk) != tokens.get_prefix_hashes()[0]);
    }

    {
        server_prompt_cache_disk disk(dir.string(), compat, quant, 0, false, "a", false, false, config);
        t.assert_equal("empty dir", (size_t) 0, disk.get_entries().size());
        t.assert_true("save", disk.save(state));
        t.assert_true("save again", disk.save(state));
        t.assert_equal("one file", (size_t) 1, disk.get_entries().size());
        const auto & entry = disk.get_entries().front();
        t.assert_equal("model code", disk.get_model_code(), entry.model_code);
        t.assert_equal("size", (size_t) fs::file_size(dir / entry.rel_path()), disk.size());
    }

    {
        // the files are found again after a restart
        server_prompt_cache_disk disk(dir.string(), compat, quant, 0, false, "a", false, false, config);
        t.assert_equal("scan", (size_t) 1, disk.get_entries().size());

        const auto & entry = disk.get_entries().front();
        t.assert_equal("n_tokens", n_tok, entry.n_tokens);
        t.assert_true("hashes", entry.hashes == tokens.get_prefix_hashes());

        const auto other = make_cache_state(n_tok + 50, 2, 10);
        t.assert_equal("lookup", 2 * n_blk, other.prompt.tokens.get_common_prefix_lower(entry.hashes));

        const size_t n_max = 100000;

        server_prompt_cache_state loaded;
        t.assert_true("load, not enough shared",  !disk.load(other.prompt.tokens, 2 * n_blk, n_max, loaded));
        t.assert_true("load, prompt is too long", !disk.load(other.prompt.tokens, 0, n_tok - 1, loaded));
        t.assert_true("load", disk.load(other.prompt.tokens, 2 * n_blk - 1, n_max, loaded));
        t.assert_equal("tokens", n_tok, loaded.prompt.tokens.get_common_prefix(tokens));
        t.assert_equal("tokens size", n_tok, loaded.prompt.tokens.size());
        t.assert_true("state", loaded.data.main == state.data.main);
        t.assert_true("draft state", loaded.data.drft == state.data.drft);
        t.assert_equal("checkpoints", (size_t) 1, loaded.prompt.checkpoints.size());

        const auto & ckpt     = *loaded.prompt.checkpoints.front();
        const auto & ckpt_ref = *state.prompt.checkpoints.front();
        t.assert_equal("checkpoint n_tokens", ckpt_ref.n_tokens, ckpt.n_tokens);
        t.assert_equal("checkpoint pos_min", ckpt_ref.pos_min, ckpt.pos_min);
        t.assert_equal("checkpoint pos_max", ckpt_ref.pos_max, ckpt.pos_max);
        t.assert_true("checkpoint data", ckpt.data_tgt == ckpt_ref.data_tgt && ckpt.data_dft.empty() && ckpt.data_spec == ckpt_ref.data_spec);

        // same length, other last token: both are kept
        t.assert_true("save other", disk.save(make_cache_state(n_tok, 2, 1000)));
        t.assert_equal("two files", (size_t) 2, disk.get_entries().size());

        // a longer prompt is kept together with the prompts that are its prefix
        auto longer = make_cache_state(n_tok, 1, 1000);
        longer.prompt.tokens.push_back(3);
        t.assert_true("save longer", disk.save(longer));
        t.assert_equal("prefix kept", (size_t) 3, disk.get_entries().size());
        t.assert_equal("longer is the newest", n_tok + 1, disk.get_entries().back().n_tokens);
    }

    {
        // a file that is not a cache file is left alone
        const fs::path path_other = dir / "notes.cache";
        std::ofstream(path_other) << "not a cache file";

        // compatible snapshots remain indexed under a foreign key
        server_prompt_cache_disk disk(dir.string(), "fedcba9876543210", quant, 0, false, "b", false, false, config);
        t.assert_equal("other compat, files", (size_t) 3, disk.get_entries().size());
        for (const auto & entry : disk.get_entries()) {
            t.assert_true("foreign key", entry.foreign);
            t.assert_true("foreign tokens indexed", entry.n_tokens >= n_tok);
        }
        t.assert_true("other compat, size", disk.size() > 2000);
        t.assert_true("file name", string_starts_with(disk.get_entries().front().name, "0123456789abcdef-") && string_ends_with(disk.get_entries().front().name, ".cache"));
    }

    {
        // A full cache refuses new writes and preserves existing prefixes.
        server_prompt_cache_disk disk(dir.string(), compat, quant, 4000, false, "a", false, false, config);
        t.assert_true("save over the limit", !disk.save(make_cache_state(n_tok, 4, 1000)));
        t.assert_equal("all prefixes retained", (size_t) 3, disk.get_entries().size());
        for (const auto & entry : disk.get_entries()) {
            t.assert_true("prefix file retained", fs::exists(dir / entry.rel_path()));
        }
        t.assert_true("too large", !disk.save(make_cache_state(n_tok, 5, 5000)));
    }

    {
        // A broken file is skipped but never removed by indexing.
        server_prompt_cache_disk disk(dir.string(), compat, quant, 0, false, "a", false, false, config);
        const auto & entry = disk.get_entries().front();
        const fs::path path = dir / entry.rel_path();
        fs::resize_file(path, fs::file_size(path) - 1);

        // the other file matches the same prompt and is loaded in its place
        server_prompt_cache_state loaded;
        t.assert_true("load with a broken file", disk.load(tokens, 0, 100000, loaded));
        t.assert_equal("broken file excluded", (size_t) 2, disk.get_entries().size());
        t.assert_true("broken file preserved", fs::exists(path));

        const fs::path path_last = dir / disk.get_entries().front().rel_path();
        fs::resize_file(path_last, fs::file_size(path_last) - 1);
        server_prompt_cache_disk disk_new(dir.string(), compat, quant, 0, false, "a", false, false, config);
        t.assert_equal("broken file excluded by the scan", (size_t) 1, disk_new.get_entries().size());
    }

    {
        // Recurrent lookup ranks the rollback point, not the raw token match.
        // A longer unusable branch must never be read before the shorter root.
        const auto root = (dir / "metadata-ranking").string();
        server_prompt_cache_disk disk(root, compat, quant, 0, false, "a", false, false, config);
        auto unusable = make_cache_state(5*n_blk, 1, 1000);
        unusable.prompt.checkpoints.clear();
        auto usable = make_cache_state(4*n_blk, 2, 1000);
        usable.prompt.checkpoints.clear();
        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->n_tokens = 2*n_blk;
        ckpt->pos_min = 2*n_blk - 1;
        ckpt->pos_max = 2*n_blk - 1;
        ckpt->data_tgt = {1};
        usable.prompt.checkpoints.push_back(ckpt);
        t.assert_true("save unusable long branch", disk.save(unusable));
        t.assert_true("save usable shorter branch", disk.save(usable));
        auto incoming = make_cache_state(6*n_blk, 3, 1000);
        server_prompt_cache_state result;
        const auto before = disk.get_stats().n_loads;
        t.assert_true("metadata chooses usable branch", disk.load(incoming.prompt.tokens, 0, 8192, result,
                nullptr, nullptr, true, nullptr, 0, nullptr, nullptr, true));
        t.assert_equal("only one full payload loaded", before + 1, disk.get_stats().n_loads);
        t.assert_equal("chosen branch length", usable.prompt.tokens.size(), result.prompt.tokens.size());
        t.assert_true("live prefix wins without payload read", !disk.load(incoming.prompt.tokens, 2*n_blk, 8192, result,
                nullptr, nullptr, true, nullptr, 0, nullptr, nullptr, true));
        t.assert_equal("no unnecessary payload reads", before + 1, disk.get_stats().n_loads);

        auto extension = usable.prompt.tokens.clone();
        extension.push_back(999);
        t.assert_true("exact extension is restorable", disk.load(extension, 2*n_blk, 8192, result,
                nullptr, nullptr, true, nullptr, 0, nullptr, nullptr, true));
        t.assert_equal("exact extension wins", usable.prompt.tokens.size(), result.prompt.tokens.size());
    }

    {
        // Metadata-first recurrent lookup must obey the same shared-prefix
        // policy as the ordinary lookup, including a foreign compatibility key.
        const auto root = (dir / "metadata-shared").string();
        server_prompt_cache_disk writer(root, compat, quant, 0, false, "a", false, false, config);
        auto original = make_cache_state(n_tok, 1, 1000);
        std::string source;
        t.assert_true("save shared source", writer.save(original, &source));
        auto incoming = make_cache_state(n_tok, 1, 1000);
        incoming.prompt.tokens.push_back(999);
        const std::string other_config = "arch=llama slots=2 n_ctx=16384 kv_unified=1 cache_k=f16 cache_v=f16 rs_seq=0";
        server_prompt_cache_disk shared(root, "fedcba9876543210", quant, 0, false, "b", false, false, other_config);
        server_prompt_cache_state result;
        std::string loaded_key;
        const auto before = shared.get_stats().n_loads;
        t.assert_true("foreign model and config metadata restore", shared.load(incoming.prompt.tokens, 0, 8192, result,
                nullptr, &loaded_key, true, nullptr, 0, nullptr, nullptr, true));
        t.assert_equal("shared source selected", source, loaded_key);
        t.assert_equal("one shared payload read", before + 1, shared.get_stats().n_loads);
        t.assert_true("shared payload intact", original.data.main == result.data.main);
        incoming.disk_from = loaded_key;
        t.assert_true("save shared extension", shared.save(incoming));
        t.assert_true("foreign source preserved", fs::exists(fs::path(root) / source));

        server_prompt_cache_disk isolated(root, "fedcba9876543210", quant, 0, false, "c", true, false, other_config);
        t.assert_true("obsolete isolation argument does not filter", isolated.load(incoming.prompt.tokens, 0, 8192, result,
                nullptr, nullptr, true, nullptr, 0, nullptr, nullptr, true));
    }

    {
        // A protected cold-start root is a full recurrent state, even
        // when a longer rolling prompt has no usable early checkpoint.
        const auto root = (dir / "cold-root-rollback").string();
        server_prompt_cache_disk disk(root, compat, quant, 0, false, "a", false, false, config);
        auto system = make_cache_state(3*n_blk, 100 + 3*n_blk - 1, 1000);
        system.system_anchor = true;
        system.prompt.checkpoints.clear();
        auto old = make_cache_state(5*n_blk, 1, 1000);
        old.prompt.checkpoints.clear();
        std::string key;
        t.assert_true("save complete cold-start root", disk.save(system, &key));
        t.assert_true("save longer rolling prompt", disk.save(old));
        auto incoming = make_cache_state(5*n_blk, 2, 1000);
        incoming.prompt.tokens.set_token(3*n_blk, 999);
        server_prompt_cache_state loaded;
        std::string chosen;
        const auto before = disk.get_stats().n_loads;
        t.assert_true("new session reuses system state", disk.load(incoming.prompt.tokens, 0, 8192, loaded,
                nullptr, &chosen, true, nullptr, 0, nullptr, nullptr, true));
        t.assert_equal("cold root selected", key, chosen);
        t.assert_equal("system tokens reused", system.prompt.tokens.size(), loaded.prompt.tokens.size());
        t.assert_equal("one payload loaded", before + 1, disk.get_stats().n_loads);
    }

    {
        // The model's weight quant is not the KV cache quant. Shared lookup
        // must search other model/weight-quant folders, but not incompatible KV.
        const auto root = (dir / "shared-weight-quants").string();
        const std::string cfg_a = "model=a arch=llama quant=Q4_0 slots=1 n_ctx=8192 kv_unified=0 cache_k=f16 cache_v=f16 rs_seq=0";
        const std::string cfg_b = "model=b arch=llama quant=Q8_0 slots=2 n_ctx=16384 kv_unified=1 cache_k=f16 cache_v=f16 rs_seq=0";
        server_prompt_cache_disk writer(root, compat, "Q4_0", 0, false, "a", false, false, cfg_a);
        auto original = make_cache_state(n_tok, 1, 8192);
        std::string source;
        t.assert_true("save other weight quant", writer.save(original, &source));
        auto incoming = original.prompt.tokens.clone();
        incoming.push_back(999);
        server_prompt_cache_disk shared(root, "fedcba9876543210", "Q8_0", 0, false, "b", false, false, cfg_b);
        server_prompt_cache_state result;
        std::string selected;
        t.assert_true("shared recurrent lookup ignores model and weight quant", shared.load(incoming, 0, 8192, result,
                nullptr, &selected, true, nullptr, 0, nullptr, nullptr, true));
        t.assert_equal("foreign weight quant selected", source, selected);
        const fs::path selected_path(selected);
        t.assert_equal("flat model/config/cache depth", (size_t) 3,
                (size_t) std::distance(selected_path.begin(), selected_path.end()));
        t.assert_true("shared ordinary lookup ignores model and weight quant", shared.load(incoming, 0, 8192, result));
        const std::string cfg_bad = "model=b arch=llama quant=Q8_0 slots=2 n_ctx=16384 kv_unified=1 cache_k=q8_0 cache_v=f16 rs_seq=0";
        server_prompt_cache_disk incompatible(root, "fedcba9876543210", "Q8_0", 0, false, "b", false, false, cfg_bad);
        t.assert_true("actual KV quant mismatch rejected", !incompatible.load(incoming, 0, 8192, result,
                nullptr, nullptr, true, nullptr, 0, nullptr, nullptr, true));
        server_prompt_cache_disk isolated(root, compat, "Q8_0", 0, false, "a", true, false, cfg_b);
        t.assert_true("weight quant ignored even with obsolete isolation argument", isolated.load(incoming, 0, 8192, result,
                nullptr, nullptr, true, nullptr, 0, nullptr, nullptr, true));
    }

    {
        const auto root = dir / "recursive-legacy";
        const auto nested = root / "arbitrary" / "old" / "layout" / "deeper";
        fs::create_directories(nested);
        server_prompt_cache_disk writer(root.string(), compat, quant, 0, false, "a", false, false, config);
        auto original = make_cache_state(n_tok, 1, 8192);
        original.system_anchor = true;
        std::string key;
        t.assert_true("save legacy fixture", writer.save(original, &key));
        fs::rename(root / key, nested / "system-unnamed.cache");
        std::ofstream(nested / "unrelated.cache") << "not a snapshot";
        server_prompt_cache_disk reader(root.string(), "fedcba9876543210", "Q8_0", 0, false, "b", false, false, config);
        auto incoming = original.prompt.tokens.clone();
        incoming.push_back(999);
        server_prompt_cache_state loaded;
        std::string migrated;
        t.assert_true("discover and restore unnamed nested snapshot", reader.load(incoming, 0, 8192, loaded,
                nullptr, &migrated, true, nullptr, 0, nullptr, nullptr, true));
        t.assert_true("legacy root keeps system tag", migrated.find("/system-") != std::string::npos);
        t.assert_true("legacy root renamed to canonical schema", fs::exists(root / migrated) &&
                !fs::exists(nested / "system-unnamed.cache"));
        t.assert_true("unrelated file preserved", fs::exists(nested / "unrelated.cache"));
        t.assert_true("legacy payload unchanged", loaded.data.main == original.data.main);
        const fs::path migrated_path(migrated);
        t.assert_equal("migrated path has three components", (size_t) 3,
                (size_t) std::distance(migrated_path.begin(), migrated_path.end()));
    }

    t.assert_true("other file is kept", fs::exists(dir / "notes.cache"));

    {
        // two servers with different models share the directory, both started on an empty directory
        {
        const auto root = (dir / "cold").string();
        auto cold = make_cache_state(n_tok, 100 + n_tok - 1, 5000);
        cold.system_anchor = true;
        std::string key;
        {
            server_prompt_cache_disk disk(root, compat, quant, 0, false, "a", false, false, config);
            t.assert_true("save cold root", disk.save(cold, &key));
            t.assert_true("system filename", key.find("/system-") != std::string::npos);
        }
        server_prompt_cache_disk disk(root, compat, quant, 0, false, "a", false, false, config);
        auto next = make_cache_state(n_tok + 3, 100 + n_tok + 2, 5000);
        server_prompt_cache_state loaded;
        t.assert_true("reload system snapshot", disk.load(next.prompt.tokens, 0, 8192, loaded));
        t.assert_equal("root retains checkpoints", cold.prompt.checkpoints.size(), loaded.prompt.checkpoints.size());
        next.disk_from = key;
        std::string branch;
        t.assert_true("save ordinary extension", disk.save(next, &branch));
        t.assert_true("ordinary filename", branch.find("system-") == std::string::npos);
        auto longer = make_cache_state(n_tok + 128, 2, 5000);
        server_prompt_cache_state selected;
        t.assert_true("load short extension", disk.load(longer.prompt.tokens, 0, 8192, selected));
        t.assert_equal("prefer exact tail over root", n_tok + 3, selected.prompt.tokens.size());
        longer.disk_from = branch;
        t.assert_true("advance ordinary extension", disk.save(longer));
        t.assert_equal("only root and latest extension", (size_t) 2, disk.get_entries().size());
        std::string found;
        t.assert_true("original system root remains", disk.has_exact(cold.prompt.tokens, &found) && found == key);
        t.assert_true("ordinary source retired", !disk.has_exact(next.prompt.tokens));
    }

    fs::remove_all(dir);
        fs::create_directories(dir);

        server_prompt_cache_disk disk_a(dir.string(), compat, quant, 0, false, "a", false, false, config);
        server_prompt_cache_disk disk_b(dir.string(), "fedcba9876543210", quant, 4000, false, "b", false, false, config);

        t.assert_true("shared, save a", disk_a.save(make_cache_state(n_tok, 1, 1000)));
        const auto & entry = disk_a.get_entries().front();
        const fs::path path_oldest = dir / entry.rel_path();
        t.assert_true("shared, save a again", disk_a.save(make_cache_state(n_tok, 2, 1000)));

        // Both models count towards the same limit. Free space manually and retry.
        const auto state_3 = make_cache_state(n_tok, 3, 1000);
        t.assert_true("shared, limit reached", !disk_b.save(state_3));
        t.assert_equal("shared, b sees both files", (size_t) 2, disk_b.get_entries().size());
        t.assert_true("shared, remove first file", fs::remove(path_oldest));
        t.assert_true("shared, retry save b", disk_b.save(state_3));

        const auto state_2 = make_cache_state(n_tok, 2, 1000);
        server_prompt_cache_state loaded;
        t.assert_true("shared, kept prompt", disk_a.load(state_2.prompt.tokens, 0, 100000, loaded));
        t.assert_equal("shared, a sees all files", (size_t) 2, disk_a.get_entries().size());
        t.assert_true("shared, removed file absent", !disk_a.has_exact(tokens));

        // a file left by a killed server is removed
        const fs::path path_tmp = path_oldest.string() + ".tmp";
        std::ofstream(path_tmp) << "partial";
        t.assert_true("shared, save a after tmp", disk_a.save(make_cache_state(n_tok, 4, 1000)));
        t.assert_true("shared, tmp file removed", !fs::exists(path_tmp));
    }

    {
        const fs::path dir_models = dir / "models";
        server_prompt_cache_disk disk_a(dir_models.string(), compat, quant, 0, false, "a", false, false, config);
        server_prompt_cache_disk disk_b(dir_models.string(), compat, quant, 0, false, "b", false, false, config);
        t.assert_true("model a saves", disk_a.save(state));
        const auto & entry = disk_a.get_entries().front();
        const fs::path path_a = dir_models / entry.rel_path();

        t.assert_true("distinct model codes", disk_a.get_model_code() != disk_b.get_model_code());
        server_prompt_cache_state loaded;
        t.assert_true("shared lookup finds a new file from model a", disk_b.load(tokens, 0, 100000, loaded));

        server_prompt_cache_disk strict_b(dir_models.string(), compat, quant, 0, false, "b", true, false, config);
        t.assert_true("all lookups include model a", strict_b.load(tokens, 0, 100000, loaded));
        t.assert_true("model b saves", strict_b.save(state));
        const fs::path path_b = dir_models / strict_b.get_model_code() / entry.config_dir / path_a.filename();
        t.assert_true("both models store the same prompt separately", fs::exists(path_a) && fs::exists(path_b));

        server_prompt_cache_disk reopened_b(dir_models.string(), compat, quant, 0, false, "b", true, false, config);
        t.assert_true("per-model lookup finds own cache after reopening", reopened_b.load(tokens, 0, 100000, loaded));

        const fs::path dir_legacy = dir / "legacy";
        fs::create_directory(dir_legacy);
        fs::copy_file(path_a, dir_legacy / path_a.filename());
        server_prompt_cache_disk legacy_shared(dir_legacy.string(), compat, quant, 0, false, "a", false, false, config);
        t.assert_true("shared lookup includes flat files", legacy_shared.load(tokens, 0, 100000, loaded));
        server_prompt_cache_disk legacy_strict(dir_legacy.string(), compat, quant, 0, false, "a", true, false, config);
        t.assert_true("all lookups include legacy files", legacy_strict.load(tokens, 0, 100000, loaded));
    }

    fs::remove_all(dir);
}

static void test_disk_session_window(testing & t) {
    namespace fs = std::filesystem;
    const auto root = fs::temp_directory_path() / ("test-disk-window-" + std::to_string(std::random_device{}()));
    const std::string compat = "0123456789abcdef";
    const std::string cfg = "arch=llama slots=1 n_ctx=8192 quant=Q4_0 cache_k=q8_0 cache_v=q4_0 rs_seq=0";
    const std::string a = "private-session-a";
    const std::string b = "private-session-b";
    const auto open_disk = [&](const fs::path & path, size_t keep, size_t bytes = 0, const std::string & model = "m") {
        return server_prompt_cache_disk(path.string(), compat, "Q4_0", bytes, false, model, false, false, cfg, {}, false, false, keep);
    };

    const auto dir = root / "sessions";
    auto cold = make_cache_state(128, 227, 512);
    cold.system_anchor = true;
    auto first = make_cache_state(160, 259, 512);
    auto second = make_cache_state(192, 291, 512);
    auto compact = make_cache_state(140, 777, 512);
    std::string anchor, oldest, recent, other, legacy, foreign;
    {
        auto disk = open_disk(dir, 2);
        t.assert_true("cold root", disk.save(cold, &anchor, a));
        t.assert_true("first turn", disk.save(first, &oldest, a));
        second.disk_from = oldest;
        t.assert_true("full extension", disk.save(second, &recent, a));
        t.assert_true("keep both recent saves", fs::exists(dir / oldest));
        auto shared = make_cache_state(193, 7, 512);
        shared.disk_from = recent;
        t.assert_true("other session uses the same prefix", disk.save(shared, &other, b));
        shared.prompt.tokens.set_token(192, 8);
        t.assert_true("unkeyed extension", disk.save(shared, &legacy));
        t.assert_true("both extensions preserve owner", fs::exists(dir / recent));
        t.assert_true("repeat exact prefix", disk.save(first, nullptr, a));
        t.assert_equal("no duplicate save", uint64_t(5), disk.get_stats().n_saves);
        for (const auto & entry : disk.get_entries()) {
            t.assert_true("raw key absent from metadata", entry.saved_config.find(a) == std::string::npos);
        }
        auto peer = open_disk(dir, 1, 0, "other-model");
        t.assert_true("other model saves independently", peer.save(first, &foreign, a));
        // Reuse an older file last. Its modification time must not change the save order.
        server_prompt_cache_state loaded;
        t.assert_true("restore old turn", disk.load(first.prompt.tokens, 0, 8192, loaded));
        fs::last_write_time(dir / oldest, fs::file_time_type::clock::now() + std::chrono::hours(1));
    }
    {
        auto restarted = open_disk(dir, 2);
        compact.disk_from = recent;
        compact.system_anchor = true;
        std::string latest;
        t.assert_true("cold compaction", restarted.save(compact, &latest, a));
        t.assert_true("no second permanent root", latest.find("/system-") == std::string::npos);
        t.assert_true("oldest evicted across restart", !fs::exists(dir / oldest));
        t.assert_equal("evictions", uint64_t(1), restarted.get_stats().n_evictions);
        for (const auto & path : {anchor, recent, latest, other, legacy, foreign}) {
            t.assert_true("protected or in window", fs::exists(dir / path));
        }
        auto peer = open_disk(dir, 1);
        t.assert_true("shrink on next save", peer.save(make_cache_state(141, 8, 512), nullptr, a));
        t.assert_equal("both excess files evicted", uint64_t(2), peer.get_stats().n_evictions);
        t.assert_true("anchor stays", fs::exists(dir / anchor));
        t.assert_true("peer eviction invalidates exact hit", !restarted.has_exact(second.prompt.tokens));
        t.assert_true("no stale entries after refresh", restarted.save(make_cache_state(145, 9, 512), nullptr, b) &&
                !restarted.has_exact(second.prompt.tokens) && !restarted.has_exact(compact.prompt.tokens));
    }
    {
        auto capped = open_disk(root / "cap", 1, 2048);
        std::string old;
        t.assert_true("one file fits", capped.save(first, &old, a));
        t.assert_true("reclaim another session under pressure", capped.save(second, nullptr, b));
        t.assert_true("old session snapshot evicted", !fs::exists(root / "cap" / old));
        t.assert_true("restore first snapshot under pressure", capped.save(first, &old, a));
        t.assert_true("reject oversized replacement", !capped.save(make_cache_state(150, 30, 4096), nullptr, a));
        const auto blocked = root / "cap" / (recent + ".tmp");
        fs::create_directory(blocked);
        t.assert_true("cannot publish over existing directory", !capped.save(second, nullptr, a));
        fs::remove(blocked);
        t.assert_true("failed saves preserve old file", fs::exists(root / "cap" / old));
        t.assert_true("rotate at byte limit", capped.save(second, nullptr, a));
        t.assert_true("old file removed", !fs::exists(root / "cap" / old));
        t.assert_equal("only one file retained", size_t(1), capped.get_entries().size());
    }
    {
        auto unlimited = open_disk(root / "unlimited", 0);
        for (int i = 0; i < 6; ++i) {
            t.assert_true("unlimited save", unlimited.save(make_cache_state(128, i, 64), nullptr, a));
        }
        t.assert_equal("zero disables rotation", size_t(6), unlimited.get_entries().size());
    }
    fs::remove_all(root);
}

static void test_server_tokens(testing & t) {
    t.test("basic",         test_server_tokens_basic);
    t.test("pos",           test_server_tokens_pos);
    t.test("keep_first",    test_server_tokens_keep_first);
    t.test("common_prefix", test_server_tokens_common_prefix);
    t.test("serialize",     test_server_tokens_serialize);
    t.test("clone",         test_server_tokens_clone);
}

//
// string / json helpers
//

static void test_utf8(testing & t) {
    t.test("validate_utf8", [](testing & t) {
        t.assert_equal("empty",            (size_t) 0, validate_utf8(""));
        t.assert_equal("ascii",            (size_t) 3, validate_utf8("abc"));
        t.assert_equal("full 2-byte",      (size_t) 3, validate_utf8("a\xC3\xA9"));
        t.assert_equal("full 3-byte",      (size_t) 4, validate_utf8("a\xE2\x82\xAC"));
        t.assert_equal("full 4-byte",      (size_t) 5, validate_utf8("a\xF0\x9F\x98\x80"));
        t.assert_equal("cut 2-byte (1/2)", (size_t) 1, validate_utf8("a\xC3"));
        t.assert_equal("cut 3-byte (1/3)", (size_t) 1, validate_utf8("a\xE2"));
        t.assert_equal("cut 3-byte (2/3)", (size_t) 1, validate_utf8("a\xE2\x82"));
        t.assert_equal("cut 4-byte (1/4)", (size_t) 1, validate_utf8("a\xF0"));
        t.assert_equal("cut 4-byte (2/4)", (size_t) 1, validate_utf8("a\xF0\x9F"));
        t.assert_equal("cut 4-byte (3/4)", (size_t) 1, validate_utf8("a\xF0\x9F\x98"));
        t.assert_equal("cut only",         (size_t) 0, validate_utf8("\xF0\x9F\x98"));
        t.assert_equal("full then cut",    (size_t) 4, validate_utf8("\xF0\x9F\x98\x80\xC3"));
    });

    t.test("is_valid_utf8", [](testing & t) {
        t.assert_true("empty",          is_valid_utf8(""));
        t.assert_true("ascii",          is_valid_utf8("hello"));
        t.assert_true("multi-byte",     is_valid_utf8("\xC3\xA9\xE2\x82\xAC\xF0\x9F\x98\x80"));
        t.assert_true("truncated",      !is_valid_utf8("\xE2\x82"));
        t.assert_true("bad cont. byte", !is_valid_utf8("\xC3\x41"));
        t.assert_true("lone cont. byte", !is_valid_utf8("\x80"));
        t.assert_true("invalid lead",   !is_valid_utf8("\xFF"));
    });
}

static void test_sse(testing & t) {
    t.test("oai", [](testing & t) {
        t.assert_equal("single", std::string("data: {\"a\":1}\n\n"), format_oai_sse(json{{"a", 1}}));
        t.assert_equal("array",  std::string("data: {\"a\":1}\n\ndata: {\"b\":2}\n\n"),
                format_oai_sse(json::array({json{{"a", 1}}, json{{"b", 2}}})));
        t.assert_equal("invalid utf8 replaced", std::string("data: \"x\xEF\xBF\xBD\"\n\n"), format_oai_sse(json("x\xC3")));
    });

    t.test("oai_resp", [](testing & t) {
        json ev = {{"event", "response.created"}, {"data", {{"id", "r1"}}}};
        t.assert_equal("single", std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\n"), format_oai_resp_sse(ev));
        t.assert_equal("array",  std::string("event: response.created\ndata: {\"id\":\"r1\"}\n\nevent: response.created\ndata: {\"id\":\"r1\"}\n\n"),
                format_oai_resp_sse(json::array({ev, ev})));
    });

    t.test("anthropic", [](testing & t) {
        json ev = {{"event", "message_start"}, {"data", {{"type", "message_start"}}}};
        t.assert_equal("with event", std::string("event: message_start\ndata: {\"type\":\"message_start\"}\n\n"), format_anthropic_sse(ev));
        t.assert_equal("data only",  std::string("data: {\"type\":\"ping\"}\n\n"), format_anthropic_sse(json{{"type", "ping"}}));
    });
}

static void test_json_helpers(testing & t) {
    t.test("json_is_array_of_numbers", [](testing & t) {
        t.assert_true("ints",         json_is_array_of_numbers(json::array({1, 2, 3})));
        t.assert_true("empty array",  json_is_array_of_numbers(json::array()));
        t.assert_true("float",        !json_is_array_of_numbers(json::array({1, 2.5})));
        t.assert_true("string",       !json_is_array_of_numbers(json::array({1, "a"})));
        t.assert_true("not an array", !json_is_array_of_numbers(json(1)));
    });

    t.test("json_is_array_of_mixed_numbers_strings", [](testing & t) {
        t.assert_true("mixed",        json_is_array_of_mixed_numbers_strings(json::array({"a", 1})));
        t.assert_true("numbers only", !json_is_array_of_mixed_numbers_strings(json::array({1, 2})));
        t.assert_true("strings only", !json_is_array_of_mixed_numbers_strings(json::array({"a", "b"})));
        t.assert_true("empty",        !json_is_array_of_mixed_numbers_strings(json::array()));
    });

    t.test("json_is_array_and_contains_numbers", [](testing & t) {
        t.assert_true("contains",     json_is_array_and_contains_numbers(json::array({"a", 1})));
        t.assert_true("strings only", !json_is_array_and_contains_numbers(json::array({"a"})));
        t.assert_true("not an array", !json_is_array_and_contains_numbers(json(1)));
    });

    t.test("json_get_nested_values", [](testing & t) {
        json js = {{"a", {{"b", {{"c", 1}}}}}, {"x", 2}};
        json res = json_get_nested_values({"a/b/c", "x", "a/b", "a/missing", "x/y"}, js);
        t.assert_equal("nested",  1, res.at("a/b/c").get<int>());
        t.assert_equal("top",     2, res.at("x").get<int>());
        t.assert_true("object",   res.at("a/b") == json{{"c", 1}});
        t.assert_true("missing",  !res.contains("a/missing"));
        t.assert_true("not obj",  !res.contains("x/y"));
        t.assert_equal("count", (size_t) 3, res.size());
    });
}

//
// server_prompt
//

static void test_server_prompt_reuse(testing & t) {
    // 110 text tokens, the position of a token is its index
    auto make_prompt = [](std::vector<std::array<llama_pos, 2>> checkpoints) {
        llama_tokens toks(110);
        for (size_t i = 0; i < toks.size(); i++) {
            toks[i] = 100 + (llama_token) i;
        }

        server_prompt res;
        res.tokens = server_tokens(toks, false);
        for (const auto & range : checkpoints) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->pos_min  = range[0];
            ckpt->pos_max  = range[1];
            ckpt->n_tokens = range[1] + 1;
            res.checkpoints.push_back(std::move(ckpt));
        }
        return res;
    };

    t.test("recurrent", [&](testing & t) {
        // a recurrent state holds one position: the live state is at 109, n_swa is 0
        const auto prompt = make_prompt({{95, 95}, {99, 99}, {105, 105}});
        const llama_pos pos_min = 109;

        auto res = prompt.get_reuse(110, true, 0, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        res = prompt.get_reuse(110, false, 0, pos_min);
        t.assert_true("same prompt, last checkpoint", res.ckpt && res.ckpt->pos_max == 105);
        t.assert_equal("same prompt, n_past", 106, res.n_past);
        t.assert_equal("same prompt, pos_next", 106, res.pos_next);

        // the closest checkpoint before the new tokens is used, the one after them is not
        res = prompt.get_reuse(104, true, 0, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt && res.ckpt->pos_max == 99);
        t.assert_equal("cut at 104, n_past", 100, res.n_past);
        t.assert_equal("cut at 104, pos_next", 100, res.pos_next);

        // the state at 99 already holds the token at 99, it cannot be used to process it again
        res = prompt.get_reuse(99, true, 0, pos_min);
        t.assert_true("cut at 99, checkpoint", res.ckpt && res.ckpt->pos_max == 95);
        t.assert_equal("cut at 99, n_past", 96, res.n_past);

        res = prompt.get_reuse(50, true, 0, pos_min);
        t.assert_true("cut at 50, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 50, n_past", 0, res.n_past);
        t.assert_equal("cut at 50, pos_next", 0, res.pos_next);
    });

    t.test("trim preserves initial recurrent anchor", [&](testing & t) {
        auto prompt = make_prompt({{19, 19}, {39, 39}, {59, 59}, {79, 79}, {99, 99}, {105, 105}});
        prompt.trim_checkpoints(4);
        t.assert_equal("four checkpoints retained", size_t(4), prompt.checkpoints.size());
        t.assert_equal("initial checkpoint retained", int64_t(20), prompt.checkpoints.front()->n_tokens);
        t.assert_equal("latest checkpoint retained", int64_t(106), prompt.checkpoints.back()->n_tokens);
        const auto res = prompt.get_reuse(25, true, 0, 109);
        t.assert_true("compacted prompt reuses initial anchor", res.ckpt != nullptr);
        t.assert_equal("initial reusable tokens", 20, res.n_past);
        prompt.trim_checkpoints(1);
        t.assert_equal("one checkpoint keeps initial anchor", int64_t(20), prompt.checkpoints.front()->n_tokens);
        prompt.trim_checkpoints(0);
        t.assert_true("zero checkpoints clears all", prompt.checkpoints.empty());
    });

    t.test("swa", [&](testing & t) {
        // n_swa is 8: the live state starts at 102, the checkpoint holds the positions 92 to 99
        const auto prompt = make_prompt({{92, 99}});
        const llama_pos pos_min = 102;

        auto res = prompt.get_reuse(110, true, 8, pos_min);
        t.assert_true("new tokens after the prompt, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("new tokens after the prompt, n_past", 110, res.n_past);

        // the token at 104 needs the positions 97 to 103, the live state starts too late for a cut at 104
        res = prompt.get_reuse(104, true, 8, pos_min);
        t.assert_true("cut at 104, checkpoint", res.ckpt != nullptr);
        t.assert_equal("cut at 104, n_past", 99, res.n_past);
        t.assert_equal("cut at 104, pos_next", 99, res.pos_next);

        res = prompt.get_reuse(95, true, 8, pos_min);
        t.assert_true("cut at 95, no checkpoint", res.ckpt == nullptr);
        t.assert_equal("cut at 95, n_past", 0, res.n_past);
    });
}

static void test_lora_helpers(testing & t) {
    // only pointer identity is used, never dereferenced
    auto * p0 = reinterpret_cast<llama_adapter_lora *>(0x10);
    auto * p1 = reinterpret_cast<llama_adapter_lora *>(0x20);

    auto make = [](llama_adapter_lora * ptr, float scale) {
        common_adapter_lora_info info;
        info.scale = scale;
        info.ptr   = ptr;
        return info;
    };

    t.test("parse_lora_request", [](testing & t) {
        auto res = parse_lora_request(json::array({
            json{{"id", 0}, {"scale", 0.5}},
            json{{"id", 2}, {"scale", 1.0}},
            json{{"id", 0}, {"scale", 0.25}}, // last one wins
        }));
        t.assert_equal("count", (size_t) 2, res.size());
        t.assert_equal("id 0", 0.25f, res.at(0));
        t.assert_equal("id 2", 1.0f,  res.at(2));

        auto defaults = parse_lora_request(json::array({json::object()}));
        t.assert_equal("default id/scale", 0.0f, defaults.at(-1));
    });

    t.test("are_lora_equal", [&](testing & t) {
        t.assert_true("both empty",   are_lora_equal({}, {}));
        t.assert_true("same",         are_lora_equal({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("diff scale",   !are_lora_equal({make(p0, 1.0f)}, {make(p0, 0.5f)}));
        t.assert_true("diff ptr",     !are_lora_equal({make(p0, 1.0f)}, {make(p1, 1.0f)}));
        t.assert_true("diff size",    !are_lora_equal({make(p0, 1.0f)}, {}));
    });

    t.test("lora_should_clear_cache", [&](testing & t) {
        // the adapter pointer is only read when the configs differ
        t.assert_true("both empty", !lora_should_clear_cache({}, {}));
        t.assert_true("same",       !lora_should_clear_cache({make(p0, 1.0f)}, {make(p0, 1.0f)}));
        t.assert_true("to no lora", lora_should_clear_cache({make(p0, 0.0f)}, {}));
    });

    t.test("lora_get_enabled_ids", [&](testing & t) {
        auto ids = lora_get_enabled_ids({make(p0, 0.0f), make(p1, 0.5f), make(p0, -1.0f), make(p1, 2.0f)});
        t.assert_true("ids", ids == std::vector<size_t>({1, 3}));
    });
}

//
// server_pipe
//

static void test_server_pipe(testing & t) {
    auto stop_now = []() { return true; };

    t.test("drain then eof", [](testing & t) {
        server_pipe<int> p;
        t.assert_true("write 1", p.write(1));
        t.assert_true("write 2", p.write(2));
        p.close_write();

        int v = 0;
        t.assert_true("read 1", p.read(v, nullptr) && v == 1);
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("broken pipe", [](testing & t) {
        server_pipe<int> p;
        p.close_read();
        t.assert_true("write fails", !p.write(1));
    });

    t.test("max_size drops oldest", [](testing & t) {
        server_pipe<int> p;
        p.max_size = 2;
        p.write(1);
        p.write(2);
        p.write(3);
        p.close_write();

        int v = 0;
        t.assert_true("read 2", p.read(v, nullptr) && v == 2);
        t.assert_true("read 3", p.read(v, nullptr) && v == 3);
        t.assert_true("eof", !p.read(v, nullptr));
    });

    t.test("queued data wins over should_stop", [&](testing & t) {
        server_pipe<int> p;
        p.write(1);
        int v = 0;
        t.assert_true("read", p.read(v, stop_now) && v == 1);
    });

    t.test("should_stop closes the pipe", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now));
        t.assert_true("write fails", !p.write(1));
    });

    t.test("should_stop as deadline keeps the pipe open", [&](testing & t) {
        server_pipe<int> p;
        int v = 0;
        t.assert_true("read stopped", !p.read(v, stop_now, /* close_on_stop */ false));
        t.assert_true("write ok", p.write(1));
        t.assert_true("read again", p.read(v, nullptr) && v == 1);
    });

    t.test("cross thread", [](testing & t) {
        constexpr int n = 1000;
        server_pipe<int> p;
        std::thread producer([&]() {
            for (int i = 0; i < n; i++) {
                int x = i;
                p.write(std::move(x));
            }
            p.close_write();
        });

        int v = 0;
        int count = 0;
        bool in_order = true;
        while (p.read(v, nullptr)) {
            in_order &= v == count;
            count++;
        }
        producer.join();

        t.assert_equal("count", n, count);
        t.assert_true("in order", in_order);
    });
}

//
// server_response
//

static void test_server_response_terminate(testing & t) {
    auto is_unavailable = [](const server_task_result_ptr & res) {
        const auto * err = dynamic_cast<const server_task_result_error *>(res.get());
        return err != nullptr && err->err_type == ERROR_TYPE_UNAVAILABLE;
    };
    auto post_completion = [](server_response_reader & rd) {
        server_task task(SERVER_TASK_TYPE_COMPLETION);
        task.id = rd.get_new_id();
        rd.post_task(std::move(task));
    };
    auto stop_now = []() { return true; };

    server_queue    queue_tasks;
    server_response queue_results;

    // task loop is not running, so no result will ever be sent
    server_response_reader rd(queue_tasks, queue_results, 1);
    post_completion(rd);
    queue_results.terminate();
    t.assert_true("waiting reader gets an error", is_unavailable(rd.next(stop_now)));

    server_response_reader rd_late(queue_tasks, queue_results, 1);
    post_completion(rd_late);
    t.assert_true("reader added later gets an error", is_unavailable(rd_late.next(stop_now)));
}

//
// server_decision_escape_special_tokens
//

// "<|name|>" with U+00A6 in place of "|"
static std::string escaped(const std::string & name) {
    return "<\xC2\xA6" + name + "\xC2\xA6>";
}

static void test_decision_escape(testing & t) {
    t.test("cases", [](testing & t) {
        const std::vector<std::pair<std::string, std::string>> cases = {
            { "",                 ""                               },
            { "no tokens",        "no tokens"                      },
            { "<|im_start|>user", escaped("im_start") + "user"     },
            { "<|a_1|><|B|>",     escaped("a_1") + escaped("B")    },
            { "<|<|a|>",          "<|" + escaped("a")              },
            { "<|a|>|>",          escaped("a") + "|>"              },
            { "<||>",             "<||>"                           },
            { "<|a b|>",          "<|a b|>"                        },
            { "<|a|b|>",          "<|a|b|>"                        },
            { "<|caf\xC3\xA9|>",  "<|caf\xC3\xA9|>"                },
            { "<|abc",            "<|abc"                          },
        };
        for (const auto & [text, expected] : cases) {
            t.assert_equal(text, expected, server_decision_escape_special_tokens(text));
        }
    });

    // every string of up to 6 chars from "<|>a-" gives the text of the regex
    t.test("same as std::regex", [](testing & t) {
        static const std::regex re_special("<\\|([A-Za-z0-9_]+)\\|>");
        const std::string chars = "<|>a-";
        size_t n_strings = 0;
        size_t n_diff    = 0;
        for (size_t len = 0; len <= 6; len++) {
            size_t n = 1;
            for (size_t k = 0; k < len; k++) {
                n *= chars.size();
            }
            for (size_t idx = 0; idx < n; idx++) {
                std::string text;
                for (size_t k = 0, v = idx; k < len; k++, v /= chars.size()) {
                    text += chars[v % chars.size()];
                }
                if (server_decision_escape_special_tokens(text) != std::regex_replace(text, re_special, "<\xC2\xA6$1\xC2\xA6>")) {
                    n_diff++;
                }
                n_strings++;
            }
        }
        t.assert_equal("strings that differ, of " + std::to_string(n_strings), (size_t) 0, n_diff);
    });

    // std::regex overflowed the stack on these
    t.test("long input", [](testing & t) {
        const std::string name(1000000, 'a');
        t.assert_true("not closed", server_decision_escape_special_tokens("<|" + name) == "<|" + name);
        t.assert_true("closed", server_decision_escape_special_tokens("<|" + name + "|>") == escaped(name));
    });
}

static void test_rerank_template(testing & t) {
    struct test_case {
        const char * name;
        std::string tmpl;
        std::string query;
        std::string doc;
        std::string expected;
    };
    const test_case cases[] = {
        {"plain inputs", "Q: {query}\nD: {document}", "query", "doc", "Q: query\nD: doc"},
        {"document placeholder in query", "Q: {query}\nD: {document}", "Explain {document}.", "doc", "Q: Explain {document}.\nD: doc"},
        {"query placeholder in query", "{query}|{document}", "{query}", "doc", "{query}|doc"},
        {"placeholders in both inputs", "{query}|{document}", "{query} {document}", "{query} {document}", "{query} {document}|{query} {document}"},
        {"repeated placeholders", "{query}|{document}|{query}|{document}", "{document}", "doc", "{document}|doc|{document}|doc"},
        {"adjacent reversed placeholders", "{document}{query}", "query", "doc", "docquery"},
        {"query only", "{query}", "{document}", "doc", "{document}"},
        {"document only", "{document}", "query", "{query}", "{query}"},
        {"no placeholders", "fixed", "{document}", "{query}", "fixed"},
        {"unknown and incomplete placeholders", "{unknown}|{query}|{document}|{query", "query", "doc", "{unknown}|query|doc|{query"},
        {"nested braces", "{{query}}|{{document}}", "query", "doc", "{query}|{doc}"},
        {"placeholder formed at boundary", "{query}ument}", "{doc", "doc", "{document}"},
        {"empty inputs", "Q: {query}\nD: {document}", "", "", "Q: \nD: "},
        {"empty template", "", "query", "doc", ""},
    };
    for (const auto & test : cases) {
        t.assert_equal(test.name, test.expected, format_rerank_template(test.tmpl, test.query, test.doc));
    }
}

//
// server_decision_context::format_answer, 2 class scores (minicpm-ocr-jev)
//

static void test_decision_class_scores(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    const server_decision_question choice = {"q", SERVER_DECISION_QUESTION_CHOICE, json(), {{"0", json()}, {"1", json()}}};
    const server_decision_question noul   = {"q", SERVER_DECISION_QUESTION_NOUL,   json(), {{"false", json()}, {"true", json()}}};

    const std::vector<std::pair<float, float>> cases = {
        {0.0f, 0.0f}, {-1.5f, 2.25f}, {3.0f, -0.5f}, {80.0f, -80.0f}, {1000.0f, 1001.0f},
    };
    for (const auto & [z0, z1] : cases) {
        const double p1  = 1.0 / (1.0 + std::exp((double) z0 - (double) z1));
        const json   a   = ctx.format_answer(choice, {{z0, z1}});
        const double ap0 = a.at("probabilities").at("0").get<double>();
        const double ap1 = a.at("probabilities").at("1").get<double>();
        t.assert_true("p1", std::fabs(ap1 - p1) <= 1e-6);
        t.assert_true("sum", std::fabs(ap0 + ap1 - 1.0) <= 1e-9);
        // a tie picks the first class
        t.assert_equal("choice", std::string(z1 > z0 ? "1" : "0"), a.at("choice").get<std::string>());
        t.assert_true("confidence", std::fabs(a.at("confidence").get<double>() - (2.0 * std::max(ap0, ap1) - 1.0)) <= 1e-9);

        const json n = ctx.format_answer(noul, {{z0, z1}});
        t.assert_true("noul is p1", n.at("noul").get<double>() == ap1);
    }

    for (const float bad : {std::nanf(""), INFINITY}) {
        bool thrown = false;
        try {
            ctx.format_answer(choice, {{bad, 0.0f}});
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("nan or +inf", thrown);
    }
}

//
// server_decision_context::parse_questions / parse_state, the request checks of minicpm-ocr-jev
//

static void test_decision_ocr_jev_validation(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_MINICPM_OCR_JEV;

    // only base64-decoded, the image itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";

    const json choice = {
        {"type",     "choice"},
        {"criteria", json{{"0", nullptr}, {"1", nullptr}}},
    };
    const auto questions_of = [](const json & question) {
        return json{{"state", "some OCR text"}, {"questions", json{{"q", question}}}};
    };
    const auto files_of = [&](size_t n) {
        json files = json::array();
        for (size_t i = 0; i < n; i++) {
            files.push_back(image);
        }
        return json{{"state", "some OCR text"}, {"files", files}};
    };

    const auto reject_questions = [&](const char * name, const json & body, const std::string & expected) {
        std::string error;
        try {
            ctx.parse_questions(body, false);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };
    const auto reject_state = [&](const char * name, const json & body, const std::string & expected) {
        std::vector<raw_buffer> files;
        std::string error;
        try {
            ctx.parse_state(body, files);
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        t.assert_true(std::string(name) + ": " + error, error.find(expected) != std::string::npos);
    };

    reject_state("state is text", {{"state", 42}}, "\"state\" must be the OCR text");

    // one fixed question, no instructions
    reject_questions("one question", {{"state", "x"}, {"questions", json{{"a", choice}, {"b", choice}}}},
        "answers exactly one question");
    reject_questions("no instructions",
        questions_of(json{{"type", "choice"}, {"instructions", "judge it"}, {"criteria", json{{"0", nullptr}, {"1", nullptr}}}}),
        "\"instructions\" is not used by this model");

    // the classes are fixed, so are the criteria
    reject_questions("criteria are the classes",
        questions_of(json{{"type", "choice"}, {"criteria", json{{"yes", nullptr}, {"no", nullptr}}}}),
        "\"criteria\" must be {\"0\": null, \"1\": null}");
    reject_questions("noul without criteria",
        questions_of(json{{"type", "noul"}, {"criteria", json{{"false", "no"}, {"true", "yes"}}}}),
        "\"criteria\" is not supported for a noul question");
    reject_questions("choice or noul only",
        questions_of(json{{"type", "score"}, {"criteria", json::array({"low", "high"})}}),
        "only choice and noul questions are supported");

    // the prompt has the original image, then the one rendered from the OCR text
    reject_state("two images", files_of(1), "this model needs exactly 2 images");
    reject_state("two images, three given", files_of(3), "this model needs exactly 2 images");
}

// server_decision_context::parse_state: "images" and "audio" are aliases of "files"
//

static void test_decision_media_fields(testing & t) {
    server_decision_context ctx;
    ctx.type = COMMON_DECISION_TYPE_CLEF_OMNI;

    // only base64-decoded, the media itself is not parsed here
    const std::string image = "data:image/png;base64,AAAA";
    const std::string audio = "data:audio/wav;base64,AQID";

    std::vector<raw_buffer> files;
    ctx.parse_state({{"state", "x"}, {"audio", json::array({audio})}}, files);
    t.assert_equal("audio is read", (size_t) 1, files.size());
    t.assert_true("audio content", files[0] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"files", json::array({image})}, {"images", json::array({image})}, {"audio", json::array({audio})}}, files);
    t.assert_equal("all fields are read", (size_t) 3, files.size());
    t.assert_true("audio after files and images", files[2] == raw_buffer({1, 2, 3}));

    files.clear();
    ctx.parse_state({{"state", "x"}, {"audio", nullptr}}, files);
    t.assert_true("null audio", files.empty());

    std::string error;
    try {
        ctx.parse_state({{"state", "x"}, {"audio", audio}}, files);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("audio must be an array: " + error, error.find("\"audio\" must be an array") != std::string::npos);
}

// server_decision_context: the recursive functions stop at RECURSIVE_LIMIT
//

static void test_decision_depth(testing & t) {
    const auto prepare = [](size_t depth) {
        server_decision_context ctx;
        ctx.type = COMMON_DECISION_TYPE_H2O_LIGHTNING; // the state goes through decision_py_dump
        std::string error;
        try {
            ctx.prepare_state(json::parse(std::string(depth, '[') + std::string(depth, ']')));
        } catch (const std::invalid_argument & e) {
            error = e.what();
        }
        return error;
    };
    t.test("state at the limit", [&](testing & t) {
        const std::string error = prepare(128);
        t.assert_true("accepted: " + error, error.empty());
    });
    t.test("deep state", [&](testing & t) {
        const std::string error = prepare(1000);
        t.assert_true("rejected as nested: " + error, error.find("nested more than 128 levels deep") != std::string::npos);
    });
}

//
// server_decision_context: the joint head reads media grouped by kind (images, then audio, then video)
//

static std::vector<uint8_t> make_wav_16khz(size_t n_samples) {
    std::vector<uint8_t> b(44 + 2 * n_samples, 0);
    const auto put32 = [&](size_t o, uint32_t v) { b[o] = v; b[o + 1] = v >> 8; b[o + 2] = v >> 16; b[o + 3] = v >> 24; };
    const auto put16 = [&](size_t o, uint16_t v) { b[o] = v; b[o + 1] = v >> 8; };
    memcpy(b.data(),      "RIFF", 4);
    put32(4,  36 + (uint32_t) (2 * n_samples));
    memcpy(b.data() +  8, "WAVEfmt ", 8);
    put32(16, 16);             // fmt chunk size
    put16(20, 1);              // PCM
    put16(22, 1);              // channels
    put32(24, 16000);          // sample rate
    put32(28, 16000 * 2);      // byte rate
    put16(32, 2);              // block align
    put16(34, 16);             // bits per sample
    memcpy(b.data() + 36, "data", 4);
    put32(40, (uint32_t) (2 * n_samples));
    return b;
}

static void test_decision_media_order(testing & t) {
    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();

    const std::vector<uint8_t> png = { // a 1x1 grayscale PNG
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
        0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x00, 0x00, 0x00, 0x00, 0x3a, 0x7e, 0x9b,
        0x55, 0x00, 0x00, 0x00, 0x0a, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00,
        0x02, 0x00, 0x01, 0x48, 0xaf, 0xa4, 0x71, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae,
        0x42, 0x60, 0x82,
    };
    const raw_buffer image   = png;
    const raw_buffer audio_a = make_wav_16khz(16);
    const raw_buffer audio_b = make_wav_16khz(32);

    // the detector recognizes the buffers, so the test exercises the real grouping
    mtmd_helper_media_meta meta;
    t.assert_true("image detected", mtmd_helper_get_media_meta(image.data(),   image.size(),   opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_IMAGE);
    t.assert_true("audio detected", mtmd_helper_get_media_meta(audio_a.data(), audio_a.size(), opt, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_AUDIO);

    // images come first even when the request lists audio first
    const std::vector<raw_buffer> grouped = decision_order_media({audio_a, image}, opt);
    t.assert_equal("count", (size_t) 2, grouped.size());
    t.assert_true("image first", grouped[0] == image);
    t.assert_true("audio last",  grouped[1] == audio_a);

    // the order within a kind is kept
    const std::vector<raw_buffer> stable = decision_order_media({audio_b, image, audio_a}, opt);
    t.assert_equal("stable count", (size_t) 3, stable.size());
    t.assert_true("stable image first", stable[0] == image);
    t.assert_true("stable audio order", stable[1] == audio_b && stable[2] == audio_a);

    // a decoder that reads any buffer as a video, the built-in one needs ffmpeg
    static int decoder_state = 0;
    mtmd_helper_video_decoder decoder = {};
    decoder.open = [](void *, const char *, const unsigned char *, size_t, mtmd_helper_video_stream_info * info) -> void * {
        *info = {16, 16, 2.0f, 4, 2.0f, 0, 0};
        return &decoder_state;
    };
    decoder.read_frame = [](void *, unsigned char *, uint32_t, uint32_t) { return false; };
    decoder.close      = [](void *) {};

    mtmd_helper_init_opt opt_video = opt;
    opt_video.video_params.decoder = &decoder;

    const raw_buffer video = {'v', 'i', 'd', 'e', 'o'};
    t.assert_true("video detected", mtmd_helper_get_media_meta(video.data(), video.size(), opt_video, &meta) == 0 && meta.type == MTMD_HELPER_MEDIA_TYPE_VIDEO);

    const std::vector<raw_buffer> with_video = decision_order_media({video, audio_a, image}, opt_video);
    t.assert_true("video last", with_video.size() == 3 && with_video[0] == image && with_video[1] == audio_a && with_video[2] == video);

    // cloudflare-clef-omni
    std::string error;
    try {
        decision_order_media({image, video}, opt_video, false);
    } catch (const std::invalid_argument & e) {
        error = e.what();
    }
    t.assert_true("video rejected: " + error, error.find("video input is not supported") != std::string::npos);
    t.assert_equal("no video, nothing rejected", (size_t) 2, decision_order_media({audio_a, image}, opt_video, false).size());
}

// DRY sequence breakers
//

static void test_dry_sequence_breakers(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["dry_sequence_breakers"] = json::array({"ab", "ab", "cd", "ab"});
        const auto params = eval(data);
        const std::vector<std::string> expected = {"ab", "cd"};
        t.assert_true("duplicates removed, order kept", params.sampling.dry_sequence_breakers == expected);
    }

    {
        std::vector<std::string> many;
        for (int i = 0; i <= LLAMA_DRY_MAX_SEQ_BREAKERS; ++i) {
            many.push_back("b" + std::to_string(i));
        }
        json data;
        data["dry_sequence_breakers"] = many;

        bool thrown = false;
        try {
            eval(data);
        } catch (const std::exception &) {
            thrown = true;
        }
        t.assert_true("more than the cap is rejected", thrown);
    }
}

static void test_stop_strings(testing & t) {
    common_params params_base;

    const auto eval = [&](const json & data) {
        return server_schema::eval_llama_cmpl_schema(nullptr, params_base, {}, data);
    };

    {
        json data;
        data["stop"] = "";
        t.assert_true("empty string is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({""});
        t.assert_true("empty string in array is ignored", eval(data).antiprompt.empty());
    }

    {
        json data;
        data["stop"] = json::array({"", "zzz"});
        const std::vector<std::string> expected = {"zzz"};
        t.assert_true("only non-empty strings are kept", eval(data).antiprompt == expected);
    }

    {
        params_base.antiprompt = {"User:"};
        json data;
        data["stop"] = json::array({""});
        const std::vector<std::string> expected = {"User:"};
        t.assert_true("falls back to CLI defaults", eval(data).antiprompt == expected);
    }
}

//
// glob_match
//

static void test_glob_match(testing & t) {
    t.test("patterns", [](testing & t) {
        t.assert_true("literal", glob_match("src/main.cpp", "src/main.cpp"));
        t.assert_true("star", glob_match("src/*.cpp", "src/main.cpp"));
        t.assert_true("star stops at /", !glob_match("*.cpp", "src/main.cpp"));
        t.assert_true("double star", glob_match("**/*.cpp", "a/b/c/main.cpp"));
        t.assert_true("double star at end", glob_match("src/**", "src/a/b"));
        t.assert_true("question mark", glob_match("ma?n.cpp", "main.cpp"));
        t.assert_true("question mark not /", !glob_match("a?b", "a/b"));
        t.assert_true("class", glob_match("[a-c]x", "bx"));
        t.assert_true("negated class", !glob_match("[!a-c]x", "bx"));
        t.assert_true("unclosed class", glob_match("[ab", "[ab"));
        t.assert_true("mismatch", !glob_match("main.cpp", "main.c"));
    });
    t.test("long input", [](testing & t) {
        const std::string path(100000, 'a');
        t.assert_true("long literal", glob_match(path, path));
        t.assert_true("long path", glob_match("**", path));
        t.assert_true("too many wildcards", !glob_match(std::string(1000, '*'), "a"));
    });
}

//
// OpenAI speech API
//

static void test_speech_convert(testing & t) {
    const json base = {{"model", "tts"}, {"input", "Hello"}, {"voice", "alba"}};

    auto with = [&](const char * key, const json & value) {
        json body = base;
        body[key] = value;
        return body;
    };
    auto rejected = [&](const char * key, const json & value) {
        try {
            convert_speech_to_tts(with(key, value));
        } catch (const std::invalid_argument &) {
            return true;
        }
        return false;
    };

    // defaults
    json out = convert_speech_to_tts(base);
    t.assert_equal("input kept",        std::string("Hello"), out.at("input").get<std::string>());
    t.assert_equal("voice kept",        std::string("alba"),  out.at("voice").get<std::string>());
    t.assert_equal("default format",    std::string("wav"),   out.at("response_format").get<std::string>());
    t.assert_true ("no stream",         !out.contains("stream"));

    // response_format
    out = convert_speech_to_tts(with("response_format", "wav"));
    t.assert_equal("wav",               std::string("wav"),   out.at("response_format").get<std::string>());
    out = convert_speech_to_tts(with("response_format", "pcm"));
    t.assert_equal("pcm is 16-bit",     std::string("pcm16"), out.at("response_format").get<std::string>());
    for (const char * format : {"mp3", "opus", "aac", "flac", "pcm16"}) {
        t.assert_true(std::string("rejects ") + format, rejected("response_format", format));
    }

    // custom voice
    out = convert_speech_to_tts(with("voice", json{{"id", "voice_1234"}}));
    t.assert_equal("voice object",      std::string("voice_1234"), out.at("voice").get<std::string>());

    // stream_format
    out = convert_speech_to_tts(with("stream_format", "audio"));
    t.assert_true ("audio streams",     out.at("stream").get<bool>());
    t.assert_true ("rejects sse",       rejected("stream_format", "sse"));

    // speed is forwarded, the model decides whether it is supported
    out = convert_speech_to_tts(with("speed", 1.5));
    t.assert_equal("speed forwarded",   1.5, out.at("speed").get<double>());

    // instructions are ignored
    t.assert_true ("instructions",      !rejected("instructions", "whisper"));
}

static void test_anthropic_text_content(testing & t) {
    auto convert = [](const char * role, const json & content) {
        return server_chat_convert_anthropic_to_oai({
            {"messages", json::array({{{"role", role}, {"content", content}}})}
        }).at("messages");
    };
    const json cache_control = {{"type", "ephemeral"}, {"ttl", "1h"}};

    t.test("single_text", [&](testing & t) {
        for (const char * role : {"system", "user", "assistant"}) {
            for (const char * text : {"# Environment\nKeep this prefix unchanged.", ""}) {
                json block = {{"type", "text"}, {"text", text}};
                const json expected = convert(role, text);
                t.assert_equal("plain block", expected.dump(), convert(role, json::array({block})).dump());
                block["cache_control"] = cache_control;
                t.assert_equal("cached block", expected.dump(), convert(role, json::array({block})).dump());
            }
        }
    });

    t.test("system_parameter", [&](testing & t) {
        json body = {{"system", "Environment"}, {"messages", json::array({{{"role", "user"}, {"content", "Hello"}}})}};
        const json expected = server_chat_convert_anthropic_to_oai(body);
        body["system"] = json::array({{{"type", "text"}, {"text", "Environment"}, {"cache_control", cache_control}}});
        t.assert_equal("system block", expected.dump(), server_chat_convert_anthropic_to_oai(body).dump());
    });

    t.test("multipart_text", [&](testing & t) {
        const json expected = json::array({
            {{"type", "text"}, {"text", "First"}},
            {{"type", "text"}, {"text", "Second"}}
        });
        json content = expected;
        content[0]["cache_control"] = cache_control;
        content[1]["cache_control"] = cache_control;
        const json messages = convert("user", content);
        t.assert_equal("parts preserved without metadata", expected.dump(), messages.at(0).at("content").dump());
    });

    t.test("image", [&](testing & t) {
        const json image = {{"type", "image"}, {"source", {{"type", "url"}, {"url", "https://example.com/image.png"}}}};
        const json expected_image = {{"type", "image_url"}, {"image_url", {{"url", "https://example.com/image.png"}}}};
        const json text = {{"type", "text"}, {"text", "Describe this"}};
        json cached_text = text;
        cached_text["cache_control"] = cache_control;
        const json messages = convert("user", json::array({cached_text, image}));
        t.assert_equal("text and image preserved", json::array({text, expected_image}).dump(), messages.at(0).at("content").dump());
        const json image_only = convert("user", json::array({image}));
        t.assert_equal("single image stays an array", json::array({expected_image}).dump(), image_only.at(0).at("content").dump());
    });

    t.test("thinking_and_tool_use", [&](testing & t) {
        const json messages = convert("assistant", json::array({
            {{"type", "thinking"}, {"thinking", "Check the weather"}},
            {{"type", "text"}, {"text", "Looking it up"}, {"cache_control", cache_control}},
            {{"type", "tool_use"}, {"id", "call_1"}, {"name", "weather"}, {"input", {{"city", "Chicago"}}}}
        }));
        const json expected = json::array({{
            {"role", "assistant"},
            {"content", "Looking it up"},
            {"reasoning_content", "Check the weather"},
            {"tool_calls", json::array({{
                {"id", "call_1"}, {"type", "function"},
                {"function", {{"name", "weather"}, {"arguments", "{\"city\":\"Chicago\"}"}}}
            }})}
        }});
        t.assert_equal("one assistant message", expected.size(), messages.size());
        for (const char * field : {"role", "content", "reasoning_content", "tool_calls"}) {
            t.assert_equal(field, expected.at(0).at(field).dump(), messages.at(0).at(field).dump());
        }
    });
}

static void test_pcm_f32_to_s16(testing & t) {
    auto sample = [](const std::string & bytes, size_t i) {
        int16_t v;
        memcpy(&v, bytes.data() + i * sizeof(v), sizeof(v));
        return (int) v;
    };

    const std::vector<float> samples = {0.0f, 1.0f, -1.0f, 0.5f, 2.0f, -2.0f};
    const std::string bytes = pcm_f32_to_s16(samples.data(), samples.size());
    t.assert_equal("size",           (size_t) 12, bytes.size());
    t.assert_equal("zero",           0,      sample(bytes, 0));
    t.assert_equal("max",            32767,  sample(bytes, 1));
    t.assert_equal("min",            -32767, sample(bytes, 2));
    t.assert_equal("rounds",         16384,  sample(bytes, 3));
    t.assert_equal("clamps above",   32767,  sample(bytes, 4));
    t.assert_equal("clamps below",   -32767, sample(bytes, 5));
    t.assert_true ("empty",          pcm_f32_to_s16(nullptr, 0).empty());
}

static void test_responses_tool_output_items(testing & t, stop_type stop, size_t expected_arguments_done) {
    server_task_result_cmpl_final result{};
    result.oaicompat_msg.role              = "assistant";
    result.oaicompat_msg.reasoning_content = "Choose the tools.";
    result.oaicompat_msg.content           = "Checking.";
    const char * clock_args = stop == STOP_TYPE_LIMIT_TOKEN ? "{\"zone\":" : "{}";
    result.oaicompat_msg.tool_calls = {
        {"weather", "{\"city\":\"Paris\"}", "weather_id"},
        {"clock",   clock_args,             "clock_id"},
    };
    result.stop = stop;

    const json events = result.to_json_oaicompat_resp_stream();
    const json & terminal = events.at(events.size() - 1);
    const char * terminal_type = stop == STOP_TYPE_LIMIT_TOKEN ? "response.incomplete" : "response.completed";
    t.assert_true("response ends last", terminal.at("event") == terminal_type);
    const json & output = terminal.at("data").at("response").at("output");

    size_t count = 0;
    size_t arguments_done = 0;
    for (size_t i = 0; i < events.size(); ++i) {
        const auto & event = events[i];
        if (event.at("event") == "response.function_call_arguments.done") {
            ++arguments_done;
        }
        if (event.at("event") != "response.output_item.done") {
            continue;
        }
        const json & data = event.at("data");
        const json & item = data.at("item");
        if (item.at("type") != "function_call") {
            continue;
        }
        const auto & call = result.oaicompat_msg.tool_calls.at(count);
        const size_t index = 2 + count; // Reasoning and text already occupy two output slots.
        // The index is in the whole response, not just the list of tool calls.
        t.assert_equal("index", index, data.at("output_index").get<size_t>());
        // Associate each call with its own item and argument payload, in call order.
        t.assert_true("item id", item.at("id") == "fc_" + call.id);
        t.assert_true("arguments", item.at("arguments") == call.arguments);
        // The event and terminal response must describe the same item at that index.
        t.assert_true("same final item", item == output.at(index));
        const bool call_completed = count < expected_arguments_done;
        t.assert_true("tool item status", item.at("status") == (call_completed ? "completed" : "incomplete"));
        const bool has_arguments_done = i > 0 && events.at(i - 1).at("event") == "response.function_call_arguments.done";
        if (call_completed && t.assert_true("arguments done before item done", has_arguments_done)) {
            const auto & args = events.at(i - 1).at("data");
            t.assert_true("arguments event type", args.at("type") == "response.function_call_arguments.done");
            t.assert_true("arguments item id", args.at("item_id") == item.at("id"));
            t.assert_true("arguments output index", args.at("output_index") == data.at("output_index"));
            t.assert_true("final arguments", args.at("arguments") == call.arguments);
        }
        ++count;
    }
    // A truncated call still has an output item, but no arguments.done event.
    t.assert_equal("one done event per tool call", result.oaicompat_msg.tool_calls.size(), count);
    t.assert_equal("one arguments done per completed call", expected_arguments_done, arguments_done);
}

static void test_responses_truncated_item_status(testing & t) {
    for (const std::string last_type : {"reasoning", "message", "function_call"}) {
        t.test(last_type, [&](testing & t) {
            server_task_result_cmpl_final result{};
            result.stop = STOP_TYPE_LIMIT_TOKEN;
            result.oaicompat_msg.role = "assistant";
            if (last_type == "reasoning" || last_type == "function_call") {
                result.oaicompat_msg.reasoning_content = "Thinking.";
            }
            if (last_type != "reasoning") {
                result.oaicompat_msg.content = "Checking.";
            }
            if (last_type == "function_call") {
                result.oaicompat_msg.tool_calls = {{"clock", "{\"zone\":", "clock_id"}};
            }

            const auto response = result.to_json_oaicompat_resp();
            const auto events = result.to_json_oaicompat_resp_stream();
            const auto & terminal = events.back();
            const auto & output = response.at("output");
            const auto & streamed = terminal.at("data").at("response").at("output");
            const std::vector<std::string> types = last_type == "function_call"
                ? std::vector<std::string>{"reasoning", "message", "function_call"}
                : std::vector<std::string>{last_type};
            t.assert_true("JSON incomplete", response.at("status") == "incomplete");
            t.assert_true("SSE incomplete", terminal.at("event") == "response.incomplete");
            t.assert_equal("JSON item count", types.size(), output.size());
            t.assert_equal("SSE item count", types.size(), streamed.size());
            for (size_t i = 0; i < types.size(); ++i) {
                const char * status = i + 1 == types.size() ? "incomplete" : "completed";
                t.assert_true("JSON item type", output.at(i).at("type") == types[i]);
                t.assert_true("SSE item type", streamed.at(i).at("type") == types[i]);
                t.assert_true("JSON item status", output.at(i).at("status") == status);
                t.assert_true("SSE item status", streamed.at(i).at("status") == status);
            }
        });
    }
}

static void test_responses_time_limit(testing & t) {
    server_task_result_cmpl_final result{};
    result.stop = STOP_TYPE_LIMIT_TIME;

    // Verify the wire mapping without depending on a real-time deadline during generation.
    const auto   response = result.to_json_oaicompat_resp();
    const auto   events   = result.to_json_oaicompat_resp_stream();
    const auto & terminal = events.back();
    const auto & streamed = terminal.at("data").at("response");
    t.assert_true("JSON incomplete", response.at("status") == "incomplete");
    t.assert_true("JSON time limit", response.at("incomplete_details").at("reason") == "time_limit");
    t.assert_true("SSE incomplete event", terminal.at("event") == "response.incomplete");
    t.assert_true("SSE matching status", streamed.at("status") == response.at("status"));
    t.assert_true("SSE matching reason", streamed.at("incomplete_details") == response.at("incomplete_details"));
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("server_tokens",                   test_server_tokens);
    t.test("utf8",                            test_utf8);
    t.test("sse",                             test_sse);
    t.test("json_helpers",                    test_json_helpers);
    t.test("lora_helpers",                    test_lora_helpers);
    t.test("server_prompt_reuse",             test_server_prompt_reuse);
    t.test("server_pipe",                     test_server_pipe);
    t.test("server_response_terminate",       test_server_response_terminate);
    t.test("decision_escape",                 test_decision_escape);
    t.test("rerank_template",                 test_rerank_template);
    t.test("decision_class_scores",           test_decision_class_scores);
    t.test("decision_ocr_jev_validation",     test_decision_ocr_jev_validation);
    t.test("decision_media_fields",           test_decision_media_fields);
    t.test("decision_depth",                  test_decision_depth);
    t.test("decision_media_order",            test_decision_media_order);
    t.test("glob_match",                      test_glob_match);
    t.test("dry_sequence_breakers",           test_dry_sequence_breakers);
    t.test("stop_strings",                    test_stop_strings);
    t.test("speech_convert",                  test_speech_convert);
    t.test("anthropic_text_content",          test_anthropic_text_content);
    t.test("dynamic KV precision and rollback", [&](testing & t) {
        llama_turn_rows rows;
        auto select = [&](std::vector<uint32_t> indices, size_t past) {
            return rows.refresh(std::make_shared<const std::vector<uint32_t>>(indices), past, true);
        };
        const int32_t pos[] = {0, 1, 2};
        const int64_t idx[] = {2, 0, 1};
        const float values[] = {1.125f, -0.5f, 0.333f, 4.0f, 0.75f, 2.0f};
        ggml_fp16_t original[6];
        ggml_fp32_to_fp16_row(values, original, 6);
        select({0}, 0);
        rows.capture(pos, idx, reinterpret_cast<const char *>(values), 2*sizeof(float), 3, 2);
        ggml_fp16_t out[6] = {};
        rows.overlay(out, 3);
        t.assert_true("position maps to physical cell", out[4] == original[0] && out[5] == original[1]);
        t.assert_equal("promoted rows", size_t(2), select({1, 2}, 3));
        std::fill_n(out, 6, ggml_fp16_t{});
        rows.overlay(out, 3);
        t.assert_true("bit-exact archived values", std::equal(out, out + 4, original + 2));
        t.assert_true("demotion leaves quantized base intact", out[4] == 0 && out[5] == 0);
        t.assert_equal("retain hot row", size_t(0), select({1}, 3));
        t.assert_equal("rollback invalidates tail", size_t(0), select({2}, 2));
        std::fill_n(out, 6, ggml_fp16_t{});
        rows.overlay(out, 3);
        t.assert_true("no stale restore", out[2] == 0 && out[3] == 0);
        rows.capture(pos + 2, idx + 2, reinterpret_cast<const char *>(values), 2*sizeof(float), 1, 2);
        select({}, 3);
        t.assert_equal("edited row archived", size_t(1), select({2}, 3));
        rows.overlay(out, 3);
        t.assert_true("edited row replaces old values", out[2] == original[0] && out[3] == original[1]);
        select({}, 0);
        t.assert_true("reset discards archive", !rows.file && rows.cells.empty());
    });
    t.test("matched history rows", [&](testing & t) {
        const std::string rendered = "Xred|yes|blue|tan|red fox|ok|red fox?|tool";
        std::vector<size_t> ends;
        for (size_t i = 1; i <= rendered.size(); ++i) {
            ends.push_back(i);
        }
        std::vector<server_turn_message> history = {
            {"user", "red"}, {"assistant", "yes"}, {"user", "blue"}, {"assistant", "tan"},
            {"user", "red fox"}, {"assistant", "ok"}, {"user", "red fox?"}, {"tool", "tool"},
        };
        const std::vector<uint32_t> best = {18,19,20,21,22,23,24,26,27};
        const std::vector<uint32_t> both = {1,2,3,5,6,7,18,19,20,21,22,23,24,26,27};
        t.assert_true("highest scoring complete pair", server_match_turn_rows(rendered, ends, history, 9, nullptr, false) == best);
        t.assert_true("disjoint matches in place", server_match_turn_rows(rendered, ends, history, 15, nullptr, false) == both);
        t.assert_true("no partial pair", server_match_turn_rows(rendered, ends, history, 5, nullptr, false).empty());
        t.assert_true("unmatched active tool stays quantized",
                server_match_turn_rows(rendered, ends, history, 12, nullptr, false) == best);
        const auto pinned = server_match_turn_rows(rendered, ends, history, 0);
        t.assert_true("latest user outside budget", pinned == std::vector<uint32_t>({29,30,31,32,33,34,35,36}));
        auto capped = pinned;
        capped.insert(capped.end(), best.begin(), best.end());
        std::sort(capped.begin(), capped.end());
        t.assert_true("total cap includes pinned rows and exact fit",
                server_match_turn_rows(rendered, ends, history, 2048, nullptr, true, 17) == capped);
        t.assert_true("cap drops overflowing entry and stops before smaller lower-ranked entry",
                server_match_turn_rows(rendered, ends, history, 2048, nullptr, true, 16) == pinned);
        t.assert_true("cap ignores legacy history budget",
                server_match_turn_rows(rendered, ends, history, 0, nullptr, true, 17) == capped);
        bool cap_rejected = false;
        try {
            server_match_turn_rows(rendered, ends, history, 2048, nullptr, true, 7);
        } catch (const std::invalid_argument &) {
            cap_rejected = true;
        }
        t.assert_true("cap below mandatory rows rejected", cap_rejected);
        size_t pinned_count = 0;
        t.assert_true("dynamic cap and overall context bound are separate",
                server_match_turn_rows(rendered, ends, history, 2048, nullptr, true, 17,
                        rendered.size(), &pinned_count) == capped);
        t.assert_equal("pinned rows counted separately", pinned.size(), pinned_count);
        t.assert_true("large dynamic cap cannot select more than the logical context",
                server_match_turn_rows(rendered, ends, history, 2048, nullptr, true, 1000,
                        rendered.size()).size() <= rendered.size());
        bool context_rejected = false;
        try {
            server_match_turn_rows(rendered, ends, history, 2048, nullptr, true, 1000, rendered.size() - 1);
        } catch (const std::invalid_argument &) {
            context_rejected = true;
        }
        t.assert_true("oversized logical prompt rejected independently of dynamic cap", context_rejected);
        history[6].text = "missing";
        t.assert_true("template mismatch", server_match_turn_rows(rendered, ends, history, 15, nullptr, false).empty());
    });
    t.test("matched agent segments", [&](testing & t) {
        using messages = std::vector<server_turn_message>;
        const auto pick = [](const messages & history, size_t budget = 256) {
            std::string text;
            for (const auto & m : history) {
                text += "|" + m.text;
            }
            std::vector<size_t> ends;
            for (size_t i = 1; i <= text.size(); ++i) {
                ends.push_back(i);
            }
            std::string result;
            for (auto pos : server_match_turn_rows(text, ends, history, budget, nullptr, false)) {
                result += text.at(pos);
            }
            return result;
        };
        messages history = {
            {"user", "start"}, {"assistant", ""},
            {"tool", "violet", "scan"}, {"assistant", "first"},
            {"tool", "gold", "read"}, {"assistant", "second"},
            {"user", "read gold"},
        };
        t.assert_equal("tool with following output", std::string("goldsecond"), pick(history));
        history.back().text = "second";
        t.assert_equal("reply-only match", std::string("goldsecond"), pick(history));
        history.back().text = "scan";
        t.assert_equal("call metadata selects result", std::string("violetfirst"), pick(history));
        history.back().text = "gold violet scan";
        t.assert_equal("highest overlap first", std::string("violetfirst"), pick(history, 11));
        t.assert_equal("disjoint slots in causal order", std::string("violetfirstgoldsecond"), pick(history));
        history.back().text = "nothing";
        t.assert_true("no overlap", pick(history).empty());
        messages docs = {
            {"user", "start<document id='a'>violet</document><document>gold</document>"},
            {"assistant", "report"}, {"user", "gold"},
        };
        t.assert_equal("one document", std::string("goldreport"), pick(docs));
        t.assert_true("no truncated reply", pick(docs, 9).empty());
        docs.back().text = "gold violet";
        t.assert_equal("shared reply counted once", std::string("violetgoldreport"), pick(docs, 16));
        docs.back().text = "gold <document>violet</document>";
        t.assert_equal("document excluded from query", std::string("goldreport"), pick(docs));
        t.assert_equal("parallel tool results", std::string("redblueanswer"),
                pick({{"user","before"},{"tool","red"},{"tool","blue"},{"assistant","answer"},{"user","red blue"}}, 13));
        t.assert_equal("current tool result", std::string("status"),
                pick({{"user","status"},{"assistant",""},{"tool","status"}}));
        t.assert_true("never cross a user boundary",
                pick({{"user","before"},{"tool","gold"},{"user","gold"},{"assistant","later"},{"user","unrelated"}}).empty());
    });
    t.test("pcm_f32_to_s16",                  test_pcm_f32_to_s16);
    t.test("responses_tool_output_items",     [](testing & t) { test_responses_tool_output_items(t, STOP_TYPE_EOS, 2); });
    t.test("responses_truncated_tool",        [](testing & t) { test_responses_tool_output_items(t, STOP_TYPE_LIMIT_TOKEN, 1); });
    t.test("responses_truncated_item_status", test_responses_truncated_item_status);
    t.test("responses_time_limit",            test_responses_time_limit);
    t.test("prefix_hashes", test_server_tokens_prefix_hashes);
    t.test("server_prompt_cache_disk", test_server_prompt_cache_disk);
    t.test("disk_session_window", test_disk_session_window);

    return t.summary();
}
