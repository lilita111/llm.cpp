#pragma once

#include "server-common.h"
#include "server-task.h"

#include "file-lock.h"

#include <filesystem>
#include <list>
#include <memory>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    // some tokens were processed with a lora config other than the one at startup
    bool lora_changed = false;

    void clear() {
        tokens.clear();
        checkpoints.clear();
        lora_changed = false;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
            lora_changed,
        };
    }

    // Keep the initial rollback anchor and the most recent checkpoints.
    // Never discard the oldest checkpoint merely because the conversation grew.
    void trim_checkpoints(size_t limit) {
        if (!limit) {
            checkpoints.clear();
            return;
        }
        while (checkpoints.size() > limit) {
            if (limit == 1) {
                checkpoints.pop_back();
            } else {
                auto it = checkpoints.begin();
                checkpoints.erase(++it);
            }
        }
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // non-empty when the state was restored from a disk entry: saving replaces that entry
    std::string disk_from;

    // human-readable config the state was saved with, empty for older files
    std::string saved_config;

    // the state was already applied to the target context via direct attention
    bool da_applied = false;

    // An independently restorable root must survive a fully matching extension.
    bool system_anchor = false;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// model-{id hash}/{config}/{compat}-{prompt hash}.cache; older layouts are indexed recursively
// file: header | hash chain | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string model_code; // empty for a legacy file in the root
    std::string quant;      // empty for an unsorted file directly under the model folder
    std::string config_dir; // flattened writer configuration, including weight quant
    std::string name;
    std::string indexed_path; // actual relative path for arbitrary legacy layouts

    // the file was saved under another compat key, used only as a fallback
    bool foreign = false;

    // the stored config cannot produce a state for this server (e.g. other slots/draft), never selected
    bool incompatible = false;

    // config line of version 2 files, read from the file trailer at scan time
    std::string saved_config;

    // section sizes from the header, read at scan time for diagnostics
    uint32_t version = 0;
    uint64_t n_checkpoints = 0;
    uint64_t size_main = 0;
    uint64_t size_drft = 0;
    uint64_t size_checkpoints = 0;
    uintmax_t size_allocated = 0;
    bool has_skip_marker = false;

    size_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // only eligible files have hashes loaded; other files count toward the size limit
    size_t n_tokens = 0;

    server_tokens::prefix_hash hash = {}; // of the whole prompt
    std::vector<server_tokens::prefix_hash> hashes;

    std::string rel_path() const {
        if (!indexed_path.empty()) {
            return indexed_path;
        }
        std::string p;
        if (!model_code.empty()) {
            p += model_code + "/";
        }
        if (!config_dir.empty()) {
            p += config_dir + "/";
        }
        return p + name;
    }
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // quant: writer's storage label, not a lookup filter
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, const std::string & quant, size_t limit_size, bool has_mtmd,
                             const std::string & model_id, bool per_model, bool force_read, const std::string & config,
                             const std::vector<std::string> & force_files = {}, bool log_startup = false, bool force_mtp_off = false);

    const std::string & get_model_code() const { return model_code; }

    // the config this server was started with, written into new files and shown on restore mismatches
    const std::string & get_config() const { return config; }

    bool get_force_mtp_off() const { return force_mtp_off; }

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    size_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // keeps the saved prompts that are a prefix of this one, removes the oldest files if over the limit
    // written_key (optional): key of the entry the state was written to, for lineage tracking
    bool save(const server_prompt_cache_state & state, std::string * written_key = nullptr);

    // loads the saved prompt that shares the longest prefix with the tokens
    // n_prefix_min: the saved prompt must share more tokens than this
    // n_tokens_max: longer saved prompts are skipped
    // src_key (optional): key of the entry the state was read from, for lineage tracking
    // load_draft: false skips the draft state and checkpoint draft blobs on disk
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state,
              std::string * size_on_disk = nullptr, std::string * src_key = nullptr, bool load_draft = true,
              llama_context * ctx_tgt = nullptr, int32_t id_slot = 0, llama_context * empty_slot = nullptr,
              const std::vector<std::string> * excluded = nullptr, bool checkpoint_aware = false,
              const std::string & prompt_key = "");

    bool save_reference(const std::string & key, const std::string & target);
    std::string read_reference(const std::string & key) const;

    // all eligible entries sharing a prefix with tokens, longest match first
    std::vector<server_prompt_cache_disk_entry> find_candidates(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max) const;

    // direct attention budget in bytes, derived from available physical RAM
    size_t get_da_budget_bytes() const;

    // hash-only check against the last index state: does any entry match more than n_prefix_min tokens
    bool has_better(const server_tokens & tokens, size_t n_prefix_min) const;

    // is the exact state already on disk, key (optional) is the entry it lives under
    bool has_exact(const server_tokens & tokens, std::string * key = nullptr) const;

    // marks the entry as unusable for this process, the file stays on disk
    void quarantine(const std::string & key);

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    void lcp_index(const std::string & model_id) const;

    // removes the entry with this key, the file included; used to replace restored prefixes in place
    bool remove_by_key(const std::string & key);

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their hashes, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max,
                              const std::vector<std::string> * excluded = nullptr, bool checkpoint_aware = false);

    // a file that cannot be read is removed
    bool read(entry_list::iterator it, server_prompt_cache_state & state, bool load_draft);

    // stream an oversize prefix from disk, keeping only the sink, relevant middle blocks and tail in attention KV
    bool read_da(entry_list::iterator it, llama_context * ctx_tgt, int32_t id_slot, const server_tokens & tokens_new,
                 server_prompt_cache_state & state, std::string * size_on_disk);

    bool remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    std::filesystem::path dir;
    std::string model_code;
    std::string compat;
    std::string quant;
    std::string config;
    std::string config_dir;
    std::vector<std::string> force_files; // loaded on demand, bypassing the index and the guards
    size_t limit_size;
    bool has_mtmd;
    bool force_read;
    bool force_mtp_off = false;

    // oldest first
    entry_list entries;

    common_file_lock lock;

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params);

// shared cache compatibility label; foreign labels are eligible
std::string server_prompt_cache_disk_compat_shared(const llama_model * model, const common_params & params);

struct server_prompt_cache {
    bool dynamic_kv = false;
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;
    // disk files share the startup lora config in their compatibility key
    std::vector<common_adapter_lora_info> disk_lora;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp,
            bool checkpoint_aware = false, llama_pos live_pos_min = -1) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // is the exact state already durable on disk (lora must match)
    bool on_disk_exact(const server_prompt & state, std::string * key = nullptr) const {
        return disk && !state.lora_changed && are_lora_equal(state.lora, disk_lora) && disk->has_exact(state.tokens, key);
    }

    // restore the best match into slot `id_slot`, skipping disk entries longer than `n_ctx_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot, bool force_read = false, bool * draft_dropped = nullptr, std::string * src_key = nullptr, const std::string & prompt_key = "");

    void update();

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

    // persist a transient state on disk without keeping it in the RAM cache
    // written_key (optional): key the state was written to, for lineage tracking
    bool spill_to_disk(server_prompt_cache_state & state, std::string * written_key = nullptr) {
        if (!disk) {
            return false;
        }
        save_to_disk(state, written_key);
        return true;
    }

private:
    void save_to_disk(server_prompt_cache_state & state, std::string * written_key = nullptr);

    void pop_oldest();
};

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
