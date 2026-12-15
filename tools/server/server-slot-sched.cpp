#include "server-slot-sched.h"

#include "common.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"
#include "../../src/llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <fstream>
#include <map>
#include <optional>
#include <regex>
#include <set>
#include <string_view>
#include <unordered_map>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next || cur.n_tokens > n_prefix) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache_disk
//

namespace fs = std::filesystem;

static const char * FILE_EXT     = ".cache";
static const char * FILE_EXT_TMP = ".tmp";

// of any compat id, other files in the directory are left alone
static const std::regex re_file_name("(system-)?[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("(system-)?[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp");
static const std::regex re_model_code("model-[0-9a-f]{32}");

static bool is_cache_path(const fs::path & path, fs::file_type type) {
    std::error_code ec;
    if (fs::symlink_status(path, ec).type() != type || ec) {
        return false;
    }
#if defined(_WIN32)
    // std::filesystem can report a junction as a regular directory.
    const DWORD attr = GetFileAttributesW(path.c_str());
    return attr != INVALID_FILE_ATTRIBUTES && (attr & FILE_ATTRIBUTE_REPARSE_POINT) == 0;
#else
    return true;
#endif
}

static std::optional<uintmax_t> cache_allocated_bytes(const fs::path & path) {
#if defined(_WIN32)
    const HANDLE file = CreateFileW(path.c_str(), FILE_READ_ATTRIBUTES,
                                   FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                   OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (file != INVALID_HANDLE_VALUE) {
        FILE_STANDARD_INFO info = {};
        const bool ok = GetFileInformationByHandleEx(file, FileStandardInfo, &info, sizeof(info));
        CloseHandle(file);
        if (ok && !info.Directory && info.AllocationSize.QuadPart >= 0) {
            return info.AllocationSize.QuadPart;
        }
    }
#else
    struct stat info = {};
    if (lstat(path.c_str(), &info) == 0 && S_ISREG(info.st_mode) && info.st_blocks >= 0) {
        return uintmax_t(info.st_blocks) * 512;
    }
#endif
    return std::nullopt;
}

struct server_cache_disk_storage {
    uintmax_t logical = 0;
    std::optional<uintmax_t> allocated = 0;

    void add(uintmax_t size, std::optional<uintmax_t> allocation) {
        logical += size;
        if (allocated && allocation) {
            *allocated += *allocation;
        } else {
            allocated.reset();
        }
    }

    std::string describe() const {
        constexpr double gib = 1024.0 * 1024.0 * 1024.0;
        std::string text = allocated
            ? string_format("%.6f GiB allocated (%ju bytes)", *allocated / gib, *allocated)
            : "allocation unavailable";
        if (!allocated || *allocated != logical) {
            text += string_format(", %.6f GiB logical (%ju bytes)", logical / gib, logical);
        }
        return text;
    }
};

// TODO: the lock is held for a whole operation, the reads and writes of the large files included
//       this is simple and correct, but the servers that share the directory wait for each other
struct server_cache_disk_lock {
    common_file_lock & lock;
    const bool acquired;

    server_cache_disk_lock(common_file_lock & lock) : lock(lock), acquired(lock.acquire()) {}

    ~server_cache_disk_lock() {
        lock.close();
    }
};

// on-disk location of a cache entry, unsorted entries have no quant or config folder
static fs::path cache_entry_path(const fs::path & dir, const server_prompt_cache_disk_entry & entry) {
    fs::path p = dir;
    if (!entry.model_code.empty()) {
        p /= entry.model_code;
    }
    if (!entry.quant.empty()) {
        p /= entry.quant;
    }
    if (!entry.config_dir.empty()) {
        p /= entry.config_dir;
    }
    return p / entry.name;
}

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

// drop the file from the page cache, the multi-GB cache blobs must not evict the model weights
static void cache_dontneed(const std::filesystem::path & path) {
#if defined(__linux__)
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd >= 0) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
#else
    (void) path;
#endif
}

static std::string config_marker_id(const std::string & config) {
    return hash_sha256_hex(config.data(), config.size()).substr(0, 16);
}

// extract "key=value" from the stored config line
static std::string config_field(const std::string & config, const char * key) {
    const size_t pos = config.find(key);
    if (pos == std::string::npos) {
        return {};
    }
    const size_t start = pos + strlen(key);
    const size_t end   = config.find(' ', start);
    return config.substr(start, end == std::string::npos ? end : end - start);
}

// the load-bearing fields must match: architecture, kv types, recurrent rollback depth
// draft presence is not checked: unused draft blobs are skipped on read, a missing draft starts cold
static bool config_compatible(const std::string & saved, const std::string & current, bool force_mtp_off = false) {
    if (saved.empty()) {
        return true; // older files carry no config, the runtime quarantine covers them
    }
    // a field missing in an older config line is a wildcard, it cannot speak to the difference
    for (const char * field : {"arch=", "cache_k=", "cache_v=", "rs_seq="}) {
        if (force_mtp_off && strcmp(field, "rs_seq=") == 0 && config_field(current, field) == "0") {
            continue; // rs_replay blobs are converted on load into the non-MTP context
        }
        const std::string val = config_field(saved, field);
        if (!val.empty() && val != config_field(current, field)) {
            return false;
        }
    }
    return true;
}

// Preserve existing folder names, including the original pool layout.
static std::string config_folder_name(const std::string & config) {
    if (config.empty()) {
        return "unknown";
    }
    std::string key;
    for (const char * field : {"arch=", "slots=", "n_ctx=", "kv_unified=", "cache_k=", "cache_v=", "rs_seq="}) {
        key += field;
        key += config_field(config, field);
        key += ' ';
    }
    return string_format("np%s-ctx%s-k%s-v%s-rs%s-%s",
            config_field(config, "slots=").c_str(),
            config_field(config, "n_ctx=").c_str(),
            config_field(config, "cache_k=").c_str(),
            config_field(config, "cache_v=").c_str(),
            config_field(config, "rs_seq=").c_str(),
            config_marker_id(key).substr(0, 8).c_str());
}

// Pool size and layout belong to the writer. Filter by KV types and
// rollback depth here, then check the architecture in the file trailer.
static bool config_folder_matches(const std::string & folder, const std::string & current, bool force_mtp_off) {
    if (current.empty() || folder == "unknown") {
        return folder == config_folder_name(current);
    }
    const std::string types = "-k" + config_field(current, "cache_k=") +
                              "-v" + config_field(current, "cache_v=") + "-rs";
    const auto pos = folder.find(types);
    if (pos == std::string::npos) {
        return false;
    }
    const auto depth = config_field(current, "rs_seq=");
    return (force_mtp_off && depth == "0") || folder.compare(pos + types.size(), depth.size() + 1, depth + "-") == 0;
}

// stable identity of an entry, used for lineage tracking
static std::string cache_entry_key(const server_prompt_cache_disk_entry & entry) {
    return entry.model_code + "/" + entry.quant + "/" + entry.config_dir + "/" + entry.name;
}

static bool split_entry_key(const std::string & key, std::string & code, std::string & quant, std::string & cfg, std::string & name) {
    const auto p1 = key.find('/');
    const auto p2 = key.find('/', p1 + 1);
    const auto p3 = key.find('/', p2 + 1);
    if (p1 == std::string::npos || p2 == std::string::npos) {
        return false;
    }
    code  = key.substr(0, p1);
    quant = key.substr(p1 + 1, p2 - p1 - 1);
    if (p3 == std::string::npos) {
        cfg  = {};
        name = key.substr(p2 + 1);
    } else {
        cfg  = key.substr(p2 + 1, p3 - p2 - 1);
        name = key.substr(p3 + 1);
    }
    return true;
}

// version 1 layout, kept for reading files saved by older builds
struct server_cache_disk_header_v1 {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 1;

    uint64_t n_tokens      = 0;
    uint64_t n_hashes      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included

    server_tokens::prefix_hash hash = {};
};
static_assert(sizeof(server_cache_disk_header_v1) == 96, "unexpected header size");

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 2; // to be increased when the file format changes

    uint64_t n_tokens      = 0;
    uint64_t n_hashes      = 0;
    uint64_t n_checkpoints = 0;

    // in bytes
    uint64_t size_tokens      = 0; // server_tokens::serialize()
    uint64_t size_main        = 0;
    uint64_t size_drft        = 0;
    uint64_t size_checkpoints = 0; // headers included

    // human-readable config that produced the state, empty in version 1 files
    uint64_t size_config = 0;

    server_tokens::prefix_hash hash = {};
};
static_assert(sizeof(server_cache_disk_header) == 104, "unexpected header size");

struct server_cache_disk_checkpoint {
    int64_t n_tokens = 0;
    int32_t pos_min  = 0;
    int32_t pos_max  = 0;

    // in bytes
    uint64_t size_tgt  = 0;
    uint64_t size_dft  = 0;
    uint64_t size_spec = 0;
};
static_assert(sizeof(server_cache_disk_checkpoint) == 40, "unexpected checkpoint header size");

static std::string server_prompt_cache_id(const server_tokens::prefix_hash & hash) {
    static const char hex[] = "0123456789abcdef";

    std::string res;
    res.reserve(hash.size());
    for (size_t i = 0; i < hash.size() / 2; i++) {
        res += hex[hash[i] >> 4];
        res += hex[hash[i] & 0xf];
    }
    return res;
}

// Both kinds of snapshot carry the same compatibility key and token hash.
static std::string snapshot_id(const std::string & name) {
    return string_starts_with(name, "system-") ? name.substr(7) : name;
}

static std::string snapshot_compat(const std::string & name) {
    const auto id = snapshot_id(name);
    return id.substr(0, id.find('-'));
}

static std::string make_name(const std::string & compat, const server_tokens::prefix_hash & hash) {
    return compat + "-" + server_prompt_cache_id(hash) + FILE_EXT;
}

static void read_bytes(std::ifstream & in, void * data, size_t size) {
    in.read((char *) data, size);
    if (!in.good()) {
        throw std::runtime_error("unexpected end of file");
    }
}

static void write_bytes(std::ofstream & out, const void * data, size_t size) {
    out.write((const char *) data, size);
}

static void skip_bytes(std::ifstream & in, uint64_t size) {
    if (size > 0) {
        in.seekg((std::streamoff) size, std::ios::cur);
        if (!in.good()) {
            throw std::runtime_error("unexpected end of file");
        }
    }
}

// reads the header and the hash chain, the stream is left at the start of the tokens
// reads everything after the header: tokens, states, checkpoints and the config trailer
static void read_state_rest(std::ifstream & in, const server_cache_disk_header & header, bool has_mtmd,
                            const server_prompt_cache_disk_entry & entry, server_prompt_cache_state & res, bool load_draft);

static server_cache_disk_header read_header(std::ifstream & in, const std::string & compat, server_prompt_cache_disk_entry & entry) {
    server_cache_disk_header header;

    // peek the version first, the header layout depends on it
    {
        uint32_t magic = 0;
        uint32_t version = 0;
        read_bytes(in, &magic, sizeof(magic));
        read_bytes(in, &version, sizeof(version));
        if (magic != server_cache_disk_header().magic || version < 1 || version > server_cache_disk_header().version) {
            throw std::runtime_error("unsupported file version");
        }
        header.magic   = magic;
        header.version = version;
    }

    // the layouts differ past size_checkpoints, read into the matching struct and convert
    if (header.version == 1) {
        server_cache_disk_header_v1 header_v1;
        memcpy(&header_v1.magic, &header.magic, 8);
        read_bytes(in, reinterpret_cast<char *>(&header_v1) + 8, sizeof(header_v1) - 8);

        header.n_tokens           = header_v1.n_tokens;
        header.n_hashes           = header_v1.n_hashes;
        header.n_checkpoints      = header_v1.n_checkpoints;
        header.size_tokens        = header_v1.size_tokens;
        header.size_main          = header_v1.size_main;
        header.size_drft          = header_v1.size_drft;
        header.size_checkpoints   = header_v1.size_checkpoints;
        header.size_config        = 0;
        header.hash               = header_v1.hash;
    } else {
        read_bytes(in, reinterpret_cast<char *>(&header) + 8, sizeof(header) - 8);
    }

    const size_t size_header = header.version == 1 ? sizeof(server_cache_disk_header_v1) : sizeof(server_cache_disk_header);
    const uint64_t size_hashes = header.n_hashes * sizeof(server_tokens::prefix_hash);
    const uint64_t size_file   = size_header + size_hashes + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints + header.size_config;

    if (header.n_hashes != header.n_tokens / server_tokens::hash_block_size ||
            header.size_tokens % sizeof(llama_token) != 0 ||
            size_file != entry.size ||
            make_name(compat, header.hash) != snapshot_id(entry.name)) {
        throw std::runtime_error("invalid header");
    }

    entry.n_tokens = header.n_tokens;
    entry.hash     = header.hash;
    entry.hashes.resize(header.n_hashes);
    if (size_hashes > 0) {
        read_bytes(in, entry.hashes.data(), size_hashes);
    }

    return header;
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, const std::string & quant, size_t limit_size, bool has_mtmd,
                                                   const std::string & model_id, bool per_model, bool force_read, const std::string & config,
                                                   const std::vector<std::string> & force_files, bool log_startup, bool force_mtp_off)
        : dir(dir), model_code("model-" + hash_sha256_hex(model_id.data(), model_id.size()).substr(0, 32)),
          compat(compat), quant(quant), config(config), config_dir(config_folder_name(config)), force_files(force_files),
          limit_size(limit_size), has_mtmd(has_mtmd), per_model(per_model), force_read(force_read), force_mtp_off(force_mtp_off),
          lock((this->dir / ".lock").string()) {
    server_cache_disk_lock guard(lock);
    if (guard.acquired) {
        refresh();
        if (log_startup && common_log_get_verbosity_thold() >= LOG_LEVEL_DEBUG) {
            lcp_index(model_id);
        }
    }
}

void server_prompt_cache_disk::lcp_index(const std::string & model_id) const {
    struct model_usage {
        server_cache_disk_storage storage;
        std::set<std::string_view> prefixes;
    };
    std::map<std::string, model_usage> models;
    for (const auto & entry : entries) {
        const size_t split = entry.name.rfind('-');
        const auto code = entry.rel_path().substr(0, entry.rel_path().size() - entry.name.size() - 1);
        auto & model = models[code.empty() ? "legacy-" + snapshot_compat(entry.name) : code];
        model.storage.add(entry.size, cache_allocated_bytes(cache_entry_path(dir, entry)));
        // Compatibility variants have the same prefix hash in the file name.
        model.prefixes.insert(std::string_view(entry.name).substr(split + 1, entry.name.rfind('.') - split - 1));
    }

    SRV_DBG("cache '%s'\n", dir.string().c_str());
    server_cache_disk_storage total;
    size_t n_prefixes = 0;
    for (const auto & [code, model] : models) {
        const auto name = string_starts_with(code, model_code) ? model_id + " (" + code + ")" : code;
        SRV_DBG("lcp_disk: config '%s': %zu prefixes, %s\n", name.c_str(), model.prefixes.size(), model.storage.describe().c_str());
        n_prefixes += model.prefixes.size();
        total.add(model.storage.logical, model.storage.allocated);
    }

    size_t n_eligible = 0;
    size_t n_incompatible = 0;
    size_t n_foreign = 0;
    for (const auto & entry : entries) {
        if (entry.incompatible) {
            n_incompatible++;
        } else if (entry.n_tokens > 0) {
            n_eligible++;
        }
        if (entry.foreign) {
            n_foreign++;
        }
    }
    SRV_DBG("lcp_disk: eligible=%zu incompatible=%zu foreign=%zu listed=%zu\n", n_eligible, n_incompatible, n_foreign, entries.size());
    for (const auto & entry : entries) {
        if (entry.incompatible) {
            SRV_DBG("lcp_disk: invalid for this config: '%s' stored=%zu size=%.1f MiB reason=%s (saved: %s)\n",
                    entry.rel_path().c_str(), entry.n_tokens, entry.size / 1048576.0,
                    entry.config_dir != config_dir && !entry.saved_config.empty() ? "other config folder" :
                    entry.has_skip_marker ? "skip marker" : "config mismatch",
                    entry.saved_config.empty() ? "unknown - older format" : entry.saved_config.c_str());
        }
    }
    SRV_DBG("total: %zu prefixes, %s\n", n_prefixes, total.describe().c_str());
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    std::unordered_map<fs::path, server_prompt_cache_disk_entry *> known_files;
    known_files.reserve(known.size());
    for (auto & entry : known) {
        known_files.emplace(fs::path(entry.model_code) / entry.quant / entry.config_dir / entry.name, &entry);
    }

    auto move_to_config = [&](server_prompt_cache_disk_entry & entry, const fs::path & src) {
        if (entry.saved_config.empty()) {
            return;
        }
        // Avoid moving a shared snapshot back and forth between different slot counts.
        const std::string target_cfg = config_folder_name(entry.saved_config);
        if (entry.config_dir == target_cfg && !entry.quant.empty()) {
            return;
        }

        std::error_code ec;
        const std::string target_quant = entry.quant.empty() ? quant : entry.quant;
        const fs::path dst_dir = dir / entry.model_code / target_quant / target_cfg;
        fs::create_directories(dst_dir, ec);
        const fs::path dst = dst_dir / entry.name;
        if (!ec && fs::symlink_status(dst, ec).type() == fs::file_type::not_found) {
            ec.clear();
            fs::rename(src, dst, ec);
        }
        if (ec) {
            SRV_WRN("failed to sort '%s' into '%s': %s\n", entry.name.c_str(), target_cfg.c_str(), ec.message().c_str());
            return;
        }

        SRV_INF("lcp_disk: sorted '%s' into config folder '%s/%s'\n", entry.name.c_str(), target_quant.c_str(), target_cfg.c_str());
        entry.quant      = target_quant;
        entry.config_dir = target_cfg;
        entry.incompatible = !config_compatible(entry.saved_config, config, force_mtp_off);
    };

    auto scan_file = [&](const fs::directory_entry & file, const std::string & code, const std::string & quant_dir,
                         const std::string & cfg_dir, bool other_config) {
        const std::string name = file.path().filename().string();
        const bool is_snapshot = std::regex_match(name, re_file_name);
        if ((!is_snapshot && !std::regex_match(name, re_file_name_tmp)) ||
                !is_cache_path(file.path(), fs::file_type::regular)) {
            return;
        }

        std::error_code ec;
        if (!is_snapshot) {
            // A temp file still present under the lock was left by a stopped writer.
            fs::remove(file.path(), ec);
            return;
        }

        server_prompt_cache_disk_entry entry;
        entry.model_code = code;
        entry.quant      = quant_dir;
        entry.config_dir = cfg_dir;
        entry.name       = name;
        entry.size       = file.file_size(ec);
        if (ec) {
            return;
        }
        entry.t_used = file.last_write_time(ec);
        if (ec) {
            return;
        }
        if (const auto alloc = cache_allocated_bytes(file.path())) {
            entry.size_allocated = *alloc;
        }

        if (!per_model || code.empty() || code == model_code) {
            if (other_config) {
                // another config's folder: account for its size without opening the blob
                entry.incompatible = true;
                entries.push_back(std::move(entry));
                return;
            }

            // backwards compat: every snapshot is indexed, also the ones saved under another compat key
            entry.foreign = snapshot_compat(name) != compat;

            const auto it = known_files.find(fs::path(code) / quant_dir / cfg_dir / name);
            const bool unchanged = it != known_files.end() && it->second->size == entry.size && it->second->t_used == entry.t_used;
            if (unchanged) {
                entry.n_tokens         = it->second->n_tokens;
                entry.hash             = it->second->hash;
                entry.saved_config     = it->second->saved_config;
                entry.incompatible     = it->second->incompatible;
                entry.has_skip_marker  = it->second->has_skip_marker;
                entry.version          = it->second->version;
                entry.n_checkpoints    = it->second->n_checkpoints;
                entry.size_main        = it->second->size_main;
                entry.size_drft        = it->second->size_drft;
                entry.size_checkpoints = it->second->size_checkpoints;
            }

            std::error_code mec;
            if (fs::exists(file.path().parent_path() / (name + ".skip-" + config_marker_id(config)), mec)) {
                entry.incompatible    = true;
                entry.has_skip_marker = true;
                entries.push_back(std::move(entry));
                return;
            }
            if (unchanged) {
                entry.hashes = std::move(it->second->hashes);
            } else {
                try {
                    // a foreign file is validated against the compat key in its own name
                    const std::string file_compat = entry.foreign ? snapshot_compat(name) : compat;
                    std::ifstream in(file.path(), std::ios::binary);
                    const auto header = read_header(in, file_compat, entry);

                    entry.version         = header.version;
                    entry.n_checkpoints   = header.n_checkpoints;
                    entry.size_main       = header.size_main;
                    entry.size_drft       = header.size_drft;
                    entry.size_checkpoints = header.size_checkpoints;

                    // the config trailer of version 2 files tells us upfront if the state can apply here
                    if (header.version >= 2 && header.size_config > 0 && header.size_config + 4096 < entry.size) {
                        in.seekg((std::streamoff) entry.size - (std::streamoff) header.size_config);
                        entry.saved_config.resize(header.size_config);
                        read_bytes(in, entry.saved_config.data(), header.size_config);
                        entry.incompatible = !config_compatible(entry.saved_config, config, force_mtp_off);
                    }
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    return;
                }
            }

            if (!entry.saved_config.empty()) {
                move_to_config(entry, file.path());
                if (!config_folder_matches(entry.config_dir, config, force_mtp_off)) {
                    entry.incompatible = true;
                    entry.n_tokens     = 0;
                    entry.hashes.clear();
                }
            }
        }

        entries.push_back(std::move(entry));
    };

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        const std::string code = file.path().filename().string();
        if (std::regex_match(code, re_model_code) && is_cache_path(file.path(), fs::file_type::directory)) {
            if (per_model && code != model_code) {
                // other model folders are out of scope
                continue;
            }
            std::error_code child_ec;
            for (const auto & child : fs::directory_iterator(file.path(), child_ec)) {
                std::error_code qec;
                if (is_cache_path(child.path(), fs::file_type::directory)) {
                    // Weight quantisation describes the model file, not the
                    // serialized KV tensors. In shared mode index every weight
                    // quant; cache_k/cache_v and recurrent layout are checked
                    // independently by the config and state reader.
                    const std::string q = child.path().filename().string();
                    if (per_model && q != quant) {
                        continue;
                    }
                    for (const auto & qf : fs::directory_iterator(child.path(), qec)) {
                        if (is_cache_path(qf.path(), fs::file_type::directory)) {
                            const std::string cfg = qf.path().filename().string();
                            const bool other = !force_read && !config_folder_matches(cfg, config, force_mtp_off);
                            std::error_code cec;
                            for (const auto & cf : fs::directory_iterator(qf.path(), cec)) {
                                scan_file(cf, code, q, cfg, other);
                            }
                        } else {
                            // an unsorted file directly under the quant folder, sorted by its config trailer
                            scan_file(qf, code, q, "", false);
                        }
                    }
                } else {
                    // an unsorted file directly under the model folder, the compat check decides
                    scan_file(child, code, "", "", false);
                }
            }
        } else if (!per_model && !is_cache_path(file.path(), fs::file_type::directory)) {
            scan_file(file, "", "", "", false);
        }
    }

    entries.sort([](const auto & a, const auto & b) {
        return a.t_used < b.t_used;
    });
}

size_t server_prompt_cache_disk::size() const {
    size_t res = 0;

    for (const auto & entry : entries) {
        res += entry.size;
    }

    return res;
}

server_prompt_cache_disk_stats server_prompt_cache_disk::get_stats() const {
    server_prompt_cache_disk_stats res = stats;
    res.n_files = entries.size();
    res.size    = size();
    return res;
}

bool server_prompt_cache_disk::remove(entry_list::iterator it) {
    std::error_code ec;
    const auto path = cache_entry_path(dir, *it);
    fs::remove(path, ec);
    if (ec) {
        SRV_WRN("failed to remove '%s': %s\n", path.string().c_str(), ec.message().c_str());
        return false;
    }
    entries.erase(it);
    return true;
}

void server_prompt_cache_disk::touch(entry_list::iterator it) {
    std::error_code ec;
    it->t_used = fs::file_time_type::clock::now();
    fs::last_write_time(cache_entry_path(dir, *it), it->t_used, ec);

    entries.splice(entries.end(), entries, it);
}

bool server_prompt_cache_disk::save(const server_prompt_cache_state & state, std::string * written_key) {
    if (written_key) {
        written_key->clear();
    }

    const auto & tokens = state.prompt.tokens;

    // a prompt without a full hash block can never be found
    if (tokens.size() < server_tokens::hash_block_size || state.data.main.empty()) {
        return false;
    }

    server_cache_disk_header header;
    header.hash = tokens.get_hash(tokens.size());

    const std::string name = (state.system_anchor ? "system-" : "") + make_name(compat, header.hash);

    std::vector<char> tokens_data;
    try {
        tokens_data = tokens.serialize();
    } catch (const std::exception & e) {
        SRV_WRN("failed to serialize the prompt: %s\n", e.what());
        return false;
    }

    const auto & hashes = tokens.get_prefix_hashes();

    header.n_tokens      = tokens.size();
    header.n_hashes      = hashes.size();
    header.n_checkpoints = state.prompt.checkpoints.size();
    header.size_tokens   = tokens_data.size();
    header.size_main     = state.data.main.size();
    header.size_drft     = state.data.drft.size();
    header.size_config   = config.size();

    for (const auto & ckpt : state.prompt.checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->data_tgt.size() + ckpt->data_dft.size() + ckpt->data_spec.size();
    }

    const size_t size_hashes = hashes.size() * sizeof(server_tokens::prefix_hash);
    const size_t size_file   = sizeof(header) + size_hashes + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints + header.size_config;

    if (limit_size > 0 && size_file > limit_size) {
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    server_cache_disk_lock guard(lock);
    if (!guard.acquired) {
        return false;
    }

    const fs::path model_dir = dir / model_code / quant / config_dir;
    std::error_code ec;
    fs::create_directories(model_dir, ec);
    if (ec || !is_cache_path(model_dir, fs::file_type::directory)) {
        SRV_ERR("cannot use prompt cache model directory '%s'\n", model_dir.string().c_str());
        return false;
    }

    // A partial LCP is a branch, not a replacement. Check the current index
    // under the directory lock, including the source's partial final block.
    refresh();

    const auto retire_source = [&](const std::string & new_key) {
        if (state.disk_from.empty() || state.disk_from == new_key) {
            return;
        }

        const auto source = std::find_if(entries.begin(), entries.end(), [&](const auto & entry) {
            return cache_entry_key(entry) == state.disk_from;
        });

        if (source == entries.end() || source->incompatible || source->n_tokens == 0) {
            SRV_INF("lcp_disk: keeping unverified source '%s', new branch '%s'\n",
                    state.disk_from.c_str(), new_key.c_str());
            return;
        }

        if (string_starts_with(source->name, "system-") ||
                is_cache_path(dir / (source->name + ".anchor"), fs::file_type::regular)) {
            SRV_INF("lcp_disk: retaining system anchor '%s' (%zu tokens)\n",
                    state.disk_from.c_str(), source->n_tokens);
            return;
        }

        // A shared prefix used for a different model or configuration is a
        // branch, even if its complete token sequence is reused.
        if (source->model_code != model_code || source->foreign || source->config_dir != config_dir) {
            SRV_INF("lcp_disk: retaining source from another model/config '%s'\n", state.disk_from.c_str());
            return;
        }

        if (source->n_tokens > tokens.size() || tokens.get_hash(source->n_tokens) != source->hash) {
            SRV_INF("lcp_disk: partial prefix, keeping '%s' (%zu tokens), new branch '%s' (%zu tokens)\n",
                    state.disk_from.c_str(), source->n_tokens, new_key.c_str(), tokens.size());
            return;
        }

        SRV_INF("lcp_disk: full prefix, replacing '%s' (%zu tokens) -> '%s' (%zu tokens)\n",
                state.disk_from.c_str(), source->n_tokens, new_key.c_str(), tokens.size());
        remove(source);
    };

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->model_code == model_code && it->quant == quant && (it->name == name || it->name == "system-" + name) && !it->incompatible) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it);
            const std::string key = cache_entry_key(*it);
            retire_source(key);
            if (written_key) {
                *written_key = key;
            }
            return true;
        }
    }

    const fs::path path     = model_dir / name;
    const fs::path path_tmp = model_dir / (name + FILE_EXT_TMP);
    if (fs::symlink_status(path, ec).type() != fs::file_type::not_found ||
            fs::symlink_status(path_tmp, ec).type() != fs::file_type::not_found) {
        SRV_ERR("cannot replace existing prompt cache path '%s'\n", path.string().c_str());
        return false;
    }

    // over the limit: keep the existing prefixes, skip the new save
    if (limit_size > 0 && size() + size_file > limit_size) {
        SRV_WRN(" - prompt size %.3f MiB does not fit the disk cache limit %.3f MiB (used %.3f MiB), not saving - free space manually or raise LLAMA_ARG_CACHE_DISK_MAX_SIZE\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), size() / (1024.0 * 1024.0));
        return false;
    }


    const int64_t t_start = ggml_time_us();

    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);

        write_bytes(out, &header, sizeof(header));
        write_bytes(out, hashes.data(), size_hashes);
        write_bytes(out, tokens_data.data(), tokens_data.size());
        write_bytes(out, state.data.main.data(), state.data.main.size());
        write_bytes(out, state.data.drft.data(), state.data.drft.size());

        for (const auto & ckpt : state.prompt.checkpoints) {
            server_cache_disk_checkpoint ckpt_header;
            ckpt_header.n_tokens  = ckpt->n_tokens;
            ckpt_header.pos_min   = ckpt->pos_min;
            ckpt_header.pos_max   = ckpt->pos_max;
            ckpt_header.size_tgt  = ckpt->data_tgt.size();
            ckpt_header.size_dft  = ckpt->data_dft.size();
            ckpt_header.size_spec = ckpt->data_spec.size();

            write_bytes(out, &ckpt_header, sizeof(ckpt_header));
            write_bytes(out, ckpt->data_tgt.data(), ckpt->data_tgt.size());
            write_bytes(out, ckpt->data_dft.data(), ckpt->data_dft.size());
            write_bytes(out, ckpt->data_spec.data(), ckpt->data_spec.size());
        }

        write_bytes(out, config.data(), config.size());

        out.flush();
        if (!out.good()) {
            SRV_ERR("failed to write '%s'\n", path_tmp.string().c_str());
            out.close();
            fs::remove(path_tmp, ec);
            return false;
        }
    }

    // a reader never sees a half written file
    fs::rename(path_tmp, path, ec);
    if (ec) {
        SRV_ERR("failed to rename '%s': %s\n", path_tmp.string().c_str(), ec.message().c_str());
        fs::remove(path_tmp, ec);
        return false;
    }

    cache_dontneed(path);

    server_prompt_cache_disk_entry entry;
    entry.model_code       = model_code;
    entry.quant            = quant;
    entry.config_dir       = config_dir;
    entry.name             = name;
    entry.size             = size_file;
    entry.t_used           = fs::last_write_time(path, ec);
    entry.n_tokens         = tokens.size();
    entry.hash             = header.hash;
    entry.hashes           = hashes;
    entry.version          = header.version;
    entry.n_checkpoints    = header.n_checkpoints;
    entry.size_main        = header.size_main;
    entry.size_drft        = header.size_drft;
    entry.size_checkpoints = header.size_checkpoints;
    if (const auto alloc = cache_allocated_bytes(path)) {
        entry.size_allocated = *alloc;
    }
    entries.push_back(std::move(entry));

    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += ggml_time_us() - t_start;

    if (written_key) {
        *written_key = cache_entry_key(entries.back());
    }

    // Publish the new snapshot first; only then retire its fully covered source.
    // Unrelated entries can be shared roots or independent session branches.
    retire_source(cache_entry_key(entries.back()));

    SRV_INF("lcp_disk: saved %zu tokens, %.1f MiB in %.2f s (%.1f MiB/s), '%s' (main=%.1f MiB, drft=%.1f MiB, ckpts=%" PRIu64 "/%.1f MiB, cfg=%zu B)\n",
            tokens.size(), size_file / 1048576.0, (ggml_time_us() - t_start) / 1000000.0,
            size_file / 1048576.0 / ((ggml_time_us() - t_start) / 1000000.0), name.c_str(),
            header.size_main / 1048576.0, header.size_drft / 1048576.0, header.n_checkpoints,
            header.size_checkpoints / 1048576.0, config.size());

    return true;
}

void server_prompt_cache_disk::quarantine(const std::string & key) {
    std::string code, q, cfg, name;
    if (!split_entry_key(key, code, q, cfg, name)) {
        return;
    }

    for (auto & entry : entries) {
        if (entry.model_code == code && entry.quant == q && entry.config_dir == cfg && entry.name == name) {
            entry.n_tokens     = 0;
            entry.incompatible = true;
            entry.hashes.clear();

            const fs::path old_blob = cache_entry_path(dir, entry);

            // a known foreign config is sorted into its own folder so future scans skip the folder entirely
            std::string target_cfg = !entry.saved_config.empty() ? config_folder_name(entry.saved_config) : std::string("unknown");
            if (target_cfg == cfg) {
                target_cfg = cfg;
            }

            std::error_code ec;
            const fs::path dst_dir = dir / code / q / target_cfg;
            fs::create_directories(dst_dir, ec);
            const fs::path blob = dst_dir / name;
            if (!ec && target_cfg != cfg && fs::symlink_status(blob, ec).type() == fs::file_type::not_found) {
                ec.clear();
                fs::rename(old_blob, blob, ec);
            }
            if (ec) {
                SRV_WRN("failed to move quarantined '%s': %s\n", name.c_str(), ec.message().c_str());
                std::ofstream marker(old_blob.string() + ".skip-" + config_marker_id(config));
                return;
            }

            entry.config_dir = target_cfg;
            if (entry.saved_config.empty()) {
                // unknown-config blob: remember per config so other configs can still try it
                entry.has_skip_marker = true;
                std::ofstream marker(blob.string() + ".skip-" + config_marker_id(config));
                if (!marker.good()) {
                    SRV_WRN("failed to write skip marker for '%s'\n", blob.string().c_str());
                }
            }
            SRV_INF("lcp_disk: quarantined '%s' into '%s'\n", name.c_str(), target_cfg.c_str());
            return;
        }
    }
}

bool server_prompt_cache_disk::remove_by_key(const std::string & key) {
    std::string code, q, cfg, name;
    if (!split_entry_key(key, code, q, cfg, name)) {
        return false;
    }

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->model_code == code && it->quant == q && it->config_dir == cfg && it->name == name) {
            return remove(it);
        }
    }

    // the entry is not tracked here (e.g. removed by another server), drop the file anyway
    std::error_code ec;
    server_prompt_cache_disk_entry entry;
    entry.model_code = code;
    entry.quant      = q;
    entry.config_dir = cfg;
    entry.name       = name;
    fs::remove(cache_entry_path(dir, entry), ec);

    return !ec;
}

// Inspect only token IDs and checkpoint headers. Never read the state blobs
// until the usable recurrent prefix has won the lookup.
static size_t disk_reusable_prefix(std::ifstream & in, const server_cache_disk_header & header,
        const server_prompt_cache_disk_entry & entry, const server_tokens & incoming, bool has_mtmd) {
    llama_tokens packed(header.size_tokens / sizeof(llama_token));
    read_bytes(in, packed.data(), header.size_tokens);
    server_prompt prompt;
    prompt.tokens = server_tokens::deserialize(packed, has_mtmd);
    if (prompt.tokens.size() != entry.n_tokens || prompt.tokens.get_hash(entry.n_tokens) != entry.hash) {
        throw std::runtime_error("the tokens do not match the hash");
    }
    const int32_t raw = prompt.tokens.get_common_prefix(incoming);
    if (raw <= 0) {
        return 0;
    }

    // A complete saved prefix followed by new input needs no rollback.
    if (size_t(raw) == prompt.tokens.size() && size_t(raw) < incoming.size()) {
        return raw;
    }

    skip_bytes(in, header.size_main);
    skip_bytes(in, header.size_drft);
    uint64_t remaining = header.size_checkpoints;
    for (uint64_t i = 0; i < header.n_checkpoints; ++i) {
        server_cache_disk_checkpoint ckpt_header;
        if (remaining < sizeof(ckpt_header)) {
            throw std::runtime_error("invalid checkpoint header size");
        }
        read_bytes(in, &ckpt_header, sizeof(ckpt_header));
        remaining -= sizeof(ckpt_header);

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->n_tokens = ckpt_header.n_tokens;
        ckpt->pos_min = ckpt_header.pos_min;
        ckpt->pos_max = ckpt_header.pos_max;
        prompt.checkpoints.push_back(std::move(ckpt));

        for (const uint64_t size : {ckpt_header.size_tgt, ckpt_header.size_dft, ckpt_header.size_spec}) {
            if (size > remaining) {
                throw std::runtime_error("invalid checkpoint payload size");
            }
            skip_bytes(in, size);
            remaining -= size;
        }
    }
    if (remaining != 0) {
        throw std::runtime_error("invalid checkpoint section size");
    }
    return prompt.get_reuse(raw, size_t(raw) < incoming.size(), 0, prompt.tokens.pos_next() - 1).n_past;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max,
        const std::vector<std::string> * excluded, bool checkpoint_aware) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min;

    if (checkpoint_aware) {
        const int64_t started = ggml_time_us();
        size_t checked = 0;
        size_t rejected = 0;
        for (auto it = entries.begin(); it != entries.end(); ++it) {
            if (it->incompatible || !it->n_tokens || it->n_tokens > n_tokens_max ||
                    (excluded && std::find(excluded->begin(), excluded->end(), cache_entry_key(*it)) != excluded->end())) {
                continue;
            }
            // Respect the shared-cache policy used by refresh(): foreign keys
            // and other model directories are eligible when indexed. Do not
            // add identity restrictions specific to metadata-first lookup.

            const size_t lower = tokens.get_common_prefix_lower(it->hashes);
            // At most one partial hash block remains unknown.
            const size_t upper = std::min({it->n_tokens, tokens.size(),
                    lower + server_tokens::hash_block_size - 1});
            if (!lower || upper <= n_prefix_best) {
                continue;
            }

            size_t usable = 0;
            try {
                // Exact extensions can be ranked from the complete token hash
                // alone. No checkpoint, token or KV payload read is required.
                if (!tokens.has_mtmd && it->n_tokens < tokens.size() &&
                        tokens.get_hash(it->n_tokens) == it->hash) {
                    usable = it->n_tokens;
                } else {
                    ++checked;
                    std::ifstream in(cache_entry_path(dir, *it), std::ios::binary);
                    auto cur = *it;
                    const auto header = read_header(in, snapshot_compat(it->name), cur);
                    usable = disk_reusable_prefix(in, header, cur, tokens, has_mtmd);
                }
            } catch (const std::exception & e) {
                SRV_WRN("lcp_disk: metadata lookup skipped '%s': %s\n", it->name.c_str(), e.what());
                continue;
            }
            if (usable > n_prefix_best) {
                n_prefix_best = usable;
                it_best = it;
            } else {
                ++rejected;
            }
        }
        SRV_INF("lcp_disk: metadata lookup checked=%zu rejected=%zu usable=%zu baseline=%zu in %.2f ms; %s\n",
                checked, rejected, n_prefix_best, n_prefix_min, (ggml_time_us() - started) / 1000.0,
                it_best == entries.end() ? "no better disk state, no payload read" : it_best->name.c_str());
        return it_best;
    }

    SRV_INF("lcp_disk: lookup incoming=%zu entries=%zu min=%zu max=%zu config=[%s]\n", tokens.size(), entries.size(), n_prefix_min, n_tokens_max, config.c_str());

    size_t n_incompat_skip = 0, n_incompat_cfg = 0, n_over_ctx = 0, n_shorter = 0;
    uintmax_t bytes_incompat = 0, bytes_eligible = 0;

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (excluded && std::find(excluded->begin(), excluded->end(), cache_entry_key(*it)) != excluded->end()) {
            continue;
        }
        const std::string tag = it->foreign ? " (foreign key)" : "";
        const char * key_str  = it->foreign ? "foreign" : "match";

        if (it->incompatible) {
            if (it->has_skip_marker) {
                n_incompat_skip++;
            } else {
                n_incompat_cfg++;
            }
            bytes_incompat += it->size;
            SRV_INF("lcp_disk: '%s' stored=%zu matched>=0 (0.0%% of stored, 0.0%% in) ver=%u key=%s size=%.2f MiB main=%.2f drft=%.2f ckpts=%" PRIu64 "/%.2f cfg=[%s] -> rejected: incompatible (%s)%s\n",
                    it->name.c_str(), it->n_tokens, it->version, key_str, it->size / 1048576.0,
                    it->size_main / 1048576.0, it->size_drft / 1048576.0, it->n_checkpoints, it->size_checkpoints / 1048576.0,
                    it->saved_config.empty() ? "unknown" : it->saved_config.c_str(),
                    it->has_skip_marker ? "skip marker for this config" : "config mismatch", tag.c_str());
            continue;
        }

        bytes_eligible += it->size;

        if (it->n_tokens > n_tokens_max) {
            n_over_ctx++;
            SRV_INF("lcp_disk: '%s' stored=%zu matched>=0 ver=%u key=%s size=%.2f MiB cfg=[%s] -> full restore skipped: longer than slot context (%zu)%s\n",
                    it->name.c_str(), it->n_tokens, it->version, key_str, it->size / 1048576.0,
                    it->saved_config.c_str(), n_tokens_max, tag.c_str());
            continue;
        }

        // A short reply can share the last complete hash block with its
        // system root. Check the tail so an exact extension wins that tie.
        size_t n_prefix_cur = tokens.get_common_prefix_lower(it->hashes);
        if (!tokens.has_mtmd && it->n_tokens <= tokens.size() && it->n_tokens > n_prefix_cur &&
                it->n_tokens - n_prefix_cur < server_tokens::hash_block_size &&
                tokens.get_hash(it->n_tokens) == it->hash) {
            n_prefix_cur = it->n_tokens;
        }
        const double pct_stored   = it->n_tokens > 0 ? 100.0 * n_prefix_cur / it->n_tokens : 0.0;
        const double pct_in       = tokens.size() > 0 ? 100.0 * n_prefix_cur / tokens.size() : 0.0;

        if (n_prefix_cur > n_prefix_best) {
            SRV_INF("lcp_disk: '%s' stored=%zu matched>=%zu (%.1f%% of stored, %.1f%% in) ver=%u key=%s size=%.2f MiB (alloc=%.2f MiB) main=%.2f drft=%.2f ckpts=%" PRIu64 "/%.2f cfg=[%s] -> new best%s\n",
                    it->name.c_str(), it->n_tokens, n_prefix_cur, pct_stored, pct_in, it->version, key_str,
                    it->size / 1048576.0, it->size_allocated / 1048576.0,
                    it->size_main / 1048576.0, it->size_drft / 1048576.0, it->n_checkpoints, it->size_checkpoints / 1048576.0,
                    it->saved_config.empty() ? "unknown" : it->saved_config.c_str(), tag.c_str());
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        } else {
            n_shorter++;
            SRV_INF("lcp_disk: '%s' stored=%zu matched>=%zu (%.1f%% of stored, %.1f%% in) ver=%u key=%s size=%.2f MiB main=%.2f drft=%.2f ckpts=%" PRIu64 "/%.2f cfg=[%s] -> not longer than the current best (>=%zu), skipped%s\n",
                    it->name.c_str(), it->n_tokens, n_prefix_cur, pct_stored, pct_in, it->version, key_str, it->size / 1048576.0,
                    it->size_main / 1048576.0, it->size_drft / 1048576.0, it->n_checkpoints, it->size_checkpoints / 1048576.0,
                    it->saved_config.empty() ? "unknown" : it->saved_config.c_str(), n_prefix_best, tag.c_str());
        }
    }

    if (it_best != entries.end()) {
        server_cache_disk_storage storage;
        storage.add(it_best->size, it_best->size_allocated > 0 ? std::optional<uintmax_t>(it_best->size_allocated) : std::nullopt);
        const auto used_sec = std::chrono::duration_cast<std::chrono::seconds>(it_best->t_used.time_since_epoch()).count();
        SRV_INF("lcp_disk: selected '%s' stored=%zu matched>=%zu | ver=%u key=%s size=[%s] main=%.2f MiB drft=%.2f MiB ckpts=%" PRIu64 "/%.2f MiB cfg=[%s] used_unix=%lld\n",
                it_best->rel_path().c_str(), it_best->n_tokens, n_prefix_best, it_best->version,
                it_best->foreign ? "foreign" : "match", storage.describe().c_str(),
                it_best->size_main / 1048576.0, it_best->size_drft / 1048576.0,
                it_best->n_checkpoints, it_best->size_checkpoints / 1048576.0,
                it_best->saved_config.empty() ? "unknown" : it_best->saved_config.c_str(), (long long) used_sec);
    } else {
        SRV_INF("%s", "lcp_disk: no eligible prefix, cold start\n");
    }

    SRV_INF("lcp_disk: lookup summary: listed=%zu selected=%d rejected{incompatible=%zu (skip=%zu cfg=%zu), over_ctx=%zu, shorter=%zu} MiB{eligible=%.1f, incompatible=%.1f}\n",
            entries.size(), it_best != entries.end() ? 1 : 0,
            n_incompat_skip + n_incompat_cfg, n_incompat_skip, n_incompat_cfg, n_over_ctx, n_shorter,
            bytes_eligible / 1048576.0, bytes_incompat / 1048576.0);

    return it_best;
}

bool server_prompt_cache_disk::has_better(const server_tokens & tokens, size_t n_prefix_min) const {
    // entries without hashes are incompatible, they can never match
    for (const auto & entry : entries) {
        if (entry.n_tokens > 0 && tokens.get_common_prefix_lower(entry.hashes) > n_prefix_min) {
            return true;
        }
    }

    return false;
}

bool server_prompt_cache_disk::has_exact(const server_tokens & tokens, std::string * key) const {
    if (tokens.size() < server_tokens::hash_block_size) {
        return false;
    }
    const std::string name = make_name(compat, tokens.get_hash(tokens.size()));
    for (const auto & entry : entries) {
        if (entry.model_code == model_code && entry.quant == quant && !entry.incompatible && snapshot_id(entry.name) == name) {
            if (key) {
                *key = cache_entry_key(entry);
            }
            return true;
        }
    }
    return false;
}

size_t server_prompt_cache_disk::get_da_budget_bytes() const {
    uint64_t avail = common_ram_available_bytes();
    if (avail == 0) {
        const uint64_t total = common_ram_total_bytes();
        avail = total > 0 ? total / 4 : 1024ull*1024*1024;
    }
    return (size_t) std::max<uint64_t>(256ull*1024*1024, avail / 2);
}

std::vector<server_prompt_cache_disk_entry> server_prompt_cache_disk::find_candidates(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max) const {
    std::vector<server_prompt_cache_disk_entry> res;
    for (const auto & entry : entries) {
        if (entry.incompatible || entry.n_tokens == 0 || entry.n_tokens > n_tokens_max) {
            continue;
        }
        const size_t lcp = tokens.get_common_prefix_lower(entry.hashes);
        if (lcp > n_prefix_min) {
            res.push_back(entry);
        }
    }
    std::sort(res.begin(), res.end(), [&](const auto & a, const auto & b) {
        return tokens.get_common_prefix_lower(a.hashes) > tokens.get_common_prefix_lower(b.hashes);
    });
    return res;
}

bool server_prompt_cache_disk::read_da(entry_list::iterator it, llama_context * ctx_tgt, int32_t id_slot, const server_tokens & tokens_new,
                                       server_prompt_cache_state & state, std::string * size_on_disk) {
    const int64_t t_start = ggml_time_us();
    const fs::path path = cache_entry_path(dir, *it);

    try {
        std::ifstream in(path, std::ios::binary);
        const std::string file_compat = it->foreign ? snapshot_compat(it->name) : compat;
        const auto header = read_header(in, file_compat, *it);

        llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
        read_bytes(in, tokens_data.data(), header.size_tokens);
        state.prompt.tokens = server_tokens::deserialize(tokens_data, has_mtmd);
        if (state.prompt.tokens.size() != it->n_tokens || state.prompt.tokens.get_hash(it->n_tokens) != it->hash) {
            throw std::runtime_error("the tokens do not match the hash");
        }

        const size_t n_tok  = state.prompt.tokens.size();
        const size_t n_blk  = (n_tok + server_tokens::hash_block_size - 1) / server_tokens::hash_block_size;
        const double per_blk = (double) std::max<uint64_t>(1, header.size_main) / std::max<size_t>(1, n_blk);
        const size_t budget  = get_da_budget_bytes();
        const size_t blk_cap = std::min(n_blk, (size_t) (budget / std::max(1.0, per_blk)));

        if (blk_cap < 2) {
            SRV_WRN("lcp_disk: DA budget %.2f GiB too small for even 2 blocks of '%s', skipping\n", budget / 1073741824.0, it->name.c_str());
            return false;
        }

        std::vector<bool> keep(n_blk, false);
        keep[0] = true; // attention sink / BOS block
        const size_t tail_blks = std::max<size_t>(1, blk_cap / 2);
        for (size_t b = n_blk - tail_blks; b < n_blk; ++b) {
            keep[b] = true;
        }

        // rank middle blocks by token overlap with the uncached suffix of the incoming prompt
        std::unordered_set<llama_token> suffix_toks;
        const size_t n_lcp = tokens_new.get_common_prefix_lower(it->hashes);
        for (size_t i = n_lcp; i < tokens_new.size(); ++i) {
            suffix_toks.insert(tokens_new[i]);
        }

        std::vector<std::pair<int, size_t>> scored;
        for (size_t b = 1; b + tail_blks < n_blk; ++b) {
            int score = 0;
            const size_t i0 = b * server_tokens::hash_block_size;
            const size_t i1 = std::min(n_tok, i0 + server_tokens::hash_block_size);
            for (size_t i = i0; i < i1; ++i) {
                if (suffix_toks.count(state.prompt.tokens[i])) {
                    ++score;
                }
            }
            scored.push_back({score, b});
        }
        std::sort(scored.begin(), scored.end(), [](const auto & a, const auto & b) {
            return a.first > b.first;
        });

        size_t n_kept_blks = 1 + tail_blks;
        for (const auto & [score, b] : scored) {
            if (n_kept_blks >= blk_cap) {
                break;
            }
            if (score > 0) {
                keep[b] = true;
                ++n_kept_blks;
            }
        }

        std::vector<llama_da_span> spans;
        for (size_t b = 0; b < n_blk; ) {
            if (!keep[b]) {
                ++b;
                continue;
            }
            const size_t p0 = b * server_tokens::hash_block_size;
            while (b < n_blk && keep[b]) {
                ++b;
            }
            const size_t p1 = std::min(n_tok, b * server_tokens::hash_block_size);
            spans.push_back({(llama_pos) p0, (llama_pos) p1, 0});
        }

        const size_t hdr_sz = header.version == 1 ? sizeof(server_cache_disk_header_v1) : sizeof(server_cache_disk_header);
        const size_t main_offset = hdr_sz + header.n_hashes * sizeof(server_tokens::prefix_hash) + header.size_tokens;

        const size_t n_read = llama_state_seq_read_da_file(ctx_tgt, path.string().c_str(), main_offset, id_slot, spans.data(), spans.size());
        if (n_read == 0) {
            SRV_WRN("lcp_disk: direct attention restore failed for '%s'\n", it->name.c_str());
            return false;
        }

        if (header.version >= 2 && header.size_config > 0) {
            in.seekg((std::streamoff) it->size - (std::streamoff) header.size_config);
            state.saved_config.resize(header.size_config);
            read_bytes(in, state.saved_config.data(), header.size_config);
        }

        state.da_applied = true;
        state.disk_from  = cache_entry_key(*it);
        touch(it);
        cache_dontneed(path);

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
        SRV_INF("lcp_disk: direct attention restored %zu/%zu blocks (%zu spans) of '%s' in %.2f s (budget %.2f GiB)\n",
                n_kept_blks, n_blk, spans.size(), it->name.c_str(), (ggml_time_us() - t_start) / 1000000.0, budget / 1073741824.0);

        if (size_on_disk && common_log_get_verbosity_thold() >= LOG_LEVEL_INFO) {
            server_cache_disk_storage storage;
            storage.add(it->size, cache_allocated_bytes(path));
            *size_on_disk = storage.describe();
        }
        return true;
    } catch (const std::exception & e) {
        SRV_WRN("lcp_disk: DA read of '%s' failed: %s\n", it->name.c_str(), e.what());
        return false;
    }
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state,
                                    std::string * size_on_disk, std::string * src_key, bool load_draft,
                                    llama_context * ctx_tgt, int32_t id_slot, llama_context * empty_slot,
                                    const std::vector<std::string> * excluded, bool checkpoint_aware) {
    if (src_key) {
        src_key->clear();
    }

    server_cache_disk_lock guard(lock);
    if (!guard.acquired) {
        return false;
    }

    // hard force load: read the named files directly, bypassing the index, the compat key and the guards
    for (const auto & file : force_files) {
        if (excluded && std::find(excluded->begin(), excluded->end(), "force:" + file) != excluded->end()) {
            continue;
        }
        std::error_code fec;
        if (!fs::is_regular_file(file, fec)) {
            SRV_WRN("force load: '%s' is not a regular file, skipped\n", file.c_str());
            continue;
        }
        try {
            server_prompt_cache_disk_entry cur;
            cur.name = fs::path(file).filename().string();
            cur.size = fs::file_size(file, fec);
            cur.t_used = fs::last_write_time(file, fec);

            const std::string file_compat = snapshot_compat(cur.name);

            std::ifstream in(file, std::ios::binary);
            const auto header = read_header(in, file_compat, cur);

            const size_t n_prefix = tokens.get_common_prefix_lower(cur.hashes);
            if (n_prefix <= n_prefix_min) {
                SRV_WRN("force load: '%s' shares only %zu tokens, skipped\n", file.c_str(), n_prefix);
                continue;
            }

            if (checkpoint_aware) {
                const auto token_start = in.tellg();
                const size_t usable = disk_reusable_prefix(in, header, cur, tokens, has_mtmd);
                if (usable <= n_prefix_min) {
                    continue;
                }
                in.seekg(token_start);
                if (!in.good()) {
                    throw std::runtime_error("failed to rewind snapshot");
                }
            }
            SRV_INF("force load: '%s' matches %zu tokens, loading\n", file.c_str(), n_prefix);
            srv_stages().banner("32", "MAIN LOOP : CACHE RESTORED FROM DISK");

            read_state_rest(in, header, has_mtmd, cur, state, load_draft);

            if (src_key) {
                *src_key = "force:" + file;
            }
            if (size_on_disk && common_log_get_verbosity_thold() >= LOG_LEVEL_INFO) {
                server_cache_disk_storage storage;
                storage.add(cur.size, cache_allocated_bytes(file));
                *size_on_disk = storage.describe();
            }

            return true;
        } catch (const std::exception & e) {
            // never remove a user-named file
            SRV_WRN("force load: '%s' failed: %s\n", file.c_str(), e.what());
            continue;
        }
    }

    // Other servers can add a compatible entry after the first scan.
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max, excluded, checkpoint_aware);
    if (it == entries.end()) {
        // Only dense attention can discard a suffix without a recurrent checkpoint.
        // Stream into an empty slot so a failed read cannot destroy a live prefix.
        if (!empty_slot || has_mtmd || load_draft || llama_n_rs_seq(empty_slot) != 0) {
            return false;
        }
        const auto * model = llama_get_model(empty_slot);
        if (llama_model_is_recurrent(model) || llama_model_is_hybrid(model) || llama_model_n_swa(model) != 0) {
            return false;
        }
        auto best = entries.end();
        size_t matched = n_prefix_min;
        for (auto e = entries.begin(); e != entries.end(); ++e) {
            if (e->incompatible || (per_model && e->foreign) || e->n_tokens <= n_tokens_max || e->size_drft != 0) {
                continue;
            }
            const size_t n = tokens.get_common_prefix_lower(e->hashes);
            if (n > matched) {
                matched = n;
                best = e;
            }
        }
        if (best == entries.end()) {
            return false;
        }
        const int64_t started = ggml_time_us();
        const auto path = cache_entry_path(dir, *best);
        try {
            std::ifstream in(path, std::ios::binary);
            const auto header = read_header(in, snapshot_compat(best->name), *best);
            llama_tokens packed(header.size_tokens / sizeof(llama_token));
            read_bytes(in, packed.data(), header.size_tokens);
            auto saved = server_tokens::deserialize(packed, false);
            if (saved.size() != best->n_tokens || saved.get_hash(saved.size()) != best->hash) {
                return false;
            }
            const size_t count = std::min(n_tokens_max, saved.get_common_prefix(tokens));
            if (count < matched || count > INT32_MAX) {
                return false;
            }
            saved.keep_first(count);
            const llama_da_span span{0, (llama_pos) count, 0};
            const size_t bytes = llama_state_seq_read_da_file(empty_slot, path.string().c_str(),
                    (size_t) in.tellg(), id_slot, &span, 1);
            auto * mem = llama_get_memory(empty_slot);
            if (!bytes || bytes != header.size_main || llama_memory_seq_pos_min(mem, id_slot) != 0 ||
                    llama_memory_seq_pos_max(mem, id_slot) != (llama_pos) count - 1) {
                llama_memory_seq_rm(mem, id_slot, -1, -1);
                return false;
            }
            state.prompt.tokens = std::move(saved);
            state.da_applied = true;
            stats.n_loads++;
            stats.size_loaded += best->size;
            stats.t_load += ggml_time_us() - started;
            touch(best);
            SRV_INF("lcp_disk: restored contiguous prefix %zu/%zu into smaller slot\n", count, best->n_tokens);
            return true;
        } catch (const std::exception & e) {
            llama_memory_seq_rm(llama_get_memory(empty_slot), id_slot, -1, -1);
            SRV_WRN("lcp_disk: skipping oversized snapshot: %s\n", e.what());
            return false;
        }
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->n_tokens);
    srv_stages().banner("32", "MAIN LOOP : CACHE RESTORED FROM DISK");

    if (ctx_tgt != nullptr && it->size_main > get_da_budget_bytes() &&
            config_field(it->saved_config, "rs_seq=") == string_format("%u", llama_n_rs_seq(ctx_tgt))) {
        return read_da(it, ctx_tgt, id_slot, tokens, state, size_on_disk);
    }

    if (!read(it, state, load_draft)) {
        return false;
    }
    if (src_key) {
        *src_key = cache_entry_key(*it);
    }
    if (size_on_disk && common_log_get_verbosity_thold() >= LOG_LEVEL_INFO) {
        server_cache_disk_storage storage;
        storage.add(it->size, cache_allocated_bytes(cache_entry_path(dir, *it)));
        *size_on_disk = storage.describe();
    }
    return true;
}

// reads everything after the header: tokens, states, checkpoints and the config trailer
static void read_state_rest(std::ifstream & in, const server_cache_disk_header & header, bool has_mtmd,
                            const server_prompt_cache_disk_entry & entry, server_prompt_cache_state & res, bool load_draft) {
    const int64_t t_start = ggml_time_us();

    llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
    read_bytes(in, tokens_data.data(), header.size_tokens);

    res.prompt.tokens = server_tokens::deserialize(tokens_data, has_mtmd);

    if (res.prompt.tokens.size() != entry.n_tokens || res.prompt.tokens.get_hash(entry.n_tokens) != entry.hash) {
        throw std::runtime_error("the tokens do not match the hash");
    }
    const int64_t t_tokens = ggml_time_us();

    res.data.main.resize(header.size_main);
    read_bytes(in, res.data.main.data(), header.size_main);
    const int64_t t_main = ggml_time_us();

    if (load_draft) {
        res.data.drft.resize(header.size_drft);
        read_bytes(in, res.data.drft.data(), header.size_drft);
    } else {
        skip_bytes(in, header.size_drft);
    }
    const int64_t t_drft = ggml_time_us();

    uint64_t size_checkpoints = 0;
    uint64_t size_dft_skipped = load_draft ? 0 : header.size_drft;
    for (uint64_t i = 0; i < header.n_checkpoints; i++) {
        server_cache_disk_checkpoint ckpt_header;
        read_bytes(in, &ckpt_header, sizeof(ckpt_header));

        size_checkpoints += sizeof(ckpt_header) + ckpt_header.size_tgt + ckpt_header.size_dft + ckpt_header.size_spec;
        if (size_checkpoints > header.size_checkpoints) {
            throw std::runtime_error("invalid checkpoint size");
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        ckpt->n_tokens = ckpt_header.n_tokens;
        ckpt->pos_min  = ckpt_header.pos_min;
        ckpt->pos_max  = ckpt_header.pos_max;
        ckpt->data_tgt.resize(ckpt_header.size_tgt);
        read_bytes(in, ckpt->data_tgt.data(), ckpt_header.size_tgt);
        if (load_draft) {
            ckpt->data_dft.resize(ckpt_header.size_dft);
            read_bytes(in, ckpt->data_dft.data(), ckpt_header.size_dft);
        } else {
            skip_bytes(in, ckpt_header.size_dft);
            size_dft_skipped += ckpt_header.size_dft;
        }
        ckpt->data_spec.resize(ckpt_header.size_spec);
        read_bytes(in, ckpt->data_spec.data(), ckpt_header.size_spec);

        res.prompt.checkpoints.push_back(std::move(ckpt));
    }
    const int64_t t_ckpt = ggml_time_us();

    // the human-readable config that produced the state, files from older versions have none
    if (header.version >= 2 && header.size_config > 0) {
        res.saved_config.resize(header.size_config);
        read_bytes(in, res.saved_config.data(), header.size_config);
    }

    SRV_INF("lcp_disk: read sections of '%s': tokens=%.2f MiB (%.2f s), main=%.2f MiB (%.2f s), drft=%.2f MiB (%s, %.2f s), ckpts=%.2f MiB/%" PRIu64 " (%.2f s), skipped_draft=%.2f MiB, total=%.2f s\n",
            entry.name.c_str(),
            header.size_tokens / 1048576.0, (t_tokens - t_start) / 1000000.0,
            header.size_main / 1048576.0, (t_main - t_tokens) / 1000000.0,
            load_draft ? header.size_drft / 1048576.0 : 0.0, load_draft ? "read" : "skipped", (t_drft - t_main) / 1000000.0,
            (header.size_checkpoints) / 1048576.0, header.n_checkpoints, (t_ckpt - t_drft) / 1000000.0,
            size_dft_skipped / 1048576.0, (ggml_time_us() - t_start) / 1000000.0);
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state, bool load_draft) {
    const int64_t t_start = ggml_time_us();

    try {
        std::ifstream in(cache_entry_path(dir, *it), std::ios::binary);

        server_prompt_cache_disk_entry cur = *it;
        // a foreign file is validated against the compat key in its own name
        const std::string file_compat = it->foreign ? snapshot_compat(it->name) : compat;
        const auto header = read_header(in, file_compat, cur);

        read_state_rest(in, header, has_mtmd, *it, state, load_draft);

        in.close();
        cache_dontneed(cache_entry_path(dir, *it));
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for '%s': %s\n", it->name.c_str(), e.what());
        return false;
    } catch (const std::exception & e) {
        SRV_WRN("removing '%s': %s\n", it->name.c_str(), e.what());
        remove(it);
        return false;
    }

    SRV_DBG("loaded prompt with %zu tokens from disk, %.3f MiB, '%s'\n", it->n_tokens, it->size / (1024.0 * 1024.0), it->name.c_str());

    stats.n_loads++;
    stats.size_loaded += it->size;
    stats.t_load      += ggml_time_us() - t_start;

    touch(it);

    return true;
}

template <typename T>
static void compat_add(std::string & buf, const T & value) {
    static_assert(std::is_trivially_copyable<T>::value, "T must be trivially copyable");
    buf.append((const char *) &value, sizeof(value));
}

static void compat_add(std::string & buf, const std::string & value) {
    compat_add(buf, (uint64_t) value.size());
    buf += value;
}

// a file is known by its path, size and time, reading a model to hash it takes too long
static void compat_add_file(std::string & buf, const std::string & path) {
    std::error_code ec;
    compat_add(buf, path);
    compat_add(buf, (uint64_t) (path.empty() ? 0 : fs::file_size(path, ec)));
    compat_add(buf, (int64_t)  (path.empty() ? 0 : fs::last_write_time(path, ec).time_since_epoch().count()));
}

std::string server_prompt_cache_disk_compat(const common_params & params) {
    std::string buf;

    compat_add(buf, (uint32_t) LLAMA_STATE_SEQ_VERSION);
    compat_add(buf, (uint64_t) server_tokens::hash_block_size);

    compat_add_file(buf, params.model.path);
    compat_add_file(buf, params.mmproj.path);
    compat_add_file(buf, params.speculative.draft.mparams.path);

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (int32_t) params.cache_type_k);
    compat_add(buf, (int32_t) params.cache_type_v);
    compat_add(buf, (uint8_t) params.swa_full);

    compat_add(buf, params.rope_freq_base);
    compat_add(buf, params.rope_freq_scale);
    compat_add(buf, (int32_t) params.rope_scaling_type);
    compat_add(buf, params.yarn_ext_factor);
    compat_add(buf, params.yarn_attn_factor);
    compat_add(buf, params.yarn_beta_fast);
    compat_add(buf, params.yarn_beta_slow);
    compat_add(buf, params.yarn_orig_ctx);

    const auto & spec = params.speculative;
    if (spec.has_dft() || std::any_of(spec.types.begin(), spec.types.end(), [](auto type) {
        return type != COMMON_SPECULATIVE_TYPE_NONE;
    })) {
        compat_add(buf, std::string("speculative-v1"));
        compat_add(buf, (uint64_t) spec.types.size());
        for (const auto type : spec.types) {
            compat_add(buf, (int32_t) type);
        }
        compat_add(buf, (int32_t) spec.draft.cache_type_k);
        compat_add(buf, (int32_t) spec.draft.cache_type_v);
    }

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
}

// relaxed identity for shared caches (--per-model off): same architecture and quantisation
// is enough, prefixes can be reused across different releases of the same model
std::string server_prompt_cache_disk_compat_shared(const llama_model * model, const common_params & params) {
    std::string buf;

    compat_add(buf, (uint32_t) LLAMA_STATE_SEQ_VERSION);
    compat_add(buf, (uint64_t) server_tokens::hash_block_size);

    {
        char desc[128];
        llama_model_desc(model, desc, sizeof(desc));
        compat_add(buf, std::string(desc));
    }

    // mmproj and draft still bind to their exact files, the saved state depends on them
    compat_add_file(buf, params.mmproj.path);
    compat_add_file(buf, params.speculative.draft.mparams.path);

    for (const auto & lora : params.lora_adapters) {
        compat_add_file(buf, lora.path);
        compat_add(buf, lora.scale);
    }

    for (const auto & cvec : params.control_vectors) {
        compat_add_file(buf, cvec.fname);
        compat_add(buf, cvec.strength);
    }
    compat_add(buf, params.control_vector_layer_start);
    compat_add(buf, params.control_vector_layer_end);

    compat_add(buf, (int32_t) params.cache_type_k);
    compat_add(buf, (int32_t) params.cache_type_v);
    compat_add(buf, (uint8_t) params.swa_full);

    compat_add(buf, params.rope_freq_base);
    compat_add(buf, params.rope_freq_scale);
    compat_add(buf, (int32_t) params.rope_scaling_type);
    compat_add(buf, params.yarn_ext_factor);
    compat_add(buf, params.yarn_attn_factor);
    compat_add(buf, params.yarn_beta_fast);
    compat_add(buf, params.yarn_beta_slow);
    compat_add(buf, params.yarn_orig_ctx);

    const auto & spec = params.speculative;
    if (spec.has_dft() || std::any_of(spec.types.begin(), spec.types.end(), [](auto type) {
        return type != COMMON_SPECULATIVE_TYPE_NONE;
    })) {
        compat_add(buf, std::string("speculative-v1"));
        compat_add(buf, (uint64_t) spec.types.size());
        for (const auto type : spec.types) {
            compat_add(buf, (int32_t) type);
        }
        compat_add(buf, (int32_t) spec.draft.cache_type_k);
        compat_add(buf, (int32_t) spec.draft.cache_type_v);
    }

    return hash_sha256_hex(buf.data(), buf.size()).substr(0, 16);
}

//
// server_prompt_cache
//

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : prompt.checkpoints) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // over-limit entries are still allocated, the caller persists them on disk and drops them
    const bool oversize = limit_size > 0 && state_size_new > limit_size;
    if (oversize) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, will save to disk\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0 && !oversize) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt       =*/ prompt.clone(),
        /*.data         =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
        /*.disk_from    =*/ {},
        /*.saved_config =*/ {},
    });

    return &states.back();
}

void server_prompt_cache::save_to_disk(server_prompt_cache_state & state, std::string * written_key) {
    if (!disk || state.prompt.lora_changed || !are_lora_equal(state.prompt.lora, disk_lora)) {
        return;
    }

    std::string key;
    if (disk->save(state, &key)) {
        // the lineage now lives under this key, later saves replace it in place
        state.disk_from = key;
        if (written_key) {
            *written_key = std::move(key);
        }
    }
}

void server_prompt_cache::flush_to_disk() {
    for (auto & state : states) {
        save_to_disk(state);
    }
}

void server_prompt_cache::pop_oldest() {
    srv_stages().banner("33", "MAIN LOOP : RAM EVICTION - SAVE TO DISK");
    save_to_disk(states.front());
    states.pop_front();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp,
        bool checkpoint_aware, llama_pos live_pos_min) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    const auto reusable = [&](const server_prompt & p, int raw, llama_pos pos_min) -> int {
        if (!checkpoint_aware || !raw) {
            return raw;
        }
        if (pos_min < 0) {
            return 0;
        }
        return p.get_reuse(raw, size_t(raw) < tokens_new.size(), 0, pos_min).n_past;
    };
    const int raw_live = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);
    lcp = reusable(prompt, raw_live, live_pos_min);
    if (checkpoint_aware && lcp < raw_live) {
        SRV_INF("lcp_disk: live LCP=%d, usable after rollback=%d; checking alternative prefixes\n", raw_live, lcp);
    }

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int raw_cur = it->prompt.tokens.get_common_prefix(tokens_new);
        // A serialized recurrent state is at the end of its saved sequence.
        // Use the conservative endpoint until it is actually restored.
        const int lcp_cur = reusable(it->prompt, raw_cur,
                it->prompt.tokens.empty() ? -1 : it->prompt.tokens.pos_next() - 1);
        if (checkpoint_aware && lcp_cur < raw_cur) {
            SRV_INF("lcp_disk: candidate LCP=%d, usable after rollback=%d\n", raw_cur, lcp_cur);
        }

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // Disk-backed states survive a divergent save, so allow small LCPs.
        if (!checkpoint_aware && it->disk_from.empty() && f_keep_cur < 0.25f) {
            continue;
        }

        // a fully preserved slot can be extended by a longer fully preserved prompt
        const bool keep_ok = checkpoint_aware || !it->disk_from.empty() || f_keep_best < f_keep_cur || (f_keep_best >= 1.0f && f_keep_cur >= 1.0f);
        if (keep_ok && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    if (find_better(prompt, tokens_new, lora_new, lcp) != states.cend()) {
        return true;
    }

    // the disk index may hold a better start than the slot and the RAM states
    return disk && are_lora_equal(lora_new, disk_lora) && disk->has_better(tokens_new, lcp);
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot, bool force_read, bool * draft_dropped, std::string * src_key) {
    GGML_UNUSED(force_read);
    if (draft_dropped) {
        *draft_dropped = false;
    }

    const int64_t t_start = ggml_time_us();
    int lcp_best = 0;

    if (src_key) {
        src_key->clear();
    }

    const auto * model = llama_get_model(ctx_tgt);
    const bool checkpoint_aware = (dynamic_kv || disk != nullptr) &&
            (llama_model_is_recurrent(model) || llama_model_is_hybrid(model));
    const llama_pos live_pos_min = checkpoint_aware && !prompt.tokens.empty() ?
            llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), id_slot) : -1;
    auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best, checkpoint_aware, live_pos_min);
    auto it_disk = states.end();
    std::string disk_size;
    if (disk && are_lora_equal(lora_new, disk_lora)) {
        std::vector<std::string> excluded;
        // A high token match without a usable recurrent checkpoint must not
        // prevent trying the next disk candidate. Never quarantine it for this.
        while (true) {
            server_prompt_cache_state state;
            std::string key;
            disk_size.clear();
            if (!disk->load(tokens_new, lcp_best, n_ctx_slot, state, &disk_size, &key, ctx_dft != nullptr,
                    (dynamic_kv || checkpoint_aware) ? nullptr : ctx_tgt, id_slot,
                    prompt.tokens.empty() && !ctx_dft && it_found == states.end() ? ctx_tgt : nullptr,
                    checkpoint_aware ? &excluded : nullptr, checkpoint_aware)) {
                break;
            }
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
            state.prompt.lora = disk_lora;
            state.disk_from = key;
            it_disk = states.insert(states.end(), std::move(state));
            it_found = find_better(prompt, tokens_new, lora_new, lcp_best, checkpoint_aware, live_pos_min);
            if (!checkpoint_aware || it_found == it_disk || key.empty() ||
                    std::find(excluded.begin(), excluded.end(), key) != excluded.end()) {
                break;
            }
            SRV_INF("lcp_disk: '%s' has no better usable rollback point; trying next prefix\n", key.c_str());
            excluded.push_back(std::move(key));
            states.erase(it_disk);
            it_disk = states.end();
        }
    }


    const int64_t t_disk_done = ggml_time_us();

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_disk != states.end() && it_best != it_disk) {
        // a disk candidate that was not selected must not stay in the RAM cache
        states.erase(it_disk);
    }

    if (it_best != states.end()) {
        if (src_key) {
            *src_key = it_best->disk_from;
        }

        if (it_best->da_applied) {
            if (dynamic_kv && !llama_refresh_dynamic_kv_seq(ctx_tgt, id_slot, nullptr, 0, 0)) {
                states.erase(it_best);
                return false;
            }
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
            SRV_INF("lcp_disk: direct attention applied %zu tokens, read %.2f s\n",
                    it_best->prompt.tokens.size(), (t_disk_done - t_start) / 1000000.0);
            if (!disk_size.empty()) {
                SRV_INF("selected disk prefix: %s\n", disk_size.c_str());
            }
            if (lcp_best == (int) it_best->prompt.tokens.size()) {
                SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
            }
            prompt = std::move(it_best->prompt);
            states.erase(it_best);
            return true;
        }

        if (it_best->data.drft.empty() != (ctx_dft == nullptr)) {
            // the draft state is an optimization, it must never block the main state
            if (ctx_dft == nullptr) {
                SRV_WRN("%s", "prefix has a draft state but no draft is active, dropping the draft part\n");
                it_best->data.drft.clear();
                if (draft_dropped) {
                    *draft_dropped = true;
                }
            } else {
                SRV_WRN("%s", "prefix has no draft state, the draft starts cold and catches up during generation\n");
            }
        }

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            // A full sequence swap replaces the physical KV cells. Partial checkpoint
            // rollback on the live sequence keeps its archive and only trims the tail.
            if (dynamic_kv && !llama_refresh_dynamic_kv_seq(ctx_tgt, id_slot, nullptr, 0, 0)) {
                return false;
            }
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu - the prefix does not match this server's config\n", size);
                SRV_ERR("current config: %s\n", disk->get_config().c_str());
                if (it_best->saved_config.empty()) {
                    SRV_ERR("%s", "prefix config: unknown (saved by an older version)\n");
                } else {
                    SRV_ERR("prefix config: %s\n", it_best->saved_config.c_str());
                }
                if (!it_best->disk_from.empty()) {
                    SRV_WRN("%s", "excluding this prefix for the rest of the session, the next best match will be used\n");
                    disk->quarantine(it_best->disk_from);
                }
                states.erase(it_best);

                return false;
            }

            const uint32_t rewound = llama_context_get_restore_rewind(ctx_tgt);
            if (rewound > 0) {
                size_t n_keep = rewound < it_best->prompt.tokens.size() ? it_best->prompt.tokens.size() - rewound : 0;
                if (it_best->prompt.tokens.has_mtmd) {
                    // keep_first rejects a cut inside a media chunk; rewind to its start instead
                    const auto & toks = it_best->prompt.tokens.get_tokens();
                    while (n_keep > 0 && n_keep < toks.size() && toks[n_keep - 1] == LLAMA_TOKEN_NULL && toks[n_keep] == LLAMA_TOKEN_NULL) {
                        --n_keep;
                    }
                }
                SRV_INF("MTP conversion: rewound %u uncommitted pending tokens, re-evaluating from token %zu\n", rewound, n_keep);
                it_best->prompt.tokens.keep_first(n_keep);
                lcp_best = std::min<int>(lcp_best, (int) n_keep);
            }
            if (llama_n_rs_seq(ctx_tgt) == 0 && disk && disk->get_force_mtp_off() &&
                    config_field(it_best->saved_config, "rs_seq=") != "0" && !it_best->prompt.checkpoints.empty()) {
                SRV_INF("MTP conversion: dropping %zu checkpoints in the old rs_replay format\n", it_best->prompt.checkpoints.size());
                it_best->prompt.checkpoints.clear();
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    // the draft state is incompatible (e.g. saved with another draft model), keep the main state
                    SRV_WRN("failed to restore draft state with size %zu, dropping it - the draft starts cold\n", size);
                    if (draft_dropped) {
                        *draft_dropped = true;
                    }
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
        if (it_best == it_disk) {
            SRV_INF("lcp_disk: restored %zu tokens, read %.2f s, applied %.2f s\n",
                    it_best->prompt.tokens.size(), (t_disk_done - t_start) / 1000000.0, (ggml_time_us() - t_disk_done) / 1000000.0);
            if (!disk_size.empty()) {
                SRV_INF("selected disk prefix: %s\n", disk_size.c_str());
            }
        }

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
    }

    return true;
}

void server_prompt_cache::update() {
    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            pop_oldest();
        }
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            if (f_keep < 0.5f) {
                update_cache = true;
            }

            // a partial match is not guaranteed to be reusable (e.g. hybrid memory cannot
            // rewind across a divergence), consult the cache before committing to it
            if (f_sim_best < 1.0f) {
                update_cache = true;
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (prompt_cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    update_cache = update_cache || prompt_cache->has_better(*ret->prompt, task.tokens, lora);

    return { ret->id, update_cache };
}
