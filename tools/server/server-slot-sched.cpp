#include "server-slot-sched.h"

#include "common.h"
#include "hash/hash.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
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
            if (cur.pos_max > res.pos_next) {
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
static const std::regex re_file_name("[0-9a-f]{16}-[0-9a-f]{32}\\.cache");
static const std::regex re_file_name_tmp("[0-9a-f]{16}-[0-9a-f]{32}\\.cache\\.tmp");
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

struct server_cache_disk_header {
    uint32_t magic   = 0x48434143; // "CACH"
    uint32_t version = 1; // to be increased when the file format changes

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
static_assert(sizeof(server_cache_disk_header) == 96, "unexpected header size");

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

// encrypted file: "LCPE" | ver u8 | lenA u32 | sealed(header+hashes) | sealed(payload)
static constexpr uint32_t CACHE_DISK_MAGIC_ENC = 0x4550434C; // "LCPE"
static constexpr uint8_t  CACHE_DISK_VER_ENC   = 1;
static constexpr size_t   CACHE_DISK_ENC_OVERHEAD = 4 + 1 + 4 + 2*server_cache_crypto::SEAL_OVERHEAD;

// reads the header and the hash chain, the stream is left at the start of the payload
static server_cache_disk_header read_header(std::ifstream & in, const std::string & compat, server_prompt_cache_disk_entry & entry,
                                            const server_cache_crypto & crypto, bool & encrypted) {
    server_cache_disk_header header;
    std::vector<uint8_t> plain_a;

    uint32_t magic = 0;
    read_bytes(in, &magic, sizeof(magic));
    encrypted = magic == CACHE_DISK_MAGIC_ENC;

    if (encrypted) {
        if (!crypto.enabled) {
            throw std::runtime_error("encrypted file, but no --cache-disk-key");
        }
        uint8_t ver = 0;
        uint32_t len_a = 0;
        read_bytes(in, &ver, sizeof(ver));
        read_bytes(in, &len_a, sizeof(len_a));
        if (ver != CACHE_DISK_VER_ENC || len_a < server_cache_crypto::SEAL_OVERHEAD ||
                len_a > sizeof(header) + 65536*server_tokens::hash_block_size) {
            throw std::runtime_error("invalid encrypted header");
        }

        std::vector<uint8_t> sealed_a(len_a);
        read_bytes(in, sealed_a.data(), sealed_a.size());
        plain_a.resize(len_a - server_cache_crypto::SEAL_OVERHEAD);
        crypto.open_raw(crypto.k_disk, sealed_a.data(), sealed_a.size(), plain_a.data());

        if (plain_a.size() < sizeof(header)) {
            throw std::runtime_error("invalid encrypted header");
        }
        memcpy(&header, plain_a.data(), sizeof(header));
    } else {
        in.seekg(0);
        read_bytes(in, &header, sizeof(header));
    }

    if (header.magic != server_cache_disk_header().magic || header.version != server_cache_disk_header().version) {
        throw std::runtime_error("unsupported file version");
    }

    const uint64_t size_hashes = header.n_hashes * sizeof(server_tokens::prefix_hash);
    const uint64_t size_file   = sizeof(header) + size_hashes + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints +
                                 (encrypted ? CACHE_DISK_ENC_OVERHEAD : 0);

    if (header.n_hashes != header.n_tokens / server_tokens::hash_block_size ||
            header.size_tokens % sizeof(llama_token) != 0 ||
            size_file != entry.size ||
            make_name(compat, header.hash) != entry.name) {
        throw std::runtime_error("invalid header");
    }

    entry.n_tokens = header.n_tokens;
    entry.hash     = header.hash;
    entry.hashes.resize(header.n_hashes);
    if (size_hashes > 0) {
        if (encrypted) {
            if (plain_a.size() != sizeof(header) + size_hashes) {
                throw std::runtime_error("invalid encrypted header size");
            }
            memcpy(entry.hashes.data(), plain_a.data() + sizeof(header), size_hashes);
        } else {
            read_bytes(in, entry.hashes.data(), size_hashes);
        }
    }

    return header;
}

server_prompt_cache_disk::server_prompt_cache_disk(const std::string & dir, const std::string & compat, size_t limit_size, bool has_mtmd,
                                                   const std::string & model_id, bool per_model, const std::string & key, bool log_startup)
        : dir(dir), model_code("model-" + hash_sha256_hex(model_id.data(), model_id.size()).substr(0, 32)),
          compat(compat), limit_size(limit_size), has_mtmd(has_mtmd), per_model(per_model), lock((this->dir / ".lock").string()) {
    crypto.init(key);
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
        const size_t split = entry.name.find('-');
        const auto code = entry.model_code.empty() ? "legacy-" + entry.name.substr(0, split) : entry.model_code;
        auto & model = models[code];
        model.storage.add(entry.size, cache_allocated_bytes(dir / entry.model_code / entry.name));
        // Compatibility variants have the same prefix hash in the file name.
        model.prefixes.insert(std::string_view(entry.name).substr(split + 1, entry.name.rfind('.') - split - 1));
    }

    SRV_DBG("cache '%s'\n", dir.string().c_str());
    server_cache_disk_storage total;
    size_t n_prefixes = 0;
    for (const auto & [code, model] : models) {
        const auto name = code == model_code ? model_id + " (" + code + ")" : code;
        SRV_DBG("%s: %zu prefixes, %s\n", name.c_str(), model.prefixes.size(), model.storage.describe().c_str());
        n_prefixes += model.prefixes.size();
        total.add(model.storage.logical, model.storage.allocated);
    }
    SRV_DBG("total: %zu prefixes, %s\n", n_prefixes, total.describe().c_str());
}

void server_prompt_cache_disk::refresh() {
    entry_list known = std::move(entries);
    entries.clear();

    std::unordered_map<fs::path, server_prompt_cache_disk_entry *> known_files;
    known_files.reserve(known.size());
    for (auto & entry : known) {
        known_files.emplace(fs::path(entry.model_code) / entry.name, &entry);
    }

    auto scan_file = [&](const fs::directory_entry & file, const std::string & code) {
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
        entry.name       = name;
        entry.size       = file.file_size(ec);
        if (ec) {
            return;
        }
        entry.t_used = file.last_write_time(ec);
        if (ec) {
            return;
        }

        if ((!per_model || code.empty() || code == model_code) && string_starts_with(name, compat + "-")) {
            const auto it = known_files.find(fs::path(code) / name);
            if (it != known_files.end() && it->second->size == entry.size && it->second->t_used == entry.t_used) {
                entry.n_tokens = it->second->n_tokens;
                entry.hash     = it->second->hash;
                entry.hashes   = std::move(it->second->hashes);
            } else {
                try {
                    std::ifstream in(file.path(), std::ios::binary);
                    bool encrypted = false;
                    read_header(in, compat, entry, crypto, encrypted);
                } catch (const std::exception & e) {
                    SRV_WRN("removing '%s': %s\n", name.c_str(), e.what());
                    fs::remove(file.path(), ec);
                    return;
                }
            }
        }

        entries.push_back(std::move(entry));
    };

    std::error_code ec;
    for (const auto & file : fs::directory_iterator(dir, ec)) {
        const std::string code = file.path().filename().string();
        if (std::regex_match(code, re_model_code) && is_cache_path(file.path(), fs::file_type::directory)) {
            std::error_code child_ec;
            for (const auto & child : fs::directory_iterator(file.path(), child_ec)) {
                scan_file(child, code);
            }
        } else {
            scan_file(file, "");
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
    const auto path = dir / it->model_code / it->name;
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
    fs::last_write_time(dir / it->model_code / it->name, it->t_used, ec);

    entries.splice(entries.end(), entries, it);
}

bool server_prompt_cache_disk::save(const server_prompt_cache_state & state) {
    const auto & tokens = state.prompt.tokens;

    // a prompt without a full hash block can never be found
    if (tokens.size() < server_tokens::hash_block_size || state.data.main.empty()) {
        return false;
    }

    server_cache_disk_header header;
    header.hash = tokens.get_hash(tokens.size());

    const std::string name = make_name(compat, header.hash);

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

    for (const auto & ckpt : state.prompt.checkpoints) {
        header.size_checkpoints += sizeof(server_cache_disk_checkpoint) + ckpt->data_tgt.size() + ckpt->data_dft.size() + ckpt->data_spec.size();
    }

    const size_t size_hashes = hashes.size() * sizeof(server_tokens::prefix_hash);
    const size_t size_file   = sizeof(header) + size_hashes + header.size_tokens + header.size_main + header.size_drft + header.size_checkpoints +
                               (crypto.enabled ? CACHE_DISK_ENC_OVERHEAD : 0);

    if (limit_size > 0 && size_file > limit_size) {
        SRV_WRN(" - prompt size %.3f MiB exceeds disk cache size limit %.3f MiB, skipping\n",
                size_file / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return false;
    }

    server_cache_disk_lock guard(lock);
    if (!guard.acquired) {
        return false;
    }

    const fs::path model_dir = dir / model_code;
    std::error_code ec;
    fs::create_directory(model_dir, ec);
    if (ec || !is_cache_path(model_dir, fs::file_type::directory)) {
        SRV_ERR("cannot use prompt cache model directory '%s'\n", model_dir.string().c_str());
        return false;
    }

    refresh();

    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->model_code == model_code && it->name == name) {
            SRV_TRC(" - prompt is already on disk, '%s'\n", name.c_str());
            touch(it);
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

    if (limit_size > 0) {
        size_t size_disk = size();
        while (!entries.empty() && size_disk > limit_size - size_file) {
            SRV_TRC(" - making room on disk, removing oldest file '%s' (size = %.3f MiB)\n",
                    entries.front().name.c_str(), entries.front().size / (1024.0 * 1024.0));
            size_disk -= entries.front().size;
            if (!remove(entries.begin())) {
                return false;
            }
            stats.n_evictions++;
        }
    }

    const int64_t t_start = ggml_time_us();

    {
        std::ofstream out(path_tmp, std::ios::binary | std::ios::trunc);

        if (crypto.enabled) {
            // stage 1: header + hash chain, sealed as one blob
            std::vector<uint8_t> plain_a(sizeof(header) + size_hashes);
            memcpy(plain_a.data(), &header, sizeof(header));
            memcpy(plain_a.data() + sizeof(header), hashes.data(), size_hashes);

            std::vector<uint8_t> sealed_a(plain_a.size() + server_cache_crypto::SEAL_OVERHEAD);
            crypto.seal_raw(crypto.k_disk, plain_a.data(), plain_a.size(), sealed_a.data());

            const uint32_t magic = CACHE_DISK_MAGIC_ENC;
            const uint8_t  ver   = CACHE_DISK_VER_ENC;
            const uint32_t len_a = sealed_a.size();
            write_bytes(out, &magic, sizeof(magic));
            write_bytes(out, &ver, sizeof(ver));
            write_bytes(out, &len_a, sizeof(len_a));
            write_bytes(out, sealed_a.data(), sealed_a.size());

            // stage 2: the payload, sealed as a stream
            server_cache_gcm_writer w(out, crypto.k_disk);
            w.write(tokens_data.data(), tokens_data.size());
            w.write(state.data.main.data(), state.data.main.size());
            w.write(state.data.drft.data(), state.data.drft.size());

            for (const auto & ckpt : state.prompt.checkpoints) {
                server_cache_disk_checkpoint ckpt_header;
                ckpt_header.n_tokens  = ckpt->n_tokens;
                ckpt_header.pos_min   = ckpt->pos_min;
                ckpt_header.pos_max   = ckpt->pos_max;
                ckpt_header.size_tgt  = ckpt->data_tgt.size();
                ckpt_header.size_dft  = ckpt->data_dft.size();
                ckpt_header.size_spec = ckpt->data_spec.size();

                w.write(&ckpt_header, sizeof(ckpt_header));
                w.write(ckpt->data_tgt.data(), ckpt->data_tgt.size());
                w.write(ckpt->data_dft.data(), ckpt->data_dft.size());
                w.write(ckpt->data_spec.data(), ckpt->data_spec.size());
            }
            w.finish();
        } else {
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
        }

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

    server_prompt_cache_disk_entry entry;
    entry.model_code = model_code;
    entry.name       = name;
    entry.size       = size_file;
    entry.t_used     = fs::last_write_time(path, ec);
    entry.n_tokens   = tokens.size();
    entry.hash       = header.hash;
    entry.hashes     = hashes;
    entries.push_back(std::move(entry));

    stats.n_saves++;
    stats.size_saved += size_file;
    stats.t_save     += ggml_time_us() - t_start;

    SRV_DBG("saved prompt with %zu tokens to disk, %.3f MiB, '%s'\n", tokens.size(), size_file / (1024.0 * 1024.0), name.c_str());

    return true;
}

server_prompt_cache_disk::entry_list::iterator server_prompt_cache_disk::find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max) {
    auto   it_best       = entries.end();
    size_t n_prefix_best = n_prefix_min;

    SRV_INF("LCP DEBUG: entires=%zu, incoming=%zu, min=%zu, max=%zu\n", entries.size(), tokens.size(), n_prefix_min, n_tokens_max);
    for (auto it = entries.begin(); it != entries.end(); ++it) {
    SRV_INF("LCP candidate: stored=%zu, hashes=%zu\n", it->n_tokens, it->hashes.size());
        if (it->n_tokens == 0 || it->n_tokens > n_tokens_max) {
            continue;
        }

        // only the hashes are known here, so this is a lower bound
        const size_t n_prefix_cur = tokens.get_common_prefix_lower(it->hashes);

        // don't trash large prompts
        if (n_prefix_cur < 0.25f * it->n_tokens) {
            continue;
        }

        if (n_prefix_cur > n_prefix_best) {
            n_prefix_best = n_prefix_cur;
            it_best       = it;
        }
    }

    return it_best;
}

bool server_prompt_cache_disk::load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state,
                                    std::string * size_on_disk) {
    server_cache_disk_lock guard(lock);
    if (!guard.acquired) {
        return false;
    }

    // Other servers can add a compatible entry after the first scan.
    refresh();

    const auto it = find(tokens, n_prefix_min, n_tokens_max);
    if (it == entries.end()) {
        return false;
    }

    SRV_TRC(" - found better prompt on disk with length %zu\n", it->n_tokens);
    srv_stages().banner("32", crypto.enabled ? "MAIN LOOP : CACHE RESTORED FROM DISK tok=disk:" + crypto.tok_disk : "MAIN LOOP : CACHE RESTORED FROM DISK");

    if (!read(it, state)) {
        return false;
    }
    if (size_on_disk && common_log_get_verbosity_thold() >= LOG_LEVEL_INFO) {
        server_cache_disk_storage storage;
        storage.add(it->size, cache_allocated_bytes(dir / it->model_code / it->name));
        *size_on_disk = storage.describe();
    }
    return true;
}

bool server_prompt_cache_disk::read(entry_list::iterator it, server_prompt_cache_state & state) {
    server_prompt_cache_state res;

    const int64_t t_start = ggml_time_us();

    try {
        std::ifstream in(dir / it->model_code / it->name, std::ios::binary);

        server_prompt_cache_disk_entry cur;
        cur.name = it->name;
        cur.size = it->size;
        bool encrypted = false;
        const auto header = read_header(in, compat, cur, crypto, encrypted);

        // stage 2 of an encrypted file is read through the stream decryptor
        server_cache_gcm_reader * rd = nullptr;
#ifdef SERVER_CACHE_CRYPTO
        std::unique_ptr<server_cache_gcm_reader> rd_enc;
        if (encrypted) {
            rd_enc = std::make_unique<server_cache_gcm_reader>(in, crypto.k_disk);
            rd = rd_enc.get();
        }
#endif
        auto read_payload = [&](void * data, size_t size) {
            if (rd) {
                rd->read(data, size);
            } else {
                read_bytes(in, data, size);
            }
        };

        llama_tokens tokens_data(header.size_tokens / sizeof(llama_token));
        read_payload(tokens_data.data(), header.size_tokens);

        res.prompt.tokens = server_tokens::deserialize(tokens_data, has_mtmd);

        if (res.prompt.tokens.size() != it->n_tokens || res.prompt.tokens.get_hash(it->n_tokens) != it->hash) {
            throw std::runtime_error("the tokens do not match the hash");
        }

        res.data.main.resize(header.size_main);
        res.data.drft.resize(header.size_drft);
        read_payload(res.data.main.data(), header.size_main);
        read_payload(res.data.drft.data(), header.size_drft);

        uint64_t size_checkpoints = 0;
        for (uint64_t i = 0; i < header.n_checkpoints; i++) {
            server_cache_disk_checkpoint ckpt_header;
            read_payload(&ckpt_header, sizeof(ckpt_header));

            size_checkpoints += sizeof(ckpt_header) + ckpt_header.size_tgt + ckpt_header.size_dft + ckpt_header.size_spec;
            if (size_checkpoints > header.size_checkpoints) {
                throw std::runtime_error("invalid checkpoint size");
            }

            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            ckpt->n_tokens = ckpt_header.n_tokens;
            ckpt->pos_min  = ckpt_header.pos_min;
            ckpt->pos_max  = ckpt_header.pos_max;
            ckpt->data_tgt.resize(ckpt_header.size_tgt);
            ckpt->data_dft.resize(ckpt_header.size_dft);
            ckpt->data_spec.resize(ckpt_header.size_spec);
            read_payload(ckpt->data_tgt.data(), ckpt_header.size_tgt);
            read_payload(ckpt->data_dft.data(), ckpt_header.size_dft);
            read_payload(ckpt->data_spec.data(), ckpt_header.size_spec);

            res.prompt.checkpoints.push_back(std::move(ckpt));
        }

        if (rd) {
            rd->finish();
        }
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

    state = std::move(res);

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

    // files sealed with another key are invisible, not deleted
    if (!params.cache_disk_key.empty()) {
        compat_add(buf, std::string("enc:") + hash_sha256_hex(params.cache_disk_key.data(), params.cache_disk_key.size()).substr(0, 16));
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

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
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

    if (limit_size > 0) {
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
        /*.prompt =*/ prompt.clone(),
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

void server_prompt_cache::save_to_disk(const server_prompt_cache_state & state) {
    if (!disk || state.prompt.lora_changed || !are_lora_equal(state.prompt.lora, disk_lora)) {
        return;
    }

    if (!crypto.enabled) {
        disk->save(state);
        return;
    }

    // RAM states are sealed with the RAM key, the disk stage re-seals with the disk key
    server_prompt_cache_state plain;
    plain.prompt = state.prompt.clone();
    crypto.open_ram(state.data.main, plain.data.main);
    crypto.open_ram(state.data.drft, plain.data.drft);
    disk->save(plain);
}

void server_prompt_cache::flush_to_disk() {
    for (const auto & state : states) {
        save_to_disk(state);
    }
}

void server_prompt_cache::pop_oldest() {
    srv_stages().banner("33", crypto.enabled ? "MAIN LOOP : RAM EVICTION - SAVE TO DISK tok=ram:" + crypto.tok_ram + "->disk:" + (disk ? disk->crypto.tok_disk : "?") : "MAIN LOOP : RAM EVICTION - SAVE TO DISK");
    save_to_disk(states.front());
    states.pop_front();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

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

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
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

    return find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot) {
    int lcp_best = 0;

    auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);
    auto it_disk = states.end();
    std::string disk_size;
    if (disk && are_lora_equal(lora_new, disk_lora)) {
        server_prompt_cache_state state;
        if (disk->load(tokens_new, lcp_best, n_ctx_slot, state, &disk_size)) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__\n");
            state.prompt.lora = disk_lora;
            // re-encrypt with the RAM stage key before the state joins the RAM cache
            protect(state.data);
            it_disk = states.insert(states.end(), std::move(state));
            it_found = find_better(prompt, tokens_new, lora_new, lcp_best);
        }
    }


    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    const auto it_best = states.erase(it_found, it_found);

    if (it_best != states.end()) {
        if (it_best->data.drft.empty() != (ctx_dft == nullptr)) {
            SRV_WRN("%s", "cached prompt state does not match the active draft context\n");
            states.erase(it_best);
            return false;
        }

        const int64_t t_start = ggml_time_us();

        // decrypt with the RAM stage key before the state enters the KV cache
        common_state_data main_plain, drft_plain;
        const common_state_data * p_main = &it_best->data.main;
        const common_state_data * p_drft = &it_best->data.drft;
        if (crypto.enabled) {
            crypto.open_ram(it_best->data.main, main_plain);
            crypto.open_ram(it_best->data.drft, drft_plain);
            p_main = &main_plain;
            p_drft = &drft_plain;
        }

        {
            const auto & data = *p_main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = *p_drft;

            if (!data.empty()) {
                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");
        if (it_best == it_disk && !disk_size.empty()) {
            SRV_INF("selected disk prefix: %s\n", disk_size.c_str());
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
