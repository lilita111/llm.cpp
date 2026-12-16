#pragma once

#include "server-turn-rows.h"
#include "server-common.h"
#include "../../src/llama-ext.h"

#include <filesystem>
#include <fstream>
#include <iterator>

namespace server_qode_turns {
namespace fs = std::filesystem;

inline std::vector<server_external_turn> read(const std::string & dir, const std::string & identity,
        const std::string & session, size_t cap, const json * allowed_sessions = nullptr) {
    std::vector<server_external_turn> result;
    std::vector<std::pair<fs::file_time_type, fs::path>> files;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code err;
        if (it->path().extension() == ".json" && fs::is_regular_file(it->symlink_status(err)) && !err) {
            const auto time = it->last_write_time(err);
            if (!err) {
                files.emplace_back(time, it->path());
            }
        }
    }
    std::sort(files.begin(), files.end());
    size_t incompatible = 0, local = 0, invalid = 0, over_budget = 0, excluded = 0;
    for (const auto & file : files) {
        try {
            if (fs::file_size(file.second) > 64*1024*1024) {
                ++invalid;
                continue;
            }
            std::ifstream in(file.second);
            const std::string contents((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            const auto data = json::parse(contents);
            if (data.at("identity") != identity) {
                ++incompatible;
                continue;
            }
            if (data.at("session") == session) {
                ++local;
                continue;
            }
            // New native clients supply an authoritative active-session allowlist.
            // A malformed or empty list must never broaden sharing.
            if (allowed_sessions && (!allowed_sessions->is_array() ||
                    std::find(allowed_sessions->begin(), allowed_sessions->end(), data.at("session")) == allowed_sessions->end())) {
                ++excluded;
                continue;
            }
            const auto n = data.at("rows").get<uint32_t>();
            auto path = file.second;
            path.replace_extension(".fp16");
            if (!n || !fs::is_regular_file(fs::symlink_status(path))) {
                ++invalid;
            } else if (n > cap) {
                ++over_budget;
            } else {
                result.push_back({data.at("query").get<std::string>(), data.at("answer").get<std::string>(), path.string(), n});
            }
        } catch (const std::exception &) {
            ++invalid;
        }
    }
    SRV_INF("dynamic KV: disk scan files=%zu eligible=%zu current_session=%zu incompatible=%zu invalid=%zu over_budget=%zu excluded_session=%zu scan_error=%d\n",
            files.size(), result.size(), local, incompatible, invalid, over_budget, excluded, ec.value());
    return result;
}

inline bool write(const std::string & dir, const std::string & identity, const std::string & session,
        const std::string & query, const std::string & answer, llama_context * ctx, llama_seq_id seq,
        uint32_t first, uint32_t end) {
    const auto base = fs::path(dir)/random_string();
    const auto payload = base.string()+".fp16";
    const auto manifest = base.string()+".json";
    const auto payload_tmp = payload+".tmp";
    const auto manifest_tmp = manifest+".tmp";
    try {
        if (llama_export_turn_rows(ctx, seq, first, end, payload_tmp.c_str())) {
            std::ofstream out(manifest_tmp);
            out << json{{"identity", identity}, {"session", session}, {"query", query},
                {"answer", answer}, {"rows", end-first}}.dump_safe();
            out.close();
            if (out) {
                fs::rename(payload_tmp, payload);
                fs::rename(manifest_tmp, manifest);
                return true;
            }
        }
    } catch (const std::exception &) {
    }
    std::error_code ec;
    fs::remove(payload_tmp, ec);
    fs::remove(manifest_tmp, ec);
    fs::remove(payload, ec);
    return false;
}
}
