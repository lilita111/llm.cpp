#pragma once

#include "server-turn-rows.h"
#include "server-common.h"
#include "../../src/llama-ext.h"

#include <filesystem>
#include <fstream>

namespace server_qode_turns {
namespace fs = std::filesystem;

inline std::vector<server_external_turn> read(const std::string & dir, const std::string & identity,
        const std::string & session, size_t cap) {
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
    for (const auto & file : files) {
        try {
            if (fs::file_size(file.second) > 64*1024*1024) {
                continue;
            }
            std::ifstream in(file.second);
            const auto data = json::parse(in);
            if (data.at("identity") != identity || data.at("session") == session) {
                continue;
            }
            const auto n = data.at("rows").get<uint32_t>();
            auto path = file.second;
            path.replace_extension(".fp16");
            if (n && n <= cap && fs::is_regular_file(fs::symlink_status(path))) {
                result.push_back({data.at("query").get<std::string>(), data.at("answer").get<std::string>(), path.string(), n});
            }
        } catch (const std::exception &) {
            // Ignore stale or incomplete entries.
        }
    }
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
                {"answer", answer}, {"rows", end-first}}.dump(-1, ' ', false, json::error_handler_t::replace);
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
