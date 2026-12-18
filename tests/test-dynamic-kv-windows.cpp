#include "../src/llama-turn-rows.h"
#include "../tools/server/server-turn-rows.h"

#include <cstdio>

static std::string selected_text(const std::vector<server_turn_message> & history, size_t budget) {
    std::string rendered;
    for (const auto & msg : history) {
        rendered += "|" + msg.text;
    }
    std::vector<size_t> ends;
    for (size_t i = 1; i <= rendered.size(); ++i) {
        ends.push_back(i);
    }
    std::string result;
    for (auto p : server_match_turn_rows(rendered, ends, history, budget)) {
        result += rendered[p];
    }
    return result;
}

int main() {
    // Compaction can replace a system prompt or arrive as the latest user message.
    // A later user message must not demote the system/developer summary.
    std::vector<server_turn_message> chat = {
        {"system", "summary"}, {"user", "continue"},
    };
    GGML_ASSERT(selected_text(chat, 0) == "summarycontinue");
    chat.push_back({"assistant", "response"});
    chat.push_back({"user", "next"});
    GGML_ASSERT(selected_text(chat, 0) == "summarynext");
    chat[0].role = "developer";
    GGML_ASSERT(selected_text(chat, 0) == "summarynext");

    chat = {{"system", "instructions"}, {"user", "summary"}};
    GGML_ASSERT(selected_text(chat, 0) == "instructionssummary");
    chat.push_back({"assistant", "response"});
    chat.push_back({"user", "next"});
    GGML_ASSERT(selected_text(chat, 0) == "instructionsnext");

    // The quantized window never excludes selected pins. The boundary includes the query.
    const std::vector<uint32_t> pins = {0, 2};
    GGML_ASSERT(llama_turn_row_visible(0, 9, 3, &pins));
    GGML_ASSERT(llama_turn_row_visible(2, 9, 3, &pins));
    GGML_ASSERT(!llama_turn_row_visible(6, 9, 3, &pins));
    GGML_ASSERT(llama_turn_row_visible(7, 9, 3, &pins));
    GGML_ASSERT(llama_turn_row_visible(9, 9, 3, &pins));
    GGML_ASSERT(llama_turn_row_visible(3, 9, 0, &pins));

    // Exercise the actual FP16 archive and rolling overlay, including a position/cell mismatch.
    llama_turn_rows rows;
    rows.pins = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{0});
    rows.swa_window = 2;
    rows.refresh(rows.pins, 0, true);
    const int32_t positions[] = {0, 1, 2, 3, 4};
    const int64_t cells[] = {1, 0, 3, 2, 4};
    const float values[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    ggml_fp16_t expected[5];
    ggml_fp32_to_fp16_row(values, expected, 5);
    for (size_t i = 0; i < 4; ++i) {
        rows.slide(positions + i, 1);
        rows.capture(positions + i, cells + i, reinterpret_cast<const char *>(values + i),
                sizeof(float), 1, 1);
    }
    GGML_ASSERT(*rows.selected == std::vector<uint32_t>({0, 2, 3}));
    ggml_fp16_t out[5] = {};
    rows.overlay(out, 5);
    GGML_ASSERT(out[1] == expected[0]);
    GGML_ASSERT(out[0] == 0);
    GGML_ASSERT(out[3] == expected[2] && out[2] == expected[3]);

    // A new turn promotes an older pin from the archive; a rewritten tail cannot survive rollback.
    rows.pins = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{0, 1});
    GGML_ASSERT(rows.refresh(rows.pins, 3, true) == 1);
    rows.slide(positions + 3, 2);
    GGML_ASSERT(*rows.selected == std::vector<uint32_t>({0, 1, 2, 3, 4}));
    std::fill_n(out, 5, ggml_fp16_t{});
    rows.overlay(out, 5);
    GGML_ASSERT(out[0] == expected[1] && out[3] == expected[2]);
    GGML_ASSERT(out[2] == 0 && out[4] == 0);
    rows.capture(positions + 3, cells + 3, reinterpret_cast<const char *>(values + 3),
            sizeof(float), 2, 1);
    rows.overlay(out, 5);
    GGML_ASSERT(out[2] == expected[3] && out[4] == expected[4]);

    rows.refresh(rows.pins, 0, true);
    GGML_ASSERT(rows.cells.empty() && !rows.file);
    // The partition contains a single system row, the full quantized historical
    // table, a single current input row, and extra FP16 matched history at the end.
    {
        llama_turn_rows k, v;
        const auto sys = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{0});
        const auto active = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{4});
        const auto chosen = std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{0, 2, 4});
        for (auto * r : {&k, &v}) {
            r->system = sys;
            r->current = active;
            r->precision_system = r->precision_current = true;
            r->refresh(chosen, 0, true);
            r->capture(positions, cells, reinterpret_cast<const char *>(values), sizeof(float), 5, 1);
            GGML_ASSERT(!r->archived[0] && r->archived[2]);
        }
        const int32_t physical[] = {1, 0, 3, 2, 4};
        const std::vector<int32_t> fp_plan = {6, 0, 3, 2, 9, 8, -1};
        GGML_ASSERT(llama_partitioned_kv_plan(physical, 5, 7, k, v) == fp_plan);
        for (auto * r : {&k, &v}) {
            GGML_ASSERT(r->refresh(chosen, 5, true) == 0);
            GGML_ASSERT(*r->fp16_row(0, 1) == expected[0] && !r->archived[0]);
        }
        k.precision_system = v.precision_system = false;
        const std::vector<int32_t> q_plan = {11, 0, 3, 2, 9, 8, -1};
        GGML_ASSERT(llama_partitioned_kv_plan(physical, 5, 7, k, v) == q_plan);
        k.precision_current = v.precision_current = false;
        GGML_ASSERT(llama_partitioned_kv_plan(physical, 5, 7, k, v) ==
                std::vector<int32_t>({11, 0, 3, 2, 14, 8, -1}));
        k.precision_system = v.precision_system = true;
        GGML_ASSERT(llama_partitioned_kv_plan(physical, 5, 7, k, v) ==
                std::vector<int32_t>({6, 0, 3, 2, 14, 8, -1}));
        // A prior active prompt is now part of the quantized history. Do not
        // add a second row unless it is explicitly selected as a match.
        for (auto * r : {&k, &v}) {
            r->current = std::make_shared<const std::vector<uint32_t>>();
            r->refresh(std::make_shared<const std::vector<uint32_t>>(std::vector<uint32_t>{0, 2}), 5, true);
        }
        GGML_ASSERT(llama_partitioned_kv_plan(physical, 5, 7, k, v) ==
                std::vector<int32_t>({6, 0, 3, 2, 4, 8, -1}));
        k.current = v.current = active;
        k.precision_system = v.precision_system = false;
        // A partial archive loss cannot introduce a second quantized copy of the match.
        v.cells[2] = -1;
        GGML_ASSERT(llama_partitioned_kv_plan(physical, 5, 7, k, v) ==
                std::vector<int32_t>({11, 0, 3, 2, 14, -1, -1}));
        // Quantized system mode can use the backing snapshot without any FP16 rows.
        llama_turn_rows cold_k, cold_v;
        cold_k.system = cold_v.system = sys;
        cold_k.current = cold_v.current = active;
        GGML_ASSERT(llama_partitioned_kv_plan(physical, 5, 7, cold_k, cold_v) ==
                std::vector<int32_t>({11, 0, 3, 2, 14, -1, -1}));
    }
    {
        std::vector<server_turn_message> turns = {
            {"system", "sys"}, {"user", "old"}, {"assistant", "reply"},
            {"user", "old"}, {"tool", "tool output"},
        };
        std::string rendered;
        std::vector<size_t> ends;
        for (const auto & turn : turns) {
            rendered += "|" + turn.text;
        }
        for (size_t i = 1; i <= rendered.size(); ++i) {
            ends.push_back(i);
        }
        std::vector<uint32_t> sys, active;
        auto select = [&](bool precision_system, bool precision_current) {
            return server_match_turn_rows(rendered, ends, turns, 128, nullptr, true, 0,
                    128, nullptr, &sys, &active, precision_system, precision_current);
        };
        const auto fp = select(true, true);
        GGML_ASSERT(sys.size() == 3 && active.size() == 14);
        GGML_ASSERT(std::includes(fp.begin(), fp.end(), sys.begin(), sys.end()));
        GGML_ASSERT(std::includes(fp.begin(), fp.end(), active.begin(), active.end()));
        const auto quant = select(false, true);
        for (const auto p : sys) {
            GGML_ASSERT(!std::binary_search(quant.begin(), quant.end(), p));
        }
        GGML_ASSERT(std::includes(quant.begin(), quant.end(), active.begin(), active.end()));
        const auto neither = select(false, false);
        const auto system_only = select(true, false);
        for (const auto p : active) {
            GGML_ASSERT(!std::binary_search(neither.begin(), neither.end(), p));
            GGML_ASSERT(!std::binary_search(system_only.begin(), system_only.end(), p));
        }
        for (const auto p : sys) {
            GGML_ASSERT(!std::binary_search(neither.begin(), neither.end(), p));
            GGML_ASSERT(std::binary_search(system_only.begin(), system_only.end(), p));
        }
    }
    std::puts("dynamic KV compaction pins, rolling FP16, quantized visibility, and four-tier layout: PASS");
}
