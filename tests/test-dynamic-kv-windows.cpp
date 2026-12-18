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
    std::puts("dynamic KV compaction pins, rolling FP16, and quantized visibility: PASS");
}
