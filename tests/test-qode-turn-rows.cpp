#include "../tools/server/server-turn-rows.h"

#include <cstdlib>
#include <iostream>

static void check(bool condition, const char * message) {
    if (!condition) {
        std::cerr << message << std::endl;
        std::exit(1);
    }
}

int main() {
    const std::vector<server_turn_message> history = {
        {"user", "needle old"},
        {"assistant", "local answer"},
        {"user", "needle copper zinc"},
    };
    const std::string rendered = "needle old\nlocal answer\nneedle copper zinc";
    std::vector<size_t> ends;
    for (size_t i = 1; i <= rendered.size(); ++i) {
        ends.push_back(i);
    }
    const std::vector<server_external_turn> external = {
        {"needle copper", "zinc", "first.fp16", 3},
        {"needle zinc", "copper", "second.fp16", 2},
        {"unrelated", "irrelevant", "miss.fp16", 1},
        {"needle copper zinc", "needle", "too-big.fp16", 100},
    };
    size_t pinned = 0;
    uint32_t first = 0;
    const auto ordinary = server_match_turn_rows(rendered, ends, history, 128, nullptr, true, 0, 128, &pinned);
    check(ordinary.size() > pinned, "local history selected");

    std::vector<std::pair<std::string, uint32_t>> selected;
    const auto shared = server_match_turn_rows(rendered, ends, history, 128, nullptr, true, pinned+5, 128, &pinned,
            external, &selected, &first);
    check(shared.size() == pinned, "foreign positions must not be inserted into local rows");
    check(selected.size() == 2, "two relevant tables selected");
    check(selected[0].first == "second.fp16" && selected[1].first == "first.fp16", "rank and tie order");
    check(first == rendered.find("needle copper zinc"), "latest row start");
    check(shared.size()+selected[0].second+selected[1].second == pinned+5, "shared budget");

    const auto disabled = server_match_turn_rows(rendered, ends, history, 128, nullptr, true, 0, 128, nullptr,
            {}, &selected);
    check(selected.empty(), "off clears external selection");
    check(disabled == ordinary, "off retains the original local matcher");
}
