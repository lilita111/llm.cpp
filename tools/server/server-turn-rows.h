#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

struct server_turn_message {
    std::string role;
    std::string text;
    std::string tool_query = {};
    // Chat templates can join structured content blocks without adding separators.
    std::string text_compact = {};
};

inline void server_turn_append_text(std::string & text, const std::string & part) {
    if (!text.empty()) {
        text += '\n';
    }
    text += part;
}

// Match complete terms. Ignore short ASCII words unless they are the entire query.
inline std::set<std::string> server_turn_terms(const std::string & text) {
    std::set<std::string> terms;
    std::string word;
    for (unsigned char c : text) {
        if (c >= 'A' && c <= 'Z') {
            c += 'a' - 'A';
        }
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c >= 128) {
            word += char(c);
        } else if (!word.empty()) {
            terms.insert(word);
            word.clear();
        }
    }
    if (!word.empty()) {
        terms.insert(word);
    }
    return terms;
}

// Build a table of readable inputs and their following assistant bodies.
// All offsets refer to the original text; no prefix is inserted or replayed.
struct server_turn_range {
    size_t message;
    size_t start;
    size_t length;
};

struct server_turn_slot {
    std::vector<server_turn_range> inputs;
    size_t reply;
    size_t score;
};

inline std::vector<server_turn_slot> server_rank_turns(const std::vector<server_turn_message> & messages) {
    const size_t none = messages.size();
    size_t latest = none;
    for (size_t i = 0; i < none; ++i) {
        if (messages[i].role == "user") {
            latest = i;
        }
    }
    if (latest == none) {
        return {};
    }
    std::string question;
    std::vector<server_turn_slot> slots;
    size_t reply = none;
    for (size_t i = none; i-- > 0;) {
        const auto & msg = messages[i];
        if (msg.role == "assistant") {
            if (!msg.text.empty()) {
                reply = i;
            }
            continue;
        }
        const bool user = msg.role == "user";
        if (!user && msg.role != "tool" && msg.role != "document") {
            continue;
        }
        const auto & text = msg.text;
        server_turn_slot plain{{}, reply, 0};
        const auto add_plain = [&](size_t from, size_t to) {
            if (to <= from) {
                return;
            }
            if (i == latest) {
                question += text.substr(from, to-from) + " ";
            } else {
                plain.inputs.push_back({i, from, to-from});
            }
        };
        size_t from = 0;
        size_t search = 0;
        while (search < text.size()) {
            const auto tag = text.find("<document", search);
            if (tag == std::string::npos) {
                break;
            }
            search = tag + 9;
            if (search == text.size() || std::string(" >\t\r\n").find(text[search]) == std::string::npos) {
                continue;
            }
            const auto open = text.find('>', search);
            if (open == std::string::npos || text[open-1] == '/') {
                continue;
            }
            const auto close = text.find("</document>", open+1);
            if (close == std::string::npos) {
                break;
            }
            add_plain(from, tag);
            if (close > open+1) {
                slots.push_back({{{i, open+1, close-open-1}}, reply, 0});
            }
            search = from = close + 11;
        }
        add_plain(from, text.size());
        if (!plain.inputs.empty() && (!user || (reply != none && reply == i+1))) {
            slots.push_back(std::move(plain));
        }
        if (user) {
            reply = none;
        }
    }

    const auto query = server_turn_terms(question);
    for (auto & slot : slots) {
        std::string source = messages[slot.inputs.front().message].tool_query;
        for (const auto & part : slot.inputs) {
            source += " " + messages[part.message].text.substr(part.start, part.length);
        }
        if (slot.reply != none) {
            source += " " + messages[slot.reply].text;
        }
        for (const auto & word : server_turn_terms(source)) {
            if (word.size() >= 3 || query.size() == 1) {
                slot.score += query.count(word);
            }
        }
    }
    slots.erase(std::remove_if(slots.begin(), slots.end(), [](const server_turn_slot & s) {
        return !s.score;
    }), slots.end());
    std::stable_sort(slots.begin(), slots.end(), [](const server_turn_slot & a, const server_turn_slot & b) {
        return a.score > b.score;
    });
    return slots;
}

struct server_external_turn {
    std::string question;
    std::string answer;
    std::string path;
    uint32_t rows;
};

// Translate only winning local text into positions in the existing quantized sequence.
inline std::vector<uint32_t> server_match_turn_rows(const std::string & rendered,
        const std::vector<size_t> & ends, const std::vector<server_turn_message> & messages, size_t budget,
        size_t * selected_slots = nullptr, bool pin_current = true, size_t dynamic_cap = 0,
        size_t context_cap = 0, size_t * pinned_rows = nullptr,
        const std::vector<server_external_turn> & external = {},
        std::vector<std::pair<std::string, uint32_t>> * external_selected = nullptr,
        uint32_t * latest_first = nullptr) {
    if (selected_slots) {
        *selected_slots = 0;
    }
    if (pinned_rows) {
        *pinned_rows = 0;
    }
    if (external_selected) {
        external_selected->clear();
    }
    if (latest_first) {
        *latest_first = uint32_t(ends.size());
    }
    std::vector<server_turn_message> combined;
    if (external_selected) {
        for (const auto & entry : external) {
            combined.push_back({"user", entry.question});
            combined.push_back({"assistant", entry.answer});
        }
    }
    const size_t offset = combined.size();
    combined.insert(combined.end(), messages.begin(), messages.end());
    const auto ranked = server_rank_turns(combined);
    if (!pin_current && (ranked.empty() || (!budget && !dynamic_cap))) {
        return {};
    }
    std::vector<size_t> starts(messages.size(), std::string::npos);
    std::vector<size_t> lengths(messages.size(), 0);
    size_t cursor = rendered.size();
    size_t latest = messages.size();
    for (size_t i = messages.size(); i-- > 0;) {
        if (messages[i].role == "user" && latest == messages.size()) {
            latest = i;
        }
        const auto & text = messages[i].text;
        if (text.empty()) {
            continue;
        }
        const std::string * matched = &text;
        auto found = cursor < matched->size() ? std::string::npos : rendered.rfind(*matched, cursor-matched->size());
        if (found == std::string::npos && !messages[i].text_compact.empty() && messages[i].text_compact != text) {
            matched = &messages[i].text_compact;
            found = cursor < matched->size() ? std::string::npos : rendered.rfind(*matched, cursor-matched->size());
        }
        std::string trimmed;
        if (found == std::string::npos) {
            for (const auto * candidate : {&text, &messages[i].text_compact}) {
                trimmed = *candidate;
                while (!trimmed.empty() && std::isspace(static_cast<unsigned char>(trimmed.back()))) {
                    trimmed.pop_back();
                }
                if (trimmed.size() == candidate->size()) {
                    continue;
                }
                matched = &trimmed;
                found = cursor < matched->size() ? std::string::npos : rendered.rfind(*matched, cursor-matched->size());
                if (found != std::string::npos) {
                    break;
                }
            }
        }
        if (found == std::string::npos) {
            if ((dynamic_cap || context_cap) && pin_current && (i == latest || messages[i].role == "system" || messages[i].role == "developer")) {
                throw std::invalid_argument("cannot locate mandatory FP16 prompt in rendered tokens: role=" + messages[i].role + " index=" + std::to_string(i) + " message_bytes=" + std::to_string(text.size()) + " compact_bytes=" + std::to_string(messages[i].text_compact.size()) + " rendered_bytes=" + std::to_string(rendered.size()) + " cursor=" + std::to_string(cursor) + " full_text_anywhere=" + std::to_string(rendered.find(text) != std::string::npos) + " compact_text_anywhere=" + std::to_string(!messages[i].text_compact.empty() && rendered.find(messages[i].text_compact) != std::string::npos) + " rendered_rows=" + std::to_string(ends.size()));
            }
            if (i == latest) {
                return {};
            }
            continue;
        }
        cursor = found;
        starts[i] = cursor;
        lengths[i] = matched->size();
    }
    if (latest_first && latest < starts.size() && starts[latest] != std::string::npos) {
        *latest_first = std::upper_bound(ends.begin(), ends.end(), starts[latest])-ends.begin();
    }
    std::vector<uint32_t> positions;
    std::vector<bool> used(ends.size(), false);
    if (pin_current) {
        for (size_t i = 0; i < messages.size(); ++i) {
            if (starts[i] == std::string::npos ||
                    (i != latest && messages[i].role != "system" && messages[i].role != "developer")) {
                continue;
            }
            const size_t end = starts[i] + lengths[i];
            const size_t first = std::upper_bound(ends.begin(), ends.end(), starts[i]) - ends.begin();
            for (size_t j = first; j < ends.size() && (!j || ends[j-1] < end); ++j) {
                if (!used[j]) {
                    positions.push_back(j);
                    used[j] = true;
                }
            }
        }
    }
    // Pinned instructions occupy part of the selected FP16 bank. The rolling
    // quantized sequence is canonical: an overlay does not add logical tokens.
    if (pinned_rows) {
        *pinned_rows = positions.size();
    }
    if (dynamic_cap && positions.size() > dynamic_cap) {
        throw std::invalid_argument("mandatory FP16 prompt requires " + std::to_string(positions.size()) +
                " tokens, exceeding --dyncap " + std::to_string(dynamic_cap));
    }
    if (context_cap && ends.size() > context_cap) {
        throw std::invalid_argument("prompt exceeds available slot context size");
    }
    budget = dynamic_cap ? dynamic_cap : budget + positions.size();
    if (context_cap) {
        budget = std::min(budget, context_cap);
    }
    size_t external_rows = 0;
    std::set<size_t> used_external;
    for (const auto & slot : ranked) {
        if (positions.size()+external_rows >= budget) {
            break;
        }
        if (slot.inputs.front().message < offset) {
            const size_t index = slot.inputs.front().message/2;
            const auto & entry = external.at(index);
            if (!entry.rows || used_external.count(index)) {
                continue;
            }
            if (entry.rows > budget-positions.size()-external_rows) {
                continue;
            }
            external_selected->emplace_back(entry.path, entry.rows);
            external_rows += entry.rows;
            used_external.insert(index);
            if (selected_slots) {
                ++*selected_slots;
            }
            continue;
        }
        auto ranges = slot.inputs;
        for (auto & range : ranges) {
            range.message -= offset;
        }
        if (slot.reply < combined.size() && slot.reply >= offset) {
            const size_t reply = slot.reply-offset;
            ranges.push_back({reply, 0, messages[reply].text.size()});
        }
        std::vector<uint32_t> extra;
        bool fits = true;
        for (const auto & part : ranges) {
            if (starts[part.message] == std::string::npos) {
                fits = false;
                break;
            }
            const size_t start = starts[part.message] + part.start;
            const size_t first = start ? size_t(std::lower_bound(ends.begin(), ends.end(), start)-ends.begin()) + 1 : 0;
            const size_t last = std::upper_bound(ends.begin(), ends.end(), start+part.length)-ends.begin();
            if (first >= last) {
                fits = false;
                break;
            }
            for (size_t j = first; j < last; ++j) {
                if (!used[j]) {
                    extra.push_back(j);
                    // Count unique rows after collecting the complete response-table entry.
                }
            }
            if (!fits) {
                break;
            }
        }
        if (!fits) {
            continue;
        }
        std::sort(extra.begin(), extra.end());
        extra.erase(std::unique(extra.begin(), extra.end()), extra.end());
        if (extra.size() > budget - positions.size() - external_rows) {
            // Drop the whole overflowing entry. A capped selection stops here,
            // rather than filling the remaining space with lower-ranked entries.
            if (dynamic_cap || (context_cap && budget == context_cap)) {
                break;
            }
            continue;
        }
        if (!extra.empty()) {
            for (auto row : extra) {
                used[row] = true;
                positions.push_back(row);
            }
            if (selected_slots) {
                ++*selected_slots;
            }
        }
    }
    std::sort(positions.begin(), positions.end());
    return positions;
}
