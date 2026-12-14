#pragma once

#include <algorithm>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

struct server_turn_message {
    std::string role;
    std::string text;
};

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

// ends[i] is the exclusive byte end of token i in the decoded chat template.
// Only keep rows wholly inside message content. Never promote delimiters.
inline std::vector<uint32_t> server_match_turn_rows(const std::string & rendered,
        const std::vector<size_t> & ends, const std::vector<server_turn_message> & messages, size_t budget, bool dynamic = false) {
    struct span { size_t begin, end; };
    struct candidate { size_t score; span prompt, response; };
    std::vector<candidate> ranked;
    std::vector<span> spans(messages.size());
    size_t cursor = rendered.size();
    size_t latest = messages.size();
    for (size_t i = messages.size(); i-- > 0;) {
        const auto & msg = messages[i];
        if (msg.role == "user" && latest == messages.size()) {
            latest = i;
        }
        if (msg.text.empty()) {
            continue;
        }
        if (cursor < msg.text.size()) {
            return {};
        }
        const size_t pos = rendered.rfind(msg.text, cursor - msg.text.size());
        if (pos == std::string::npos) {
            return {};
        }
        const auto first = std::lower_bound(ends.begin(), ends.end(), pos);
        const auto last = std::upper_bound(ends.begin(), ends.end(), pos + msg.text.size());
        const size_t begin = pos == 0 ? 0 : size_t(first - ends.begin()) + 1;
        const size_t end = last - ends.begin();
        if (begin < end) {
            spans[i] = {begin, end};
        }
        cursor = pos;
    }
    if (latest == messages.size() || spans[latest].end == 0) {
        return {};
    }
    const auto query = server_turn_terms(messages[latest].text);
    for (size_t i = 0; i + 1 < latest; ++i) {
        if (messages[i].role != "user" || messages[i+1].role != "assistant" ||
                !spans[i].end || !spans[i+1].end) {
            continue;
        }
        size_t score = 0;
        for (const auto & term : server_turn_terms(messages[i].text)) {
            if (term.size() >= 3 || query.size() == 1) {
                score += query.count(term);
            }
        }
        if (score) {
            ranked.push_back({score, spans[i], spans[i+1]});
        }
    }
    std::sort(ranked.begin(), ranked.end(), [](const candidate & a, const candidate & b) {
        return a.score != b.score ? a.score > b.score : a.prompt.begin > b.prompt.begin;
    });
    std::vector<uint32_t> positions;
    if (dynamic) {
        // Reserve the current request first, then active tool results and system instructions.
        const auto pin = [&](span range) {
            for (size_t i = range.begin; i < range.end && positions.size() < budget; ++i) {
                positions.push_back(i);
            }
        };
        pin(spans[latest]);
        for (size_t j = messages.size(); j-- > latest + 1;) {
            if (messages[j].role == "tool" || messages[j].role == "document") {
                pin(spans[j]);
            }
        }
        for (size_t j = 0; j < messages.size(); ++j) {
            if (messages[j].role == "system" || messages[j].role == "developer") {
                pin(spans[j]);
            }
        }
    }
    for (const auto & pair : ranked) {
        const size_t cost = (pair.prompt.end - pair.prompt.begin) + (pair.response.end - pair.response.begin);
        if (cost > budget - positions.size()) {
            continue;
        }
        for (const auto & range : {pair.prompt, pair.response}) {
            for (size_t i = range.begin; i < range.end; ++i) {
                positions.push_back(i);
            }
        }
    }
    std::sort(positions.begin(), positions.end());
    return positions;
}
