#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdint>
#include <memory>
#include <vector>

// A selected row remains visible outside the quantized window. Causality and
// sequence membership are still checked by the caller.
inline bool llama_turn_row_visible(int32_t key, int32_t query, uint32_t window,
        const std::vector<uint32_t> * selected) {
    return !window || int64_t(query) - key < window ||
            (selected && std::binary_search(selected->begin(), selected->end(), uint32_t(key)));
}

// One append/overwrite stream for one projection of a full attention layer.
// Logical positions address the file. Attention reads physical KV cells.
struct llama_turn_rows {
    struct close_file {
        void operator()(FILE * f) const { std::fclose(f); }
    };
    std::unique_ptr<FILE, close_file> file;
    bool dynamic = false;
    bool failed = false;
    size_t width = 0;
    std::vector<int32_t> cells;
    std::vector<bool> archived;
    std::shared_ptr<const std::vector<uint32_t>> selected;
    std::shared_ptr<const std::vector<uint32_t>> pins;
    std::shared_ptr<const std::vector<uint32_t>> system;
    std::shared_ptr<const std::vector<uint32_t>> current;
    bool precision_system = false;
    bool precision_current = false;
    uint32_t qwindow = 0;

    bool is_system(uint32_t p) const {
        return system && std::binary_search(system->begin(), system->end(), p);
    }
    bool is_current(uint32_t p) const {
        return current && std::binary_search(current->begin(), current->end(), p);
    }
    const ggml_fp16_t * fp16_row(uint32_t p, int32_t cell) const {
        if (!selected || cell < 0 || p >= cells.size() || cells[p] != cell || !width) {
            return nullptr;
        }
        const auto it = std::lower_bound(selected->begin(), selected->end(), p);
        if (it == selected->end() || *it != p) {
            return nullptr;
        }
        return data.data() + (it - selected->begin())*width;
    }
    uint32_t swa_window = 0;
    std::vector<ggml_fp16_t> data;
    std::vector<ggml_fp16_t> batch;

    bool seek(size_t pos) {
        const uint64_t offset = uint64_t(pos)*width*sizeof(ggml_fp16_t);
#ifdef _WIN32
        return _fseeki64(file.get(), offset, SEEK_SET) == 0;
#else
        return fseeko(file.get(), offset, SEEK_SET) == 0;
#endif
    }

    void fail() {
        if (!failed) {
            std::fprintf(stderr, "dynamic KV: FP16 archive I/O failed, missing rows will remain quantized\n");
        }
        failed = true;
        file.reset();
    }

    // Restore only rows inside the final common prefix after checkpoint rollback.
    size_t refresh(std::shared_ptr<const std::vector<uint32_t>> next, size_t past, bool persist) {
        if (!past) {
            file.reset();
            failed = false;
        }
        dynamic = persist;
        cells.resize(std::min(past, cells.size()));
        archived.resize(std::min(past, archived.size()));
        std::vector<ggml_fp16_t> replacement(next->size()*width);
        size_t restored = 0;
        for (size_t i = 0; i < next->size(); ++i) {
            const auto pos = (*next)[i];
            if (pos >= cells.size() || cells[pos] < 0) {
                continue;
            }
            auto * dst = replacement.data() + i*width;
            const auto it = std::lower_bound(selected->begin(), selected->end(), pos);
            if (it != selected->end() && *it == pos) {
                std::copy_n(data.data() + (it-selected->begin())*width, width, dst);
            } else if (file && pos < archived.size() && archived[pos] && seek(pos) &&
                    std::fread(dst, sizeof(*dst), width, file.get()) == width) {
                ++restored;
            } else {
                if (file && pos < archived.size() && archived[pos]) {
                    fail();
                }
                cells[pos] = -1;
            }
        }
        data.swap(replacement);
        selected = std::move(next);
        return restored;
    }

    // One attention input is shared by the microbatch: keep the union of its recent windows.
    void slide(const int32_t * pos, size_t count) {
        if (!swa_window || !count) {
            return;
        }
        const auto bounds = std::minmax_element(pos, pos + count);
        GGML_ASSERT(*bounds.first >= 0);
        const uint32_t first = uint32_t(std::max<int64_t>(0, int64_t(*bounds.first) - swa_window + 1));
        const uint32_t last = uint32_t(*bounds.second);
        auto next = std::make_shared<std::vector<uint32_t>>();
        if (pins) {
            *next = *pins;
        }
        for (uint32_t p = first; p <= last; ++p) {
            if ((precision_system || !is_system(p)) && (precision_current || !is_current(p))) {
                next->push_back(p);
            }
        }
        std::sort(next->begin(), next->end());
        next->erase(std::unique(next->begin(), next->end()), next->end());
        refresh(std::move(next), *bounds.first, true);
    }

    void capture(const int32_t * pos, const int64_t * idx, const char * src, size_t stride,
                 size_t count, size_t dim) {
        if (!width) {
            width = dim;
            data.resize(selected->size()*width);
        }
        GGML_ASSERT(dim == width);
        batch.resize(count*width);
        for (size_t i = 0; i < count; ++i) {
            GGML_ASSERT(pos[i] >= 0 && idx[i] >= 0);
            const auto p = uint32_t(pos[i]);
            if (cells.size() <= p) {
                cells.resize(size_t(p)+1, -1);
            }
            cells[p] = int32_t(idx[i]);
            if (archived.size() <= p) {
                archived.resize(size_t(p)+1, false);
            }
            archived[p] = false;
            if (!precision_system && is_system(p)) {
                continue;
            }
            auto * row = batch.data() + i*width;
            ggml_fp32_to_fp16_row(reinterpret_cast<const float *>(src + i*stride), row, width);
            const auto it = std::lower_bound(selected->begin(), selected->end(), p);
            if (it != selected->end() && *it == p) {
                std::copy_n(row, width, data.data() + (it-selected->begin())*width);
            }
        }
        if (!dynamic || failed) {
            return;
        }
        for (size_t i = 0; i < count;) {
            // System rows are either pinned in memory or quantized by policy, never archived.
            if (is_system(pos[i])) {
                ++i;
                continue;
            }
            if (!file) {
                file.reset(std::tmpfile());
            }
            size_t j = i + 1;
            while (j < count && pos[j] == pos[j-1] + 1 && !is_system(pos[j])) {
                ++j;
            }
            const size_t len = width*(j-i);
            if (!file || !seek(pos[i]) ||
                    std::fwrite(batch.data() + i*width, sizeof(ggml_fp16_t), len, file.get()) != len) {
                fail();
                return;
            }
            for (size_t a = i; a < j; ++a) {
                archived[pos[a]] = true;
            }
            i = j;
        }
    }

    void overlay(ggml_fp16_t * out, size_t n) const {
        for (size_t i = 0; i < selected->size(); ++i) {
            const auto pos = (*selected)[i];
            if (pos < cells.size() && cells[pos] >= 0 && size_t(cells[pos]) < n) {
                std::copy_n(data.data() + i*width, width, out + cells[pos]*width);
            }
        }
    }
};


// Each code identifies a source cell and precision. The quantized pinned code
// bypasses the optional response window. FP16 matches are additional history rows.
inline std::vector<int32_t> llama_partitioned_kv_plan(
        const int32_t * positions, int32_t n_cells, size_t capacity,
        const llama_turn_rows & k, const llama_turn_rows & v) {
    std::vector<int32_t> ordered;
    for (int32_t c = 0; c < n_cells; ++c) {
        if (positions[c] >= 0) {
            ordered.push_back(c);
        }
    }
    std::sort(ordered.begin(), ordered.end(), [&](int32_t a, int32_t b) {
        return positions[a] < positions[b];
    });
    std::vector<int32_t> system, response, matched, current;
    for (int32_t c : ordered) {
        const uint32_t p = positions[c];
        const bool fp16 = k.fp16_row(p, c) && v.fp16_row(p, c);
        if (k.is_system(p)) {
            // An exclusive FP16 system cell has no quantized payload to fall back to.
            GGML_ASSERT(!k.precision_system || fp16);
            system.push_back((k.precision_system ? n_cells : 2*n_cells) + c);
        } else if (k.is_current(p)) {
            current.push_back((k.precision_current && fp16 ? n_cells : 2*n_cells) + c);
        } else {
            response.push_back(c);
            if (fp16) {
                matched.push_back(n_cells + c);
            }
        }
    }
    // Mandatory rows and the response table always fit. Extra history is bounded.
    const size_t base = system.size() + response.size() + current.size();
    GGML_ASSERT(base <= capacity);
    if (matched.size() > capacity - base) {
        matched.resize(capacity - base);
    }
    std::vector<int32_t> result;
    result.reserve(capacity);
    for (const auto * tier : {&system, &response, &current, &matched}) {
        result.insert(result.end(), tier->begin(), tier->end());
    }
    result.resize(capacity, -1);
    return result;
}
