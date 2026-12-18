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
    std::shared_ptr<const std::vector<uint32_t>> selected;
    std::shared_ptr<const std::vector<uint32_t>> pins;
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
            } else if (file && seek(pos) && std::fread(dst, sizeof(*dst), width, file.get()) == width) {
                ++restored;
            } else {
                if (file) {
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
            next->push_back(p);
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
        if (!file) {
            file.reset(std::tmpfile());
        }
        for (size_t i = 0; i < count;) {
            size_t j = i + 1;
            while (j < count && pos[j] == pos[j-1] + 1) {
                ++j;
            }
            const size_t len = width*(j-i);
            if (!file || !seek(pos[i]) ||
                    std::fwrite(batch.data() + i*width, sizeof(ggml_fp16_t), len, file.get()) != len) {
                fail();
                return;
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
