#pragma once

// benchmark instrumentation: scoped timers + iteration counters, dumped as one BENCH_PROF JSON line.
// header-only: function-local statics in inline functions are shared across translation units, so no
// CMake changes are needed and every instrumented build reports the exact same fields.

#include "ggml.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

struct bench_prof_acc {
    std::atomic<int64_t>  total_us   {0};
    std::atomic<int64_t>  min_us     {INT64_MAX};
    std::atomic<int64_t>  max_us     {0};
    std::atomic<uint64_t> count      {0};
    std::atomic<uint64_t> inner_iters{0};
};

struct bench_prof_registry {
    std::mutex mtx;
    std::vector<std::pair<std::string, bench_prof_acc *>> accs;
};

inline bench_prof_registry & bench_prof_registry_get() {
    static bench_prof_registry r;
    return r;
}

inline bench_prof_acc & bench_prof_acc_get(const char * name) {
    static std::mutex init_mtx;
    static std::vector<std::pair<std::string, bench_prof_acc *>> & init = bench_prof_registry_get().accs;
    // fast path: registration happens once per call site, lookup is per dump
    std::lock_guard<std::mutex> lock(init_mtx);
    for (auto & p : init) {
        if (p.first == name) {
            return *p.second;
        }
    }
    bench_prof_acc * acc = new bench_prof_acc();
    init.emplace_back(name, acc);
    return *acc;
}

class bench_prof_scope {
public:
    bench_prof_scope(bench_prof_acc & acc, uint64_t iters) : acc(acc), t0(ggml_time_us()), iters(iters) {}
    ~bench_prof_scope() {
        const int64_t dt = ggml_time_us() - t0;
        acc.total_us += dt;
        int64_t cur_min = acc.min_us.load();
        while (dt < cur_min && !acc.min_us.compare_exchange_weak(cur_min, dt)) {}
        int64_t cur_max = acc.max_us.load();
        while (dt > cur_max && !acc.max_us.compare_exchange_weak(cur_max, dt)) {}
        acc.count      += 1;
        acc.inner_iters += iters;
    }
private:
    bench_prof_acc & acc;
    const int64_t    t0;
    const uint64_t   iters;
};

#define BPROF_CONCAT_(a, b) a##b
#define BPROF_CONCAT(a, b) BPROF_CONCAT_(a, b)
#define BPROF_SCOPE(name, iters) \
    static bench_prof_acc & BPROF_CONCAT(bprof_acc_, __LINE__) = bench_prof_acc_get(name); \
    bench_prof_scope BPROF_CONCAT(bprof_scope_, __LINE__)(BPROF_CONCAT(bprof_acc_, __LINE__), (uint64_t) (iters))
#define BPROF_SCOPE_N(name) BPROF_SCOPE(name, 0)

// dump all accumulators as one JSON line; deltas are computed by the collector across successive dumps
inline void bench_prof_dump(const char * event, int32_t id_slot, int64_t id_task) {
    bench_prof_registry & r = bench_prof_registry_get();
    std::string out = "BENCH_PROF {\"event\":\"";
    out += event;
    out += "\",\"slot\":";
    out += std::to_string(id_slot);
    out += ",\"task\":";
    out += std::to_string(id_task);
    {
        std::lock_guard<std::mutex> lock(r.mtx);
        for (const auto & p : r.accs) {
            const bench_prof_acc & a = *p.second;
            out += ",\"";
            out += p.first;
            out += "\":{\"us\":";
            out += std::to_string(a.total_us.load());
            out += ",\"n\":";
            out += std::to_string(a.count.load());
            out += ",\"iters\":";
            out += std::to_string(a.inner_iters.load());
            out += ",\"min\":";
            out += std::to_string(a.min_us.load());
            out += ",\"max\":";
            out += std::to_string(a.max_us.load());
            out += "}";
        }
    }
    out += "}";
    fprintf(stderr, "%s\n", out.c_str());
    fflush(stderr);
}
