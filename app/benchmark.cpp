#include "arg.h"
#include "common.h"
#include "server-context.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>

namespace {

namespace fs = std::filesystem;

constexpr int n_predict = 128;

struct benchmark_loop {
    server_context & server;
    std::thread worker;

    explicit benchmark_loop(server_context & server) : server(server), worker([&server] { server.start_loop(); }) {}

    ~benchmark_loop() {
        server.terminate();
        worker.join();
    }
};

json benchmark_model(const std::string & model, const std::string & prompt, const fs::path & cache) {
    fs::create_directory(cache);

    common_params params;
    params.model_alias = {model};
    params.no_mmproj = true;
    params.n_ctx = 2048;
    params.n_parallel = 1;
    params.cache_ram_mib = 1024;
    params.cache_ram_explicit = true;
    params.save_prefixes = true;
    params.cache_disk_per_model = true;
    params.cache_disk_path = cache.string();
    postprocess_cpu_params(params.cpuparams);
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);

    const int64_t start = ggml_time_us();
    if (fs::u8path(model).extension() == ".gguf" && fs::is_regular_file(fs::u8path(model))) {
        params.model.path = model;
    } else {
        params.model.hf_repo = model;
        params.hf_token = common_get_env("HF_TOKEN");
        auto handler = common_models_handler_init(params, LLAMA_EXAMPLE_BENCH);
        if (common_models_handler_is_preset_repo(handler)) {
            throw std::runtime_error("expected a GGUF model repository");
        }
        common_models_handler_apply(handler, params);
        if (params.model.path.empty()) {
            throw std::runtime_error("could not resolve or download GGUF weights");
        }
    }

    json result;
    size_t n_prompt = 0;
    {
        server_context server;
        server_routes routes(params, server);
        if (!server.load_model(params)) {
            throw std::runtime_error("could not load model");
        }
        routes.update_meta(server);
        const auto meta = server.get_meta();
        const double ready_ms = (ggml_time_us() - start) / 1000.0;
        const auto tokens = common_tokenize(server.get_llama_context(), prompt, true, false);
        n_prompt = tokens.size();
        if (tokens.empty() || n_prompt + n_predict > static_cast<size_t>(meta.slot_n_ctx)) {
            throw std::runtime_error("prompt is empty after tokenization or exceeds the benchmark context");
        }

        const json body = {
            {"prompt", tokens}, {"n_predict", n_predict}, {"temperature", 0}, {"seed", 42},
            {"stream", false}, {"ignore_eos", true}, {"cache_prompt", true},
        };
        const std::function<bool()> should_stop = [] { return false; };
        const server_http_req request{{}, {}, "/completion", {}, body.dump(), {}, should_stop};
        benchmark_loop loop(server);
        auto response = routes.post_completions(request);
        if (!response || response->status != 200) {
            throw std::runtime_error(response ? response->data : "no completion response");
        }
        response->on_complete();
        auto timings = json::parse(response->data).at("timings");
        if (timings.at("cache_n").get<int>() != 0 ||
                timings.at("prompt_n").get<size_t>() != n_prompt ||
                timings.at("predicted_n").get<int>() != n_predict) {
            throw std::runtime_error("unexpected benchmark token counts: " + timings.dump());
        }
        result = {
            {"model", model}, {"model_path", params.model.path}, {"build", meta.build_info},
            {"ready_ms", ready_ms}, {"timings", std::move(timings)}, {"cache_dir", cache.string()},
        };
    }

    // The context flushes saved prefixes when it is destroyed.
    int snapshots = 0;
    for (const auto & entry : fs::recursive_directory_iterator(cache)) {
        if (entry.path().extension() == ".cache" && entry.is_regular_file()) {
            ++snapshots;
        }
    }
    if (n_prompt >= 64 && snapshots == 0) {
        throw std::runtime_error("no prefix snapshot was saved");
    }
    result["snapshots"] = snapshots;
    return result;
}

void print_usage() {
    std::puts("Usage: llama benchmark --prompt TEXT MODEL [MODEL ...]\n"
              "Model: Hugging Face owner/repo[:quant] or a local GGUF path.\n"
              "Writes prefix-bench-runs/<run>/results.jsonl and isolated prefix caches.");
}

} // namespace

int llama_benchmark(int argc, char ** argv);

int llama_benchmark(int argc, char ** argv) {
    std::string prompt;
    std::vector<std::string> models;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        if (arg == "--prompt" && i + 1 < argc) {
            prompt = argv[++i];
        } else if (arg.empty() || arg.front() == '-') {
            std::fprintf(stderr, "error: invalid argument '%s'\n", arg.c_str());
            print_usage();
            return 1;
        } else {
            models.push_back(arg);
        }
    }
    if (prompt.find_first_not_of(" \t\r\n") == std::string::npos || models.empty()) {
        std::fputs("error: provide --prompt with non-empty text and at least one model\n", stderr);
        print_usage();
        return 1;
    }

    try {
        const auto stamp = std::chrono::system_clock::now().time_since_epoch().count();
        const fs::path dir = fs::path("prefix-bench-runs") / std::to_string(stamp);
        fs::create_directories(dir.parent_path());
        if (!fs::create_directory(dir)) {
            throw std::runtime_error("benchmark run directory already exists");
        }
        std::ofstream file(dir / "results.jsonl");
        file.exceptions(std::ios::failbit | std::ios::badbit);
        std::printf("Results: %s\n", (dir / "results.jsonl").string().c_str());
        std::fflush(stdout);

        common_init();
        llama_backend_init();
        bool ok = true;
        for (size_t i = 0; i < models.size(); ++i) {
            const auto & model = models[i];
            std::printf("[%zu/%zu] %s\n", i + 1, models.size(), model.c_str());
            std::fflush(stdout);
            json result;
            try {
                result = benchmark_model(model, prompt, dir / std::to_string(i + 1));
                const auto & t = result.at("timings");
                std::printf("  Prompt %d tokens at %.2f tok/s, cached %d, generated %d at %.2f tok/s\n",
                            t.at("prompt_n").get<int>(), t.at("prompt_per_second").get<double>(),
                            t.at("cache_n").get<int>(), t.at("predicted_n").get<int>(),
                            t.at("predicted_per_second").get<double>());
            } catch (const std::exception & e) {
                std::fprintf(stderr, "  Failed: %s\n", e.what());
                result = {{"model", model}, {"error", e.what()}};
                ok = false;
            }
            file << result.dump() << std::endl;
        }
        llama_backend_free();
        return ok ? 0 : 1;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
