// In-process llama.cpp inference for Qode. No HTTP listener is created.
// C ABI: one engine per process, one active request per engine.
#include "arg.h"
#include "common.h"
#include "llama.h"
#include "server-context.h"
#include "server-stream.h"

#include <atomic>
#include <functional>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#define QODE_EXPORT __declspec(dllexport)
#else
#define QODE_EXPORT __attribute__((visibility("default")))
#endif

namespace {
std::mutex lifecycle;
bool live = false;
std::once_flag common_once;
thread_local std::string last_error;

struct engine {
    common_params params;
    std::unique_ptr<server_context> context;
    std::unique_ptr<server_routes> routes;
    std::thread loop;
    std::atomic<bool> failed{false};
    std::mutex requests;
    bool backend = false;
    bool streams = false;

    ~engine() {
        if (loop.joinable()) {
            context->terminate();
            loop.join();
        }
        routes.reset();
        context.reset();
        if (streams) server_stream_session_manager_stop();
        if (backend) llama_backend_free();
    }

    void open(int argc, const char * const * argv) {
        std::call_once(common_once, [] { common_init(); });
        std::vector<std::string> args;
        for (int i = 0; i < argc; ++i) args.emplace_back(argv[i]);
        std::vector<char *> ptrs;
        for (auto & arg : args) ptrs.push_back(&arg[0]);
        ptrs.push_back(nullptr);
        if (!common_params_parse(argc, ptrs.data(), params, LLAMA_EXAMPLE_SERVER))
            throw std::runtime_error("Invalid llama.cpp arguments");
        if (params.model.path.empty() || !params.model.hf_repo.empty())
            throw std::runtime_error("Specify a local GGUF with -m");
        if (params.n_parallel < 1) params.n_parallel = 1;
        if (params.dynamic_kv && params.lora_adapters.empty() && !params.kv_unified) {
            namespace fs = std::filesystem;
            const auto model_path = fs::canonical(params.model.path);
            const auto dir = fs::current_path()/".qode-response-tables";
            fs::create_directories(dir);
            fs::permissions(dir, fs::perms::owner_all, fs::perm_options::replace);
            params.qode_response_dir = dir.string();
            // Include the model file and runtime options, not the UI model alias alone.
            params.qode_response_identity = json{
                {"model", model_path.string()}, {"size", fs::file_size(model_path)},
                {"mtime", fs::last_write_time(model_path).time_since_epoch().count()},
                {"args", args}, {"format", 1}
            }.dump();
        }
        if (params.dynamic_kv) {
            LOG_INF("native dynamic KV: response directory=%s enabled=%d\n",
                    params.qode_response_dir.c_str(), !params.qode_response_dir.empty());
        }
        params.sleep_idle_seconds = -1;
        params.endpoint_metrics = true;
        if (params.model_alias.empty()) params.model_alias.insert(params.model.get_name());
        llama_backend_init();
        backend = true;
        llama_numa_init(params.numa);
        server_stream_session_manager_start();
        streams = true;
        context = std::make_unique<server_context>();
        routes = std::make_unique<server_routes>(params, *context);
        if (!context->load_model(params)) throw std::runtime_error("Model load failed; inspect llama.cpp logs");
        routes->update_meta(*context);
        loop = std::thread([this] {
            try {
                context->start_loop();
            } catch (...) {
                failed.store(true);
                context->terminate();
            }
        });
        // Synchronize with the actual running task queue before returning the handle.
        auto reader = context->get_response_reader();
        server_task task(SERVER_TASK_TYPE_METRICS);
        task.id = reader.get_new_id();
        reader.post_task(std::move(task));
        auto ready = reader.next([this] { return failed.load(); });
        if (!ready || ready->is_error()) throw std::runtime_error("Inference queue failed to start");
    }
};

using emit_fn = int (*)(int kind, int status, const char * data, size_t length, void * user);
using stop_fn = int (*)(void * user);
// kind: 0 = response status, 1 = body bytes, 2 = end, 3 = native error.
int emit(emit_fn cb, void * user, int kind, int status, const std::string & data = {}) {
    return cb(kind, status, data.data(), data.size(), user);
}
}

extern "C" {
QODE_EXPORT int qode_inference_abi_version() { return 1; }
QODE_EXPORT const char * qode_inference_last_error() { return last_error.c_str(); }

QODE_EXPORT void * qode_inference_open(int argc, const char * const * argv) {
    std::lock_guard<std::mutex> lock(lifecycle);
    last_error.clear();
    try {
        if (live) throw std::runtime_error("Only one engine per process is supported");
        if (argc < 1 || !argv) throw std::runtime_error("Missing arguments");
        auto e = std::make_unique<engine>();
        e->open(argc, argv);
        live = true;
        return e.release();
    } catch (const std::exception & ex) {
        last_error = ex.what();
    } catch (...) {
        last_error = "Unknown native initialization error";
    }
    return nullptr;
}

// Cancellation is polled by the existing response reader, including during prefill.
// Return 0 on completed response, 1 on cancellation, -1 on native error.
// Callbacks must remain alive until this function returns.
QODE_EXPORT int qode_inference_request(void * handle, const char * route, const char * body,
                                      emit_fn cb, stop_fn stop, void * user) {
    if (!handle || !route || !body || !cb) return -1;
    auto & e = *static_cast<engine *>(handle);
    std::lock_guard<std::mutex> lock(e.requests);
    bool aborted = false;
    const std::function<bool()> should_stop = [&] {
        return aborted || e.failed.load() || (stop && stop(user));
    };
    try {
        const std::string path(route);
        server_http_req req{{}, {}, path, "", body, {}, should_stop};
        server_http_res_ptr res;
        if (path == "/v1/chat/completions") res = e.routes->post_chat_completions(req);
        else if (path == "/v1/responses") res = e.routes->post_responses_oai(req);
        else if (path == "/v1/models") res = e.routes->get_models(req);
        else if (path == "/apply-template") res = e.routes->post_apply_template(req);
        else if (path == "/tokenize") res = e.routes->post_tokenize(req);
        else if (path == "/detokenize") res = e.routes->post_detokenize(req);
        else throw std::runtime_error("Unsupported native route");
        if (!res) throw std::runtime_error("No native response");
        struct completion_guard {
            server_http_res & response;
            ~completion_guard() { try { response.on_complete(); } catch (...) {} }
        } guard{*res};
        const int status = res->status;
        aborted = emit(cb, user, 0, status, res->content_type) != 0;
        if (res->is_stream()) {
            while (!should_stop()) {
                std::string chunk;
                const bool more = res->next(chunk);
                if (!chunk.empty() && emit(cb, user, 1, status, chunk)) aborted = true;
                if (!more) break;
            }
        } else if (!should_stop() && !res->data.empty()) {
            aborted = emit(cb, user, 1, status, res->data) != 0;
        }
        if (e.failed.load()) throw std::runtime_error("Inference loop stopped unexpectedly");
        if (should_stop()) return 1;
        emit(cb, user, 2, status);
        return 0;
    } catch (const std::exception & ex) {
        emit(cb, user, 3, 500, ex.what());
        return -1;
    } catch (...) {
        emit(cb, user, 3, 500, "Unknown native request error");
        return -1;
    }
}

// Caller must wait for all requests to return before closing.
QODE_EXPORT void qode_inference_close(void * handle) {
    if (!handle) return;
    std::lock_guard<std::mutex> lock(lifecycle);
    delete static_cast<engine *>(handle);
    live = false;
}
}
