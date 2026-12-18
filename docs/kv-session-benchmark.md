# Multi-turn KV output quality benchmark

The mixed-precision attention input is ordered system / quantized historical
response table / latest input / extra selected FP16 rows. The last tier can
change every turn; it is **not** just a numerical optimization. Duplicated
matched rows change the attention distribution. Moving them to the end does
not by itself guarantee better cache hits or equivalent answers.

Run paired six-turn coding sessions against the **same model/weight quant**,
context, thread count, seed, sampler and source revision. Each session has
an original 12-module Python checkout repository plus configurable distractor
files. Turns test architectural tracing, a bug fix, an unrelated review,
cross-module changes (with an in-band document), JSON serialization, and
retention of prior requirements.

## Build and run the server benchmark

```sh
cmake -S . -B build -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_QODE_INFERENCE=ON
cmake --build build --target llama-server qode-inference -j 8
python3 scripts/kv_session_bench.py --model /path/model.gguf \
    --server build/bin/llama-server --out results-server --repeats 3 \
    --execute-generated
```

The default matrix is all-FP16, all-Q8, dynamic (with/without prompt precision),
SWA-512 (with/without prompt precision), and dynamic with a quantized-history
window. Use `--cache-k q4_0 --cache-v q8_0` to change the quantized table
independently, `--modes fp16 quant dynamic-pins swa-pins` to run fewer
configurations, and `--extra-files 100 --ctx 32768` for a larger fixture.
Increase context for long outputs. `--repeats 3` rotates execution order.

## Same workload through Qode's integrated native inference path

The optional ABI bridge on this branch exposes the same server context
directly to the existing Qode worker, with no HTTP listener. It is intended
for isolated, single-session comparisons; it does not implement the separate
Qode branch's cross-session response-table sharing.

```sh
python3 scripts/kv_session_bench.py --model /path/model.gguf \
    --worker /path/to/qode/native_inference_worker.py \
    --library build/bin/libqode-inference.so --out results-native \
    --repeats 3 --execute-generated
```

Use the very same llm.cpp build/model for both transports. The Qode repository
also ships the runner. This exercises the persistent native model worker,
not the desktop UI, its prompt assembly, or agent tool orchestration.
The native bridge is optional; it does not replace Qode's production pin.

## Interpret the outputs

- `turns.jsonl`: every actual response, usage, reported timings, time to first
  visible token, wall time, finish reason and named grade checks.
- `summary.json`: exact contract/format checks, separate behavioral-test
  passes, per-turn grades, aggregate elapsed time, cache reuse fraction when
  reported, and exact-text agreement with the all-FP16 baseline.
- `engine.log` per run: verbose native/server KV refresh and prefix reuse logs.
- `config.json`: settings and exact mode arguments.

By default (`--history live`), every model's own answers are passed back on
subsequent turns. This measures end-to-end session quality, including the
effect of earlier wrong edits. In a separate run, use `--history fixed` for
identical reference histories across modes, isolating the current-turn
effect of KV policy. Exact-string agreement is a diagnostic, not a quality
metric. Compare behavior and retention first; compare timings/cache reuse
second. Do not treat a truncated or errored run as a successful result.

**Generated code execution:** `--execute-generated` runs Python emitted by
the model in temporary child processes. This is not a security sandbox; only
enable it on a disposable isolated test machine. Without it the runner
scores prompt understanding, output format, edit scope and Python syntax
but does not claim behavioral correctness. Run `--self-test` without a model
to verify the grader against the six reference turns.

For real complex-repository quality, follow up with held-out real project
tasks, actual tests and Qode's desktop integration tests. This synthetic
fixture is reproducible, not a substitute for SWE-bench or live agent tests.
