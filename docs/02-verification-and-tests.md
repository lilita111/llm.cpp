# Verification and Tests

## Disk cache spec suite

`tools/server/tests/unit/test_cache_disk.py` - the feature acceptance spec:

1. `test_cache_disk_restart` - save on shutdown, restore after restart,
   `__TEST_TAG_PROMPT_CACHE_DISK_LOAD__` in log, `cache_n` == full prompt,
   `prompt_n` == suffix only, exact disk metrics
2. `test_cache_disk_partial_match` - mid-block divergence restores exact count
3. `test_cache_disk_no_match` - no false positives
4. `test_cache_disk_ram_first` - RAM cache wins over disk
5. `test_cache_disk_ram_eviction` - eviction saves to disk, byte-exact metrics
6. `test_cache_disk_broken_file` - corrupt file removed, no restore
7. `test_cache_disk_shared_dir` - two models, one dir, each finds its own
8. `test_cache_disk_lora` - foreign LoRA config not saved
9. `test_cache_disk_partial_prefix` (slow) - interrupted prefill saves prefix

## Results

- 2026-12-07, commit 360a9c228 (build 13026): 8/8 pass, no code edits needed.
- Reasoning fix 93402d127: `test_compat_oai_responses.py` 4/4,
  `test_chat_completion.py` 57/57.
- Partial-prefix feature: non-slow suite 8/8 green; slow test passes.
- 2026-12-08 VPS acceptance as user `agent` (build fa17e0a0f,
  Qwen2.5-0.5B q4_0, -t 4, scripts/vps-acceptance-test.sh): PASS.
  cold cache_n=0 -> 2nd turn RAM restore 19400/50 -> clean stop wrote
  model-<hash>/<compat>-<hash>.cache -> restart restored 19399 tokens
  from disk (1-token prefill), `selected disk prefix` 0.223 GiB.

## How to run (dev box)

```bash
cd /home/izzy/llm-benchmark
cmake --build build --target llama-server -j4
cd tools/server/tests
LLAMA_CACHE=$HOME/.cache/huggingface/hub python3 -m pytest unit/test_cache_disk.py -q
# include slow tests (downloads Qwen2.5-0.5B ~400 MB, takes minutes):
python3 -m pytest unit/test_cache_disk.py -q -m slow
```

Notes:
- `LLAMA_CACHE` must point at the seeded HF cache or the harness uses ./tmp
- run pytest from `tools/server/tests` (server binary path is relative)
- first run preloads all tiny presets via conftest (network)

## VPS acceptance protocol

1. Wipe `/tmp/lcp-e2e` (or fresh dir) to eliminate stale-compat files
2. Start server: same model, same ctx, same flags every run
3. Send the identical prompt, let it process
4. Clean stop (single Ctrl+C) - saves flush to disk
5. Restart with the same command, resend the same prompt
6. Expect: `found better prompt on disk` -> TEST_TAG_PROMPT_CACHE_DISK_LOAD ->
   `selected disk prefix`, `cached n_tokens` ~= prompt size, near-zero prefill
7. With `--save-partial-prefixes`: kill (SIGTERM) mid-prefill, restart, same
   prompt -> `cache_n` == the interrupted token count

## Debugging aids

- VPS tree carries committed debug prints in `find()`
  (`LCP DEBUG: entires=...`, `LCP candidate: stored=..., hashes=...`) -
  typo "entires" is in the branch; all six candidates with stored=0/hashes=0
  = compat rejection in refresh(), not a matching problem
