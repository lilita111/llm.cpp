# LCP Disk Prefix Cache

Feature: save KV-cache prefix states to disk so identical prompt prefixes
across server restarts (and RAM evictions) skip prefill.

Spec test suite: `tools/server/tests/unit/test_cache_disk.py` (this IS the
acceptance spec).

## Flags (common/arg.cpp)

| Flag | Env | Default | Purpose |
|---|---|---|---|
| `--index-prefixes` / `--save-prefixes` | LLAMA_ARG_SAVE_PREFIXES | off | master switch, needs --cache-disk + RAM cache |
| `-cdisk` / `--cache-disk PATH` | LLAMA_ARG_CACHE_DISK | - | cache dir (must exist) |
| `--cache-disk-max-size N` | LLAMA_ARG_CACHE_DISK_MAX_SIZE | -1 | MiB cap, oldest evicted first |
| `--per-model` | LLAMA_ARG_CACHE_DISK_PER_MODEL | off | restrict lookup to model-<hash32> folder |
| `--save-partial-prefixes` | LLAMA_ARG_SAVE_PARTIAL_PREFIXES | off | save prefix of prompts interrupted mid-prefill |
| `-cram` / `--cache-ram N` | LLAMA_ARG_CACHE_RAM | 8192 | RAM cache MiB |
| `--cache-idle-slots` / `--no-` | LLAMA_ARG_CACHE_IDLE_SLOTS | on | save idle slots on new task |

## Code map

- `tools/server/server-slot-sched.cpp`
  - `server_prompt_cache_disk_compat()` (l.700): builds the 16-hex compat key:
    LLAMA_STATE_SEQ_VERSION, hash_block_size (64), model file path+size+mtime,
    mmproj, draft, LoRAs, control vectors, cache_type_k/v, swa_full,
    all rope/yarn params, speculative config
  - `refresh()` (l.291): scans dir; `model-<hash>` subfolders + legacy flat
    root files (code=""); reads header only when
    `(!per_model || code.empty() || code == model_code) && name starts with compat+"-"`;
    entries that fail stay with n_tokens=0/hashes empty (listed but inert)
  - `find()` (l.553): skips n_tokens==0 or >n_tokens_max; 25% content guard
    (`n_prefix < 0.25 * stored`); returns longest match
  - `load()` (l.581): refresh + find + read; logs `found better prompt on disk`
  - `save()` (l.404): writes `dir/model-<hash>/<compat>-<hash>.cache` via tmp
    file + rename under `.lock`; skips < 1 hash block; dedups by name
  - `lcp_index()` (l.264): startup index listing (DEBUG verbosity)
- `tools/server/server-context.cpp`
  - `server_slot::prompt_save()` (l.355): snapshot KV seq into RAM cache
  - `flush_prompt_cache()` (l.1172): on shutdown saves all idle slots then
    flushes RAM cache to disk; with --save-partial-prefixes also saves
    mid-prefill slots (their prompt IS the processed prefix)
  - `slot.callback_on_release` (l.1611): with the flag, a task released with
    `prompt.tokens.size() < task_prev->n_tokens()` (interrupted prefill) is
    saved; post-generation releases are skipped by the same check
  - Save triggers: pre-launch, idle-slot on new task, RAM eviction
    (pop_oldest -> disk), shutdown flush. With --save-partial-prefixes also:
    post_decode at DONE_PROMPT (prompt fully processed, before the first
    generated token) and slot release after an interrupted prefill.
    Nothing reaches disk mid-request while the state fits in the RAM cache;
    RAM eviction and the shutdown flush move it to disk.
- Restore log markers: `found better prompt on disk` (TRACE),
  `__TEST_TAG_PROMPT_CACHE_DISK_LOAD__` (DEBUG), `selected disk prefix` (INFO)
- Metrics: `llamacpp:prompt_cache_disk_{loads_total,load_bytes_total,saves_total,save_bytes_total,files,bytes}`

## Lineage tracking (update in place)

A generation that restores from a disk prefix replaces that entry on its next
save (write new content under its proper hash name, remove the source file).
A generation with no restore source saves a new file. Each save also removes
block-aligned entries fully covered by the new state. Effect: ~one file per
conversation lineage. Note: a divergent branch consumes its source file, and
the 25% content guard still rejects loading a much larger state for a short
request.

## Stage banners

With -v the server prints colored stage banners with per-stage timings:
startup STAGE 1/9..9/9 (green: args, resolve, load, mmproj, probe, slots,
prompt cache, init, listen) and MAIN LOOP phases (cyan: IDLE/PREFILL/
GENERATION, printed only on change) plus yellow save events (PROMPT COMPLETE,
PARTIAL PREFIX, RAM EVICTION), green CACHE RESTORED FROM DISK, red SHUTDOWN
FLUSH. Hidden without -v.

## Key invariants

- Slot `prompt.tokens` grows progressively during prefill; at any release
  point `prompt.tokens.size() == KV seq length == pos_next()`. A mid-prefill
  slot's prompt is exactly the processed prefix - never save `task->tokens`
  against partial KV.
- Unprocessed prompt tail lives in `task->tokens`, not in `slot.prompt`.
- New saves go to `model-<hash32>/`; legacy flat files predate that schema.
- Compat mismatch is permanent: stale files are dead weight, delete them.
