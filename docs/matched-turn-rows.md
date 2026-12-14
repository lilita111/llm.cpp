# Matched chat rows on CPU

Based on ggml-org/llama.cpp master 5e2a182 and the separate SWA cache types
from [PR 32240](https://github.com/ggml-org/llama.cpp/pull/32240) by
PranavUttarkar at 2fa2d57.

```sh
build/bin/llama-server -m model.gguf --no-mmproj -ngl 0 -np 1 -fa on -c 8192 \
    -ctk q8_0 -ctv q8_0 --dynamic-kv --turn-prefix-budget 2048
```

Use Q4_0 or Q8_0 for K and V. On interleaved models, add
`--cache-type-k-swa f16 --cache-type-v-swa f16` for independent sliding
cache precision. Sliding layers retain their original attention masks.

Each Chat Completions or Responses request ranks earlier adjacent user and
assistant pairs by distinct words shared between the earlier user prompt and
the latest user message. Matching folds ASCII case and ignores terms shorter
than three bytes except for single-term queries. Ties favor recent pairs.
Dynamic mode allocates the shared token budget to the latest user content
(including inline documents), active tool results, then system/developer
content. The remainder holds complete matched historical pairs. A pinned
message can be clipped by the budget. A new request refreshes the selection.
Send the full conversation through Chat Completions or Responses.
The server does not refresh mid-generation upon seeing a literal tag.

The server locates message bodies backwards in the rendered token text.
Repeated strings or template transformations can make this ambiguous.
Missing content disables selection for the request. Inspect the log for
`matched history rows`. No tokens are prepended. Full attention keeps an
FP16 copy of selected live K/V projections and temporarily expands other
quantized rows during computation. The current response stays quantized.

## Active slot and temporary storage

With --dynamic-kv, the server uses the normal common prefix and checkpoint
rollback before deciding which rows survive. Keep cache_prompt enabled.
A repeated prompt may still need to evaluate its last token or rewind several
tokens for recurrent state. Changes to earlier messages invalidate the suffix.
Use one conversation per process. Alternating conversations can lose reuse.

Each full-attention K or V projection archives original FP16 values by logical
token position in an anonymous temporary file. New selections reuse resident
rows or read the archive. Demotion drops the extra FP16 copy. This preserves
the quantized base and avoids rebuilding the prefix merely to change precision.
Previously computed hidden states are unchanged. Results can differ from
recomputing the entire history at the newly selected precision.

Plan temporary storage for two bytes per projected K/V element for all
processed positions, independent of the hot-row budget. For example, ten
layers with 512 K and 512 V elements each use about 9.77 GiB at 512000
positions. Check the system temporary filesystem (often /tmp on Linux).
A memory-backed temporary directory can consume RAM. The archive contains
sensitive state, can retain an invalidated suffix until reset, and closes on
a zero-prefix reset or context destruction. It cannot resume across restarts.
Archive errors produce a warning and missing rows use the quantized base.
Per-layer unpacking, FP16 scratch space and file I/O can slow generation.

Use -v to see reused tokens, selected positions and restored_projection_rows.
The last count includes K and V across layers, excluding already resident
rows. The synthetic CPU tests cover Q4_0/Q8_0, interleaved SWA and native
Qwen3.5 draft-mtp. Qwen4 and production performance remain unverified.

## Constraints

One CPU slot, Flash Attention, no context shift, no multimodal projector,
no separate slot persistence and no speculative mode except native draft-mtp
with --dynamic-kv. The draft context retains its own precision settings.
For a replay baseline use --match-turn-rows alone. This resets the slot
and selects historical pairs only. Neither mode imports unrelated snapshots.
