# Matched chat rows on CPU

Based on ggml-org/llama.cpp master 5e2a182 and the separate SWA cache types
from [PR 32240](https://github.com/ggml-org/llama.cpp/pull/32240) by
PranavUttarkar at 2fa2d57.

```sh
build/bin/llama-server -m model.gguf --no-mmproj -ngl 0 -np 1 -fa on -c 8192 \
    -ctk q8_0 -ctv q8_0 --dynamic-kv
```

Use Q4_0 or Q8_0 for K and V. On interleaved models, add
`--cache-type-k-swa f16 --cache-type-v-swa f16` for independent sliding
cache precision. Sliding layers retain their original attention masks.

## Selection from readable history

Send the full history on every Chat Completions or Responses request.
The latest user text supplies the query. The full formatted prompt remains
in the quantized cache, including unmatched history and the current request.
System/developer content and the latest user message receive FP16 copies outside the historical budget. A miss retains these pins.

The server splits an agent turn into readable inputs. Each old prompt,
tool result and document body is a separate candidate paired with the
next nonempty assistant body before the next user message. A new tool
result or document can match before a reply exists. Parallel results
and sibling documents can share the same reply. It costs tokens only once.

Use paired, non-nested `<document>...</document>` tags in text, optionally
with attributes. Each body is scored separately. Inline document bodies
are excluded from the query itself. A self-closing tag contains no body.
Tool results are matched by their text and, when call IDs are available,
the function name and arguments. Only the result body and its following
answer are promoted. The template's serialized call syntax stays in place.

Matching counts distinct shared terms across the input and following assistant body, folds ASCII case and
ignores terms under three bytes except in single-term queries. Ties favor
recent messages. A slot that cannot fit in the remaining budget is skipped.
The winning rows are deduplicated and sorted by original position. The
server refreshes on each request, including tool follow-ups.

Content is located backwards in the rendered prompt. Repeated strings,
template transformations and multipart text can make alignment ambiguous.
If content cannot be located, the server falls back to quantized history.
Only whole tokens inside content boundaries qualify for FP16.
Inspect `matched slots`, `FP16 rows` and `full prompt` in the server log.

## Active slot and temporary storage

With --dynamic-kv, the server uses the normal common prefix and checkpoint
rollback before deciding which rows survive. Keep cache_prompt enabled.
A repeated prompt may still need to evaluate its last token or rewind several
tokens for recurrent state. Changes to earlier messages invalidate the suffix.
For best live reuse, keep each conversation on its own slot using `id_slot`.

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

CPU slots, Flash Attention, no context shift, no multimodal projector,
no separate slot persistence and no speculative mode except native draft-mtp
with --dynamic-kv. The draft context retains its own precision settings.

The historical selection budget is 2048 tokens. Add `--cache-disk PATH` with
an existing private directory to persist shared KV and checkpoints between
sessions. A full RAM or disk restore clears the temporary FP16 archive.
Restored rows stay quantized until evaluated again. Live prefix reuse
retains the archive through checkpoint rollback.

With `--dynamic-kv`, automatic parallelism selects one slot. Use `-np 3`
for three independent FP16 archives and selections sharing the same disk
prefix index. Each slot has a separate KV stream, even when `--kv-unified`
was requested. Size `-c` for all slots together. Each active slot needs
temporary storage for its own projection data.

Single-sequence disk snapshots
can move between slot counts and context sizes when they fit. For plain
full attention, an empty slot can also read a matching leading range from
a larger snapshot. Hybrid and recurrent models need compatible state at
the cutoff and skip snapshots that exceed the slot.

## Qode native bridge only

With the Qode native library and `--dynamic-kv`, the engine stores completed
response tables in `.qode-response-tables` in its working directory. Each table
contains original FP16 projections for the evaluated latest exchange, plus a
small matching manifest. Entries require the same model file identity and
runtime arguments. The manifest is published only after the binary table is
complete; invalid sizes, layer widths and payload checksums are rejected.

Native chat requests send `dynamic_kv_session` (a stable local session ID) and
`dynamic_kv_cross_session` (a boolean). Both modes retain the existing local
row selector. When enabled, other sessions' on-disk tables compete for the
same historical row budget. The winners are appended to the temporary FP16
attention input and its visibility mask, not to the quantized rolling cache
or rendered prompt. Turning sharing off clears foreign rows; tables are
still collected for later opt-in. No HTTP server enables this directory by
default.

This is approximate memory attention: the imported keys retain the original
RoPE positions and previously evaluated hidden states. Only the full-attention
layers already supported by matched rows participate. Recurrent, sliding and
specialized sparse attention paths retain their existing behavior. Unified
KV and LoRA configurations do not enable the native table directory. Original
FP16 projections unavailable after a quantized prefix restore cannot be
reconstructed. Tables contain private conversation text and model state;
delete the directory to discard them. There is no automatic disk eviction.
