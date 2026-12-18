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

## Independent precision and quantized windows

Choose exactly one FP16 selection policy:

- `--dynamic-kv`: relevance-ranked historical rows plus optional FP16 prompt pins.
- `--swa-kv N`: the most recent N logical rows plus optional FP16 prompt pins,
  without relevance ranking. The size is independent of the number of pins.
  `--dyncap` applies only to relevance mode.

Either mode accepts `--swa-qkv N` (alias `--dynamic-qkv N`). It limits
unselected quantized attention to the last N positions, including the current
token. Zero (the default) retains full quantized attention. Selected rows
remain visible outside that window; the recent FP16 window also remains
visible in sliding mode. Model-native SWA layers and recurrent state keep
their original behavior. This is a logical mask, not KV eviction:
the full response backing cache and temporary FP16 archive still occupy storage.

For example, `--swa-kv 512 --swa-qkv 8192 --precision-sprompt --precision-lprompt` keeps recent rows and pinned
prompts at FP16 and limits other attention to the most recent 8192 tokens.
During batched prefill the FP16 overlay is shared by the microbatch, so it
keeps the union of the recent windows for its queries; it can include more
than N rows. Use `-ub 1` for an exact per-token FP16 sliding window at the
expense of prefill speed. The quantized mask is per-query. Disk snapshots
from different window configurations are not interchangeable.

## Partitioned attention input

Both FP16 policies use an explicitly ordered attention input on the supported
full-attention graph paths:

1. System/developer rows, exactly once at the response-table K/V types
   (FP16 with `--precision-sprompt`).
2. The full historical response table, using `--cache-type-k` and
   `--cache-type-v` independently.
3. The current user prompt and active tool/document results, exactly once at
   response-table K/V types (FP16 with `--precision-lprompt`). Their quantized
   backing remains available when they become history on the next turn.
4. Selected historical FP16 rows, appended last. These additional entries
   intentionally increase the attention weight available to matched history.

The original causal mask is reordered together with the K and V rows; existing
RoPE positions are not shifted. `--swa-qkv` masks only the quantized historical
entries, not the system, current, or additional FP16 rows. The system prompt is
never copied into the quantized response tier. With FP16 system precision its
reserved backing cache cells are cleared and the original values are retained
in a separate live FP16 selection, not duplicated in the temporary archive.
The quantized storage allocation itself is still sized for the overall context.

Full sequence snapshots include a separate exact FP16 system payload, mapped
back by logical position on restore. Existing snapshots from the older layout
are incompatible and are skipped; partial recurrent/SWA checkpoints do not
copy the system payload. Changed system-role membership inside a common prefix
causes replay from the first changed position. Raw completion prompts have no
role information. Shared multi-completion requests are disabled in this mode;
independent parallel slots remain supported. Model-native sliding, sparse QSA
and recurrent layers retain their original paths; this layout specifically
applies to the regular full-attention layers.

## Selection from readable history

Send the full history on every Chat Completions or Responses request.
The latest user text supplies the query. All historical non-system rows remain
in the quantized response table, including unmatched history. System/developer
content and the latest user message occupy their own tiers; FP16 pins are
optional, enabled independently. A miss retains any enabled pins.

A client-provided compaction summary in a system/developer message is
therefore stays in the system tier during prefill and on later turns, at FP16
if `--precision-sprompt` is set. A summary sent as the latest user message
is in the current tier for that turn only, at FP16 if `--precision-lprompt` is set. A summary in an ordinary
older user/assistant message has no special status. A replacement prompt
is evaluated from its validated common prefix: relocating the later part
of an old KV prefix is not safe because its hidden states depend on the
removed history. Raw completion requests do not expose chat role boundaries.
A full disk/RAM restore retains exact FP16 system rows from the new snapshot
payload. Other restored selected rows may have only quantized copies until
evaluated again; a missing historical FP16 copy is not appended as a duplicate.
When `--precision-lprompt` is enabled, current-input rows whose original
FP16 values are missing are replayed.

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
Historical matches use whole tokens inside content boundaries.
Inspect `matched slots`, `FP16 rows` and `full prompt` in the server log.

## Active slot and temporary storage

With --dynamic-kv, the server uses the normal common prefix and checkpoint
rollback before deciding which rows survive. Keep cache_prompt enabled.
A repeated prompt may still need to evaluate its last token or rewind several
tokens for recurrent state. Changes to earlier messages invalidate the suffix.
For best live reuse, keep each conversation on its own slot using `id_slot`.

Each full-attention K or V projection archives original non-system FP16 values
by logical token position in an anonymous temporary file. New selections reuse resident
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
The exclusive system tier restores separately; other restored rows stay
quantized until evaluated again. Live prefix reuse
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

## Quality and cache continuity benchmark

See [multi-turn benchmark](kv-session-benchmark.md) for paired FP16,
quantized, dynamic and sliding runs, with the optional prompt precision
flags toggled and the same local model through Qode's native worker.
