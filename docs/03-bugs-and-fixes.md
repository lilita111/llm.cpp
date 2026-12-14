# Bugs Found and Fixes

## 1. /v1/responses 400 on reasoning items without content - FIXED

Symptom: client error `item[content] is not an array`,
`provider.api_error HTTP 400`; the whole request fails.

Cause: `tools/server/server-chat.cpp` (Responses API -> chat completions
converter) required every `reasoning` input item to have a non-empty
`content` array with a string `text` in the first part. Per the OpenAI spec,
`content` is optional (summary-only or encrypted_content items are valid).
Upstream master has the same code.

Fix (commit `93402d127`, branch `fix/responses-reasoning-content`):
- branch on `type == "reasoning"` alone (no summary requirement)
- missing/empty/unusable content -> skip the item, no throw
- scan parts for the first string `text` (tolerates string parts)
- regression test `test_responses_reasoning_item_without_content`

Status: verified (4/4 + 57/57), committed, pushed to origin.
VPS picked it up (output60.log runs build 13027 = 93402d127).

## 2. Disk prefixes never restored (the original investigation)

Symptom (output55-60): startup lists 6 stored prefixes, every lookup returns
`stored=0, hashes=0`, `cached n_tokens = 0`, full cold prefill.

Root cause chain:
1. First suspected the 25% content guard and folder schema
2. Debug prints showed `find()` never reached matching: all entries rejected
   by `it->n_tokens == 0`
3. `refresh()` only reads headers when the filename starts with
   `compat + "-"`; the six files carry an old compat key
4. NOT the folder schema (code.empty() fix present, --per-model off) and
   NOT the quant (reproduced with Q4_K_M) - the compat inputs changed:
   state version/hash block size, model file path+size+mtime (HF re-downloads
   land in new snapshot dirs), mmproj, etc.

Conclusion: the six legacy files are permanently incompatible dead weight.
Delete them and re-save fresh. The feature itself was proven correct by the
spec suite on a clean cache.

## 3. Extreme slowness mid-generation (Q8_0)

Not a cache bug: 55.3 GiB Q8_0 on a 15 GiB RAM VPS = weight paging at
~350 MiB/s, 0.023 tok/s vs 3.7 tok/s on Q4_K_M (33.5 GiB). Details in
04-vps-performance.md.

## 4. --save-partial-prefixes (new feature, in progress)

Feature: save the processed prefix when a prompt is interrupted mid-prefill
(client cancel, server stop), so a retry restores the interrupted point.

Design corrections found during implementation:
- `slot.prompt.tokens` grows during prefill and always equals processed KV;
  `pos_next() < size` is NEVER true - the original hook condition was dead
- correct discriminator: `prompt.tokens.size() < task(_prev)->n_tokens()`
  (unprocessed tail lives in task->tokens)
- prompt_save needs no truncation; save the slot prompt as-is
- hooks: slot release (cancel path) + shutdown flush_prompt_cache
- prefixes < 1 hash block (64 tokens) skipped (disk format cannot store them)

Status: DONE - verified. With the flag on, prefixes are saved:
1. mid-prefill interruption (client cancel / stop mid-prefill) - release hook
2. when the prompt finishes processing - post_decode at the
   DONE_PROMPT -> GENERATING transition, BEFORE the first generated token,
   so the prefix survives generation cancel / client loss
3. shutdown flush (mid-prefill slots saved as their current prefix)
On resume, the restored+extended prompt is re-saved at its own DONE_PROMPT
point, so each completed run leaves a fresh full-prompt prefix on disk.

Key findings:
- /slots `n_prompt_tokens_processed` only updates AFTER prefill completes;
  poll `n_prompt_tokens` (grows during prefill) with `is_processing`
- tiny test models prefill in milliseconds; stories260K caps at 2048 ctx,
  stories15M_MOE at 256. The slow test uses Qwen2.5-0.5B q4_0 (~400 MB,
  seeded in HF cache) with a 7000-token prompt and polls /slots before
  disconnecting - no fixed sleeps in the critical path

## 5. Latent pre-existing issue (not fixed, low impact)

`--batch-size 1` aborts at startup: `get_sub_batch: failed to add token 0 at
index 1 (n = 2)` inside `common_context_can_seq_rm` probe. Pre-existing,
unrelated to LCP. batch >= 2 fine.
