# Swap-MoE Integration Plan

Goal: port on-demand MoE expert loading onto the benchmark branch so the VPS
can run Qwen4-35B Q8_0-class quats within 15 GiB RAM without the paging cliff
(see 04-vps-performance.md).

## References

- Swap-MoE: https://github.com/ek15072809/Swap-MoE - llama.cpp patch,
  targets base commit dd002b91, supports qwen4exp
- SSD-LLaMA: https://arxiv.org/abs/2609.18110 (storage-tier inference)
- FlashMoE: https://arxiv.org/abs/2601.17063 (frequency/recency expert cache)
- llama.cpp upstream expert caching (GPU-oriented, not the CPU answer)

## State

- Patch file: llama.cpp-expert-streaming.patch (35 files touched, but only
  ~8 are the actual mechanism: src/llama-expert-stream.{cpp,h},
  llama-model-loader.cpp, llama-model.cpp, llama-graph.cpp,
  llama-context.cpp, common/arg.cpp + CMake)
- The rest is unrelated (DeepSeek arch, Engram, conversion, KV changes) -
  do NOT import wholesale
- benchmark is 1276 commits ahead of the patch base: targeted port, not merge
- Flags: --expert-streaming, --expert-prefetch, --expert-cache-size,
  --expert-keep-recent, --expert-fixation (do not enable fixation: changes
  model math; keep-recent evictions reportedly hurt in author benchmarks)
- Local checkout: /home/izzy/llm.cpp on branch `swap-moe`
  (base dd002b91f + patch as commit 6c528f4fb)
- The checkout also has a large staged-but-uncommitted changeset
  (~3500 files: workflows, cmake, ui, ...) - investigate before building;
  likely an accidental `git add -A` or a partial upstream merge. Do not
  commit or discard without checking with the owner.

## Intended end state

benchmark (Qwen4 + LCP) + targeted expert-streaming port, preserving:
- Qwen4 support
- LCP disk prefix cache
- gains: on-demand expert loading, async prefetch, configurable residency
