# VPS Performance Findings

Hardware: 15 GiB RAM, 112 GiB swapfile, ~350 MiB/s disk, 8 threads (Qwen4 runs
with -t 8), model served via mmap from the HF cache.

## Quant comparison (same build 13025, same 7464-token prompt, 262k ctx)

| Metric | Q4_K_M | Q8_0 |
|---|---:|---:|
| Model size | 33.5 GiB | 55.3 GiB |
| Prompt processing | 10.5 tok/s | ~6.6 tok/s |
| Generation | 3.71 tok/s (269 ms/tok) | ~0.023 tok/s (~43 s/tok) |

~161x generation cliff with only 65% size increase: once actively-used weights
exceed RAM, performance collapses non-linearly.

## Diagnostics that pinned it down

- `free -h`: almost everything in buff/cache (mmap'd GGUF pages), 866 MiB used
- `vmstat -w 1`: 283-397 MiB/s continuous reads, 79-93% CPU iowait, 7-9
  blocked threads, swap writes ~0
- `workingset_refault_file` at 75-110k pages/s = previously evicted model
  pages refaulted = weight paging, not swap thrashing
- process smaps_rollup: 3.6 GiB file-backed resident, 7.5 GiB swapped
  (anonymous), Active(anon) tiny - kernel already favors file cache
- cgroup memory.max = max (no container cap)
- `vm.swappiness` 10 / 60 / 200: disk reads 350/338/344 MiB/s, iowait
  86/86.6/85.4% - no effect; restore 60

## Conclusions

- Swap solves capacity, never bandwidth. At 350 MiB/s, per-token disk data
  sets the ceiling: 100 MiB/tok -> 3.5 tok/s, 14 GiB/tok -> 0.024 tok/s.
- Generic OS paging cannot know which weights matter (expert routing).
- Three separate problems: capacity (solved by swap), residency (unsolved),
  bandwidth (dominant). Fix direction: inference-aware residency - frequency
  expert cache + prefetch + speculative decoding.

## Throughput references (other machines)

- dev box sirius, Qwen2.5-0.5B Q4_0: ~69 tok/s prefill (4 cores)
- dev box sirius, stories260K (292K params): millisecond-scale prefill
- VPS, Qwen4-35B Q4_K_M: ~800 tok/s prefill (2k-token chunks / ~2.6 s)
