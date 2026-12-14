# Project Overview

Goal: run a llama.cpp fork on a RAM-constrained VPS that serves a Kimi Code agent
workload (Qwen4-35B-A3B), with persistent cross-session prompt prefix caching
(LCP disk cache) and, longer term, MoE expert streaming (Swap-MoE port).

## Repositories and checkouts

- Upstream: https://github.com/ggml-org/llama.cpp (remote `upstream`)
- Fork: https://github.com/lilita111/llm.cpp (remote `origin`, SSH auth works)
- Local main checkout: `/home/izzy/llm.cpp` - currently on branch `swap-moe`
  (Swap-MoE base dd002b91f + expert-streaming patch as commit 6c528f4fb;
  has a large unrelated staged changeset - see 06-swap-moe-plan.md)
- Benchmark worktree: `/home/izzy/llm-benchmark` - branch `benchmark`, the LCP
  feature lineage that the VPS runs

## Branches

| Branch | Base | Content |
|---|---|---|
| `benchmark` | upstream master ~13025 | Qwen4 + persistent LCP disk prefix cache; runs on the VPS |
| `fix/responses-reasoning-content` | benchmark 360a9c228 | + commit 93402d127 (reasoning item 400 fix), pushed to origin |
| `codex/keep-disk-prefixes` | older | earlier LCP iteration, kept for reference |
| `swap-moe` | dd002b91f (1276 commits behind benchmark) | Swap-MoE expert streaming patch applied |

## Commits on benchmark

- `6fb3a219e` pushing for testing
- `360a9c228` untested change - per-model folder schema + legacy-file fix
  (`code.empty()` in refresh()) + VPS debug logging in find()
- `93402d127` server : tolerate reasoning items without content in /v1/responses
- (pending) `--save-partial-prefixes` feature - implemented, under test

## The VPS

- Host: `alice@17u1r4o.cserverhost.cloud` (remote name `vps`, SSH key auth
  NOT yet working from this machine - see 07-remote-access.md)
- Repo: `/home/alice/builds/benchmark`, branch `benchmark`, run via
  `./build/bin/llama serve ...` (target `llama-app`)
- Model: OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF (Q4_K_M for testing,
  33.5 GiB; Q8_0 55.3 GiB exists but is disk-bound on this box)
- Disk cache dir: `/tmp/lcp-e2e/` (contains 6 stale legacy flat files,
  1.37 GiB - safe to delete)
- Update path: pull from GitHub fork (works), then rebuild `llama-app`

## This machine (dev box "sirius")

- Linux Mint, 4 cores, 15 GiB RAM, no sudo for package installs
- Toolchain bootstrapped without root - see 05-local-build-env.md
