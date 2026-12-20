#!/usr/bin/env python3
"""Sample CPU call stacks during a llama.cpp prompt-processing run.

This is statistical profiling, not exact per-GGML-op wall-clock timing.
Run with the *unchanged* llama-cli/server/benchmark arguments after --.
"""
import argparse
import collections
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

PATTERNS = [
    ("moe_experts", re.compile(r"mul_mat_id|mul_mat.*id|moe|expert|ggml_compute_forward_mul_mat_id", re.I)),
    ("attention_kv", re.compile(r"flash_attn|flash_attention|attn|attention|rope|kv_cache|kv_self|ggml_compute_forward_soft_max", re.I)),
    ("matrix_other", re.compile(r"mul_mat|gemm|sgemm|dgemm|matmul|ggml_compute_forward_mul_mat", re.I)),
    ("quant_dequant", re.compile(r"dequant|quantize|vec_dot|iq[1-4]|q[2-8]_k", re.I)),
    ("disk_paging", re.compile(r"filemap|page_fault|handle_mm_fault|do_swap_page|swap_read|iomap|ext4_|xfs_|submit_bio|io_uring|read_pages", re.I)),
    ("dynamic_kv_prefix", re.compile(r"dynamic.kv|prefix.cache|prompt.cache|lcp|restore.*cache|cache.*restore", re.I)),
    ("scheduler_graph", re.compile(r"backend_sched|graph_compute|graph_plan|ggml_backend_graph", re.I)),
    ("sampling_tokenize", re.compile(r"tokeniz|sampling|sampler|vocab", re.I)),
]
# More specific categories win over generic matrix/graph operations.
def classify(frames):
    for category, pattern in PATTERNS:
        if any(pattern.search(frame) for frame in frames):
            return category
    return "other"

def parse_perf_script(text):
    counts = collections.Counter()
    examples = {}
    stacks = []
    def flush():
        if not stacks:
            return
        category = classify(stacks)
        counts[category] += 1
        examples.setdefault(category, stacks[:5])
        stacks.clear()
    for line in text.splitlines():
        if not line.strip():
            flush()
        elif line[0].isspace():
            stacks.append(line.strip())
    flush()
    return counts, examples

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", default="prompt-profile", help="output directory")
    p.add_argument("--frequency", type=int, default=99, help="perf sampling frequency (Hz)")
    p.add_argument("--call-graph", choices=["dwarf", "fp"], default="dwarf")
    p.add_argument("command", nargs=argparse.REMAINDER, help="command to profile, after --")
    args = p.parse_args()
    cmd = args.command
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        p.error("provide a llama.cpp command after --")
    if not shutil.which("perf"):
        p.error("perf not found; install your distribution's linux perf package")
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data = out / "perf.data"
    recorded = [
        "perf", "record", "-o", str(data), "-F", str(args.frequency),
        "-g", "--call-graph", args.call_graph, "--", *cmd
    ]
    (out / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    print("Profiling:", " ".join(cmd), flush=True)
    start = time.monotonic()
    result = subprocess.run(recorded)
    elapsed = time.monotonic() - start
    if not data.exists():
        print("No perf.data produced. Check perf_event_paranoid, permissions and perf stderr.", file=sys.stderr)
        return result.returncode or 1
    script = subprocess.run(["perf", "script", "-i", str(data)], capture_output=True, text=True)
    (out / "perf-script.txt").write_text(script.stdout)
    if script.returncode:
        print(script.stderr, file=sys.stderr)
        return script.returncode
    counts, examples = parse_perf_script(script.stdout)
    total = sum(counts.values())
    summary = {
        "command": cmd, "elapsed_wall_seconds": round(elapsed, 3),
        "exit_code": result.returncode, "sample_count": total,
        "method": "statistical CPU call-stack samples over entire command; NOT isolated prefill",
        "categories": [
            {"name": name, "samples": count, "cpu_sample_pct": round(count * 100 / total, 2) if total else 0,
             "example_frames": examples.get(name, [])}
            for name, count in counts.most_common()
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out / "summary.txt").open("w") as f:
        f.write(f"Elapsed: {elapsed:.2f}s; samples: {total}; exit: {result.returncode}\n")
        f.write("WARNING: sampled CPU stacks over the WHOLE command, not exact GGML operator timings.\n")
        f.write("Prefill-only attribution requires a separate timed prefill phase or in-engine instrumentation.\n")
        for item in summary["categories"]:
            f.write(f"{item['cpu_sample_pct']:6.2f}% {item['name']} ({item['samples']} samples)\n")
    print((out / "summary.txt").read_text())
    print("Raw data:", data)
    return result.returncode

if __name__ == "__main__":
    sys.exit(main())
