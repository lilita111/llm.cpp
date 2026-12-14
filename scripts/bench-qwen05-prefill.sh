#!/usr/bin/env bash
# Prefill benchmark: Qwen2.5-0.5B-Instruct Q4_0 on CPU llama-server.
# Reference result on sirius (4 cores, 2026-12-08): ~69 tok/s
# (8000 tokens in 115.6 s, batch 2048 / ubatch 512).
# Usage: scripts/bench-qwen05-prefill.sh [N_TOKENS]
set -eu

N_TOKENS="${1:-8000}"

MODEL=$(find "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF" \
    -name 'qwen2.5-0.5b-instruct-q4_0.gguf' | head -1)
if [ -z "$MODEL" ]; then
    echo "model not in HF cache, downloading..."
    python3 - "$HOME/.cache/huggingface/hub" <<'EOF'
import json, os, sys, urllib.request
CACHE = sys.argv[1]
repo, fname = "Qwen/Qwen2.5-0.5B-Instruct-GGUF", "qwen2.5-0.5b-instruct-q4_0.gguf"
with urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}/refs") as r:
    sha = next(b["targetCommit"] for b in json.load(r)["branches"] if b["name"] == "main")
snap = os.path.join(CACHE, "models--" + repo.replace("/", "--"), "snapshots", sha)
os.makedirs(snap, exist_ok=True)
with open(os.path.join(CACHE, "models--" + repo.replace("/", "--"), "refs", "main"), "w") as f:
    f.write(sha + "\n")
urllib.request.urlretrieve(f"https://huggingface.co/{repo}/resolve/{sha}/{fname}", os.path.join(snap, fname))
EOF
    MODEL=$(find "$HOME/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct-GGUF" \
        -name 'qwen2.5-0.5b-instruct-q4_0.gguf' | head -1)
fi

PORT=9941
./build/bin/llama-server --model "$MODEL" --port $PORT --host 127.0.0.1 \
    --temp 0 --seed 42 --no-slots --alias q05 --ctx-size 8192 --parallel 1 \
    --batch-size 2048 --ubatch-size 512 --n-predict 1 &
SRV=$!
trap 'kill -TERM $SRV 2>/dev/null || true' EXIT
sleep 4

python3 - "$PORT" "$N_TOKENS" <<'EOF'
import sys, time, requests
port, n = int(sys.argv[1]), int(sys.argv[2])
# token ids 10..209 cycle, fits the small vocab of test prompts
prompt = [10 + i % 200 for i in range(n)]
t0 = time.time()
r = requests.post(f"http://127.0.0.1:{port}/completion",
                  json={"prompt": prompt, "n_predict": 1}, timeout=1800)
dt = time.time() - t0
r.raise_for_status()
t = r.json()["timings"]
print(f"prompt_n = {t['prompt_n']}  wall = {dt:.1f}s  ->  {t['prompt_n']/dt:.1f} tok/s prefill")
EOF
