#!/usr/bin/env bash
# End-to-end acceptance test for the LCP disk prefix cache on the VPS.
# Sends a ~19.4k-token prompt twice (cold, then extended), verifies the
# prefix lands on disk, restarts the server, and verifies restore.
# Usage: bash scripts/vps-acceptance-test.sh   (run as alice on the VPS)
set -uo pipefail

cd ~/builds/benchmark
MODEL="${MODEL:-Qwen/Qwen2.5-0.5B-Instruct-GGUF:q4_0}"   # lighter test model
THREADS="${THREADS:-4}"
NTOK="${NTOK:-19400}"
PORT="${PORT:-9942}"
DIR="${DIR:-/tmp/lcp-accept}"
LOG=/tmp/lcp-accept-run.log
PIDFILE=/tmp/lcp-accept.pid

cleanup() { [ -f "$PIDFILE" ] && kill -TERM "$(cat "$PIDFILE")" 2>/dev/null; }
trap cleanup EXIT

start_server() {
  ./build/bin/llama serve -hf "$MODEL" \
    --save-prefixes --save-partial-prefixes \
    -c 262000 -np 1 -t "$THREADS" --host 127.0.0.1 --cache-disk "$DIR" --cache-ram 512 \
    --port $PORT -v > "$LOG" 2>&1 &
  echo $! > "$PIDFILE"
  for i in $(seq 1 300); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "FAIL: server did not become healthy"; tail -20 "$LOG"; exit 1
}

stop_server() {
  kill -TERM "$(cat "$PIDFILE")" 2>/dev/null
  wait "$(cat "$PIDFILE")" 2>/dev/null
  sleep 2
}

PROMPT_JSON=$(python3 -c "print(list(range(10, 210)) * ($NTOK // 200))")
PROMPT2_JSON=$(python3 -c "print(list(range(10, 210)) * ($NTOK // 200) + list(range(300, 350)))")

rm -rf "$DIR" && mkdir -p "$DIR"

echo "[1/5] first request (cold prefill, ~25-90s)..."
start_server
curl -s --max-time 600 "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
  -d "{\"prompt\": $PROMPT_JSON, \"n_predict\": 1}" > /tmp/lcp-r1.json
python3 -c "import json; t=json.load(open('/tmp/lcp-r1.json'))['timings']; print('  cache_n =', t['cache_n'], ' prompt_n =', t['prompt_n'])"

echo "[2/5] second turn with 50-token suffix (RAM eviction should push turn 1 to disk)..."
curl -s --max-time 600 "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
  -d "{\"prompt\": $PROMPT2_JSON, \"n_predict\": 1}" > /tmp/lcp-r2.json
python3 -c "import json; t=json.load(open('/tmp/lcp-r2.json'))['timings']; print('  cache_n =', t['cache_n'], ' prompt_n =', t['prompt_n'])"
sleep 2
NFILES=$(find "$DIR" -name '*.cache' | wc -l)
echo "  cache files on disk mid-run: $NFILES"

echo "[3/5] clean stop, cache dir contents:"
stop_server
find "$DIR" -type f | head -10

echo "[4/5] restart, same first prompt again (expect full restore)..."
start_server
curl -s --max-time 600 "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
  -d "{\"prompt\": $PROMPT_JSON, \"n_predict\": 1}" > /tmp/lcp-r3.json
python3 - <<'PYEOF'
import json
t = json.load(open('/tmp/lcp-r3.json'))["timings"]
print("  cache_n =", t["cache_n"], " prompt_n =", t["prompt_n"])
import os
n = int(os.environ.get("NTOK", 19400))
ok = t["cache_n"] > n - 2000 and t["prompt_n"] == n - t["cache_n"]
print("RESULT:", "PASS" if ok else "FAIL")
PYEOF

echo "[5/5] restore markers in log:"
grep -E 'selected disk prefix|found better prompt' "$LOG" | head -3
stop_server
echo "done"
