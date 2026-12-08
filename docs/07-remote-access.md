# Remote Access and Update Playbook

## Remotes (in the benchmark worktree)

- `origin` = git@github.com:lilita111/llm.cpp.git - WORKS (this machine's
  ed25519 key, izzy@sirius, is authorized on the GitHub account)
- SSH to the VPS WORKS as user `agent` with ~/.ssh/agent_ed25519
  (~/.ssh/config maps the host: User agent, IdentityFile agent_ed25519).
  Note: `agent` cannot read /home/alice (mode 700, no sudo) - the Qwen4
  model needs `sudo chmod -R a+rX /home/alice/.cache/huggingface`, and the
  old alice-owned server on port 9931 must be stopped by alice before the
  agent serve can bind 9931.
- `upstream` = ggml-org/llama.cpp

## To authorize this machine on the VPS

Run on the VPS (alice terminal):

```bash
mkdir -p ~/.ssh
echo 'ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAINEiMQjTwPdJ7+6EdwdYpHdGIXnkoqm5I/8Kmy92O0Qn izzy@sirius' >> ~/.ssh/authorized_keys
chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys
# if key is present but still rejected:
chmod go-w ~ && chown -R alice:alice ~/.ssh && restorecon -Rv ~/.ssh
```

## Updating the VPS (works today, no SSH needed)

The VPS pulls from the GitHub fork:

```bash
cd ~/builds/benchmark
git fetch https://github.com/lilita111/llm.cpp.git <branch>
git merge FETCH_HEAD        # or git cherry-pick <sha>
cmake --build build --target llama-app --parallel "$(nproc)"
```

VPS server command (Q4_K_M, with partial-prefix save):

```bash
./build/bin/llama serve -hf OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF:q4_k_m \
  --api-key $(cat ../../key) --save-prefixes --save-partial-prefixes \
  -c 262000 -np 1 -t 8 -v --host 10.66.0.1 --cache-disk /tmp/lcp-e2e/ \
  --cache-ram 512 --port 9931 --cors-origins localhost 2>&1 | tee outputNN.log
```

Build target note: `llama-app` builds the `llama` CLI (which runs the server
via `llama serve`); `llama` alone builds only the library.

## Pushed branches

- `benchmark` on origin = 360a9c228 (pre-reasoning-fix)
- `fix/responses-reasoning-content` = 93402d127 (benchmark + reasoning fix)
- (pending) benchmark + --save-partial-prefixes
