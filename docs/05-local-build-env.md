# Local Build Environment (dev box "sirius")

Linux Mint, 4 cores, 15 GiB RAM. No root - everything below installs into
$HOME.

## Toolchain bootstrap (already done)

- python3 present but no pip/ensurepip:
  `curl -sSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py`
  `python3 /tmp/get-pip.py --user --break-system-packages` (PEP 668)
- cmake via pip: `python3 -m pip install --user --break-system-packages cmake pytest requests wget`
  (binary lands in ~/.local/bin - prepend to PATH)
- Server tests also need: pytest-xdist filelock numpy openai prometheus-client websockets

## OpenSSL (HTTPS for -hf downloads)

Kitware pip cmake lacks Debian multiarch search; dev symlinks dangle without
the runtime package. Working setup:

```bash
cd /tmp && apt-get download libssl-dev   # no root needed
mkdir -p ~/ssl-dev && dpkg -x libssl-dev*.deb ~/ssl-dev
# point symlinks at the real system runtime libs
ln -sf /usr/lib/x86_64-linux-gnu/libssl.so.3 ~/ssl-dev/usr/lib/libssl.so
ln -sf /usr/lib/x86_64-linux-gnu/libcrypto.so.3 ~/ssl-dev/usr/lib/libcrypto.so
ln -sf /usr/lib/x86_64-linux-gnu/libssl.so.3 ~/ssl-dev/usr/lib/x86_64-linux-gnu/libssl.so
ln -sf /usr/lib/x86_64-linux-gnu/libcrypto.so.3 ~/ssl-dev/usr/lib/x86_64-linux-gnu/libcrypto.so
# opensslconf.h + configuration.h live in the multiarch include dir
ln -sf ../x86_64-linux-gnu/openssl/opensslconf.h ~/ssl-dev/usr/include/openssl/opensslconf.h
ln -sf ../x86_64-linux-gnu/openssl/configuration.h ~/ssl-dev/usr/include/openssl/configuration.h
```

Note: this tree vendors cpp-httplib for HTTP, NOT libcurl - curl-dev was a
dead end.

## Configure + build

```bash
export PATH="$HOME/.local/bin:$PATH"
cmake -B build -DCMAKE_BUILD_TYPE=Release -DOPENSSL_ROOT_DIR=$HOME/ssl-dev/usr
cmake --build build --target llama-server -j4    # ~8 min clean
```

Server tests resolve the binary at ../../../build/bin/llama-server relative
to tools/server/tests (run pytest from there).

## HF model cache

Standard hub layout under ~/.cache/huggingface/hub, seeded manually:
`models--<org>--<repo>/{refs/main -> commit sha, snapshots/<sha>/<file>}`.
Set `LLAMA_CACHE=$HOME/.cache/huggingface/hub` when running tests (the
harness defaults to a ./tmp cache). Offline resolution is a pure filesystem
scan (get_cached_files), no API calls.

Seeded models: test-model-stories260K (2048 ctx cap!), stories15M_MOE
(256 ctx cap!), Qwen2.5-0.5B-Instruct q4_0 (~400 MB, 32k ctx).

## Repo checkouts

- /home/izzy/llm.cpp - main checkout (branch swap-moe; heavy staged set)
- /home/izzy/llm-benchmark - worktree on benchmark (LCP work happens here)

Create more with: `git worktree add /home/izzy/<name> <branch>`
