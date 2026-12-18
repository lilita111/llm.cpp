import glob
import struct
import os
import shutil
import tempfile

import pytest
from utils import *

server = ServerPreset.tinyllama2()

cache_dir: str = ""

TAG_DISK_LOAD = "__TEST_TAG_PROMPT_CACHE_DISK_LOAD__"

# longer than a few hash blocks (64 tokens each), the token ids fit the small vocab of the test model
PROMPT_A = [10 + i for i in range(200)]
PROMPT_B = [300 + i for i in range(200)]


def read_log() -> str:
    with open(server.log_path) as f:
        return f.read()


def cache_files() -> list[str]:
    return sorted(glob.glob(os.path.join(cache_dir, "**", "*.cache"), recursive=True))


def cached_token_counts():
    counts = []
    for path in cache_files():
        with open(path, "rb") as f:
            counts.append(struct.unpack("<IIQ", f.read(16))[2])
    return sorted(counts)


def process_prompt(prompt, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt,
        "n_predict": 0,
        "cache_prompt": True,
        **kwargs,
    })
    assert res.status_code == 200
    return res.body["timings"]


def get_metric(name: str) -> float:
    res = server.make_request("GET", "/metrics")
    assert res.status_code == 200
    for line in res.body.splitlines():
        if line.startswith(f"llamacpp:prompt_cache_disk_{name} "):
            return float(line.split(" ")[1])
    raise AssertionError(f"metric not found: {name}")


def create_server_preset(preset):
    global server, cache_dir
    cache_dir = tempfile.mkdtemp(prefix="llama_cache_disk_")
    server = preset
    server.n_slots = 1
    server.n_ctx = 512
    server.temperature = 0.0
    server.debug = True
    server.server_metrics = True
    server.cache_disk = cache_dir
    fd, server.log_path = tempfile.mkstemp(suffix=".log")
    os.close(fd)


@pytest.fixture(autouse=True)
def create_server():
    create_server_preset(ServerPreset.tinyllama2())
    yield
    shutil.rmtree(cache_dir, ignore_errors=True)


@pytest.mark.parametrize("before,after", [(1, 2), (2, 1)])
def test_cache_disk_change_pool(before, after):
    server.n_slots = before
    server.n_ctx = 1024 * before
    server.start()
    process_prompt(PROMPT_A, id_slot=before - 1)
    server.stop()

    server.n_slots = after
    server.n_ctx = 1024 * after
    server.start()
    timings = process_prompt(PROMPT_A + [7], id_slot=after - 1)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A)


def test_cache_disk_smaller_slot():
    server.n_ctx = 1024
    server.start()
    process_prompt(PROMPT_A + PROMPT_B * 2)
    server.stop()

    server.n_ctx = 512
    server.start()
    timings = process_prompt(PROMPT_A + [7])
    assert "restored contiguous prefix" in read_log()
    assert timings["cache_n"] == len(PROMPT_A)


@pytest.mark.parametrize("dynamic", [False, True])
def test_cache_disk_session_window(dynamic):
    server.cache_disk_keep = 2
    server.dynamic_kv = dynamic
    if dynamic:
        # Group the tiny model's 8-wide heads into 32-wide heads for block quantization.
        server.override_kv = "llama.attention.head_count=int:2,llama.attention.head_count_kv=int:1,llama.rope.dimension_count=int:32"
        server.n_gpu_layer = 0
        server.ctk, server.ctv, server.fa = "q8_0", "q4_0", "on"
    server.start()
    for i, length in enumerate([200, 220, 240, 210, 230]):
        # Include both extensions and a shorter, divergent prompt as after compaction.
        prompt = PROMPT_A + [i + 1] * (length - len(PROMPT_A))
        process_prompt(prompt, prompt_cache_key="session-a", n_predict=2)
        assert get_metric("saves_total") == i + 1
        assert len(cache_files()) == min(i + 1, 3)
    assert cached_token_counts() == [200, 210, 230]
    assert get_metric("evictions_total") == 2
    process_prompt(PROMPT_A + [6] * 15, prompt_cache_key="session-b")
    server.stop()
    assert cached_token_counts() == [200, 210, 215, 230]

    server.start()
    timings = process_prompt(PROMPT_A + [5] * 30 + [9], prompt_cache_key="session-a")
    assert timings["cache_n"] == 230
    assert cached_token_counts() == [200, 215, 230, 231]
    assert get_metric("evictions_total") == 1


def test_cache_disk_restart():
    server.n_ctx = 1024
    suffix = [7, 8, 9] + PROMPT_B * 2
    server.start()
    process_prompt(PROMPT_A)
    assert cached_token_counts() == [len(PROMPT_A)]

    # shutdown must not create another snapshot
    server.stop()
    assert cached_token_counts() == [len(PROMPT_A)]

    server.start()
    timings = process_prompt(PROMPT_A + suffix)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A)
    assert timings["prompt_n"] == len(suffix)

    assert get_metric("loads_total") == 1
    assert get_metric("saves_total") == 1
    assert cached_token_counts() == [len(PROMPT_A), len(PROMPT_A + suffix)]

    # The shorter snapshot can serve another branch when the longer one is ineligible.
    server.stop()
    assert cached_token_counts() == [len(PROMPT_A), len(PROMPT_A + suffix)]

    server.start()
    # the longer file still serves the shorter branch: PROMPT_A is its prefix
    timings = process_prompt(PROMPT_A + [9, 8, 7])
    assert timings["cache_n"] == len(PROMPT_A)
    assert timings["prompt_n"] == 3


def test_cache_disk_partial_match():
    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    # the prompts differ in the middle of a hash block
    server.start()
    timings = process_prompt(PROMPT_A[:150] + PROMPT_B[:50])
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == 150
    assert timings["prompt_n"] == 50

    server.stop()
    # both completed prompt boundaries remain available
    assert cached_token_counts() == [len(PROMPT_A), len(PROMPT_A)]


def test_cache_disk_no_match():
    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    server.start()
    timings = process_prompt(PROMPT_B)
    assert TAG_DISK_LOAD not in read_log()
    assert timings["cache_n"] == 0


def test_cache_disk_ram_first():
    server.start()
    process_prompt(PROMPT_A)

    # Completed prompts are already durable; the live slot still wins for an extension.
    assert cached_token_counts() == [len(PROMPT_A)]
    timings = process_prompt(PROMPT_A + [7])
    assert timings["cache_n"] == len(PROMPT_A)
    assert cached_token_counts() == [len(PROMPT_A), len(PROMPT_A) + 1]


def test_cache_disk_ram_eviction():
    # the RAM cache has room for one of the two states
    server.cache_ram = 2
    server.n_ctx = 2048
    server.start()
    process_prompt(PROMPT_A * 9)
    process_prompt(PROMPT_B * 9)
    process_prompt(PROMPT_A)
    assert len(cache_files()) >= 1
    assert get_metric("saves_total") == len(cache_files())

    # large values are not rounded
    size_saved = sum(os.path.getsize(f) for f in cache_files())
    assert size_saved > 1000000
    assert get_metric("save_bytes_total") == size_saved


def test_cache_disk_broken_file():
    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    files = cache_files()
    assert len(files) == 1
    with open(files[0], "r+b") as f:
        f.truncate(os.path.getsize(files[0]) - 16)

    server.start()
    timings = process_prompt(PROMPT_A)
    assert timings["cache_n"] == 0
    assert files[0] not in cache_files()


def test_cache_disk_shared_dir():
    # two servers with different models use the same directory
    other = ServerPreset.stories15m_moe()
    other.server_port = server.server_port + 1
    other.n_slots = 1
    other.n_ctx = 512
    other.cache_disk = cache_dir

    server.start()
    other.start()
    process_prompt(PROMPT_A)
    res = other.make_request("POST", "/completion", data={"prompt": PROMPT_B, "n_predict": 0, "cache_prompt": True})
    assert res.status_code == 200
    other.stop()
    server.stop()
    assert len(cache_files()) == 2

    # each server finds its own prompt
    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1
    # Storage gauges cover the shared directory, even though retention is scoped to the writer.
    assert get_metric("files") == len(cache_files()) == 2
    assert get_metric("bytes") == sum(os.path.getsize(path) for path in cache_files())


def test_cache_disk_lora():
    create_server_preset(ServerPreset.stories15m_moe())
    server.lora_files = [download_file("https://huggingface.co/ggml-org-dev/stories15M_MOE/resolve/main/moe_shakespeare15M.gguf")]
    server.start()

    # a state made with another lora config is not saved
    process_prompt(PROMPT_A, lora=[{"id": 0, "scale": 0.5}])
    server.stop()
    assert len(cache_files()) == 0

    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1


@pytest.mark.slow
def test_cache_disk_partial_prefix():
    # a prompt that is interrupted mid-prefill saves its processed prefix
    server.model_hf_repo = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
    server.model_hf_file = "qwen2.5-0.5b-instruct-q4_0.gguf"
    server.n_ctx = 8192
    server.n_batch = 2048
    server.n_ubatch = 512
    server.server_slots = True
    server.save_partial_prefixes = True
    server.start()

    long_prompt = PROMPT_A * 35  # 7000 tokens

    res = requests.post(server.make_url("/completion"), json={
        "prompt": long_prompt,
        "n_predict": 1,
        "stream": True,
    }, stream=True, timeout=DEFAULT_REQUEST_TIMEOUT)
    assert res.status_code == 200

    def get_slots():
        body = server.make_request("GET", "/slots").body
        return body["slots"] if isinstance(body, dict) else body

    # wait until the prefill is underway, then cancel the request
    deadline = time.time() + 300
    while True:
        slots = get_slots()
        if any(s.get("n_prompt_tokens", 0) >= 2000 and s["is_processing"] for s in slots):
            break
        assert time.time() < deadline, "prefill did not start"
        time.sleep(0.1)

    res.close()

    # wait for the slot to be released
    deadline = time.time() + 30
    while any(s["is_processing"] for s in get_slots()):
        assert time.time() < deadline, "slot not released"
        time.sleep(0.1)

    server.stop()
    assert len(cache_files()) == 1

    server.start()
    timings = process_prompt(long_prompt)
    partial = timings["cache_n"]
    assert 64 <= partial < len(long_prompt)
    assert timings["prompt_n"] == len(long_prompt) - partial


def test_cache_disk_oversize_state():
    # a prefix state larger than --cache-ram must be saved to disk, not dropped
    server.n_ctx = 2048
    server.cache_ram = 1
    server.save_partial_prefixes = True
    server.start()
    process_prompt(PROMPT_A * 9)  # 1800 tokens, state is several MiB > 1 MiB
    assert len(cache_files()) == 1

    server.stop()
    server.start()
    timings = process_prompt(PROMPT_A * 9)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] >= 1700
    assert timings["prompt_n"] == 1800 - timings["cache_n"]


def test_cache_disk_sorted_layout():
    # new saves are sorted into model-<hash>/<quant>/<config>/
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    files = cache_files()
    assert len(files) == 1
    rel = os.path.relpath(files[0], cache_dir)
    parts = rel.split(os.sep)
    assert len(parts) == 4, rel
    assert parts[0].startswith("model-"), rel
    assert parts[2].startswith("np1-ctx512-"), rel
    assert parts[3].endswith(".cache"), rel

    # and they restore on the next start
    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1


def test_cache_disk_unsorted_still_indexed():
    # a prefix stored without the quant and config folders (older versions) is still indexed and sorted
    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    files = cache_files()
    assert len(files) == 1
    sorted_path = files[0]
    model_dir = os.path.dirname(os.path.dirname(os.path.dirname(sorted_path)))
    unsorted_path = os.path.join(model_dir, os.path.basename(sorted_path))
    shutil.move(sorted_path, unsorted_path)
    shutil.rmtree(os.path.dirname(os.path.dirname(sorted_path)), ignore_errors=True)

    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1
    assert len(cache_files()) == 1
    assert os.path.dirname(cache_files()[0]) != model_dir


def test_cache_disk_invalid_config_sorted_into_folder():
    # an unsorted prefix whose trailer belongs to another config is moved into that config's folder
    # and skipped on later scans without reading it, until a matching boot (or --force-mtp-off)
    import struct

    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    sorted_path = cache_files()[0]
    with open(sorted_path, "rb") as fh:
        data = fh.read()
    size_config = struct.unpack_from("<Q", data, 64)[0]
    config = data[len(data) - size_config:].decode().replace(" rs_seq=0", " rs_seq=4")
    with open(sorted_path, "wb") as fh:
        fh.write(data[:len(data) - size_config] + config.encode())

    quant_dir = os.path.dirname(os.path.dirname(sorted_path))
    shutil.move(sorted_path, os.path.join(quant_dir, os.path.basename(sorted_path)))
    shutil.rmtree(os.path.dirname(sorted_path), ignore_errors=True)

    server.start()
    process_prompt(PROMPT_A)
    log = read_log()
    assert TAG_DISK_LOAD not in log
    assert "/np1-ctx512-kf16-vf16-rs4-" in log
    assert "lcp_disk: config '" in log
    assert len(cache_files()) == 1
    assert "-rs4-" in os.path.basename(os.path.dirname(cache_files()[0]))
    server.stop()

    # second non-MTP boot skips the rs4 folder without re-sorting or reading it
    server.start()
    process_prompt(PROMPT_A)
    log = read_log()
    assert TAG_DISK_LOAD not in log
    assert "into config folder" not in log
    server.stop()

    server.force_mtp_off = True
    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1


def test_cache_disk_unselected_candidate_not_kept_in_ram():
    # a disk prefix read during lookup that loses to the live slot must be unloaded from the RAM cache
    server.n_ctx = 4096
    server.n_slots = 1
    server.save_partial_prefixes = True

    shared_a = list(range(10, 330))    # 5 blocks
    shared_b = list(range(330, 394))   # 1 more block shared with the disk entry only
    tail_c = list(range(394, 458))     # 1 block
    p_disk = shared_a + shared_b + shared_a + tail_c + shared_b
    p_live = shared_a + tail_c
    p_next = shared_a + shared_b + tail_c + shared_a[:256]

    server.start()
    process_prompt(p_disk)
    server.stop()
    assert len(cache_files()) == 1

    server.start()
    process_prompt(p_live)
    timings = process_prompt(p_next)
    assert timings["cache_n"] >= len(shared_a) - 1
    assert " - cache state: 1 prompts," in read_log()


@pytest.mark.parametrize("save_partial", [False, True])
def test_cache_disk_persist_after_generation(save_partial):
    # Generation, RAM eviction, and shutdown must not write a response snapshot.
    server.save_partial_prefixes = save_partial
    server.cache_ram = 1
    server.n_ctx = 2048
    server.start()
    first = PROMPT_A * 4
    second = first + PROMPT_B[:50]
    for prompt in (first, second):
        res = server.make_request("POST", "/completion", data={
            "prompt": prompt,
            "n_predict": 4,
            "cache_prompt": True,
        })
        assert res.status_code == 200
    assert cached_token_counts() == [len(first), len(second)]
    server.stop()
    assert cached_token_counts() == [len(first), len(second)]

    server.start()
    timings = process_prompt(second + [7])
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(second)


def test_cache_disk_shared_quant():
    # with --per-model off (default), a prefix restores from a different file
    # of the same architecture and quantisation
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1

    cache = os.environ.get("LLAMA_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
    src = glob.glob(os.path.join(cache, "models--ggml-org-dev--test-model-stories260K", "snapshots", "*", "*.gguf"))[0]
    model_copy = os.path.join(cache_dir, "model-copy.gguf")
    shutil.copy(src, model_copy)

    server.model_hf_repo = None
    server.model_file = model_copy
    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1


def _rename_compat(path):
    base = os.path.basename(path)
    new_compat = "0000000000000000" if not base.startswith("0000000000000000") else "ffffffffffffffff"
    renamed = os.path.join(os.path.dirname(path), new_compat + base[16:])
    os.rename(path, renamed)
    return renamed


def test_cache_disk_foreign_key():
    # a prefix saved under another compat key (e.g. an older build) is indexed
    # and used by default, the main state of the same base model is valid
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    files = cache_files()
    assert len(files) == 1
    _rename_compat(files[0])

    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1


def test_cache_disk_force_read_invalid():
    # a forced prefix whose state is genuinely incompatible is rejected safely
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    files = cache_files()
    assert len(files) == 1
    renamed = _rename_compat(files[0])
    with open(renamed, "r+b") as f:
        f.seek(0)
        f.write(b"\x00" * 4)  # break the magic

    server.force_read = True
    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD not in read_log()
    assert timings["cache_n"] == 0
    assert renamed not in cache_files()  # the invalid file is removed


def test_cache_disk_max_size_keeps_old():
    # past the disk limit the new prefix is skipped and logged, the old files stay
    server.n_ctx = 2048
    server.cache_disk_max_size = 2
    server.save_partial_prefixes = True
    server.start()
    process_prompt(PROMPT_A * 10)  # ~1.6 MB state, fits the 2 MiB limit
    assert len(cache_files()) == 1

    process_prompt(PROMPT_B * 10)  # a second file would exceed the limit
    files = cache_files()
    assert len(files) == 1
    assert "not saving" in read_log()

    server.stop()
    server.start()
    timings = process_prompt(PROMPT_A * 10)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] >= 1900


def test_cache_disk_retains_prompt_boundaries():
    server.start()
    process_prompt(PROMPT_A)
    first = cache_files()
    assert len(first) == 1
    server.stop()

    server.start()
    process_prompt(PROMPT_A + PROMPT_B[:50])
    assert cached_token_counts() == [200, 250]
    assert first[0] in cache_files()
    server.stop()

    server.start()
    timings = process_prompt(PROMPT_A + PROMPT_B[:50] + [7])
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == 250


def test_cache_disk_file_has_config():
    # new files carry the server config (version 2), older version 1 files still load
    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    files = cache_files()
    assert len(files) == 1
    with open(files[0], "rb") as f:
        magic = f.read(4)
        version = int.from_bytes(f.read(4), "little")
    assert magic == b"CACH"
    assert version == 2
    with open(files[0], "rb") as f:
        content = f.read()
    assert b"slots=1" in content
    assert b"n_ctx=" in content

    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1


def test_cache_disk_force_load():
    # a named .cache file loads on demand, bypassing the compat key and the guards
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    files = cache_files()
    assert len(files) == 1
    renamed = _rename_compat(files[0])

    server.force_load = [renamed]
    server.start()
    timings = process_prompt(PROMPT_A)
    assert "force load" in read_log()
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1


def test_cache_disk_v1_backward_compat():
    # files written by older builds (header version 1) must still load, not be removed
    import struct

    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    files = cache_files()
    assert len(files) == 1
    path = files[0]
    with open(path, "rb") as fh:
        data = fh.read()

    magic, version, n_tokens, n_hashes, n_ckpt, size_tokens, size_main, size_drft, size_ck, size_config = struct.unpack_from("<II7QQ", data, 0)
    assert version == 2
    hash_bytes = data[72:104]

    v1_header = struct.pack("<II7Q", magic, 1, n_tokens, n_hashes, n_ckpt, size_tokens, size_main, size_drft, size_ck) + hash_bytes
    body = data[104:len(data) - size_config]
    with open(path, "wb") as fh:
        fh.write(v1_header + body)

    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1
    assert len(cache_files()) == 1  # the v1 file was not removed as invalid


def test_cache_disk_foreign_config_restore():
    # a prefix saved under a different config key (e.g. spec/rope flags changed
    # between saves and boots) is still selected and restored when the state
    # layout is compatible - the MTP on/off migration case
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1

    server.yarn_ext_factor = 0.5
    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1


def test_cache_disk_spec_toggle_both_ways():
    # prefixes saved with a spec/draft config must load without it and vice versa:
    # the compat key changes with the spec block, the main state does not
    cache = os.environ.get("LLAMA_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
    draft = glob.glob(os.path.join(cache, "models--ggml-org-dev--stories15M_MOE", "snapshots", "*", "*.gguf"))[0]

    # save with the spec config, load without it
    server.model_draft = draft
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1

    server.model_draft = None
    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1
    server.stop()

    # save without the spec config, load with it (the draft part is dropped)
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1

    server.model_draft = draft
    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1


def test_cache_disk_lookup_diagnostics_and_draft_skip():
    cache = os.environ.get("LLAMA_CACHE", os.path.expanduser("~/.cache/huggingface/hub"))
    draft = glob.glob(os.path.join(cache, "models--ggml-org-dev--stories15M_MOE", "snapshots", "*", "*.gguf"))[0]

    server.model_draft = draft
    server.start()
    process_prompt(PROMPT_A)
    server.stop()
    assert len(cache_files()) == 1

    server.model_draft = None
    server.start()
    timings = process_prompt(PROMPT_A)
    log = read_log()
    assert TAG_DISK_LOAD in log
    assert timings["cache_n"] == len(PROMPT_A) - 1
    assert "lcp_disk: lookup summary:" in log
    assert "cfg=[" in log
    assert "-> new best" in log
    assert "drft=0.00 MiB (skipped" in log


def test_cache_disk_force_mtp_off_rs_seq_mismatch():
    # a prefix saved with recurrent rollback (rs_seq > 0, e.g. MTP on) is pre-filtered
    # out on a non-MTP boot unless --force-mtp-off is passed
    import struct

    server.start()
    process_prompt(PROMPT_A)
    server.stop()

    files = cache_files()
    assert len(files) == 1
    path = files[0]
    with open(path, "rb") as fh:
        data = fh.read()

    size_config = struct.unpack_from("<Q", data, 64)[0]
    assert size_config > 0
    config = data[len(data) - size_config:].decode()
    assert " rs_seq=0" in config
    config = config.replace(" rs_seq=0", " rs_seq=4")
    with open(path, "wb") as fh:
        fh.write(data[:len(data) - size_config] + config.encode())

    # without the flag the rs_seq mismatch marks the entry incompatible
    server.start()
    process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD not in read_log()
    server.stop()

    server.force_mtp_off = True
    server.start()
    timings = process_prompt(PROMPT_A)
    assert TAG_DISK_LOAD in read_log()
    assert timings["cache_n"] == len(PROMPT_A) - 1


def test_cache_disk_prompt_boundaries_within_run():
    server.start()
    process_prompt(PROMPT_A)
    process_prompt(PROMPT_A + PROMPT_B[:50])
    process_prompt(PROMPT_A + PROMPT_B[:80])
    assert cached_token_counts() == [200, 250, 280]
    server.stop()
    assert cached_token_counts() == [200, 250, 280]
