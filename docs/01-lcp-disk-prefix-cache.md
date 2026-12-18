# LCP disk prefix cache

The server can reuse a prompt's longest common prefix across requests and restarts.
Point it at an existing private directory and leave the RAM prompt cache enabled.

```sh
llama-server -m model.gguf --cache-disk /path/to/cache --cache-disk-keep 4
```

## Retention

Use a stable string unique to each chat. The server checks these fields in order
and uses the first nonempty string.

1. JSON `session_id`
2. JSON `conversation_id`
3. HTTP header `X-Conversation-Id`
4. JSON `prompt_cache_key`

Keep the same identity for message, tool and compaction requests. For example,
a Responses client can send `"prompt_cache_key": "chat-42"` on every turn.
Clients sharing a cache should use distinct IDs. These identifiers control
retention and provide no access isolation. Compatible prefix lookup remains shared.

| Setting | Default | Effect |
|---|---|---|
| `--cache-disk PATH` or `LLAMA_ARG_CACHE_DISK` | Off | Enable disk snapshots in an existing directory. |
| `--cache-disk-keep N` or `LLAMA_ARG_CACHE_DISK_KEEP` | 4 | Keep the newest N ordinary saves per session, model, configuration and compatibility key. Zero disables count pruning. |
| `LLAMA_ARG_CACHE_DISK_MAX_SIZE` | -1 | Optional directory-wide limit in MiB after pending rotation. Skip a save that would exceed the limit. |
| `LLAMA_ARG_SAVE_PARTIAL_PREFIXES` | Off | Include evaluated portions of interrupted prefills in the same window. |

A session's first cold-start snapshot has a protected `system-` filename.
Later cold misses in that session use the ordinary window. With a limit of
two, a cold start followed by two tool requests and a compacted prompt leaves
the cold-start anchor, the second tool request and the compacted prompt.
The limit counts files. Checkpoints inside a file use their own limit.

A read or exact hit does not advance save order or transfer ownership.
A lower limit takes effect on the next successful new save. The server
stores a SHA-256 digest of the session string and a sequence number in
the v2 configuration trailer. It never infers ownership from a slot,
a shared system prompt or a file's modification time.

Old files without a session tag remain readable and stay outside the window.
Requests without an identifier retain the prior behavior. A fully covered
unkeyed source may be replaced by its unkeyed extension. Divergent branches
remain on disk. Unkeyed requests cannot retire a tagged source.

## Save and restore paths

- `tools/server/server-context.cpp` calls `persist_prompt()` once after an eligible
  prompt finishes prefill, before the first generated token. This includes
  ordinary completions and Dynamic KV. One user turn may include several
  model requests. FP16 row selection and individual checkpoints do not
  write additional prefix files. Generated continuations stay in RAM.
- `tools/server/server-slot-sched.cpp` indexes compatible files recursively.
  New files live under `model-<hash>/w<quant>__<config>/`. The optional
  `system-` label precedes the compatibility key and prompt hash.
- The writer refreshes the index under the directory lock and computes
  which files will expire. It closes the temporary file and renames it
  before removing any old snapshots. Allow free space for one more snapshot.
  A failed write or rename leaves the existing window intact.
- Restoring a recurrent model requires a usable rollback point. A long
  token match can still require replay from an earlier checkpoint.
- Snapshots contain the original prompt tokens. Keep the directory private.

## Verification

The `lcp_disk: saved` and `lcp_disk: session window` logs show writes and
removals. With `--metrics`, compare `llamacpp:prompt_cache_disk_saves_total`
and `llamacpp:prompt_cache_disk_evictions_total` with the current file count
and bytes in `llamacpp:prompt_cache_disk_files` and `llamacpp:prompt_cache_disk_bytes`.
The cumulative bytes written can exceed the space currently occupied.

Run `test-server-component disk_session_window` for the disk policy and
`tools/server/tests/unit/test_cache_disk.py -k session_window` under pytest
for the ordinary and Dynamic KV request paths.
