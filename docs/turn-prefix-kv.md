# Experimental CPU turn prefixes

Start a dedicated single-user server with a directory containing trusted text snapshots made by the same tokenizer. All callers can elicit content from these files, including earlier prompts and control tokens. Use a separate folder for each trust boundary. The reader checks token IDs and hashes but cannot verify tokenizer identity.

```sh
build/bin/llama-server -m model.gguf -np 1 -ngl 0 -fa on -c 8192 \
  -ctk q8_0 -ctv q8_0 --no-mmproj --turn-prefix-dir ./trusted-snapshots \
  --turn-prefix-budget 2048 --host 127.0.0.1 --port 9931
```

Copy selected .cache files from an earlier --index-prefixes run into the directory, preserving their names. Subfolders are scanned recursively. Use Q4_0 or Q8_0 for each KV type. Disable context shift, speculative decoding, multimodal projections and disk snapshot writes.

Each /v1/chat/completions request uses the latest user message as its query. Sending a tool result or a document in a follow-up request triggers a fresh scan. The server does not interrupt generation when the model emits a tag. A single-token query matches that token. Longer queries score by distinct adjacent token pairs in common. Ties use path order. Whole snapshots fit greedily within the replay budget and remaining context after reserving the requested output length (one token if unspecified). Identical token hashes are deduplicated. No fixed limit applies to file count.

The selected token sequences precede the rendered prompt verbatim. The server replays the entire combined input each request to recompute positions and causal state. It disables RAM prompt reuse and clears the slot even on misses. Expect extra prefill time. The quantized cache covers the whole sequence. An additional FP16 copy of selected attention rows comes from live K/V projections. Attention reads these rows and a temporary FP16 expansion of the quantized remainder per layer. The overlay consumes two bytes per selected K or V element plus scratch space. Recurrent states and Qwen4 sparse selection masks retain their native behavior.

Check the server log for "turn prefixes" with matched, selected and replay counts. Remove --turn-prefix-dir to return to normal caching. This is a CPU prototype. Test memory, output quality and speed on the intended model before deployment.
