# tokenorbit-raw-v1 wire reference

Use one new directory per request. Write UTF-8 `manifest.json` once, then append bytes to `tensors.bin` and one compact UTF-8 line per accepted output to `steps.jsonl`. Flush the binary before writing and flushing the LF-terminated JSON line. No container header or hidden stride. Use finite numbers and the exact field names below.

## Manifest

```json
{"raw_schema_version":"1.0.0","model":{"name":"demo","hidden_size":4,"num_layers":1,"vocab_size":8},"prompt":"Hi","prompt_tokens":[{"token_id":1,"token":"Hi"}],"endianness":"little","default_dtype":"f32","device_info":{"arch":"arm64","accelerator":"HTP","engine":"native","quant":"W4A16"}}
```

Required fields are the version and the four model fields shown. D = hidden size ≥ 3, L = layer count ≥ 1, V = output vocabulary rows ≥ 1. Optional `trace_id`, `created_at`, `prompt`, `prompt_tokens` and open-ended `device_info` describe the run. Byte order defaults to `little`, also accepts `big`. Default dtype is `f32`. Optional model fields are `family`, `is_mock`, `attention_pattern` of length L, `has_ple`, `ple_layers`, `is_moe` and `moe_config`. Prefer actual counts such as `{"num_routed_experts":256,"num_experts_per_tok":8,"num_shared_experts":1}`. Omitted counts can only be estimated from observed expert IDs.

## Tensor references

- `{"offset":0,"nbytes":16,"dtype":"f32"}` points to a flat vector. Absolute byte offset ≥ 0. Width is 4 for f32, 2 for f16/bf16/int16/uint16, 1 for int8/uint8. Long aliases float32/float16/bfloat16 are accepted. A missing dtype inherits the binary default.
- `{"offset":16,"nbytes":16,"dtype":"uint16","padded_dim":8,"quant":{"scale":0.125,"zero_point":1024}}` stores eight elements. `nbytes = width × padded_dim`. The default element count is D. Only contiguous first D elements are decoded. All integer tensors require a finite scalar zero point and positive finite scale. Use `x = (float64(q) - zero_point) * scale`. Floating references omit quant. Store bf16 as raw 16-bit words.
- Optional `{"file":"vectors/h0.npy"}` replaces offset/nbytes. One numeric array of shape `(D,)` or `(padded_dim,)` per file inside the directory. Respect header byte order and dtype. Explicitly mark bf16 packed in uint16. Integer activations still need quant. No pickle. All-npy captures may omit the binary.

## L0 step

```json
{"step_index":0,"token_id":3,"token":null,"h_0":{"offset":0,"nbytes":16},"layers":[{"layer_idx":0,"h_after_attn":{"offset":16,"nbytes":16},"h_after_ffn":{"offset":32,"nbytes":16}}]}
```

Zero-based, consecutive steps and exactly L ordered global layer indices per step. Choose top-level `token_id` and optional `token`, or `output_token` as a token object. Every token object has a required integer `token_id` in [0,V) and optional nullable `token`. Provide the first `input_token` or the last prompt token for alignment. If missing, a supplied tokenizer can infer the last plain prompt token without adding special tokens. Otherwise the compiler warns and uses `<input>` with placeholder ID 0. Subsequent input is the previous output. Optional `output_prob` in [0,1] and `input_embedding` (defaults to `h_0`).

Use the state fields shown, or replace either with `delta_attn` or `delta_ffn`. Both forms together check conservation. Start at `h_0`, then use the preceding layer output. Compute `h_after_attn = h_pre + delta_attn` and `h_after_ffn = h_after_attn + delta_ffn`. States take precedence after validation. No lens data yields Global PCA, empty predictions and geometric fallback axes.

## L1 step extension

Supply both top-level fields on every step, or leave them off and pass `--hf-model` on the host.

```json
{
  "logit_lens":[
    {"entropy":0.69314718,"top_k":[{"token_id":1,"prob":0.5},{"token_id":3,"prob":0.5}]},
    {"entropy":0.56233514,"top_k":[{"token_id":3,"prob":0.75},{"token_id":1,"prob":0.25}]}
  ],
  "top_candidates":[
    {"token_id":3,"prob":0.75,"unembedding":{"offset":48,"nbytes":16}},
    {"token_id":1,"prob":0.25,"unembedding":{"offset":64,"nbytes":16}}
  ]
}
```

Supply L+1 snapshots including the embedding and each layer output, before the final norm. Snapshot entropy uses the full normalized vocabulary distribution in nats. Entries extend token objects with `prob` and optional `logit`. Keep full-softmax probabilities in descending order, unique IDs, nonempty lists. Candidate rows carry `prob` and the corresponding raw output weight vector. Their ranks must match the final snapshot where both exist. Six f32 rows at D=2048 cost 48 KiB.

## L2 layer extension

```json
{"attn_type":"deltanet","moe":{"top_experts":[{"id":2,"weight":1.0}],"delta_shared":{"offset":80,"nbytes":16}},"delta_ple":{"offset":96,"nbytes":16}}
```

Add optional members to an existing layer. Choose `standard` (default), `deltanet` or `qsa`. Provide unique expert IDs with weights in [0,1] and the gated shared contribution. Optional `delta_routed` is checked against `delta_ffn - delta_shared`. For PLE provide `delta_ple`, `h_out` or both, with `h_out = h_after_ffn + delta_ple`. Omit both for ordinary layers. Keep PLE indices and attention types consistent throughout the sequence. L2 is independent of vocabulary coverage.

## Diagnostics

`--residual-tol` is the maximum absolute discrepancy per component, default 1e-3. Only redundant measurements provide an independent residual check. `--allow-partial` recovers a complete prefix after a torn final JSON record or binary tail. `--no-allow-partial` makes recovery conditions fatal. All completed records must validate. The host report includes the maximum across all three projections and their MoE joins. Unit-sphere closure must be below 1e-12.
