---
name: tokenorbit-trace-export
description: Instrument an LLM inference engine to export one request's unnormalized residual stream as TokenOrbit raw-v1, recover interrupted captures, or compile and verify TraceDocument v1.0.0. Use for Android/iOS, NPU, GPU, C/C++/Rust, llama.cpp, vLLM, SGLang, PyTorch and MLX capture integrations.
---

# TokenOrbit trace export

Produce a small, reproducible capture and verify it with the host compiler. Keep the device path free of new dependencies. Do projection, normalization and optional full-vocabulary Logit Lens on the host.

## Pick the smallest useful capture

- **L0** is the preferred first integration on mobile, NPU and GPU. Record `h_0` and each layer's residual immediately after attention and FFN. Include the sampled ID even if the decoded token string is unavailable.
- **L1** adds predictions and vocabulary anchors. Prefer `--hf-model` with matching host weights. Only export native snapshots and final Top-K unembedding rows if the engine already provides them or uses a custom output transform.
- **L2** adds hybrid attention types, PLE and expert contributions wherever available. This can accompany L0 or L1.

Read [the wire contract](references/raw-v1-contract.md) when choosing fields. Consult the relevant engine section of [platform recipes](references/platform-recipes.md) to find the boundary tensors. For native code use [the standalone C++17 writer](references/tokenorbit_raw_writer.h).

## Instrument the exact boundaries

1. Resolve `TOKENORBIT_TRACE_DIR` or a debug switch at request setup. Default off. Keep hooks, copies, graph outputs, allocations and file I/O off the normal execution path. Use one fresh private directory per traced request.
2. Filter by stable request/sequence ID across batching, reorder and eviction. Step 0 reads the last prefill row for the first generated ID. Later steps read one decoded position. Commit only accepted tokens in sequence order.
3. Capture the **unnormalized residual sum**. A fused Add + RMSNorm can overwrite its inputs. Identify the buffer holding the sum, copy before reuse and never take `norm_out`. Check one layer against a non-fused debug run or a separately captured additive delta.
4. Preserve native bf16 or f32 when possible. Large Qwen activations can overflow fp16. For affine int8, uint8, int16 or uint16 keep the original bits, scale and zero point. Never silently clamp non-finite values.
5. For static QNN/HTP, CoreML, TensorRT or CANN graphs, expose add boundaries as debug outputs. Synchronize the producing queue and device-to-host transfer, observe the mapping lifetime and untile to contiguous hidden order. Describe tail-only alignment with `padded_dim`.
6. Under tensor parallelism observe the complete post-`all_reduce` vector and write once on rank 0. Gather sharded hidden axes first. Under pipeline parallelism collect globally indexed layers at the designated writer before committing the token.
7. Append tensors immediately. Flush `tensors.bin` before appending and flushing one `steps.jsonl` line per token. Retain only current-step references. Stop on write failure. Retrieve the finished directory via `adb pull`, the app's debug file export or `scp` as applicable.

## Verify on the host

Run from the skill directory. The script searches PATH, then uses `uv` with its enclosing TokenOrbit checkout or `TOKENORBIT_ROOT`. In a copied skill, set that variable to a local checkout when the CLI is absent.

```bash
python3 scripts/compile_and_verify.py /tmp/capture --validate-only --no-allow-partial
python3 scripts/compile_and_verify.py /tmp/capture -o trace.json
python3 scripts/compile_and_verify.py /tmp/capture -o enriched.json --hf-model /models/matching-hf
```

Use `--tokenizer /models/tokenizer` for text alone. For interrupted runs allow partial recovery and report the skipped lines. Treat nonzero exit, a missing expected step, a non-finite value or an unexpected residual mismatch as an instrumentation issue. Check row selection, fused outputs, dtype, scale and synchronization before changing tolerance.

Import the compiled JSON in TokenOrbit. Confirm step count, layer order, input/output IDs and continuity. Pure L0 opens in Global PCA with empty predictions. L1 restores semantic anchors. Report the engine, device, capture level, errors, recovery status and paths to artifacts. Distinguish real device checks from simulated or host-only checks.
