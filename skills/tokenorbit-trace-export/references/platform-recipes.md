# Platform recipes

Choose the hook sites from the checked-out engine and its exact model graph. Trace two accepted tokens with a known prompt before enabling longer runs. Compare generation IDs with tracing disabled.

## C++17, bare C and Rust

For a local smoke test, compile the following file beside [tokenorbit_raw_writer.h](tokenorbit_raw_writer.h) with `c++ -std=c++17 capture.cpp -o capture`. Create an empty directory and run `TOKENORBIT_TRACE_DIR=/tmp/edge-run ./capture`. Replace the arrays with synchronized boundary buffers when integrating.

```cpp
#include "tokenorbit_raw_writer.h"
#include <cstdlib>
using namespace tokenorbit;

int main() {
    const char* dir = std::getenv("TOKENORBIT_TRACE_DIR");
    if (!dir || !*dir) return 0;
    Writer out(dir, manifest("demo", 4, 1, 8, "Hi", R"({"engine":"native"})"));
    if (!out.good()) return 1;
    float start[] = {1, 2, 3, 4};
    std::uint16_t attn[] = {0x4000, 0x4000, 0x4040, 0x4080}; // bf16
    std::uint16_t ffn[] = {104, 105, 108, 110, 0, 0, 0, 0};  // aligned
    auto h0 = out.put(start, DType::f32, 4);
    auto a = out.put(attn, DType::bf16, 4);
    auto f = out.put(ffn, DType::uint16, 8, 0.5, 100);
    const auto input = R"("input_token":{"token_id":1,"token":"Hi"})";
    return out.step(3, h0, {{a, f}}, nullptr, input) ? 0 : 2;
}
```

Create `Writer` once per request. Its manifest argument can be a complete custom JSON string. Each `put` immediately consumes a contiguous buffer and returns a JSON tensor reference. Keep only these strings until sampling. Pass optional JSON members without braces or a leading comma in `Layer.extra` and the last `step` argument. Use `quote` on dynamic text. For delta-only layers or arbitrary L1 data, build a complete one-line step object and call `commit`. Stop on a false result. A failed step can leave an unreferenced binary tail.

In C, track a `uint64_t` byte count, check `fwrite`, flush, then append an escaped JSON line and flush. In Rust use `OpenOptions::create_new`, `write_all` and `flush`. Keep fixed JSON keys and use integer IDs with null text when a JSON serializer is unavailable. Use native endianness in the manifest or explicitly emit little-endian bytes. Never reinterpret a GPU device address as a CPU slice.

## Android, Hexagon/HTP and iOS

- Select an app-writable private debug directory. Pass it once from Kotlin/Java via JNI, or from Swift via Objective-C++ to the native request builder. Mobile applications may use a launch argument or in-app debug setting instead of process environment variables.
- In QNN/HTP builds, expose the residual additions in a separate debug graph. Fetch the selected row only after execution and the host transfer have completed. Respect buffer mapping and cache coherency requirements. For a runtime equation `real = scale × (q + offset)` record `zero_point = -offset`. Verify a decoded row against the runtime's documented equation. A weight quantization setting alone does not describe activation buffers.
- On iOS, use a Core ML debug variant with the sums as named outputs. Walk array strides to select the correct batch and token. For Metal private buffers, blit into host-visible staging and wait for command completion before copying. Copy out of borrowed memory before the next inference.
- For a debuggable Android build with a shell-readable export use `adb pull /sdcard/Download/edge-run ./edge-run`. For app-private directories use the app's debug file export, or an authorized `run-as` workflow. Retrieve iOS artifacts via the development app container. Keep prompts and hidden states private.

## llama.cpp / GGML

1. Locate the graph construction for the active architecture. Identify the nodes feeding each pre-attention and pre-FFN normalization, plus the last sum feeding final normalization. Give ambiguous sums distinct debug names if needed. Gather by global layer ID and sequence position, since graph optimizations can move or omit intermediates.
2. In versions exposing [llama context callbacks](https://github.com/ggml-org/llama.cpp/blob/master/include/llama.h), configure `cb_eval` and `cb_eval_user_data` before context creation. Follow the [GGML scheduler callback contract](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml-backend.h). In the `ask` phase select just the desired nodes. In the observation phase copy the selected tensor row and return true to continue evaluation.
3. Validate shape, element type and byte strides for the selected row. Use backend tensor readback for device storage. For a dense contiguous row with hidden dimension first, its byte offset within a token matrix is `row * nb[1]`. Block-packed GGML types require unpacking into a supported activation representation. Commit once after the sampler accepts the generated ID, ignoring earlier prefill chunks.

## CUDA, vLLM, SGLang and parallel execution

- Follow the actual residual argument and return values through a fused Add + RMSNorm. In implementations such as [vLLM's normalization layers](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/layernorm.py), the addition may be in-place. Copy the updated residual before reuse. A deferred FFN addition can appear at the next layer's input norm, with the last one at the final norm. Attribute the result to its producing layer.
- Resolve the target sequence's current packed token row from scheduler metadata each iteration. Avoid recording speculative rejects or other requests. Use a debug eager path if graph replay would bypass callbacks. Schedule the host copy on the producing stream or establish an event dependency, then wait for the copy before accessing pinned memory.
- For tensor parallel output reductions, observe the post-all-reduce result on TP rank 0. All participating ranks must still execute matching collectives. Gather sequence/hidden shards in logical order if the complete row is distributed. For pipeline parallelism send each stage's contribution with request, step and global layer IDs to the single writer. Require all L indices before sampling is committed.
- Capture actual weighted expert branch outputs, including the shared gate. The router indices alone cannot recover the branch contribution. Omit `moe` if the shared output cannot be observed.

## Static graphs, Vulkan and OpenCL

Use a dedicated debug export before optimization for TensorRT, CANN, QNN or other static compilers. Mark the unnormalized sums as outputs, retaining a single last-position slice when possible. Validate the final graph still exposes these tensors. For output limits, use deterministic, identically seeded runs with matching accepted IDs and merge only after checking common boundary values.

Read the actual output format and physical strides. Undo tiling and interleaving before export. Tail padding alone maps directly to `padded_dim`. Wait for DMA or command completion and obey map/unmap lifetime. For Vulkan, synchronize the transfer and invalidate non-coherent mapped ranges when required. For OpenCL, use a blocking read or wait for the copy event or `clFinish` on its queue. Use `scp device:/path/to/export.tar .` for an accessible remote host and extract the capture locally.

## Python, MLX and PyTorch

Hook pre-normalization inputs in a pre-norm decoder. Inspect actual architecture boundaries when residual additions are fused. Take a copy of the selected last row before any in-place mutation. For PyTorch use `row.detach().contiguous().cpu()` and a uint16 view to preserve bf16 bits when a NumPy dtype is unavailable. For MLX force evaluation of the selected contiguous row before exposing host bytes. Avoid retaining the autograd graph or an entire batch.

A Python engine can write existing host buffers with the standard library alone. Here `view` is a contiguous buffer in the manifest's byte order.

```python
import json

def put(binary, view, dtype, **extra):
    data = memoryview(view).cast("B")
    offset = binary.tell()
    if binary.write(data) != data.nbytes:
        raise OSError("short tensor write")
    return dict(offset=offset, nbytes=data.nbytes, dtype=dtype, **extra)

def commit(binary, lines, record):
    binary.flush()
    lines.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    lines.flush()
```

Open `tensors.bin` in exclusive binary mode and `steps.jsonl` in exclusive UTF-8 text mode for a fresh run. If NumPy is already available, a numeric vector saved with `allow_pickle=False` can also be referenced by a relative `file` path.
