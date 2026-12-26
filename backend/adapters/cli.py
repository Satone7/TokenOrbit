"""Unified CLI for capturing & exporting TokenOrbit Trace JSON files.

Registered as both `tokenorbit-trace` (unified) and `tokenorbit-mock` (Phase 1 alias).

Examples:
  # Export Qwen4-35B-A3B mock trace:
  uv run tokenorbit-trace --adapter mock_qwen4 --output ../frontend/public/samples/qwen4-35b-mock.json

  # Capture a real HuggingFace model with PyTorch hooks:
  uv run tokenorbit-trace --adapter hf --model Qwen/Qwen2.5-0.5B-Instruct \
      --prompt "The capital of France is" --max-new-tokens 8 --output trace.json
"""

from __future__ import annotations

import argparse
from pathlib import Path

from core.schema import NormalizationMode, ProjectionMode
from core.universe import load_hf_universes, mock_universes, trace_ids, write_universe_pack

from .base import BaseModelAdapter
from .hf_transformers import HFTransformersAdapter
from .mock_qwen4 import MockDenseAdapter, MockQwen4Adapter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tokenorbit-trace",
        description="Capture and export a TokenOrbit 3D residual stream Trace JSON file.",
    )
    parser.add_argument(
        "--adapter",
        choices=("hf", "mock_qwen4", "mock_dense", "qwen4", "dense"),
        default="mock_qwen4",
        help="Model adapter to run (default: mock_qwen4; legacy aliases: qwen4, dense).",
    )
    parser.add_argument(
        "--model",
        dest="model_id",
        default=None,
        help="HuggingFace model ID or local path (required when --adapter hf).",
    )
    parser.add_argument(
        "--prompt",
        default=None,
        help="Input prompt text (defaults to adapter built-in prompt).",
    )
    parser.add_argument(
        "--max-new-tokens",
        "--tokens",
        dest="max_new_tokens",
        type=int,
        default=12,
        help="Number of tokens to decode (default: 12).",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 = greedy decoding, default: 0.0).",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.95,
        help="Nucleus sampling top-p when temperature > 0 (default: 0.95).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device for --adapter hf: auto | mps | cuda | cpu (default: auto).",
    )
    parser.add_argument(
        "--dtype",
        default="auto",
        help="PyTorch dtype for --adapter hf: auto | float32 | float16 | bfloat16 (default: auto).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic random seed (default: 42).",
    )
    parser.add_argument(
        "--normalization",
        choices=("unit_sphere", "rms_norm", "none"),
        default="unit_sphere",
        help="Pre-projection norm-direction decoupling strategy (default: unit_sphere).",
    )
    parser.add_argument(
        "--default-projection",
        choices=("semantic_target", "global_pca", "layer_pca"),
        default="semantic_target",
        help="Default projection mode flagged in the Trace JSON (default: semantic_target).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../frontend/public/samples/qwen4-35b-mock.json"),
        help="Destination JSON file path.",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=0,
        help="JSON indentation (0 for compact web-friendly output, default: 0).",
    )
    parser.add_argument(
        "--universe", action="store_true", help="Also project the trace in vocabulary space and export its star map."
    )
    parser.add_argument("--max-points", type=int, default=0, help="Star limit per space (0 = full)")
    return parser


def _instantiate_adapter(
    adapter_name: str,
    *,
    model_id: str | None = None,
    device: str = "auto",
    dtype: str = "auto",
) -> BaseModelAdapter:
    norm = adapter_name.lower()
    if norm in ("mock_qwen4", "qwen4"):
        return MockQwen4Adapter()
    if norm in ("mock_dense", "dense"):
        return MockDenseAdapter()
    if norm == "hf":
        if not model_id:
            raise ValueError("--model is required when --adapter hf")
        return HFTransformersAdapter(model_id=model_id, device=device, dtype=dtype)
    raise ValueError(f"Unsupported adapter: {adapter_name!r}")


def export_trace(
    output: Path,
    *,
    adapter_name: str = "mock_qwen4",
    model_id: str | None = None,
    prompt: str | None = None,
    num_tokens: int = 12,
    temperature: float = 0.0,
    top_p: float = 0.95,
    device: str = "auto",
    dtype: str = "auto",
    seed: int = 42,
    normalization: NormalizationMode = "unit_sphere",
    default_projection: ProjectionMode = "semantic_target",
    indent: int | None = 0,
    universe: bool = False,
    max_points: int = 0,
) -> Path:
    """Capture and write a schema-validated TraceDocument JSON file."""
    adapter = _instantiate_adapter(
        adapter_name, model_id=model_id, device=device, dtype=dtype
    )
    spaces = None
    if universe:
        if adapter_name == "hf" and model_id:
            spaces = load_hf_universes(model_id, normalization)
        else:
            mock = "mock_dense" if isinstance(adapter, MockDenseAdapter) else "mock_qwen4"
            spaces = mock_universes(mock, seed=seed, prompt=prompt, normalization=normalization)
    trace_doc = adapter.generate_trace(
        universes=spaces,
        prompt=prompt,
        num_tokens=num_tokens,
        seed=seed,
        temperature=temperature,
        top_p=top_p,
        normalization=normalization,
        default_projection=default_projection,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    if spaces:
        write_universe_pack(output.with_suffix(""), spaces, max_points, trace_ids(trace_doc))
    payload = trace_doc.model_dump_json(indent=indent if indent and indent > 0 else None)
    output.write_text(payload + "\n", encoding="utf-8")
    return output


def export_mock_trace(
    output: Path,
    *,
    adapter_name: str = "qwen4",
    num_tokens: int = 12,
    seed: int = 42,
    normalization: NormalizationMode = "unit_sphere",
    default_projection: ProjectionMode = "semantic_target",
    indent: int | None = 2,
) -> Path:
    """Phase 1 compatible helper wrapping `export_trace`."""
    return export_trace(
        output=output,
        adapter_name=adapter_name,
        num_tokens=num_tokens,
        seed=seed,
        normalization=normalization,
        default_projection=default_projection,
        indent=indent,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_path = export_trace(
        output=args.output,
        adapter_name=args.adapter,
        model_id=args.model_id,
        prompt=args.prompt,
        num_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        device=args.device,
        dtype=args.dtype,
        seed=args.seed,
        normalization=args.normalization,
        default_projection=args.default_projection,
        indent=args.indent,
        universe=args.universe,
        max_points=args.max_points,
    )
    size_kb = out_path.stat().st_size / 1024.0
    label = f"{args.adapter} ({args.model_id})" if args.model_id else args.adapter
    print(
        f"[TokenOrbit] Exported {label} trace ({args.max_new_tokens} tokens) -> "
        f"{out_path} ({size_kb:.1f} KB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
