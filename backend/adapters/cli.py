"""CLI for exporting TokenOrbit mock traces (default: Qwen4-35B-A3B)."""

from __future__ import annotations

import argparse
from pathlib import Path

from core.schema import NormalizationMode, ProjectionMode

from .mock_qwen4 import MockDenseAdapter, MockQwen4Adapter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tokenorbit-mock",
        description="Generate a synthetic TokenOrbit 3D residual stream Trace JSON file.",
    )
    parser.add_argument(
        "--adapter",
        choices=("qwen4", "dense"),
        default="qwen4",
        help="Model adapter to simulate (default: qwen4).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("../frontend/public/samples/qwen4-35b-mock.json"),
        help="Destination JSON file path.",
    )
    parser.add_argument(
        "--tokens",
        type=int,
        default=12,
        help="Number of generated decode tokens (default: 12).",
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
        "--indent",
        type=int,
        default=0,
        help="JSON indentation (0 for compact web-friendly output, default: 0).",
    )
    return parser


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
    """Generate and write a validated TraceDocument JSON file."""
    adapter = MockQwen4Adapter() if adapter_name == "qwen4" else MockDenseAdapter()
    trace_doc = adapter.generate_trace(
        num_tokens=num_tokens,
        seed=seed,
        normalization=normalization,
        default_projection=default_projection,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = trace_doc.model_dump_json(indent=indent if indent and indent > 0 else None)
    output.write_text(payload + "\n", encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    out_path = export_mock_trace(
        output=args.output,
        adapter_name=args.adapter,
        num_tokens=args.tokens,
        seed=args.seed,
        normalization=args.normalization,
        default_projection=args.default_projection,
        indent=args.indent,
    )
    size_kb = out_path.stat().st_size / 1024.0
    print(f"[TokenOrbit] Exported {args.adapter} mock trace ({args.tokens} tokens) -> {out_path} ({size_kb:.1f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
