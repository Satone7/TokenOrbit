"""Export full or sampled vocabulary packs and optional aligned trajectories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .raw_compiler import closure_error, compile_raw_capture
from .schema import TraceDocument
from .trace_builder import build_trace_document
from .universe import (
    load_hf_universes,
    mock_universes,
    project_universes,
    trace_ids,
    write_universe_pack,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--hf-model", help="local HF directory or locally cached Hub ID")
    source.add_argument("--mock-qwen4", action="store_true")
    parser.add_argument(
        "--output", "-o", type=Path, required=True, help="output path prefix, e.g. samples/demo"
    )
    parser.add_argument(
        "--max-points", type=int, default=0, help="per space, 0 = entire vocabulary"
    )
    parser.add_argument("--normalization", choices=["unit_sphere", "rms_norm", "none"])
    parser.add_argument(
        "--trace",
        type=Path,
        help="raw-v1 directory, reproducible mock, or already aligned TraceDocument",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-tokens", type=int, default=12, help="mock decode length")
    args = parser.parse_args(argv)
    prefix = Path(
        str(args.output).removesuffix(".json").removesuffix(".bin").removesuffix(".universe")
    )
    try:
        doc = None
        if args.trace and not args.trace.is_dir():
            doc = TraceDocument.model_validate_json(args.trace.read_bytes())
        norm = args.normalization or (doc.normalization if doc else "unit_sphere")
        if doc and norm != doc.normalization:
            raise ValueError("Normalization must match the supplied trace")
        if args.mock_qwen4:
            from adapters.mock_qwen4 import MockQwen4Adapter

            if args.trace and args.trace.is_dir():
                parser.error("use --hf-model for raw capture directories")
            prompt = doc.prompt if doc else None
            raw = MockQwen4Adapter().capture_raw_trace(
                prompt=prompt,
                num_tokens=len(doc.tokens) if doc else args.num_tokens,
                seed=args.seed,
            )
            if doc and (
                not doc.model.is_mock
                or len(doc.tokens) != len(raw.tokens)
                or any(
                    t.input_token.token_id != r.input_token.token_id
                    or len(t.layers) != len(r.layers)
                    or any(
                        abs(l.raw_norm - float((v.h_out @ v.h_out) ** 0.5)) > 1e-7
                        for l, v in zip(t.layers, r.layers)
                    )
                    or t.output_token.token_id != r.output_token.token_id
                    or abs(t.embedding.raw_norm - float((r.h_0 @ r.h_0) ** 0.5)) > 1e-7
                    for t, r in zip(doc.tokens, raw.tokens)
                )
            ):
                raise ValueError("Cannot reproduce this mock trace. Check --seed and model")
            spaces = mock_universes(seed=args.seed, prompt=prompt, normalization=norm)
            if doc:
                for t, r in zip(doc.tokens, raw.tokens):
                    t.universe_projections = project_universes(r, spaces)
            else:
                doc = build_trace_document(raw, normalization=norm, universes=spaces)
        else:
            pinned = None
            if doc:
                index = args.trace.with_suffix(".universe.json")
                if index.is_file():
                    pinned = json.loads(index.read_text(encoding="utf-8")).get("spaces")
            spaces = load_hf_universes(args.hf_model, norm, pinned=pinned)
            if args.trace and args.trace.is_dir():
                doc, _ = compile_raw_capture(
                    args.trace, hf_model=args.hf_model, normalization=norm, universes=spaces
                )
            elif doc and any(
                not t.universe_projections
                or {k: v.basis_id for k, v in t.universe_projections.items()}
                != {k: v.basis_id for k, v in spaces.items()}
                for t in doc.tokens
            ):
                raise ValueError(
                    "Cannot reconstruct hidden states from 3D coordinates. Pass a raw-v1 directory to --trace"
                )
        retain = trace_ids(doc) if doc else set()
        # Keep both search examples in the distributable mock snapshot.
        if args.mock_qwen4 and args.max_points >= len(retain) + 2:
            retain.update((501, 502))
        write_universe_pack(prefix, spaces, args.max_points, retain)
        if doc:
            trace_path = Path(str(prefix) + ".json")
            if not args.trace or args.trace.resolve() != trace_path.resolve() or args.mock_qwen4:
                trace_path.write_text(doc.model_dump_json() + "\n", encoding="utf-8")
            print(f"tokens={len(doc.tokens)} max_closure_error={closure_error(doc):.3g}")
        for name, u in spaces.items():
            print(
                f"{name}: {min(args.max_points or len(u.texts), len(u.texts))}/{len(u.texts)} stars, tied={u.is_tied}, orthogonality={u.projector.orthonormality_err:.3g}"
            )
        print(f"{prefix}.universe.bin: {Path(str(prefix) + '.universe.bin').stat().st_size} bytes")
        return 0
    except (ValueError, OSError, RuntimeError, ArithmeticError) as exc:
        print(f"tokenorbit-universe: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
