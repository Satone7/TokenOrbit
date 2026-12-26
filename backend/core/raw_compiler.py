"""Compile tokenorbit-raw-v1 captures on the host without changing TraceDocument v1."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

import numpy as np

from .raw_capture import (
    Layer,
    Manifest,
    Step,
    Tensor,
    TensorReader,
    Token,
    TruncatedTensor,
    read_json,
)
from .raw_lens import LensNorm, OfflineLens, Vocabulary
from .schema import (
    LogitLensEntry,
    LogitLensSnapshot,
    ModelMetadata,
    MoEConfig,
    NormalizationMode,
    ProjectionMode,
    RawLayerTrace,
    RawMoELayerUpdate,
    RawSequenceTrace,
    RawTokenTrace,
    TokenRef,
    TraceDocument,
)
from .trace_builder import build_trace_document
from .universe import Space, Universe, load_hf_universes, trace_ids, write_universe_pack


@dataclass
class CompileReport:
    level: str = "L0"
    has_lens: bool = False
    lens_norm: str = "n/a"
    norm_source: str = "n/a"
    tokens: int = 0
    layers: int = 0
    dtypes: list[str] = field(default_factory=list)
    max_residual_error: float = 0.0
    max_closure_error: float = 0.0
    skipped_lines: int = 0
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        return (
            f"raw-v1 {self.level} | tokens={self.tokens} layers={self.layers} "
            f"dtypes={','.join(self.dtypes)} lens={'yes' if self.has_lens else 'no'} "
            f"lens_norm={self.lens_norm} norm_source={self.norm_source} "
            f"NaN/Inf=0 max_residual_error={self.max_residual_error:.6g} "
            f"max_3d_closure_error={self.max_closure_error:.6g} skipped_lines={self.skipped_lines}"
        )


class _Decoder:
    def __init__(
        self,
        manifest: Manifest,
        reader: TensorReader,
        vocab: Vocabulary,
        report: CompileReport,
        tolerance: float,
    ):
        self.model = manifest.model
        self.reader = reader
        self.vocab = vocab
        self.report = report
        self.tolerance = tolerance

    def token(self, t: Token) -> TokenRef:
        if t.token_id >= self.model.vocab_size:
            raise ValueError(
                f"token_id {t.token_id} outside vocabulary of size {self.model.vocab_size}"
            )
        return self.vocab.token(t.token_id, t.token)

    def check(self, name: str, actual: np.ndarray, expected: np.ndarray) -> None:
        error = np.abs(actual - expected)
        maximum = float(error.max())
        self.report.max_residual_error = max(self.report.max_residual_error, maximum)
        if not math.isfinite(maximum) or maximum > self.tolerance:
            raise ValueError(
                f"{name}: residual error {maximum:.8g} at component {error.argmax()} "
                f"exceeds --residual-tol {self.tolerance:g}"
            )

    def update(
        self,
        before: np.ndarray,
        state: Tensor | None,
        delta: Tensor | None,
        state_name: str,
        delta_name: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        if state is None and delta is None:
            raise ValueError(f"missing {state_name} or {delta_name}")
        change = self.reader.read(delta, delta_name) if delta else None
        if state:
            after = self.reader.read(state, state_name)
            if change is not None:
                self.check(state_name, after, before + change)
            # Quantized redundant deltas can differ slightly. Boundary states win.
            return after, after - before
        assert change is not None
        return before + change, change

    def layer(self, item: Layer, before: np.ndarray) -> RawLayerTrace:
        idx = item.layer_idx
        pattern = self.model.attention_pattern
        attn_type = item.attn_type or (pattern[idx] if pattern else "standard")
        if pattern and attn_type != pattern[idx]:
            raise ValueError("attn_type disagrees with manifest attention_pattern")
        attn, da = self.update(
            before, item.h_after_attn, item.delta_attn, "h_after_attn", "delta_attn"
        )
        ffn, df = self.update(attn, item.h_after_ffn, item.delta_ffn, "h_after_ffn", "delta_ffn")
        out, ple = ffn, None
        if item.h_out or item.delta_ple:
            out, ple = self.update(ffn, item.h_out, item.delta_ple, "h_out", "delta_ple")
        moe = None
        if item.moe:
            experts = item.moe.top_experts
            ids = {e.id for e in experts}
            config = self.model.moe_config
            if len(ids) != len(experts):
                raise ValueError("duplicate moe.top_experts IDs")
            if config and (
                max(ids) >= config.num_routed_experts or len(ids) > config.num_experts_per_tok
            ):
                raise ValueError("moe.top_experts out of range for moe_config")
            shared = self.reader.read(item.moe.delta_shared, "moe.delta_shared")
            if item.moe.delta_routed:
                routed = self.reader.read(item.moe.delta_routed, "moe.delta_routed")
                self.check("moe.delta_shared + delta_routed", shared + routed, df)
            moe = RawMoELayerUpdate(experts, shared, df - shared)
        return RawLayerTrace(
            layer_idx=idx,
            attn_type=attn_type,
            h_pre=before,
            delta_attn=da,
            h_after_attn=attn,
            delta_ffn=df,
            h_after_ffn=ffn,
            h_out=out,
            delta_ple=ple,
            moe=moe,
        )

    def step(self, item: Step, previous: TokenRef | None) -> RawTokenTrace:
        count = self.model.num_layers
        if len(item.layers) != count:
            raise ValueError(f"expected {count} layers, got {len(item.layers)}")
        if (item.logit_lens is None) != (item.top_candidates is None):
            raise ValueError("L1 requires both logit_lens and top_candidates")
        if item.logit_lens is not None and len(item.logit_lens) != count + 1:
            raise ValueError(f"expected {count + 1} logit_lens snapshots including h_0")
        input_token = self.token(item.input_token) if item.input_token else previous
        if previous and input_token and input_token.token_id != previous.token_id:
            raise ValueError("input_token does not continue the prompt or previous output_token")
        h0 = self.reader.read(item.h_0, "h_0")
        embedding = (
            self.reader.read(item.input_embedding, "input_embedding")
            if item.input_embedding
            else h0
        )
        layers: list[RawLayerTrace] = []
        for i, layer in enumerate(item.layers):
            if i != layer.layer_idx:
                raise ValueError(f"expected layer_idx={i}, got {layer.layer_idx}")
            try:
                layers.append(self.layer(layer, layers[-1].h_out if layers else h0))
            except ValueError as exc:
                raise type(exc)(f"layer {i}: {exc}") from exc

        snapshots: list[LogitLensSnapshot] = []
        candidates = []
        prob = item.output_prob
        if item.logit_lens and item.top_candidates:
            for i, snap in enumerate(item.logit_lens):
                self.check_ranking(snap.top_k, f"logit_lens[{i}]")
                entries = [
                    LogitLensEntry(**self.token(p).model_dump(), prob=p.prob, logit=p.logit)
                    for p in snap.top_k
                ]
                snapshots.append(LogitLensSnapshot(top_k=entries, entropy=snap.entropy))
            self.check_ranking(item.top_candidates, "top_candidates")
            final = snapshots[-1].top_k
            for i, cand in enumerate(item.top_candidates):
                if i < len(final) and (
                    cand.token_id != final[i].token_id or abs(cand.prob - final[i].prob) > 1e-5
                ):
                    raise ValueError(f"top_candidates[{i}] disagrees with final logit_lens")
                vector = self.reader.read(cand.unembedding, f"top_candidates[{i}].unembedding")
                candidates.append((self.token(cand), vector, cand.prob))
            if prob is None:
                prob = next(
                    (
                        p.prob
                        for p in [*final, *item.top_candidates]
                        if p.token_id == item.output_token.token_id
                    ),
                    None,
                )
        else:
            snapshots = [LogitLensSnapshot(top_k=[], entropy=0.0) for _ in range(count + 1)]
        return RawTokenTrace(
            step_index=item.step_index,
            input_token=input_token or TokenRef(token_id=0, token="<input>"),
            output_token=self.token(item.output_token),
            output_prob=prob if prob is not None else 0.0,
            h_0=h0,
            input_embedding=embedding,
            layers=layers,
            embedding_logit_lens=snapshots[0],
            layer_logit_lens=snapshots[1:],
            top_candidates=candidates,
        )

    @staticmethod
    def check_ranking(items: list, name: str) -> None:
        probabilities = [p.prob for p in items]
        if (
            len({p.token_id for p in items}) != len(items)
            or sum(probabilities) > 1.00001
            or probabilities != sorted(probabilities, reverse=True)
        ):
            raise ValueError(
                f"{name}: expected unique IDs and descending probabilities summing to ≤ 1"
            )


def _metadata(
    manifest: Manifest, tokens: list[RawTokenTrace], report: CompileReport
) -> ModelMetadata:
    model = manifest.model
    pattern = [x.attn_type for x in tokens[0].layers]
    ple = [x.layer_idx for x in tokens[0].layers if x.delta_ple is not None]
    for token in tokens[1:]:
        if [x.attn_type for x in token.layers] != pattern or [
            x.layer_idx for x in token.layers if x.delta_ple is not None
        ] != ple:
            raise ValueError(f"step {token.step_index}: attention or PLE pattern changed")
    if model.ple_layers is not None and sorted(model.ple_layers) != ple:
        raise ValueError("manifest ple_layers disagrees with captured PLE updates")
    if model.has_ple is not None and model.has_ple != bool(ple):
        raise ValueError("manifest has_ple disagrees with captured PLE updates")
    experts = [x.moe.top_experts for t in tokens for x in t.layers if x.moe]
    config = model.moe_config
    if experts and config is None:
        config = MoEConfig(
            num_routed_experts=1 + max(e.id for row in experts for e in row),
            num_experts_per_tok=max(map(len, experts)),
            num_shared_experts=1,
        )
        report.warnings.append("moe_config inferred from observed IDs and one shared branch")
    if model.is_moe is not None and model.is_moe != bool(config):
        raise ValueError("manifest is_moe disagrees with moe_config or captured experts")
    if config and config.num_experts_per_tok > config.num_routed_experts:
        raise ValueError("num_experts_per_tok exceeds num_routed_experts")
    if experts or ple or any(a != "standard" for a in pattern):
        report.level = "L2"
    return ModelMetadata.model_validate(
        {
            **model.model_dump(),
            "attention_pattern": pattern,
            "is_moe": bool(config),
            "moe_config": config,
            "has_ple": bool(ple),
            "ple_layers": ple,
        }
    )


def _steps(
    root: Path, decoder: _Decoder, previous: TokenRef | None, allow_partial: bool
) -> list[RawTokenTrace]:
    report = decoder.report
    tokens: list[RawTokenTrace] = []
    path = root / "steps.jsonl"
    with path.open("rb") as stream:
        size = path.stat().st_size
        for index, line in enumerate(stream):
            where = f"steps.jsonl:{index + 1} (step {index})"
            try:
                try:
                    obj = read_json(line)
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    if allow_partial and stream.tell() == size and not line.endswith(b"\n"):
                        report.skipped_lines += 1
                        report.warnings.append(
                            f"{where}: skipped incomplete final JSON line ({exc})"
                        )
                        break
                    raise
                step = Step.model_validate(obj, strict=True)
                if step.step_index != index:
                    raise ValueError(f"expected step_index={index}, got {step.step_index}")
                token = decoder.step(step, previous)
                if report.skipped_lines:
                    raise ValueError(
                        "complete token after incomplete tensors, not a truncated tail"
                    )
                tokens.append(token)
                previous = token.output_token
            except TruncatedTensor as exc:
                if not allow_partial:
                    raise ValueError(f"{where}: {exc}") from exc
                report.skipped_lines += 1
                # Later truncated records may include an explicit input_token. Check
                # against this row’s sampled ID, not the last fully recovered token.
                previous = decoder.token(step.output_token)
                report.warnings.append(f"{where}: skipped incomplete token ({exc})")
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc
    if not tokens:
        raise ValueError("no complete tokens in steps.jsonl. " + " ".join(report.warnings))
    extra = decoder.reader.size - decoder.reader.end
    if extra > 0:
        warning = f"tensors.bin: {extra} trailing bytes without a complete reference"
        if not allow_partial:
            raise ValueError(warning)
        report.warnings.append(warning)
    return tokens


def load_raw_capture(
    directory: str | Path,
    *,
    allow_partial: bool = True,
    residual_tol: float = 1e-3,
    hf_model: str | Path | None = None,
    tokenizer: str | Path | None = None,
    lens_norm: LensNorm = "auto",
) -> tuple[RawSequenceTrace, CompileReport]:
    """Decode all committed steps into host float64 states, optionally adding Logit Lens."""
    root = Path(directory)
    if not math.isfinite(residual_tol) or residual_tol < 0:
        raise ValueError("--residual-tol must be finite and non-negative")
    try:
        manifest = Manifest.model_validate(
            read_json((root / "manifest.json").read_bytes()), strict=True
        )
    except ValueError as exc:
        raise ValueError(f"manifest.json: {exc}") from exc
    model = manifest.model
    if model.attention_pattern is not None and len(model.attention_pattern) != model.num_layers:
        raise ValueError("manifest.json: attention_pattern length must equal num_layers")
    report = CompileReport(layers=model.num_layers)
    if hf_model and not tokenizer:
        path = Path(hf_model)
        if not path.is_dir() or any(path.glob("tokenizer*")) or (path / "vocab.json").exists():
            tokenizer = hf_model
        else:
            report.warnings.append(
                "no tokenizer assets, using #ID labels. Supply --tokenizer for text"
            )
    vocab = Vocabulary(str(tokenizer) if tokenizer else None)
    with TensorReader(root, manifest) as reader, np.errstate(over="raise", invalid="raise"):
        decoder = _Decoder(manifest, reader, vocab, report, residual_tol)
        prompt = [decoder.token(t) for t in manifest.prompt_tokens]
        tokens = _steps(root, decoder, prompt[-1] if prompt else None, allow_partial)
        report.dtypes = sorted(reader.dtypes)
    if not prompt and tokens[0].input_token.token == "<input>" and vocab.tokenizer is not None:
        # Minimal producers may only know the plain prompt. Never overwrite a recorded ID.
        ids = (
            vocab.tokenizer.encode(manifest.prompt, add_special_tokens=False)
            if manifest.prompt
            else []
        )
        if ids:
            prompt = [decoder.token(Token(token_id=tid)) for tid in ids]
            tokens[0].input_token = prompt[-1]
            report.warnings.append(
                "first input inferred by tokenizing the plain prompt without special tokens"
            )
    if not prompt and tokens[0].input_token.token == "<input>":
        report.warnings.append(
            "no prompt_tokens or first input_token, using <input> (placeholder ID 0)"
        )
    metadata = _metadata(manifest, tokens, report)
    if hf_model:
        lens = OfflineLens(
            str(hf_model),
            model.hidden_size,
            model.vocab_size,
            model.num_layers,
            lens_norm=lens_norm,
            device_info=manifest.device_info,
        )
        report.lens_norm = lens.mode
        report.norm_source = lens.norm_source
        for token in tokens:
            lens.apply(token, vocab)
    report.tokens = len(tokens)
    report.has_lens = all(t.top_candidates for t in tokens)
    if report.has_lens:
        if report.level != "L2":
            report.level = "L1"
    elif any(t.top_candidates for t in tokens):
        raise ValueError("mixed L0 and L1 steps, supply --hf-model to complete the capture")
    generated = "".join(t.output_token.token for t in tokens)
    if vocab.tokenizer is not None:
        # A UTF-8 character can span more than one byte-level token.
        generated = vocab.tokenizer.decode(
            [t.output_token.token_id for t in tokens],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
    return RawSequenceTrace(
        trace_id=manifest.trace_id or root.resolve().name,
        created_at=manifest.created_at,
        model=metadata,
        prompt=manifest.prompt,
        prompt_tokens=prompt,
        generated_text=generated,
        tokens=tokens,
    ), report


def closure_error(doc: TraceDocument) -> float:
    """Measure all arrow, MoE, inter-layer and endpoint joins in the serialized coordinates."""
    maximum = 0.0

    def check(a, b, delta=(0.0, 0.0, 0.0)):
        nonlocal maximum
        diff = np.asarray(a) + delta - b
        if not np.isfinite(diff).all():
            raise ValueError("NaN/Inf in projected coordinates")
        maximum = max(maximum, float(np.abs(diff).max()))

    for token in doc.tokens:
        for view in [*token.projections.values(), *(token.universe_projections or {}).values()]:
            previous = view.h0_3d
            for x in view.layers:
                check(previous, x.h_pre_3d)
                check(x.h_pre_3d, x.h_after_attn_3d, x.delta_attn_3d)
                check(x.h_after_attn_3d, x.h_after_ffn_3d, x.delta_ffn_3d)
                check(x.h_after_ffn_3d, x.h_out_3d, x.delta_ple_3d or (0, 0, 0))
                if x.moe:
                    check(x.moe.shared_delta_3d, x.delta_ffn_3d, x.moe.routed_delta_3d)
                previous = x.h_out_3d
            check(previous, view.final_3d)
    return maximum


def compile_raw_capture(
    directory: str | Path,
    *,
    normalization: NormalizationMode = "unit_sphere",
    default_projection: ProjectionMode | Literal["auto"] = "auto",
    allow_partial: bool = True,
    residual_tol: float = 1e-3,
    hf_model: str | Path | None = None,
    tokenizer: str | Path | None = None,
    lens_norm: LensNorm = "auto",
    universes: dict[Space, Universe] | None = None,
) -> tuple[TraceDocument, CompileReport]:
    """Compile a complete offline TraceDocument v1 and return the validation report."""
    raw, report = load_raw_capture(
        directory,
        allow_partial=allow_partial,
        residual_tol=residual_tol,
        hf_model=hf_model,
        tokenizer=tokenizer,
        lens_norm=lens_norm,
    )
    if default_projection == "auto":
        default_projection = "semantic_target" if report.has_lens else "global_pca"
    with np.errstate(over="raise", invalid="raise"):
        doc = build_trace_document(
            raw,
            normalization=normalization,
            default_projection=default_projection,
            equation_atol=residual_tol,
            universes=universes,
        )
        report.max_closure_error = closure_error(doc)
    if normalization == "unit_sphere" and report.max_closure_error >= 1e-12:
        raise ValueError(
            f"3D closure error {report.max_closure_error:g} exceeds unit-sphere tolerance"
        )
    return doc, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, metavar="RAW_DIR")
    parser.add_argument("-o", "--output", type=Path)
    parser.add_argument(
        "--normalization", choices=["unit_sphere", "rms_norm", "none"], default="unit_sphere"
    )
    parser.add_argument(
        "--default-projection",
        choices=["auto", "semantic_target", "global_pca", "layer_pca"],
        default="auto",
    )
    parser.add_argument("--hf-model", help="local HF directory or Hub ID for offline Logit Lens")
    parser.add_argument(
        "--lens-norm",
        choices=("auto", "rmsnorm", "none"),
        default="auto",
        help="Final readout normalization, independent of trajectory normalization",
    )
    parser.add_argument("--tokenizer", help="tokenizer directory or Hub ID for missing token text")
    parser.add_argument(
        "--allow-partial",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="recover a complete prefix after a crash (default: enabled)",
    )
    parser.add_argument(
        "--residual-tol", type=float, default=1e-3, help="absolute error per component"
    )
    parser.add_argument(
        "--validate-only", action="store_true", help="run all checks without writing JSON"
    )
    parser.add_argument(
        "--universe",
        action="store_true",
        help="also export a matching vocabulary pack using --hf-model",
    )
    parser.add_argument(
        "--max-points", type=int, default=0, help="sample limit per space (0 = all)"
    )
    args = parser.parse_args(argv)
    if args.universe and not args.hf_model:
        parser.error("--universe requires --hf-model")
    output = args.output
    if not args.validate_only and output is None:
        parser.error("--output is required unless --validate-only is set")
    try:
        spaces = load_hf_universes(args.hf_model, args.normalization) if args.universe else None
        doc, report = compile_raw_capture(
            args.directory,
            universes=spaces,
            normalization=args.normalization,
            default_projection=args.default_projection,
            hf_model=args.hf_model,
            tokenizer=args.tokenizer,
            lens_norm=args.lens_norm,
            allow_partial=args.allow_partial,
            residual_tol=args.residual_tol,
        )
        for warning in report.warnings:
            print(f"warning: {warning}", file=sys.stderr)
        if not args.validate_only:
            target = output.resolve()
            if (
                target.suffix == ".npy" and target.is_relative_to(args.directory.resolve())
            ) or target in {
                (args.directory / name).resolve()
                for name in ("steps.jsonl", "manifest.json", "tensors.bin")
            }:
                raise ValueError("output would overwrite the raw capture")
            output.parent.mkdir(parents=True, exist_ok=True)
            if spaces:
                write_universe_pack(output.with_suffix(""), spaces, args.max_points, trace_ids(doc))
            with NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=output.parent, delete=False
            ) as tmp:
                try:
                    tmp.write(doc.model_dump_json())
                    tmp.close()
                    Path(tmp.name).replace(output)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
        print(f"{report.summary()} projection={doc.default_projection}")
        return 0
    except (OSError, ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        print(f"tokenorbit-compile: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
