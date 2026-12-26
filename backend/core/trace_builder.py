"""Trace builder pipeline: converts high-dimensional RawSequenceTrace (or streamed
RawTokenTrace instances) into schema-validated TraceDocument / TokenTrace objects.

Supports two Logit Lens execution paths transparently:
  1. Precomputed PyTorch fast path (used by HFTransformersAdapter on 152k+ vocab models):
     consumes `raw_tok.embedding_logit_lens`, `raw_tok.layer_logit_lens`, and
     `raw_tok.top_candidates` directly without copying the full `(V, d)` unembedding matrix.
  2. NumPy LogitLens path (used by MockQwen4Adapter / MockDenseAdapter):
     computes Logit Lens from `raw_trace.unembedding_matrix` and `raw_trace.vocab_tokens`.
  3. L0 raw captures use empty precomputed snapshots and an orthogonal geometric basis.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

from .logit_lens import LogitLens
from .normalization import cosine_similarity, l2_norm
from .projector import (
    GlobalPCAProjector,
    LayerPCAProjector,
    SemanticTargetProjector,
)
from .schema import (
    AnchorRole,
    EmbeddingNode,
    LayerTrace,
    ModelMetadata,
    MoELayerMetrics,
    NormalizationMode,
    ProjectionMode,
    RawSequenceTrace,
    RawTokenTrace,
    TokenRef,
    TokenTrace,
    TraceDocument,
)
from .universe import Space, Universe, project_universes


def _round_optional(val: float | None) -> float | None:
    return None if val is None else float(val)


def build_token_trace(
    raw_tok: RawTokenTrace,
    *,
    global_pca: GlobalPCAProjector,
    logit_lens: LogitLens | None = None,
    normalization: NormalizationMode = "unit_sphere",
    top_k_logit_lens: int = 5,
    top_k_anchors: int = 6,
    validate_raw_equations: bool = True,
    equation_atol: float = 1e-4,
    universes: dict[Space, Universe] | None = None,
) -> TokenTrace:
    """Compile a single `RawTokenTrace` into a 3D `TokenTrace` across all 3 projections."""
    if validate_raw_equations:
        for layer in raw_tok.layers:
            layer.validate_equations(atol=equation_atol)

    use_precomputed = (
        raw_tok.embedding_logit_lens is not None
        and raw_tok.layer_logit_lens is not None
        and raw_tok.top_candidates is not None
    )
    if not use_precomputed and logit_lens is None:
        raise ValueError(
            "Either precomputed Logit Lens fields on RawTokenTrace or a NumPy LogitLens "
            "instance must be provided."
        )
    if use_precomputed and len(raw_tok.layer_logit_lens or []) != len(raw_tok.layers):
        raise ValueError(
            f"Precomputed layer_logit_lens length ({len(raw_tok.layer_logit_lens or [])}) "
            f"!= num layers ({len(raw_tok.layers)})"
        )

    final_state = raw_tok.layers[-1].h_out if raw_tok.layers else raw_tok.h_0

    # Embedding node (h_0)
    emb_snapshot = (
        raw_tok.embedding_logit_lens
        if use_precomputed and raw_tok.embedding_logit_lens is not None
        else logit_lens.inspect(raw_tok.h_0, top_k=top_k_logit_lens)  # type: ignore[union-attr]
    )
    emb_node = EmbeddingNode(
        raw_norm=l2_norm(raw_tok.h_0),
        cosine_to_final=cosine_similarity(raw_tok.h_0, final_state),
        logit_lens=emb_snapshot,
    )

    # Per-layer projection-invariant metrics
    layer_traces: list[LayerTrace] = []
    for idx, layer in enumerate(raw_tok.layers):
        moe_metrics: MoELayerMetrics | None = None
        if layer.moe is not None:
            s_norm = l2_norm(layer.moe.delta_shared)
            r_norm = l2_norm(layer.moe.delta_routed)
            denom = s_norm + r_norm
            s_ratio = float(s_norm / denom) if denom > 1e-12 else 0.5
            moe_metrics = MoELayerMetrics(
                top_experts=layer.moe.top_experts,
                shared_ratio=s_ratio,
                shared_norm=s_norm,
                routed_norm=r_norm,
            )

        layer_snapshot = (
            raw_tok.layer_logit_lens[idx]  # type: ignore[index]
            if use_precomputed
            else logit_lens.inspect(layer.h_out, top_k=top_k_logit_lens)  # type: ignore[union-attr]
        )

        layer_traces.append(
            LayerTrace(
                layer_idx=layer.layer_idx,
                attn_type=layer.attn_type,
                raw_norm=l2_norm(layer.h_out),
                h_pre_norm=l2_norm(layer.h_pre),
                h_after_attn_norm=l2_norm(layer.h_after_attn),
                h_after_ffn_norm=l2_norm(layer.h_after_ffn),
                delta_attn_norm=l2_norm(layer.delta_attn),
                delta_ffn_norm=l2_norm(layer.delta_ffn),
                delta_ple_norm=_round_optional(
                    l2_norm(layer.delta_ple) if layer.delta_ple is not None else None
                ),
                has_ple=layer.delta_ple is not None,
                cosine_to_final=cosine_similarity(layer.h_out, final_state),
                logit_lens=layer_snapshot,
                moe=moe_metrics,
            )
        )

    # Candidate anchors from final state's Top-K unembeddings
    if use_precomputed and raw_tok.top_candidates is not None:
        candidates = raw_tok.top_candidates[: max(2, top_k_anchors)]
    else:
        candidates = logit_lens.top_candidates(  # type: ignore[union-attr]
            final_state, k=max(2, top_k_anchors)
        )

    anchors: list[tuple[TokenRef, np.ndarray, float, AnchorRole]] = []
    if candidates:
        top1_ref, top1_unemb, top1_prob = candidates[0]
        top2_ref, top2_unemb, _ = candidates[min(1, len(candidates) - 1)]
        anchors.append((raw_tok.input_token, raw_tok.input_embedding, 0.0, "input"))
        for rank, (cand_ref, cand_vec, cand_prob) in enumerate(candidates):
            role: AnchorRole = (
                "top1" if rank == 0 else ("top2" if rank == 1 else "candidate")
            )
            anchors.append((cand_ref, cand_vec, cand_prob, role))
        semantic_proj = SemanticTargetProjector.fit(
            input_emb=raw_tok.input_embedding,
            top1_unemb=top1_unemb,
            top2_unemb=top2_unemb,
            normalization=normalization,
            input_label=raw_tok.input_token.token,
            top1_label=top1_ref.token,
            top2_label=top2_ref.token,
        )
    elif use_precomputed and not emb_snapshot.top_k and raw_tok.layers:
        # L0 carries no vocabulary evidence. Use the same orthogonalization on
        # geometric landmarks and never fabricate a prediction or anchor.
        top1_prob = 0.0
        midpoint = (
            raw_tok.layers[(len(raw_tok.layers) - 1) // 2].h_out
            if len(raw_tok.layers) > 1 else raw_tok.layers[0].h_after_attn
        )
        semantic_proj = SemanticTargetProjector.fit(
            raw_tok.h_0, final_state, midpoint, normalization=normalization,
        )
        semantic_proj.axis_labels = ("Start (h0)", "Final (hL) ⊥", "Midpoint ⊥")
    else:
        raise ValueError("Logit Lens returned empty candidate list for final state")

    # Per-token Layer PCA projector on all states of the current token
    layer_pca = LayerPCAProjector.fit(
        raw_tok.all_states(),
        normalization=normalization,
        center=True,
    )

    projections = {
        "semantic_target": semantic_proj.project_token_trajectory(raw_tok, anchors),
        "global_pca": global_pca.project_token_trajectory(raw_tok, anchors),
        "layer_pca": layer_pca.project_token_trajectory(raw_tok, anchors),
    }

    output_prob = (
        float(raw_tok.output_prob)
        if raw_tok.output_prob is not None
        else float(top1_prob)
    )

    return TokenTrace(
        step_index=raw_tok.step_index,
        input_token=raw_tok.input_token,
        output_token=raw_tok.output_token,
        output_prob=output_prob,
        embedding=emb_node,
        layers=layer_traces,
        projections=projections,
        universe_projections=project_universes(raw_tok, universes),
    )


def build_trace_document(
    raw_trace: RawSequenceTrace,
    *,
    normalization: NormalizationMode = "unit_sphere",
    default_projection: ProjectionMode = "semantic_target",
    top_k_logit_lens: int = 5,
    top_k_anchors: int = 6,
    validate_raw_equations: bool = True,
    equation_atol: float = 1e-4,
    universes: dict[Space, Universe] | None = None,
) -> TraceDocument:
    """Build a complete, schema-validated `TraceDocument` from raw high-dim captures."""
    if not raw_trace.tokens:
        raise ValueError("RawSequenceTrace must contain at least one token")

    logit_lens: LogitLens | None = None
    if (
        raw_trace.vocab_tokens is not None
        and raw_trace.unembedding_matrix is not None
    ):
        logit_lens = LogitLens(
            vocab_tokens=raw_trace.vocab_tokens,
            unembedding_matrix=raw_trace.unembedding_matrix,
            final_norm_weight=raw_trace.final_norm_weight,
            temperature=raw_trace.logit_temperature,
            top_k=top_k_logit_lens,
        )

    # Fit Global PCA across ALL normalized residual states of the generated sequence
    all_seq_states = np.concatenate(
        [tok.all_states() for tok in raw_trace.tokens], axis=0
    )
    global_pca = GlobalPCAProjector.fit(
        all_seq_states,
        normalization=normalization,
        center=True,
    )

    token_traces = [
        build_token_trace(
            raw_tok,
            global_pca=global_pca,
            logit_lens=logit_lens,
            normalization=normalization,
            top_k_logit_lens=top_k_logit_lens,
            top_k_anchors=top_k_anchors,
            validate_raw_equations=validate_raw_equations,
            equation_atol=equation_atol,
            universes=universes,
        )
        for raw_tok in raw_trace.tokens
    ]

    created_at = raw_trace.created_at or datetime.now(timezone.utc).isoformat()
    return TraceDocument(
        trace_id=raw_trace.trace_id,
        created_at=created_at,
        model=raw_trace.model,
        prompt=raw_trace.prompt,
        prompt_tokens=raw_trace.prompt_tokens,
        generated_text=raw_trace.generated_text,
        normalization=normalization,
        default_projection=default_projection,
        available_projections=["semantic_target", "global_pca", "layer_pca"],
        global_projections={"global_pca": global_pca.metadata()},
        tokens=token_traces,
    )


class StreamingTraceAssembler:
    """Incrementally compiles streamed `RawTokenTrace` objects for live WebSocket push.

    - Each `push(raw_tok)` returns a `TokenTrace` immediately with exact `semantic_target`,
      exact `layer_pca`, and an up-to-date running `global_pca` fitted on all states so far.
    - `finalize()` returns the canonical `TraceDocument` with a single fixed `global_pca`
      fitted across the entire completed sequence.
    """

    def __init__(
        self,
        *,
        trace_id: str,
        model: ModelMetadata,
        prompt: str,
        prompt_tokens: list[TokenRef],
        normalization: NormalizationMode = "unit_sphere",
        default_projection: ProjectionMode = "semantic_target",
        logit_lens: LogitLens | None = None,
        top_k_logit_lens: int = 5,
        top_k_anchors: int = 6,
        universes: dict[Space, Universe] | None = None,
    ) -> None:
        self.trace_id = trace_id
        self.model = model
        self.prompt = prompt
        self.prompt_tokens = prompt_tokens
        self.normalization = normalization
        self.default_projection = default_projection
        self.logit_lens = logit_lens
        self.top_k_logit_lens = top_k_logit_lens
        self.top_k_anchors = top_k_anchors
        self.universes = universes
        self._raw_tokens: list[RawTokenTrace] = []
        self._state_chunks: list[np.ndarray] = []

    def push(self, raw_tok: RawTokenTrace) -> TokenTrace:
        """Register one newly decoded token and return its live projected `TokenTrace`."""
        self._raw_tokens.append(raw_tok)
        self._state_chunks.append(raw_tok.all_states())
        running_states = np.concatenate(self._state_chunks, axis=0)
        running_global_pca = GlobalPCAProjector.fit(
            running_states,
            normalization=self.normalization,
            center=True,
        )
        return build_token_trace(
            raw_tok,
            global_pca=running_global_pca,
            logit_lens=self.logit_lens,
            normalization=self.normalization,
            top_k_logit_lens=self.top_k_logit_lens,
            top_k_anchors=self.top_k_anchors,
            universes=self.universes,
        )

    def finalize(self) -> TraceDocument:
        """Build final `TraceDocument` with unified global PCA across all generated tokens."""
        generated_text = "".join(t.output_token.token for t in self._raw_tokens)
        raw_seq = RawSequenceTrace(
            trace_id=self.trace_id,
            model=self.model,
            prompt=self.prompt,
            prompt_tokens=self.prompt_tokens,
            generated_text=generated_text,
            tokens=self._raw_tokens,
            vocab_tokens=self.logit_lens.vocab_tokens if self.logit_lens else None,
            unembedding_matrix=self.logit_lens.unembedding if self.logit_lens else None,
            final_norm_weight=self.logit_lens.final_norm_weight if self.logit_lens else None,
            logit_temperature=self.logit_lens.temperature if self.logit_lens else 1.0,
        )
        return build_trace_document(
            raw_seq,
            normalization=self.normalization,
            default_projection=self.default_projection,
            top_k_logit_lens=self.top_k_logit_lens,
            top_k_anchors=self.top_k_anchors,
            universes=self.universes,
        )
