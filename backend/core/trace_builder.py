"""Trace builder pipeline: converts high-dimensional RawSequenceTrace into a
serialized TraceDocument containing Logit Lens, decoupled norms, MoE metrics,
and all 3 linear 3D projection views (`semantic_target`, `global_pca`, `layer_pca`).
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
    MoELayerMetrics,
    NormalizationMode,
    ProjectionMode,
    RawSequenceTrace,
    TokenRef,
    TokenTrace,
    TraceDocument,
)


def _round_optional(val: float | None) -> float | None:
    return None if val is None else float(val)


def build_trace_document(
    raw_trace: RawSequenceTrace,
    *,
    normalization: NormalizationMode = "unit_sphere",
    default_projection: ProjectionMode = "semantic_target",
    top_k_logit_lens: int = 5,
    top_k_anchors: int = 6,
    validate_raw_equations: bool = True,
) -> TraceDocument:
    """Build a complete, schema-validated `TraceDocument` from raw high-dim captures."""
    if not raw_trace.tokens:
        raise ValueError("RawSequenceTrace must contain at least one token")

    if validate_raw_equations:
        for tok in raw_trace.tokens:
            for layer in tok.layers:
                layer.validate_equations()

    logit_lens = LogitLens(
        vocab_tokens=raw_trace.vocab_tokens,
        unembedding_matrix=raw_trace.unembedding_matrix,
        final_norm_weight=raw_trace.final_norm_weight,
        temperature=raw_trace.logit_temperature,
        top_k=top_k_logit_lens,
    )

    # 1. Fit Global PCA across ALL normalized residual states of the generated sequence
    all_seq_states = np.concatenate([tok.all_states() for tok in raw_trace.tokens], axis=0)
    global_pca = GlobalPCAProjector.fit(
        all_seq_states,
        normalization=normalization,
        center=True,
    )

    token_traces: list[TokenTrace] = []
    for raw_tok in raw_trace.tokens:
        final_state = (
            raw_tok.layers[-1].h_out if raw_tok.layers else raw_tok.h_0
        )

        # Embedding node (h_0)
        emb_node = EmbeddingNode(
            raw_norm=l2_norm(raw_tok.h_0),
            cosine_to_final=cosine_similarity(raw_tok.h_0, final_state),
            logit_lens=logit_lens.inspect(raw_tok.h_0, top_k=top_k_logit_lens),
        )

        # Per-layer projection-invariant metrics
        layer_traces: list[LayerTrace] = []
        for layer in raw_tok.layers:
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
                    logit_lens=logit_lens.inspect(layer.h_out, top_k=top_k_logit_lens),
                    moe=moe_metrics,
                )
            )

        # Candidate anchors from final state's Logit Lens Top-K unembeddings
        candidates = logit_lens.top_candidates(final_state, k=max(2, top_k_anchors))
        top1_ref, top1_unemb, top1_prob = candidates[0]
        if len(candidates) >= 2:
            top2_ref, top2_unemb, _ = candidates[1]
        else:
            top2_ref, top2_unemb = top1_ref, top1_unemb

        anchors: list[tuple[TokenRef, np.ndarray, float, AnchorRole]] = [
            (raw_tok.input_token, raw_tok.input_embedding, 0.0, "input")
        ]
        for rank, (cand_ref, cand_vec, cand_prob) in enumerate(candidates):
            role: AnchorRole = (
                "top1" if rank == 0 else ("top2" if rank == 1 else "candidate")
            )
            anchors.append((cand_ref, cand_vec, cand_prob, role))

        # 2. Fit per-token Semantic Target projector (Gram-Schmidt on [input, top1, top2])
        semantic_proj = SemanticTargetProjector.fit(
            input_emb=raw_tok.input_embedding,
            top1_unemb=top1_unemb,
            top2_unemb=top2_unemb,
            normalization=normalization,
            input_label=raw_tok.input_token.token,
            top1_label=top1_ref.token,
            top2_label=top2_ref.token,
        )

        # 3. Fit per-token Layer PCA projector on all states of the current token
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

        token_traces.append(
            TokenTrace(
                step_index=raw_tok.step_index,
                input_token=raw_tok.input_token,
                output_token=raw_tok.output_token,
                output_prob=output_prob,
                embedding=emb_node,
                layers=layer_traces,
                projections=projections,
            )
        )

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
