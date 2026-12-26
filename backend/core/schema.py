"""Pydantic v2 Trace JSON schema (v1.0.0) and high-dimensional raw capture structures.

Mirrors `shared/schema/trace.ts` 1:1.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

TRACE_SCHEMA_VERSION = "1.0.0"

Vec3 = tuple[float, float, float]
AttentionType = Literal["deltanet", "qsa", "standard"]
ProjectionMode = Literal["semantic_target", "global_pca", "layer_pca"]
NormalizationMode = Literal["unit_sphere", "rms_norm", "none"]
AnchorRole = Literal["input", "top1", "top2", "candidate"]


# ---------------------------------------------------------------------------
# Serialized Trace JSON Schema (Pydantic v2)
# ---------------------------------------------------------------------------


class MoEConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    num_routed_experts: int = Field(..., ge=1)
    num_experts_per_tok: int = Field(..., ge=1)
    num_shared_experts: int = Field(..., ge=0)


class ModelMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    family: str
    is_mock: bool = True
    hidden_size: int = Field(..., ge=3)
    num_layers: int = Field(..., ge=1)
    vocab_size: int = Field(..., ge=1)
    attention_pattern: list[AttentionType]
    is_moe: bool = False
    moe_config: MoEConfig | None = None
    has_ple: bool = False
    ple_layers: list[int] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_layer_consistency(self) -> ModelMetadata:
        if len(self.attention_pattern) != self.num_layers:
            raise ValueError(
                f"attention_pattern length ({len(self.attention_pattern)}) "
                f"must equal num_layers ({self.num_layers})"
            )
        if self.is_moe and self.moe_config is None:
            raise ValueError("moe_config is required when is_moe=True")
        if any(idx < 0 or idx >= self.num_layers for idx in self.ple_layers):
            raise ValueError("ple_layers indices must lie in [0, num_layers - 1]")
        return self


class TokenRef(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token_id: int = Field(..., ge=0)
    token: str


class LogitLensEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str
    token_id: int = Field(..., ge=0)
    prob: float = Field(..., ge=0.0, le=1.0)
    logit: float | None = None


class LogitLensSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    top_k: list[LogitLensEntry]
    entropy: float = Field(..., ge=0.0)


class ExpertWeight(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int = Field(..., ge=0)
    weight: float = Field(..., ge=0.0, le=1.0)


class MoELayerMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    top_experts: list[ExpertWeight]
    shared_ratio: float = Field(..., ge=0.0, le=1.0)
    shared_norm: float = Field(..., ge=0.0)
    routed_norm: float = Field(..., ge=0.0)


class MoELayerProjection3D(BaseModel):
    model_config = ConfigDict(extra="forbid")

    shared_delta_3d: Vec3
    routed_delta_3d: Vec3


class LayerProjection3D(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layer_idx: int = Field(..., ge=0)
    h_pre_3d: Vec3
    delta_attn_3d: Vec3
    h_after_attn_3d: Vec3
    delta_ffn_3d: Vec3
    h_after_ffn_3d: Vec3
    delta_ple_3d: Vec3 | None = None
    h_out_3d: Vec3
    moe: MoELayerProjection3D | None = None


class CandidateAnchor(BaseModel):
    model_config = ConfigDict(extra="forbid")

    token: str
    token_id: int = Field(..., ge=0)
    prob: float = Field(..., ge=0.0, le=1.0)
    role: AnchorRole
    position_3d: Vec3
    raw_norm: float = Field(..., ge=0.0)


class ProjectionMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: ProjectionMode
    normalization: NormalizationMode
    axis_labels: tuple[str, str, str]
    explained_variance_ratio: tuple[float, float, float] | None = None
    orthonormality_error: float = Field(..., ge=0.0)


class TokenProjectionView(BaseModel):
    model_config = ConfigDict(extra="forbid")

    metadata: ProjectionMetadata
    h0_3d: Vec3
    final_3d: Vec3
    anchors: list[CandidateAnchor]
    layers: list[LayerProjection3D]


class UniverseProjectionView(TokenProjectionView):
    """Vocabulary PCA, separate from the three legacy trajectory projectors."""

    basis_id: str = Field(min_length=1)


class EmbeddingNode(BaseModel):
    model_config = ConfigDict(extra="forbid")

    raw_norm: float = Field(..., ge=0.0)
    cosine_to_final: float = Field(..., ge=-1.0001, le=1.0001)
    logit_lens: LogitLensSnapshot


class LayerTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    layer_idx: int = Field(..., ge=0)
    attn_type: AttentionType
    raw_norm: float = Field(..., ge=0.0)
    h_pre_norm: float = Field(..., ge=0.0)
    h_after_attn_norm: float = Field(..., ge=0.0)
    h_after_ffn_norm: float = Field(..., ge=0.0)
    delta_attn_norm: float = Field(..., ge=0.0)
    delta_ffn_norm: float = Field(..., ge=0.0)
    delta_ple_norm: float | None = Field(default=None, ge=0.0)
    has_ple: bool = False
    cosine_to_final: float = Field(..., ge=-1.0001, le=1.0001)
    logit_lens: LogitLensSnapshot
    moe: MoELayerMetrics | None = None


class TokenTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_index: int = Field(..., ge=0)
    input_token: TokenRef
    output_token: TokenRef
    output_prob: float = Field(..., ge=0.0, le=1.0)
    embedding: EmbeddingNode
    layers: list[LayerTrace]
    projections: dict[ProjectionMode, TokenProjectionView]
    universe_projections: dict[Literal["output", "input"], UniverseProjectionView] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class TraceDocument(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0.0"] = TRACE_SCHEMA_VERSION
    trace_id: str
    created_at: str
    model: ModelMetadata
    prompt: str
    prompt_tokens: list[TokenRef]
    generated_text: str
    normalization: NormalizationMode
    default_projection: ProjectionMode = "semantic_target"
    available_projections: list[ProjectionMode] = Field(
        default_factory=lambda: ["semantic_target", "global_pca", "layer_pca"]
    )
    global_projections: dict[ProjectionMode, ProjectionMetadata] = Field(
        default_factory=dict
    )
    tokens: list[TokenTrace]


# ---------------------------------------------------------------------------
# High-Dimensional Raw Capture Dataclasses (Internal to Backend)
# ---------------------------------------------------------------------------


@dataclass
class RawMoELayerUpdate:
    """High-dimensional MoE FFN decomposition: delta_ffn = delta_shared + delta_routed."""

    top_experts: list[ExpertWeight]
    delta_shared: np.ndarray  # shape: (d,)
    delta_routed: np.ndarray  # shape: (d,)


@dataclass
class RawLayerTrace:
    """Single layer high-dimensional residual states and additive updates."""

    layer_idx: int
    attn_type: AttentionType
    h_pre: np.ndarray  # shape: (d,)
    delta_attn: np.ndarray  # shape: (d,)
    h_after_attn: np.ndarray  # shape: (d,)
    delta_ffn: np.ndarray  # shape: (d,)
    h_after_ffn: np.ndarray  # shape: (d,)
    h_out: np.ndarray  # shape: (d,)
    delta_ple: np.ndarray | None = None  # shape: (d,) when PLE is active
    moe: RawMoELayerUpdate | None = None

    def validate_equations(self, atol: float = 1e-6) -> None:
        """Verify exact additive residual equations in high-dimensional space."""
        if not np.allclose(self.h_pre + self.delta_attn, self.h_after_attn, atol=atol):
            raise ValueError(
                f"Layer {self.layer_idx}: h_pre + delta_attn != h_after_attn"
            )
        if not np.allclose(
            self.h_after_attn + self.delta_ffn, self.h_after_ffn, atol=atol
        ):
            raise ValueError(
                f"Layer {self.layer_idx}: h_after_attn + delta_ffn != h_after_ffn"
            )
        if self.delta_ple is not None:
            if not np.allclose(
                self.h_after_ffn + self.delta_ple, self.h_out, atol=atol
            ):
                raise ValueError(
                    f"Layer {self.layer_idx}: h_after_ffn + delta_ple != h_out"
                )
        else:
            if not np.allclose(self.h_after_ffn, self.h_out, atol=atol):
                raise ValueError(
                    f"Layer {self.layer_idx}: h_after_ffn != h_out without PLE"
                )
        if self.moe is not None:
            if not np.allclose(
                self.moe.delta_shared + self.moe.delta_routed,
                self.delta_ffn,
                atol=atol,
            ):
                raise ValueError(
                    f"Layer {self.layer_idx}: delta_shared + delta_routed != delta_ffn"
                )


@dataclass
class RawTokenTrace:
    """High-dimensional residual trajectory for a single decoded token.

    For real large-vocabulary models (e.g. 152k vocab Qwen), adapters may precompute
    `embedding_logit_lens`, `layer_logit_lens`, and `top_candidates` directly in PyTorch
    via a single batched `(L+1, d) @ lm_head.T` matmul to avoid materializing the full
    `(V, d)` unembedding matrix in float64 NumPy.
    """

    step_index: int
    input_token: TokenRef
    output_token: TokenRef
    h_0: np.ndarray  # shape: (d,)
    input_embedding: np.ndarray  # shape: (d,)
    layers: list[RawLayerTrace]
    output_prob: float | None = None
    embedding_logit_lens: LogitLensSnapshot | None = None
    layer_logit_lens: list[LogitLensSnapshot] | None = None
    top_candidates: list[tuple[TokenRef, np.ndarray, float]] | None = None

    def all_states(self) -> np.ndarray:
        """Collect all residual states (h_0 and per-layer sub-states) as (N, d)."""
        states: list[np.ndarray] = [np.asarray(self.h_0, dtype=np.float64)]
        for layer in self.layers:
            states.append(np.asarray(layer.h_after_attn, dtype=np.float64))
            states.append(np.asarray(layer.h_after_ffn, dtype=np.float64))
            if layer.delta_ple is not None:
                states.append(np.asarray(layer.h_out, dtype=np.float64))
        return np.stack(states, axis=0)


@dataclass
class RawSequenceTrace:
    """Complete high-dimensional decode capture across a generated sequence."""

    trace_id: str
    model: ModelMetadata
    prompt: str
    prompt_tokens: list[TokenRef]
    generated_text: str
    tokens: list[RawTokenTrace]
    vocab_tokens: list[TokenRef] | None = None
    unembedding_matrix: np.ndarray | None = None  # shape: (V, d); optional when precomputed
    final_norm_weight: np.ndarray | None = None  # shape: (d,)
    logit_temperature: float = 1.0
    created_at: str | None = field(default=None)
