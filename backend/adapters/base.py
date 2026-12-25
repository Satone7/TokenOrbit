"""Abstract base class for TokenOrbit model adapters.

Adapters capture high-dimensional decode residual trajectories (`RawSequenceTrace`)
from either synthetic/mock generators or real inference backends (e.g. PyTorch +
HuggingFace Transformers in future phases) and compile them into `TraceDocument`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from core.schema import (
    ModelMetadata,
    NormalizationMode,
    ProjectionMode,
    RawSequenceTrace,
    TraceDocument,
)
from core.trace_builder import build_trace_document


class BaseModelAdapter(ABC):
    """Abstract adapter interface shared by hybrid MoE+PLE and Dense Transformer models."""

    @property
    @abstractmethod
    def metadata(self) -> ModelMetadata:
        """Return static architectural metadata for the model."""

    @abstractmethod
    def capture_raw_trace(
        self,
        prompt: str | None = None,
        *,
        num_tokens: int = 12,
        seed: int = 42,
    ) -> RawSequenceTrace:
        """Run decode and return high-dimensional residual states + deltas."""

    def generate_trace(
        self,
        prompt: str | None = None,
        *,
        num_tokens: int = 12,
        seed: int = 42,
        normalization: NormalizationMode = "unit_sphere",
        default_projection: ProjectionMode = "semantic_target",
        top_k_logit_lens: int = 5,
        top_k_anchors: int = 6,
    ) -> TraceDocument:
        """Capture a raw decode trace and compile it into a full 3D `TraceDocument`."""
        raw = self.capture_raw_trace(prompt=prompt, num_tokens=num_tokens, seed=seed)
        return build_trace_document(
            raw,
            normalization=normalization,
            default_projection=default_projection,
            top_k_logit_lens=top_k_logit_lens,
            top_k_anchors=top_k_anchors,
        )
