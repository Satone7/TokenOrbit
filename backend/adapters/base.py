"""Abstract base class for TokenOrbit model adapters.

Adapters capture high-dimensional decode residual trajectories (`RawSequenceTrace`)
from either synthetic/mock generators or real PyTorch + HuggingFace Transformers
models and compile them into `TraceDocument` (batch or streaming).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass

from core.logit_lens import LogitLens
from core.schema import (
    ModelMetadata,
    NormalizationMode,
    ProjectionMode,
    RawSequenceTrace,
    RawTokenTrace,
    TokenRef,
    TraceDocument,
)
from core.trace_builder import build_trace_document
from core.universe import Space, Universe


@dataclass
class StreamSessionInit:
    """Initial metadata emitted before the first streamed token."""

    trace_id: str
    model: ModelMetadata
    prompt: str
    prompt_tokens: list[TokenRef]
    logit_lens: LogitLens | None = None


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
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> RawSequenceTrace:
        """Run decode and return high-dimensional residual states + deltas."""

    def stream_raw_tokens(
        self,
        prompt: str | None = None,
        *,
        num_tokens: int = 12,
        seed: int = 42,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k_logit_lens: int = 5,
        top_k_anchors: int = 6,
    ) -> tuple[StreamSessionInit, Iterator[RawTokenTrace]]:
        """Yield `RawTokenTrace` one token at a time after returning session metadata.

        Default implementation wraps `capture_raw_trace` for fast mock adapters;
        real inference adapters (e.g. `HFTransformersAdapter`) override this to yield
        each token immediately as it is decoded.
        """
        raw = self.capture_raw_trace(
            prompt=prompt,
            num_tokens=num_tokens,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
        )
        logit_lens: LogitLens | None = None
        if raw.vocab_tokens is not None and raw.unembedding_matrix is not None:
            logit_lens = LogitLens(
                vocab_tokens=raw.vocab_tokens,
                unembedding_matrix=raw.unembedding_matrix,
                final_norm_weight=raw.final_norm_weight,
                temperature=raw.logit_temperature,
                top_k=top_k_logit_lens,
            )
        init = StreamSessionInit(
            trace_id=raw.trace_id,
            model=raw.model,
            prompt=raw.prompt,
            prompt_tokens=raw.prompt_tokens,
            logit_lens=logit_lens,
        )
        return init, iter(raw.tokens)

    def generate_trace(
        self,
        prompt: str | None = None,
        *,
        num_tokens: int = 12,
        seed: int = 42,
        temperature: float = 0.0,
        top_p: float = 0.95,
        normalization: NormalizationMode = "unit_sphere",
        default_projection: ProjectionMode = "semantic_target",
        top_k_logit_lens: int = 5,
        top_k_anchors: int = 6,
        universes: dict[Space, Universe] | None = None,
    ) -> TraceDocument:
        """Capture a raw decode trace and compile it into a full 3D `TraceDocument`."""
        raw = self.capture_raw_trace(
            prompt=prompt,
            num_tokens=num_tokens,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
        )
        return build_trace_document(
            raw,
            normalization=normalization,
            default_projection=default_projection,
            top_k_logit_lens=top_k_logit_lens,
            top_k_anchors=top_k_anchors,
            universes=universes,
        )
