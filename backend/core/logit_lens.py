"""Logit Lens computation for residual stream inspection.

Projects any intermediate residual state `h` through the model's final RMSNorm and
unembedding matrix `U in R^{V x d}` to yield Top-K candidate token probabilities
and Shannon entropy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .schema import LogitLensEntry, LogitLensSnapshot, TokenRef


class LogitLens:
    """Computes intermediate vocabulary distributions from hidden residual states."""

    def __init__(
        self,
        vocab_tokens: Sequence[TokenRef],
        unembedding_matrix: np.ndarray,
        *,
        final_norm_weight: np.ndarray | None = None,
        temperature: float = 1.0,
        eps: float = 1e-6,
        top_k: int = 5,
    ) -> None:
        self.vocab_tokens: list[TokenRef] = list(vocab_tokens)
        self.unembedding: np.ndarray = np.asarray(unembedding_matrix, dtype=np.float64)
        if self.unembedding.ndim != 2:
            raise ValueError(
                f"unembedding_matrix must be 2D (V, d), got {self.unembedding.shape}"
            )
        if self.unembedding.shape[0] != len(self.vocab_tokens):
            raise ValueError(
                f"vocab_tokens length ({len(self.vocab_tokens)}) != "
                f"unembedding rows ({self.unembedding.shape[0]})"
            )
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.dim: int = int(self.unembedding.shape[1])
        self.final_norm_weight: np.ndarray | None = (
            None
            if final_norm_weight is None
            else np.asarray(final_norm_weight, dtype=np.float64)
        )
        if self.final_norm_weight is not None and self.final_norm_weight.shape != (self.dim,):
            raise ValueError(
                f"final_norm_weight must have shape ({self.dim},), "
                f"got {self.final_norm_weight.shape}"
            )
        self.temperature: float = float(temperature)
        self.eps: float = float(eps)
        self.top_k: int = int(top_k)

    def apply_final_norm(self, h: np.ndarray) -> np.ndarray:
        """Apply RMSNorm (plus optional learned gamma weight) before unembedding."""
        arr = np.asarray(h, dtype=np.float64)
        rms = float(np.sqrt(np.mean(arr * arr) + self.eps))
        normed = arr / rms
        if self.final_norm_weight is not None:
            normed = normed * self.final_norm_weight
        return normed

    def compute_logits(self, h: np.ndarray) -> np.ndarray:
        """Compute vocabulary logits `U @ RMSNorm(h) / temperature`."""
        normed = self.apply_final_norm(h)
        return (self.unembedding @ normed) / self.temperature

    def compute_probs(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(probs, logits)` using numerically stable softmax."""
        logits = self.compute_logits(h)
        shifted = logits - float(np.max(logits))
        exp_logits = np.exp(shifted)
        probs = exp_logits / float(np.sum(exp_logits))
        return probs, logits

    @staticmethod
    def shannon_entropy(probs: np.ndarray) -> float:
        """Compute Shannon entropy H(p) = -sum_i p_i ln(p_i) in nats (>= 0)."""
        p = np.asarray(probs, dtype=np.float64)
        mask = p > 0.0
        if not np.any(mask):
            return 0.0
        entropy = -float(np.sum(p[mask] * np.log(p[mask])))
        return max(0.0, entropy)

    def inspect(self, h: np.ndarray, top_k: int | None = None) -> LogitLensSnapshot:
        """Compute Top-K `{token, token_id, prob, logit}` and Shannon entropy."""
        k = min(top_k or self.top_k, len(self.vocab_tokens))
        probs, logits = self.compute_probs(h)
        order = np.argsort(-probs, kind="stable")[:k]
        entries = [
            LogitLensEntry(
                token=self.vocab_tokens[int(idx)].token,
                token_id=self.vocab_tokens[int(idx)].token_id,
                prob=float(probs[int(idx)]),
                logit=float(logits[int(idx)]),
            )
            for idx in order
        ]
        return LogitLensSnapshot(
            top_k=entries,
            entropy=self.shannon_entropy(probs),
        )

    def top_candidates(
        self,
        h: np.ndarray,
        k: int = 6,
    ) -> list[tuple[TokenRef, np.ndarray, float]]:
        """Return Top-K `(TokenRef, unembedding_vector, prob)` sorted descending."""
        k = min(k, len(self.vocab_tokens))
        probs, _ = self.compute_probs(h)
        order = np.argsort(-probs, kind="stable")[:k]
        return [
            (
                self.vocab_tokens[int(idx)],
                self.unembedding[int(idx)].copy(),
                float(probs[int(idx)]),
            )
            for idx in order
        ]
