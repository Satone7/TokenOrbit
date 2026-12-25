"""Unit tests for Logit Lens computation and numerical stability."""

from __future__ import annotations

import math

import numpy as np
import pytest

from core.logit_lens import LogitLens
from core.schema import TokenRef


def test_logit_lens_recovers_aligned_token_and_entropy_bounds() -> None:
    rng = np.random.default_rng(42)
    vocab_size = 32
    dim = 128

    # Construct orthogonal unembeddings for clean verification
    q, _ = np.linalg.qr(rng.standard_normal((dim, vocab_size)))
    unemb = q.T  # shape (32, 128), orthonormal rows
    tokens = [TokenRef(token_id=100 + i, token=f"tok_{i}") for i in range(vocab_size)]

    lens = LogitLens(tokens, unemb, temperature=1.0, top_k=5)

    # 1. Zero state -> uniform distribution -> max entropy ln(V)
    snap_zero = lens.inspect(np.zeros(dim))
    assert len(snap_zero.top_k) == 5
    assert snap_zero.entropy == pytest.approx(math.log(vocab_size), abs=1e-5)
    for entry in snap_zero.top_k:
        assert entry.prob == pytest.approx(1.0 / vocab_size, abs=1e-6)

    # 2. State strongly aligned with token #7 -> top-1 must be tok_7 with low entropy
    target_idx = 7
    h_target = unemb[target_idx] * 25.0 + 0.1 * unemb[3]
    snap = lens.inspect(h_target)

    assert len(snap.top_k) == 5
    assert snap.top_k[0].token == "tok_7"
    assert snap.top_k[0].token_id == 107
    assert snap.top_k[0].prob > 0.99
    assert snap.entropy < 0.1
    # Top-k probabilities are strictly non-increasing
    probs = [e.prob for e in snap.top_k]
    assert probs == sorted(probs, reverse=True)


def test_logit_lens_scale_invariance_under_rmsnorm() -> None:
    rng = np.random.default_rng(7)
    dim = 64
    unemb = rng.standard_normal((16, dim))
    tokens = [TokenRef(token_id=i, token=f"t{i}") for i in range(16)]
    lens = LogitLens(tokens, unemb, temperature=2.0)

    h = rng.standard_normal(dim)
    snap_small = lens.inspect(h * 1.0)
    snap_huge = lens.inspect(h * 1e4)

    assert snap_small.top_k[0].token_id == snap_huge.top_k[0].token_id
    assert snap_small.top_k[0].prob == pytest.approx(snap_huge.top_k[0].prob, abs=1e-5)
    assert snap_small.entropy == pytest.approx(snap_huge.entropy, abs=1e-5)
