"""Norm-direction decoupling utilities for high-dimensional residual streams.

Decouples each residual state `h` into:
  - `raw_norm`: original high-dimensional L2 norm `||h||_2`
  - `normalized`: normalized direction via `unit_sphere`, `rms_norm`, or `none`

Normalizing residual states prior to linear 3D projection prevents layer-wise norm
explosion and Massive Activations from collapsing 3D trajectories into radial lines.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .schema import NormalizationMode


@dataclass(frozen=True)
class DecoupledVector:
    """A residual vector decoupled into its original L2 norm and normalized direction."""

    raw_norm: float
    scale: float
    normalized: np.ndarray
    mode: NormalizationMode


def l2_norm(v: np.ndarray) -> float:
    """Compute float64 L2 norm of a 1D vector."""
    arr = np.asarray(v, dtype=np.float64)
    return float(np.linalg.norm(arr))


def normalization_scale(
    v: np.ndarray,
    mode: NormalizationMode = "unit_sphere",
    eps: float = 1e-8,
) -> float:
    """Return the positive scalar divisor `s(v)` such that `normalize_vector(v) = v / s(v)`.

    - `unit_sphere`: `s(v) = ||v||_2` (maps non-zero vectors onto S^{d-1})
    - `rms_norm`:    `s(v) = sqrt(mean(v^2) + eps)` (matches Transformer RMSNorm)
    - `none`:        `s(v) = 1.0`
    """
    arr = np.asarray(v, dtype=np.float64)
    if mode == "none":
        return 1.0
    if mode == "unit_sphere":
        norm = float(np.linalg.norm(arr))
        return norm if norm > eps else 1.0
    if mode == "rms_norm":
        rms = float(np.sqrt(np.mean(arr * arr) + eps))
        return rms if rms > 0.0 else 1.0
    raise ValueError(f"Unsupported normalization mode: {mode!r}")


def normalize_vector(
    v: np.ndarray,
    mode: NormalizationMode = "unit_sphere",
    eps: float = 1e-8,
) -> np.ndarray:
    """Normalize a 1D vector according to `mode`."""
    arr = np.asarray(v, dtype=np.float64)
    if mode == "none":
        return arr.copy()
    scale = normalization_scale(arr, mode=mode, eps=eps)
    if mode == "unit_sphere" and float(np.linalg.norm(arr)) <= eps:
        return np.zeros_like(arr, dtype=np.float64)
    return arr / scale


def normalize_batch(
    matrix: np.ndarray,
    mode: NormalizationMode = "unit_sphere",
    eps: float = 1e-8,
) -> np.ndarray:
    """Row-wise normalize a 2D array of shape (N, d)."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (N, d), got shape {arr.shape}")
    if mode == "none":
        return arr.copy()
    if mode == "unit_sphere":
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        safe = np.where(norms > eps, norms, 1.0)
        return np.where(norms > eps, arr / safe, 0.0)
    if mode == "rms_norm":
        rms = np.sqrt(np.mean(arr * arr, axis=1, keepdims=True) + eps)
        return arr / rms
    raise ValueError(f"Unsupported normalization mode: {mode!r}")


def decouple_vector(
    v: np.ndarray,
    mode: NormalizationMode = "unit_sphere",
    eps: float = 1e-8,
) -> DecoupledVector:
    """Decouple a 1D residual vector into `(raw_norm, scale, normalized)`."""
    arr = np.asarray(v, dtype=np.float64)
    raw = l2_norm(arr)
    scale = normalization_scale(arr, mode=mode, eps=eps)
    normed = normalize_vector(arr, mode=mode, eps=eps)
    return DecoupledVector(raw_norm=raw, scale=scale, normalized=normed, mode=mode)


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    """Compute cosine similarity in [-1, 1] between two 1D vectors."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= eps or nb <= eps:
        return 0.0
    cos = float(np.dot(va, vb) / (na * nb))
    return float(np.clip(cos, -1.0, 1.0))


def decompose_normalized_moe_deltas(
    h_after_attn: np.ndarray,
    delta_shared: np.ndarray,
    delta_routed: np.ndarray,
    mode: NormalizationMode = "unit_sphere",
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Decompose an MoE FFN step in normalized space with exact order-independent closure.

    Given `h_after_ffn = h_after_attn + delta_shared + delta_routed`, computes:
      `(delta_ffn_n, delta_shared_n, delta_routed_n, shared_ratio)`

    Guaranteed exact identities:
      1. `delta_shared_n + delta_routed_n == delta_ffn_n`
      2. `normalize(h_after_attn) + delta_ffn_n == normalize(h_after_ffn)`
      3. When `mode == "none"`, reduces identically to `(delta_ffn, delta_shared, delta_routed)`.
    """
    h1 = np.asarray(h_after_attn, dtype=np.float64)
    d_shared = np.asarray(delta_shared, dtype=np.float64)
    d_routed = np.asarray(delta_routed, dtype=np.float64)
    d_ffn = d_shared + d_routed
    h2 = h1 + d_ffn

    shared_norm = l2_norm(d_shared)
    routed_norm = l2_norm(d_routed)
    denom = shared_norm + routed_norm
    shared_ratio = float(shared_norm / denom) if denom > eps else 0.5

    if mode == "none":
        return d_ffn, d_shared, d_routed, shared_ratio

    s1 = normalization_scale(h1, mode=mode, eps=eps)
    s2 = normalization_scale(h2, mode=mode, eps=eps)

    h1_n = normalize_vector(h1, mode=mode, eps=eps)
    h2_n = normalize_vector(h2, mode=mode, eps=eps)
    delta_ffn_n = h2_n - h1_n

    # Handle degenerate zero-vector boundary cleanly
    if mode == "unit_sphere" and (l2_norm(h1) <= eps or l2_norm(h2) <= eps):
        delta_shared_n = shared_ratio * delta_ffn_n
        delta_routed_n = (1.0 - shared_ratio) * delta_ffn_n
        return delta_ffn_n, delta_shared_n, delta_routed_n, shared_ratio

    # Exact symmetric attribution of radial renormalization shift r = (1/s2 - 1/s1) * h1
    radial_shift = (1.0 / s2 - 1.0 / s1) * h1
    delta_shared_n = (d_shared / s2) + shared_ratio * radial_shift
    delta_routed_n = (d_routed / s2) + (1.0 - shared_ratio) * radial_shift
    return delta_ffn_n, delta_shared_n, delta_routed_n, shared_ratio
