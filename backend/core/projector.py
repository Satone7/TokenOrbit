"""Switchable linear 3D projectors for LLM residual stream trajectories.

STRICT LINEARITY POLICY:
  UMAP / t-SNE are strictly forbidden in vector-arrow mode. Every projector defines an
  orthonormal linear basis P in R^{3 x d} (P P^T = I_3) satisfying:
      P(h + delta) == P(h) + P(delta)

Supported projectors:
  1. `semantic_target` (default): Double Modified Gram-Schmidt on
     `[input_emb, top1_unemb, top2_unemb]` with Top-K unembedding anchors.
  2. `global_pca`: Fixed 3D PCA basis fitted on all normalized residual states across
     the entire generated sequence.
  3. `layer_pca`: Local 3D PCA basis fitted on all normalized residual states across
     layers of the current token.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .normalization import (
    decompose_normalized_moe_deltas,
    l2_norm,
    normalize_batch,
    normalize_vector,
)
from .schema import (
    AnchorRole,
    CandidateAnchor,
    LayerProjection3D,
    MoELayerProjection3D,
    NormalizationMode,
    ProjectionMetadata,
    ProjectionMode,
    RawTokenTrace,
    TokenProjectionView,
    TokenRef,
    Vec3,
)


def _to_vec3(arr: np.ndarray) -> Vec3:
    return (float(arr[0]), float(arr[1]), float(arr[2]))


def orthonormality_error(basis: np.ndarray) -> float:
    """Return max |P P^T - I_3| for a (3, d) linear basis matrix."""
    p = np.asarray(basis, dtype=np.float64)
    if p.ndim != 2 or p.shape[0] != 3:
        raise ValueError(f"Expected basis shape (3, d), got {p.shape}")
    gram = p @ p.T
    return float(np.max(np.abs(gram - np.eye(3, dtype=np.float64))))


def gram_schmidt_orthonormalize(
    vectors: Sequence[np.ndarray],
    dim: int | None = None,
    tol: float = 1e-10,
) -> np.ndarray:
    """Build a (3, d) orthonormal basis via Double Modified Gram-Schmidt.

    If fewer than 3 linearly independent vectors are supplied (e.g. collinear seeds or
    zero vectors), the basis is deterministically completed using canonical axes e_k.
    """
    if dim is None:
        if not vectors:
            raise ValueError("dim must be provided when vectors is empty")
        dim = int(np.asarray(vectors[0]).shape[0])
    if dim < 3:
        raise ValueError(f"Hidden dimension must be >= 3 for 3D projection, got {dim}")

    basis_rows: list[np.ndarray] = []

    def _try_add(candidate: np.ndarray) -> bool:
        v = np.asarray(candidate, dtype=np.float64).copy()
        if v.shape != (dim,):
            raise ValueError(f"Expected vector of shape ({dim},), got {v.shape}")
        # Double Modified Gram-Schmidt (twice-is-enough for ~1e-15 orthogonality)
        for _ in range(2):
            for u in basis_rows:
                v = v - float(np.dot(v, u)) * u
        norm = float(np.linalg.norm(v))
        if norm > tol:
            basis_rows.append(v / norm)
            return True
        return False

    for vec in vectors:
        if len(basis_rows) == 3:
            break
        _try_add(vec)

    # Deterministic completion if input span has rank < 3
    if len(basis_rows) < 3:
        for axis_idx in range(dim):
            e_k = np.zeros(dim, dtype=np.float64)
            e_k[axis_idx] = 1.0
            _try_add(e_k)
            if len(basis_rows) == 3:
                break

    basis = np.stack(basis_rows, axis=0)
    assert basis.shape == (3, dim)
    return basis


def _canonicalize_pca_signs(components: np.ndarray) -> np.ndarray:
    """Apply deterministic sign convention: largest-magnitude entry per row is positive."""
    out = components.copy()
    for i in range(out.shape[0]):
        idx = int(np.argmax(np.abs(out[i])))
        if out[i, idx] < 0.0:
            out[i] *= -1.0
    return out


def _fit_normalized_pca_basis(
    states: np.ndarray,
    normalization: NormalizationMode,
    center: bool = True,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Fit a deterministic 3D orthonormal PCA basis on normalized residual states."""
    arr = np.asarray(states, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D states array (N, d), got shape {arr.shape}")
    n_samples, dim = arr.shape
    if n_samples < 1:
        raise ValueError("Cannot fit PCA on an empty state array")
    if dim < 3:
        raise ValueError(f"Hidden dimension must be >= 3, got {dim}")

    normed = normalize_batch(arr, mode=normalization)
    mean = np.mean(normed, axis=0)
    centered = normed - mean

    # Thin SVD: centered = U @ diag(S) @ Vt
    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    variances = singular_values**2
    total_variance = float(np.sum(variances))

    k = min(3, vt.shape[0])
    seed_components = [vt[i] for i in range(k) if singular_values[i] > 1e-12]
    basis = gram_schmidt_orthonormalize(seed_components, dim=dim)
    basis = _canonicalize_pca_signs(basis)

    if total_variance > 1e-15:
        ratios = [
            float(variances[i] / total_variance) if i < len(variances) else 0.0
            for i in range(3)
        ]
    else:
        ratios = [0.0, 0.0, 0.0]

    origin = mean if center else np.zeros(dim, dtype=np.float64)
    return basis, origin, (ratios[0], ratios[1], ratios[2])


class LinearProjector:
    """Base orthonormal linear 3D projector P in R^{3 x d} with optional origin mu.

    - `project(v)` computes strict linear `P v`, satisfying `P(h + delta) == P(h) + P(delta)`.
    - `project_point(h)` computes `P (h - origin)` and `project_delta(delta)` computes `P delta`,
      preserving exact arrow closure `project_point(h + delta) == project_point(h) + project_delta(delta)`.
    """

    def __init__(
        self,
        *,
        mode: ProjectionMode,
        basis: np.ndarray,
        normalization: NormalizationMode = "unit_sphere",
        origin: np.ndarray | None = None,
        axis_labels: tuple[str, str, str] = ("Axis 1", "Axis 2", "Axis 3"),
        explained_variance_ratio: tuple[float, float, float] | None = None,
    ) -> None:
        p = np.asarray(basis, dtype=np.float64)
        if p.ndim != 2 or p.shape[0] != 3:
            raise ValueError(f"basis must have shape (3, d), got {p.shape}")
        self.mode: ProjectionMode = mode
        self.basis: np.ndarray = p
        self.dim: int = int(p.shape[1])
        self.normalization: NormalizationMode = normalization
        self.origin: np.ndarray = (
            np.zeros(self.dim, dtype=np.float64)
            if origin is None
            else np.asarray(origin, dtype=np.float64)
        )
        if self.origin.shape != (self.dim,):
            raise ValueError(
                f"origin must have shape ({self.dim},), got {self.origin.shape}"
            )
        self.axis_labels: tuple[str, str, str] = axis_labels
        self.explained_variance_ratio = explained_variance_ratio

    @property
    def orthonormality_err(self) -> float:
        return orthonormality_error(self.basis)

    def project(self, vectors: np.ndarray) -> np.ndarray:
        """Apply strict linear map P(v) = v @ P^T to a 1D (d,) or 2D (N, d) array."""
        arr = np.asarray(vectors, dtype=np.float64)
        if arr.ndim == 1:
            if arr.shape[0] != self.dim:
                raise ValueError(f"Expected vector of dim {self.dim}, got {arr.shape[0]}")
            return self.basis @ arr
        if arr.ndim == 2:
            if arr.shape[1] != self.dim:
                raise ValueError(f"Expected vectors of dim {self.dim}, got {arr.shape[1]}")
            return arr @ self.basis.T
        raise ValueError(f"Expected 1D or 2D array, got ndim={arr.ndim}")

    def project_point(self, state: np.ndarray) -> np.ndarray:
        """Project a state point in normalized/raw space: P(h - origin)."""
        arr = np.asarray(state, dtype=np.float64)
        return self.project(arr - self.origin)

    def project_delta(self, delta: np.ndarray) -> np.ndarray:
        """Project a displacement vector strictly linearly: P(delta)."""
        return self.project(delta)

    def project_raw_state(self, raw_state: np.ndarray) -> np.ndarray:
        """Normalize a raw residual state according to `self.normalization`, then project."""
        normed = normalize_vector(raw_state, mode=self.normalization)
        return self.project_point(normed)

    def project_anchor(
        self,
        *,
        token_ref: TokenRef,
        vector: np.ndarray,
        prob: float,
        role: AnchorRole,
    ) -> CandidateAnchor:
        """Project an embedding or unembedding anchor using the projector's normalization."""
        pos = self.project_raw_state(vector)
        return CandidateAnchor(
            token=token_ref.token,
            token_id=token_ref.token_id,
            prob=float(prob),
            role=role,
            position_3d=_to_vec3(pos),
            raw_norm=l2_norm(vector),
        )

    def metadata(self) -> ProjectionMetadata:
        return ProjectionMetadata(
            mode=self.mode,
            normalization=self.normalization,
            axis_labels=self.axis_labels,
            explained_variance_ratio=self.explained_variance_ratio,
            orthonormality_error=self.orthonormality_err,
        )

    def project_token_trajectory(
        self,
        raw_token: RawTokenTrace,
        anchors: Sequence[tuple[TokenRef, np.ndarray, float, AnchorRole]],
    ) -> TokenProjectionView:
        """Project a full single-token decode trajectory and anchors into 3D space.

        Guarantees exact vector-arrow closure in 3D space across every sub-layer update:
          h_pre_3d + delta_attn_3d == h_after_attn_3d
          h_after_attn_3d + delta_ffn_3d == h_after_ffn_3d
          h_after_ffn_3d + delta_ple_3d == h_out_3d  (when PLE present)
          shared_delta_3d + routed_delta_3d == delta_ffn_3d  (when MoE present)
        """
        mode = self.normalization
        h0_n = normalize_vector(raw_token.h_0, mode=mode)
        h0_3d = _to_vec3(self.project_point(h0_n))

        projected_layers: list[LayerProjection3D] = []
        for layer in raw_token.layers:
            h_pre_n = normalize_vector(layer.h_pre, mode=mode)
            h_attn_n = normalize_vector(layer.h_after_attn, mode=mode)
            h_ffn_n = normalize_vector(layer.h_after_ffn, mode=mode)
            h_out_n = (
                normalize_vector(layer.h_out, mode=mode)
                if layer.delta_ple is not None
                else h_ffn_n
            )

            delta_attn_n = (
                np.asarray(layer.delta_attn, dtype=np.float64)
                if mode == "none"
                else (h_attn_n - h_pre_n)
            )
            delta_ffn_n = (
                np.asarray(layer.delta_ffn, dtype=np.float64)
                if mode == "none"
                else (h_ffn_n - h_attn_n)
            )

            h_pre_3d_arr = self.project_point(h_pre_n)
            delta_attn_3d_arr = self.project_delta(delta_attn_n)
            h_after_attn_3d_arr = self.project_point(h_attn_n)

            moe_proj: MoELayerProjection3D | None = None
            if layer.moe is not None:
                delta_ffn_dec, d_shared_n, d_routed_n, _ = decompose_normalized_moe_deltas(
                    h_after_attn=layer.h_after_attn,
                    delta_shared=layer.moe.delta_shared,
                    delta_routed=layer.moe.delta_routed,
                    mode=mode,
                )
                delta_ffn_3d_arr = self.project_delta(delta_ffn_dec)
                moe_proj = MoELayerProjection3D(
                    shared_delta_3d=_to_vec3(self.project_delta(d_shared_n)),
                    routed_delta_3d=_to_vec3(self.project_delta(d_routed_n)),
                )
            else:
                delta_ffn_3d_arr = self.project_delta(delta_ffn_n)

            h_after_ffn_3d_arr = self.project_point(h_ffn_n)

            if layer.delta_ple is not None:
                delta_ple_n = (
                    np.asarray(layer.delta_ple, dtype=np.float64)
                    if mode == "none"
                    else (h_out_n - h_ffn_n)
                )
                delta_ple_3d: Vec3 | None = _to_vec3(self.project_delta(delta_ple_n))
                h_out_3d_arr = self.project_point(h_out_n)
            else:
                delta_ple_3d = None
                h_out_3d_arr = h_after_ffn_3d_arr

            projected_layers.append(
                LayerProjection3D(
                    layer_idx=layer.layer_idx,
                    h_pre_3d=_to_vec3(h_pre_3d_arr),
                    delta_attn_3d=_to_vec3(delta_attn_3d_arr),
                    h_after_attn_3d=_to_vec3(h_after_attn_3d_arr),
                    delta_ffn_3d=_to_vec3(delta_ffn_3d_arr),
                    h_after_ffn_3d=_to_vec3(h_after_ffn_3d_arr),
                    delta_ple_3d=delta_ple_3d,
                    h_out_3d=_to_vec3(h_out_3d_arr),
                    moe=moe_proj,
                )
            )

        final_3d = projected_layers[-1].h_out_3d if projected_layers else h0_3d
        projected_anchors = [
            self.project_anchor(
                token_ref=tok_ref,
                vector=vec,
                prob=prob,
                role=role,
            )
            for tok_ref, vec, prob, role in anchors
        ]

        return TokenProjectionView(
            metadata=self.metadata(),
            h0_3d=h0_3d,
            final_3d=final_3d,
            anchors=projected_anchors,
            layers=projected_layers,
        )


class SemanticTargetProjector(LinearProjector):
    """Default 3D linear projector built from `[input_emb, top1_unemb, top2_unemb]`
    via Double Modified Gram-Schmidt orthonormalization.
    """

    @classmethod
    def fit(
        cls,
        input_emb: np.ndarray,
        top1_unemb: np.ndarray,
        top2_unemb: np.ndarray,
        *,
        normalization: NormalizationMode = "unit_sphere",
        input_label: str = "input",
        top1_label: str = "top1",
        top2_label: str = "top2",
    ) -> SemanticTargetProjector:
        v1 = normalize_vector(input_emb, mode=normalization)
        v2 = normalize_vector(top1_unemb, mode=normalization)
        v3 = normalize_vector(top2_unemb, mode=normalization)
        dim = int(v1.shape[0])
        basis = gram_schmidt_orthonormalize([v1, v2, v3], dim=dim)
        return cls(
            mode="semantic_target",
            basis=basis,
            normalization=normalization,
            origin=np.zeros(dim, dtype=np.float64),
            axis_labels=(
                f"Input ({input_label})",
                f"Top-1 ({top1_label}) ⊥",
                f"Top-2 ({top2_label}) ⊥",
            ),
            explained_variance_ratio=None,
        )


class GlobalPCAProjector(LinearProjector):
    """Fixed 3D PCA linear projector fitted on all normalized residual states
    across the entire generated sequence.
    """

    @classmethod
    def fit(
        cls,
        sequence_states: np.ndarray,
        *,
        normalization: NormalizationMode = "unit_sphere",
        center: bool = True,
    ) -> GlobalPCAProjector:
        basis, origin, evr = _fit_normalized_pca_basis(
            sequence_states,
            normalization=normalization,
            center=center,
        )
        return cls(
            mode="global_pca",
            basis=basis,
            normalization=normalization,
            origin=origin,
            axis_labels=("Global PC1", "Global PC2", "Global PC3"),
            explained_variance_ratio=evr,
        )


class LayerPCAProjector(LinearProjector):
    """Local 3D PCA linear projector fitted exclusively on all layer states
    of the current decoded token.
    """

    @classmethod
    def fit(
        cls,
        token_states: np.ndarray,
        *,
        normalization: NormalizationMode = "unit_sphere",
        center: bool = True,
    ) -> LayerPCAProjector:
        basis, origin, evr = _fit_normalized_pca_basis(
            token_states,
            normalization=normalization,
            center=center,
        )
        return cls(
            mode="layer_pca",
            basis=basis,
            normalization=normalization,
            origin=origin,
            axis_labels=("Local PC1", "Local PC2", "Local PC3"),
            explained_variance_ratio=evr,
        )
