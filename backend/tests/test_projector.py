"""Unit tests for linear 3D projectors, Gram-Schmidt orthonormality,
strict linear additivity P(h + delta) == P(h) + P(delta), and norm-direction decoupling.
"""

from __future__ import annotations

import numpy as np
import pytest

from core.normalization import (
    decompose_normalized_moe_deltas,
    decouple_vector,
    normalize_vector,
)
from core.projector import (
    GlobalPCAProjector,
    LayerPCAProjector,
    SemanticTargetProjector,
    gram_schmidt_orthonormalize,
    orthonormality_error,
)
from core.schema import (
    ExpertWeight,
    NormalizationMode,
    RawLayerTrace,
    RawMoELayerUpdate,
    RawTokenTrace,
    TokenRef,
)


def _make_random_raw_token(
    dim: int = 256,
    num_layers: int = 8,
    seed: int = 123,
) -> tuple[RawTokenTrace, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    h_0 = rng.standard_normal(dim) * 3.0
    h_curr = h_0.copy()
    layers: list[RawLayerTrace] = []
    for idx in range(num_layers):
        h_pre = h_curr.copy()
        d_attn = rng.standard_normal(dim) * (0.4 + 0.1 * idx)
        h_attn = h_pre + d_attn
        d_shared = rng.standard_normal(dim) * 0.3
        d_routed = rng.standard_normal(dim) * 0.5
        d_ffn = d_shared + d_routed
        h_ffn = h_attn + d_ffn
        d_ple = rng.standard_normal(dim) * 0.8 if idx in (0, 2) else None
        h_out = h_ffn + d_ple if d_ple is not None else h_ffn.copy()
        layers.append(
            RawLayerTrace(
                layer_idx=idx,
                attn_type="qsa" if (idx + 1) % 4 == 0 else "deltanet",
                h_pre=h_pre,
                delta_attn=d_attn,
                h_after_attn=h_attn,
                delta_ffn=d_ffn,
                h_after_ffn=h_ffn,
                delta_ple=d_ple,
                h_out=h_out,
                moe=RawMoELayerUpdate(
                    top_experts=[ExpertWeight(id=i, weight=1.0 / 8) for i in range(8)],
                    delta_shared=d_shared,
                    delta_routed=d_routed,
                ),
            )
        )
        h_curr = h_out

    raw_tok = RawTokenTrace(
        step_index=0,
        input_token=TokenRef(token_id=1, token="in"),
        output_token=TokenRef(token_id=2, token="out1"),
        h_0=h_0,
        input_embedding=h_0.copy(),
        layers=layers,
    )
    top1_unemb = normalize_vector(h_curr + rng.standard_normal(dim) * 0.2, mode="unit_sphere")
    top2_unemb = normalize_vector(rng.standard_normal(dim), mode="unit_sphere")
    return raw_tok, top1_unemb, top2_unemb


def test_gram_schmidt_orthonormality_high_dim() -> None:
    rng = np.random.default_rng(7)
    dim = 2048
    seeds = [rng.standard_normal(dim) * s for s in (1.0, 50.0, 0.01)]
    basis = gram_schmidt_orthonormalize(seeds, dim=dim)

    assert basis.shape == (3, dim)
    assert orthonormality_error(basis) < 1e-13
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-13)


def test_gram_schmidt_collinear_and_zero_fallback() -> None:
    dim = 64
    v = np.zeros(dim)
    v[5] = 3.0
    # 2 collinear vectors + 1 zero vector -> rank 1, must still complete to orthonormal 3x64
    basis = gram_schmidt_orthonormalize([v, -2.5 * v, np.zeros(dim)], dim=dim)

    assert basis.shape == (3, dim)
    assert orthonormality_error(basis) < 1e-13
    np.testing.assert_allclose(basis @ basis.T, np.eye(3), atol=1e-13)
    # First axis must align with normalized v
    np.testing.assert_allclose(basis[0], v / np.linalg.norm(v), atol=1e-13)


def test_linear_additivity_all_three_projectors() -> None:
    """Strictly verify P(h + delta) == P(h) + P(delta) and homogeneity across all 3 projectors."""
    rng = np.random.default_rng(2026)
    dim = 2048

    raw_tok_a, t1, t2 = _make_random_raw_token(dim=dim, num_layers=10, seed=11)
    raw_tok_b, _, _ = _make_random_raw_token(dim=dim, num_layers=10, seed=22)

    semantic = SemanticTargetProjector.fit(raw_tok_a.input_embedding, t1, t2)
    global_pca = GlobalPCAProjector.fit(
        np.concatenate([raw_tok_a.all_states(), raw_tok_b.all_states()], axis=0)
    )
    layer_pca = LayerPCAProjector.fit(raw_tok_a.all_states())

    for proj in (semantic, global_pca, layer_pca):
        assert proj.basis.shape == (3, dim)
        assert proj.orthonormality_err < 1e-12

        # Test strict linear additivity & scaling on 40 random high-dim vector pairs
        for _ in range(40):
            h = rng.standard_normal(dim) * 15.0
            delta = rng.standard_normal(dim) * 4.5
            alpha = float(rng.uniform(-5.0, 5.0))

            # Core identity: P(h + delta) == P(h) + P(delta)
            lhs = proj.project(h + delta)
            rhs = proj.project(h) + proj.project(delta)
            np.testing.assert_allclose(lhs, rhs, atol=1e-11, rtol=1e-11)

            # Homogeneity: P(alpha * v) == alpha * P(v)
            np.testing.assert_allclose(
                proj.project(alpha * h), alpha * proj.project(h), atol=1e-11, rtol=1e-11
            )

            # Affine point + linear delta closure (handles centered PCA origin cleanly)
            p_lhs = proj.project_point(h + delta)
            p_rhs = proj.project_point(h) + proj.project_delta(delta)
            np.testing.assert_allclose(p_lhs, p_rhs, atol=1e-11, rtol=1e-11)


def test_semantic_target_axis_alignment_and_anchors() -> None:
    rng = np.random.default_rng(99)
    dim = 512
    v_in = rng.standard_normal(dim) * 4.0
    v_t1 = rng.standard_normal(dim) * 1.5
    v_t2 = rng.standard_normal(dim) * 2.0

    proj = SemanticTargetProjector.fit(
        v_in,
        v_t1,
        v_t2,
        normalization="unit_sphere",
        input_label="along",
        top1_label="smooth",
        top2_label="curved",
    )

    assert proj.orthonormality_err < 1e-13
    np.testing.assert_allclose(proj.origin, np.zeros(dim), atol=1e-15)

    p_in = proj.project_raw_state(v_in)
    p_t1 = proj.project_raw_state(v_t1)
    p_t2 = proj.project_raw_state(v_t2)

    # Input embedding maps strictly to (1, 0, 0) on the unit sphere
    np.testing.assert_allclose(p_in, [1.0, 0.0, 0.0], atol=1e-12)
    # Top-1 unembedding lies in the XY plane (z == 0) with unit norm
    assert abs(p_t1[2]) < 1e-12
    assert p_t1[1] > 0.0
    np.testing.assert_allclose(np.linalg.norm(p_t1), 1.0, atol=1e-12)
    # Top-2 unembedding has positive Z component and unit norm
    assert p_t2[2] > 0.0
    np.testing.assert_allclose(np.linalg.norm(p_t2), 1.0, atol=1e-12)


def test_global_pca_vs_layer_pca_variance_properties() -> None:
    dim = 256
    tok0, _, _ = _make_random_raw_token(dim=dim, num_layers=12, seed=101)
    tok1, _, _ = _make_random_raw_token(dim=dim, num_layers=12, seed=202)

    global_pca = GlobalPCAProjector.fit(
        np.concatenate([tok0.all_states(), tok1.all_states()], axis=0),
        normalization="unit_sphere",
    )
    local_pca_0 = LayerPCAProjector.fit(tok0.all_states(), normalization="unit_sphere")
    local_pca_1 = LayerPCAProjector.fit(tok1.all_states(), normalization="unit_sphere")

    assert global_pca.orthonormality_err < 1e-12
    assert local_pca_0.orthonormality_err < 1e-12
    assert local_pca_1.orthonormality_err < 1e-12

    # Local PCA bases differ across distinct tokens
    assert not np.allclose(local_pca_0.basis, local_pca_1.basis, atol=1e-3)

    # Explained variance ratios are ordered descending and sum <= 1
    for p in (global_pca, local_pca_0, local_pca_1):
        evr = p.explained_variance_ratio
        assert evr is not None
        assert evr[0] >= evr[1] - 1e-12 >= evr[2] - 1e-12 >= 0.0
        assert sum(evr) <= 1.0 + 1e-9

    # Local PCA captures >= variance of tok0 than Global PCA does on tok0
    x0 = np.stack([normalize_vector(s, "unit_sphere") for s in tok0.all_states()], axis=0)
    x0_c = x0 - np.mean(x0, axis=0, keepdims=True)
    var_local = float(np.sum((x0_c @ local_pca_0.basis.T) ** 2))
    var_global = float(np.sum((x0_c @ global_pca.basis.T) ** 2))
    assert var_local >= var_global - 1e-9


def test_norm_direction_decoupling_resists_massive_activations() -> None:
    """Verify RMSNorm / Unit Sphere normalization prevents 1000x norm explosion
    from collapsing early-layer trajectory spread near the origin.
    """
    dim = 128
    n_steps = 20
    angles = np.linspace(0.0, np.pi, n_steps)
    # Smooth spiral trajectory in directions, but exponential norm explosion (1 -> 1000)
    states = []
    for i, theta in enumerate(angles):
        direction = np.zeros(dim, dtype=np.float64)
        direction[0] = np.cos(theta)
        direction[1] = np.sin(theta) * np.cos(0.5 * theta)
        direction[2] = np.sin(theta) * np.sin(0.5 * theta)
        direction = normalize_vector(direction, "unit_sphere")
        scale = 1.0 * (1000.0 ** (i / (n_steps - 1)))
        states.append(direction * scale)
    states_arr = np.stack(states, axis=0)

    # Decouple preserves exact raw L2 norm
    dec_first = decouple_vector(states_arr[0], mode="unit_sphere")
    dec_last = decouple_vector(states_arr[-1], mode="unit_sphere")
    assert dec_first.raw_norm == pytest.approx(1.0, rel=1e-6)
    assert dec_last.raw_norm == pytest.approx(1000.0, rel=1e-6)
    np.testing.assert_allclose(np.linalg.norm(dec_last.normalized), 1.0, atol=1e-12)

    # Compare early-half span fraction in raw vs unit_sphere vs rms_norm PCA
    raw_pca = LayerPCAProjector.fit(states_arr, normalization="none", center=False)
    unit_pca = LayerPCAProjector.fit(states_arr, normalization="unit_sphere", center=False)
    rms_pca = LayerPCAProjector.fit(states_arr, normalization="rms_norm", center=False)

    def early_span_ratio(proj: LayerPCAProjector) -> float:
        pts = np.stack([proj.project_raw_state(s) for s in states_arr], axis=0)
        early_span = float(np.max(np.linalg.norm(pts[:5] - pts[0], axis=1)))
        total_span = float(np.max(np.linalg.norm(pts - pts[0], axis=1)))
        return early_span / max(total_span, 1e-12)

    raw_ratio = early_span_ratio(raw_pca)
    unit_ratio = early_span_ratio(unit_pca)
    rms_ratio = early_span_ratio(rms_pca)

    # In raw space, early 5 steps collapse to < 1% of total bounding box
    assert raw_ratio < 0.015
    # Both unit_sphere and rms_norm keep early trajectory spread rich and visible (> 25%)
    assert unit_ratio > 0.25
    assert rms_ratio > 0.25


@pytest.mark.parametrize("normalization", ["unit_sphere", "rms_norm", "none"])
def test_trajectory_3d_closure_all_modes_and_normalizations(
    normalization: NormalizationMode,
) -> None:
    """Verify exact 3D vector-arrow closure across all 3 projectors and all 3 normalizations."""
    raw_tok, t1, t2 = _make_random_raw_token(dim=128, num_layers=8, seed=77)
    anchors = [
        (raw_tok.input_token, raw_tok.input_embedding, 0.0, "input"),
        (raw_tok.output_token, t1, 0.8, "top1"),
        (TokenRef(token_id=3, token="out2"), t2, 0.15, "top2"),
    ]

    projectors = [
        SemanticTargetProjector.fit(
            raw_tok.input_embedding, t1, t2, normalization=normalization
        ),
        GlobalPCAProjector.fit(raw_tok.all_states(), normalization=normalization),
        LayerPCAProjector.fit(raw_tok.all_states(), normalization=normalization),
    ]

    for proj in projectors:
        view = proj.project_token_trajectory(raw_tok, anchors)
        assert view.metadata.orthonormality_error < 1e-12
        np.testing.assert_allclose(view.layers[0].h_pre_3d, view.h0_3d, atol=1e-11)

        for idx, layer_3d in enumerate(view.layers):
            h_pre = np.array(layer_3d.h_pre_3d)
            d_attn = np.array(layer_3d.delta_attn_3d)
            h_attn = np.array(layer_3d.h_after_attn_3d)
            d_ffn = np.array(layer_3d.delta_ffn_3d)
            h_ffn = np.array(layer_3d.h_after_ffn_3d)
            h_out = np.array(layer_3d.h_out_3d)

            np.testing.assert_allclose(h_pre + d_attn, h_attn, atol=1e-11)
            np.testing.assert_allclose(h_attn + d_ffn, h_ffn, atol=1e-11)

            if layer_3d.delta_ple_3d is not None:
                d_ple = np.array(layer_3d.delta_ple_3d)
                np.testing.assert_allclose(h_ffn + d_ple, h_out, atol=1e-11)
            else:
                np.testing.assert_allclose(h_ffn, h_out, atol=1e-11)

            assert layer_3d.moe is not None
            d_shared = np.array(layer_3d.moe.shared_delta_3d)
            d_routed = np.array(layer_3d.moe.routed_delta_3d)
            np.testing.assert_allclose(d_shared + d_routed, d_ffn, atol=1e-11)

            if idx + 1 < len(view.layers):
                np.testing.assert_allclose(
                    view.layers[idx + 1].h_pre_3d, h_out, atol=1e-11
                )

        np.testing.assert_allclose(view.layers[-1].h_out_3d, view.final_3d, atol=1e-11)


def test_moe_decomposition_order_invariance() -> None:
    rng = np.random.default_rng(55)
    h1 = rng.standard_normal(64) * 5.0
    d_a = rng.standard_normal(64) * 1.2
    d_b = rng.standard_normal(64) * 0.7

    for mode in ("unit_sphere", "rms_norm", "none"):
        df1, da1, db1, ratio1 = decompose_normalized_moe_deltas(h1, d_a, d_b, mode=mode)
        df2, db2, da2, ratio2 = decompose_normalized_moe_deltas(h1, d_b, d_a, mode=mode)
        np.testing.assert_allclose(df1, df2, atol=1e-12)
        np.testing.assert_allclose(da1, da2, atol=1e-12)
        np.testing.assert_allclose(db1, db2, atol=1e-12)
        assert ratio1 + ratio2 == pytest.approx(1.0, abs=1e-12)
