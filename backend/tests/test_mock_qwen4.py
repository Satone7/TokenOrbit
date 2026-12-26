"""Integration & mechanistic tests for MockQwen4Adapter, CLI export, and Dense compatibility."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adapters.cli import export_mock_trace
from adapters.mock_qwen4 import DEFAULT_PROMPT_TOKENS, MockDenseAdapter, MockQwen4Adapter
from core.schema import TraceDocument


@pytest.fixture(scope="module")
def qwen4_trace() -> TraceDocument:
    adapter = MockQwen4Adapter()
    return adapter.generate_trace(num_tokens=12, seed=42)


@pytest.mark.parametrize("adapter", [MockQwen4Adapter(), MockDenseAdapter()])
def test_mock_prompt_matches_first_decode_input(adapter: MockQwen4Adapter | MockDenseAdapter) -> None:
    prompt = "One, two\n中文  词元"
    init, steps = adapter.stream_raw_tokens(prompt=prompt, num_tokens=1)
    assert "".join(ref.token for ref in init.prompt_tokens) == init.prompt == prompt
    first = next(steps)
    assert first.input_token == init.prompt_tokens[-1]
    assert first.input_token.token == "  词元"


def test_qwen4_architecture_and_hybrid_cadence(qwen4_trace: TraceDocument) -> None:
    assert [(ref.token_id, ref.token) for ref in qwen4_trace.prompt_tokens] == DEFAULT_PROMPT_TOKENS
    model = qwen4_trace.model
    assert model.hidden_size == 2048
    assert model.num_layers == 40
    assert model.is_moe is True
    assert model.moe_config is not None
    assert model.moe_config.num_routed_experts == 256
    assert model.moe_config.num_experts_per_tok == 8
    assert model.moe_config.num_shared_experts == 1
    assert model.has_ple is True
    assert 2 in model.ple_layers

    # Exact 3:1 hybrid attention pattern: [3 x deltanet + 1 x qsa] x 10
    assert len(model.attention_pattern) == 40
    for l_idx, attn_type in enumerate(model.attention_pattern):
        expected = "qsa" if (l_idx + 1) % 4 == 0 else "deltanet"
        assert attn_type == expected
    assert model.attention_pattern.count("deltanet") == 30
    assert model.attention_pattern.count("qsa") == 10

    # 12 generated tokens, all 3 projection modes present
    assert len(qwen4_trace.tokens) == 12
    assert qwen4_trace.default_projection == "semantic_target"
    assert set(qwen4_trace.available_projections) == {
        "semantic_target",
        "global_pca",
        "layer_pca",
    }
    assert "global_pca" in qwen4_trace.global_projections


def test_layer2_ple_jump(qwen4_trace: TraceDocument) -> None:
    ple_layers = set(qwen4_trace.model.ple_layers)
    layer2_ratios: list[float] = []
    other_ple_ratios: list[float] = []

    for tok in qwen4_trace.tokens:
        for layer in tok.layers:
            if layer.layer_idx in ple_layers:
                assert layer.has_ple is True
                assert layer.delta_ple_norm is not None
                assert layer.delta_ple_norm > 0.0
                rel = layer.delta_ple_norm / max(layer.h_after_ffn_norm, 1e-6)
                if layer.layer_idx == 2:
                    layer2_ratios.append(rel)
                else:
                    other_ple_ratios.append(rel)
            else:
                assert layer.has_ple is False
                assert layer.delta_ple_norm is None

    # Layer 2 exhibits a pronounced PLE jump (>= 2.5x other shallow PLE layers)
    assert float(np.mean(layer2_ratios)) >= 2.5 * float(np.mean(other_ple_ratios))


def test_qsa_periodic_pull_stronger_than_deltanet(qwen4_trace: TraceDocument) -> None:
    deltanet_rel: list[float] = []
    qsa_rel: list[float] = []

    for tok in qwen4_trace.tokens:
        for layer in tok.layers:
            rel_step = layer.delta_attn_norm / max(layer.h_pre_norm, 1e-6)
            if layer.attn_type == "qsa":
                qsa_rel.append(rel_step)
            else:
                deltanet_rel.append(rel_step)

    # Every 4th QSA layer exerts a noticeably stronger long-range pull than DeltaNet
    assert float(np.mean(qsa_rel)) >= 2.2 * float(np.mean(deltanet_rel))


def test_moe_sparse_routing_and_3d_linear_closure(qwen4_trace: TraceDocument) -> None:
    for tok in qwen4_trace.tokens:
        assert len(tok.layers) == 40
        for layer in tok.layers:
            assert layer.moe is not None
            experts = layer.moe.top_experts
            assert len(experts) == 8
            # Distinct expert IDs within [0, 255]
            ids = [e.id for e in experts]
            assert len(set(ids)) == 8
            assert all(0 <= eid < 256 for eid in ids)
            # Routing weights sum to 1.0 and show sparse Zipf-like skew (not uniform 0.125)
            weights = [e.weight for e in experts]
            assert sum(weights) == pytest.approx(1.0, abs=1e-6)
            assert weights == sorted(weights, reverse=True)
            assert weights[0] > 3.0 * weights[-1]
            # Realistic shared expert ratio
            assert 0.15 < layer.moe.shared_ratio < 0.55
            # Logit Lens top-5
            assert len(layer.logit_lens.top_k) == 5
            assert layer.logit_lens.entropy >= 0.0

        # Check exact 3D closure across ALL 3 projections for every token & layer
        for mode in ("semantic_target", "global_pca", "layer_pca"):
            view = tok.projections[mode]
            assert view.metadata.orthonormality_error < 1e-12
            assert len(view.layers) == 40
            assert len(view.anchors) >= 3
            np.testing.assert_allclose(view.layers[0].h_pre_3d, view.h0_3d, atol=1e-10)

            for idx, l3d in enumerate(view.layers):
                h_pre = np.array(l3d.h_pre_3d)
                d_attn = np.array(l3d.delta_attn_3d)
                h_attn = np.array(l3d.h_after_attn_3d)
                d_ffn = np.array(l3d.delta_ffn_3d)
                h_ffn = np.array(l3d.h_after_ffn_3d)
                h_out = np.array(l3d.h_out_3d)

                np.testing.assert_allclose(h_pre + d_attn, h_attn, atol=1e-10)
                np.testing.assert_allclose(h_attn + d_ffn, h_ffn, atol=1e-10)

                if l3d.delta_ple_3d is not None:
                    np.testing.assert_allclose(
                        h_ffn + np.array(l3d.delta_ple_3d), h_out, atol=1e-10
                    )
                else:
                    np.testing.assert_allclose(h_ffn, h_out, atol=1e-10)

                assert l3d.moe is not None
                np.testing.assert_allclose(
                    np.array(l3d.moe.shared_delta_3d) + np.array(l3d.moe.routed_delta_3d),
                    d_ffn,
                    atol=1e-10,
                )

                if idx + 1 < 40:
                    np.testing.assert_allclose(
                        view.layers[idx + 1].h_pre_3d, h_out, atol=1e-10
                    )


def test_second_half_convergence_to_target_anchor(qwen4_trace: TraceDocument) -> None:
    for tok in qwen4_trace.tokens:
        early_cos = float(np.mean([l.cosine_to_final for l in tok.layers[:10]]))
        late_cos = float(np.mean([l.cosine_to_final for l in tok.layers[30:]]))
        assert late_cos > early_cos + 0.25
        assert tok.layers[-1].cosine_to_final == pytest.approx(1.0, abs=1e-6)

        # Entropy drops markedly from embedding h_0 to final layer 39
        assert tok.layers[-1].logit_lens.entropy < tok.embedding.logit_lens.entropy * 0.45

        # Genuine Logit Lens top-1 at final layer matches the generated output token
        final_top1 = tok.layers[-1].logit_lens.top_k[0]
        assert final_top1.token_id == tok.output_token.token_id
        assert final_top1.prob > 0.65

        # In semantic_target 3D space, final state ends much closer to top1 anchor than h_0
        sem_view = tok.projections["semantic_target"]
        top1_anchor = next(a for a in sem_view.anchors if a.role == "top1")
        dist_start = float(
            np.linalg.norm(np.array(sem_view.h0_3d) - np.array(top1_anchor.position_3d))
        )
        dist_end = float(
            np.linalg.norm(np.array(sem_view.final_3d) - np.array(top1_anchor.position_3d))
        )
        assert dist_end < dist_start * 0.45


def test_cli_export_and_json_roundtrip(tmp_path: Path) -> None:
    out_file = tmp_path / "qwen4-sample.json"
    exported = export_mock_trace(output=out_file, adapter_name="qwen4", num_tokens=12, seed=42)
    assert exported.exists()
    assert exported.stat().st_size > 100_000

    loaded = TraceDocument.model_validate_json(exported.read_text(encoding="utf-8"))
    assert loaded.schema_version == "1.0.0"
    assert loaded.model.num_layers == 40
    assert len(loaded.tokens) == 12


def test_dense_transformer_downward_compatibility() -> None:
    dense_trace = MockDenseAdapter().generate_trace(num_tokens=4, seed=7)
    assert dense_trace.model.is_moe is False
    assert dense_trace.model.moe_config is None
    assert dense_trace.model.has_ple is False
    assert dense_trace.model.ple_layers == []
    assert all(a == "standard" for a in dense_trace.model.attention_pattern)

    for tok in dense_trace.tokens:
        for layer in tok.layers:
            assert layer.attn_type == "standard"
            assert layer.has_ple is False
            assert layer.delta_ple_norm is None
            assert layer.moe is None

        for mode in ("semantic_target", "global_pca", "layer_pca"):
            view = tok.projections[mode]
            assert view.metadata.orthonormality_error < 1e-12
            for l3d in view.layers:
                assert l3d.delta_ple_3d is None
                assert l3d.moe is None
                np.testing.assert_allclose(
                    np.array(l3d.h_pre_3d) + np.array(l3d.delta_attn_3d),
                    np.array(l3d.h_after_attn_3d),
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    np.array(l3d.h_after_attn_3d) + np.array(l3d.delta_ffn_3d),
                    np.array(l3d.h_after_ffn_3d),
                    atol=1e-10,
                )
                np.testing.assert_allclose(
                    np.array(l3d.h_after_ffn_3d), np.array(l3d.h_out_3d), atol=1e-10
                )
