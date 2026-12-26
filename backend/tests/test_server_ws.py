"""Tests for FastAPI /api/v1/models, /api/v1/traces/generate, ModelManager, and WS /ws/v1/trace."""

from __future__ import annotations

import sys
from importlib.metadata import version
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from adapters.hf_transformers import HFTransformersAdapter
from core.schema import TokenTrace, TraceDocument
from server.app import create_app
from server.model_manager import ModelManager, runtime_capabilities, scan_local_hf_cache
from tests.test_hf_adapter import TinyQwen4HybridForCausalLM, TinyTokenizer


def _build_test_client_with_hf() -> tuple[TestClient, ModelManager]:
    manager = ModelManager(max_cached=2)
    toy_model = TinyQwen4HybridForCausalLM(vocab_size=64, hidden_size=32, seed=314)
    toy_tok = TinyTokenizer(vocab_size=64)
    toy_adapter = HFTransformersAdapter(
        model_id="local/tiny-qwen4-hybrid",
        model=toy_model,
        tokenizer=toy_tok,
        device="cpu",
    )
    manager.register_instance("local/tiny-qwen4-hybrid", toy_adapter)
    app = create_app(model_manager=manager)
    return TestClient(app), manager


def test_runtime_probe_needs_no_transformers_import(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "transformers", None)
    assert runtime_capabilities()["transformers_version"] == version("transformers")


def test_list_models_endpoint_and_local_cache_scan(tmp_path: Path) -> None:
    client, _ = _build_test_client_with_hf()
    resp = client.get("/api/v1/models")
    assert resp.status_code == 200
    body = resp.json()

    assert body["runtime"]["torch_available"] is True
    assert body["runtime"]["transformers_version"] is not None
    assert {a["id"] for a in body["builtin_adapters"]} == {"mock_qwen4", "mock_dense"}
    assert any(m["model_id"] == "local/tiny-qwen4-hybrid" for m in body["cached_models"])
    rec_ids = {m["model_id"] for m in body["recommended_models"]}
    assert "Qwen/Qwen2.5-0.5B-Instruct" in rec_ids
    assert "Qwen/Qwen4-35B-A3B" in rec_ids

    # Test scan_local_hf_cache on a synthetic HF cache directory
    snap = tmp_path / "models--Qwen--Qwen2.5-0.5B-Instruct" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"model_type": "qwen2"}', encoding="utf-8")
    blobs = tmp_path / "models--Qwen--Qwen2.5-0.5B-Instruct" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "weights.bin").write_bytes(b"0" * 1024 * 128)

    scanned = scan_local_hf_cache(cache_dir=tmp_path)
    assert any(item["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct" for item in scanned)


def test_generate_endpoint_mock_and_hf() -> None:
    client, _ = _build_test_client_with_hf()

    # 1. Mock Qwen4
    resp_qwen4 = client.post(
        "/api/v1/traces/generate",
        json={"adapter": "mock_qwen4", "max_new_tokens": 4, "seed": 42},
    )
    assert resp_qwen4.status_code == 200
    doc_q4 = TraceDocument.model_validate(resp_qwen4.json())
    assert doc_q4.model.num_layers == 40
    assert len(doc_q4.tokens) == 4

    # 2. Mock Dense
    resp_dense = client.post(
        "/api/v1/traces/generate",
        json={"adapter": "mock_dense", "max_new_tokens": 3, "seed": 7},
    )
    assert resp_dense.status_code == 200
    doc_dense = TraceDocument.model_validate(resp_dense.json())
    assert doc_dense.model.is_moe is False
    assert len(doc_dense.tokens) == 3

    # 3. Registered PyTorch HF Hybrid Model
    resp_hf = client.post(
        "/api/v1/traces/generate",
        json={
            "adapter": "hf",
            "model_id": "local/tiny-qwen4-hybrid",
            "prompt": "The capital of France is",
            "max_new_tokens": 3,
            "temperature": 0.0,
        },
    )
    assert resp_hf.status_code == 200
    doc_hf = TraceDocument.model_validate(resp_hf.json())
    assert doc_hf.model.is_mock is False
    assert doc_hf.model.attention_pattern == ["deltanet", "deltanet", "deltanet", "qsa"]
    assert doc_hf.model.ple_layers == [2]
    assert len(doc_hf.tokens) == 3

    # 4. Missing model_id for hf -> 400
    resp_bad = client.post(
        "/api/v1/traces/generate",
        json={"adapter": "hf", "max_new_tokens": 2},
    )
    assert resp_bad.status_code == 400


def test_websocket_streaming_mock_qwen4() -> None:
    client, _ = _build_test_client_with_hf()
    events: list[dict] = []

    with client.websocket_connect("/ws/v1/trace") as ws:
        ws.send_json(
            {
                "adapter": "mock_qwen4",
                "max_new_tokens": 4,
                "seed": 42,
                "normalization": "unit_sphere",
                "default_projection": "semantic_target",
            }
        )
        while True:
            msg = ws.receive_json()
            events.append(msg)
            if msg["type"] in ("complete", "error"):
                break

    assert events[0]["type"] == "init"
    assert events[0]["model"]["num_layers"] == 40
    assert len(events[0]["prompt_tokens"]) > 0

    token_events = [e for e in events if e["type"] == "token"]
    assert len(token_events) == 4
    for expected_idx, ev in enumerate(token_events):
        assert ev["step_index"] == expected_idx
        tok = TokenTrace.model_validate(ev["token"])
        assert set(tok.projections.keys()) == {
            "semantic_target",
            "global_pca",
            "layer_pca",
        }

    assert events[-1]["type"] == "complete"
    final_doc = TraceDocument.model_validate(events[-1]["trace"])
    assert len(final_doc.tokens) == 4
    assert "global_pca" in final_doc.global_projections


def test_websocket_streaming_real_pytorch_hf_model() -> None:
    client, _ = _build_test_client_with_hf()
    events: list[dict] = []

    with client.websocket_connect("/ws/v1/trace") as ws:
        ws.send_json(
            {
                "adapter": "hf",
                "model_id": "local/tiny-qwen4-hybrid",
                "prompt": "The capital of France is",
                "max_new_tokens": 3,
                "temperature": 0.0,
            }
        )
        while True:
            msg = ws.receive_json()
            events.append(msg)
            if msg["type"] in ("complete", "error"):
                break

    assert events[0]["type"] == "init"
    assert events[0]["model"]["is_mock"] is False
    assert events[0]["model"]["attention_pattern"] == [
        "deltanet",
        "deltanet",
        "deltanet",
        "qsa",
    ]

    token_events = [e for e in events if e["type"] == "token"]
    assert len(token_events) == 3
    for i, ev in enumerate(token_events):
        assert ev["step_index"] == i
        tok = TokenTrace.model_validate(ev["token"])
        assert tok.layers[2].has_ple is True
        assert tok.layers[2].moe is not None

    assert events[-1]["type"] == "complete"
    doc = TraceDocument.model_validate(events[-1]["trace"])
    assert len(doc.tokens) == 3
    assert doc.model.is_moe is True


def test_websocket_streaming_error_handling() -> None:
    client, _ = _build_test_client_with_hf()
    with client.websocket_connect("/ws/v1/trace") as ws:
        ws.send_json({"adapter": "hf", "max_new_tokens": 2})  # missing model_id
        msg = ws.receive_json()
        assert msg["type"] == "error"
        assert "model_id" in msg["message"]
