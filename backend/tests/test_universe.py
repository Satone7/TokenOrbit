"""Contract, geometry and end-to-end tests for aligned vocabulary maps."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest
from fastapi.testclient import TestClient

from adapters.mock_qwen4 import MockQwen4Adapter
from core.raw_compiler import closure_error
from core.raw_compiler import main as compile_main
from core.schema import TraceDocument
from core.universe import (
    Universe,
    classify_token_category,
    decode_universe_pack,
    encode_universe_pack,
    fit_randomized_pca_3d,
    load_hf_universes,
    restore_projector,
    trace_ids,
)
from core.universe_cli import main
from server.app import create_app
from tests.test_raw_compiler import capture

SAMPLES = Path(__file__).resolve().parents[2] / "frontend/public/samples"


@pytest.mark.parametrize("normalization", ["unit_sphere", "rms_norm", "none"])
def test_randomized_pca(normalization):
    rng = np.random.default_rng(185)
    matrix = rng.normal(size=(215, 64))
    matrix[:, [4, 17, 55]] *= 12
    original = matrix.copy()
    p = fit_randomized_pca_3d(matrix, normalization=normalization)
    np.testing.assert_array_equal(matrix, original)
    assert p.orthonormality_err < 1e-12
    assert all(v[np.argmax(abs(v))] > 0 for v in p.basis)
    assert sum(p.explained_variance_ratio) > 0.65
    repeated = fit_randomized_pca_3d(matrix, normalization=normalization)
    np.testing.assert_allclose(p.basis, repeated.basis, atol=1e-12)
    h, delta = rng.normal(size=(2, 64))
    np.testing.assert_allclose(
        p.project_point(h + delta), p.project_point(h) + p.project_delta(delta), atol=1e-12, rtol=0
    )
    assert fit_randomized_pca_3d(np.zeros((4, 8))).orthonormality_err < 1e-12


def test_pack_roundtrip():
    texts = [
        "北京",
        "Ġorbit",
        " 123",
        "(){}",
        "<|endoftext|>",
        "😀",
        "a\0b\x010",
        "\n",
        "В",
        "#9",
        "\x01#",
    ]
    cats = np.array([classify_token_category(t) for t in texts], dtype="u1")
    assert cats[:6].tolist() == list(range(6))
    assert classify_token_category("unusual", special=True) == 4
    matrix = np.random.default_rng(42).normal(size=(len(texts), 7))
    p = fit_randomized_pca_3d(matrix)
    u = Universe(
        p,
        np.stack([p.project_raw_state(v) for v in matrix]),
        np.linalg.norm(matrix, axis=1),
        cats,
        texts,
        "output",
        True,
    )
    meta, binary = encode_universe_pack(u)
    unpack = decode_universe_pack(meta, binary)
    assert meta["is_full_vocab"] and meta["length"] == len(binary)
    assert meta["category_counts"] == np.bincount(cats).tolist()
    assert unpack["texts"] == texts
    assert np.max(abs(u.positions - unpack["positions"])) < 1e-4
    np.testing.assert_allclose(unpack["norms"], u.norms, rtol=1e-6)
    np.testing.assert_array_equal(unpack["categories"], cats)
    np.testing.assert_array_equal(unpack["token_ids"], np.arange(len(texts)))
    assert unpack["magnitude"].dtype == np.uint8
    logs = np.log1p(unpack["norms"])
    low, high = np.quantile(logs, [0.01, 0.99])
    np.testing.assert_array_equal(
        unpack["magnitude"], (np.clip((logs - low) / (high - low), 0, 1) * 255).astype("u1")
    )
    restored = restore_projector(meta)
    np.testing.assert_array_equal(restored.basis, p.basis)
    np.testing.assert_array_equal(restored.origin, p.origin)
    with pytest.raises(ValueError, match="Invalid universe basis"):
        restore_projector({**meta, "basis_id": "incorrect"})
    with pytest.raises(ValueError, match="does not match"):
        decode_universe_pack(meta, b"!" + binary[1:])
    small, data = encode_universe_pack(u, 5, {2, 7})
    subset = decode_universe_pack(small, data)
    assert {2, 7} <= set(subset["token_ids"])
    np.testing.assert_array_equal(subset["positions"], unpack["positions"][subset["token_ids"]])
    assert not small["is_full_vocab"]
    with pytest.raises(ValueError, match="at least"):
        encode_universe_pack(u, 1, {2, 7})


def checkpoint(root, tied):
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    root.mkdir()
    rng = torch.Generator().manual_seed(39)
    tok = Tokenizer(WordLevel({str(i): i for i in range(8)}, unk_token="0"))
    PreTrainedTokenizerFast(tokenizer_object=tok).save_pretrained(root)
    (root / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen2",
                "hidden_size": 4,
                "vocab_size": 8,
                "tie_word_embeddings": tied,
                "rms_norm_eps": 1e-6,
            }
        )
    )
    mapping = {"model.layers.0.attn.weight": "broken.safetensors"}
    (root / "broken.safetensors").write_bytes(b"backbone must never be read")
    weights = {
        "model.embed_tokens.weight": torch.randn(8, 4, generator=rng),
        "model.norm.weight": torch.ones(4),
    }
    if not tied:
        weights["lm_head.weight"] = torch.randn(8, 4, generator=rng)
    for name, w in weights.items():
        mapping[name] = name + ".safetensors"
        save_file({name: w}, root / mapping[name])
    (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    return weights


@pytest.mark.parametrize("tied", [True, False])
def test_targeted_shards_and_cli(tmp_path, tied):
    root = tmp_path / "hf"
    weights = checkpoint(root, tied)
    spaces = load_hf_universes(root)
    assert set(spaces) == ({"output"} if tied else {"input", "output"})
    for name, u in spaces.items():
        assert u.is_tied == tied
        w = weights["model.embed_tokens.weight" if tied or name == "input" else "lm_head.weight"]
        np.testing.assert_allclose(
            u.positions[2], u.projector.project_raw_state(w[2].numpy()), atol=2e-7
        )
    capture(tmp_path, steps=1)
    assert (
        main(["--hf-model", str(root), "--trace", str(tmp_path), "-o", str(tmp_path / "demo")]) == 0
    )
    assert (
        compile_main(
            [
                str(tmp_path),
                "--hf-model",
                str(root),
                "--universe",
                "-o",
                str(tmp_path / "compiled.json"),
            ]
        )
        == 0
    )
    for prefix in ["demo", "compiled"]:
        doc, stars = read_bundle(tmp_path, prefix)
        assert len(stars) == (1 if tied else 2)
        for name, view in doc.tokens[0].universe_projections.items():
            np.testing.assert_allclose(
                view.h0_3d,
                spaces[name].projector.project_raw_state(np.arange(1.0, 5.0)),
                atol=1e-12,
                rtol=0,
            )
        if not tied:
            assert not np.array_equal(stars["input"]["positions"], stars["output"]["positions"])
    # Test both HF endpoints without a model adapter or a functional backbone.
    client = TestClient(create_app())
    params = {"adapter": "hf", "model_id": str(root), "space": "input"}
    meta = client.get("/api/v1/universe/meta", params=params).json()
    assert meta["is_tied"] == tied
    assert meta["space"] == ("output" if tied else "input")
    data = client.get("/api/v1/universe/binary", params=params)
    assert data.status_code == 200 and data.headers["content-type"] == "application/octet-stream"
    assert decode_universe_pack(meta, data.content)["texts"] == [str(i) for i in range(8)]


def read_bundle(root, name):
    doc = TraceDocument.model_validate_json((root / (name + ".json")).read_bytes())
    assert doc.schema_version == "1.0.0" and closure_error(doc) < 1e-12
    meta = json.loads((root / (name + ".universe.json")).read_bytes())["spaces"]
    binary = (root / (name + ".universe.bin")).read_bytes()
    assert sum(m["length"] for m in meta.values()) == len(binary)
    decoded = {}
    for space, m in meta.items():
        i = m["offset"]
        d = decode_universe_pack(m, binary[i : i + m["length"]])
        assert trace_ids(doc) <= set(d["token_ids"])
        assert all(t.universe_projections[space].basis_id == m["basis_id"] for t in doc.tokens)
        assert restore_projector(m).orthonormality_err < 1e-12
        decoded[space] = d
    return doc, decoded


@pytest.mark.parametrize(
    "name,n,spaces", [("qwen4-35b-mock", 16000, 2), ("real-qwen-smoke", 24000, 1)]
)
def test_shipped_samples(name, n, spaces):
    doc, stars = read_bundle(SAMPLES, name)
    assert len(stars) == spaces and all(len(v["texts"]) == n for v in stars.values())
    if spaces == 1:
        assert {"Paris", "巴黎"} <= set(stars["output"]["texts"])
        first = doc.tokens[0]
        i = np.searchsorted(stars["output"]["token_ids"], first.input_token.token_id)
        np.testing.assert_allclose(
            first.universe_projections["output"].h0_3d, stars["output"]["positions"][i], atol=1e-4
        )
    else:
        assert not np.array_equal(stars["output"]["positions"], stars["input"]["positions"])


def test_pack_cache_preserves_roles_for_identical_untied_weights(tmp_path):
    from safetensors.torch import save_file

    root = tmp_path / "model"
    weights = checkpoint(root, False)
    save_file(
        {"lm_head.weight": weights["model.embed_tokens.weight"]},
        root / "lm_head.weight.safetensors",
    )
    client = TestClient(create_app())
    for space in ("output", "input", "output"):
        response = client.get(
            "/api/v1/universe/meta", params={"adapter": "hf", "model_id": str(root), "space": space}
        )
        assert response.json()["space"] == space and not response.json()["is_tied"]


def test_direct_decode_cli(tmp_path):
    from adapters.cli import main as trace_main

    assert (
        trace_main(
            [
                "--adapter",
                "mock_dense",
                "--universe",
                "--max-points",
                "300",
                "--max-new-tokens",
                "1",
                "--output",
                str(tmp_path / "direct.json"),
            ]
        )
        == 0
    )
    _, stars = read_bundle(tmp_path, "direct")
    assert len(stars["input"]["texts"]) == 300


def test_mock_cli_and_legacy(tmp_path):
    legacy = MockQwen4Adapter().generate_trace(num_tokens=1)
    assert "universe_projections" not in legacy.model_dump()["tokens"][0]
    path = tmp_path / "old.json"
    path.write_text(legacy.model_dump_json())
    entry = Path(sys.executable).parent / "tokenorbit-universe"
    subprocess.run(
        [entry, "--mock-qwen4", "--max-points", "200", "--trace", path, "-o", tmp_path / "mock"],
        check=True,
    )
    doc, stars = read_bundle(tmp_path, "mock")
    assert len(stars["output"]["texts"]) == 200
    assert len(doc.tokens) == 1 and doc.trace_id == legacy.trace_id
    for space, star in stars.items():
        assert not np.allclose(
            star["positions"], stars["input" if space == "output" else "output"]["positions"]
        )
    assert TraceDocument.model_validate_json(path.read_bytes()) == legacy


@pytest.mark.parametrize("adapter", ["mock_dense", "mock_qwen4"])
def test_mock_live_api(adapter):
    client = TestClient(create_app())
    req = {"adapter": adapter, "max_new_tokens": 1, "prompt": "a custom prompt", "seed": 49}
    response = client.post("/api/v1/traces/generate", json=req)
    doc = TraceDocument.model_validate(response.json())
    assert closure_error(doc) < 1e-12
    assert set(doc.tokens[0].universe_projections) == {"output", "input"}
    with client.websocket_connect("/ws/v1/trace") as ws:
        ws.send_json(req)
        assert ws.receive_json()["type"] == "init"
        token = ws.receive_json()["token"]
        final = ws.receive_json()["trace"]
    for name, view in doc.tokens[0].universe_projections.items():
        assert (
            token["universe_projections"][name] == final["tokens"][0]["universe_projections"][name]
        )
        assert view.basis_id == token["universe_projections"][name]["basis_id"]
        params = {"adapter": adapter, "space": name, "basis_id": view.basis_id, "max_points": 500}
        meta = client.get("/api/v1/universe/meta", params=params).json()
        assert meta["vocab_size"] == doc.model.vocab_size
        assert meta["rendered_count"] == 500 and meta["basis_id"] == view.basis_id
        data = client.get("/api/v1/universe/binary", params=params)
        assert data.headers["x-universe-basis"] == view.basis_id
        assert len(decode_universe_pack(meta, data.content)["token_ids"]) == 500
    assert (
        client.get("/api/v1/universe/meta", params={**params, "basis_id": "bad"}).status_code == 400
    )
    assert client.get("/api/v1/universe/meta?max_points=-1").status_code == 422


def test_cached_qwen_full_vocab():
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        root = Path(snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_files_only=True))
    except LocalEntryNotFoundError:
        pytest.skip("real Qwen checkpoint not cached")
    if not all((root / f).exists() for f in ["model.safetensors", "tokenizer.json", "config.json"]):
        pytest.skip("incomplete local Qwen checkpoint")
    start = perf_counter()
    u = load_hf_universes(root)["output"]
    fitted = perf_counter()
    meta, binary = encode_universe_pack(u)
    print(
        f"Qwen2.5-0.5B fit={fitted - start:.3f}s encode={perf_counter() - fitted:.3f}s bytes={len(binary)}"
    )
    assert meta["is_tied"] and meta["rendered_count"] == 151936 and len(binary) < 2_000_000
    data = decode_universe_pack(meta, binary)
    assert np.max(abs(u.positions - data["positions"])) < 1e-4
    assert data["texts"][59604] == "Paris" and data["texts"][106004] == "巴黎"
