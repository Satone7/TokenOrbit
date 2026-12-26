"""Release installation and private traces using only loopback and temporary files."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from core.head_packager import pack_head
from core.model_catalog import CATALOG_PATH, Catalog
from core.raw_compiler import closure_error, compile_raw_capture
from core.universe import decode_universe_pack, load_hf_universes
from core.universe_cli import main as universe_cli
from server.app import create_app
from server.asset_hub import AssetHub
from tests.test_raw_compiler import capture

PREFIX = "model.language_model."
HEAD = torch.arange(32, dtype=torch.float32).reshape(8, 4).bfloat16() / 32
NORM = torch.tensor([1.0, 2.0, 1.0, 0.5])


def weights(root: Path, layout="hc"):
    root.mkdir()
    cfg = {
        "model_type": "qwen2",
        "hidden_size": 4,
        "num_hidden_layers": 1,
        "vocab_size": 8,
        "tie_word_embeddings": layout == "tied",
        "rms_norm_eps": 1e-4,
    }
    (root / "config.json").write_text(json.dumps({"text_config": cfg} if layout == "hc" else cfg))
    (root / "LICENSE").write_text("test license")
    folder = root
    if layout == "hc":
        folder = root / "tokenizer-compat"
        folder.mkdir()
        (root / "tokenization_qwen4.py").write_text(
            'raise RuntimeError("must not run remote code")'
        )
        (root / "tiktoken.model").write_bytes(b"custom")
    tokenizer = Tokenizer(
        WordLevel(
            dict(zip(["zero", "Hi", "two", "巴黎", "Paris", "five", "six", "seven"], range(8))),
            unk_token="zero",
        )
    )
    tokenizer.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text('{"tokenizer_class":"PreTrainedTokenizerFast"}')
    params = {PREFIX + "embed_tokens.weight": HEAD if layout == "tied" else HEAD.flip(0)}
    if layout != "tied":
        params["lm_head.weight"] = HEAD
    if layout == "hc":
        for key in ("hc_norm", "input_mix_weight_down", "input_mix_weight_up"):
            params[PREFIX + "hyper_connection_mixer." + key + ".weight"] = torch.ones(4, 4)
    else:
        params[PREFIX + "norm.weight"] = NORM
    if layout == "single":
        save_file(
            {**params, PREFIX + "layers.0.mlp.weight": torch.rand(1000, 4)},
            root / "model.safetensors",
        )
    else:
        index = {PREFIX + "layers.0.mlp.weight": "broken.safetensors"}
        (root / "broken.safetensors").write_bytes(b"forbidden backbone")
        for idx, (key, tensor) in enumerate(params.items()):
            name = f"part-{idx}.safetensors"
            save_file({key: tensor}, root / name)
            index[key] = name
        (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))


def package(tmp_path, base, layout="hc"):
    weights(tmp_path / "model", layout)
    return pack_head(
        source=tmp_path / "model",
        slug="mini",
        model_id="Toy/Mini",
        display_name="Mini",
        license="test",
        output_dir=tmp_path / "release",
        release_base_url=base,
        update_catalog=tmp_path / "catalog.json",
    )


def test_skeleton_catalog():
    catalog = Catalog.load(CATALOG_PATH)
    by_slug = {model.slug: model.hidden_size for model in catalog.models}
    assert (
        by_slug.items()
        >= {
            "qwen2.5-0.5b-instruct": 896,
            "qwen3.6-35b-a3b": 2048,
            "qwen4-35b-a3b": 2048,
            "qwen3.8-flash-next-125b-a6b": 2560,
        }.items()
    )
    assert all(model.published or not model.assets for model in catalog.models)


@pytest.mark.parametrize("layout", ["hc", "single", "tied", "sharded"])
def test_pack_cli_and_readout(tmp_path, layout):
    root = tmp_path / "model"
    weights(root, layout)
    out = tmp_path / "out"
    catalog = tmp_path / "models.json"
    cli = Path(sys.executable).parent / "tokenorbit-pack-head"
    subprocess.run(
        [
            cli,
            "--source",
            root,
            "--slug",
            "mini",
            "--model-id",
            "Toy/Mini",
            "--display-name",
            "Mini",
            "--license",
            "test",
            "--output-dir",
            out,
            "--release-base-url",
            "https://example.org/demo",
            "--update-catalog",
            catalog,
        ],
        check=True,
    )
    model = Catalog.load(catalog).models[0]
    assert model.published and model.is_tied == (layout == "tied")
    assert ("embed_tokens" in model.assets) == (layout != "tied")
    head = tmp_path / "head"
    head.mkdir()
    for role, asset in model.assets.items():
        path = out / asset.url.rsplit("/", 1)[-1]
        assert asset.size_bytes == path.stat().st_size < 2_000_000_000
        assert asset.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
        if role == "meta":
            with tarfile.open(path) as archive:
                assert "tokenizer.json" in archive.getnames()
                assert "LICENSE" in archive.getnames()
                assert not any(k.endswith(".py") for k in archive.getnames())
                archive.extractall(head, filter="data")
        elif role == "universe":
            with tarfile.open(path) as archive:
                assert set(archive.getnames()) == {"universe.json", "universe.bin"}
                sky = json.load(archive.extractfile("universe.json"))["spaces"]
        else:
            shutil.copyfile(path, head / (role + ".safetensors"))
    with safe_open(head / "lm_head.safetensors", framework="pt") as f:
        assert len(f.keys()) == 1 and f.get_tensor(f.keys()[0]).dtype == torch.bfloat16
    index = json.loads((head / "model.safetensors.index.json").read_bytes())["weight_map"]
    assert not any("layers.0." in k for k in index)
    assert sum("hyper_connection_mixer." in k for k in index) == (3 if layout == "hc" else 0)
    assert universe_cli(["--hf-model", str(head), "-o", str(tmp_path / "copy")]) == 0
    regenerated = load_hf_universes(head)
    assert {k: u.basis_id for k, u in regenerated.items()} == {
        k: v["basis_id"] for k, v in sky.items()
    }
    assert len(sky) == (1 if layout == "tied" else 2)
    capture(tmp_path, steps=1)
    manifest = tmp_path / "manifest.json"
    for mode, marker in [
        ("none", {}),
        ("auto", {"post_norm": True}),
        ("auto", {"residual_space": "after output HC mixer"}),
        ("auto", {}),
        ("rmsnorm", {"post_norm": True}),
    ]:
        manifest.write_text(
            json.dumps({**json.loads(manifest.read_bytes()), "device_info": marker})
        )
        doc, report = compile_raw_capture(
            tmp_path, hf_model=head, lens_norm=mode, universes=regenerated
        )
        apply_norm = mode == "rmsnorm" or (mode == "auto" and (layout != "hc" or not marker))
        assert report.lens_norm == ("rmsnorm" if apply_norm else "none")
        assert "lens_norm=" + report.lens_norm in report.summary()
        assert doc.tokens[0].output_token.token == "巴黎" and closure_error(doc) < 1e-12
        x = np.arange(1.0, 5.0)
        if apply_norm:
            x = x / np.sqrt(np.mean(x * x) + 1e-4)
            if layout != "hc":
                x = x * NORM.numpy()
        logits = HEAD.float().numpy() @ x
        assert doc.tokens[0].embedding.logit_lens.top_k[0].logit == pytest.approx(
            logits.max(), abs=1e-12
        )
    if layout == "hc":
        assert (
            compile_raw_capture(tmp_path, hf_model=root)[0].tokens[0].output_token.token == "巴黎"
        )
        result = subprocess.run(
            [
                cli.with_name("tokenorbit-compile"),
                tmp_path,
                "--hf-model",
                head,
                "--lens-norm",
                "none",
                "--validate-only",
            ],
            capture_output=True,
            check=True,
            text=True,
        )
        assert "lens_norm=none" in result.stdout


@pytest.fixture
def http(tmp_path):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            filename = self.path.rsplit("/", 1)[-1]
            path = tmp_path / "release" / filename
            if not path.is_file():
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Length", str(path.stat().st_size))
            self.end_headers()
            try:
                with path.open("rb") as f:
                    while data := f.read(1024):
                        self.wfile.write(data)
                        if filename == "slow":
                            time.sleep(0.012)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def client(tmp_path, http):
    hub = AssetHub(
        cache_dir=tmp_path / "cache",
        catalog_path=tmp_path / "catalog.json",
        refresh_url=http + "/latest.json",
    )
    return TestClient(create_app(asset_hub=hub))


def download(c, bundle, mirror=None):
    response = c.post(
        "/api/v1/catalog/download", json={"slug": "mini", "bundle": bundle, "mirror_prefix": mirror}
    )
    assert response.status_code == 202, response.text
    return response.json()


def wait(c, *, active=False):
    for _ in range(500):
        item = c.get("/api/v1/catalog").json()["downloads"][0]
        if active and item["status"] == "downloading" and 0 < item["percent"] < 100:
            return item
        if not active and item["status"] in ("failed", "complete", "cancelled"):
            return item
        time.sleep(0.01)
    pytest.fail(f"job did not settle: {item}")


def test_download_install_upgrade_delete_and_catalog(tmp_path, http):
    package(tmp_path, http)
    c = client(tmp_path, http)
    assert not c.post("/api/v1/catalog/refresh").json()["refreshed"]
    shutil.copyfile(tmp_path / "catalog.json", tmp_path / "release/latest.json")
    assert c.post("/api/v1/catalog/refresh", json={"mirror_prefix": http + "/mirror/"}).json()[
        "refreshed"
    ]
    assert (
        c.post(
            "/api/v1/catalog/download",
            json={"slug": "mini", "bundle": "universe", "mirror_prefix": "file:///wrong"},
        ).status_code
        == 422
    )
    assert (
        c.post(
            "/api/v1/catalog/download", json={"slug": "../bad", "bundle": "head_output"}
        ).status_code
        == 422
    )
    assert (
        c.get("/api/v1/local-traces", headers={"Origin": "https://invalid.example"}).status_code
        == 403
    )
    q = {"adapter": "catalog", "model_id": "Toy/Mini", "space": "output"}
    for bundle in ["head_output", "head_full", "universe"]:
        download(c, bundle, http + "/mirror")
        info = wait(c)
        assert info["status"] == "complete" and info["downloaded_bytes"] == info["total_bytes"]
        state = c.get("/api/v1/catalog").json()["models"][0]
        assert state["head_output_installed"]
        assert state["head_full_installed"] == (bundle != "head_output")
        assert state["universe_installed"] == (bundle == "universe")
        head = Path(state["local_head_path"])
        index = json.loads((head / "model.safetensors.index.json").read_bytes())["weight_map"]
        assert all((head / k).is_file() for k in index.values())
        assert "output" in load_hf_universes(head)
        if bundle == "head_output":
            assert c.get("/api/v1/universe/meta", params={**q, "space": "input"}).status_code == 400
            (tmp_path / "release/mini-lm-head.safetensors").unlink()
        for name in ["output"] if bundle == "head_output" else ["input", "output"]:
            meta = c.get("/api/v1/universe/meta", params={**q, "space": name}).json()
            assert meta["space"] == name
            data = c.get(
                "/api/v1/universe/binary", params={**q, "space": name, "basis_id": meta["basis_id"]}
            )
            assert decode_universe_pack(meta, data.content)["texts"][3] == "巴黎"
    assert c.delete("/api/v1/catalog/mini?bundle=head_full").status_code == 200
    assert c.get("/api/v1/universe/meta", params=q).status_code == 200
    assert c.delete("/api/v1/catalog/mini").status_code == 200
    assert c.get("/api/v1/universe/meta", params=q).status_code == 400
    assert not list((tmp_path / "cache/.downloads").iterdir())


@pytest.mark.parametrize("fault", ["checksum", "size", "traversal", "symlink", "cancel"])
def test_atomic_failure_and_cancellation(tmp_path, http, fault):
    model = package(tmp_path, http)
    asset = model.assets["universe"]
    path = tmp_path / "release/mini-universe.tar.gz"
    if fault in ("traversal", "symlink"):
        with tarfile.open(path, "w:gz") as tar:
            member = tarfile.TarInfo("../outside" if fault == "traversal" else "universe.json")
            if fault == "symlink":
                member.type = tarfile.SYMTYPE
                member.linkname = "../../outside"
            tar.addfile(member, io.BytesIO(b""))
    elif fault == "cancel":
        path = tmp_path / "release/slow"
        path.write_bytes(bytes(1024 * 200))
        asset.url = http + "/slow"
    asset.sha256 = (
        hashlib.sha256(path.read_bytes()).hexdigest() if fault != "checksum" else "0" * 64
    )
    asset.size_bytes = path.stat().st_size + (fault == "size")
    Catalog(version=1, models=[model]).write(tmp_path / "catalog.json")
    c = client(tmp_path, http)
    download(c, "universe")
    if fault == "cancel":
        progress = wait(c, active=True)
        assert progress["current_file"] == "slow" and progress["mb_per_second"] > 0
        assert c.delete("/api/v1/catalog/mini").status_code == 409
        assert c.post("/api/v1/catalog/cancel", json={"slug": "mini"}).status_code == 200
    result = wait(c)
    assert result["status"] == ("cancelled" if fault == "cancel" else "failed")
    if fault != "cancel":
        assert result["error"] == ("unsafe_archive" if fault in ("traversal", "symlink") else fault)
    assert not list((tmp_path / "cache/.downloads").iterdir())
    assert not (tmp_path / "cache/universes/mini").exists()
    assert not list(tmp_path.rglob("outside"))


def test_none_never_reads_separate_norm_shard(tmp_path):
    root = tmp_path / "model"
    weights(root, "sharded")
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    (root / index[PREFIX + "norm.weight"]).unlink()
    capture(tmp_path, steps=1)
    doc, report = compile_raw_capture(tmp_path, hf_model=root, lens_norm="none")
    assert report.norm_source == "bypass"
    assert doc.tokens[0].embedding.logit_lens.top_k[0].logit == pytest.approx(
        (HEAD.float().numpy() @ np.arange(1.0, 5.0)).max()
    )


def test_inconsistent_catalog_cannot_replace_installed_head(tmp_path, http):
    model = package(tmp_path, http)
    c = client(tmp_path, http)
    download(c, "head_output")
    assert wait(c)["status"] == "complete"
    first = tmp_path / "cache/heads/mini/model.safetensors.index.json"
    original = first.read_bytes()
    model.hidden_size += 1
    Catalog(version=1, models=[model]).write(tmp_path / "release/latest.json")
    assert c.post("/api/v1/catalog/refresh").json()["refreshed"]
    download(c, "head_full")
    assert wait(c)["error"] == "invalid_archive"
    assert first.read_bytes() == original
    assert not (first.parent / "embed_tokens.safetensors").exists()
    assert not list((tmp_path / "cache/.downloads").iterdir())


def test_private_long_trace_library(tmp_path, http):
    package(tmp_path, http)
    root = tmp_path / "cache/local-traces"
    folder = root / "demo"
    folder.mkdir(parents=True)
    capture(tmp_path, steps=1)
    spaces = load_hf_universes(tmp_path / "model")
    doc, _ = compile_raw_capture(tmp_path, hf_model=tmp_path / "model", universes=spaces)
    with tarfile.open(tmp_path / "release/mini-universe.tar.gz") as tar:
        tar.extractall(folder, filter="data")
    (folder / "trace.json").write_text(doc.model_dump_json())
    long = doc.model_dump(mode="json")
    long["tokens"] = [{**long["tokens"][0], "step_index": i} for i in range(1038)]
    (root / "long.json").write_text(json.dumps(long))
    (root / "invalid.json").write_text("not json")
    (root / "link.json").symlink_to(tmp_path / "manifest.json")
    c = client(tmp_path, http)
    traces = c.get("/api/v1/local-traces").json()["traces"]
    assert len(traces) == 2
    assert all(
        t["has_logit_lens"] and t["has_universe"] and t["catalog_slug"] == "mini" for t in traces
    )
    demo = next(t for t in traces if t["title"] == "demo")
    assert demo["has_local_universe"]
    assert (
        c.get("/api/v1/universe/meta", params={"adapter": "local", "model_id": demo["id"]}).json()[
            "vocab_size"
        ]
        == 8
    )
    item = next(t for t in traces if t["token_count"] == 1038)
    resp = c.get("/api/v1/local-traces/" + item["id"])
    assert resp.json() == long and resp.headers["cache-control"] == "private, no-store"
    assert c.get("/api/v1/local-traces/..%2Fmanifest.json").status_code == 404
    assert c.get("/api/v1/local-traces/manifest.json").status_code == 404


def test_frontend_long_trace_render_budget():
    node = shutil.which("node")
    if (
        not node
        or subprocess.check_output(
            [node, "-p", "process.allowedNodeEnvironmentFlags.has('--experimental-strip-types')"]
        ).strip()
        != b"true"
    ):
        pytest.skip("Node with native TypeScript support required")
    module = Path(__file__).resolve().parents[2] / "frontend/src/utils/tokenWindow.ts"
    checks = """
    import assert from "node:assert/strict";
    for (const length of [1, 12, 26, 48, 49, 50, 600, 1038, 1000000]) {
      for (const active of [0, Math.floor(length / 2), length - 1]) {
        const ids = ghostIndices(length, active);
        assert.equal(ids.length, Math.min(length-1, 48));
        assert.equal(new Set(ids).size, ids.length);
        assert(ids.every(i => i !== active && i >= 0 && i < length));
        if (active > 0) assert(ids.includes(active-1));
        if (active < length-1) assert(ids.includes(active+1));
        const {start, end} = tokenWindow(length, active);
        assert(start >= 0 && start <= active && end > active && end <= length && end-start <= 64);
      }
    }
    """
    subprocess.run(
        [
            node,
            "--experimental-strip-types",
            "--input-type=module",
            "-e",
            "import { ghostIndices, tokenWindow } from "
            + json.dumps(module.as_uri())
            + ";"
            + checks,
        ],
        check=True,
    )
