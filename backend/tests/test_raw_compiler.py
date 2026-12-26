"""End-to-end tests use local files only, including a real C++17 producer."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from core.raw_compiler import closure_error, compile_raw_capture, load_raw_capture, main
from core.schema import TraceDocument

SKILL = Path(__file__).resolve().parents[2] / "skills" / "tokenorbit-trace-export"


def capture(root: Path, *, steps=2, dtype="f32", order="little", quant=None):
    manifest = {
        "raw_schema_version": "1.0.0",
        "model": {"name": "mini", "hidden_size": 4, "num_layers": 1, "vocab_size": 8},
        "default_dtype": dtype,
        "endianness": order,
        "prompt": "Hi",
        "prompt_tokens": [{"token_id": 1, "token": "Hi"}],
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    codes = {
        "f32": "f4",
        "f16": "f2",
        "bf16": "u2",
        "int8": "i1",
        "uint8": "u1",
        "int16": "i2",
        "uint16": "u2",
    }
    disk = np.dtype(("<" if order == "little" else ">") + codes[dtype])
    rows = []
    with (root / "tensors.bin").open("wb") as f:

        def write(values):
            data = np.array(values + [7, 11], dtype=np.float32)
            if dtype == "bf16":
                data = data.view(np.uint32) >> 16
            data = data.astype(disk)
            ref = {"offset": f.tell(), "nbytes": data.nbytes, "padded_dim": 6}
            if quant:
                ref["quant"] = quant
            f.write(data.tobytes())
            return ref

        for i in range(steps):
            rows.append(
                {
                    "step_index": i,
                    "token_id": 3 + i,
                    "token": None,
                    "h_0": write([1, 2, 3, 4]),
                    "layers": [
                        {
                            "layer_idx": 0,
                            "h_after_attn": write([3, 1, 5, 6]),
                            "h_after_ffn": write([2, 2, 7, 9]),
                        }
                    ],
                }
            )
    save_rows(root, rows)
    return rows


def save_rows(root, rows):
    (root / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_cpp17_writer_cli_and_l2_closure(tmp_path):
    cpp = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if not cpp:
        pytest.skip("a C++17 compiler is required to run the native producer")
    src = tmp_path / "produce.cpp"
    src.write_text(r"""
#include "tokenorbit_raw_writer.h"
#include <cstdlib>
using namespace tokenorbit;
int main(int argc, char** argv) {
    if (argc != 2) return 1;
    Writer w(argv[1], manifest("edge", 4, 1, 8, "hello\n\"world\"",
                               R"({"arch":"arm64","accelerator":"HTP"})"));
    if (!w.good()) return 2;
    float start[] = {1, -2, 0, 4};
    std::uint16_t attn[] = {0x4000, 0xbf80, 0x3f00, 0x4080};
    std::uint16_t ffn[] = {1008, 996, 1004, 1012, 65535, 0, 1, 2};
    std::int8_t shared[] = {1, -1, 0, -2};
    std::uint16_t ple[] = {0x3800, 0, 0xbc00, 0x3c00};
    for (int i = 0; i < 2; ++i) {
        auto h0 = w.put(start, DType::f32, 4);
        auto a = w.put(attn, DType::bf16, 4);
        auto f = w.put(ffn, DType::uint16, 8, 0.25, 1000);
        auto s = w.put(shared, DType::int8, 4, 0.25, 0);
        auto p = w.put(ple, DType::f16, 4);
        Layer layer{a, f, R"("attn_type":"qsa","moe":{"top_experts":[{"id":2,"weight":1.0}],"delta_shared":)"
            + s + R"(},"delta_ple":)" + p};
        if (!w.step(3+i, h0, {layer}, i ? "!" : " hi")) return 3;
    }
    // Bypass stream destructors. Both steps must already be visible to the host.
    std::_Exit(0);
}
""")
    binary = tmp_path / "produce"
    subprocess.run(
        [
            cpp,
            "-std=c++17",
            "-pedantic",
            "-Werror",
            "-Wall",
            "-Wextra",
            "-I",
            str(SKILL / "references"),
            str(src),
            "-o",
            str(binary),
        ],
        check=True,
    )
    subprocess.run([binary, tmp_path], check=True)
    assert subprocess.run([binary, tmp_path], check=False).returncode == 2
    raw, report = load_raw_capture(tmp_path)
    assert raw.prompt == 'hello\n"world"' and raw.generated_text == " hi!"
    assert report.level == "L2" and report.tokens == 2
    assert report.dtypes == ["bf16", "f16", "f32", "int8", "uint16"]
    layer = raw.tokens[0].layers[0]
    np.testing.assert_array_equal(layer.h_after_attn, [2, -1, 0.5, 4])
    np.testing.assert_array_equal(layer.h_after_ffn, [2, -1, 1, 3])
    np.testing.assert_array_equal(layer.h_out, [2.5, -1, 0, 4])
    np.testing.assert_array_equal(layer.moe.delta_routed, [-0.25, 0.25, 0.5, -0.5])
    assert raw.model.ple_layers == [0] and raw.model.is_moe
    out = tmp_path / "compiled.json"
    result = subprocess.run(
        ["tokenorbit-compile", tmp_path, "--output", out],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "L2" in result.stdout and "NaN/Inf=0" in result.stdout
    doc = TraceDocument.model_validate_json(out.read_bytes(), strict=True)
    assert doc.schema_version == "1.0.0" and closure_error(doc) < 1e-12
    for view in doc.tokens[0].projections.values():
        x = view.layers[0]
        assert x.moe and x.delta_ple_3d is not None
        np.testing.assert_allclose(
            np.add(x.moe.shared_delta_3d, x.moe.routed_delta_3d), x.delta_ffn_3d, atol=1e-12, rtol=0
        )


@pytest.mark.parametrize("dtype", ["f32", "f16", "bf16", "int8", "uint8", "int16", "uint16"])
@pytest.mark.parametrize("order", ["little", "big"])
def test_binary_decoding(tmp_path, dtype, order):
    q = {"scale": 0.125, "zero_point": 2.5} if "int" in dtype else None
    capture(tmp_path, steps=1, dtype=dtype, order=order, quant=q)
    raw, report = load_raw_capture(tmp_path)
    expected = np.arange(1, 5)
    if q:
        expected = (expected - 2.5) * 0.125
    assert report.dtypes == [dtype]
    np.testing.assert_array_equal(raw.tokens[0].h_0, expected)


def test_l0_defaults_null_tokens_and_projection_override(tmp_path):
    capture(tmp_path)
    doc, report = compile_raw_capture(tmp_path)
    assert doc.default_projection == "global_pca"
    assert report.level == "L0" and report.max_closure_error < 1e-12
    assert doc.tokens[0].output_token.token == "#3"
    assert doc.tokens[1].input_token == doc.tokens[0].output_token
    assert doc.tokens[0].output_prob == 0
    for t in doc.tokens:
        view = t.projections["semantic_target"]
        assert view.metadata.axis_labels == ("Start (h0)", "Final (hL) ⊥", "Midpoint ⊥")
        assert view.metadata.orthonormality_error < 1e-12
        assert not view.anchors
        np.testing.assert_allclose(view.h0_3d, [1, 0, 0], atol=1e-12)
        assert abs(view.final_3d[-1]) < 1e-12
        for s in (t.embedding, *t.layers):
            assert s.logit_lens.model_dump() == {"top_k": [], "entropy": 0.0}
    for norm in ("rms_norm", "none"):
        doc2, r = compile_raw_capture(tmp_path, normalization=norm, default_projection="layer_pca")
        assert doc2.default_projection == "layer_pca" and r.max_closure_error < 1e-12


@pytest.mark.parametrize("file,cut", [("steps.jsonl", 10), ("tensors.bin", 1), ("tensors.bin", 80)])
def test_crash_prefix_recovery(tmp_path, file, cut):
    rows = capture(tmp_path, steps=3)
    for i in (1, 2):
        rows[i]["input_token"] = {"token_id": rows[i - 1]["token_id"]}
    save_rows(tmp_path, rows)
    full, _ = load_raw_capture(tmp_path)
    p = tmp_path / file
    p.write_bytes(p.read_bytes()[:-cut])
    prefix, report = load_raw_capture(tmp_path)
    expected = 1 if cut == 80 else 2
    assert report.skipped_lines == 3 - expected and report.warnings
    assert len(prefix.tokens) == expected
    for a, b in zip(full.tokens, prefix.tokens):
        np.testing.assert_array_equal(a.all_states(), b.all_states())
    with pytest.raises(ValueError, match="steps.jsonl"):
        compile_raw_capture(tmp_path, allow_partial=False)


def test_corruption_is_not_a_truncated_tail(tmp_path):
    rows = capture(tmp_path)
    rows[0]["h_0"]["offset"] += 300
    save_rows(tmp_path, rows)
    with pytest.raises(ValueError, match="not a truncated tail"):
        load_raw_capture(tmp_path)
    save_rows(tmp_path, rows[1:])
    with pytest.raises(ValueError, match="step_index"):
        load_raw_capture(tmp_path)
    capture(tmp_path)
    with (tmp_path / "steps.jsonl").open("ab") as f:
        f.write(b"invalid JSON\n")
    with pytest.raises(ValueError, match="steps.jsonl:3"):
        load_raw_capture(tmp_path)


def test_npy_deltas_ple_and_conservation(tmp_path):
    rows = capture(tmp_path, steps=1)
    layer = rows[0]["layers"][0]
    np.save(tmp_path / "delta.npy", np.array([2, -1, 2, 2], dtype=">f2"))
    layer["delta_attn"] = {"file": "delta.npy"}
    layer["h_out"] = rows[0]["h_0"]
    layer["moe"] = {"delta_shared": rows[0]["h_0"], "top_experts": [{"id": 0, "weight": 1.0}]}
    save_rows(tmp_path, rows)
    doc, report = compile_raw_capture(tmp_path)
    assert report.max_residual_error == 0 and doc.model.has_ple and doc.model.is_moe
    layer["moe"]["delta_routed"] = rows[0]["h_0"]
    save_rows(tmp_path, rows)
    with pytest.raises(ValueError, match="delta_routed: residual error"):
        load_raw_capture(tmp_path)
    del layer["moe"]
    np.save(tmp_path / "delta.npy", np.array([2.0005, -1, 2, 2], dtype="f4"))
    save_rows(tmp_path, rows)
    doc, report = compile_raw_capture(tmp_path, normalization="none")
    assert report.max_residual_error == pytest.approx(0.0005, abs=1e-7)
    assert report.max_closure_error < 1e-12
    with pytest.raises(ValueError, match="layer 0: h_after_attn: residual error"):
        compile_raw_capture(tmp_path, residual_tol=1e-4)
    del layer["h_after_attn"]
    layer["delta_ffn"] = layer.pop("h_after_ffn")
    save_rows(tmp_path, rows)
    raw, _ = load_raw_capture(tmp_path)
    np.testing.assert_allclose(raw.tokens[0].layers[0].h_after_ffn, [5.0005, 3, 12, 15])
    layer["delta_attn"] = {"file": "../delta.npy"}
    save_rows(tmp_path, rows)
    with pytest.raises(ValueError, match="within the capture"):
        load_raw_capture(tmp_path)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_and_validation_only(tmp_path, bad, capsys):
    capture(tmp_path)
    output = tmp_path / "skip.json"
    args = [str(tmp_path), "--validate-only", "-o", str(output)]
    assert main(args) == 0 and not output.exists()
    with (tmp_path / "tensors.bin").open("r+b") as f:
        f.seek(96)
        f.write(np.array([bad], dtype="<f4").tobytes())
    assert main(args) == 1
    error = capsys.readouterr().err
    assert "steps.jsonl:2" in error and "layer 0: h_after_attn[0]: NaN/Inf" in error


@pytest.mark.parametrize(
    ("change", "error"),
    [
        ({"padded_dim": 2}, "padded_dim"),
        ({"nbytes": 16}, "nbytes"),
        ({"dtype": "uint16", "nbytes": 12}, "requires quant"),
        ({"quant": {"scale": 0, "zero_point": 0}}, "scale"),
        ({"dtype": "float64"}, "dtype"),
    ],
)
def test_invalid_references(tmp_path, change, error):
    rows = capture(tmp_path)
    rows[-1]["h_0"].update(change)
    save_rows(tmp_path, rows)
    with pytest.raises(ValueError, match=error):
        compile_raw_capture(tmp_path)


@pytest.mark.parametrize("layout", ["sharded", "tied", "pytorch"])
def test_offline_targeted_lens(tmp_path, layout):
    import torch
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    capture(tmp_path, steps=1)
    model = tmp_path / "mini"
    model.mkdir()
    tokenizer = Tokenizer(WordLevel({str(i): i for i in range(8)}, unk_token="0"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(model)
    config = {
        "model_type": "qwen2",
        "hidden_size": 4,
        "vocab_size": 8,
        "rms_norm_eps": 0.01,
        "tie_word_embeddings": layout == "tied",
    }
    (model / "config.json").write_text(json.dumps(config))
    norm = torch.tensor([1.5, 1, 2.5, 1.25])
    head = torch.eye(8, 4) + torch.arange(32).reshape(8, 4) / 64
    if layout == "sharded":
        save_file({"model.norm.weight": norm}, model / "norm.safetensors")
        save_file({"lm_head.weight": head}, model / "head.safetensors")
        (model / "backbone.safetensors").write_bytes(b"must never be opened by the compiler")
        index = {
            "weight_map": {
                "model.norm.weight": "norm.safetensors",
                "lm_head.weight": "head.safetensors",
                "model.layers.0.mlp.weight": "backbone.safetensors",
            }
        }
        (model / "model.safetensors.index.json").write_text(json.dumps(index))
    elif layout == "tied":
        save_file(
            {"model.norm.weight": norm, "model.embed_tokens.weight": head},
            model / "model.safetensors",
        )
    else:
        torch.save({"model.norm.weight": norm, "lm_head.weight": head}, model / "pytorch_model.bin")
    if layout == "tied":
        manifest = tmp_path / "manifest.json"
        info = json.loads(manifest.read_text())
        del info["prompt_tokens"]
        info["prompt"] = "5"
        manifest.write_text(json.dumps(info))
    l0, _ = compile_raw_capture(tmp_path, tokenizer=model)
    if layout == "tied":
        assert l0.tokens[0].input_token.token_id == 5
    assert l0.tokens[0].output_token.token == "3" and l0.default_projection == "global_pca"
    doc, report = compile_raw_capture(tmp_path, hf_model=model)
    assert report.level == "L1" and report.has_lens
    assert doc.default_projection == "semantic_target"
    t = doc.tokens[0]
    assert t.output_token.token == "3"
    for state, vector in [
        (t.embedding, np.arange(1.0, 5.0)),
        (t.layers[-1], np.array([2.0, 2, 7, 9])),
    ]:
        x = vector * norm.numpy() / np.sqrt(np.mean(vector**2) + 0.01)
        logits = head.numpy() @ x
        probs = np.exp(logits) / np.exp(logits).sum()
        ranking = np.argsort(-probs)
        lens = state.logit_lens
        assert [p.token_id for p in lens.top_k] == ranking[:5].tolist()
        np.testing.assert_allclose(
            [p.prob for p in lens.top_k], probs[ranking[:5]], atol=1e-12, rtol=0
        )
        assert lens.entropy == pytest.approx(-(probs * np.log(probs)).sum(), abs=1e-12)
    assert t.output_prob == pytest.approx(probs[3], abs=1e-12)
    view = t.projections["semantic_target"]
    assert [a.token_id for a in view.anchors[1:]] == ranking[:6].tolist()
    assert view.anchors[1].raw_norm == pytest.approx(np.linalg.norm(head[ranking[0]].numpy()))
    assert abs(view.anchors[1].position_3d[2]) < 1e-12
    assert report.max_closure_error < 1e-12


def test_native_l1_and_skill_cli(tmp_path):
    rows = capture(tmp_path, steps=1)
    predictions = [
        {"token_id": 4, "token": "word", "prob": 0.75},
        {"token_id": 3, "token": "other", "prob": 0.25},
    ]
    rows[0]["logit_lens"] = [{"top_k": predictions, "entropy": 0.562335}] * 2
    rows[0]["top_candidates"] = [
        {**predictions[0], "unembedding": rows[0]["layers"][0]["h_after_attn"]},
        {**predictions[1], "unembedding": rows[0]["layers"][0]["h_after_ffn"]},
    ]
    save_rows(tmp_path, rows)
    out = tmp_path / "result.json"
    script = SKILL / "scripts" / "compile_and_verify.py"
    args = [sys.executable, str(script), str(tmp_path), "-o", str(out), "--no-allow-partial"]
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    assert "PASS" in result.stdout and "L1" in result.stdout
    doc = TraceDocument.model_validate_json(out.read_bytes(), strict=True)
    assert doc.default_projection == "semantic_target" and doc.tokens[0].output_prob == 0.25
    assert doc.generated_text == "other"
    assert doc.tokens[0].projections["global_pca"].anchors[1].token == "word"
    rows[0]["top_candidates"][0]["token_id"] = 2
    save_rows(tmp_path, rows)
    error = subprocess.run(args, capture_output=True, text=True, check=False)
    assert error.returncode != 0 and "steps.jsonl:1" in error.stderr
    assert "top_candidates[0]" in error.stderr
    assert TraceDocument.model_validate_json(out.read_bytes()) == doc


def test_npy_only_and_degenerate_geometry(tmp_path):
    rows = capture(tmp_path, steps=1)
    (tmp_path / "tensors.bin").unlink()
    np.save(tmp_path / "zero.npy", np.zeros(4, dtype=">u2"))
    zero = {"file": "zero.npy", "dtype": "bf16"}
    rows[0]["h_0"] = rows[0]["layers"][0]["h_after_attn"] = rows[0]["layers"][0]["h_after_ffn"] = (
        zero
    )
    save_rows(tmp_path, rows)
    doc, report = compile_raw_capture(tmp_path)
    assert report.dtypes == ["bf16"]
    for view in doc.tokens[0].projections.values():
        assert view.h0_3d == (0, 0, 0)
        assert view.metadata.orthonormality_error == 0
    np.save(tmp_path / "zero.npy", np.zeros(3, dtype=">u2"))
    with pytest.raises(ValueError, match="expected .npy shape"):
        compile_raw_capture(tmp_path)


def test_strict_metadata_and_uncommitted_bytes(tmp_path):
    rows = capture(tmp_path, steps=1)
    with (tmp_path / "tensors.bin").open("ab") as buf:
        buf.write(b"next token")
    doc, report = compile_raw_capture(tmp_path)
    assert len(doc.tokens) == 1 and "trailing bytes" in report.warnings[-1]
    with pytest.raises(ValueError, match="trailing bytes"):
        compile_raw_capture(tmp_path, allow_partial=False)
    rows[0]["token_id"] = 8
    save_rows(tmp_path, rows)
    with pytest.raises(ValueError, match="outside vocabulary"):
        load_raw_capture(tmp_path)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["raw_schema_version"] = "2.0.0"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="raw_schema_version"):
        load_raw_capture(tmp_path)


def test_layer_norm_bias_and_mismatched_head(tmp_path):
    import torch
    from safetensors.torch import save_file

    capture(tmp_path, steps=1)
    model = tmp_path / "layer-norm-model"
    model.mkdir()
    norm = torch.tensor([1.0, 2.0, 3.0, 4.0])
    bias = torch.tensor([-1.0, 0.0, 2.0, 1.0])
    head = torch.eye(8, 4)
    out_bias = torch.arange(8).float()
    weights = {
        "transformer.ln_f.weight": norm,
        "transformer.ln_f.bias": bias,
        "lm_head.weight": head,
        "lm_head.bias": out_bias,
    }
    save_file(weights, model / "model.safetensors")
    doc, _ = compile_raw_capture(tmp_path, hf_model=model)
    y = torch.nn.functional.layer_norm(
        torch.tensor([2.0, 2.0, 7.0, 9.0], dtype=torch.float64), (4,), norm.double(), bias.double()
    )
    expected = torch.softmax(head.double() @ y + out_bias, dim=-1)
    assert doc.tokens[0].output_prob == pytest.approx(float(expected[3]), abs=1e-12)
    weights["lm_head.weight"] = torch.eye(8, 3)
    save_file(weights, model / "model.safetensors")
    with pytest.raises(ValueError, match="model mismatch"):
        compile_raw_capture(tmp_path, hf_model=model)
