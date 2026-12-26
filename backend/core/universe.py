"""A single linear frame for the vocabulary, residual states and displacements.

Sampling follows fitting on the entire vocabulary, so adding more stars never
changes a single coordinate or moves the residual stream.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import numpy as np

from .projector import LinearProjector, gram_schmidt_orthonormalize
from .raw_lens import Checkpoint, tokenizer_root
from .schema import (
    NormalizationMode,
    RawTokenTrace,
    TraceDocument,
    UniverseProjectionView,
)

Space = Literal["output", "input"]
CATEGORIES = ("cjk", "latin", "digit", "code", "special", "other")
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff\uac00-\ud7af\U00020000-\U000323af]")
_LATIN = re.compile(r"[a-zA-ZÀ-ÖØ-öø-ÿĀ-ſ]")
_SPECIAL = re.compile(
    r"^(?:<\|.*\|>|</?s>|<(?:pad|unk|bos|eos|extra_id_\d+)>|\[(?:PAD|CLS|SEP|MASK|UNK)\])$"
)


def classify_token_category(token: str, *, special: bool = False) -> int:
    text = token.removeprefix("Ġ").removeprefix("▁").strip()
    if special or _SPECIAL.fullmatch(text):
        return 4
    if _CJK.search(text):
        return 0
    if text.isdecimal():
        return 2
    if _LATIN.search(text):
        return 1
    return 3 if text.isascii() else 5


def _prepare(matrix: np.ndarray, mode: NormalizationMode, *, copy: bool):
    x = np.array(matrix, dtype="f4", order="C", copy=True) if copy else matrix
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 3:
        raise ValueError(f"Expected nonempty (vocab, hidden >= 3) weights, got {x.shape}")
    norms = np.sqrt(np.einsum("ij,ij->i", x, x, dtype="f8"))
    if not np.isfinite(norms).all():
        raise ValueError("Non-finite embedding weight")
    if mode == "unit_sphere":
        x /= np.where(norms > 1e-8, norms, np.inf).astype("f4")[:, None]
    elif mode == "rms_norm":
        x /= np.sqrt(norms**2 / x.shape[1] + 1e-8).astype("f4")[:, None]
    elif mode != "none":
        raise ValueError("Invalid normalization")
    return x, norms.astype("f4")


def _fit(x: np.ndarray, mode: NormalizationMode, n_iter: int, seed: int) -> LinearProjector:
    """Halko randomized SVD on X.T. Only large multiplies use float32.
    Center the owned work buffer in place and keep the mean for point projection.
    """
    n, d = x.shape
    mu = x.mean(axis=0, dtype="f8")
    x -= mu.astype("f4")
    k = min(12, d, n)
    omega = np.random.default_rng(seed).standard_normal((n, k), dtype="f4")
    q = np.linalg.qr((x.T @ omega).astype("f8"))[0]
    for _ in range(n_iter):
        y = x @ q.astype("f4")
        q = np.linalg.qr((x.T @ y).astype("f8"))[0]
    y = (x @ q.astype("f4")).astype("f8")
    values, rotation = np.linalg.eigh(y.T @ y)
    basis = gram_schmidt_orthonormalize((q @ rotation[:, ::-1]).T[:3], dim=d)
    for v in basis:
        if v[np.argmax(np.abs(v))] < 0:
            v *= -1
    total = float(np.einsum("ij,ij->", x, x, dtype="f8"))
    ratios = np.zeros(3)
    if total > 0:
        ratios[: min(3, k)] = np.maximum(0, values[::-1][:3]) / total
    return LinearProjector(
        mode="global_pca",
        basis=basis,
        normalization=mode,
        origin=mu,
        axis_labels=("Vocabulary PC1", "Vocabulary PC2", "Vocabulary PC3"),
        explained_variance_ratio=tuple(map(float, ratios)),
    )


def fit_randomized_pca_3d(
    matrix: np.ndarray,
    *,
    normalization: NormalizationMode = "unit_sphere",
    n_iter: int = 4,
    seed: int = 42,
) -> LinearProjector:
    """Fit a deterministic projector without mutating caller weights."""
    if n_iter < 0:
        raise ValueError("n_iter must be nonnegative")
    return _fit(_prepare(matrix, normalization, copy=True)[0], normalization, n_iter, seed)


def _basis_bytes(p: LinearProjector) -> bytes:
    return np.vstack([p.basis, p.origin]).astype("<f8").tobytes()


def _basis_id(p: LinearProjector) -> str:
    return hashlib.sha256(p.normalization.encode() + _basis_bytes(p)).hexdigest()


def restore_projector(meta: dict) -> LinearProjector:
    """Reuse the exact vocabulary frame across BLAS implementations."""
    rows = np.frombuffer(base64.b64decode(meta["basis_f64"], validate=True), "<f8").reshape(4, -1)
    p = LinearProjector(
        mode="global_pca",
        basis=rows[:3],
        origin=rows[3],
        normalization=meta["normalization"],
        axis_labels=tuple(meta["axis_labels"]),
        explained_variance_ratio=tuple(meta["explained_variance_ratio"]),
    )
    if (
        not np.isfinite(rows).all()
        or p.orthonormality_err >= 1e-12
        or _basis_id(p) != meta["basis_id"]
    ):
        raise ValueError("Invalid universe basis")
    return p


@dataclass(eq=False)
class Universe:
    projector: LinearProjector
    positions: np.ndarray
    norms: np.ndarray
    categories: np.ndarray
    texts: list[str]
    space: Space
    is_tied: bool
    weights_id: str = ""

    @property
    def basis_id(self) -> str:
        return _basis_id(self.projector)

    def project(self, token: RawTokenTrace) -> UniverseProjectionView:
        view = self.projector.project_token_trajectory(token, [])
        return UniverseProjectionView(**view.__dict__, basis_id=self.basis_id)


def project_universes(token: RawTokenTrace, spaces: dict[Space, Universe] | None):
    return {name: u.project(token) for name, u in spaces.items()} if spaces else None


def trace_ids(doc: TraceDocument) -> set[int]:
    ids = {ref.token_id for ref in doc.prompt_tokens}
    for t in doc.tokens:
        ids.update((t.input_token.token_id, t.output_token.token_id))
        for state in [t.embedding, *t.layers]:
            ids.update(e.token_id for e in state.logit_lens.top_k)
        for view in t.projections.values():
            ids.update(a.token_id for a in view.anchors)
    return ids


def _sample(categories: np.ndarray, limit: int, retain: set[int]) -> np.ndarray:
    n = len(categories)
    if limit < 0 or any(i < 0 or i >= n for i in retain):
        raise ValueError("Invalid point limit or trace token outside vocabulary")
    if not limit or limit >= n:
        return np.arange(n, dtype="<u4")
    if len(retain) > limit:
        raise ValueError(f"--max-points must be at least {len(retain)} to retain all trace tokens")
    selected = np.zeros(n, bool)
    selected[list(retain)] = True
    rng = np.random.default_rng(42)
    quota = min(48, (limit - len(retain)) // 6)
    for c in range(6):
        group = np.flatnonzero((categories == c) & ~selected)
        selected[rng.permutation(group)[:quota]] = True
    selected[
        rng.choice(np.flatnonzero(~selected), size=limit - int(selected.sum()), replace=False)
    ] = True
    return np.flatnonzero(selected).astype("<u4")


def _planes(a: np.ndarray) -> bytes:
    return np.ascontiguousarray(a).view("u1").reshape(len(a), -1).T.tobytes()


def _magnitude_prediction(norms: np.ndarray, start: float, gain: float) -> np.ndarray:
    # A linear estimate from the raw norm is cheap to reproduce exactly in
    # JS. Store the uint8 difference so gzip sees small, repeated residuals.
    return np.clip((norms.astype("f8") - start) * gain, 0, 255).astype("u1")


def encode_universe_pack(
    u: Universe, max_points: int = 0, retain: set[int] | None = None
) -> tuple[dict, bytes]:
    """Byte-shuffle fixed-width columns, gzip, preserve real IDs and raw L2 norms."""
    ids = _sample(u.categories, max_points, retain or set())
    cat = u.categories[ids]
    norms = u.norms[ids].astype("<f4")
    scale = float(np.float32(max(float(np.abs(u.positions).max()) / 32767, 1 / 16384)))
    coords = np.rint(u.positions[ids] / scale).clip(-32767, 32767).astype("<i2")
    brightness = np.log1p(u.norms.astype("<f4"))
    lo, hi = np.quantile(brightness, [0.01, 0.99])
    mag = (np.clip((brightness[ids] - lo) / max(hi - lo, 1e-10), 0, 1) * 255).astype("u1")
    start = float(np.expm1(lo))
    gain = float(255 / max(np.expm1(hi) - start, 1e-10))
    encoded_mag = mag - _magnitude_prediction(norms, start, gain)
    text = "\0".join(
        "\x01#"
        if u.texts[i].startswith("#") and u.texts[i] == f"#{i}"
        else u.texts[i].replace("\x01", "\x01\x01").replace("\0", "\x010")
        for i in ids
    )
    raw = b"".join(
        (
            _planes(coords),
            cat.tobytes(),
            encoded_mag.tobytes(),
            _planes(ids),
            _planes(norms),
            text.encode("utf-8"),
        )
    )
    binary = gzip.compress(raw, compresslevel=7, mtime=0)
    p = u.projector
    meta = {
        "version": 1,
        "space": u.space,
        "vocab_size": len(u.texts),
        "rendered_count": len(ids),
        "is_full_vocab": len(ids) == len(u.texts),
        "is_tied": u.is_tied,
        "pos_scale": scale,
        "magnitude_predictor": [start, gain],
        "normalization": p.normalization,
        "explained_variance_ratio": p.explained_variance_ratio,
        "orthonormality_error": p.orthonormality_err,
        "axis_labels": p.axis_labels,
        "category_counts": np.bincount(cat, minlength=6).tolist(),
        "basis_f64": base64.b64encode(_basis_bytes(p)).decode("ascii"),
        "basis_id": u.basis_id,
        "weights_id": u.weights_id,
        "length": len(binary),
        "payload_sha256": hashlib.sha256(binary).hexdigest(),
        "radius": float(np.quantile(np.linalg.norm(u.positions, axis=1), 0.985)) or 1.0,
    }
    return meta, binary


def decode_universe_pack(meta: dict, binary: bytes) -> dict:
    n = meta["rendered_count"]
    if (
        len(binary) != meta["length"]
        or hashlib.sha256(binary).hexdigest() != meta["payload_sha256"]
    ):
        raise ValueError("Universe binary does not match its metadata")
    raw = gzip.decompress(binary)

    def read(offset, width, dtype):
        data = np.frombuffer(raw, "u1", n * width, offset=offset * n)
        return np.ascontiguousarray(data.reshape(width, n).T).view(dtype)

    ids = read(8, 4, "<u4").ravel()
    norms = read(12, 4, "<f4").ravel()
    texts = raw[16 * n :].decode("utf-8").split("\0")
    if len(texts) != n:
        raise ValueError("Invalid universe token table")
    for i, text in enumerate(texts):
        if text == "\x01#":
            texts[i] = f"#{ids[i]}"
        elif "\x01" in text:
            texts[i] = re.sub("\x01(.)", lambda m: "\0" if m[1] == "0" else "\x01", text)
    mag = np.frombuffer(raw, "u1", n, 7 * n) + _magnitude_prediction(
        norms, *meta["magnitude_predictor"]
    )
    return {
        "positions": read(0, 6, "<i2") * meta["pos_scale"],
        "categories": np.frombuffer(raw, "u1", n, 6 * n),
        "magnitude": mag,
        "token_ids": ids,
        "norms": norms,
        "texts": texts,
    }


def write_universe_pack(
    prefix: Path, spaces: dict[Space, Universe], max_points: int = 0, retain: set[int] | None = None
) -> None:
    """One independently decompressible member per distinct embedding space."""
    prefix.parent.mkdir(parents=True, exist_ok=True)
    info = {}
    # Stage both files first. Validation failures (e.g. too small a sample)
    # must not truncate a working map from an earlier compilation.
    with TemporaryDirectory(dir=prefix.parent) as staging:
        data_path = Path(staging) / "stars.bin"
        index_path = Path(staging) / "index.json"
        with data_path.open("wb") as f:
            for name, universe in spaces.items():
                meta, data = encode_universe_pack(universe, max_points, retain)
                info[name] = {**meta, "offset": f.tell()}
                f.write(data)
        index_path.write_text(
            json.dumps({"version": 1, "spaces": info}, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8",
        )
        data_path.replace(str(prefix) + ".universe.bin")
        index_path.replace(str(prefix) + ".universe.json")


def _lexicon(tokenizer, size: int) -> tuple[list[str], np.ndarray]:
    # Batch in Rust when available. Reserved/padded rows retain their real IDs.
    fast = getattr(tokenizer, "backend_tokenizer", tokenizer)
    special = set(getattr(tokenizer, "all_special_ids", []))
    if hasattr(fast, "get_added_tokens_decoder"):
        special.update(i for i, t in fast.get_added_tokens_decoder().items() if t.special)
    if hasattr(fast, "decode_batch"):
        texts = fast.decode_batch([[i] for i in range(size)], skip_special_tokens=False)
    else:
        texts = [tokenizer.decode([i], skip_special_tokens=False) for i in range(size)]
    cats = np.empty(size, "u1")
    for i, text in enumerate(texts):
        if not text:
            texts[i] = f"#{i}"
            special.add(i)
        elif "\ufffd" in text and hasattr(fast, "id_to_token"):
            # Distinguish BPE fragments which are not standalone UTF-8 words.
            texts[i] = fast.id_to_token(i) or text
        cats[i] = classify_token_category(texts[i], special=i in special)
    return texts, cats


def build_weight_universes(
    weights: dict,
    tokenizer,
    normalization: NormalizationMode = "unit_sphere",
    pinned: dict | None = None,
) -> dict[Space, Universe]:
    """Consume just the selected torch tensors, discarding each float32 copy after PCA."""
    import torch

    tied = "output" not in weights
    shape = weights["input" if tied else "output"].shape
    if len(shape) != 2:
        raise ValueError("Expected an embedding matrix")
    texts, cats = _lexicon(tokenizer, shape[0])
    result = {}
    for name in ["output"] if tied or "input" not in weights else ["output", "input"]:
        tensor = weights["input" if tied else name].detach().cpu().contiguous()
        if tensor.shape != shape:
            raise ValueError("Input/output vocabulary weight dimensions differ")
        digest = hashlib.sha256(tensor.view(torch.uint8).numpy()).hexdigest()
        x = tensor.to(dtype=torch.float32, copy=True).numpy()
        x, norms = _prepare(x, normalization, copy=False)
        saved = (pinned or {}).get(name)
        if saved and saved["weights_id"] == digest and saved["normalization"] == normalization:
            p = restore_projector(saved)
            x -= p.origin.astype("f4")
        else:
            p = _fit(x, normalization, 4, 42)
        result[name] = Universe(
            p, x @ p.basis.astype("f4").T, norms, cats, texts, name, tied, digest
        )
        del x
    return result


def load_hf_universes(
    source: str | Path,
    normalization: NormalizationMode = "unit_sphere",
    *,
    pinned: dict | None = None,
) -> dict[Space, Universe]:
    """Read only the local embedding/head shard(s) and tokenizer, never load a backbone."""
    path = Path(source).expanduser()
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        try:
            path = Path(snapshot_download(str(source), local_files_only=True))
        except Exception as exc:
            raise ValueError(f"No local HF snapshot for {source}") from exc
    cfg = path / "config.json"
    config = json.loads(cfg.read_text(encoding="utf-8")) if cfg.is_file() else {}
    weights, _ = Checkpoint(str(path)).tensors(
        config.get("text_config", config), vocabulary_only=True
    )
    # Release heads pin their own frame across different BLAS implementations.
    if (path / "universe-bases.json").is_file():
        pinned = json.loads((path / "universe-bases.json").read_text(encoding="utf-8"))
    path = tokenizer_root(path)
    if (path / "tokenizer.json").is_file():
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    else:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
    return build_weight_universes(weights, tokenizer, normalization, pinned)


def mock_universes(
    adapter: str = "mock_qwen4",
    *,
    seed: int = 42,
    prompt: str | None = None,
    normalization: NormalizationMode = "unit_sphere",
) -> dict[Space, Universe]:
    """Extend the mock's actual lexical rows with deterministic low-rank star clusters.

    Generate the synthetic background in an orthonormal subspace containing ALL
    the adapter's real rows, so no full 152k x 2048 matrix needs to be allocated.
    The fitted frame is lifted back to hidden space before projecting the trace.
    """
    from adapters.mock_qwen4 import (
        DEFAULT_DECODE_STEPS,
        MockDenseAdapter,
        MockQwen4Adapter,
        _SyntheticVocabulary,
    )

    dense = adapter == "mock_dense"
    model = (MockDenseAdapter() if dense else MockQwen4Adapter()).metadata
    d = model.hidden_size
    vocab = _SyntheticVocabulary(d, seed + (19 if dense else 101), prompt)
    n = max(model.vocab_size, max(vocab.id_to_row) + 1)
    known = np.array(list(vocab.id_to_row))
    texts = []
    words = (
        "orbit",
        "light",
        "tensor",
        "cloud",
        "vector",
        "field",
        "code",
        "axis",
        "moon",
        "data",
        "star",
        "graph",
    )
    rng = np.random.default_rng(1977)
    cats = rng.choice(6, size=n, p=[0.26, 0.34, 0.075, 0.15, 0.025, 0.15]).astype("u1")
    for i, c in enumerate(cats):
        if c == 0:
            text = chr(0x4E00 + (i * 217 % 20992)) + "星云光海风月流轨"[i % 8]
        elif c == 1:
            text = words[i % len(words)] + str(i // len(words))
        elif c == 2:
            text = str(i)
        elif c == 3:
            text = ("=>", "::", "[]", "{}", "<>", "%", "()")[i % 7] + str(i)
        elif c == 4:
            text = f"<|{i}|>"
        else:
            text = chr(0x410 + i % 64) + str(i)
        texts.append(text)
    for i, text in [
        (501, "Paris"),
        (502, "巴黎"),
        *[(t.token_id, t.token) for t in [*vocab.tokens, *vocab.prompt_tokens]],
    ]:
        texts[i] = text
        cats[i] = classify_token_category(text)

    result = {}
    for space in ("output", "input"):
        matrix = vocab.unembedding_matrix if space == "output" else vocab.embedding_matrix
        # Guide the synthetic manifold toward the first input/output and the
        # mock's massive-activation direction. The two weight tables stay distinct.
        massive = np.zeros(d)
        massive[[17 % d, 1042 % d]] = [0.78, -0.6257795]
        first = vocab.get_embedding(vocab.prompt_tokens[-1].token_id, 1)
        last = vocab.get_unembedding(DEFAULT_DECODE_STEPS[0].token_id)
        guides = [first, last, massive] if space == "output" else [massive, first, last]
        # Include table columns only after the guide directions. SVD handles
        # duplicate guide rows without losing any of the lexical span.
        axes = gram_schmidt_orthonormalize(guides, dim=d)
        residual = matrix - (matrix @ axes.T) @ axes
        _, singular, vt = np.linalg.svd(residual, full_matrices=False)
        lift = np.vstack([axes, vt[singular > 1e-10]])
        m = lift.shape[0]
        # Draw gently warped, interleaved arms, with a compact central bulge.
        r = np.clip(rng.beta(1.6, 1.95, n) * 0.94 + 0.035, 0.02, 0.98)
        arm = (cats + rng.integers(0, 3, n) * 2) % 5
        t = (
            arm * (2 * np.pi / 5)
            + r * (4.2 if space == "output" else -3.1)
            + rng.normal(0, 0.23, n)
        )
        z = 0.14 * np.sin(t * 2 + r) + rng.normal(0, 0.087, n)
        x = np.empty((n, m), dtype="f4")
        x[:, 0], x[:, 1], x[:, 2] = r * np.cos(t), r * np.sin(t) * 0.83, z
        if space == "input":
            x[:, 1], x[:, 2] = z * 1.6, r * np.sin(t) * 0.75
            x[:, 0] += 0.15 * np.cos(t * 2)
        x[:, 3:] = rng.standard_normal((n, m - 3), dtype="f4")
        x[:, 3:] *= (
            np.sqrt(np.clip(1 - (x[:, :3] ** 2).sum(1), 0.01, 1)) / np.linalg.norm(x[:, 3:], axis=1)
        )[:, None]
        x *= rng.lognormal(0.0, 0.34, n).round(2).astype("f4")[:, None]
        x[known] = matrix @ lift.T
        x, norms = _prepare(x, normalization, copy=False)
        p = _fit(x, normalization, 4, 42)
        positions = x @ p.basis.astype("f4").T
        full = LinearProjector(
            mode="global_pca",
            basis=p.basis @ lift,
            origin=p.origin @ lift,
            normalization=normalization,
            axis_labels=p.axis_labels,
            explained_variance_ratio=p.explained_variance_ratio,
        )
        result[space] = Universe(full, positions, norms, cats, texts, space, False)
    return result
