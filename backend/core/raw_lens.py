"""Targeted host-side Logit Lens. Never construct or execute the transformer backbone."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .logit_lens import LogitLens
from .schema import LogitLensEntry, LogitLensSnapshot, RawTokenTrace, TokenRef

LensNorm = Literal["auto", "rmsnorm", "none"]


def tokenizer_root(path: Path) -> Path:
    compat = path / "tokenizer-compat"
    if not (path / "tokenizer.json").is_file() and (compat / "tokenizer.json").is_file():
        return compat
    return path


def post_mixer(info: dict) -> bool:
    """Require an affirmative readout marker, not just an HC model name."""
    if any(
        info.get(k) is True
        for k in (
            "post_norm",
            "output_hc_mixer",
            "output_hc_mixer_applied",
            "post_output_hc_mixer",
            "hc_mixer_applied",
        )
    ):
        return True
    for key, value in info.items():
        if not isinstance(value, str):
            continue
        marker = re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
        if key == "output_hc_mixer" and marker in {"applied", "post norm", "true"}:
            return True
        if re.fullmatch(
            r"(?:(?:after|post|applied) )?output (?:hc|hyper connection) mixer(?: applied| post norm| output)?",
            marker,
        ):
            return True
    return False


class Vocabulary:
    """An explicit tokenizer is required to work. Weight-only exports can use ID labels."""

    def __init__(self, source: str | None):
        self.tokenizer = None
        self.labels: dict[int, str] = {}
        if source:
            from transformers import AutoTokenizer, PreTrainedTokenizerFast

            try:
                root = tokenizer_root(Path(source))
                if (root / "tokenizer.json").is_file():
                    # HC models may advertise a custom tokenizer class requiring
                    # remote Python. Their serialized fast tokenizer is sufficient.
                    self.tokenizer = PreTrainedTokenizerFast(
                        tokenizer_file=str(root / "tokenizer.json")
                    )
                else:
                    self.tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=False)
            except Exception as exc:
                raise ValueError(f"cannot load tokenizer {source}: {exc}") from exc

    def token(self, tid: int, text: str | None = None) -> TokenRef:
        if text is not None:
            self.labels[tid] = text
        elif tid not in self.labels:
            decoded = (
                self.tokenizer.decode(
                    [tid], skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                if self.tokenizer is not None
                else ""
            )
            self.labels[tid] = decoded or f"#{tid}"
        return TokenRef(token_id=tid, token=self.labels[tid])


class Checkpoint:
    """Resolve only the requested shards, locally or from a Hub repository."""

    def __init__(self, source: str):
        self.source = source
        self.local = Path(source).is_dir()

    def find(self, filename: str) -> Path | None:
        # Hub snapshot symlinks may point outside the snapshot into the local blob cache.
        if Path(filename).name != filename or "\\" in filename:
            raise ValueError(f"invalid weight file name: {filename!r}")
        if self.local:
            path = Path(self.source) / filename
            return path if path.is_file() else None
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

        try:
            return Path(hf_hub_download(self.source, filename))
        except (EntryNotFoundError, LocalEntryNotFoundError):
            return None

    def weight_map(self) -> dict[str, str]:
        import torch
        from safetensors import safe_open

        # A .bin fallback uses a weights-only memory map. Loading a complete model
        # for this operation would make phone captures impractical on laptops.
        for single in ("model.safetensors", "pytorch_model.bin"):
            index = self.find(single + ".index.json")
            if index:
                weights = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
                break
            path = self.find(single)
            if path:
                if single.endswith(".safetensors"):
                    with safe_open(path, framework="pt", device="cpu", backend="mmap") as f:
                        keys = f.keys()
                else:
                    keys = torch.load(path, weights_only=True, map_location="cpu", mmap=True).keys()
                weights = dict.fromkeys(keys, single)
                break
        else:
            raise ValueError(f"no safetensors or PyTorch checkpoint found at {self.source}")

        return weights

    @staticmethod
    def roles(weights: dict[str, str], config: dict) -> dict[str, str]:
        def pick(names: tuple[str, ...]) -> str | None:
            return next((key for key in names if key in weights), None)

        norm = pick(
            (
                "model.norm.weight",
                "model.language_model.norm.weight",
                "language_model.norm.weight",
                "language_model.model.norm.weight",
                "transformer.ln_f.weight",
                "gpt_neox.final_layer_norm.weight",
                "model.decoder.final_layer_norm.weight",
                "model.final_layernorm.weight",
                "model.final_norm.weight",
                "final_norm.weight",
                "norm.weight",
            )
        )
        head = pick(
            (
                "lm_head.weight",
                "model.lm_head.weight",
                "language_model.lm_head.weight",
                "embed_out.weight",
                "output.weight",
            )
        )
        embedding = pick(
            (
                "model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
                "transformer.wte.weight",
                "model.decoder.embed_tokens.weight",
                "embed_tokens.weight",
            )
        )
        tied = config.get("tie_word_embeddings", head is None)
        selected = {}
        if embedding:
            selected["input"] = embedding
        if (embedding and tied) or head:
            selected["head"] = embedding if tied and embedding else head
        if norm:
            selected["norm"] = norm
        for role in ("norm", "head"):
            if role in selected:
                bias = selected[role].removesuffix("weight") + "bias"
                if bias in weights:
                    selected[role + "_bias"] = bias
        return selected

    def read(self, weights: dict[str, str], selected: dict[str, str]) -> dict:
        """Memory-map only requested tensors. Index lookups never open unrelated files."""
        import torch
        from safetensors import safe_open

        tensors = {}
        for shard in sorted({weights[key] for key in selected.values()}):
            path = self.find(shard)
            if path is None:
                raise ValueError(f"missing output weight shard {shard}")
            needed = {role: key for role, key in selected.items() if weights[key] == shard}
            if shard.endswith(".safetensors"):
                with safe_open(path, framework="pt", device="cpu", backend="mmap") as f:
                    tensors.update({role: f.get_tensor(key) for role, key in needed.items()})
            else:
                state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
                tensors.update({role: state[key] for role, key in needed.items()})
        if not all(t.is_floating_point() for t in tensors.values()):
            raise ValueError("offline projection requires floating-point output weights")
        return tensors

    def tensors(
        self, config: dict, *, vocabulary_only: bool = False, head_only: bool = False
    ) -> tuple[dict, str]:
        weights = self.weight_map()
        roles = self.roles(weights, config)
        if "head" not in roles:
            raise ValueError("checkpoint requires lm_head or tied embed_tokens")
        if head_only:
            selected = {"head": roles["head"]}
        elif vocabulary_only:
            selected = {}
            if "input" in roles:
                selected["input"] = roles["input"]
            if roles.get("input") != roles["head"]:
                selected["output"] = roles["head"]
        else:
            selected = {k: v for k, v in roles.items() if k != "input"}
        return self.read(weights, selected), roles.get("norm", "")


class OfflineLens:
    """Apply final normalization and a full-vocabulary readout in bounded row blocks."""

    def __init__(
        self,
        source: str,
        hidden_size: int,
        vocab_size: int,
        num_layers: int,
        *,
        lens_norm: LensNorm = "auto",
        device_info: dict | None = None,
    ):
        checkpoint = Checkpoint(source)
        try:
            cfg = checkpoint.find("config.json")
            config = json.loads(cfg.read_text(encoding="utf-8")) if cfg else {}
            config = config.get("text_config", config)
            depth = config.get("num_hidden_layers")
            if depth is not None and depth != num_layers:
                raise ValueError(
                    f"model mismatch: capture has {num_layers} layers, config has {depth}"
                )
            tensors, norm_key = checkpoint.tensors(config, head_only=lens_norm == "none")
        except Exception as exc:
            raise ValueError(f"cannot load output weights from {source}: {exc}") from exc
        self.head = tensors["head"]
        if lens_norm not in ("auto", "rmsnorm", "none"):
            raise ValueError("invalid lens normalization")
        weight = tensors.get("norm")
        has_norm = weight is not None and weight.ndim == 1
        if not has_norm:
            norm_key = ""
        if lens_norm == "auto" and not has_norm:
            lens_norm = "none" if post_mixer(device_info or {}) else "rmsnorm"
        self.norm = (
            tensors["norm"].double().numpy()
            if has_norm and lens_norm != "none"
            else np.ones(hidden_size)
        )
        self.norm_bias = (
            self._bias(tensors, "norm_bias", hidden_size)
            if has_norm and lens_norm == "auto"
            else None
        )
        self.head_bias = (
            self._bias(tensors, "head_bias", vocab_size) if lens_norm != "none" else None
        )
        if tuple(self.head.shape) != (vocab_size, hidden_size) or self.norm.shape != (hidden_size,):
            raise ValueError(
                f"model mismatch: expected lm_head ({vocab_size}, {hidden_size}) and final_norm ({hidden_size},), got {tuple(self.head.shape)} and {self.norm.shape}"
            )
        self.layer_norm = lens_norm == "auto" and (
            self.norm_bias is not None
            or "ln_f." in norm_key
            or "layer_norm" in norm_key
            or "layernorm" in norm_key
            or "layer_norm_eps" in config
            or "layer_norm_epsilon" in config
        )
        self.mode = "none" if lens_norm == "none" else "layernorm" if self.layer_norm else "rmsnorm"
        self.norm_source = "bypass" if self.mode == "none" else norm_key or "ones"
        self.eps = config.get(
            "rms_norm_eps",
            config.get(
                "layer_norm_eps",
                config.get("layer_norm_epsilon", 1e-5 if self.layer_norm else 1e-6),
            ),
        )
        if not isinstance(self.eps, (int, float)) or self.eps <= 0 or not np.isfinite(self.eps):
            raise ValueError("invalid final norm epsilon")
        if (
            has_norm
            and lens_norm == "auto"
            and str(config.get("model_type", "")).startswith("gemma")
        ):
            self.norm = self.norm + 1.0
        self.softcap = config.get("final_logit_softcapping") if self.mode != "none" else None
        if self.softcap is not None and (
            not isinstance(self.softcap, (float, int))
            or self.softcap < 0
            or not np.isfinite(self.softcap)
        ):
            raise ValueError("invalid final_logit_softcapping")

    @staticmethod
    def _bias(tensors: dict[str, Any], name: str, size: int) -> np.ndarray | None:
        if name not in tensors:
            return None
        bias = tensors[name].double().numpy()
        if bias.shape != (size,):
            raise ValueError(f"{name}: expected shape ({size},), got {bias.shape}")
        return bias

    def apply(self, token: RawTokenTrace, vocab: Vocabulary) -> None:
        x = np.stack([token.h_0, *(layer.h_out for layer in token.layers)])
        if self.layer_norm:
            x -= x.mean(axis=1, keepdims=True)
        if self.mode != "none":
            x /= np.sqrt(np.mean(x * x, axis=1, keepdims=True) + self.eps)
            x *= self.norm
        if self.norm_bias is not None:
            x += self.norm_bias

        # Cap the temporary converted head at ~32 MiB, even for a 152k vocabulary.
        size, dim = self.head.shape
        block = max(1, 2**22 // dim)
        logits = np.empty((len(x), size), dtype=np.float64)
        for start in range(0, size, block):
            rows = self.head[start : start + block].double().numpy()
            logits[:, start : start + block] = x @ rows.T
        if self.head_bias is not None:
            logits += self.head_bias
        if self.softcap:
            logits = np.tanh(logits / self.softcap) * self.softcap
        if not np.isfinite(logits).all():
            raise ValueError("NaN/Inf in offline logits, check final_norm and lm_head")

        snapshots = []
        for row in logits:
            probs = np.exp(row - np.max(row))
            probs /= np.sum(probs)
            # Partition in linear time, keeping stable token-ID tie breaking.
            n = min(len(row), 6)
            cutoff = np.partition(row, len(row) - n)[-n]
            higher = np.flatnonzero(row > cutoff)
            order = np.concatenate(
                [
                    higher[np.argsort(-row[higher], kind="stable")],
                    np.flatnonzero(row == cutoff)[: n - len(higher)],
                ]
            )
            snapshots.append(
                LogitLensSnapshot(
                    top_k=[
                        LogitLensEntry(
                            **vocab.token(int(i)).model_dump(),
                            prob=float(probs[i]),
                            logit=float(row[i]),
                        )
                        for i in order[:5]
                    ],
                    entropy=LogitLens.shannon_entropy(probs),
                )
            )
        token.embedding_logit_lens = snapshots[0]
        token.layer_logit_lens = snapshots[1:]
        token.top_candidates = [
            (vocab.token(int(i)), self.head[int(i)].double().numpy().copy(), float(probs[i]))
            for i in order
        ]
        token.output_prob = float(probs[token.output_token.token_id])
