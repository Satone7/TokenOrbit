"""Targeted host-side Logit Lens. Never construct or execute the transformer backbone."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .logit_lens import LogitLens
from .schema import LogitLensEntry, LogitLensSnapshot, RawTokenTrace, TokenRef


class Vocabulary:
    """An explicit tokenizer is required to work. Weight-only exports can use ID labels."""

    def __init__(self, source: str | None):
        self.tokenizer = None
        self.labels: dict[int, str] = {}
        if source:
            from transformers import AutoTokenizer

            try:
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

    def tensors(self, config: dict, *, vocabulary_only: bool = False) -> tuple[dict, str]:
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
                    with safe_open(path, framework="pt", device="cpu") as f:
                        keys = f.keys()
                else:
                    keys = torch.load(path, weights_only=True, map_location="cpu", mmap=True).keys()
                weights = dict.fromkeys(keys, single)
                break
        else:
            raise ValueError(f"no safetensors or PyTorch checkpoint found at {self.source}")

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
        if vocabulary_only:
            tied = config.get("tie_word_embeddings", head is None)
            if not embedding or (not tied and not head):
                raise ValueError("checkpoint requires embed_tokens and an output head unless tied")
            selected = {"input": embedding}
            if not tied:
                selected["output"] = head
        elif not norm or not (head or (embedding and config.get("tie_word_embeddings", True))):
            raise ValueError("checkpoint requires final_norm and lm_head (or tied embed_tokens)")
        else:
            selected = {"norm": norm, "head": head or embedding}
            for role, key in list(selected.items()):
                bias = key.removesuffix("weight") + "bias"
                if bias in weights:
                    selected[role + "_bias"] = bias
        tensors = {}
        for shard in sorted({weights[key] for key in selected.values()}):
            path = self.find(shard)
            if path is None:
                raise ValueError(f"missing output weight shard {shard}")
            needed = {role: key for role, key in selected.items() if weights[key] == shard}
            if shard.endswith(".safetensors"):
                with safe_open(path, framework="pt", device="cpu") as f:
                    tensors.update({role: f.get_tensor(key) for role, key in needed.items()})
            else:
                state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
                tensors.update({role: state[key] for role, key in needed.items()})
        if not all(t.is_floating_point() for t in tensors.values()):
            raise ValueError("offline projection requires floating-point output weights")
        return tensors, norm or ""


class OfflineLens:
    """Apply final normalization and a full-vocabulary readout in bounded row blocks."""

    def __init__(self, source: str, hidden_size: int, vocab_size: int, num_layers: int):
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
            tensors, norm_key = checkpoint.tensors(config)
        except Exception as exc:
            raise ValueError(f"cannot load output weights from {source}: {exc}") from exc
        self.head = tensors["head"]
        self.norm = tensors["norm"].double().numpy()
        self.norm_bias = self._bias(tensors, "norm_bias", hidden_size)
        self.head_bias = self._bias(tensors, "head_bias", vocab_size)
        if tuple(self.head.shape) != (vocab_size, hidden_size) or self.norm.shape != (hidden_size,):
            raise ValueError(
                f"model mismatch: expected lm_head ({vocab_size}, {hidden_size}) and "
                f"final_norm ({hidden_size},), got {tuple(self.head.shape)} and {self.norm.shape}"
            )
        self.layer_norm = (
            self.norm_bias is not None
            or "ln_f." in norm_key
            or "layer_norm" in norm_key
            or "layernorm" in norm_key
            or "layer_norm_eps" in config
            or "layer_norm_epsilon" in config
        )
        self.eps = config.get(
            "rms_norm_eps",
            config.get(
                "layer_norm_eps",
                config.get("layer_norm_epsilon", 1e-5 if self.layer_norm else 1e-6),
            ),
        )
        if not isinstance(self.eps, (int, float)) or self.eps <= 0 or not np.isfinite(self.eps):
            raise ValueError("invalid final norm epsilon")
        if str(config.get("model_type", "")).startswith("gemma"):
            self.norm = self.norm + 1.0
        self.softcap = config.get("final_logit_softcapping")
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
            order = np.argsort(-row, kind="stable")[:6]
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
