"""PyTorch + HuggingFace Transformers real model hook adapter for TokenOrbit.

Features:
  - Loads via `AutoModelForCausalLM` / `AutoTokenizer` or accepts pre-instantiated
    `(model, tokenizer)` directly (for zero-network unit tests and custom architectures).
  - Auto-selects optimal device (`mps` / `cuda` / `cpu`) and dtype.
  - True autoregressive KV-cached Prefill + Decode loop (`use_cache=True`), exposing
    both batch `capture_raw_trace(...)` and per-token streaming `stream_raw_tokens(...)`.
  - Context-manager-managed zero-leak PyTorch forward hooks (`try...finally` cleanup,
    `.detach().float().cpu().numpy()`, zero retained autograd graph).
  - Dynamic architecture probing supporting:
      * Standard Dense Transformers (Qwen2/2.5/3, Llama, Mistral, GPT-2, multimodal VL wrappers)
      * Hybrid attention models (Gated DeltaNet / QSA / Standard)
      * Sparse MoE FFN with optional Shared Expert (gated or ungated)
      * Shallow Per-Layer Embedding (PLE) residual injection
  - High-performance batched PyTorch Logit Lens on `(L+1, d)` residual stack, avoiding
    materializing 152k-vocab `lm_head` in float64 NumPy.
"""

from __future__ import annotations

import inspect
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from core.schema import (
    AttentionType,
    ExpertWeight,
    LogitLensEntry,
    LogitLensSnapshot,
    ModelMetadata,
    MoEConfig,
    RawLayerTrace,
    RawMoELayerUpdate,
    RawSequenceTrace,
    RawTokenTrace,
    TokenRef,
)

from .base import BaseModelAdapter, StreamSessionInit

DEFAULT_HF_PROMPT = "The capital of France is"


# ---------------------------------------------------------------------------
# Device & dtype helpers
# ---------------------------------------------------------------------------


def resolve_device(device: str = "auto") -> torch.device:
    """Select optimal PyTorch device (`cuda` > `mps` > `cpu`) when `device='auto'`."""
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_dtype(dtype: str = "auto", device: torch.device | None = None) -> torch.dtype:
    """Resolve torch dtype string (`auto`, `float32`, `float16`, `bfloat16`)."""
    if dtype == "auto":
        dev = device or resolve_device("auto")
        if dev.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if dev.type == "mps":
            return torch.bfloat16
        return torch.float32
    mapping = {
        "float32": torch.float32,
        "fp32": torch.float32,
        "float16": torch.float16,
        "fp16": torch.float16,
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
    }
    key = dtype.lower()
    if key not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype!r}")
    return mapping[key]


def _extract_first_tensor(obj: Any) -> torch.Tensor | None:
    """Extract the primary hidden-state tensor from a module output (Tensor or tuple/list)."""
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            if isinstance(item, torch.Tensor):
                return item
    return None


def _last_token_vector(tensor: torch.Tensor) -> torch.Tensor:
    """Extract the last sequence position vector `(d,)` from `(B, S, d)` or `(S, d)` or `(d,)`."""
    t = tensor.detach()
    if t.ndim == 3:
        return t[0, -1, :]
    if t.ndim == 2:
        return t[-1, :]
    if t.ndim == 1:
        return t
    raise ValueError(f"Unexpected hidden state tensor shape: {tuple(t.shape)}")


def _last_token_2d_or_1d(tensor: torch.Tensor) -> torch.Tensor:
    """Extract the last token entry from router tensors `(B, S, K)` / `(B*S, K)` / `(K,)`."""
    t = tensor.detach()
    if t.ndim == 3:
        return t[0, -1, :]
    if t.ndim == 2:
        return t[-1, :]
    return t


def _decode_single_token(tokenizer: Any, token_id: int) -> str:
    """Decode a single token ID preserving leading whitespace cleanly."""
    try:
        text = tokenizer.decode(
            [int(token_id)],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if isinstance(text, str):
            return text
    except Exception:
        pass
    try:
        tok = tokenizer.convert_ids_to_tokens(int(token_id))
        if isinstance(tok, str):
            return tok
    except Exception:
        pass
    return f"<{token_id}>"


# ---------------------------------------------------------------------------
# Dynamic Architecture Probing
# ---------------------------------------------------------------------------


@dataclass
class _MoEProbe:
    gate_module: nn.Module
    experts_module: nn.Module
    shared_expert: nn.Module | None
    shared_expert_gate: nn.Module | None
    num_routed_experts: int
    top_k: int
    num_shared_experts: int


@dataclass
class _LayerProbe:
    layer_idx: int
    layer_module: nn.Module
    attn_module: nn.Module | None
    attn_type: AttentionType
    post_attn_norm: nn.Module | None
    ffn_module: nn.Module | None
    moe: _MoEProbe | None
    ple_module: nn.Module | None


@dataclass
class _ModelProbe:
    backbone: nn.Module
    embed_tokens: nn.Module
    layers: list[_LayerProbe]
    final_norm: nn.Module | None
    lm_head: nn.Module | None
    hidden_size: int
    vocab_size: int
    family: str
    is_moe: bool
    moe_config: MoEConfig | None
    ple_layers: list[int]


def _locate_backbone_and_layers(
    model: nn.Module,
) -> tuple[nn.Module, list[nn.Module]]:
    """Locate decoder layer list across Qwen/Llama/GPT-2/VL-wrapped CausalLMs."""
    candidate_paths: list[tuple[str, ...]] = [
        ("model", "layers"),
        ("language_model", "model", "layers"),
        ("language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
        ("decoder", "layers"),
        ("layers",),
    ]
    for path in candidate_paths:
        curr: Any = model
        parent: Any = model
        ok = True
        for attr in path:
            if not hasattr(curr, attr):
                ok = False
                break
            parent = curr
            curr = getattr(curr, attr)
        if ok and isinstance(curr, (nn.ModuleList, list, tuple)) and len(curr) > 0:
            return parent, list(curr)
    raise ValueError(
        f"Could not locate decoder layers on model {type(model).__name__}. "
        "Expected model.model.layers, model.language_model.model.layers, or model.transformer.h."
    )


def _locate_final_norm(model: nn.Module, backbone: nn.Module) -> nn.Module | None:
    for container in (backbone, model):
        for attr in ("norm", "final_layernorm", "ln_f", "final_norm", "rms_norm"):
            mod = getattr(container, attr, None)
            if isinstance(mod, nn.Module):
                return mod
    return None


def _locate_embed_tokens(model: nn.Module, backbone: nn.Module) -> nn.Module:
    if hasattr(model, "get_input_embeddings"):
        emb = model.get_input_embeddings()
        if isinstance(emb, nn.Module):
            return emb
    for container in (backbone, model):
        for attr in ("embed_tokens", "wte", "tok_embeddings", "embed_in"):
            mod = getattr(container, attr, None)
            if isinstance(mod, nn.Module):
                return mod
    raise ValueError(f"Could not locate input embedding layer on {type(model).__name__}")


def _locate_lm_head(model: nn.Module) -> nn.Module | None:
    if hasattr(model, "get_output_embeddings"):
        head = model.get_output_embeddings()
        if isinstance(head, nn.Module):
            return head
    for attr in ("lm_head", "output", "embed_out"):
        mod = getattr(model, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    return None


def _find_attn_submodule(layer: nn.Module) -> tuple[str | None, nn.Module | None]:
    preferred = (
        "self_attn",
        "linear_attn",
        "delta_net",
        "deltanet",
        "gated_delta_net",
        "gdn",
        "qsa",
        "sparse_attn",
        "attn",
        "attention",
        "token_mixer",
        "mixer",
    )
    for attr in preferred:
        mod = getattr(layer, attr, None)
        if isinstance(mod, nn.Module):
            return attr, mod
    for name, mod in layer.named_children():
        low = f"{name} {type(mod).__name__}".lower()
        if any(k in low for k in ("attn", "attention", "delta", "qsa", "gdn")):
            return name, mod
    return None, None


def _classify_attention_type(
    layer: nn.Module,
    attn_attr: str | None,
    attn_mod: nn.Module | None,
    config: Any,
    layer_idx: int,
) -> AttentionType:
    # 1. Explicit layer_types array on HF config (e.g. Qwen3-Next / Qwen4 hybrid configs)
    layer_types = getattr(config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and layer_idx < len(layer_types):
        lt = str(layer_types[layer_idx]).lower()
        if any(k in lt for k in ("delta_net", "deltanet", "linear_attn", "linear_attention", "gdn")):
            return "deltanet"
        if any(k in lt for k in ("qsa", "sparse_attn", "sparse_attention")):
            return "qsa"

    # 2. Submodule attribute name & class name inspection
    descriptors = [
        (attn_attr or "").lower(),
        type(attn_mod).__name__.lower() if attn_mod is not None else "",
        type(layer).__name__.lower(),
    ]
    joined = " ".join(descriptors)
    if any(k in joined for k in ("delta_net", "deltanet", "gateddelta", "linear_attn", "linearattn", "gdn")):
        return "deltanet"
    if any(k in joined for k in ("qsa", "sparse_attn", "sparseattn")):
        return "qsa"
    return "standard"


def _find_post_attn_norm(layer: nn.Module) -> nn.Module | None:
    # Pre-feedforward norm receives exact `h_after_attn` in pre-norm & Gemma2-style blocks
    for attr in ("pre_feedforward_layernorm", "post_attention_layernorm", "ln_2", "ffn_norm"):
        mod = getattr(layer, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    return None


def _find_ffn_submodule(layer: nn.Module) -> nn.Module | None:
    for attr in ("mlp", "moe", "block_sparse_moe", "sparse_moe", "feed_forward", "ffn"):
        mod = getattr(layer, attr, None)
        if isinstance(mod, nn.Module):
            return mod
    return None


def _find_ple_submodule(layer: nn.Module) -> nn.Module | None:
    for name, mod in layer.named_children():
        low = f"{name} {type(mod).__name__}".lower()
        if any(k in low for k in ("ple", "per_layer")):
            return mod
    return None


def _probe_moe(ffn_module: nn.Module | None, config: Any) -> _MoEProbe | None:
    if ffn_module is None:
        return None
    gate = getattr(ffn_module, "gate", None) or getattr(ffn_module, "router", None)
    experts = getattr(ffn_module, "experts", None)
    if not isinstance(gate, nn.Module) or not isinstance(experts, nn.Module):
        return None

    shared_expert = getattr(ffn_module, "shared_expert", None) or getattr(
        ffn_module, "shared_experts", None
    )
    if not isinstance(shared_expert, nn.Module):
        shared_expert = None

    shared_gate = getattr(ffn_module, "shared_expert_gate", None)
    if not isinstance(shared_gate, nn.Module):
        shared_gate = None

    # Infer number of routed experts
    num_routed = (
        getattr(ffn_module, "num_experts", None)
        or getattr(ffn_module, "n_routed_experts", None)
        or getattr(config, "num_experts", None)
        or getattr(config, "num_local_experts", None)
        or getattr(config, "n_routed_experts", None)
    )
    if num_routed is None:
        if isinstance(experts, nn.ModuleList):
            num_routed = len(experts)
        elif hasattr(gate, "out_features"):
            num_routed = int(gate.out_features)
        else:
            num_routed = 8

    top_k = (
        getattr(ffn_module, "top_k", None)
        or getattr(ffn_module, "num_experts_per_tok", None)
        or getattr(config, "num_experts_per_tok", None)
        or getattr(config, "top_k", None)
        or min(2, int(num_routed))
    )

    num_shared = 1 if shared_expert is not None else 0
    if isinstance(shared_expert, nn.ModuleList):
        num_shared = len(shared_expert)

    return _MoEProbe(
        gate_module=gate,
        experts_module=experts,
        shared_expert=shared_expert,
        shared_expert_gate=shared_gate,
        num_routed_experts=int(num_routed),
        top_k=int(min(top_k, num_routed)),
        num_shared_experts=int(num_shared),
    )


def probe_model_architecture(model: nn.Module) -> _ModelProbe:
    """Dynamically inspect a PyTorch / HuggingFace causal LM."""
    config = getattr(model, "config", None)
    text_config = getattr(config, "text_config", config) if config is not None else None
    backbone, raw_layers = _locate_backbone_and_layers(model)
    embed_tokens = _locate_embed_tokens(model, backbone)
    final_norm = _locate_final_norm(model, backbone)
    lm_head = _locate_lm_head(model)

    layer_probes: list[_LayerProbe] = []
    ple_layers: list[int] = []
    first_moe: _MoEProbe | None = None

    for idx, layer_mod in enumerate(raw_layers):
        attn_attr, attn_mod = _find_attn_submodule(layer_mod)
        attn_type = _classify_attention_type(layer_mod, attn_attr, attn_mod, text_config, idx)
        post_attn_norm = _find_post_attn_norm(layer_mod)
        ffn_mod = _find_ffn_submodule(layer_mod)
        moe_probe = _probe_moe(ffn_mod, text_config)
        ple_mod = _find_ple_submodule(layer_mod)

        if moe_probe is not None and first_moe is None:
            first_moe = moe_probe
        if ple_mod is not None:
            ple_layers.append(idx)

        layer_probes.append(
            _LayerProbe(
                layer_idx=idx,
                layer_module=layer_mod,
                attn_module=attn_mod,
                attn_type=attn_type,
                post_attn_norm=post_attn_norm,
                ffn_module=ffn_mod,
                moe=moe_probe,
                ple_module=ple_mod,
            )
        )

    # Infer hidden_size & vocab_size reliably
    emb_weight = getattr(embed_tokens, "weight", None)
    hidden_size = (
        getattr(text_config, "hidden_size", None)
        or getattr(text_config, "n_embd", None)
        or (int(emb_weight.shape[1]) if isinstance(emb_weight, torch.Tensor) else 0)
    )
    vocab_size = (
        getattr(text_config, "vocab_size", None)
        or (int(emb_weight.shape[0]) if isinstance(emb_weight, torch.Tensor) else 0)
    )
    family = str(
        getattr(text_config, "model_type", None)
        or getattr(config, "model_type", None)
        or type(model).__name__
    )

    moe_config = (
        MoEConfig(
            num_routed_experts=first_moe.num_routed_experts,
            num_experts_per_tok=first_moe.top_k,
            num_shared_experts=first_moe.num_shared_experts,
        )
        if first_moe is not None
        else None
    )

    return _ModelProbe(
        backbone=backbone,
        embed_tokens=embed_tokens,
        layers=layer_probes,
        final_norm=final_norm,
        lm_head=lm_head,
        hidden_size=int(hidden_size),
        vocab_size=int(vocab_size),
        family=family,
        is_moe=first_moe is not None,
        moe_config=moe_config,
        ple_layers=ple_layers,
    )


# ---------------------------------------------------------------------------
# Per-Step Hook Capture Buffer
# ---------------------------------------------------------------------------


@dataclass
class _LayerCaptureSlot:
    h_pre: torch.Tensor | None = None
    attn_out: torch.Tensor | None = None
    post_attn_norm_in: torch.Tensor | None = None
    ffn_out: torch.Tensor | None = None
    ple_out: torch.Tensor | None = None
    h_out: torch.Tensor | None = None
    router_raw: Any = None
    shared_out: torch.Tensor | None = None
    shared_gate_out: torch.Tensor | None = None
    shared_gate_is_linear: bool = False


class _StepCaptureBuffer:
    def __init__(self, num_layers: int) -> None:
        self.h_0: torch.Tensor | None = None
        self.layers: list[_LayerCaptureSlot] = [
            _LayerCaptureSlot() for _ in range(num_layers)
        ]

    def reset(self) -> None:
        self.h_0 = None
        for slot in self.layers:
            slot.h_pre = None
            slot.attn_out = None
            slot.post_attn_norm_in = None
            slot.ffn_out = None
            slot.ple_out = None
            slot.h_out = None
            slot.router_raw = None
            slot.shared_out = None
            slot.shared_gate_out = None
            slot.shared_gate_is_linear = False


def _parse_moe_routing(
    router_raw: Any,
    moe: _MoEProbe,
) -> list[ExpertWeight]:
    """Extract sorted, sum-to-1 Top-K `ExpertWeight` from gate/router output."""
    if router_raw is None:
        return []

    top_k = moe.top_k

    # Case 1: Plain router logits tensor of shape (..., E)
    if isinstance(router_raw, torch.Tensor):
        logits = _last_token_2d_or_1d(router_raw).float()
        probs = F.softmax(logits, dim=-1)
        k = min(top_k, probs.shape[-1])
        vals, ids = torch.topk(probs, k=k, dim=-1)
        vals = vals / vals.sum().clamp_min(1e-12)
        return [
            ExpertWeight(id=int(eid), weight=float(w))
            for eid, w in zip(ids.cpu().tolist(), vals.cpu().tolist(), strict=True)
        ]

    # Case 2: Tuple output such as (routing_weights, selected_experts) or (logits, weights, indices)
    if isinstance(router_raw, (tuple, list)):
        int_tensors = [
            _last_token_2d_or_1d(x)
            for x in router_raw
            if isinstance(x, torch.Tensor) and x.dtype in (torch.int32, torch.int64, torch.long)
        ]
        float_tensors = [
            _last_token_2d_or_1d(x).float()
            for x in router_raw
            if isinstance(x, torch.Tensor) and x.is_floating_point()
        ]
        if int_tensors and float_tensors:
            ids = int_tensors[0]
            # Prefer a float tensor with same length as ids (routing weights)
            matching = [ft for ft in float_tensors if ft.shape == ids.shape]
            if matching:
                w = matching[0]
                w = w / w.sum().clamp_min(1e-12)
                order = torch.argsort(w, descending=True)
                return [
                    ExpertWeight(id=int(ids[i].item()), weight=float(w[i].item()))
                    for i in order
                ]
            # Otherwise fall back to full logits tensor
            return _parse_moe_routing(float_tensors[0], moe)
        if float_tensors:
            return _parse_moe_routing(float_tensors[0], moe)

    return []


# ---------------------------------------------------------------------------
# HFTransformersAdapter
# ---------------------------------------------------------------------------


class HFTransformersAdapter(BaseModelAdapter):
    """Real PyTorch + HuggingFace Transformers residual stream hook adapter."""

    def __init__(
        self,
        model_id: str | None = None,
        *,
        model: nn.Module | None = None,
        tokenizer: Any | None = None,
        device: str = "auto",
        dtype: str = "auto",
        trust_remote_code: bool = True,
    ) -> None:
        if model is not None and tokenizer is not None:
            self.model_id = model_id or getattr(
                getattr(model, "config", None), "_name_or_path", None
            ) or type(model).__name__
            self.model: nn.Module = model
            self.tokenizer: Any = tokenizer
            # Preserve existing device of injected model unless caller explicitly asked otherwise
            if device == "auto":
                try:
                    self.device = next(model.parameters()).device
                except StopIteration:
                    self.device = resolve_device("auto")
            else:
                self.device = resolve_device(device)
                self.model.to(self.device)
            self.dtype = (
                next(model.parameters()).dtype
                if any(True for _ in model.parameters())
                else resolve_dtype(dtype, self.device)
            )
        else:
            if not model_id:
                raise ValueError(
                    "Provide either `model_id` (HF hub ID or local path) or both `model` and `tokenizer`."
                )
            from transformers import AutoModelForCausalLM, AutoTokenizer

            self.model_id = model_id
            self.device = resolve_device(device)
            self.dtype = resolve_dtype(dtype, self.device)

            self.tokenizer = None
            # Try local cache first (instant offline load, avoids slow Hub retry timeouts)
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_id,
                    trust_remote_code=trust_remote_code,
                    local_files_only=True,
                )
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_id,
                    trust_remote_code=trust_remote_code,
                )

            import transformers

            load_kwargs: dict[str, Any] = {
                "trust_remote_code": trust_remote_code,
                "low_cpu_mem_usage": True,
            }
            # transformers v5+ uses `dtype=`; v4 uses `torch_dtype=`
            major_ver = int(str(transformers.__version__).split(".", 1)[0])
            if major_ver >= 5:
                load_kwargs["dtype"] = self.dtype
            else:
                load_kwargs["torch_dtype"] = self.dtype

            try:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_id, local_files_only=True, **load_kwargs
                )
            except Exception:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_id, **load_kwargs
                )
            self.model.to(self.device)

        self.model.eval()
        self._probe = probe_model_architecture(self.model)

        # Inspect forward signature once for safe keyword passing across custom & HF models
        fwd_sig = inspect.signature(self.model.forward)
        self._fwd_params = set(fwd_sig.parameters.keys())
        self._accepts_kwargs = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in fwd_sig.parameters.values()
        )

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name=self.model_id,
            family=self._probe.family,
            is_mock=False,
            hidden_size=self._probe.hidden_size,
            num_layers=len(self._probe.layers),
            vocab_size=self._probe.vocab_size,
            attention_pattern=[lp.attn_type for lp in self._probe.layers],
            is_moe=self._probe.is_moe,
            moe_config=self._probe.moe_config,
            has_ple=len(self._probe.ple_layers) > 0,
            ple_layers=list(self._probe.ple_layers),
        )

    @property
    def probe(self) -> _ModelProbe:
        return self._probe

    @contextmanager
    def _hook_session(self) -> Iterator[_StepCaptureBuffer]:
        """Register zero-leak forward hooks and guarantee 100% removal in `finally`."""
        buf = _StepCaptureBuffer(len(self._probe.layers))
        handles: list[torch.utils.hooks.RemovableHandle] = []

        def _emb_hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t = _extract_first_tensor(out)
            if t is not None:
                buf.h_0 = _last_token_vector(t)

        handles.append(self._probe.embed_tokens.register_forward_hook(_emb_hook))

        for lp in self._probe.layers:
            slot = buf.layers[lp.layer_idx]

            def _make_pre_hook(s: _LayerCaptureSlot):
                def _pre(_mod: nn.Module, args: tuple[Any, ...]) -> None:
                    if args:
                        t = _extract_first_tensor(args[0])
                        if t is not None:
                            s.h_pre = _last_token_vector(t)
                return _pre

            def _make_post_hook(s: _LayerCaptureSlot):
                def _post(_mod: nn.Module, _inp: Any, out: Any) -> None:
                    t = _extract_first_tensor(out)
                    if t is not None:
                        s.h_out = _last_token_vector(t)
                return _post

            handles.append(lp.layer_module.register_forward_pre_hook(_make_pre_hook(slot)))
            handles.append(lp.layer_module.register_forward_hook(_make_post_hook(slot)))

            if lp.attn_module is not None:
                def _make_attn_hook(s: _LayerCaptureSlot):
                    def _attn(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        t = _extract_first_tensor(out)
                        if t is not None:
                            s.attn_out = _last_token_vector(t)
                    return _attn

                handles.append(lp.attn_module.register_forward_hook(_make_attn_hook(slot)))

            if lp.post_attn_norm is not None:
                def _make_pan_pre(s: _LayerCaptureSlot):
                    def _pan(_mod: nn.Module, args: tuple[Any, ...]) -> None:
                        if args:
                            t = _extract_first_tensor(args[0])
                            if t is not None:
                                s.post_attn_norm_in = _last_token_vector(t)
                    return _pan

                handles.append(lp.post_attn_norm.register_forward_pre_hook(_make_pan_pre(slot)))

            if lp.ffn_module is not None:
                def _make_ffn_hook(s: _LayerCaptureSlot):
                    def _ffn(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        t = _extract_first_tensor(out)
                        if t is not None:
                            s.ffn_out = _last_token_vector(t)
                    return _ffn

                handles.append(lp.ffn_module.register_forward_hook(_make_ffn_hook(slot)))

            if lp.ple_module is not None:
                def _make_ple_hook(s: _LayerCaptureSlot):
                    def _ple(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        t = _extract_first_tensor(out)
                        if t is not None:
                            s.ple_out = _last_token_vector(t)
                    return _ple

                handles.append(lp.ple_module.register_forward_hook(_make_ple_hook(slot)))

            if lp.moe is not None:
                def _make_gate_hook(s: _LayerCaptureSlot):
                    def _gate(_mod: nn.Module, _inp: Any, out: Any) -> None:
                        if isinstance(out, torch.Tensor):
                            s.router_raw = out.detach()
                        elif isinstance(out, (tuple, list)):
                            s.router_raw = tuple(
                                x.detach() if isinstance(x, torch.Tensor) else x
                                for x in out
                            )
                    return _gate

                handles.append(lp.moe.gate_module.register_forward_hook(_make_gate_hook(slot)))

                if lp.moe.shared_expert is not None:
                    def _make_shared_hook(s: _LayerCaptureSlot):
                        def _shared(_mod: nn.Module, _inp: Any, out: Any) -> None:
                            t = _extract_first_tensor(out)
                            if t is not None:
                                s.shared_out = _last_token_vector(t)
                        return _shared

                    handles.append(
                        lp.moe.shared_expert.register_forward_hook(_make_shared_hook(slot))
                    )

                if lp.moe.shared_expert_gate is not None:
                    is_lin = isinstance(lp.moe.shared_expert_gate, nn.Linear)

                    def _make_sgate_hook(s: _LayerCaptureSlot, linear_flag: bool):
                        def _sgate(_mod: nn.Module, _inp: Any, out: Any) -> None:
                            t = _extract_first_tensor(out)
                            if t is not None:
                                s.shared_gate_out = _last_token_2d_or_1d(t)
                                s.shared_gate_is_linear = linear_flag
                        return _sgate

                    handles.append(
                        lp.moe.shared_expert_gate.register_forward_hook(
                            _make_sgate_hook(slot, is_lin)
                        )
                    )

        try:
            yield buf
        finally:
            for handle in handles:
                handle.remove()
            handles.clear()

    def _get_unembedding_weight(self) -> torch.Tensor:
        if self._probe.lm_head is not None and hasattr(self._probe.lm_head, "weight"):
            w = self._probe.lm_head.weight
            if isinstance(w, torch.Tensor):
                return w
        w_emb = getattr(self._probe.embed_tokens, "weight", None)
        if isinstance(w_emb, torch.Tensor):
            return w_emb
        raise ValueError("Unable to locate unembedding weight matrix for Logit Lens anchors")

    def _batched_logit_lens(
        self,
        state_tensors: list[torch.Tensor],
        *,
        top_k_logit_lens: int,
        top_k_anchors: int,
    ) -> tuple[
        list[LogitLensSnapshot],
        list[tuple[TokenRef, np.ndarray, float]],
        torch.Tensor,
    ]:
        """Run ONE batched `(L+1, d) -> final_norm -> lm_head` matmul in PyTorch.

        Returns:
          - `snapshots`: length `L+1` (`[h_0, layer_0_out, ..., layer_{L-1}_out]`)
          - `top_candidates`: Top-K `(TokenRef, unemb_vec_f64, prob)` from final state `h_L`
          - `final_probs`: 1D float32 probability tensor `(V,)` at final layer for sampling/prob lookup
        """
        with torch.no_grad():
            unemb_w = self._get_unembedding_weight()
            target_device = unemb_w.device
            target_dtype = unemb_w.dtype

            stacked = torch.stack(
                [t.to(device=target_device, dtype=target_dtype) for t in state_tensors],
                dim=0,
            )  # (L+1, d)

            # Apply exact model final_norm (supports RMSNorm, LayerNorm with bias, etc.)
            if self._probe.final_norm is not None:
                norm_param = next(self._probe.final_norm.parameters(), None)
                if norm_param is not None:
                    h_for_norm = stacked.to(device=norm_param.device, dtype=norm_param.dtype)
                else:
                    h_for_norm = stacked
                normed = self._probe.final_norm(h_for_norm).to(
                    device=target_device, dtype=target_dtype
                )
            else:
                normed = stacked

            # Apply exact model lm_head (tied or untied, with optional bias)
            if self._probe.lm_head is not None:
                logits = self._probe.lm_head(normed).float()
            else:
                logits = F.linear(normed, unemb_w).float()

            log_probs = F.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            # Clamp log_probs before multiplying so 0 * (-inf) never produces NaN on MPS/CUDA
            safe_log_probs = log_probs.clamp_min(-1e6)
            zero = torch.zeros_like(probs)
            entropies = (
                -torch.where(probs > 0, probs * safe_log_probs, zero).sum(dim=-1)
            ).clamp_min(0.0)

            vocab_dim = probs.shape[-1]
            k_lens = min(top_k_logit_lens, vocab_dim)
            k_anch = min(max(2, top_k_anchors), vocab_dim)

            top_probs, top_ids = torch.topk(probs, k=k_lens, dim=-1)
            top_logits = torch.gather(logits, dim=-1, index=top_ids)

            top_probs_cpu = top_probs.cpu().tolist()
            top_ids_cpu = top_ids.cpu().tolist()
            top_logits_cpu = top_logits.cpu().tolist()
            entropies_cpu = entropies.cpu().tolist()

            snapshots: list[LogitLensSnapshot] = []
            for row_idx in range(len(state_tensors)):
                entries = [
                    LogitLensEntry(
                        token=_decode_single_token(self.tokenizer, tid),
                        token_id=int(tid),
                        prob=float(p),
                        logit=float(lg),
                    )
                    for tid, p, lg in zip(
                        top_ids_cpu[row_idx],
                        top_probs_cpu[row_idx],
                        top_logits_cpu[row_idx],
                        strict=True,
                    )
                ]
                snapshots.append(
                    LogitLensSnapshot(
                        top_k=entries,
                        entropy=float(max(0.0, entropies_cpu[row_idx])) + 0.0,
                    )
                )

            # Extract ONLY the Top-K candidate unembedding rows `(K, d)` (never full `(V, d)`)
            cand_probs, cand_ids = torch.topk(probs[-1], k=k_anch, dim=-1)
            cand_vecs = (
                unemb_w.index_select(0, cand_ids.to(unemb_w.device))
                .detach()
                .float()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            top_candidates: list[tuple[TokenRef, np.ndarray, float]] = [
                (
                    TokenRef(
                        token_id=int(tid),
                        token=_decode_single_token(self.tokenizer, tid),
                    ),
                    cand_vecs[rank].copy(),
                    float(prob_val),
                )
                for rank, (tid, prob_val) in enumerate(
                    zip(cand_ids.cpu().tolist(), cand_probs.cpu().tolist(), strict=True)
                )
            ]

            final_probs = probs[-1].detach().float().cpu()
            return snapshots, top_candidates, final_probs

    @staticmethod
    def _sample_next_token(
        logits_1d: torch.Tensor,
        *,
        temperature: float,
        top_p: float,
        generator: torch.Generator,
    ) -> int:
        logits_cpu = logits_1d.detach().float().cpu()
        if temperature <= 1e-7:
            return int(torch.argmax(logits_cpu).item())

        scaled = logits_cpu / float(temperature)
        probs = F.softmax(scaled, dim=-1)

        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_indices = torch.sort(probs, descending=True)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove_mask = cum_probs > top_p
            # Always keep at least the top-1 token
            remove_mask[0] = False
            sorted_probs = torch.where(remove_mask, torch.zeros_like(sorted_probs), sorted_probs)
            total = sorted_probs.sum().clamp_min(1e-12)
            sorted_probs = sorted_probs / total
            sampled_sorted = int(
                torch.multinomial(sorted_probs, num_samples=1, generator=generator).item()
            )
            return int(sorted_indices[sampled_sorted].item())

        return int(torch.multinomial(probs, num_samples=1, generator=generator).item())

    def _call_model_forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_values: Any,
    ) -> Any:
        kwargs: dict[str, Any] = {}
        if self._accepts_kwargs or "attention_mask" in self._fwd_params:
            kwargs["attention_mask"] = attention_mask
        if "cache" in self._fwd_params:
            kwargs["cache"] = past_key_values
        elif self._accepts_kwargs or "past_key_values" in self._fwd_params:
            kwargs["past_key_values"] = past_key_values
        if self._accepts_kwargs or "use_cache" in self._fwd_params:
            kwargs["use_cache"] = True
        if self._accepts_kwargs or "return_dict" in self._fwd_params:
            kwargs["return_dict"] = True
        return self.model(input_ids=input_ids, **kwargs)

    def _tokenize_prompt(self, prompt: str) -> tuple[torch.Tensor, list[TokenRef]]:
        encoded = self.tokenizer(prompt, return_tensors="pt")
        input_ids = encoded["input_ids"].to(self.device)
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.shape[1] == 0:
            bos = getattr(self.tokenizer, "bos_token_id", None) or 0
            input_ids = torch.tensor([[int(bos)]], dtype=torch.long, device=self.device)
        token_ids = [int(tid) for tid in input_ids[0].detach().cpu().tolist()]
        prompt_refs = [
            TokenRef(token_id=tid, token=_decode_single_token(self.tokenizer, tid))
            for tid in token_ids
        ]
        return input_ids, prompt_refs

    def _assemble_raw_token(
        self,
        *,
        step_index: int,
        input_token: TokenRef,
        output_token: TokenRef,
        buf: _StepCaptureBuffer,
        top_k_logit_lens: int,
        top_k_anchors: int,
    ) -> RawTokenTrace:
        if buf.h_0 is None:
            raise RuntimeError("Embedding hook did not capture h_0 during forward pass")

        h_0_t = buf.h_0
        h_0_np = h_0_t.float().cpu().numpy().astype(np.float64)

        raw_layers: list[RawLayerTrace] = []
        state_tensors_for_lens: list[torch.Tensor] = [h_0_t]

        for lp in self._probe.layers:
            slot = buf.layers[lp.layer_idx]
            if slot.h_pre is None or slot.h_out is None:
                raise RuntimeError(
                    f"Layer {lp.layer_idx} hooks did not capture h_pre/h_out"
                )

            h_pre_np = slot.h_pre.float().cpu().numpy().astype(np.float64)
            h_out_np = slot.h_out.float().cpu().numpy().astype(np.float64)

            # Determine exact h_after_attn and delta_attn
            if slot.post_attn_norm_in is not None:
                h_after_attn_np = (
                    slot.post_attn_norm_in.float().cpu().numpy().astype(np.float64)
                )
                delta_attn_np = h_after_attn_np - h_pre_np
            elif slot.attn_out is not None:
                delta_attn_np = slot.attn_out.float().cpu().numpy().astype(np.float64)
                h_after_attn_np = h_pre_np + delta_attn_np
            else:
                delta_attn_np = np.zeros_like(h_pre_np)
                h_after_attn_np = h_pre_np.copy()

            # Determine exact delta_ple, h_after_ffn, and delta_ffn
            if lp.ple_module is not None and slot.ple_out is not None:
                delta_ple_np: np.ndarray | None = (
                    slot.ple_out.float().cpu().numpy().astype(np.float64)
                )
                h_after_ffn_np = h_out_np - delta_ple_np
                delta_ffn_np = h_after_ffn_np - h_after_attn_np
            else:
                delta_ple_np = None
                h_after_ffn_np = h_out_np.copy()
                delta_ffn_np = h_after_ffn_np - h_after_attn_np

            # MoE routing + shared/routed delta decomposition
            moe_update: RawMoELayerUpdate | None = None
            if lp.moe is not None:
                top_experts = _parse_moe_routing(slot.router_raw, lp.moe)
                if slot.shared_out is not None:
                    shared_t = slot.shared_out.float()
                    if slot.shared_gate_out is not None:
                        gate_t = slot.shared_gate_out.float()
                        if slot.shared_gate_is_linear:
                            gate_t = torch.sigmoid(gate_t)
                        shared_t = shared_t * gate_t
                    delta_shared_np = shared_t.cpu().numpy().astype(np.float64)
                else:
                    delta_shared_np = np.zeros_like(delta_ffn_np)
                # Guarantees exact delta_shared + delta_routed == delta_ffn
                delta_routed_np = delta_ffn_np - delta_shared_np
                moe_update = RawMoELayerUpdate(
                    top_experts=top_experts,
                    delta_shared=delta_shared_np,
                    delta_routed=delta_routed_np,
                )

            raw_layers.append(
                RawLayerTrace(
                    layer_idx=lp.layer_idx,
                    attn_type=lp.attn_type,
                    h_pre=h_pre_np,
                    delta_attn=delta_attn_np,
                    h_after_attn=h_after_attn_np,
                    delta_ffn=delta_ffn_np,
                    h_after_ffn=h_after_ffn_np,
                    delta_ple=delta_ple_np,
                    h_out=h_out_np,
                    moe=moe_update,
                )
            )
            state_tensors_for_lens.append(slot.h_out)

        snapshots, top_candidates, final_probs = self._batched_logit_lens(
            state_tensors_for_lens,
            top_k_logit_lens=top_k_logit_lens,
            top_k_anchors=top_k_anchors,
        )
        out_prob = float(final_probs[output_token.token_id].item())

        return RawTokenTrace(
            step_index=step_index,
            input_token=input_token,
            output_token=output_token,
            h_0=h_0_np,
            input_embedding=h_0_np.copy(),
            layers=raw_layers,
            output_prob=out_prob,
            embedding_logit_lens=snapshots[0],
            layer_logit_lens=snapshots[1:],
            top_candidates=top_candidates,
        )

    def stream_raw_tokens(
        self,
        prompt: str | None = None,
        *,
        num_tokens: int = 12,
        seed: int = 42,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k_logit_lens: int = 5,
        top_k_anchors: int = 6,
        stop_on_eos: bool = True,
    ) -> tuple[StreamSessionInit, Iterator[RawTokenTrace]]:
        if num_tokens < 1:
            raise ValueError("num_tokens must be >= 1")

        prompt_text = prompt if prompt is not None else DEFAULT_HF_PROMPT
        prompt_ids, prompt_refs = self._tokenize_prompt(prompt_text)

        safe_slug = self.model_id.replace("/", "-").replace(" ", "_")
        init = StreamSessionInit(
            trace_id=f"hf-{safe_slug}-{uuid.uuid4().hex[:8]}",
            model=self.metadata,
            prompt=prompt_text,
            prompt_tokens=prompt_refs,
            logit_lens=None,  # Precomputed per-token in PyTorch
        )

        def _generator() -> Iterator[RawTokenTrace]:
            gen = torch.Generator(device="cpu").manual_seed(int(seed))
            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            if isinstance(eos_id, (list, tuple, set)):
                eos_set = {int(x) for x in eos_id if x is not None}
            elif eos_id is not None:
                eos_set = {int(eos_id)}
            else:
                eos_set = set()

            past_key_values: Any = None
            curr_input_ids = prompt_ids
            curr_input_ref = prompt_refs[-1]
            total_seq_len = int(prompt_ids.shape[1])

            with self._hook_session() as buf, torch.no_grad():
                for step_idx in range(num_tokens):
                    buf.reset()
                    attn_mask = torch.ones(
                        (1, total_seq_len), dtype=torch.long, device=self.device
                    )
                    outputs = self._call_model_forward(
                        input_ids=curr_input_ids,
                        attention_mask=attn_mask,
                        past_key_values=past_key_values,
                    )
                    past_key_values = (
                        getattr(outputs, "cache", None)
                        or getattr(outputs, "past_key_values", None)
                    )
                    last_logits = outputs.logits[0, -1, :]

                    next_tid = self._sample_next_token(
                        last_logits,
                        temperature=temperature,
                        top_p=top_p,
                        generator=gen,
                    )
                    output_ref = TokenRef(
                        token_id=next_tid,
                        token=_decode_single_token(self.tokenizer, next_tid),
                    )

                    raw_tok = self._assemble_raw_token(
                        step_index=step_idx,
                        input_token=curr_input_ref,
                        output_token=output_ref,
                        buf=buf,
                        top_k_logit_lens=top_k_logit_lens,
                        top_k_anchors=top_k_anchors,
                    )
                    yield raw_tok

                    if stop_on_eos and next_tid in eos_set:
                        break

                    curr_input_ids = torch.tensor(
                        [[next_tid]], dtype=torch.long, device=self.device
                    )
                    curr_input_ref = output_ref
                    total_seq_len += 1

        return init, _generator()

    def capture_raw_trace(
        self,
        prompt: str | None = None,
        *,
        num_tokens: int = 12,
        seed: int = 42,
        temperature: float = 0.0,
        top_p: float = 0.95,
        top_k_logit_lens: int = 5,
        top_k_anchors: int = 6,
        stop_on_eos: bool = True,
    ) -> RawSequenceTrace:
        init, token_iter = self.stream_raw_tokens(
            prompt=prompt,
            num_tokens=num_tokens,
            seed=seed,
            temperature=temperature,
            top_p=top_p,
            top_k_logit_lens=top_k_logit_lens,
            top_k_anchors=top_k_anchors,
            stop_on_eos=stop_on_eos,
        )
        tokens = list(token_iter)
        return RawSequenceTrace(
            trace_id=init.trace_id,
            model=init.model,
            prompt=init.prompt,
            prompt_tokens=init.prompt_tokens,
            generated_text="".join(t.output_token.token for t in tokens),
            tokens=tokens,
            vocab_tokens=None,
            unembedding_matrix=None,
        )
