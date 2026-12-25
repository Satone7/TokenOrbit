"""Tests for HFTransformersAdapter on genuine PyTorch Dense & Qwen4-Hybrid architectures.

Covers:
  1. Tiny PyTorch Dense Qwen-style Transformer (RMSNorm, KV-cached Attention, SwiGLU MLP,
     both tied & untied lm_head, plus multimodal wrapper layout):
       - Residual conservation error < 1e-4 & exact match with raw submodule deltas
       - Final-layer Logit Lens alignment with native lm_head output < 1e-4
       - Zero residual hook leakage after normal execution and after exceptions
       - Valid Pydantic TraceDocument & exact 3D vector closure across all 3 projectors
       - Greedy & reproducible top-p sampling, plus MPS smoke test when available
  2. Tiny PyTorch Qwen4-style Hybrid Transformer:
       - 4 layers: 3 x GatedDeltaNet + 1 x QSA
       - Layer 2 PLE injection
       - 8-choose-2 Sparse MoE + 1 gated shared expert
       - Dynamic detection of deltanet/qsa/PLE/MoE, exact Top-2 routing, and exact
         `shared_delta_3d + routed_delta_3d == delta_ffn_3d` closure.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from adapters.hf_transformers import HFTransformersAdapter, probe_model_architecture
from core.schema import TraceDocument


# ---------------------------------------------------------------------------
# Offline Deterministic Tiny Tokenizer
# ---------------------------------------------------------------------------


class TinyTokenizer:
    """Minimal HuggingFace-compatible tokenizer for offline unit tests."""

    def __init__(self, vocab_size: int = 64) -> None:
        base = [
            "<bos>",
            "<eos>",
            "The",
            " capital",
            " of",
            " France",
            " is",
            " Paris",
            " Lyon",
            " smooth",
            " orbit",
            " vector",
            " space",
            ".",
        ]
        self.id_to_tok = [
            base[i] if i < len(base) else f" tok{i}" for i in range(vocab_size)
        ]
        self.tok_to_id = {tok: i for i, tok in enumerate(self.id_to_tok)}
        self.bos_token_id = 0
        self.eos_token_id = 1
        self.vocab_size = vocab_size

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, Any]:
        words = text.split()
        ids = [self.bos_token_id]
        for idx, w in enumerate(words):
            cand = w if idx == 0 else f" {w}"
            if cand in self.tok_to_id:
                ids.append(self.tok_to_id[cand])
            else:
                ids.append(2 + (abs(hash(w)) % (self.vocab_size - 2)))
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(
        self,
        token_ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool = False,
    ) -> str:
        del skip_special_tokens, clean_up_tokenization_spaces
        return "".join(self.id_to_tok[int(i) % len(self.id_to_tok)] for i in token_ids)

    def convert_ids_to_tokens(self, token_id: int) -> str:
        return self.id_to_tok[int(token_id) % len(self.id_to_tok)]


# ---------------------------------------------------------------------------
# Tiny PyTorch Dense Qwen-style Transformer (with KV cache & SwiGLU)
# ---------------------------------------------------------------------------


class TinyRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = x.float().pow(2).mean(dim=-1, keepdim=True)
        normed = x.float() * torch.rsqrt(var + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class TinySelfAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 4) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        bsz, q_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present = (k, v)

        kv_len = k.shape[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)
        if q_len > 1:
            mask = torch.triu(
                torch.full((q_len, kv_len), float("-inf"), device=hidden_states.device, dtype=scores.dtype),
                diagonal=kv_len - q_len + 1,
            )
            scores = scores + mask
        attn_weights = F.softmax(scores.float(), dim=-1).to(hidden_states.dtype)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.hidden_size)
        return self.o_proj(out), present


class TinySwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyQwenDenseLayer(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.input_layernorm = TinyRMSNorm(hidden_size)
        self.self_attn = TinySelfAttention(hidden_size, num_heads=4)
        self.post_attention_layernorm = TinyRMSNorm(hidden_size)
        self.mlp = TinySwiGLUMLP(hidden_size, intermediate_size)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        residual = hidden_states
        attn_out, present = self.self_attn(self.input_layernorm(hidden_states), past_kv=past_kv)
        hidden_states = residual + attn_out

        residual = hidden_states
        ffn_out = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = residual + ffn_out
        return hidden_states, present


class TinyQwenDenseBackbone(nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList(
            [TinyQwenDenseLayer(hidden_size, hidden_size * 2) for _ in range(num_layers)]
        )
        self.norm = TinyRMSNorm(hidden_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = True,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        hidden = self.embed_tokens(input_ids)
        next_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            hidden, present = layer(hidden, past_kv=layer_past)
            if use_cache:
                next_cache.append(present)
        hidden = self.norm(hidden)
        return hidden, (next_cache if use_cache else None)


class TinyQwenDenseForCausalLM(nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        num_layers: int = 3,
        tie_word_embeddings: bool = False,
        seed: int = 1234,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            model_type="qwen2",
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            num_hidden_layers=num_layers,
            tie_word_embeddings=tie_word_embeddings,
            _name_or_path="tiny-qwen-dense",
        )
        self.model = TinyQwenDenseBackbone(vocab_size, hidden_size, num_layers)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
    ) -> Any:
        del attention_mask, return_dict
        hidden, present = self.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        logits = self.lm_head(hidden)
        return SimpleNamespace(logits=logits, past_key_values=present)


class TinyMultimodalWrapper(nn.Module):
    """Mimics VL wrappers exposing `model.language_model.model.layers`."""

    def __init__(self, inner_lm: TinyQwenDenseForCausalLM) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            model_type="qwen3_vl",
            text_config=inner_lm.config,
            _name_or_path="tiny-qwen-vl",
        )
        self.language_model = inner_lm

    def get_input_embeddings(self) -> nn.Module:
        return self.language_model.get_input_embeddings()

    def get_output_embeddings(self) -> nn.Module:
        return self.language_model.get_output_embeddings()

    def forward(self, **kwargs: Any) -> Any:
        return self.language_model(**kwargs)


# ---------------------------------------------------------------------------
# Tiny PyTorch Qwen4-Style Hybrid Architecture (3xDeltaNet + 1xQSA + MoE + PLE)
# ---------------------------------------------------------------------------


class GatedDeltaNetAttention(nn.Module):
    """Lightweight linear gated recurrent attention block named as GatedDeltaNet."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.beta_proj = nn.Linear(hidden_size, hidden_size, bias=True)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = hidden_states.shape
        state = (
            past_state
            if past_state is not None
            else torch.zeros((bsz, dim), device=hidden_states.device, dtype=hidden_states.dtype)
        )
        outs = []
        for t in range(seq_len):
            x_t = hidden_states[:, t, :]
            gate = torch.sigmoid(self.beta_proj(x_t))
            v_t = self.v_proj(x_t)
            state = (1.0 - gate) * state + gate * v_t
            q_t = torch.tanh(self.q_proj(x_t))
            outs.append(self.out_proj(q_t * state))
        return torch.stack(outs, dim=1), state


class QSAAttention(TinySelfAttention):
    """Qwen Sparse Attention (full/sparse attention class for dynamic QSA detection)."""


class Qwen4SparseMoEBlock(nn.Module):
    """8-choose-2 Sparse MoE FFN with 1 gated shared expert."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int = 8,
        top_k: int = 2,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList(
            [TinySwiGLUMLP(hidden_size, intermediate_size) for _ in range(num_experts)]
        )
        self.shared_expert = TinySwiGLUMLP(hidden_size, intermediate_size)
        self.shared_expert_gate = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, dim = hidden_states.shape
        flat = hidden_states.reshape(-1, dim)  # (B*S, d) — mirrors real HF Qwen MoE flattening!

        router_logits = self.gate(flat)
        probs = F.softmax(router_logits.float(), dim=-1)
        top_w, top_ids = torch.topk(probs, k=self.top_k, dim=-1)
        top_w = (top_w / top_w.sum(dim=-1, keepdim=True)).to(hidden_states.dtype)

        routed_out = torch.zeros_like(flat)
        for token_i in range(flat.shape[0]):
            x_i = flat[token_i : token_i + 1]
            for slot in range(self.top_k):
                eid = int(top_ids[token_i, slot].item())
                routed_out[token_i] = routed_out[token_i] + (
                    top_w[token_i, slot] * self.experts[eid](x_i).squeeze(0)
                )

        shared_gate = torch.sigmoid(self.shared_expert_gate(flat))
        shared_out = shared_gate * self.shared_expert(flat)
        return (routed_out + shared_out).view(bsz, seq_len, dim)


class PLEInjection(nn.Module):
    """Per-Layer Embedding residual injection gate."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate(hidden_states)) * self.proj(hidden_states)


class TinyQwen4HybridLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        is_qsa: bool,
        has_ple: bool,
    ) -> None:
        super().__init__()
        self.is_qsa = is_qsa
        self.input_layernorm = TinyRMSNorm(hidden_size)
        if is_qsa:
            self.qsa = QSAAttention(hidden_size, num_heads=4)
        else:
            self.linear_attn = GatedDeltaNetAttention(hidden_size)
        self.post_attention_layernorm = TinyRMSNorm(hidden_size)
        self.mlp = Qwen4SparseMoEBlock(
            hidden_size=hidden_size,
            intermediate_size=hidden_size,
            num_experts=8,
            top_k=2,
        )
        self.ple_inject = PLEInjection(hidden_size) if has_ple else None

    def forward(self, hidden_states: torch.Tensor, past_state: Any = None) -> tuple[torch.Tensor, Any]:
        residual = hidden_states
        normed = self.input_layernorm(hidden_states)
        if self.is_qsa:
            attn_out, present = self.qsa(normed, past_kv=past_state)
        else:
            attn_out, present = self.linear_attn(normed, past_state=past_state)
        hidden_states = residual + attn_out

        residual = hidden_states
        ffn_out = self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = residual + ffn_out

        if self.ple_inject is not None:
            hidden_states = hidden_states + self.ple_inject(hidden_states)

        return hidden_states, present


class TinyQwen4HybridForCausalLM(nn.Module):
    """4-layer Qwen4-style hybrid model: 3xGatedDeltaNet + 1xQSA, Layer 2 PLE, 8-choose-2 MoE + 1 Shared."""

    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        seed: int = 2026,
    ) -> None:
        super().__init__()
        torch.manual_seed(seed)
        self.config = SimpleNamespace(
            model_type="qwen4_moe",
            hidden_size=hidden_size,
            vocab_size=vocab_size,
            num_hidden_layers=4,
            num_experts=8,
            num_experts_per_tok=2,
            layer_types=["deltanet", "deltanet", "deltanet", "qsa"],
            _name_or_path="tiny-qwen4-hybrid",
        )
        backbone = nn.Module()
        backbone.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        backbone.layers = nn.ModuleList(
            [
                TinyQwen4HybridLayer(
                    hidden_size=hidden_size,
                    is_qsa=(idx == 3),
                    has_ple=(idx == 2),
                )
                for idx in range(4)
            ]
        )
        backbone.norm = TinyRMSNorm(hidden_size)
        self.model = backbone
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        past_key_values: list[Any] | None = None,
        use_cache: bool = True,
        return_dict: bool = True,
    ) -> Any:
        del attention_mask, return_dict
        hidden = self.model.embed_tokens(input_ids)
        next_cache: list[Any] = []
        for idx, layer in enumerate(self.model.layers):
            past = past_key_values[idx] if past_key_values is not None else None
            hidden, present = layer(hidden, past_state=past)
            if use_cache:
                next_cache.append(present)
        hidden = self.model.norm(hidden)
        logits = self.lm_head(hidden)
        return SimpleNamespace(logits=logits, past_key_values=(next_cache if use_cache else None))


def _count_total_hooks(model: nn.Module) -> int:
    total = 0
    for mod in model.modules():
        total += len(mod._forward_hooks) + len(mod._forward_pre_hooks)
    return total


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("tie_word_embeddings", [False, True])
def test_hf_adapter_dense_qwen_conservation_logit_lens_and_zero_hooks(
    tie_word_embeddings: bool,
) -> None:
    model = TinyQwenDenseForCausalLM(
        vocab_size=64,
        hidden_size=32,
        num_layers=3,
        tie_word_embeddings=tie_word_embeddings,
        seed=101,
    )
    tokenizer = TinyTokenizer(vocab_size=64)
    adapter = HFTransformersAdapter(model=model, tokenizer=tokenizer, device="cpu")

    # Verify architecture probing
    assert adapter.metadata.is_mock is False
    assert adapter.metadata.hidden_size == 32
    assert adapter.metadata.num_layers == 3
    assert adapter.metadata.vocab_size == 64
    assert adapter.metadata.attention_pattern == ["standard", "standard", "standard"]
    assert adapter.metadata.is_moe is False
    assert adapter.metadata.has_ple is False
    assert _count_total_hooks(model) == 0

    # Capture raw trace (4 tokens, greedy)
    raw_trace = adapter.capture_raw_trace(
        prompt="The capital of France is",
        num_tokens=4,
        seed=42,
        temperature=0.0,
        stop_on_eos=False,
    )
    # Zero residual hooks left behind on the model
    assert _count_total_hooks(model) == 0
    assert len(raw_trace.tokens) == 4
    assert raw_trace.unembedding_matrix is None  # Fast batched PyTorch Logit Lens path!

    # Compare step 0 native forward pass logits vs last-layer Logit Lens
    prompt_ids = tokenizer("The capital of France is", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        native_out = model(input_ids=prompt_ids, use_cache=True)
        native_logits = native_out.logits[0, -1, :].float()
        native_probs = F.softmax(native_logits, dim=-1)

    step0 = raw_trace.tokens[0]
    assert step0.layer_logit_lens is not None
    last_lens = step0.layer_logit_lens[-1]
    expected_entropy = float(
        -(native_probs * torch.log(native_probs.clamp_min(1e-38))).sum().item()
    )
    assert abs(last_lens.entropy - expected_entropy) < 1e-4
    if not tie_word_embeddings:
        assert last_lens.entropy > 0.5  # Guards against entropy clamp precedence bugs
    assert last_lens.top_k[0].token_id == int(torch.argmax(native_logits).item())
    for entry in last_lens.top_k:
        assert entry.logit is not None
        assert abs(entry.logit - float(native_logits[entry.token_id].item())) < 1e-4
        assert abs(entry.prob - float(native_probs[entry.token_id].item())) < 1e-4

    # Verify residual conservation equations < 1e-4 and layer continuity
    for tok in raw_trace.tokens:
        np.testing.assert_allclose(tok.h_0, tok.layers[0].h_pre, atol=1e-4)
        for idx, layer in enumerate(tok.layers):
            layer.validate_equations(atol=1e-4)
            assert layer.delta_ple is None
            assert layer.moe is None
            if idx + 1 < len(tok.layers):
                np.testing.assert_allclose(layer.h_out, tok.layers[idx + 1].h_pre, atol=1e-4)

    # Full TraceDocument Pydantic validation + 3D linear closure across all 3 projections
    doc = adapter.generate_trace(
        prompt="The capital of France is",
        num_tokens=4,
        seed=42,
        temperature=0.0,
    )
    assert _count_total_hooks(model) == 0
    validated = TraceDocument.model_validate(doc.model_dump())
    assert len(validated.tokens) == 4
    for tok in validated.tokens:
        for mode in ("semantic_target", "global_pca", "layer_pca"):
            view = tok.projections[mode]
            assert view.metadata.orthonormality_error < 1e-12
            for l3d in view.layers:
                assert l3d.moe is None
                assert l3d.delta_ple_3d is None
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


def test_hf_adapter_hook_cleanup_on_exception() -> None:
    """Verify context manager removes 100% of hooks even if model.forward raises."""
    model = TinyQwenDenseForCausalLM(vocab_size=32, hidden_size=16, num_layers=2)
    tokenizer = TinyTokenizer(vocab_size=32)

    def _boom(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("Simulated forward failure")

    model.model.layers[1].mlp.forward = _boom  # type: ignore[method-assign]
    adapter = HFTransformersAdapter(model=model, tokenizer=tokenizer, device="cpu")

    with pytest.raises(RuntimeError, match="Simulated forward failure"):
        adapter.capture_raw_trace("The capital", num_tokens=2)

    assert _count_total_hooks(model) == 0


def test_hf_adapter_multimodal_wrapper_probe_and_sampling() -> None:
    inner = TinyQwenDenseForCausalLM(vocab_size=64, hidden_size=32, num_layers=2, seed=55)
    wrapped = TinyMultimodalWrapper(inner)
    tokenizer = TinyTokenizer(vocab_size=64)

    probe = probe_model_architecture(wrapped)
    assert len(probe.layers) == 2
    assert probe.hidden_size == 32

    adapter = HFTransformersAdapter(model=wrapped, tokenizer=tokenizer, device="cpu")
    doc1 = adapter.generate_trace(
        prompt="The capital of France",
        num_tokens=3,
        temperature=0.8,
        top_p=0.9,
        seed=777,
    )
    doc2 = adapter.generate_trace(
        prompt="The capital of France",
        num_tokens=3,
        temperature=0.8,
        top_p=0.9,
        seed=777,
    )
    assert [t.output_token.token_id for t in doc1.tokens] == [
        t.output_token.token_id for t in doc2.tokens
    ]
    assert _count_total_hooks(wrapped) == 0


def test_hf_adapter_qwen4_hybrid_deltanet_qsa_ple_and_moe() -> None:
    """Verify dynamic probing & exact hook capture on a 4L Qwen4-style hybrid architecture."""
    model = TinyQwen4HybridForCausalLM(vocab_size=64, hidden_size=32, seed=2026)
    tokenizer = TinyTokenizer(vocab_size=64)
    adapter = HFTransformersAdapter(model=model, tokenizer=tokenizer, device="cpu")

    # 1. Dynamic architecture metadata check
    meta = adapter.metadata
    assert meta.num_layers == 4
    assert meta.hidden_size == 32
    assert meta.attention_pattern == ["deltanet", "deltanet", "deltanet", "qsa"]
    assert meta.is_moe is True
    assert meta.moe_config is not None
    assert meta.moe_config.num_routed_experts == 8
    assert meta.moe_config.num_experts_per_tok == 2
    assert meta.moe_config.num_shared_experts == 1
    assert meta.has_ple is True
    assert meta.ple_layers == [2]

    # 2. Capture raw trace and verify residual equations, PLE, MoE routing & shared/routed split
    raw = adapter.capture_raw_trace(
        prompt="The capital of France is",
        num_tokens=3,
        seed=42,
        temperature=0.0,
        stop_on_eos=False,
    )
    assert _count_total_hooks(model) == 0
    assert len(raw.tokens) == 3

    # Manually check step 0 against direct reference calculation on layer 2 PLE & MoE gate
    prompt_ids = tokenizer("The capital of France is", return_tensors="pt")["input_ids"]
    captured_ref: dict[str, torch.Tensor] = {}

    def _ref_ple_hook(_m: nn.Module, _i: Any, o: torch.Tensor) -> None:
        captured_ref["ple_l2"] = o[0, -1, :].detach().clone()

    def _ref_gate_hook(_m: nn.Module, _i: Any, o: torch.Tensor) -> None:
        captured_ref["gate_l2"] = o[-1, :].detach().clone()

    def _ref_shared_hook(_m: nn.Module, _i: Any, o: torch.Tensor) -> None:
        captured_ref["shared_l2"] = o[-1, :].detach().clone()

    def _ref_sgate_hook(_m: nn.Module, _i: Any, o: torch.Tensor) -> None:
        captured_ref["sgate_l2"] = o[-1, :].detach().clone()

    h_handles = [
        model.model.layers[2].ple_inject.register_forward_hook(_ref_ple_hook),
        model.model.layers[2].mlp.gate.register_forward_hook(_ref_gate_hook),
        model.model.layers[2].mlp.shared_expert.register_forward_hook(_ref_shared_hook),
        model.model.layers[2].mlp.shared_expert_gate.register_forward_hook(_ref_sgate_hook),
    ]
    try:
        with torch.no_grad():
            ref_out = model(input_ids=prompt_ids, use_cache=True)
    finally:
        for h in h_handles:
            h.remove()

    # Last layer Logit Lens aligns with native lm_head < 1e-4
    ref_logits = ref_out.logits[0, -1, :].float()
    step0_last_lens = raw.tokens[0].layer_logit_lens[-1]  # type: ignore[index]
    assert step0_last_lens.top_k[0].token_id == int(torch.argmax(ref_logits).item())
    assert abs(step0_last_lens.top_k[0].logit - float(ref_logits[step0_last_lens.top_k[0].token_id])) < 1e-4  # type: ignore[operator]

    # Exact Layer 2 PLE delta & gated shared expert delta match < 1e-4
    l2 = raw.tokens[0].layers[2]
    assert l2.delta_ple is not None
    np.testing.assert_allclose(
        l2.delta_ple,
        captured_ref["ple_l2"].float().numpy().astype(np.float64),
        atol=1e-4,
    )
    assert l2.moe is not None
    ref_shared_gated = (
        torch.sigmoid(captured_ref["sgate_l2"].float())
        * captured_ref["shared_l2"].float()
    ).numpy().astype(np.float64)
    np.testing.assert_allclose(l2.moe.delta_shared, ref_shared_gated, atol=1e-4)

    # Exact Top-2 expert IDs & normalized weights match router output
    ref_probs = F.softmax(captured_ref["gate_l2"].float(), dim=-1)
    ref_w, ref_ids = torch.topk(ref_probs, k=2)
    ref_w = ref_w / ref_w.sum()
    assert [e.id for e in l2.moe.top_experts] == ref_ids.tolist()
    np.testing.assert_allclose(
        [e.weight for e in l2.moe.top_experts],
        ref_w.tolist(),
        atol=1e-5,
    )

    # Full TraceDocument validation & 3D linear closure (including MoE shared+routed & PLE)
    doc = adapter.generate_trace(
        prompt="The capital of France is",
        num_tokens=3,
        seed=42,
        temperature=0.0,
    )
    assert _count_total_hooks(model) == 0
    TraceDocument.model_validate(doc.model_dump())

    for tok in doc.tokens:
        assert [l.attn_type for l in tok.layers] == [
            "deltanet",
            "deltanet",
            "deltanet",
            "qsa",
        ]
        assert [l.has_ple for l in tok.layers] == [False, False, True, False]

        for layer in tok.layers:
            assert layer.moe is not None
            assert len(layer.moe.top_experts) == 2
            assert sum(e.weight for e in layer.moe.top_experts) == pytest.approx(1.0, abs=1e-5)

        for mode in ("semantic_target", "global_pca", "layer_pca"):
            view = tok.projections[mode]
            assert view.metadata.orthonormality_error < 1e-12
            for idx, l3d in enumerate(view.layers):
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
                assert l3d.moe is not None
                np.testing.assert_allclose(
                    np.array(l3d.moe.shared_delta_3d) + np.array(l3d.moe.routed_delta_3d),
                    np.array(l3d.delta_ffn_3d),
                    atol=1e-10,
                )
                if idx == 2:
                    assert l3d.delta_ple_3d is not None
                    np.testing.assert_allclose(
                        np.array(l3d.h_after_ffn_3d) + np.array(l3d.delta_ple_3d),
                        np.array(l3d.h_out_3d),
                        atol=1e-10,
                    )
                else:
                    assert l3d.delta_ple_3d is None
                    np.testing.assert_allclose(
                        np.array(l3d.h_after_ffn_3d),
                        np.array(l3d.h_out_3d),
                        atol=1e-10,
                    )


@pytest.mark.skipif(
    not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
    reason="Apple Silicon MPS not available",
)
def test_hf_adapter_apple_silicon_mps_smoke() -> None:
    model = TinyQwenDenseForCausalLM(vocab_size=48, hidden_size=32, num_layers=2, seed=9)
    tokenizer = TinyTokenizer(vocab_size=48)
    adapter = HFTransformersAdapter(model=model, tokenizer=tokenizer, device="mps")
    assert adapter.device.type == "mps"

    doc = adapter.generate_trace(prompt="The capital of France is", num_tokens=2, seed=42)
    assert len(doc.tokens) == 2
    assert _count_total_hooks(model) == 0
