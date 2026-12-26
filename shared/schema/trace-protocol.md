# TokenOrbit Trace JSON Protocol (`v1.0.0`)

This document specifies the canonical Trace JSON format exchanged between the TokenOrbit Python backend (`backend/core/schema.py`) and the Three.js / React frontend (`shared/schema/trace.ts`).

The protocol targets hybrid MoE + PLE models such as **Qwen4-35B-A3B** (`hidden_size = 2048`, 40 layers of `[3 × Gated DeltaNet + 1 × QSA]`, 256-choose-8 MoE FFN + 1 shared expert, shallow PLE injection), while remaining cleanly downward-compatible with standard Dense Transformers.

---

Traces with a vocabulary map may include the optional `TokenTrace.universe_projections` extension described in [Universe Pack v1](universe-v1.md). The three standard projections and the default projection retain their original meaning.

## 1. Residual Stream Equations

For each decoded token step $`t \in \{0, \dots, T-1\}`$, starting from the token embedding $`h_0 \in \mathbb{R}^d`$, each transformer block $`l \in \{0, \dots, L-1\}`$ records the exact additive residual updates:

```math
\begin{aligned}
h_{\text{pre}}^{(0)} &= h_0 \\
h_{\text{after\_attn}}^{(l)} &= h_{\text{pre}}^{(l)} + \Delta_{\text{attn}}^{(l)} \\
h_{\text{after\_ffn}}^{(l)} &= h_{\text{after\_attn}}^{(l)} + \Delta_{\text{ffn}}^{(l)} \\
h_{\text{out}}^{(l)} &=
\begin{cases}
h_{\text{after\_ffn}}^{(l)} + \Delta_{\text{ple}}^{(l)} & \text{if PLE injection is active at layer } l \\
h_{\text{after\_ffn}}^{(l)} & \text{otherwise}
\end{cases} \\
h_{\text{pre}}^{(l+1)} &= h_{\text{out}}^{(l)}
\end{aligned}
```

On MoE layers, the FFN update decomposes linearly into shared and routed expert contributions:

```math
\Delta_{\text{ffn}}^{(l)} = \Delta_{\text{shared}}^{(l)} + \Delta_{\text{routed}}^{(l)}
```

---

## 2. Linear 3D Projection & Norm-Direction Decoupling

### 2.1 Strict Linearity Requirement

**UMAP, t-SNE, and other nonlinear dimensionality reductions are strictly prohibited in vector-arrow mode.**

Every projection uses a linear orthonormal basis matrix $`P \in \mathbb{R}^{3 \times d}`$ satisfying:

```math
P P^\top = I_3, \qquad P(h + \Delta) = P(h) + P(\Delta)
```

When a projection defines a centering origin $`\mu \in \mathbb{R}^d`$ (e.g., PCA mean), points map via $`p(h) = P(h - \mu)`$ and displacement vectors map via $`v(\Delta) = P\Delta`$, preserving exact vector-arrow closure:

```math
p(h + \Delta) = p(h) + v(\Delta)
```

### 2.2 Norm-Direction Decoupling

Large Language Models exhibit layer-wise residual norm growth and Massive Activations. Projecting raw states directly causes early layers to collapse near the origin or compresses trajectories onto a 1D line.

TokenOrbit decouples **magnitude** from **direction**:

1. **Raw Norm**: Every residual state and delta preserves its unnormalized high-dimensional L2 norm (`raw_norm`, `h_pre_norm`, `delta_attn_norm`, etc.).
2. **Pre-Projection Normalization $`N(h)`$**:
   - `unit_sphere` (default): $`\tilde{h} = h / (\|h\|_2 + \epsilon)`$ (maps all states onto the unit sphere $`S^{d-1}`$).
   - `rms_norm`: $`\tilde{h} = h / \sqrt{\frac{1}{d}\sum_{i=1}^d h_i^2 + \epsilon}`$ (matches Transformer RMSNorm geometry).
   - `none`: $`\tilde{h} = h`$ (raw space).

Let $`s(h)`$ denote the positive scalar normalization divisor so $`\tilde{h} = h / s(h)`$ (with $`s(h) \equiv 1`$ for `none`). In normalized space, the step deltas are:

```math
\tilde{\Delta}_{\text{attn}} = \tilde{h}_{\text{after\_attn}} - \tilde{h}_{\text{pre}}, \qquad
\tilde{\Delta}_{\text{ffn}} = \tilde{h}_{\text{after\_ffn}} - \tilde{h}_{\text{after\_attn}}, \qquad
\tilde{\Delta}_{\text{ple}} = \tilde{h}_{\text{out}} - \tilde{h}_{\text{after\_ffn}}
```

For MoE FFN decomposition $`\Delta_{\text{ffn}} = \Delta_{\text{shared}} + \Delta_{\text{routed}}`$ with $`s_1 = s(h_{\text{after\_attn}})`$, $`s_2 = s(h_{\text{after\_ffn}})`$, and $`\alpha = \text{shared\_ratio} = \frac{\|\Delta_{\text{shared}}\|_2}{\|\Delta_{\text{shared}}\|_2 + \|\Delta_{\text{routed}}\|_2}`$:

```math
\begin{aligned}
r &= \left(\frac{1}{s_2} - \frac{1}{s_1}\right) h_{\text{after\_attn}} \\
\tilde{\Delta}_{\text{shared}} &= \frac{\Delta_{\text{shared}}}{s_2} + \alpha r \\
\tilde{\Delta}_{\text{routed}} &= \frac{\Delta_{\text{routed}}}{s_2} + (1 - \alpha) r
\end{aligned}
```

This decomposition is **order-independent** and satisfies exact closure in 3D space under every linear projector $`P`$:

```math
P(\tilde{\Delta}_{\text{shared}}) + P(\tilde{\Delta}_{\text{routed}}) = P(\tilde{\Delta}_{\text{ffn}})
```

When `normalization == "none"`, $`s_1 = s_2 = 1 \implies r = 0`$, reducing identically to $`P(\Delta_{\text{shared}}) + P(\Delta_{\text{routed}}) = P(\Delta_{\text{ffn}})`$.

### 2.3 Three Switchable Projectors

| Mode | Scope | Basis Construction | Anchors |
| :--- | :--- | :--- | :--- |
| `semantic_target` *(default)* | Per token | Double Modified Gram-Schmidt on `[input_emb, top1_unemb, top2_unemb]` (with deterministic orthogonal completion if rank-deficient), $`\mu = 0`$ | Input embedding + Top-K candidate unembeddings projected into the exact same basis |
| `global_pca` | Entire sequence | SVD on mean-centered normalized states across all generated tokens and all layers | Input + Top-K candidate unembeddings projected into the shared global PCA frame |
| `layer_pca` | Current token | SVD on mean-centered normalized states across all layers $`0 \dots L-1`$ of the current token | Input + Top-K candidate unembeddings projected into the token's local PCA frame |

---

## 3. Guaranteed 3D Closure Invariants

For every token $`t`$, projection mode $`m`$, and layer $`l \in \{0, \dots, L-1\}`$:

1. `layers[0].h_pre_3d == h0_3d`
2. `layers[l].h_pre_3d + layers[l].delta_attn_3d == layers[l].h_after_attn_3d`
3. `layers[l].h_after_attn_3d + layers[l].delta_ffn_3d == layers[l].h_after_ffn_3d`
4. If `delta_ple_3d != null`: `layers[l].h_after_ffn_3d + layers[l].delta_ple_3d == layers[l].h_out_3d`; else `layers[l].h_out_3d == layers[l].h_after_ffn_3d`
5. For $`l < L - 1`$: `layers[l + 1].h_pre_3d == layers[l].h_out_3d`
6. `layers[L - 1].h_out_3d == final_3d`
7. If `layers[l].moe != null`: `layers[l].moe.shared_delta_3d + layers[l].moe.routed_delta_3d == layers[l].delta_ffn_3d`

---

## 4. Top-Level JSON Structure

```jsonc
{
  "schema_version": "1.0.0",
  "trace_id": "qwen4-35b-a3b-mock-001",
  "created_at": "2026-12-25T14:00:00Z",
  "model": {
    "name": "Qwen4-35B-A3B (Mock)",
    "family": "qwen4",
    "is_mock": true,
    "hidden_size": 2048,
    "num_layers": 40,
    "vocab_size": 151936,
    "attention_pattern": ["deltanet", "deltanet", "deltanet", "qsa", "..."],
    "is_moe": true,
    "moe_config": {
      "num_routed_experts": 256,
      "num_experts_per_tok": 8,
      "num_shared_experts": 1
    },
    "has_ple": true,
    "ple_layers": [0, 1, 2, 3]
  },
  "prompt": "...",
  "prompt_tokens": [{ "token_id": 1001, "token": "In" }],
  "generated_text": "...",
  "normalization": "unit_sphere",
  "default_projection": "semantic_target",
  "available_projections": ["semantic_target", "global_pca", "layer_pca"],
  "global_projections": {
    "global_pca": {
      "mode": "global_pca",
      "normalization": "unit_sphere",
      "axis_labels": ["Global PC1", "Global PC2", "Global PC3"],
      "explained_variance_ratio": [0.42, 0.24, 0.13],
      "orthonormality_error": 1.1e-15
    }
  },
  "tokens": [
    {
      "step_index": 0,
      "input_token": { "token_id": 1007, "token": " along" },
      "output_token": { "token_id": 2001, "token": " smooth" },
      "output_prob": 0.87,
      "embedding": {
        "raw_norm": 3.12,
        "cosine_to_final": 0.14,
        "logit_lens": {
          "top_k": [{ "token": " along", "token_id": 1007, "prob": 0.12 }],
          "entropy": 3.85
        }
      },
      "layers": [
        {
          "layer_idx": 0,
          "attn_type": "deltanet",
          "raw_norm": 4.21,
          "h_pre_norm": 3.12,
          "h_after_attn_norm": 3.55,
          "h_after_ffn_norm": 4.02,
          "delta_attn_norm": 1.18,
          "delta_ffn_norm": 1.64,
          "delta_ple_norm": 0.82,
          "has_ple": true,
          "cosine_to_final": 0.19,
          "logit_lens": { "top_k": ["...5 entries..."], "entropy": 3.71 },
          "moe": {
            "top_experts": [{ "id": 14, "weight": 0.28 }],
            "shared_ratio": 0.36,
            "shared_norm": 0.62,
            "routed_norm": 1.10
          }
        }
      ],
      "projections": {
        "semantic_target": { "...TokenProjectionView..." },
        "global_pca": { "...TokenProjectionView..." },
        "layer_pca": { "...TokenProjectionView..." }
      }
    }
  ]
}
```

---

## 5. Downward Compatibility (Standard Dense Transformer)

For dense models (e.g., GPT-2, Qwen2.5-0.5B, Llama-3-1B):

- `model.is_moe = false`, `model.moe_config = null`
- `model.has_ple = false`, `model.ple_layers = []`
- `model.attention_pattern = ["standard", ..., "standard"]`
- For every layer: `attn_type = "standard"`, `has_ple = false`, `delta_ple_norm = null`, `moe = null`, and in `LayerProjection3D`: `delta_ple_3d = null`, `moe = null`.
