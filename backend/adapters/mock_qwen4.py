"""Realistic synthetic model adapters for TokenOrbit.

1. `MockQwen4Adapter`:
   Target benchmark model `Qwen4-35B-A3B`:
   - `hidden_size = 2048`
   - `num_layers = 40` with 3:1 hybrid attention `[3 x Gated DeltaNet + 1 x QSA]`
   - MoE FFN: 256 routed experts, top-8 active + 1 always-on shared expert
   - Shallow PLE (Per-Layer Embedding) injection on layers [0, 1, 2, 3], with a
     prominent semantic jump at Layer 2
   - Generates a realistic 12-token decode trajectory in true R^{2048} space with
     genuine Logit Lens computation, sparse power-law MoE routing, periodic QSA
     long-range pulls vs smooth DeltaNet drift, Massive Activation outlier channels,
     and clear second-half convergence toward each target token anchor.

2. `MockDenseAdapter`:
   Compact standard Dense Transformer (`attn_type="standard"`, `is_moe=False`,
   `has_ple=False`) verifying full downward compatibility.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import count

import numpy as np

from core.normalization import normalize_vector
from core.schema import (
    AttentionType,
    ExpertWeight,
    ModelMetadata,
    MoEConfig,
    RawLayerTrace,
    RawMoELayerUpdate,
    RawSequenceTrace,
    RawTokenTrace,
    TokenRef,
)

from .base import BaseModelAdapter

DEFAULT_PROMPT = "In hybrid Transformers, residual streams evolve along"

DEFAULT_PROMPT_TOKENS: list[tuple[int, str]] = [
    (644, "In"),
    (16891, " hybrid"),
    (49822, " Transformers"),
    (11, ","),
    (25904, " residual"),
    (15012, " streams"),
    (21743, " evolve"),
    (3156, " along"),
]


@dataclass(frozen=True)
class _StepSpec:
    token_id: int
    token: str
    competitors: tuple[tuple[int, str], ...]
    # Slight per-token diversity in convergence sharpness and detour angle
    detour_strength: float
    convergence_gain: float


DEFAULT_DECODE_STEPS: tuple[_StepSpec, ...] = (
    _StepSpec(
        token_id=7655,
        token=" smooth",
        competitors=((27411, " curved"), (13142, " linear"), (34219, " sparse"), (41820, " latent")),
        detour_strength=0.92,
        convergence_gain=1.05,
    ),
    _StepSpec(
        token_id=31209,
        token=" geometric",
        competitors=((28914, " semantic"), (58412, " manifold"), (11805, " vector"), (8912, " dynamic")),
        detour_strength=1.08,
        convergence_gain=0.98,
    ),
    _StepSpec(
        token_id=44816,
        token=" trajectories",
        competitors=((14203, " paths"), (39871, " orbits"), (24605, " curves"), (18762, " directions")),
        detour_strength=1.15,
        convergence_gain=1.10,
    ),
    _StepSpec(
        token_id=1526,
        token=" through",
        competitors=((3940, " across"), (2878, " within"), (3156, " along"), (6988, " toward")),
        detour_strength=0.78,
        convergence_gain=1.12,
    ),
    _StepSpec(
        token_id=1550,
        token=" high",
        competitors=((5538, " deep"), (22417, " dense"), (41820, " latent"), (6884, " wide")),
        detour_strength=0.96,
        convergence_gain=1.02,
    ),
    _StepSpec(
        token_id=12,
        token="-",
        competitors=((263, "er"), (398, "ly"), (62, "_"), (220, " ")),
        detour_strength=0.72,
        convergence_gain=1.22,
    ),
    _StepSpec(
        token_id=47910,
        token="dimensional",
        competitors=((19304, "rank"), (4180, "order"), (2188, "level"), (3551, "space")),
        detour_strength=0.88,
        convergence_gain=1.18,
    ),
    _StepSpec(
        token_id=28914,
        token=" semantic",
        competitors=((41820, " latent"), (4612, " feature"), (11805, " vector"), (8874, " hidden")),
        detour_strength=1.10,
        convergence_gain=1.00,
    ),
    _StepSpec(
        token_id=3551,
        token=" space",
        competitors=((61204, " manifolds"), (5302, " states"), (33190, " axes"), (74215, " subspaces")),
        detour_strength=1.04,
        convergence_gain=1.06,
    ),
    _StepSpec(
        token_id=11,
        token=",",
        competitors=((13, "."), (26, ";"), (1380, " where"), (438, " as")),
        detour_strength=0.76,
        convergence_gain=1.14,
    ),
    _StepSpec(
        token_id=52308,
        token=" converging",
        competitors=((48912, " rotating"), (51029, " aligning"), (44102, " drifting"), (63918, " collapsing")),
        detour_strength=1.18,
        convergence_gain=1.04,
    ),
    _StepSpec(
        token_id=23741,
        token=" sharply",
        competitors=((29401, " smoothly"), (15922, " rapidly"), (36218, " cleanly"), (6988, " toward")),
        detour_strength=1.02,
        convergence_gain=1.08,
    ),
)

DISTRACTOR_TOKENS: tuple[tuple[int, str], ...] = (
    (279, " the"),
    (315, " of"),
    (311, " to"),
    (304, " in"),
    (323, " and"),
    (264, " a"),
    (448, " with"),
    (505, " from"),
    (429, " that"),
    (374, " is"),
    (525, " are"),
    (6528, " attention"),
    (17812, " experts"),
    (11264, " layers"),
    (11229, " tokens"),
    (40119, " norms"),
    (24810, " vectors"),
    (11913, " matrix"),
    (71920, " logits"),
    (18421, " context"),
    (22109, " routing"),
    (9342, " layer"),
    (6415, " state"),
    (13908, " token"),
    (29150, " projection"),
    (38104, " orthogonal"),
    (16204, " linear"),
    (19402, " norm"),
    (26815, " sphere"),
    (41205, " entropy"),
    (35802, " cosine"),
    (14912, " output"),
    (1972, " input"),
    (5410, " model"),
    (8321, " flow"),
    (12480, " path"),
)


def _unit_random(rng: np.random.Generator, dim: int) -> np.ndarray:
    v = rng.standard_normal(dim)
    return normalize_vector(v, mode="unit_sphere")


def _orthogonal_to(v: np.ndarray, against: list[np.ndarray]) -> np.ndarray:
    out = np.asarray(v, dtype=np.float64).copy()
    for _ in range(2):
        for u in against:
            out = out - float(np.dot(out, u)) * u
    return normalize_vector(out, mode="unit_sphere")


class _SyntheticVocabulary:
    """Deterministic structured vocabulary with correlated semantic neighborhoods in R^d."""

    def __init__(self, dim: int, seed: int, prompt: str | None) -> None:
        self.dim = dim
        rng = np.random.default_rng(seed)

        seen: dict[int, str] = {}
        for tid, tok in DEFAULT_PROMPT_TOKENS:
            seen[tid] = tok
        for step in DEFAULT_DECODE_STEPS:
            seen[step.token_id] = step.token
            for cid, ctok in step.competitors:
                seen[cid] = ctok
        for tid, tok in DISTRACTOR_TOKENS:
            seen.setdefault(tid, tok)

        # Mock tokenization preserves whitespace and the built-in vocabulary IDs.
        # Only the last prompt token needs an embedding for the first decode step.
        self.prompt = prompt or DEFAULT_PROMPT
        ids = {piece: tid for tid, piece in seen.items()}
        available = (tid for tid in count(1) if tid not in seen)
        self.prompt_tokens: list[TokenRef] = []
        for piece in re.findall(r"\s*\w+|\s*[^\w\s]|\s+$", self.prompt):
            if piece not in ids:
                ids[piece] = next(available)
            self.prompt_tokens.append(TokenRef(token_id=ids[piece], token=piece))
        last = self.prompt_tokens[-1]
        seen[last.token_id] = last.token

        self.tokens: list[TokenRef] = [
            TokenRef(token_id=tid, token=tok) for tid, tok in sorted(seen.items())
        ]
        self.id_to_row: dict[int, int] = {
            ref.token_id: idx for idx, ref in enumerate(self.tokens)
        }

        v_count = len(self.tokens)
        # Draw base embeddings and unembeddings with realistic moderate correlation
        raw_unemb = rng.standard_normal((v_count, dim))
        raw_unemb /= np.linalg.norm(raw_unemb, axis=1, keepdims=True)

        # Inject controlled semantic cluster correlation between each step's top1 & competitors
        for step in DEFAULT_DECODE_STEPS:
            cluster_dir = _unit_random(rng, dim)
            t_idx = self.id_to_row[step.token_id]
            raw_unemb[t_idx] = normalize_vector(
                0.86 * raw_unemb[t_idx] + 0.51 * cluster_dir, mode="unit_sphere"
            )
            for rank, (cid, _) in enumerate(step.competitors):
                c_idx = self.id_to_row[cid]
                coupling = max(0.22, 0.44 - 0.06 * rank)
                raw_unemb[c_idx] = normalize_vector(
                    math.sqrt(1.0 - coupling * coupling) * raw_unemb[c_idx]
                    + coupling * cluster_dir,
                    mode="unit_sphere",
                )

        self.unembedding_matrix: np.ndarray = raw_unemb

        # Input embeddings are distinct from unembeddings with modest lexical correlation
        raw_emb = rng.standard_normal((v_count, dim))
        raw_emb /= np.linalg.norm(raw_emb, axis=1, keepdims=True)
        self.embedding_matrix: np.ndarray = 0.92 * raw_emb + 0.39 * raw_unemb
        self.embedding_matrix /= np.linalg.norm(
            self.embedding_matrix, axis=1, keepdims=True
        )

    def get_ref(self, token_id: int) -> TokenRef:
        return self.tokens[self.id_to_row[token_id]]

    def get_embedding(self, token_id: int, norm: float = 3.2) -> np.ndarray:
        return self.embedding_matrix[self.id_to_row[token_id]] * norm

    def get_unembedding(self, token_id: int) -> np.ndarray:
        return self.unembedding_matrix[self.id_to_row[token_id]].copy()


class MockQwen4Adapter(BaseModelAdapter):
    """High-fidelity mock adapter for Qwen4-35B-A3B.

    Architecture:
      - hidden_size = 2048
      - 40 layers with 3:1 hybrid attention: 10 x [3 x Gated DeltaNet + 1 x QSA]
      - 256-choose-8 MoE FFN + 1 shared expert
      - Shallow PLE injection on layers [0, 1, 2, 3] with prominent Layer 2 PLE jump
    """

    def __init__(
        self,
        *,
        hidden_size: int = 2048,
        num_layers: int = 40,
        num_routed_experts: int = 256,
        num_experts_per_tok: int = 8,
        num_shared_experts: int = 1,
        ple_layers: tuple[int, ...] = (0, 1, 2, 3),
        vocab_size: int = 151936,
    ) -> None:
        if num_layers < 4:
            raise ValueError("MockQwen4Adapter requires at least 4 layers")
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self._num_routed_experts = num_routed_experts
        self._num_experts_per_tok = num_experts_per_tok
        self._num_shared_experts = num_shared_experts
        self._ple_layers = tuple(idx for idx in ple_layers if 0 <= idx < num_layers)
        self._vocab_size = vocab_size
        self._attention_pattern: list[AttentionType] = [
            "qsa" if (layer_idx + 1) % 4 == 0 else "deltanet"
            for layer_idx in range(num_layers)
        ]

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="Qwen4-35B-A3B (Mock)",
            family="qwen4",
            is_mock=True,
            hidden_size=self._hidden_size,
            num_layers=self._num_layers,
            vocab_size=self._vocab_size,
            attention_pattern=list(self._attention_pattern),
            is_moe=True,
            moe_config=MoEConfig(
                num_routed_experts=self._num_routed_experts,
                num_experts_per_tok=self._num_experts_per_tok,
                num_shared_experts=self._num_shared_experts,
            ),
            has_ple=len(self._ple_layers) > 0,
            ple_layers=list(self._ple_layers),
        )

    def _sample_moe_routing(
        self,
        rng: np.random.Generator,
        layer_idx: int,
        step_idx: int,
        prev_top_ids: list[int] | None,
    ) -> list[ExpertWeight]:
        """Sample sparse power-law top-K routing over 256 experts with depth clustering."""
        n_exp = self._num_routed_experts
        k = self._num_experts_per_tok

        # Depth-based specialization across 4 coarse functional bands (0..255)
        depth_frac = layer_idx / max(1, self._num_layers - 1)
        band_center = int(depth_frac * (n_exp - 32)) + 16
        step_offset = (step_idx * 17) % 32 - 16
        center = (band_center + step_offset) % n_exp

        # Circular distance preference + random expert noise + slight layer persistence
        ids = np.arange(n_exp, dtype=np.float64)
        circ_dist = np.minimum(np.abs(ids - center), n_exp - np.abs(ids - center))
        router_logits = -0.055 * circ_dist + rng.normal(0.0, 1.35, size=n_exp)

        if prev_top_ids:
            for rank, eid in enumerate(prev_top_ids[:3]):
                router_logits[eid] += 0.55 / (rank + 1)

        # Select top-K distinct experts and apply sharp softmax for sparse distribution
        top_ids = np.argsort(-router_logits)[:k]
        top_logits = router_logits[top_ids]
        # Amplify gap between rank-1 and rank-8 so routing is visibly sparse (Zipf-like)
        rank_boost = np.linspace(1.65, -0.55, k)
        scaled = (top_logits - float(np.max(top_logits))) * 0.65 + rank_boost
        exp_w = np.exp(scaled - float(np.max(scaled)))
        weights = exp_w / float(np.sum(exp_w))

        order = np.argsort(-weights)
        return [
            ExpertWeight(id=int(top_ids[i]), weight=float(weights[i]))
            for i in order
        ]

    def capture_raw_trace(
        self,
        prompt: str | None = None,
        *,
        num_tokens: int = 12,
        seed: int = 42,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> RawSequenceTrace:
        del temperature, top_p
        if num_tokens < 1:
            raise ValueError("num_tokens must be >= 1")

        rng = np.random.default_rng(seed)
        dim = self._hidden_size
        n_layers = self._num_layers
        vocab = _SyntheticVocabulary(dim=dim, seed=seed + 101, prompt=prompt)
        prompt_refs = vocab.prompt_tokens

        # Build sequence of steps (cycle gracefully if user asks for > 12 tokens)
        steps: list[_StepSpec] = [
            DEFAULT_DECODE_STEPS[i % len(DEFAULT_DECODE_STEPS)] for i in range(num_tokens)
        ]

        # Shared low-rank sequence/depth manifold so Global PCA captures realistic
        # cross-token structure (~45-65% EVR in 3D) while each token keeps unique semantics
        shared_manifold = [
            _unit_random(rng, dim) for _ in range(5)
        ]
        global_ctx_dir = shared_manifold[0]
        depth_early_dir = _orthogonal_to(shared_manifold[1], [global_ctx_dir])
        depth_mid_dir = _orthogonal_to(shared_manifold[2], [global_ctx_dir, depth_early_dir])
        depth_late_dir = _orthogonal_to(
            shared_manifold[3], [global_ctx_dir, depth_early_dir, depth_mid_dir]
        )
        massive_channels = (17 % dim, 1042 % dim)
        massive_dir = np.zeros(dim, dtype=np.float64)
        massive_dir[massive_channels[0]] = 0.78
        massive_dir[massive_channels[1]] = -0.6257795
        massive_dir = normalize_vector(massive_dir, mode="unit_sphere")

        # Shared bank of 256 expert directional signatures
        expert_dirs = rng.standard_normal((self._num_routed_experts, dim))
        expert_dirs /= np.linalg.norm(expert_dirs, axis=1, keepdims=True)

        raw_tokens: list[RawTokenTrace] = []
        generated_pieces: list[str] = []

        prev_token_id = prompt_refs[-1].token_id
        for step_idx, spec in enumerate(steps):
            input_ref = vocab.get_ref(prev_token_id)
            output_ref = vocab.get_ref(spec.token_id)
            generated_pieces.append(output_ref.token)

            init_norm = float(2.8 + 0.50 * rng.random())
            input_emb = vocab.get_embedding(prev_token_id, norm=init_norm)
            h_0 = input_emb.copy()

            # Build rich local geometric frame in R^2048 for this token's evolution
            u_in = normalize_vector(input_emb, mode="unit_sphere")
            u_t1 = vocab.get_unembedding(spec.token_id)
            u_t2 = vocab.get_unembedding(spec.competitors[0][0])
            u_t3 = vocab.get_unembedding(spec.competitors[1][0])

            e_t1_orth = _orthogonal_to(u_t1, [u_in])
            e_t2_orth = _orthogonal_to(u_t2, [u_in, e_t1_orth])
            e_ple_dir = _orthogonal_to(
                0.55 * depth_early_dir
                + 0.34 * u_t2
                + 0.28 * u_t3
                + 0.38 * global_ctx_dir
                + 0.35 * _unit_random(rng, dim),
                [u_in],
            )
            e_ctx_long = _orthogonal_to(
                0.58 * depth_mid_dir
                + 0.42 * global_ctx_dir
                + 0.32 * u_t3
                + 0.32 * _unit_random(rng, dim),
                [u_in, e_t1_orth],
            )
            e_manifold_a = _orthogonal_to(
                0.65 * depth_mid_dir + 0.45 * depth_late_dir + 0.45 * _unit_random(rng, dim),
                [u_in, e_t1_orth, e_t2_orth],
            )
            e_manifold_b = _orthogonal_to(
                0.60 * depth_late_dir + 0.45 * depth_early_dir + 0.50 * _unit_random(rng, dim),
                [u_in, e_t1_orth, e_t2_orth, e_manifold_a],
            )

            h_curr = h_0.copy()
            layers: list[RawLayerTrace] = []
            prev_top_experts: list[int] | None = None

            # Realistic sub-exponential residual norm schedule: ~3.0 at h_0 -> ~105 at L39
            # Keeps every layer's angular evolution visible across all 40 layers.
            for layer_idx in range(n_layers):
                attn_type = self._attention_pattern[layer_idx]
                frac = layer_idx / max(1, n_layers - 1)  # 0.0 -> 1.0
                h_pre = h_curr.copy()
                cur_norm = float(np.linalg.norm(h_pre))

                # Step-budget reference scale grows smoothly (~3 -> ~115 across 40L)
                # Blend with cur_norm gently so residual norm grows realistically without exponential blowup
                ref_scale = 3.0 + 1.55 * layer_idx + 0.035 * (layer_idx**2)
                step_ref = 0.25 * cur_norm + 0.75 * ref_scale

                # -----------------------------------------------------------
                # 1. Attention Residual Update (3:1 Gated DeltaNet vs QSA)
                # -----------------------------------------------------------
                if attn_type == "deltanet":
                    # Smooth, incremental recurrent-like local state progression
                    base_step = 0.072 * step_ref
                    phase = 2.2 * math.pi * frac + 0.42 * step_idx

                    if frac < 0.48:
                        # Early-to-mid DeltaNet: smooth curved drift along contextual manifold
                        dir_vec = (
                            0.44 * e_ctx_long
                            + 0.24 * e_t2_orth * spec.detour_strength
                            + 0.12 * e_t1_orth
                            + 0.36 * math.cos(phase) * e_manifold_a
                            + 0.32 * math.sin(phase) * e_manifold_b
                            + 0.16 * _unit_random(rng, dim)
                        )
                    else:
                        # Second-half DeltaNet: gradual, smooth alignment toward target
                        conv = (frac - 0.48) / 0.52  # 0.0 -> 1.0 over L19..L39
                        dir_vec = (
                            (0.28 + 0.78 * (conv**1.5)) * spec.convergence_gain * u_t1
                            + 0.30 * (1.0 - conv) * e_manifold_b
                            - 0.10 * conv * e_t2_orth
                            - 0.08 * conv * e_ctx_long
                            + 0.16 * (1.0 - 0.4 * conv) * math.cos(phase) * e_manifold_a
                            + 0.10 * _unit_random(rng, dim)
                        )
                    delta_attn = normalize_vector(dir_vec, mode="unit_sphere") * base_step
                else:
                    # QSA (every 4th layer: 3, 7, 11, ..., 39):
                    # Prominent long-range full-attention pull (~2.7x-3.3x larger than DeltaNet)
                    qsa_step = 0.220 * step_ref
                    if layer_idx in (3, 7, 11, 15):
                        # Early-to-mid QSA: strong long-range context pull & top-2 hypothesis competition
                        detour_w = 0.62 * spec.detour_strength if layer_idx in (7, 11) else 0.42
                        t1_w = 0.14 if layer_idx <= 7 else (0.28 if layer_idx == 11 else 0.42)
                        dir_vec = (
                            detour_w * u_t2
                            + t1_w * u_t1
                            + 0.55 * e_ctx_long
                            + 0.34 * depth_mid_dir
                            - 0.30 * u_in
                            + 0.14 * _unit_random(rng, dim)
                        )
                    else:
                        # Second-half QSA (19, 23, 27, 31, 35, 39):
                        # Progressive long-range convergence across the entire second half
                        conv = (layer_idx - 19) / 20.0  # 0.0 at L19 -> 1.0 at L39
                        dir_vec = (
                            (0.42 + 1.15 * (conv**1.4)) * spec.convergence_gain * u_t1
                            + 0.34 * (1.0 - conv) * depth_late_dir
                            - (0.18 + 0.28 * conv) * e_t2_orth
                            - (0.16 + 0.22 * conv) * e_ctx_long
                            - 0.14 * u_in
                            + 0.09 * _unit_random(rng, dim)
                        )
                    delta_attn = normalize_vector(dir_vec, mode="unit_sphere") * qsa_step

                h_after_attn = h_pre + delta_attn

                # -----------------------------------------------------------
                # 2. MoE FFN Update: 256-choose-8 Routed + 1 Shared Expert
                # -----------------------------------------------------------
                top_experts = self._sample_moe_routing(
                    rng=rng,
                    layer_idx=layer_idx,
                    step_idx=step_idx,
                    prev_top_ids=prev_top_experts,
                )
                prev_top_experts = [ew.id for ew in top_experts]

                # Weighted sum of active routed expert signatures in R^2048
                expert_mix = np.zeros(dim, dtype=np.float64)
                for ew in top_experts:
                    expert_mix += ew.weight * expert_dirs[ew.id]
                expert_mix = normalize_vector(expert_mix, mode="unit_sphere")

                attn_norm = float(np.linalg.norm(h_after_attn))
                ffn_ref = 0.25 * attn_norm + 0.75 * ref_scale
                ffn_budget = (0.088 + 0.020 * math.sin(frac * math.pi)) * ffn_ref

                # Shared ratio: ~0.40 early/late stabilization, ~0.26 in mid semantic routing peak
                shared_frac = 0.40 - 0.14 * math.sin(frac * math.pi) + float(rng.uniform(-0.025, 0.025))
                shared_frac = float(np.clip(shared_frac, 0.22, 0.48))

                # Shared expert provides baseline stabilization + mild Massive Activation channel
                massive_gain = 0.24 * math.sin(frac * math.pi) if 4 <= layer_idx <= 32 else 0.05
                shared_dir = (
                    0.35 * depth_late_dir
                    + 0.30 * (u_t1 if frac >= 0.55 else e_ctx_long)
                    + massive_gain * massive_dir
                    + 0.28 * e_manifold_b
                    + 0.14 * _unit_random(rng, dim)
                )
                delta_shared = (
                    normalize_vector(shared_dir, mode="unit_sphere")
                    * (ffn_budget * shared_frac)
                )

                # Routed experts perform sparse semantic disambiguation & late target sharpening
                if frac < 0.48:
                    routed_dir = (
                        0.48 * expert_mix
                        + 0.34 * e_t2_orth * spec.detour_strength
                        + 0.22 * u_t1
                        + 0.28 * u_t3
                        + 0.26 * depth_mid_dir
                        - 0.14 * u_in
                    )
                else:
                    conv = (frac - 0.48) / 0.52
                    routed_dir = (
                        (0.42 + 1.05 * (conv**1.30)) * spec.convergence_gain * u_t1
                        + (0.42 * (1.0 - 0.55 * conv)) * expert_mix
                        - (0.18 + 0.22 * conv) * e_t2_orth
                        - (0.16 * conv) * e_ple_dir
                        - (0.12 * conv) * u_in
                    )
                delta_routed = (
                    normalize_vector(routed_dir, mode="unit_sphere")
                    * (ffn_budget * (1.0 - shared_frac))
                )

                delta_ffn = delta_shared + delta_routed
                h_after_ffn = h_after_attn + delta_ffn

                # -----------------------------------------------------------
                # 3. Shallow PLE Injection (Layers 0..3, with Layer 2 jump)
                # -----------------------------------------------------------
                delta_ple: np.ndarray | None = None
                if layer_idx in self._ple_layers:
                    ffn_norm = float(np.linalg.norm(h_after_ffn))
                    if layer_idx == 2:
                        # Signature Layer 2 PLE跃迁: strong decisive leap out of input embedding
                        ple_mag = 0.58 * max(ffn_norm, 4.0)
                        ple_dir = (
                            0.74 * e_ple_dir
                            + 0.38 * depth_early_dir
                            + 0.28 * e_t2_orth * spec.detour_strength
                            + 0.24 * e_t1_orth
                            - 0.46 * u_in
                            + 0.18 * e_manifold_a
                        )
                    else:
                        # Milder shallow PLE grounding on layers 0, 1, 3
                        scale_by_layer = {0: 0.14, 1: 0.18, 3: 0.15}.get(layer_idx, 0.15)
                        ple_mag = scale_by_layer * max(ffn_norm, 3.2)
                        ple_dir = (
                            0.55 * e_ple_dir
                            + 0.35 * depth_early_dir
                            + 0.25 * e_ctx_long
                            + 0.18 * _unit_random(rng, dim)
                        )
                    delta_ple = normalize_vector(ple_dir, mode="unit_sphere") * ple_mag
                    h_out = h_after_ffn + delta_ple
                else:
                    h_out = h_after_ffn.copy()

                layers.append(
                    RawLayerTrace(
                        layer_idx=layer_idx,
                        attn_type=attn_type,
                        h_pre=h_pre,
                        delta_attn=delta_attn,
                        h_after_attn=h_after_attn,
                        delta_ffn=delta_ffn,
                        h_after_ffn=h_after_ffn,
                        delta_ple=delta_ple,
                        h_out=h_out,
                        moe=RawMoELayerUpdate(
                            top_experts=top_experts,
                            delta_shared=delta_shared,
                            delta_routed=delta_routed,
                        ),
                    )
                )
                h_curr = h_out

            raw_tokens.append(
                RawTokenTrace(
                    step_index=step_idx,
                    input_token=input_ref,
                    output_token=output_ref,
                    h_0=h_0,
                    input_embedding=input_emb,
                    layers=layers,
                )
            )
            prev_token_id = spec.token_id

        # Calibrate temperature so RMSNorm(h_39) @ U^T gives realistic ~0.80-0.95 top-1 prob
        # while early layers maintain high entropy (~3.5-4.3 nats) and mid layers show competition
        logit_temperature = float(math.sqrt(dim) / 7.8)

        return RawSequenceTrace(
            trace_id=f"qwen4-35b-a3b-mock-seed{seed}",
            model=self.metadata,
            prompt=vocab.prompt,
            prompt_tokens=prompt_refs,
            generated_text="".join(generated_pieces),
            tokens=raw_tokens,
            vocab_tokens=vocab.tokens,
            unembedding_matrix=vocab.unembedding_matrix,
            final_norm_weight=None,
            logit_temperature=logit_temperature,
        )


class MockDenseAdapter(BaseModelAdapter):
    """Compact standard Dense Transformer mock adapter for downward compatibility tests."""

    def __init__(
        self,
        *,
        hidden_size: int = 256,
        num_layers: int = 6,
        vocab_size: int = 151936,  # Same token IDs as the Qwen4 synthetic vocabulary.
    ) -> None:
        self._hidden_size = hidden_size
        self._num_layers = num_layers
        self._vocab_size = vocab_size

    @property
    def metadata(self) -> ModelMetadata:
        return ModelMetadata(
            name="Dense-Small-6L (Mock)",
            family="dense-transformer",
            is_mock=True,
            hidden_size=self._hidden_size,
            num_layers=self._num_layers,
            vocab_size=self._vocab_size,
            attention_pattern=["standard"] * self._num_layers,
            is_moe=False,
            moe_config=None,
            has_ple=False,
            ple_layers=[],
        )

    def capture_raw_trace(
        self,
        prompt: str | None = None,
        *,
        num_tokens: int = 4,
        seed: int = 7,
        temperature: float = 0.0,
        top_p: float = 0.95,
    ) -> RawSequenceTrace:
        del temperature, top_p
        rng = np.random.default_rng(seed)
        dim = self._hidden_size
        vocab = _SyntheticVocabulary(dim=dim, seed=seed + 19, prompt=prompt)
        prompt_refs = vocab.prompt_tokens
        steps = [DEFAULT_DECODE_STEPS[i % len(DEFAULT_DECODE_STEPS)] for i in range(num_tokens)]

        raw_tokens: list[RawTokenTrace] = []
        generated_pieces: list[str] = []
        prev_tid = prompt_refs[-1].token_id

        for step_idx, spec in enumerate(steps):
            in_ref = vocab.get_ref(prev_tid)
            out_ref = vocab.get_ref(spec.token_id)
            generated_pieces.append(out_ref.token)

            input_emb = vocab.get_embedding(prev_tid, norm=2.5)
            h_curr = input_emb.copy()
            u_t1 = vocab.get_unembedding(spec.token_id)
            u_t2 = vocab.get_unembedding(spec.competitors[0][0])

            layers: list[RawLayerTrace] = []
            for layer_idx in range(self._num_layers):
                frac = layer_idx / max(1, self._num_layers - 1)
                h_pre = h_curr.copy()
                cur_norm = float(np.linalg.norm(h_pre))

                attn_dir = (
                    (0.35 + 0.65 * frac) * u_t1
                    + (0.45 * (1.0 - frac)) * u_t2
                    + 0.25 * _unit_random(rng, dim)
                )
                delta_attn = normalize_vector(attn_dir, mode="unit_sphere") * (0.28 * cur_norm)
                h_after_attn = h_pre + delta_attn

                ffn_dir = (
                    (0.45 + 0.75 * frac) * u_t1
                    + 0.20 * _unit_random(rng, dim)
                )
                delta_ffn = normalize_vector(ffn_dir, mode="unit_sphere") * (0.30 * float(np.linalg.norm(h_after_attn)))
                h_after_ffn = h_after_attn + delta_ffn

                layers.append(
                    RawLayerTrace(
                        layer_idx=layer_idx,
                        attn_type="standard",
                        h_pre=h_pre,
                        delta_attn=delta_attn,
                        h_after_attn=h_after_attn,
                        delta_ffn=delta_ffn,
                        h_after_ffn=h_after_ffn,
                        delta_ple=None,
                        h_out=h_after_ffn.copy(),
                        moe=None,
                    )
                )
                h_curr = h_after_ffn

            raw_tokens.append(
                RawTokenTrace(
                    step_index=step_idx,
                    input_token=in_ref,
                    output_token=out_ref,
                    h_0=input_emb.copy(),
                    input_embedding=input_emb,
                    layers=layers,
                )
            )
            prev_tid = spec.token_id

        return RawSequenceTrace(
            trace_id=f"dense-small-mock-seed{seed}",
            model=self.metadata,
            prompt=vocab.prompt,
            prompt_tokens=prompt_refs,
            generated_text="".join(generated_pieces),
            tokens=raw_tokens,
            vocab_tokens=vocab.tokens,
            unembedding_matrix=vocab.unembedding_matrix,
            final_norm_weight=None,
            logit_temperature=float(math.sqrt(dim) / 10.0),
        )
