/**
 * TokenOrbit Trace JSON Protocol — TypeScript Definitions (v1.0.0)
 *
 * Mirrors `backend/core/schema.py` 1:1.
 * See `shared/schema/trace-protocol.md` for full mathematical invariants.
 */

export const TRACE_SCHEMA_VERSION = "1.0.0" as const;

export type TraceSchemaVersion = typeof TRACE_SCHEMA_VERSION;

/** 3D coordinate or displacement vector [x, y, z]. */
export type Vec3 = [number, number, number];

/** Per-layer attention mechanism type. */
export type AttentionType = "deltanet" | "qsa" | "standard";

/** Supported linear 3D projection modes (UMAP/t-SNE are strictly disallowed for vector arrows). */
export type ProjectionMode = "semantic_target" | "global_pca" | "layer_pca";

/** Pre-projection norm-direction decoupling strategy. */
export type NormalizationMode = "unit_sphere" | "rms_norm" | "none";

/** Semantic role of a projected spatial anchor in 3D space. */
export type AnchorRole = "input" | "top1" | "top2" | "candidate";

export interface MoEConfig {
  /** Total number of routed experts (e.g., 256 in Qwen4-35B-A3B). */
  num_routed_experts: number;
  /** Number of routed experts activated per token (e.g., 8). */
  num_experts_per_tok: number;
  /** Number of always-on shared experts (e.g., 1). */
  num_shared_experts: number;
}

export interface ModelMetadata {
  name: string;
  family: string;
  is_mock: boolean;
  hidden_size: number;
  num_layers: number;
  vocab_size: number;
  /** Length = num_layers; e.g., 10x [deltanet, deltanet, deltanet, qsa] for Qwen4-35B-A3B. */
  attention_pattern: AttentionType[];
  is_moe: boolean;
  moe_config: MoEConfig | null;
  has_ple: boolean;
  /** 0-indexed layer indices where shallow Per-Layer Embedding (PLE) injection is active. */
  ple_layers: number[];
}

export interface TokenRef {
  token_id: number;
  token: string;
}

export interface LogitLensEntry {
  token: string;
  token_id: number;
  prob: number;
  logit?: number | null;
}

export interface LogitLensSnapshot {
  /** Top-5 predicted tokens from applying final norm + unembedding at this residual state. */
  top_k: LogitLensEntry[];
  /** Shannon entropy H(p) = -sum_i p_i ln(p_i) in nats (>= 0). */
  entropy: number;
}

export interface ExpertWeight {
  /** Routed expert ID in [0, num_routed_experts - 1]. */
  id: number;
  /** Normalized routing weight (sum of active top_experts weights = 1.0). */
  weight: number;
}

export interface MoELayerMetrics {
  /** Active routed experts sorted descending by weight (e.g. Top-8 out of 256). */
  top_experts: ExpertWeight[];
  /** Shared expert contribution ratio ||delta_shared|| / (||delta_shared|| + ||delta_routed||). */
  shared_ratio: number;
  /** Raw L2 norm of the shared expert residual contribution ||delta_shared||_2. */
  shared_norm: number;
  /** Raw L2 norm of the routed experts residual contribution ||delta_routed||_2. */
  routed_norm: number;
}

export interface MoELayerProjection3D {
  /** Linear 3D projection of the shared expert FFN delta. */
  shared_delta_3d: Vec3;
  /** Linear 3D projection of the routed experts FFN delta. */
  routed_delta_3d: Vec3;
}

export interface LayerProjection3D {
  layer_idx: number;
  h_pre_3d: Vec3;
  delta_attn_3d: Vec3;
  /** Exact invariant: h_after_attn_3d == h_pre_3d + delta_attn_3d */
  h_after_attn_3d: Vec3;
  delta_ffn_3d: Vec3;
  /** Exact invariant: h_after_ffn_3d == h_after_attn_3d + delta_ffn_3d */
  h_after_ffn_3d: Vec3;
  /** Non-null only when PLE injection is active on this layer. */
  delta_ple_3d: Vec3 | null;
  /** Exact invariant: h_after_ffn_3d + delta_ple_3d (if PLE) else h_after_ffn_3d */
  h_out_3d: Vec3;
  /** Present on MoE layers; exact invariant: shared_delta_3d + routed_delta_3d == delta_ffn_3d */
  moe: MoELayerProjection3D | null;
}

export interface CandidateAnchor {
  token: string;
  token_id: number;
  prob: number;
  role: AnchorRole;
  position_3d: Vec3;
  raw_norm: number;
}

export interface ProjectionMetadata {
  mode: ProjectionMode;
  normalization: NormalizationMode;
  axis_labels: [string, string, string];
  /** Present for PCA-based modes (global_pca, layer_pca); null for semantic_target. */
  explained_variance_ratio: [number, number, number] | null;
  /** Diagnostic max |P P^T - I_3| confirming orthonormality of the 3 x d linear basis. */
  orthonormality_error: number;
}

export interface TokenProjectionView {
  metadata: ProjectionMetadata;
  h0_3d: Vec3;
  final_3d: Vec3;
  /** Projected candidate unembedding anchors (plus input embedding anchor). */
  anchors: CandidateAnchor[];
  layers: LayerProjection3D[];
}

export interface EmbeddingNode {
  /** Raw L2 norm ||h_0||_2 before normalization. */
  raw_norm: number;
  /** Cosine similarity cos(h_0, h_L). */
  cosine_to_final: number;
  logit_lens: LogitLensSnapshot;
}

export interface LayerTrace {
  layer_idx: number;
  attn_type: AttentionType;
  /** Decoupled raw L2 norm ||h_out||_2 of the layer output residual state. */
  raw_norm: number;
  h_pre_norm: number;
  h_after_attn_norm: number;
  h_after_ffn_norm: number;
  delta_attn_norm: number;
  delta_ffn_norm: number;
  delta_ple_norm: number | null;
  has_ple: boolean;
  /** Cosine similarity cos(h_out, h_L) with the token's final residual state. */
  cosine_to_final: number;
  logit_lens: LogitLensSnapshot;
  /** Null for standard Dense Transformer layers. */
  moe: MoELayerMetrics | null;
}

export type UniverseSpace = "output" | "input";
export interface UniverseProjectionView extends TokenProjectionView {
  basis_id: string;
}

export interface TokenTrace {
  step_index: number;
  input_token: TokenRef;
  output_token: TokenRef;
  output_prob: number;
  embedding: EmbeddingNode;
  layers: LayerTrace[];
  projections: Record<ProjectionMode, TokenProjectionView>;
  /** Optional vocabulary PCA. Tied embeddings share the output view. */
  universe_projections?: Partial<Record<UniverseSpace, UniverseProjectionView>> | null;
}

export interface TraceDocument {
  schema_version: TraceSchemaVersion;
  trace_id: string;
  created_at: string;
  model: ModelMetadata;
  prompt: string;
  prompt_tokens: TokenRef[];
  generated_text: string;
  normalization: NormalizationMode;
  default_projection: ProjectionMode;
  available_projections: ProjectionMode[];
  global_projections: Partial<Record<ProjectionMode, ProjectionMetadata>>;
  tokens: TokenTrace[];
}
