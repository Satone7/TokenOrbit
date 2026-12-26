import type { ErrorKey } from "../i18n/messages";
import type {
  ProjectionMode,
  TokenProjectionView,
  TokenTrace,
  TraceDocument,
  Vec3,
} from "@shared/schema";
import type { TimelineStep } from "../types/visualizer";

/** Add two 3D vectors accurately. */
export function addVec3(a: Vec3, b: Vec3): Vec3 {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

/** Scale a 3D vector by a scalar. */
export function scaleVec3(v: Vec3, s: number): Vec3 {
  return [v[0] * s, v[1] * s, v[2] * s];
}

/** Euclidean length of a 3D vector. */
export function lenVec3(v: Vec3): number {
  return Math.hypot(v[0], v[1], v[2]);
}

/** Build ordered fine-grained timeline steps covering h0 and every layer's attn -> ffn [-> ple]. */
export function buildTimelineSteps(
  token: TokenTrace,
  projectionMode: ProjectionMode,
  view: TokenProjectionView = token.projections[projectionMode]
): TimelineStep[] {
  const steps: TimelineStep[] = [
    {
      index: 0,
      layerIdx: -1,
      stage: "h0",
      isQsa: false,
      isPleLayer: false,
      startPos: view.h0_3d,
      endPos: view.h0_3d,
    },
  ];

  for (let i = 0; i < token.layers.length; i++) {
    const layer = token.layers[i];
    const proj = view.layers[i];
    if (!proj) continue;

    const isQsa = layer.attn_type === "qsa";

    steps.push({
      index: steps.length,
      layerIdx: layer.layer_idx,
      stage: "attn",
      attnType: layer.attn_type,
      isQsa,
      isPleLayer: layer.has_ple,
      startPos: proj.h_pre_3d,
      endPos: proj.h_after_attn_3d,
      delta: proj.delta_attn_3d,
    });

    steps.push({
      index: steps.length,
      layerIdx: layer.layer_idx,
      stage: "ffn",
      attnType: layer.attn_type,
      isQsa,
      isPleLayer: layer.has_ple,
      startPos: proj.h_after_attn_3d,
      endPos: proj.h_after_ffn_3d,
      delta: proj.delta_ffn_3d,
    });

    if (layer.has_ple && proj.delta_ple_3d !== null) {
      steps.push({
        index: steps.length,
        layerIdx: layer.layer_idx,
        stage: "ple",
        attnType: layer.attn_type,
        isQsa,
        isPleLayer: true,
        startPos: proj.h_after_ffn_3d,
        endPos: proj.h_out_3d,
        delta: proj.delta_ple_3d,
      });
    }
  }

  return steps;
}

/** Map a layer index (-1 for h0, 0..L-1 for a layer) to its final timeline step index. */
export function getStepIndexForLayer(steps: TimelineStep[], layerIdx: number): number {
  if (layerIdx < 0) return 0;
  for (let i = steps.length - 1; i >= 0; i--) {
    if (steps[i].layerIdx === layerIdx) {
      return steps[i].index;
    }
  }
  return 0;
}

/** Find the exact timeline step index for a (layerIdx, stage) pair. */
export function getStepIndexForSubstep(
  steps: TimelineStep[],
  layerIdx: number,
  stage: TimelineStep["stage"]
): number {
  const found = steps.find((s) => s.layerIdx === layerIdx && s.stage === stage);
  return found ? found.index : getStepIndexForLayer(steps, layerIdx);
}

/**
 * Compute uniform visual scale factor so any normalization mode fits smoothly
 * inside the radius-1.0 reference unit sphere.
 * For `unit_sphere`, scale is strictly `1.0` (exact mathematical unit sphere).
 */
export function computeViewScale(view: TokenProjectionView): number {
  if (view.metadata.normalization === "unit_sphere") {
    return 1.0;
  }
  let maxR = lenVec3(view.h0_3d);
  for (const a of view.anchors) {
    maxR = Math.max(maxR, lenVec3(a.position_3d));
  }
  for (const l of view.layers) {
    maxR = Math.max(
      maxR,
      lenVec3(l.h_after_attn_3d),
      lenVec3(l.h_after_ffn_3d),
      lenVec3(l.h_out_3d)
    );
  }
  return maxR > 1e-6 ? 1.0 / maxR : 1.0;
}

/** Format token text visibly (showing leading space with subtle middot marker if desired). */
export function formatTokenDisplay(token: string, showLeadingSpace = false): string {
  token = token.replaceAll("\n", "\\n").replaceAll("\t", "\\t").replaceAll("\r", "\\r");
  if (token === " ") return "␣";
  if (showLeadingSpace && token.startsWith(" ")) {
    return `·${token.slice(1)}`;
  }
  return token;
}

/** Format scientific small errors like `4.44e-16`. */
export function formatSci(value: number): string {
  if (!Number.isFinite(value)) return "—";
  if (value === 0) return "0.00e+0";
  return value.toExponential(2);
}

/** Format percentage cleanly. */
export function formatPct(ratio: number, digits = 1): string {
  return `${(ratio * 100).toFixed(digits)}%`;
}

const vector = (v: unknown) => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite);
const isToken = (v: TokenTrace["input_token"]) =>
  typeof v?.token === "string" && Number.isInteger(v.token_id);
const validState = (s: TokenTrace["embedding"]) =>
  Number.isFinite(s?.raw_norm) &&
  Number.isFinite(s.cosine_to_final) &&
  Number.isFinite(s.logit_lens?.entropy) &&
  Array.isArray(s.logit_lens.top_k) &&
  s.logit_lens.top_k.every((e) => isToken(e) && Number.isFinite(e.prob));

/** Check every rendered token and projection, including incremental WebSocket tokens. */
export function tokenError(
  tok: TokenTrace,
  index: number,
  depth: number,
  modes: ProjectionMode[]
): ErrorKey | null {
  if (
    tok?.step_index !== index ||
    !isToken(tok.input_token) ||
    !isToken(tok.output_token) ||
    !Number.isFinite(tok.output_prob) ||
    !validState(tok.embedding) ||
    !Array.isArray(tok.layers) ||
    tok.layers.length !== depth ||
    !tok.layers.every(
      (l, i) =>
        l?.layer_idx === i &&
        validState(l) &&
        ["deltanet", "qsa", "standard"].includes(l.attn_type) &&
        Number.isFinite(l.delta_attn_norm) &&
        Number.isFinite(l.delta_ffn_norm) &&
        (l.delta_ple_norm == null || Number.isFinite(l.delta_ple_norm)) &&
        (!l.moe ||
          (Number.isFinite(l.moe.shared_ratio) &&
            Number.isFinite(l.moe.shared_norm) &&
            Number.isFinite(l.moe.routed_norm) &&
            Array.isArray(l.moe.top_experts) &&
            l.moe.top_experts.every((e) => Number.isInteger(e?.id) && Number.isFinite(e.weight))))
    )
  )
    return "token";
  const views: [ProjectionMode, TokenProjectionView][] = modes.map((mode) => [
    mode,
    tok.projections?.[mode],
  ]);
  if (tok.universe_projections != null) {
    if (!tok.universe_projections.output) return "projection";
    for (const [space, view] of Object.entries(tok.universe_projections)) {
      if (
        !["input", "output"].includes(space) ||
        !view ||
        typeof view.basis_id !== "string" ||
        !view.basis_id
      )
        return "projection";
      views.push(["global_pca", view]);
    }
  }
  for (const [mode, view] of views) {
    const meta = view?.metadata;
    if (
      meta?.mode !== mode ||
      !vector(view.h0_3d) ||
      !vector(view.final_3d) ||
      !Number.isFinite(meta.orthonormality_error) ||
      !["unit_sphere", "rms_norm", "none"].includes(meta.normalization) ||
      !Array.isArray(meta.axis_labels) ||
      meta.axis_labels.length !== 3 ||
      !meta.axis_labels.every((label) => typeof label === "string") ||
      (meta.explained_variance_ratio != null && !vector(meta.explained_variance_ratio)) ||
      !Array.isArray(view.anchors) ||
      !view.anchors.every(
        (a) =>
          isToken(a) &&
          ["input", "top1", "top2", "candidate"].includes(a.role) &&
          Number.isFinite(a.prob) &&
          vector(a.position_3d)
      ) ||
      !Array.isArray(view.layers) ||
      view.layers.length !== depth ||
      !view.layers.every(
        (l, i) =>
          l?.layer_idx === i &&
          vector(l.h_pre_3d) &&
          vector(l.h_after_attn_3d) &&
          vector(l.h_after_ffn_3d) &&
          vector(l.h_out_3d) &&
          vector(l.delta_attn_3d) &&
          vector(l.delta_ffn_3d) &&
          (!tok.layers[i].has_ple || vector(l.delta_ple_3d)) &&
          (!l.moe || (vector(l.moe.shared_delta_3d) && vector(l.moe.routed_delta_3d)))
      )
    )
      return "projection";
  }
  return null;
}

export function validateTraceDocument(
  data: unknown
): { ok: true; doc: TraceDocument } | { ok: false; error: ErrorKey; index?: number } {
  const doc = data as TraceDocument;
  if (doc?.schema_version !== "1.0.0") return { ok: false, error: "schema" };
  const model = doc.model;
  if (
    typeof doc.trace_id !== "string" ||
    typeof model?.name !== "string" ||
    !Number.isInteger(model.num_layers) ||
    model.num_layers <= 0 ||
    !Number.isInteger(model.hidden_size) ||
    !Array.isArray(model.attention_pattern) ||
    !Array.isArray(doc.prompt_tokens) ||
    !doc.prompt_tokens.every(isToken) ||
    (model.moe_config &&
      (!Number.isSafeInteger(model.moe_config.num_routed_experts) ||
        model.moe_config.num_routed_experts < 1 ||
        !Number.isInteger(model.moe_config.num_shared_experts)))
  ) {
    return { ok: false, error: "model" };
  }
  if (!Array.isArray(doc.tokens) || !doc.tokens.length) return { ok: false, error: "empty" };
  const modes = doc.available_projections;
  if (
    !Array.isArray(modes) ||
    !modes.includes(doc.default_projection) ||
    !modes.every((m) => ["semantic_target", "global_pca", "layer_pca"].includes(m))
  ) {
    return { ok: false, error: "projection" };
  }
  for (const [index, token] of doc.tokens.entries()) {
    const error = tokenError(token, index, model.num_layers, modes);
    if (error) return { ok: false, error, index };
  }
  return { ok: true, doc };
}
