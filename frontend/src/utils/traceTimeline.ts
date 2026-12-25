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
  projectionMode: ProjectionMode
): TimelineStep[] {
  const view = token.projections[projectionMode];
  const steps: TimelineStep[] = [
    {
      index: 0,
      layerIdx: -1,
      stage: "h0",
      isQsa: false,
      isPleLayer: false,
      startPos: view.h0_3d,
      endPos: view.h0_3d,
      label: "h₀ Embedding",
      shortLabel: "h₀",
    },
  ];

  for (let i = 0; i < token.layers.length; i++) {
    const layer = token.layers[i];
    const proj = view.layers[i];
    if (!proj) continue;

    const isQsa = layer.attn_type === "qsa";
    const attnLabel =
      layer.attn_type === "deltanet"
        ? "DeltaNet"
        : layer.attn_type === "qsa"
          ? "QSA"
          : "Attn";
    const layerTag = `L${String(layer.layer_idx).padStart(2, "0")}`;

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
      label: `${layerTag} · ${attnLabel}`,
      shortLabel: `${layerTag}·A`,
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
      label: `${layerTag} · ${layer.moe ? "MoE FFN" : "MLP"}`,
      shortLabel: `${layerTag}·F`,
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
        label: `${layerTag} · PLE`,
        shortLabel: `${layerTag}·P`,
      });
    }
  }

  return steps;
}

/** Map a layer index (-1 for h0, 0..L-1 for a layer) to its final timeline step index. */
export function getStepIndexForLayer(
  steps: TimelineStep[],
  layerIdx: number
): number {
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
  const found = steps.find(
    (s) => s.layerIdx === layerIdx && s.stage === stage
  );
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
  if (token === "\n") return "\\n";
  if (token === "\t") return "\\t";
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

/** Runtime structural validation for user-uploaded or dropped Trace JSON files. */
export function validateTraceDocument(
  data: unknown
): { ok: true; doc: TraceDocument } | { ok: false; error: string } {
  if (typeof data !== "object" || data === null) {
    return { ok: false, error: "JSON 根节点必须是对象（TraceDocument）。" };
  }
  const obj = data as Record<string, unknown>;

  if (obj.schema_version !== "1.0.0") {
    return {
      ok: false,
      error: `不支持的 schema_version: ${String(obj.schema_version ?? "缺失")}（当前支持 "1.0.0"）。`,
    };
  }
  if (typeof obj.model !== "object" || obj.model === null) {
    return { ok: false, error: "缺少必需的 model 元数据对象。" };
  }
  const model = obj.model as Record<string, unknown>;
  if (
    typeof model.name !== "string" ||
    typeof model.num_layers !== "number" ||
    typeof model.hidden_size !== "number" ||
    !Array.isArray(model.attention_pattern)
  ) {
    return {
      ok: false,
      error: "model 字段不完整（需包含 name, num_layers, hidden_size, attention_pattern）。",
    };
  }
  if (!Array.isArray(obj.tokens) || obj.tokens.length === 0) {
    return { ok: false, error: "tokens 数组不能为空。" };
  }

  const firstTok = obj.tokens[0] as Record<string, unknown>;
  if (
    typeof firstTok !== "object" ||
    firstTok === null ||
    !Array.isArray(firstTok.layers) ||
    typeof firstTok.projections !== "object" ||
    firstTok.projections === null
  ) {
    return {
      ok: false,
      error: "tokens[0] 缺少 layers 或 projections 字段。",
    };
  }

  const projs = firstTok.projections as Record<string, unknown>;
  const available = Array.isArray(obj.available_projections)
    ? (obj.available_projections as string[])
    : Object.keys(projs);
  if (available.length === 0) {
    return { ok: false, error: "未找到任何有效的 3D 投影视图（projections）。" };
  }
  const defaultProj = String(obj.default_projection ?? available[0]);
  if (!(defaultProj in projs)) {
    return {
      ok: false,
      error: `default_projection "${defaultProj}" 不存在于 tokens[0].projections 中。`,
    };
  }

  return { ok: true, doc: data as TraceDocument };
}
