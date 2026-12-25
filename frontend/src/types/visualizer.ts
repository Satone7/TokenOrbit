import type { AttentionType, Vec3 } from "@shared/schema";

export type SubstepStage = "h0" | "attn" | "ffn" | "ple";

export interface TimelineStep {
  /** Fine-grained timeline index (0 = h0, then attn -> ffn [-> ple] per layer). */
  index: number;
  /** -1 for Embedding (h0), 0..L-1 for transformer layers. */
  layerIdx: number;
  stage: SubstepStage;
  attnType?: AttentionType;
  isQsa: boolean;
  isPleLayer: boolean;
  startPos: Vec3;
  endPos: Vec3;
  delta?: Vec3;
  label: string;
  shortLabel: string;
}

export interface LayerVisibilityState {
  deltanet: boolean;
  qsa: boolean;
  ffn: boolean;
  splitMoe: boolean;
  ple: boolean;
  anchors: boolean;
  anchorLabels: boolean;
  unitSphere: boolean;
  ghostTrails: boolean;
  futurePreview: boolean;
}

export const DEFAULT_VISIBILITY: LayerVisibilityState = {
  deltanet: true,
  qsa: true,
  ffn: true,
  splitMoe: false,
  ple: true,
  anchors: true,
  anchorLabels: true,
  unitSphere: true,
  ghostTrails: false,
  futurePreview: true,
};
