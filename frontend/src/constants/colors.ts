/**
 * TokenOrbit Color & Visual Instrument Constants
 * Dark Scientific Instrument / Precision Oscilloscope Aesthetic
 */

export const CANVAS_BG = "#060913";
export const PANEL_BG = "#0b101d";

export const VECTOR_COLORS = {
  deltanet: "#38bdf8", // Gated DeltaNet linear attention (cyan-blue)
  qsa: "#f59e0b", // Qwen Sparse Attention (amber-orange)
  standard: "#f59e0b", // Standard Dense attention (amber-orange)
  ffn: "#10b981", // Combined MoE FFN / Dense MLP (emerald)
  moeShared: "#2dd4bf", // Split MoE: Shared Expert (teal)
  moeRouted: "#4ade80", // Split MoE: Routed Experts (bright green)
  ple: "#a855f7", // Per-Layer Embedding injection (violet)
  h0: "#e0f2fe", // Initial embedding marker (luminous ice-cyan)
  h0Ring: "#38bdf8",
  selected: "#ffffff",
} as const;

export const ANCHOR_COLORS = {
  input: "#38bdf8", // Input token embedding anchor
  top1: "#facc15", // Predicted top-1 unembedding anchor (gold star)
  top2: "#fb7185", // Runner-up top-2 unembedding anchor (coral rose)
  candidate: "#818cf8", // Other top-K candidates (soft indigo)
} as const;

export const AXIS_COLORS = {
  x: "#38bdf8",
  y: "#facc15",
  z: "#fb7185",
} as const;

export const SAMPLE_PRESETS = [
  {
    id: "qwen4-35b-mock",
    label: "Qwen4-35B-A3B Mock (40L · 12 tok)",
    url: "/samples/qwen4-35b-mock.json",
  },
  {
    id: "real-qwen-smoke",
    label: "Qwen2.5-0.5B-Instruct (Real PyTorch)",
    url: "/samples/real-qwen-smoke.json",
  },
] as const;

export type PlaybackSpeed = 0.5 | 1 | 2 | 4;
export const PLAYBACK_SPEEDS: readonly PlaybackSpeed[] = [0.5, 1, 2, 4];
