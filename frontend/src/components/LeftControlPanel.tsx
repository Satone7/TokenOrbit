import {
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Eye,
  Layers,
  SlidersHorizontal,
} from "lucide-react";
import type {
  ProjectionMetadata,
  ProjectionMode,
  TraceDocument,
} from "@shared/schema";
import { ANCHOR_COLORS, VECTOR_COLORS } from "../constants/colors";
import type { LayerVisibilityState } from "../types/visualizer";
import { formatPct, formatSci } from "../utils/traceTimeline";

const PROJECTION_OPTIONS: ReadonlyArray<{
  mode: ProjectionMode;
  label: string;
  desc: string;
}> = [
  {
    mode: "semantic_target",
    label: "Semantic",
    desc: "Gram-Schmidt [Input, Top-1, Top-2]",
  },
  {
    mode: "global_pca",
    label: "Global PCA",
    desc: "全序列归一化残差共享 3D 基",
  },
  {
    mode: "layer_pca",
    label: "Layer PCA",
    desc: "当前 Token 全层局部 3D 基",
  },
];

export interface LeftControlPanelProps {
  trace: TraceDocument;
  projectionMode: ProjectionMode;
  projectionMetadata: ProjectionMetadata;
  visibility: LayerVisibilityState;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onChangeProjection: (mode: ProjectionMode) => void;
  onToggleVisibility: (key: keyof LayerVisibilityState) => void;
}

export function LeftControlPanel({
  trace,
  projectionMode,
  projectionMetadata,
  visibility,
  collapsed,
  onToggleCollapse,
  onChangeProjection,
  onToggleVisibility,
}: LeftControlPanelProps) {
  if (collapsed) {
    return (
      <div className="pointer-events-auto absolute top-3 left-3 z-20">
        <button
          type="button"
          onClick={onToggleCollapse}
          title="展开控制面板"
          className="flex items-center gap-1.5 rounded-lg border border-slate-700/60 bg-[#0b101d]/86 px-2.5 py-2 text-xs text-slate-200 shadow-lg backdrop-blur-md transition hover:border-cyan-400/60 hover:text-cyan-200"
        >
          <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
          <span className="font-mono text-[11px]">Controls</span>
          <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
        </button>
      </div>
    );
  }

  const evr = projectionMetadata.explained_variance_ratio;
  const evrTotal = evr ? evr[0] + evr[1] + evr[2] : null;
  const orthoPass = projectionMetadata.orthonormality_error < 1e-10;

  const toggles: Array<{
    key: keyof LayerVisibilityState;
    label: string;
    swatch?: string;
    swatch2?: string;
    disabled?: boolean;
    note?: string;
  }> = [
    {
      key: "deltanet",
      label: "DeltaNet Attn",
      swatch: VECTOR_COLORS.deltanet,
      disabled: !trace.model.attention_pattern.includes("deltanet"),
    },
    {
      key: "qsa",
      label: trace.model.attention_pattern.includes("qsa")
        ? "QSA Attention"
        : "Standard Attn",
      swatch: VECTOR_COLORS.qsa,
    },
    {
      key: "ffn",
      label: trace.model.is_moe ? "MoE FFN" : "MLP / FFN",
      swatch: VECTOR_COLORS.ffn,
    },
    {
      key: "splitMoe",
      label: "Split MoE (Shared / Routed)",
      swatch: VECTOR_COLORS.moeShared,
      swatch2: VECTOR_COLORS.moeRouted,
      disabled: !trace.model.is_moe || !visibility.ffn,
      note: !trace.model.is_moe ? "Dense" : undefined,
    },
    {
      key: "ple",
      label: "PLE Injection",
      swatch: VECTOR_COLORS.ple,
      disabled: !trace.model.has_ple,
      note: !trace.model.has_ple ? "N/A" : undefined,
    },
    {
      key: "anchors",
      label: "Vocab Anchors",
      swatch: ANCHOR_COLORS.top1,
    },
    {
      key: "anchorLabels",
      label: "Anchor Labels",
      disabled: !visibility.anchors,
    },
    {
      key: "unitSphere",
      label: "Unit Sphere & Axes",
      swatch: "#334155",
    },
    {
      key: "ghostTrails",
      label: "Ghost Trails (All Tokens)",
      swatch: "#818cf8",
      disabled: trace.tokens.length <= 1,
    },
    {
      key: "futurePreview",
      label: "Future Path Preview",
      swatch: "#475569",
    },
  ];

  return (
    <aside className="pointer-events-auto absolute top-3 bottom-3 left-3 z-20 flex w-68 flex-col overflow-hidden rounded-xl border border-slate-700/50 bg-[#0b101d]/86 shadow-2xl backdrop-blur-md">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-800/80 px-3 py-2.5">
        <div className="flex items-center gap-1.5 text-xs font-medium text-slate-200">
          <SlidersHorizontal className="h-3.5 w-3.5 text-cyan-400" />
          <span>Projection & Layers</span>
        </div>
        <button
          type="button"
          onClick={onToggleCollapse}
          title="折叠控制面板"
          className="rounded p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
        >
          <ChevronLeft className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="instrument-scroll flex-1 space-y-4 overflow-y-auto p-3">
        {/* 1. Linear 3D Projection Mode */}
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
              Linear 3D Basis
            </span>
            <span className="font-mono text-[9px] text-emerald-400/90">
              P(h+Δ)=P(h)+P(Δ)
            </span>
          </div>

          <div className="grid grid-cols-3 gap-1 rounded-lg border border-slate-800 bg-slate-950/75 p-1">
            {PROJECTION_OPTIONS.map((opt) => {
              const available = trace.available_projections.includes(opt.mode);
              const active = projectionMode === opt.mode;
              return (
                <button
                  key={opt.mode}
                  type="button"
                  disabled={!available}
                  onClick={() => onChangeProjection(opt.mode)}
                  title={opt.desc}
                  className={`rounded-md px-1.5 py-1.5 text-[11px] font-medium transition ${
                    active
                      ? "bg-cyan-500/20 text-cyan-200 ring-1 ring-cyan-400/55"
                      : available
                        ? "text-slate-400 hover:bg-slate-800/80 hover:text-slate-200"
                        : "cursor-not-allowed text-slate-600"
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>

          {/* Projection Diagnostic Badge Card */}
          <div className="space-y-1.5 rounded-lg border border-slate-800/90 bg-slate-950/60 p-2.5 font-mono text-[10px]">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Ortho Error</span>
              <span className="flex items-center gap-1 tabular-nums text-emerald-300">
                {orthoPass && <CheckCircle2 className="h-3 w-3 text-emerald-400" />}
                {formatSci(projectionMetadata.orthonormality_error)}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Norm Mode</span>
              <span className="rounded bg-slate-800/90 px-1.5 py-0.5 text-[9px] text-cyan-300">
                {projectionMetadata.normalization}
              </span>
            </div>

            {evr ? (
              <div className="space-y-1 border-t border-slate-800/80 pt-1.5">
                <div className="flex items-center justify-between text-[9px] text-slate-400">
                  <span>Explained Variance</span>
                  <span className="text-cyan-300 tabular-nums">
                    Σ {evrTotal !== null ? formatPct(evrTotal, 1) : "—"}
                  </span>
                </div>
                {evr.map((ratio, idx) => (
                  <div key={idx} className="flex items-center gap-1.5">
                    <span className="w-7 text-[9px] text-slate-400">
                      PC{idx + 1}
                    </span>
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800">
                      <div
                        className="h-full rounded-full bg-cyan-400/85"
                        style={{
                          width: `${Math.min(100, Math.max(2, ratio * 100))}%`,
                        }}
                      />
                    </div>
                    <span className="w-10 text-right text-[9px] text-slate-300 tabular-nums">
                      {formatPct(ratio, 1)}
                    </span>
                  </div>
                ))}
              </div>
            ) : (
              <div className="space-y-0.5 border-t border-slate-800/80 pt-1.5 text-[9px] text-slate-400">
                {projectionMetadata.axis_labels.map((lbl, idx) => (
                  <div key={idx} className="flex items-center gap-1.5 truncate">
                    <span className="text-slate-500">
                      {["X", "Y", "Z"][idx]}:
                    </span>
                    <span className="truncate text-slate-300">{lbl}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        </section>

        {/* 2. Layer & Visual Visibility Toggles */}
        <section className="space-y-1.5">
          <div className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
            <Layers className="h-3 w-3 text-slate-400" />
            <span>Vector & Scene Layers</span>
          </div>

          <div className="space-y-1">
            {toggles.map((item) => {
              const checked = visibility[item.key] && !item.disabled;
              return (
                <button
                  key={item.key}
                  type="button"
                  disabled={item.disabled}
                  onClick={() => onToggleVisibility(item.key)}
                  className={`flex w-full items-center justify-between rounded-md border px-2.5 py-1.5 text-left text-[11px] transition ${
                    item.disabled
                      ? "cursor-not-allowed border-transparent bg-slate-900/30 text-slate-600"
                      : checked
                        ? "border-slate-700/75 bg-slate-900/85 text-slate-100 hover:border-slate-600"
                        : "border-transparent bg-slate-950/45 text-slate-400 hover:bg-slate-900/60 hover:text-slate-200"
                  }`}
                >
                  <span className="flex items-center gap-2 truncate">
                    {item.swatch ? (
                      <span className="flex items-center gap-0.5">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{
                            backgroundColor: item.swatch,
                            opacity: checked ? 1 : 0.3,
                          }}
                        />
                        {item.swatch2 && (
                          <span
                            className="h-2.5 w-2.5 rounded-full"
                            style={{
                              backgroundColor: item.swatch2,
                              opacity: checked ? 1 : 0.3,
                            }}
                          />
                        )}
                      </span>
                    ) : (
                      <Eye
                        className={`h-3 w-3 ${checked ? "text-cyan-400" : "text-slate-600"}`}
                      />
                    )}
                    <span className="truncate">{item.label}</span>
                  </span>

                  {item.note ? (
                    <span className="font-mono text-[9px] text-slate-600">
                      {item.note}
                    </span>
                  ) : (
                    <span
                      className={`h-3.5 w-6 rounded-full p-0.5 transition-colors ${
                        checked ? "bg-cyan-500/80" : "bg-slate-700/80"
                      }`}
                    >
                      <span
                        className={`block h-2.5 w-2.5 rounded-full bg-white transition-transform ${
                          checked ? "translate-x-2.5" : "translate-x-0"
                        }`}
                      />
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </section>
      </div>

      {/* Keyboard Shortcuts Footer */}
      <div className="border-t border-slate-800/80 bg-slate-950/70 px-3 py-2 font-mono text-[9px] text-slate-500">
        <div className="flex flex-wrap gap-x-3 gap-y-1">
          <span>
            <kbd className="text-slate-300">Space</kbd> Play
          </span>
          <span>
            <kbd className="text-slate-300">←/→</kbd> Step
          </span>
          <span>
            <kbd className="text-slate-300">[/]</kbd> Token
          </span>
          <span>
            <kbd className="text-slate-300">R</kbd> Reset
          </span>
        </div>
      </div>
    </aside>
  );
}
