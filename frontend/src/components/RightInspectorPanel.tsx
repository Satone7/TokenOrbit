import {
  Activity,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Gauge,
  Sparkles,
} from "lucide-react";
import { useState } from "react";
import type { MoELayerMetrics, TokenTrace, TraceDocument } from "@shared/schema";
import { VECTOR_COLORS } from "../constants/colors";
import type { TimelineStep } from "../types/visualizer";
import { formatPct, formatTokenDisplay } from "../utils/traceTimeline";
import { SparklineCharts } from "./SparklineCharts";

export interface RightInspectorPanelProps {
  trace: TraceDocument;
  token: TokenTrace;
  activeStep: TimelineStep;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onSelectLayer: (layerIdx: number) => void;
}

export function RightInspectorPanel({
  trace,
  token,
  activeStep,
  collapsed,
  onToggleCollapse,
  onSelectLayer,
}: RightInspectorPanelProps) {
  if (collapsed) {
    return (
      <div className="pointer-events-auto absolute top-3 right-3 z-20">
        <button
          type="button"
          onClick={onToggleCollapse}
          title="展开检视器面板"
          className="flex items-center gap-1.5 rounded-lg border border-slate-700/60 bg-[#0b101d]/86 px-2.5 py-2 text-xs text-slate-200 shadow-lg backdrop-blur-md transition hover:border-cyan-400/60 hover:text-cyan-200"
        >
          <ChevronLeft className="h-3.5 w-3.5 text-slate-400" />
          <Activity className="h-3.5 w-3.5 text-cyan-400" />
          <span className="font-mono text-[11px]">Inspector</span>
        </button>
      </div>
    );
  }

  const isEmbedding = activeStep.layerIdx < 0;
  const activeLayer = isEmbedding
    ? null
    : token.layers[activeStep.layerIdx] ?? null;

  const logitLens = activeLayer
    ? activeLayer.logit_lens
    : token.embedding.logit_lens;
  const rawNorm = activeLayer
    ? activeLayer.raw_norm
    : token.embedding.raw_norm;
  const cosToFinal = activeLayer
    ? activeLayer.cosine_to_final
    : token.embedding.cosine_to_final;

  const attnBadge = activeLayer
    ? activeLayer.attn_type === "deltanet"
      ? {
          text: "Gated DeltaNet",
          cls: "border-sky-400/45 bg-sky-500/15 text-sky-300",
        }
      : activeLayer.attn_type === "qsa"
        ? {
            text: "QSA Attention",
            cls: "border-amber-400/50 bg-amber-500/15 text-amber-300",
          }
        : {
            text: "Standard Attn",
            cls: "border-amber-400/45 bg-amber-500/15 text-amber-300",
          }
    : {
        text: "Embedding h₀",
        cls: "border-cyan-400/45 bg-cyan-500/15 text-cyan-200",
      };

  const numRoutedExperts =
    trace.model.moe_config?.num_routed_experts ?? 256;

  return (
    <aside className="pointer-events-auto absolute top-3 right-3 bottom-3 z-20 flex w-80 flex-col overflow-hidden rounded-xl border border-slate-700/50 bg-[#0b101d]/86 shadow-2xl backdrop-blur-md">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-800/80 px-3 py-2.5">
        <div className="flex items-center gap-1.5 text-xs font-medium text-slate-200">
          <Activity className="h-3.5 w-3.5 text-cyan-400" />
          <span>Residual Inspector</span>
        </div>
        <button
          type="button"
          onClick={onToggleCollapse}
          title="折叠检视器面板"
          className="rounded p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
        >
          <ChevronRight className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="instrument-scroll flex-1 space-y-4 overflow-y-auto p-3">
        {/* 1. Active Layer / Substep Telemetry */}
        <section className="space-y-2">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono text-sm font-semibold text-slate-100">
              {isEmbedding
                ? "Embedding h₀"
                : `Layer ${String(activeStep.layerIdx).padStart(2, "0")}`}
            </span>
            <span
              className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${attnBadge.cls}`}
            >
              {attnBadge.text}
            </span>
            {activeLayer?.has_ple && (
              <span className="rounded border border-purple-400/50 bg-purple-500/15 px-1.5 py-0.5 font-mono text-[10px] text-purple-300">
                PLE
              </span>
            )}
            <span className="ml-auto rounded bg-slate-800/90 px-1.5 py-0.5 font-mono text-[9px] uppercase text-slate-300">
              {activeStep.stage}
            </span>
          </div>

          {/* Numeric Readout Grid */}
          <div className="grid grid-cols-2 gap-1.5 font-mono">
            <MetricCell label="Raw ‖h‖₂" value={rawNorm.toFixed(2)} accent="text-cyan-300" />
            <MetricCell
              label="Cos → Final"
              value={cosToFinal.toFixed(4)}
              accent={cosToFinal > 0.7 ? "text-emerald-300" : "text-slate-200"}
            />
            {activeLayer && (
              <>
                <MetricCell
                  label="‖Δ Attn‖₂"
                  value={activeLayer.delta_attn_norm.toFixed(2)}
                  accent={
                    activeLayer.attn_type === "deltanet"
                      ? "text-sky-300"
                      : "text-amber-300"
                  }
                />
                <MetricCell
                  label={activeLayer.moe ? "‖Δ MoE‖₂" : "‖Δ MLP‖₂"}
                  value={activeLayer.delta_ffn_norm.toFixed(2)}
                  accent="text-emerald-300"
                />
                {activeLayer.delta_ple_norm !== null && (
                  <MetricCell
                    label="‖Δ PLE‖₂"
                    value={activeLayer.delta_ple_norm.toFixed(2)}
                    accent="text-purple-300"
                    className="col-span-2"
                  />
                )}
              </>
            )}
          </div>
        </section>

        {/* 2. Logit Lens Top-5 & Shannon Entropy */}
        <section className="space-y-2">
          <div className="flex items-center justify-between">
            <span className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
              <Sparkles className="h-3 w-3 text-amber-400" />
              Logit Lens (Top-5)
            </span>
            <span className="rounded border border-slate-800 bg-slate-950/80 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 tabular-nums">
              H = <span className="text-cyan-300">{logitLens.entropy.toFixed(2)}</span> nats
            </span>
          </div>

          <div className="space-y-1.5 rounded-lg border border-slate-800/90 bg-slate-950/65 p-2.5">
            {logitLens.top_k.map((entry, idx) => {
              const isTarget = entry.token_id === token.output_token.token_id;
              const barPct = Math.min(100, Math.max(1.5, entry.prob * 100));
              return (
                <div key={`${entry.token_id}-${idx}`} className="space-y-0.5">
                  <div className="flex items-center justify-between font-mono text-[11px]">
                    <span className="flex items-center gap-1.5 truncate">
                      <span className="w-3 text-[9px] text-slate-500">
                        {idx + 1}
                      </span>
                      <span
                        className={`truncate ${
                          isTarget
                            ? "font-semibold text-amber-300"
                            : "text-slate-200"
                        }`}
                      >
                        {formatTokenDisplay(entry.token, true)}
                      </span>
                      {isTarget && (
                        <span className="rounded bg-amber-400/20 px-1 text-[8px] text-amber-300">
                          OUT
                        </span>
                      )}
                    </span>
                    <span className="shrink-0 text-[10px] text-slate-300 tabular-nums">
                      {formatPct(entry.prob, 1)}
                    </span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800/90">
                    <div
                      className="h-full rounded-full transition-all duration-150"
                      style={{
                        width: `${barPct}%`,
                        backgroundColor: isTarget
                          ? "#facc15"
                          : idx === 0
                            ? "#38bdf8"
                            : "#64748b",
                      }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        </section>

        {/* 3. Clickable Depth Sparklines (raw_norm & cosine_to_final) */}
        <section className="space-y-1.5">
          <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-slate-400">
            <span className="flex items-center gap-1.5">
              <Gauge className="h-3 w-3 text-cyan-400" />
              Depth Telemetry
            </span>
            <span className="text-[9px] normal-case text-slate-500">
              点击跳转层
            </span>
          </div>
          <SparklineCharts
            token={token}
            activeLayerIdx={activeStep.layerIdx}
            onSelectLayer={onSelectLayer}
          />
        </section>

        {/* 4. MoE Expert Inspector (only rendered when layer.moe !== null; hidden on Dense) */}
        {activeLayer?.moe && (
          <MoEInspectorSection
            moe={activeLayer.moe}
            numRoutedExperts={numRoutedExperts}
          />
        )}
      </div>
    </aside>
  );
}

function MetricCell({
  label,
  value,
  accent,
  className = "",
}: {
  label: string;
  value: string;
  accent: string;
  className?: string;
}) {
  return (
    <div
      className={`rounded-lg border border-slate-800/90 bg-slate-950/65 px-2.5 py-1.5 ${className}`}
    >
      <div className="text-[9px] text-slate-500">{label}</div>
      <div className={`text-xs font-semibold tabular-nums ${accent}`}>
        {value}
      </div>
    </div>
  );
}

function MoEInspectorSection({
  moe,
  numRoutedExperts,
}: {
  moe: MoELayerMetrics;
  numRoutedExperts: number;
}) {
  const [hoveredExpert, setHoveredExpert] = useState<{
    id: number;
    weight: number | null;
  } | null>(null);

  const sharedPct = moe.shared_ratio * 100;
  const routedPct = (1 - moe.shared_ratio) * 100;

  const activeWeightMap = new Map<number, number>();
  let maxWeight = 0.01;
  for (const ew of moe.top_experts) {
    activeWeightMap.set(ew.id, ew.weight);
    if (ew.weight > maxWeight) maxWeight = ew.weight;
  }

  const slotCount = Math.max(numRoutedExperts, 16);
  const cols = slotCount === 256 ? 16 : Math.ceil(Math.sqrt(slotCount));

  return (
    <section className="space-y-2.5 border-t border-slate-800/80 pt-3">
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-1.5 font-mono text-[10px] uppercase tracking-wider text-slate-400">
          <Cpu className="h-3 w-3 text-emerald-400" />
          MoE Experts ({moe.top_experts.length} / {numRoutedExperts})
        </span>
        <span className="font-mono text-[9px] text-teal-300">
          +1 Shared
        </span>
      </div>

      {/* Shared vs Routed Contribution Ratio Bar */}
      <div className="space-y-1.5 rounded-lg border border-slate-800/90 bg-slate-950/65 p-2.5 font-mono text-[10px]">
        <div className="flex items-center justify-between">
          <span style={{ color: VECTOR_COLORS.moeShared }}>
            Shared {sharedPct.toFixed(1)}%
          </span>
          <span style={{ color: VECTOR_COLORS.moeRouted }}>
            Routed {routedPct.toFixed(1)}%
          </span>
        </div>
        <div className="flex h-2 w-full overflow-hidden rounded-full bg-slate-800">
          <div
            style={{
              width: `${sharedPct}%`,
              backgroundColor: VECTOR_COLORS.moeShared,
            }}
          />
          <div
            style={{
              width: `${routedPct}%`,
              backgroundColor: VECTOR_COLORS.moeRouted,
            }}
          />
        </div>
        <div className="flex items-center justify-between text-[9px] text-slate-400 tabular-nums">
          <span>‖Δ_shared‖₂ = {moe.shared_norm.toFixed(2)}</span>
          <span>‖Δ_routed‖₂ = {moe.routed_norm.toFixed(2)}</span>
        </div>
      </div>

      {/* Top-8 Routed Experts Bar Chart */}
      <div className="space-y-1 rounded-lg border border-slate-800/90 bg-slate-950/65 p-2.5 font-mono text-[10px]">
        <div className="mb-1 text-[9px] uppercase tracking-wider text-slate-500">
          Top-{moe.top_experts.length} Routed Weights
        </div>
        {moe.top_experts.map((exp) => (
          <div key={exp.id} className="flex items-center gap-1.5">
            <span className="w-10 shrink-0 text-[10px] text-slate-300 tabular-nums">
              E#{String(exp.id).padStart(3, "0")}
            </span>
            <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-800/90">
              <div
                className="h-full rounded-full"
                style={{
                  width: `${Math.min(100, (exp.weight / maxWeight) * 100)}%`,
                  backgroundColor: VECTOR_COLORS.moeRouted,
                }}
              />
            </div>
            <span className="w-10 shrink-0 text-right text-[10px] text-emerald-300 tabular-nums">
              {formatPct(exp.weight, 1)}
            </span>
          </div>
        ))}
      </div>

      {/* 256-Slot Expert Activation Mini-Grid */}
      <div className="space-y-1.5 rounded-lg border border-slate-800/90 bg-slate-950/65 p-2.5">
        <div className="flex items-center justify-between font-mono text-[9px]">
          <span className="uppercase tracking-wider text-slate-500">
            {slotCount}-Expert Matrix
          </span>
          <span className="text-emerald-300 tabular-nums">
            {hoveredExpert
              ? hoveredExpert.weight !== null
                ? `E#${hoveredExpert.id} · ${formatPct(hoveredExpert.weight, 1)}`
                : `E#${hoveredExpert.id} · idle`
              : `${moe.top_experts.length} active`}
          </span>
        </div>
        <div
          className="grid gap-[2px]"
          style={{ gridTemplateColumns: `repeat(${cols}, minmax(0, 1fr))` }}
          onMouseLeave={() => setHoveredExpert(null)}
        >
          {Array.from({ length: slotCount }, (_, id) => {
            const weight = activeWeightMap.get(id) ?? null;
            const intensity =
              weight !== null ? 0.4 + 0.6 * (weight / maxWeight) : 0;
            return (
              <div
                key={id}
                onMouseEnter={() => setHoveredExpert({ id, weight })}
                title={
                  weight !== null
                    ? `Expert #${id}: ${formatPct(weight, 1)}`
                    : `Expert #${id}: inactive`
                }
                className="aspect-square rounded-[2px] transition-transform hover:scale-125"
                style={{
                  backgroundColor:
                    weight !== null
                      ? `rgba(74, 222, 128, ${intensity.toFixed(2)})`
                      : "rgba(30, 41, 59, 0.72)",
                  boxShadow:
                    weight !== null
                      ? "0 0 5px rgba(74, 222, 128, 0.65)"
                      : undefined,
                }}
              />
            );
          })}
        </div>
      </div>
    </section>
  );
}
