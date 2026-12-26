import type { UniverseState } from "../universe/useUniverse";
import { StarInspector } from "../universe/Controls";
import { useI18n } from "../i18n";
import {
  Activity,
  ArrowRight,
  ChevronLeft,
  ChevronRight,
  Cpu,
  ChartNoAxesCombined,
  Info,
} from "lucide-react";
import { useState } from "react";
import type { MoELayerMetrics, TokenTrace, TraceDocument } from "@shared/schema";
import { VECTOR_COLORS } from "../constants/colors";
import type { TimelineStep } from "../types/visualizer";
import { formatPct, formatTokenDisplay } from "../utils/traceTimeline";
import { SparklineCharts } from "./SparklineCharts";

export interface RightInspectorPanelProps {
  trace: TraceDocument;
  universe: UniverseState;
  token: TokenTrace;
  activeStep: TimelineStep;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onSelectLayer: (layerIdx: number) => void;
}

export function RightInspectorPanel({
  trace,
  universe,
  token,
  activeStep,
  collapsed,
  onToggleCollapse,
  onSelectLayer,
}: RightInspectorPanelProps) {
  const { t } = useI18n();
  if (collapsed)
    return (
      <button className="tool expand right-3" title={t.expand} onClick={onToggleCollapse}>
        <ChevronLeft size={14} />
        <Activity size={14} />
        {universe.browseName ? t.hub.stars : t.inspector}
      </button>
    );

  const layer = token.layers[activeStep.layerIdx];
  // The protocol records Logit Lens and cosine at layer boundaries only.
  const state = layer ?? token.embedding;
  const lens = state.logit_lens;
  const first = token.embedding.logit_lens.top_k[0];
  const current = lens.top_k[0];
  const config = trace.model.moe_config;

  return (
    <aside className="panel inspector">
      <div className="panel-heading">
        <Activity size={16} />
        {universe.browseName ? t.hub.stars : t.inspector}
        <button onClick={onToggleCollapse} title={t.collapse}>
          <ChevronRight size={16} />
        </button>
      </div>
      <div
        className="panel-scroll instrument-scroll"
        key={universe.enabled ? universe.selected : "trajectory"}
      >
        {universe.stars && <StarInspector u={universe} step={activeStep} />}
        {!universe.browseName &&
          (!universe.stars || (universe.overlay && universe.selected < 0)) && (
            <>
              <section>
                <div className="flex items-center justify-between gap-2">
                  <strong className="text-[16px] font-semibold">
                    {layer ? t.layer(layer.layer_idx) : t.embedding}
                  </strong>
                  <span
                    className="step-tag"
                    style={{
                      color: layer
                        ? activeStep.stage === "attn"
                          ? VECTOR_COLORS[layer.attn_type]
                          : activeStep.stage === "ple"
                            ? "#c084fc"
                            : "#36dfb0"
                        : VECTOR_COLORS.h0,
                    }}
                  >
                    {layer ? t.stage[activeStep.stage] : "h₀"}
                  </span>
                </div>
                {layer && (
                  <div className="flex gap-1.5 items-center text-xs text-slate-300 mt-1">
                    <span className="dot" style={{ color: VECTOR_COLORS[layer.attn_type] }} />
                    {t.mechanisms[layer.attn_type]}
                    {layer.has_ple && " · PLE"}
                  </div>
                )}
                <div className="metrics">
                  <div>
                    {t.norm}
                    <strong className="text-sky-300">{state.raw_norm.toFixed(2)}</strong>
                  </div>
                  <div>
                    {t.similarity}
                    <strong className="text-emerald-300">{state.cosine_to_final.toFixed(4)}</strong>
                  </div>
                </div>
                {layer && (
                  <div className="deltas">
                    <span>
                      Δ {t.attention} <code>{layer.delta_attn_norm.toFixed(2)}</code>
                    </span>
                    <span>
                      Δ {layer.moe ? "MoE" : "MLP"} <code>{layer.delta_ffn_norm.toFixed(2)}</code>
                    </span>
                    {layer.delta_ple_norm != null && (
                      <span>
                        Δ PLE <code>{layer.delta_ple_norm.toFixed(2)}</code>
                      </span>
                    )}
                  </div>
                )}
              </section>
              <section>
                <h3 title={t.lensHelp}>
                  {t.lens}
                  <Info size={13} />
                  <span className="ml-auto text-slate-400 font-normal">
                    {layer ? t.outputMetrics : t.embedding}
                  </span>
                </h3>
                {current ? (
                  <>
                    <div className="prediction">
                      <span>{t.prediction}</span>
                      {first && layer && (
                        <>
                          <code title={t.initial}>{formatTokenDisplay(first.token, true)}</code>
                          <ArrowRight size={13} />
                        </>
                      )}
                      <code title={current.token}>{formatTokenDisplay(current.token, true)}</code>
                    </div>
                    {lens.top_k.map((entry, i) => {
                      const output = entry.token_id === token.output_token.token_id;
                      return (
                        <div className="lens-row" key={i}>
                          <span className="text-slate-500">{i + 1}</span>
                          <code className={output ? "text-amber-200" : ""} title={entry.token}>
                            {formatTokenDisplay(entry.token, true)}
                          </code>
                          {output && <span className="output-tag">{t.output}</span>}
                          <div className="probability">
                            <div
                              style={{
                                width: formatPct(entry.prob, 3),
                                background: output ? "#fbbf24" : i === 0 ? "#38bdf8" : "#758ba7",
                              }}
                            />
                          </div>
                          <span>
                            {entry.prob > 0 && entry.prob < 0.0005
                              ? "<0.1%"
                              : formatPct(entry.prob)}
                          </span>
                        </div>
                      );
                    })}
                    <div className="flex justify-between text-xs text-slate-400 mt-2">
                      {t.entropy}
                      <span className="text-slate-200 tabular-nums">
                        {lens.entropy.toFixed(2)} {t.nats}
                      </span>
                    </div>
                  </>
                ) : (
                  <div className="text-xs leading-relaxed text-slate-300">
                    <strong className="text-cyan-200">{t.noPrediction}</strong>
                    <p className="my-1.5">{t.offlineLens}</p>
                    <code className="block rounded border border-sky-900 bg-slate-950 p-2 break-words select-text">
                      tokenorbit-compile --hf-model MODEL RAW_DIR -o trace.json
                    </code>
                  </div>
                )}
              </section>
              <section>
                <h3>
                  <ChartNoAxesCombined size={14} />
                  {t.trends}
                  <span className="ml-auto text-slate-400 font-normal">{t.jump}</span>
                </h3>
                <SparklineCharts
                  token={token}
                  activeLayerIdx={activeStep.layerIdx}
                  onSelectLayer={onSelectLayer}
                />
              </section>
              {layer?.moe && config && (
                <MoEInspectorSection
                  moe={layer.moe}
                  numRoutedExperts={config.num_routed_experts}
                  numShared={config.num_shared_experts}
                />
              )}
            </>
          )}
      </div>
    </aside>
  );
}

function MoEInspectorSection({
  moe,
  numRoutedExperts,
  numShared,
}: {
  moe: MoELayerMetrics;
  numRoutedExperts: number;
  numShared: number;
}) {
  const { t } = useI18n();
  const [hovered, setHovered] = useState<number | null>(null);
  const weights = new Map(moe.top_experts.map((e) => [e.id, e.weight]));
  const maxWeight = moe.top_experts.reduce((max, e) => Math.max(max, e.weight), 0.01);
  const weightOf = (id: number) => (weights.has(id) ? formatPct(weights.get(id)!) : t.idle);
  return (
    <section className="experts">
      <h3>
        <Cpu size={14} />
        {t.experts}{" "}
        <span className="ml-auto font-normal text-slate-400">
          {weights.size} / {numRoutedExperts} · {numShared} {t.shared}
        </span>
      </h3>
      <div className="flex justify-between" style={{ color: VECTOR_COLORS.moeShared }}>
        <span>
          {t.shared} {formatPct(moe.shared_ratio)}
        </span>
        <span style={{ color: VECTOR_COLORS.moeRouted }}>
          {t.routed} {formatPct(1 - moe.shared_ratio)}
        </span>
      </div>
      <div className="probability my-1.5" style={{ background: VECTOR_COLORS.moeRouted }}>
        <div style={{ background: VECTOR_COLORS.moeShared, width: formatPct(moe.shared_ratio) }} />
      </div>
      <div className="flex justify-between text-slate-400">
        <span>
          {t.norm} {moe.shared_norm.toFixed(2)}
        </span>
        <span>
          {t.norm} {moe.routed_norm.toFixed(2)}
        </span>
      </div>
      <h4>{t.weights}</h4>
      {moe.top_experts.map((e) => (
        <div className="flex gap-2 items-center h-5" key={e.id}>
          <code className="w-9">#{e.id}</code>
          <div className="probability flex-1">
            <div
              style={{
                background: VECTOR_COLORS.moeRouted,
                width: formatPct(e.weight / maxWeight),
              }}
            />
          </div>
          <span className="w-11 text-right text-green-300">{formatPct(e.weight)}</span>
        </div>
      ))}
      {numRoutedExperts <= 1024 && (
        <>
          <h4 className="flex justify-between">
            {t.matrix}
            <span>
              {hovered === null ? t.active(weights.size) : `#${hovered} · ${weightOf(hovered)}`}
            </span>
          </h4>
          <div
            className="grid gap-0.5"
            onMouseLeave={() => setHovered(null)}
            style={{ gridTemplateColumns: `repeat(${Math.ceil(Math.sqrt(numRoutedExperts))},1fr)` }}
          >
            {Array.from({ length: numRoutedExperts }, (_, id) => (
              <div
                key={id}
                className="aspect-square rounded-[2px] hover:outline"
                title={`${t.expert} #${id} · ${weightOf(id)}`}
                onMouseEnter={() => setHovered(id)}
                style={{
                  background: weights.has(id)
                    ? `rgba(74,222,128,${0.4 + (0.6 * weights.get(id)!) / maxWeight})`
                    : "#1e2d41",
                }}
              />
            ))}
          </div>
        </>
      )}
    </section>
  );
}
