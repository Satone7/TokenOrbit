import { Database } from "lucide-react";
import type { UniverseState } from "../universe/useUniverse";
import { UniverseControls } from "../universe/Controls";
import {
  ChevronLeft,
  ChevronRight,
  SlidersHorizontal,
  Orbit,
  Keyboard,
  MoveUpRight,
} from "lucide-react";
import type { ProjectionMetadata, ProjectionMode, TraceDocument } from "@shared/schema";
import { ANCHOR_COLORS, AXIS_COLORS, VECTOR_COLORS } from "../constants/colors";
import { useI18n } from "../i18n";
import type { LayerVisibilityState } from "../types/visualizer";
import { formatPct, formatSci } from "../utils/traceTimeline";

type Toggle = {
  key: keyof LayerVisibilityState;
  name: string;
  color?: string;
  hint?: string;
  disabled?: boolean;
};

export interface LeftControlPanelProps {
  trace: TraceDocument;
  onOpenHub: () => void;
  universe: UniverseState;
  projectionMode: ProjectionMode;
  projectionMetadata: ProjectionMetadata;
  hasAnchors: boolean;
  visibility: LayerVisibilityState;
  collapsed: boolean;
  onToggleCollapse: () => void;
  onChangeProjection: (mode: ProjectionMode) => void;
  onToggleVisibility: (key: keyof LayerVisibilityState) => void;
}

export function LeftControlPanel({
  trace,
  onOpenHub,
  universe,
  projectionMode,
  projectionMetadata,
  hasAnchors,
  visibility,
  collapsed,
  onToggleCollapse,
  onChangeProjection,
  onToggleVisibility,
}: LeftControlPanelProps) {
  const { t } = useI18n();
  const { model } = trace;
  const {
    explained_variance_ratio: evr,
    orthonormality_error,
    normalization,
    axis_labels,
  } = projectionMetadata;
  if (collapsed)
    return (
      <button className="tool expand left-3" onClick={onToggleCollapse} title={t.expand}>
        <SlidersHorizontal size={14} />
        {t.controls}
        <ChevronRight size={14} />
      </button>
    );

  const helpFor = (mode: ProjectionMode) =>
    !hasAnchors && mode === "semantic_target" ? t.geometryHelp : t.modeHelp[mode];
  const toggles = (items: Toggle[]) =>
    items.map(({ key, name, color, hint, disabled }) => (
      <button
        key={key}
        type="button"
        role="switch"
        aria-checked={visibility[key] && !disabled}
        disabled={disabled}
        className="layer-switch"
        onClick={() => onToggleVisibility(key)}
        title={hint}
      >
        {color ? <span className="dot" style={{ color }} /> : <span className="ml-3" />}
        {key === "splitMoe" && (
          <span className="dot -ml-2" style={{ color: VECTOR_COLORS.moeRouted }} />
        )}
        {name}
        <span className="switch-track">
          <span />
        </span>
      </button>
    ));

  return (
    <aside className="panel controls">
      <div className="panel-heading">
        <SlidersHorizontal size={15} />
        {t.controls}
        <button onClick={onToggleCollapse} title={t.collapse}>
          <ChevronLeft size={16} />
        </button>
      </div>
      <div
        className="panel-scroll instrument-scroll"
        key={universe.enabled ? universe.selected : "trajectory"}
      >
        {universe.enabled ? (
          <>
            <UniverseControls u={universe} />
            <button className="tool hub-shortcut" onClick={onOpenHub}>
              <Database size={15} />
              {t.hub.title}
            </button>
          </>
        ) : (
          <>
            <section>
              <h3>{t.projection}</h3>
              <div className="segmented modes">
                {(["semantic_target", "global_pca", "layer_pca"] as const).map((mode) => (
                  <button
                    key={mode}
                    disabled={!trace.available_projections.includes(mode)}
                    onClick={() => onChangeProjection(mode)}
                    aria-pressed={projectionMode === mode}
                    title={helpFor(mode)}
                  >
                    {!hasAnchors && mode === "semantic_target" ? t.geometry : t.modes[mode]}
                  </button>
                ))}
              </div>
              <p className="mode-help">{helpFor(projectionMode)}</p>
              <details className="basis">
                <summary>
                  {t.basis}
                  <span className="ml-auto text-cyan-200">
                    {evr ? formatPct(evr[0] + evr[1] + evr[2]) : t.norms[normalization]}
                  </span>
                </summary>
                <div>
                  {t.ortho}
                  <code>{formatSci(orthonormality_error)}</code>
                </div>
                <div>
                  {t.normalization}
                  <span>{t.norms[normalization]}</span>
                </div>
                {evr && <div>{t.variance}</div>}
                {axis_labels.map((label, i) => (
                  <div key={i}>
                    <span style={{ color: Object.values(AXIS_COLORS)[i] }}>{"XYZ"[i]}</span>
                    <span className="break-all">{t.axis(label)}</span>
                    {evr && <code>{formatPct(evr[i])}</code>}
                  </div>
                ))}
                <code>P(h+Δ) = P(h) + P(Δ)</code>
              </details>
            </section>
            <section>
              <h3>
                <MoveUpRight size={14} />
                {t.vectors}
              </h3>
              {toggles([
                ...(model.attention_pattern.includes("deltanet")
                  ? [
                      {
                        key: "deltanet" as const,
                        name: t.deltanet,
                        color: VECTOR_COLORS.deltanet,
                        hint: t.mechanisms.deltanet,
                      },
                    ]
                  : []),
                {
                  key: "qsa",
                  name: model.attention_pattern.includes("qsa")
                    ? t.mechanisms.qsa
                    : t.mechanisms.standard,
                  color: VECTOR_COLORS.qsa,
                },
                { key: "ffn", name: model.is_moe ? t.moe : t.ffn, color: VECTOR_COLORS.ffn },
                ...(model.is_moe
                  ? [
                      {
                        key: "splitMoe" as const,
                        name: t.split,
                        color: VECTOR_COLORS.moeShared,
                        disabled: !visibility.ffn,
                        hint: `${t.shared} / ${t.routed}`,
                      },
                    ]
                  : []),
                ...(model.has_ple
                  ? [{ key: "ple" as const, name: t.ple, color: VECTOR_COLORS.ple }]
                  : []),
              ])}
            </section>
            <section>
              <h3>
                <Orbit size={14} />
                {t.scene}
              </h3>
              {toggles([
                {
                  key: "anchors",
                  name: t.anchors,
                  color: ANCHOR_COLORS.top1,
                  disabled: !hasAnchors,
                },
                {
                  key: "anchorLabels",
                  name: t.anchorLabels,
                  disabled: !hasAnchors || !visibility.anchors,
                },
                { key: "unitSphere", name: t.sphere, color: "#82bad5" },
                {
                  key: "ghostTrails",
                  name: t.ghost,
                  color: "#818cf8",
                  disabled: trace.tokens.length < 2,
                  hint: t.ghostHint,
                },
                { key: "futurePreview", name: t.preview, color: "#64748b", hint: t.previewHint },
              ])}
            </section>
            <section className="key-help">
              <h3>
                <Keyboard size={14} />
                {t.keys}
              </h3>
              <div className="grid grid-cols-2 gap-y-2">
                {[
                  [t.space, t.play],
                  ["← →", t.step],
                  ["[ ]", t.token],
                  ["R", t.reset],
                ].map(([key, name]) => (
                  <span className="flex gap-1.5 items-center" key={key}>
                    <kbd>{key}</kbd>
                    {name}
                  </span>
                ))}
              </div>
            </section>
          </>
        )}
      </div>
    </aside>
  );
}
