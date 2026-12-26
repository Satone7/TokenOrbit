import type { UniverseState } from "../../universe/useUniverse";
import { colors, point } from "../../universe/pack";
import { TokenSearch, UniverseNotice } from "../../universe/Controls";
import { UniverseStarfield } from "./UniverseStarfield";
import { OrbitControls } from "@react-three/drei";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Focus, Info, RotateCcw, Move3D } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import type { ProjectionMode, TraceDocument, Vec3 } from "@shared/schema";
import { ANCHOR_COLORS, AXIS_COLORS, VECTOR_COLORS } from "../../constants/colors";
import { useI18n } from "../../i18n";
import type { LayerVisibilityState, TimelineStep } from "../../types/visualizer";
import {
  computeViewScale,
  formatPct,
  formatTokenDisplay,
  scaleVec3,
} from "../../utils/traceTimeline";
import { GhostTrails } from "./GhostTrails";
import {
  ProjectedLabelsLayer,
  ProjectedLabelsSync,
  type ScreenLabelItem,
} from "./ProjectedLabelsOverlay";
import { ResidualTrajectory } from "./ResidualTrajectory";
import { AXIS_EXTENT, Starlight, UnitSphereAndAxes } from "./UnitSphereAndAxes";
import { VocabAnchors } from "./VocabAnchors";

type Preset = "perspective" | "front" | "top" | "focus";
const cameraPosition: Vec3 = [2.06, 1.33, 2.43];
const cameraOptions = { position: cameraPosition, fov: 42, near: 0.003, far: 50 };
const glOptions = {
  antialias: true,
  alpha: false,
  powerPreference: "high-performance",
  toneMapping: THREE.ACESFilmicToneMapping,
} as const;

function CameraController({
  step,
  scale,
  preset,
  flight,
  onMove,
}: {
  step: TimelineStep;
  scale: number;
  preset: Preset | null;
  flight: { target: Vec3; distance: number } | null;
  onMove: () => void;
}) {
  const controls = useRef<OrbitControlsImpl>(null);
  const { camera, size } = useThree();
  const destination = useRef<{ eye: THREE.Vector3; target: THREE.Vector3 } | null>(null);
  const manual = useRef(false);
  const focus = preset === "focus" ? step : null;

  useEffect(() => {
    if (!controls.current) return;
    if (!preset) {
      if (flight) {
        const target = new THREE.Vector3(...flight.target);
        const eye = camera.position
          .clone()
          .sub(controls.current.target)
          .setLength(flight.distance)
          .add(target);
        destination.current = { eye, target };
      }
      return;
    }
    const target = new THREE.Vector3();
    const eye = new THREE.Vector3(...cameraPosition);
    const distance = Math.max(3.46, (3.2 * size.height) / size.width);
    if (focus) {
      const start = new THREE.Vector3(...focus.startPos).multiplyScalar(scale);
      const end = new THREE.Vector3(...focus.endPos).multiplyScalar(scale);
      target.lerpVectors(start, end, 0.5);
      eye
        .copy(camera.position)
        .sub(controls.current.target)
        .setLength(THREE.MathUtils.clamp(start.distanceTo(end) * 3.8, 0.065, 2.2))
        .add(target);
    } else {
      if (preset === "top") eye.set(0, 1, 0.0001);
      if (preset === "front") eye.set(0, 0, 1);
      eye.setLength(distance);
    }
    destination.current = { eye, target };
  }, [camera, preset, focus, scale, size.width, size.height, flight]);
  useFrame((_, dt) => {
    const dest = destination.current,
      orbit = controls.current;
    if (!dest || !orbit) return;
    const k = 1 - Math.exp((flight ? -8 : -16) * Math.min(0.05, dt));
    camera.position.lerp(dest.eye, k);
    orbit.target.lerp(dest.target, k);
    if (
      camera.position.distanceToSquared(dest.eye) + orbit.target.distanceToSquared(dest.target) <
      1e-7
    ) {
      camera.position.copy(dest.eye);
      orbit.target.copy(dest.target);
      destination.current = null;
    }
    orbit.update();
  });
  return (
    <OrbitControls
      ref={controls}
      makeDefault
      enableDamping
      dampingFactor={0.095}
      rotateSpeed={0.72}
      zoomSpeed={0.86}
      minDistance={0.05}
      maxDistance={9}
      onStart={() => {
        manual.current = true;
      }}
      onEnd={() => {
        manual.current = false;
      }}
      onChange={() => {
        if (manual.current) {
          destination.current = null;
          onMove();
        }
      }}
    />
  );
}

export interface ResidualSceneCanvasProps {
  trace: TraceDocument;
  universe: UniverseState;
  activeTokenIndex: number;
  projectionMode: ProjectionMode;
  steps: TimelineStep[];
  activeStepIndex: number;
  hoveredStepIndex: number | null;
  progressiveMode: boolean;
  visibility: LayerVisibilityState;
  resetCounter: number;
  onResetCamera: () => void;
  onSelectStep: (stepIndex: number) => void;
  onHoverStep: (stepIndex: number | null) => void;
  onSelectToken: (tokenIndex: number) => void;
}

export function ResidualSceneCanvas({
  trace,
  universe: u,
  activeTokenIndex,
  projectionMode,
  steps,
  activeStepIndex,
  hoveredStepIndex,
  progressiveMode,
  visibility,
  resetCounter,
  onResetCamera,
  onSelectStep,
  onHoverStep,
  onSelectToken,
}: ResidualSceneCanvasProps) {
  const token = trace.tokens[activeTokenIndex] ?? trace.tokens[0];
  const view = u.view ?? token.projections[projectionMode];
  const { stars, selected, neighbors, select, selection } = u;
  const showPath = (!u.enabled || !!stars) && (!stars || u.overlay);

  const [hoveredAnchorIdx, setHoveredAnchorIdx] = useState<number | null>(null);
  const labelDomRefs = useRef<Map<string, HTMLDivElement>>(new Map());

  const sceneScale = useMemo(() => {
    if (!stars) return computeViewScale(view);
    const scale = (!u.browseName && trace.model.is_mock ? 0.98 : 1.12) / stars.meta.radius;
    return showPath && view.metadata.normalization !== "unit_sphere"
      ? Math.min(scale, computeViewScale(view))
      : scale;
  }, [view, stars, trace.model.is_mock, showPath, u.browseName]);
  const flight = useMemo(
    () =>
      stars && selected >= 0 && selection
        ? {
            target: scaleVec3(point(stars, selected), sceneScale),
            distance: THREE.MathUtils.clamp(
              (neighbors.at(-1)?.distance ?? 0.15) * sceneScale * 3.85,
              0.055,
              2.25
            ),
          }
        : null,
    [stars, selected, selection, neighbors, sceneScale]
  );

  const { t } = useI18n();
  const [preset, setPreset] = useState<Preset | null>("perspective");
  useEffect(() => {
    setPreset("perspective");
    u.clear();
  }, [resetCounter, u.clear]);
  useEffect(() => {
    setPreset(flight ? null : "perspective");
  }, [flight, u.enabled]);
  useEffect(() => {
    setHoveredAnchorIdx(null);
  }, [view, visibility.anchors]);
  const active = steps[activeStepIndex];
  const path = useMemo(
    () => (showPath ? steps.map((s) => scaleVec3(s.endPos, sceneScale)) : []),
    [steps, sceneScale, showPath]
  );

  const screenLabels = useMemo<ScreenLabelItem[]>(() => {
    const labels: ScreenLabelItem[] = [];
    const { axis_labels, explained_variance_ratio: evr } = view.metadata;
    const showAnchors = visibility.anchors && visibility.anchorLabels;
    if (stars && selected >= 0) {
      for (const i of [selected, ...neighbors.map((n) => n.index)]) {
        const color = colors[stars.categories[i]];
        labels.push({
          id: "star-" + i,
          position: scaleVec3(point(stars, i), sceneScale),
          color,
          priority: i === selected ? 7 : 2,
          content: (
            <button
              className="anchor-chip sky-chip"
              style={{ borderColor: color + "99" }}
              onClick={() => select(i)}
              title={stars.texts[i]}
            >
              <i className="dot" style={{ color }} />
              <code>{formatTokenDisplay(stars.texts[i], true) || "#" + stars.ids[i]}</code>
              {i === selected && <span>#{stars.ids[i]}</span>}
            </button>
          ),
        });
      }
    }
    if (!u.enabled && visibility.unitSphere)
      axis_labels.forEach((label, i) => {
        const position: Vec3 = [0, 0, 0];
        position[i] = AXIS_EXTENT;
        const color = Object.values(AXIS_COLORS)[i];
        const compact =
          showAnchors &&
          projectionMode === "semantic_target" &&
          view.anchors.some((a) => a.role === ["input", "top1", "top2"][i]);
        labels.push({
          id: `axis-${i}`,
          position,
          priority: 1,
          color,
          content: (
            <div className="axis-chip">
              <b style={{ color }}>{"XYZ"[i]}</b>
              {!compact && <span>{t.axis(label)}</span>}
              {evr && <span className="text-cyan-300">{formatPct(evr[i])}</span>}
            </div>
          ),
        });
      });
    if (!u.enabled && visibility.anchors)
      view.anchors.forEach((a, i) => {
        const hover = hoveredAnchorIdx === i || (a.role === "input" && hoveredStepIndex === 0);
        if (!visibility.anchorLabels && !hover) return;
        const color = ANCHOR_COLORS[a.role];
        const priority = hover ? 5 : { input: 3, top1: 4, top2: 2, candidate: 0 }[a.role];
        labels.push({
          id: `anchor-${i}`,
          position: scaleVec3(a.position_3d, sceneScale),
          color,
          priority,
          content: (
            <div className="anchor-chip" style={{ borderColor: color + (priority ? "87" : "55") }}>
              {priority > 0 && <b style={{ color }}>{t.roles[a.role]}</b>}
              <code>{formatTokenDisplay(a.token, true)}</code>
              {a.role !== "input" && (
                <span>{a.prob > 0 && a.prob < 0.0005 ? "<0.1%" : formatPct(a.prob)}</span>
              )}
            </div>
          ),
        });
      });
    const hovered = hoveredStepIndex === null ? null : steps[hoveredStepIndex];
    if (hovered && selected < 0 && showPath) {
      const state = token.layers[hovered.layerIdx] ?? token.embedding;
      const best = state.logit_lens.top_k[0];
      labels.push({
        id: "hover",
        position: scaleVec3(hovered.endPos, sceneScale),
        priority: 6,
        color: "#67e8f9",
        content: (
          <div className="hover-chip">
            <strong className="text-cyan-200">{t.stepLabel(hovered)}</strong>
            <div>
              {t.norm} {state.raw_norm.toFixed(2)} · {t.similarity}{" "}
              {state.cosine_to_final.toFixed(2)}
            </div>
            {best && (
              <div>
                {t.top1} <code>{formatTokenDisplay(best.token, true)}</code> ·{" "}
                {formatPct(best.prob)}
              </div>
            )}
          </div>
        ),
      });
    }
    return labels;
  }, [
    view,
    projectionMode,
    hoveredAnchorIdx,
    hoveredStepIndex,
    sceneScale,
    steps,
    token,
    t,
    stars,
    selected,
    neighbors,
    select,
    showPath,
    u.enabled,
    visibility.unitSphere,
    visibility.anchors,
    visibility.anchorLabels,
  ]);

  const { model } = trace;
  const legend = [
    {
      show: model.attention_pattern.includes("deltanet") && visibility.deltanet,
      color: VECTOR_COLORS.deltanet,
      label: "DeltaNet",
    },
    {
      show: visibility.qsa,
      color: VECTOR_COLORS.qsa,
      label: model.attention_pattern.includes("qsa") ? "QSA" : t.attention,
    },
    ...(visibility.splitMoe && model.is_moe
      ? [
          { show: visibility.ffn, color: VECTOR_COLORS.moeShared, label: t.shared },
          { show: visibility.ffn, color: VECTOR_COLORS.moeRouted, label: t.routed },
        ]
      : [{ show: visibility.ffn, color: VECTOR_COLORS.ffn, label: model.is_moe ? t.moe : t.ffn }]),
    { show: model.has_ple && visibility.ple, color: VECTOR_COLORS.ple, label: "PLE" },
  ].filter((m) => m.show);
  const warning =
    !u.enabled &&
    visibility.ghostTrails &&
    trace.tokens.length > 1 &&
    projectionMode !== "global_pca";
  return (
    <div className="stage" style={{ cursor: hoveredStepIndex !== null ? "pointer" : "grab" }}>
      <Canvas dpr={[1, 2]} camera={cameraOptions} gl={glOptions}>
        <CameraController
          step={active}
          scale={sceneScale}
          preset={!showPath && preset === "focus" ? "perspective" : preset}
          flight={flight}
          onMove={() => setPreset(null)}
        />
        <ProjectedLabelsSync items={screenLabels} domRefs={labelDomRefs} path={path} />
        <Starlight universe={u.enabled} />
        {stars && (
          <UniverseStarfield
            blockPick={showPath && hoveredStepIndex !== null}
            u={u}
            stars={stars}
            scale={sceneScale}
            center={active.endPos}
          />
        )}
        <UnitSphereAndAxes visible={!u.enabled && visibility.unitSphere} />
        <GhostTrails
          tokens={trace.tokens}
          activeTokenIndex={activeTokenIndex}
          projectionMode={projectionMode}
          sceneScale={sceneScale}
          visible={!u.enabled && visibility.ghostTrails}
          onSelectToken={onSelectToken}
        />
        {showPath && (
          <ResidualTrajectory
            token={token}
            view={view}
            steps={steps}
            activeStepIndex={activeStepIndex}
            hoveredStepIndex={hoveredStepIndex}
            progressiveMode={progressiveMode}
            visibility={visibility}
            sceneScale={sceneScale}
            onSelectStep={onSelectStep}
            onHoverStep={onHoverStep}
          />
        )}
        <VocabAnchors
          h0={view.h0_3d}
          anchors={view.anchors}
          sceneScale={sceneScale}
          visible={!u.enabled && visibility.anchors}
          hoveredAnchorIdx={hoveredAnchorIdx}
          onHoverAnchor={setHoveredAnchorIdx}
        />
      </Canvas>
      <ProjectedLabelsLayer items={screenLabels} domRefs={labelDomRefs} />
      {u.enabled && !stars && <UniverseNotice u={u} />}
      <div className="stage-heading">
        {stars ? (
          <TokenSearch u={u} />
        ) : (
          <div className="decode-pair">
            <span className="eyebrow">{t.title}</span>
            <div className="flex gap-2 items-center">
              <code title={token.input_token.token}>
                {formatTokenDisplay(token.input_token.token)}
              </code>
              <span className="text-slate-500">→</span>
              <code title={token.output_token.token}>
                {formatTokenDisplay(token.output_token.token)}
              </code>
              {token.output_prob > 0 && (
                <span className="text-xs text-slate-300 tabular-nums">
                  {formatPct(token.output_prob)}
                </span>
              )}
            </div>
          </div>
        )}
        <div className="segmented camera-tools">
          <button
            aria-pressed={preset === "perspective"}
            title={t.perspective}
            onClick={() => setPreset("perspective")}
          >
            <Move3D size={15} />
            {t.perspective}
          </button>
          <button
            aria-pressed={preset === "front"}
            title={`XY · ${t.front}`}
            onClick={() => setPreset("front")}
          >
            {t.front}
          </button>
          <button
            aria-pressed={preset === "top"}
            title={`XZ · ${t.top}`}
            onClick={() => setPreset("top")}
          >
            {t.top}
          </button>
          {showPath && (
            <button
              aria-pressed={preset === "focus"}
              title={t.focusHint}
              onClick={() => setPreset(preset === "focus" ? "perspective" : "focus")}
            >
              <Focus size={14} />
              {t.focus}
            </button>
          )}
          <button title={`${t.reset} (R)`} aria-label={t.reset} onClick={onResetCamera}>
            <RotateCcw size={14} />
          </button>
        </div>
      </div>
      <div className="stage-footer">
        <div className="flex items-center gap-3">
          {showPath ? (
            legend.map((m) => (
              <span key={m.color} className="flex items-center gap-1.5">
                <i className="dot" style={{ color: m.color }} />
                {m.label}
              </span>
            ))
          ) : (
            <span>{t.sky.explore}</span>
          )}
        </div>
        {selected >= 0 ? (
          <button className="sky-unlock" onClick={u.clear}>
            {t.sky.cancel} ×
          </button>
        ) : warning ? (
          <span className="text-amber-200 flex items-center gap-1">
            <Info size={13} />
            {t.ghostNotice}
          </span>
        ) : (
          <span>{stars ? t.sky.gestures : t.gestures}</span>
        )}
      </div>
    </div>
  );
}
