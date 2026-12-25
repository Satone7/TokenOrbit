import { OrbitControls } from "@react-three/drei";
import { Canvas, useThree } from "@react-three/fiber";
import { Info, RotateCcw } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";
import type { ProjectionMode, TraceDocument, Vec3 } from "@shared/schema";
import {
  ANCHOR_COLORS,
  AXIS_COLORS,
  CANVAS_BG,
  VECTOR_COLORS,
} from "../../constants/colors";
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
import { AXIS_EXTENT, UnitSphereAndAxes } from "./UnitSphereAndAxes";
import { VocabAnchors } from "./VocabAnchors";

const DEFAULT_CAMERA_POS: [number, number, number] = [2.35, 1.68, 2.45];

function CameraController({ resetCounter }: { resetCounter: number }) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const { camera } = useThree();

  useEffect(() => {
    if (resetCounter === 0) return;
    camera.position.set(...DEFAULT_CAMERA_POS);
    if (controlsRef.current) {
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
  }, [resetCounter, camera]);

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.07}
      rotateSpeed={0.8}
      zoomSpeed={0.9}
      minDistance={0.35}
      maxDistance={8.5}
    />
  );
}

export interface ResidualSceneCanvasProps {
  trace: TraceDocument;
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
  const view = token.projections[projectionMode];

  const [hoveredAnchorIdx, setHoveredAnchorIdx] = useState<number | null>(null);
  const labelDomRefs = useRef<Map<string, HTMLDivElement>>(new Map());

  const sceneScale = useMemo(() => computeViewScale(view), [view]);

  // Build projected screen-space labels (axes + vocab anchors + active hover tooltip)
  const screenLabels = useMemo<ScreenLabelItem[]>(() => {
    const items: ScreenLabelItem[] = [];

    // 1. Dynamic 3D axis labels (+ PCA EVR percentages when available)
    if (visibility.unitSphere) {
      const evr = view.metadata.explained_variance_ratio;
      const axisDefs: Array<{
        id: string;
        pos: Vec3;
        color: string;
        label: string;
        evrText: string | null;
      }> = [
        {
          id: "axis-x",
          pos: [AXIS_EXTENT + 0.08, 0.03, 0],
          color: AXIS_COLORS.x,
          label: view.metadata.axis_labels[0],
          evrText: evr ? formatPct(evr[0], 1) : null,
        },
        {
          id: "axis-y",
          pos: [0.03, AXIS_EXTENT + 0.08, 0],
          color: AXIS_COLORS.y,
          label: view.metadata.axis_labels[1],
          evrText: evr ? formatPct(evr[1], 1) : null,
        },
        {
          id: "axis-z",
          pos: [0, 0.03, AXIS_EXTENT + 0.08],
          color: AXIS_COLORS.z,
          label: view.metadata.axis_labels[2],
          evrText: evr ? formatPct(evr[2], 1) : null,
        },
      ];

      for (const axis of axisDefs) {
        items.push({
          id: axis.id,
          position: axis.pos,
          content: (
            <div className="flex items-center gap-1.5 whitespace-nowrap rounded border border-slate-700/60 bg-[#0b101d]/85 px-1.5 py-0.5 font-mono text-[10px] tracking-tight shadow-sm backdrop-blur-sm">
              <span
                className="inline-block h-1.5 w-1.5 rounded-full"
                style={{ backgroundColor: axis.color }}
              />
              <span className="text-slate-200">{axis.label}</span>
              {axis.evrText && (
                <span className="rounded bg-slate-800/90 px-1 text-[9px] text-cyan-300">
                  {axis.evrText}
                </span>
              )}
            </div>
          ),
        });
      }
    }

    // 2. Vocab anchor labels
    if (visibility.anchors) {
      view.anchors.forEach((anchor, idx) => {
        const isHovered = hoveredAnchorIdx === idx;
        if (!visibility.anchorLabels && !isHovered) return;

        const pos = scaleVec3(anchor.position_3d, sceneScale);
        const color = ANCHOR_COLORS[anchor.role];
        const isTop1 = anchor.role === "top1";
        const isTop2 = anchor.role === "top2";
        const isInput = anchor.role === "input";
        const roleLabel =
          anchor.role === "input"
            ? "IN"
            : anchor.role === "top1"
              ? "TOP-1"
              : anchor.role === "top2"
                ? "TOP-2"
                : null;

        items.push({
          id: `anchor-${idx}`,
          position: [pos[0], pos[1] + (isTop1 ? 0.08 : 0.065), pos[2]],
          content: (
            <div
              className={`flex items-center gap-1 whitespace-nowrap rounded border px-1.5 py-0.5 font-mono text-[10px] backdrop-blur-sm ${
                isTop1
                  ? "border-amber-400/60 bg-[#0b101d]/92 text-amber-200 shadow-[0_0_12px_rgba(250,204,21,0.22)]"
                  : isTop2
                    ? "border-rose-400/50 bg-[#0b101d]/88 text-rose-200"
                    : isInput
                      ? "border-sky-400/50 bg-[#0b101d]/88 text-sky-200"
                      : "border-indigo-400/35 bg-[#0b101d]/78 text-indigo-200/90"
              }`}
            >
              {roleLabel && (
                <span
                  className="rounded px-1 text-[8px] font-semibold tracking-wider text-slate-950"
                  style={{ backgroundColor: color }}
                >
                  {roleLabel}
                </span>
              )}
              <span className="font-medium">
                {formatTokenDisplay(anchor.token, true)}
              </span>
              {!isInput && (
                <span className="text-[9px] text-slate-400 tabular-nums">
                  {formatPct(anchor.prob, 1)}
                </span>
              )}
            </div>
          ),
        });
      });
    }

    // 3. Single hover tooltip for active hovered layer / arrow
    const hoveredStep =
      hoveredStepIndex !== null ? steps[hoveredStepIndex] ?? null : null;
    if (hoveredStep) {
      const l =
        hoveredStep.layerIdx >= 0
          ? token.layers[hoveredStep.layerIdx] ?? null
          : null;
      const top1 = l
        ? l.logit_lens.top_k[0]
        : token.embedding.logit_lens.top_k[0];

      items.push({
        id: "hover-tooltip",
        position: scaleVec3(hoveredStep.endPos, sceneScale),
        offsetPx: [0, -28],
        content: (
          <div className="whitespace-nowrap rounded border border-cyan-400/50 bg-[#0b101d]/94 px-2 py-1 font-mono text-[10px] text-slate-100 shadow-lg backdrop-blur-md">
            <div className="font-semibold text-cyan-300">
              {hoveredStep.label}
            </div>
            <div className="text-slate-300 tabular-nums">
              {l
                ? `‖h‖₂=${l.raw_norm.toFixed(1)} · cos=${l.cosine_to_final.toFixed(2)}`
                : `‖h₀‖₂=${token.embedding.raw_norm.toFixed(2)}`}{" "}
              {top1
                ? `· ${formatTokenDisplay(top1.token, true)} ${formatPct(top1.prob, 0)}`
                : ""}
            </div>
          </div>
        ),
      });
    }

    return items;
  }, [
    visibility.unitSphere,
    visibility.anchors,
    visibility.anchorLabels,
    view.metadata.axis_labels,
    view.metadata.explained_variance_ratio,
    view.anchors,
    hoveredAnchorIdx,
    hoveredStepIndex,
    steps,
    sceneScale,
    token,
  ]);

  return (
    <div className="relative h-full w-full overflow-hidden bg-[#060913]">
      <Canvas
        dpr={[1, 2]}
        camera={{ position: DEFAULT_CAMERA_POS, fov: 42, near: 0.01, far: 100 }}
        gl={{ antialias: true, powerPreference: "high-performance" }}
      >
        <color attach="background" args={[CANVAS_BG]} />
        <ambientLight intensity={0.62} />
        <directionalLight position={[4, 6, 5]} intensity={1.15} color="#f8fafc" />
        <directionalLight position={[-4, -3, -5]} intensity={0.45} color="#38bdf8" />
        <pointLight position={[0, 0, 0]} intensity={0.25} color="#94a3b8" />

        <CameraController resetCounter={resetCounter} />

        <ProjectedLabelsSync items={screenLabels} domRefs={labelDomRefs} />

        <UnitSphereAndAxes visible={visibility.unitSphere} />

        <GhostTrails
          tokens={trace.tokens}
          activeTokenIndex={activeTokenIndex}
          projectionMode={projectionMode}
          sceneScale={sceneScale}
          visible={visibility.ghostTrails}
          onSelectToken={onSelectToken}
        />

        <ResidualTrajectory
          token={token}
          projectionMode={projectionMode}
          steps={steps}
          activeStepIndex={activeStepIndex}
          hoveredStepIndex={hoveredStepIndex}
          progressiveMode={progressiveMode}
          visibility={visibility}
          sceneScale={sceneScale}
          onSelectStep={onSelectStep}
          onHoverStep={onHoverStep}
        />

        <VocabAnchors
          anchors={view.anchors}
          sceneScale={sceneScale}
          visible={visibility.anchors}
          hoveredAnchorIdx={hoveredAnchorIdx}
          onHoverAnchor={setHoveredAnchorIdx}
        />
      </Canvas>

      {/* Single zero-portal 2D projected labels layer (strictly behind z-20 floating panels) */}
      <ProjectedLabelsLayer items={screenLabels} domRefs={labelDomRefs} />

      {/* Top-center subtle floating legend & camera reset button */}
      <div className="pointer-events-none absolute top-3 left-1/2 z-10 flex -translate-x-1/2 flex-wrap items-center justify-center gap-2">
        <div className="pointer-events-auto flex items-center gap-3 rounded-full border border-slate-700/50 bg-[#0b101d]/82 px-3.5 py-1.5 font-mono text-[10px] text-slate-300 shadow-lg backdrop-blur-md">
          {trace.model.attention_pattern.includes("deltanet") && (
            <span className="flex items-center gap-1.5">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: VECTOR_COLORS.deltanet }}
              />
              DeltaNet
            </span>
          )}
          <span className="flex items-center gap-1.5">
            <span
              className="h-2 w-2 rounded-full"
              style={{ backgroundColor: VECTOR_COLORS.qsa }}
            />
            {trace.model.attention_pattern.includes("qsa") ? "QSA" : "Attn"}
          </span>
          {visibility.splitMoe && trace.model.is_moe ? (
            <>
              <span className="flex items-center gap-1.5">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: VECTOR_COLORS.moeShared }}
                />
                Shared
              </span>
              <span className="flex items-center gap-1.5">
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: VECTOR_COLORS.moeRouted }}
                />
                Routed
              </span>
            </>
          ) : (
            <span className="flex items-center gap-1.5">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: VECTOR_COLORS.ffn }}
              />
              {trace.model.is_moe ? "MoE FFN" : "MLP"}
            </span>
          )}
          {trace.model.has_ple && (
            <span className="flex items-center gap-1.5">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: VECTOR_COLORS.ple }}
              />
              PLE
            </span>
          )}
          <span className="h-3 w-px bg-slate-700/70" />
          <button
            type="button"
            onClick={onResetCamera}
            title="重置相机视角 (R)"
            className="flex items-center gap-1 rounded px-1.5 py-0.5 text-slate-300 transition hover:bg-slate-800 hover:text-cyan-300"
          >
            <RotateCcw className="h-3 w-3" />
            <span>Reset</span>
            <kbd className="rounded bg-slate-800/90 px-1 text-[9px] text-slate-400">
              R
            </kbd>
          </button>
        </div>
      </div>

      {/* Non-global-PCA notice when Ghost Trails are enabled */}
      {visibility.ghostTrails && projectionMode !== "global_pca" && (
        <div className="pointer-events-none absolute top-14 left-1/2 z-10 -translate-x-1/2">
          <div className="flex items-center gap-1.5 rounded-md border border-amber-500/35 bg-amber-950/70 px-2.5 py-1 text-[11px] text-amber-200 shadow backdrop-blur-md">
            <Info className="h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span>
              当前为 <strong className="font-mono">{projectionMode}</strong>{" "}
              局部正交基，不同 Token 坐标系不同；切换到{" "}
              <strong className="font-mono">Global PCA</strong> 可在统一基下对比幽灵轨迹。
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
