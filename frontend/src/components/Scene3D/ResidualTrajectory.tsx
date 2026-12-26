import { memo, useMemo } from "react";
import type { ProjectionMode, TokenTrace } from "@shared/schema";
import { VECTOR_COLORS } from "../../constants/colors";
import type { LayerVisibilityState, TimelineStep } from "../../types/visualizer";
import { addVec3, scaleVec3 } from "../../utils/traceTimeline";
import { VectorArrows, type Arrow } from "./VectorArrow";
import { Beacon } from "./Beacon";

export interface ResidualTrajectoryProps {
  token: TokenTrace;
  projectionMode: ProjectionMode;
  steps: TimelineStep[];
  activeStepIndex: number;
  hoveredStepIndex: number | null;
  progressiveMode: boolean;
  visibility: LayerVisibilityState;
  sceneScale: number;
  onSelectStep: (stepIndex: number) => void;
  onHoverStep: (stepIndex: number | null) => void;
}

export const ResidualTrajectory = memo(function ResidualTrajectory({
  token,
  projectionMode,
  steps,
  activeStepIndex,
  hoveredStepIndex,
  progressiveMode,
  visibility,
  sceneScale,
  onSelectStep,
  onHoverStep,
}: ResidualTrajectoryProps) {
  const view = token.projections[projectionMode];

  const { deltanet, qsa, ffn, ple, splitMoe } = visibility;
  const arrows = useMemo(() => {
    const result: Arrow[] = [];
    const add = (a: Arrow) => {
      // A delta can collapse to zero at GPU float precision after projection.
      if (a.end.some((v, i) => Math.fround(v) !== Math.fround(a.start[i]))) result.push(a);
    };
    for (const s of steps) {
      const { stage, index, layerIdx } = s;
      if (
        stage === "h0" ||
        (stage === "attn" && !(s.attnType === "deltanet" ? deltanet : qsa)) ||
        (stage === "ffn" && !ffn) ||
        (stage === "ple" && !ple)
      )
        continue;
      const start = scaleVec3(s.startPos, sceneScale);
      const end = scaleVec3(s.endPos, sceneScale);
      const moe = view.layers[layerIdx].moe;
      if (stage === "ffn" && splitMoe && moe) {
        // Both parts share one joint. Keep the recorded h_after_ffn as the tip
        // rather than summing floating-point deltas a second time.
        const joint = scaleVec3(addVec3(s.startPos, moe.shared_delta_3d), sceneScale);
        add({ start, end: joint, index, color: VECTOR_COLORS.moeShared, phase: [0, 0.5] });
        add({ start: joint, end, index, color: VECTOR_COLORS.moeRouted, phase: [0.5, 1] });
      } else {
        add({
          start,
          end,
          index,
          color: stage === "attn" ? VECTOR_COLORS[s.attnType ?? "standard"] : VECTOR_COLORS[stage],
        });
      }
    }
    return result;
  }, [steps, sceneScale, view, deltanet, qsa, ffn, ple, splitMoe]);

  const nodes = useMemo(() => {
    const norms = token.layers.map((l) => Math.log1p(l.raw_norm));
    const low = Math.min(...norms);
    const span = Math.max(0.0001, Math.max(...norms) - low);
    return steps
      .filter((s, i) => steps[i + 1]?.layerIdx !== s.layerIdx)
      .map((s) => ({
        step: s,
        point: scaleVec3(s.endPos, sceneScale),
        norm: ((norms[s.layerIdx] ?? low) - low) / span,
      }));
  }, [steps, token, sceneScale]);

  const future = progressiveMode ? (visibility.futurePreview ? 0.14 : 0) : 1;
  const active = steps[activeStepIndex];
  const hovered = hoveredStepIndex === null ? null : steps[hoveredStepIndex];
  return (
    <>
      <VectorArrows
        arrows={arrows}
        active={activeStepIndex}
        hovered={hoveredStepIndex}
        future={future}
        onSelect={onSelectStep}
        onHover={onHoverStep}
      />
      {nodes.map(({ step: s, point, norm }) => {
        const notYet = s.index > activeStepIndex && progressiveMode;
        if (notYet && !future) return null;
        const start = s.stage === "h0";
        const hot = activeStepIndex === s.index || hoveredStepIndex === s.index;
        const landmark = s.isPleLayer || s.isQsa || s.index === steps.length - 1;
        const color = start
          ? VECTOR_COLORS.h0Ring
          : hot && s.stage === "ffn"
            ? VECTOR_COLORS.ffn
            : s.isPleLayer
              ? VECTOR_COLORS.ple
              : s.isQsa
                ? VECTOR_COLORS.qsa
                : VECTOR_COLORS.deltanet;
        return (
          <Beacon
            key={s.index}
            point={point}
            color={color}
            radius={start ? 3.6 : hot ? 3.1 : landmark ? 1.65 : 1 + 0.6 * norm}
            intensity={notYet ? future : hot || start ? 1 : 0.72 + 0.18 * norm}
            reticle={hot || start ? 1 : landmark ? 0.46 : 0}
            orbit={start}
            onClick={notYet ? undefined : () => onSelectStep(s.index)}
            onHover={notYet ? undefined : (over) => onHoverStep(over ? s.index : null)}
          />
        );
      })}
      {[active, hovered].map(
        (s, i) =>
          s &&
          (i === 0 || s !== active) &&
          steps[s.index + 1]?.layerIdx === s.layerIdx && (
            <Beacon
              key={i}
              point={scaleVec3(s.endPos, sceneScale)}
              color={
                s.stage === "attn" ? VECTOR_COLORS[s.attnType ?? "standard"] : VECTOR_COLORS.ffn
              }
              radius={3.1}
              reticle={1}
            />
          )
      )}
    </>
  );
});
