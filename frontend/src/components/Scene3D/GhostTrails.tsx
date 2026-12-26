import { ghostIndices } from "../../utils/tokenWindow";
import { Beacon } from "./Beacon";
import { Line } from "@react-three/drei";
import { memo, useMemo } from "react";
import type { ProjectionMode, TokenTrace, Vec3 } from "@shared/schema";
import { scaleVec3 } from "../../utils/traceTimeline";

const GHOST_PALETTE = ["#38bdf8", "#818cf8", "#2dd4bf", "#a78bfa", "#60a5fa", "#34d399"];

export interface GhostTrailsProps {
  tokens: TokenTrace[];
  activeTokenIndex: number;
  projectionMode: ProjectionMode;
  sceneScale: number;
  visible: boolean;
  onSelectToken?: (tokenIndex: number) => void;
}

export const GhostTrails = memo(function GhostTrails({
  tokens,
  activeTokenIndex,
  projectionMode,
  sceneScale,
  visible,
  onSelectToken,
}: GhostTrailsProps) {
  const trails = useMemo(() => {
    if (!visible) return [];
    return ghostIndices(tokens.length, activeTokenIndex).map((index) => {
      const tok = tokens[index];
      const view = tok.projections[projectionMode];
      const pts: Vec3[] = [scaleVec3(view.h0_3d, sceneScale)];
      for (const l of view.layers) {
        pts.push(scaleVec3(l.h_out_3d, sceneScale));
      }
      return {
        stepIndex: tok.step_index,
        points: pts,
        endPoint: pts[pts.length - 1],
        color: GHOST_PALETTE[tok.step_index % GHOST_PALETTE.length],
      };
    });
  }, [tokens, activeTokenIndex, projectionMode, sceneScale, visible]);

  if (!visible || trails.length === 0) return null;

  return (
    <group>
      {trails.map((trail) => (
        <group key={trail.stepIndex}>
          <Line
            points={trail.points}
            color={trail.color}
            lineWidth={1.0}
            transparent
            depthWrite={false}
            opacity={0.18}
          />
          <Beacon
            point={trail.endPoint}
            color={trail.color}
            radius={1.8}
            intensity={0.5}
            onClick={() => onSelectToken?.(trail.stepIndex)}
          />
        </group>
      ))}
    </group>
  );
});
