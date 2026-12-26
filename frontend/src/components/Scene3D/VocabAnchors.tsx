import { Line } from "@react-three/drei";
import { memo, useMemo } from "react";
import * as THREE from "three";
import type { CandidateAnchor, Vec3 } from "@shared/schema";
import { ANCHOR_COLORS } from "../../constants/colors";
import { scaleVec3 } from "../../utils/traceTimeline";
import { Beacon } from "./Beacon";

export const VocabAnchors = memo(function VocabAnchors({
  h0,
  anchors,
  sceneScale,
  visible,
  hoveredAnchorIdx,
  onHoverAnchor,
}: {
  h0: Vec3;
  anchors: CandidateAnchor[];
  sceneScale: number;
  visible: boolean;
  hoveredAnchorIdx: number | null;
  onHoverAnchor: (idx: number | null) => void;
}) {
  const points = useMemo(
    () => anchors.map((a) => scaleVec3(a.position_3d, sceneScale)),
    [anchors, sceneScale]
  );
  if (!visible) return null;
  return (
    <>
      {anchors.map(({ role }, i) => {
        const color = ANCHOR_COLORS[role];
        const hover = i === hoveredAnchorIdx;
        const major = role !== "candidate";
        const top = role === "top1";
        const point = points[i];
        const atStart =
          role === "input" && h0.every((v, j) => Math.abs(v - anchors[i].position_3d[j]) < 1e-7);
        return (
          <group key={i}>
            {(major || hover) && (
              <Line
                points={[[0, 0, 0], point]}
                color="white"
                vertexColors={[new THREE.Color(0), new THREE.Color(color)]}
                blending={THREE.AdditiveBlending}
                lineWidth={1.15}
                transparent
                opacity={hover ? 0.66 : 0.32}
                depthWrite={false}
                toneMapped={false}
              />
            )}
            {/* Use the h₀ beacon when the input embedding coincides with the start. */}
            {!atStart && (
              <Beacon
                point={point}
                color={color}
                radius={hover ? 4.6 : top ? 4.1 : major ? 3.2 : 1.75}
                reticle={hover || top ? 1 : major ? 0.68 : 0}
                orbit={major || hover}
                breathe={top}
                intensity={major || hover ? 1 : 0.64}
                onHover={(over) => onHoverAnchor(over ? i : null)}
              />
            )}
          </group>
        );
      })}
    </>
  );
});
