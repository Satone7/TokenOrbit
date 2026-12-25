import { Line } from "@react-three/drei";
import { memo } from "react";
import * as THREE from "three";
import type { CandidateAnchor, Vec3 } from "@shared/schema";
import { ANCHOR_COLORS } from "../../constants/colors";
import { scaleVec3 } from "../../utils/traceTimeline";

const STAR_GEO = new THREE.OctahedronGeometry(1, 0);
const SPHERE_GEO = new THREE.SphereGeometry(1, 14, 14);
const RING_GEO = new THREE.TorusGeometry(1.65, 0.14, 10, 28);

export interface VocabAnchorsProps {
  anchors: CandidateAnchor[];
  sceneScale: number;
  visible: boolean;
  hoveredAnchorIdx: number | null;
  onHoverAnchor: (idx: number | null) => void;
}

export const VocabAnchors = memo(function VocabAnchors({
  anchors,
  sceneScale,
  visible,
  hoveredAnchorIdx,
  onHoverAnchor,
}: VocabAnchorsProps) {
  if (!visible || anchors.length === 0) return null;

  return (
    <group>
      {anchors.map((anchor, idx) => {
        const pos: Vec3 = scaleVec3(anchor.position_3d, sceneScale);
        const color = ANCHOR_COLORS[anchor.role];
        const isTop1 = anchor.role === "top1";
        const isTop2 = anchor.role === "top2";
        const isInput = anchor.role === "input";
        const isHovered = hoveredAnchorIdx === idx;

        const baseRadius = isTop1
          ? 0.038
          : isTop2 || isInput
            ? 0.029
            : 0.02;
        const scale = isHovered ? baseRadius * 1.32 : baseRadius;

        return (
          <group key={idx}>
            {/* Subtle radial tether from origin to major anchors */}
            {(isTop1 || isInput || isHovered) && (
              <Line
                points={[[0, 0, 0], pos]}
                color={color}
                lineWidth={isHovered ? 1.1 : 0.7}
                dashed
                dashSize={0.03}
                gapSize={0.025}
                transparent
                opacity={isHovered ? 0.55 : 0.2}
              />
            )}

            <group position={pos}>
              <mesh
                geometry={isTop1 || isTop2 || isInput ? STAR_GEO : SPHERE_GEO}
                scale={[scale, scale, scale]}
                onPointerOver={(e) => {
                  e.stopPropagation();
                  onHoverAnchor(idx);
                }}
                onPointerOut={(e) => {
                  e.stopPropagation();
                  onHoverAnchor(null);
                }}
              >
                <meshStandardMaterial
                  color={color}
                  emissive={color}
                  emissiveIntensity={isTop1 ? 1.25 : isHovered ? 1.0 : 0.65}
                  roughness={0.22}
                  metalness={0.25}
                />
              </mesh>

              {/* Halo ring for Top-1 and Input anchors */}
              {(isTop1 || isInput) && (
                <mesh
                  geometry={RING_GEO}
                  scale={[scale, scale, scale]}
                  rotation={[Math.PI / 3, Math.PI / 5, 0]}
                >
                  <meshBasicMaterial
                    color={color}
                    transparent
                    opacity={isTop1 ? 0.55 : 0.4}
                  />
                </mesh>
              )}
            </group>
          </group>
        );
      })}
    </group>
  );
});
