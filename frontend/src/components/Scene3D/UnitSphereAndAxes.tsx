import { Line } from "@react-three/drei";
import { memo, useMemo } from "react";
import type { Vec3 } from "@shared/schema";
import { AXIS_COLORS } from "../../constants/colors";

export const AXIS_EXTENT = 1.18;

function buildCirclePoints(
  radius: number,
  plane: "xy" | "xz" | "yz",
  segments = 96
): Vec3[] {
  const pts: Vec3[] = [];
  for (let i = 0; i <= segments; i++) {
    const theta = (i / segments) * Math.PI * 2;
    const c = Math.cos(theta) * radius;
    const s = Math.sin(theta) * radius;
    if (plane === "xy") pts.push([c, s, 0]);
    else if (plane === "xz") pts.push([c, 0, s]);
    else pts.push([0, c, s]);
  }
  return pts;
}

export interface UnitSphereAndAxesProps {
  visible: boolean;
}

export const UnitSphereAndAxes = memo(function UnitSphereAndAxes({
  visible,
}: UnitSphereAndAxesProps) {
  const rings = useMemo(
    () => ({
      xy: buildCirclePoints(1.0, "xy"),
      xz: buildCirclePoints(1.0, "xz"),
      yz: buildCirclePoints(1.0, "yz"),
      latPos: buildCirclePoints(Math.cos(Math.PI / 4), "xz").map(
        ([x, , z]) => [x, Math.sin(Math.PI / 4), z] as Vec3
      ),
      latNeg: buildCirclePoints(Math.cos(Math.PI / 4), "xz").map(
        ([x, , z]) => [x, -Math.sin(Math.PI / 4), z] as Vec3
      ),
    }),
    []
  );

  if (!visible) return null;

  return (
    <group>
      {/* Translucent geodesic reference sphere */}
      <mesh>
        <sphereGeometry args={[1.0, 28, 20]} />
        <meshBasicMaterial
          color="#38bdf8"
          wireframe
          transparent
          opacity={0.055}
          depthWrite={false}
        />
      </mesh>

      {/* Primary great circles & latitude rings */}
      <Line
        points={rings.xy}
        color="#334155"
        lineWidth={0.9}
        transparent
        opacity={0.34}
      />
      <Line
        points={rings.xz}
        color="#334155"
        lineWidth={0.9}
        transparent
        opacity={0.42}
      />
      <Line
        points={rings.yz}
        color="#334155"
        lineWidth={0.9}
        transparent
        opacity={0.34}
      />
      <Line
        points={rings.latPos}
        color="#1e293b"
        lineWidth={0.65}
        transparent
        opacity={0.32}
      />
      <Line
        points={rings.latNeg}
        color="#1e293b"
        lineWidth={0.65}
        transparent
        opacity={0.32}
      />

      {/* Origin crosshair dot */}
      <mesh position={[0, 0, 0]}>
        <sphereGeometry args={[0.012, 12, 12]} />
        <meshBasicMaterial color="#64748b" transparent opacity={0.65} />
      </mesh>

      {/* Orthogonal 3D Axes */}
      <Line
        points={[[-AXIS_EXTENT, 0, 0], [AXIS_EXTENT, 0, 0]]}
        color={AXIS_COLORS.x}
        lineWidth={1.1}
        transparent
        opacity={0.45}
      />
      <Line
        points={[[0, -AXIS_EXTENT, 0], [0, AXIS_EXTENT, 0]]}
        color={AXIS_COLORS.y}
        lineWidth={1.1}
        transparent
        opacity={0.45}
      />
      <Line
        points={[[0, 0, -AXIS_EXTENT], [0, 0, AXIS_EXTENT]]}
        color={AXIS_COLORS.z}
        lineWidth={1.1}
        transparent
        opacity={0.45}
      />
    </group>
  );
});
