import type { ThreeEvent } from "@react-three/fiber";
import { memo, useMemo } from "react";
import * as THREE from "three";
import type { Vec3 } from "@shared/schema";

// Shared unit geometries (zero allocation churn across 40L x substeps)
const UNIT_SHAFT_GEO = new THREE.CylinderGeometry(1, 1, 1, 10, 1);
const UNIT_CONE_GEO = new THREE.ConeGeometry(1, 1, 12, 1);
const UP_AXIS = new THREE.Vector3(0, 1, 0);

export interface VectorArrowProps {
  start: Vec3;
  end: Vec3;
  color: string;
  radius?: number;
  opacity?: number;
  highlighted?: boolean;
  interactive?: boolean;
  onClick?: (e: ThreeEvent<MouseEvent>) => void;
  onPointerOver?: (e: ThreeEvent<PointerEvent>) => void;
  onPointerOut?: (e: ThreeEvent<PointerEvent>) => void;
}

export const VectorArrow = memo(function VectorArrow({
  start,
  end,
  color,
  radius = 0.0055,
  opacity = 1.0,
  highlighted = false,
  interactive = true,
  onClick,
  onPointerOver,
  onPointerOut,
}: VectorArrowProps) {
  const transform = useMemo(() => {
    const p0 = new THREE.Vector3(start[0], start[1], start[2]);
    const p1 = new THREE.Vector3(end[0], end[1], end[2]);
    const delta = new THREE.Vector3().subVectors(p1, p0);
    const length = delta.length();
    if (length < 1e-5) {
      return null;
    }

    const dir = delta.clone().divideScalar(length);
    const quaternion = new THREE.Quaternion().setFromUnitVectors(UP_AXIS, dir);

    const effectiveRadius = highlighted ? radius * 1.55 : radius;
    // Proportionally size the arrowhead so short arrows stay crisp and long arrows stay sleek
    const headLen = Math.min(length * 0.42, Math.max(effectiveRadius * 5.2, 0.022));
    const headRad = effectiveRadius * 2.45;
    const shaftLen = Math.max(length - headLen, 0);

    const shaftMid = p0.clone().addScaledVector(dir, shaftLen * 0.5);
    const headMid = p0.clone().addScaledVector(dir, shaftLen + headLen * 0.5);

    return {
      quaternion,
      shaftLen,
      shaftMid,
      headLen,
      headRad,
      headMid,
      effectiveRadius,
    };
  }, [start, end, radius, highlighted]);

  if (!transform) return null;

  const isTransparent = opacity < 0.99;
  const emissiveIntensity = highlighted ? 0.95 : opacity > 0.5 ? 0.28 : 0.05;

  const handleOver = interactive
    ? (e: ThreeEvent<PointerEvent>) => {
        e.stopPropagation();
        document.body.style.cursor = "pointer";
        onPointerOver?.(e);
      }
    : undefined;

  const handleOut = interactive
    ? (e: ThreeEvent<PointerEvent>) => {
        e.stopPropagation();
        document.body.style.cursor = "auto";
        onPointerOut?.(e);
      }
    : undefined;

  const handleClick = interactive
    ? (e: ThreeEvent<MouseEvent>) => {
        e.stopPropagation();
        onClick?.(e);
      }
    : undefined;

  return (
    <group>
      {transform.shaftLen > 1e-5 && (
        <mesh
          geometry={UNIT_SHAFT_GEO}
          position={transform.shaftMid}
          quaternion={transform.quaternion}
          scale={[
            transform.effectiveRadius,
            transform.shaftLen,
            transform.effectiveRadius,
          ]}
          onClick={handleClick}
          onPointerOver={handleOver}
          onPointerOut={handleOut}
        >
          <meshStandardMaterial
            color={color}
            emissive={color}
            emissiveIntensity={emissiveIntensity}
            roughness={0.35}
            metalness={0.15}
            transparent={isTransparent}
            opacity={opacity}
            depthWrite={!isTransparent}
          />
        </mesh>
      )}
      <mesh
        geometry={UNIT_CONE_GEO}
        position={transform.headMid}
        quaternion={transform.quaternion}
        scale={[transform.headRad, transform.headLen, transform.headRad]}
        onClick={handleClick}
        onPointerOver={handleOver}
        onPointerOut={handleOut}
      >
        <meshStandardMaterial
          color={highlighted ? "#ffffff" : color}
          emissive={color}
          emissiveIntensity={highlighted ? 1.15 : emissiveIntensity + 0.12}
          roughness={0.28}
          metalness={0.2}
          transparent={isTransparent}
          opacity={opacity}
          depthWrite={!isTransparent}
        />
      </mesh>
    </group>
  );
});
