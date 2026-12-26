import { useFrame, useThree, type ThreeEvent } from "@react-three/fiber";
import { useEffect, useMemo, useRef } from "react";
import * as THREE from "three";
import type { Vec3 } from "@shared/schema";

export interface Arrow {
  start: Vec3;
  end: Vec3;
  color: string;
  index: number;
  /** Phase interval along the parent FFN step for a split expert. */
  phase?: [number, number];
}

// A continuous turned profile. The first half is the shaft, the second the
// swept shoulder and tapered point. Axial dimensions are fitted per instance.
const profile = new THREE.LatheGeometry(
  [
    [0, 0],
    [0.77, 0.015],
    [1, 0.97],
    [1.08, 1],
    [2.95, 1],
    [3.04, 1.035],
    [2.86, 1.11],
    [1.58, 1.53],
    [0.54, 1.87],
    [0, 2],
  ].map(([x, y]) => new THREE.Vector2(x, y)),
  48
);

const vertex = `
  attribute vec3 tail, tip, tint;
  attribute float stepId;
  attribute vec2 phase;
  uniform float selected, hovered, viewportHeight, halo, future;
  varying float vAxial, vFacing, vHot, vOpacity, vPhase;
  varying vec3 vTint;

  void main() {
    vec3 delta = tip - tail;
    float len = length(delta);
    vec3 axis = delta / len;
    vec3 side = normalize(cross(axis, abs(axis.y) < .99 ? vec3(0.,1.,0.) : vec3(1.,0.,0.)));
    vec3 radial = position.x * side + position.z * cross(side, axis);
    float depth = -(modelViewMatrix * vec4((tip+tail)*.5,1.)).z;
    float px = max(.00001, 2.*depth / (projectionMatrix[1][1] * viewportHeight));
    vHot = stepId == selected || stepId == hovered ? 1. : 0.;
    vOpacity = stepId > selected ? future : 1.;

    // Fit both width and tip length to the step. Even sub-pixel vectors keep
    // the same endpoints and lose the flare before turning into a chunky pin.
    float r = clamp(.0035 / px, 1.02, 1.7) * px * (1. + .36*vHot);
    float reach = min(len * .46, r * 12.8);
    float flare = smoothstep(2.,14.,len/px);
    float radius = mix(min(r,len*.32), r, flare);
    float shoulder = mix(min(length(radial),1.),length(radial),flare);
    vec3 unitRadial = radial / max(.000001,length(radial));
    float y = min(position.y,1.) * (len - reach) + max(0.,position.y-1.) * reach;
    vAxial = y / len;
    vPhase = mix(phase.x,phase.y,vAxial);
    vec3 center = mix(tail,tip,vAxial);
    vec3 toEye = normalize(cameraPosition-center);
    vec3 eyeRadial = toEye - axis * dot(toEye,axis);
    vFacing = dot(unitRadial,eyeRadial) / max(.01,length(eyeRadial));
    vTint = tint;
    float extent = radius * (shoulder + halo * min(shoulder,1.) * (3.2 + vHot));
    gl_Position = projectionMatrix * modelViewMatrix * vec4(center + unitRadial * extent, 1.);
  }`;

const fragment = `
  varying float vAxial, vFacing, vHot, vOpacity, vPhase;
  varying vec3 vTint;
  uniform float clockTime, halo;
  void main() {
    float d = vPhase - (fract(clockTime * .78)*1.55 - .25);
    float pulse = vHot * exp(-105.*d*d);
    float facing = clamp(vFacing,0.,1.);
    float ramp = .62 + .4*vAxial;
    if (halo > .5) {
      float falloff = pow(facing, 6.) * smoothstep(0.,.1,vAxial);
      gl_FragColor=vec4(vTint,falloff*(.38+.2*vHot+.42*pulse)*vOpacity*ramp);
    } else {
      float core = (.24 + .15*vHot) * pow(facing, 9.);
      vec3 light = mix(vTint,vec3(1.),core+.56*pulse);
      gl_FragColor=vec4(light*ramp + vTint*(.08+.12*vHot), vOpacity);
    }
  }`;

// One instance buffer, two transparent passes for the whole path. No rebuilding
// geometry on hover, scrub or playback. RGB tints here are display-referred.
function geometryFor(arrows: Arrow[]) {
  const geometry = new THREE.InstancedBufferGeometry();
  geometry.setIndex(profile.index);
  geometry.setAttribute("position", profile.attributes.position);
  const attribute = (name: string, data: number[], size = 3) =>
    geometry.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(data), size));
  attribute(
    "tail",
    arrows.flatMap((a) => a.start)
  );
  attribute(
    "tip",
    arrows.flatMap((a) => a.end)
  );
  attribute(
    "tint",
    arrows.flatMap((a) => new THREE.Color(a.color).convertLinearToSRGB().toArray())
  );
  attribute(
    "stepId",
    arrows.map((a) => a.index),
    1
  );
  attribute(
    "phase",
    arrows.flatMap((a) => a.phase ?? [0, 1]),
    2
  );
  geometry.instanceCount = arrows.length;
  return geometry;
}

export function VectorArrows({
  arrows,
  active,
  hovered,
  future,
  onSelect,
  onHover,
}: {
  arrows: Arrow[];
  active: number;
  hovered: number | null;
  future: number;
  onSelect: (index: number) => void;
  onHover: (index: number | null) => void;
}) {
  const geometry = useMemo(() => geometryFor(arrows), [arrows]);
  const height = useThree((s) => s.size.height);
  const body = useRef<THREE.ShaderMaterial>(null);
  const halo = useRef<THREE.ShaderMaterial>(null);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const uniforms = useMemo(
    () => ({
      selected: { value: active },
      hovered: { value: hovered ?? -1 },
      viewportHeight: { value: height },
      future: { value: future },
      clockTime: { value: 0 },
    }),
    [active, hovered, height, future]
  );
  useFrame(({ clock }) => {
    for (const ref of [body, halo]) {
      if (ref.current) ref.current.uniforms.clockTime.value = clock.elapsedTime;
    }
  });

  // Test the ray against the exact centerlines. A fixed CSS-pixel tolerance
  // stays usable at overview scale without stealing clicks during close-ups.
  const segments = useMemo(
    () =>
      arrows.map((a) => ({
        start: new THREE.Vector3(...a.start),
        end: new THREE.Vector3(...a.end),
        index: a.index,
      })),
    [arrows]
  );
  function raycast(this: THREE.Mesh, raycaster: THREE.Raycaster, hits: THREE.Intersection[]) {
    const { ray, camera } = raycaster;
    const point = new THREE.Vector3();
    const cameraPoint = new THREE.Vector3();
    const pixel = 2 / (height * camera.projectionMatrix.elements[5]);
    segments.forEach(({ start, end, index }, instanceId) => {
      if (future < 1 && index > active) return;
      const distanceSq = ray.distanceSqToSegment(start, end, undefined, point);
      const depth = cameraPoint.copy(point).applyMatrix4(camera.matrixWorldInverse).z;
      if (depth >= 0 || distanceSq > (5 * depth * pixel) ** 2) return;
      hits.push({
        point: point.clone(),
        distance: ray.origin.distanceTo(point),
        instanceId,
        object: this,
      });
    });
  }
  function pick(e: ThreeEvent<MouseEvent>, handle: (index: number) => void) {
    const arrow = arrows[e.instanceId ?? -1];
    if (!arrow || e.intersections.some((h) => h.object.userData.priority)) return;
    e.stopPropagation();
    handle(arrow.index);
  }
  if (!arrows.length) return null;
  return (
    <>
      <mesh geometry={geometry} frustumCulled={false} renderOrder={1}>
        <shaderMaterial
          ref={halo}
          transparent
          depthWrite={false}
          blending={THREE.AdditiveBlending}
          vertexShader={vertex}
          fragmentShader={fragment}
          uniforms={{ ...uniforms, halo: { value: 1 } }}
        />
      </mesh>
      <mesh geometry={geometry} frustumCulled={false} renderOrder={2}>
        <shaderMaterial
          ref={body}
          transparent
          depthWrite={false}
          vertexShader={vertex}
          fragmentShader={fragment}
          uniforms={{ ...uniforms, halo: { value: 0 } }}
        />
      </mesh>
      <mesh
        visible={false}
        raycast={raycast}
        onClick={(e) => pick(e, onSelect)}
        onPointerOver={(e) => pick(e, onHover)}
        onPointerOut={() => onHover(null)}
      />
    </>
  );
}
