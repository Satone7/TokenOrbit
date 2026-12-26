import { memo } from "react";
import * as THREE from "three";
import type { Vec3 } from "@shared/schema";
import { AXIS_COLORS } from "../../constants/colors";

export const AXIS_EXTENT = 1.14;
const TAU = Math.PI * 2;

const shellVertex = `
  varying vec3 vNormal, vEye;
  void main() {
    vec4 p = modelViewMatrix * vec4(position, 1.);
    vNormal = normalMatrix * normal;
    vEye = -p.xyz;
    gl_Position = projectionMatrix * p;
  }`;

const shellFragment = `
  varying vec3 vNormal, vEye;
  void main() {
    float rim = 1. - clamp(dot(normalize(vNormal), normalize(vEye)), 0., 1.);
    float haze = pow(rim, 2.8);
    float edge = pow(rim, 12.);
    gl_FragColor = vec4(mix(vec3(.095,.52,.85), vec3(.46,.88,1.), edge),
                        .29 * haze + .57 * edge);
  }`;

// Pack the circles, vernier marks and axes into a single vertex-colored draw.
// The lines are additive, so their tint is premultiplied by the desired intensity.
function makeGraticule() {
  const positions: number[] = [],
    colors: number[] = [];
  const segment = (a: Vec3, b: Vec3, color: string, from: number, to = from) => {
    positions.push(...a, ...b);
    const c = new THREE.Color(color).convertLinearToSRGB();
    for (const brightness of [from, to])
      colors.push(c.r * brightness, c.g * brightness, c.b * brightness);
  };
  const ring = (point: (angle: number, r: number) => Vec3, primary: boolean) => {
    const n = 360;
    for (let i = 0; i < n; i++) {
      const angle = (i * TAU) / n;
      const a = point(angle, 1);
      segment(a, point(((i + 1) * TAU) / n, 1), "#5cc6ff", primary ? 0.245 : 0.105);
      if (primary && i % 2 === 0) {
        const major = i % 30 === 0,
          medium = i % 10 === 0;
        segment(
          a,
          point(angle, 1 + (major ? 0.035 : medium ? 0.019 : 0.009)),
          "#91e6ff",
          major ? 0.66 : medium ? 0.4 : 0.21
        );
      }
    }
  };
  // Parallels at 0, ±30° and ±60°, meridians every 30°.
  for (let i = -2; i <= 2; i++) {
    const lat = (i * TAU) / 12;
    ring(
      (a, r) => [r * Math.cos(a) * Math.cos(lat), Math.sin(lat), r * Math.sin(a) * Math.cos(lat)],
      i === 0
    );
  }
  for (let i = 0; i < 6; i++) {
    const lon = (i * TAU) / 12;
    ring(
      (a, r) => [r * Math.cos(a) * Math.cos(lon), r * Math.sin(a), r * Math.cos(a) * Math.sin(lon)],
      i % 3 === 0
    );
  }
  Object.values(AXIS_COLORS).forEach((color, i) => {
    const at = (u: number, v = 0, w = 0): Vec3 =>
      i === 0 ? [u, v, w] : i === 1 ? [w, u, v] : [v, w, u];
    segment(at(-AXIS_EXTENT), at(0), color, 0.02, 0.26);
    segment(at(0), at(1), color, 0.22, 0.58);
    segment(at(1), at(AXIS_EXTENT), color, 0.58, 0.94);
    for (let j = 1; j < 10; j++) {
      const tick = j % 5 === 0 ? 0.019 : 0.009;
      segment(at(j / 10, -tick), at(j / 10, tick), color, j % 5 === 0 ? 0.72 : 0.4);
    }
    const u = AXIS_EXTENT;
    segment(at(u, -0.021), at(u, 0.021), color, 0.86);
    segment(at(u, 0, -0.021), at(u, 0, 0.021), color, 0.86);
    for (const sign of [-1, 1]) {
      segment(at(sign * 0.009), at(sign * 0.044), "#cef6ff", 0.91, 0.17);
      segment(at(u - 0.04, sign * 0.012), at(u), color, 0.27, 0.92);
      segment(at(u - 0.04, 0, sign * 0.012), at(u), color, 0.27, 0.92);
    }
  });
  const geo = new THREE.BufferGeometry();
  geo.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  geo.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  return geo;
}
const graticule = makeGraticule();
const lineVertex = `
  varying vec3 vTint;
  void main(){
    vec4 p = modelViewMatrix * vec4(position,1.);
    float depth = length(modelViewMatrix[3].xyz) - length(p.xyz);
    vTint = color * mix(.42,1.0,smoothstep(-.8,.35,depth));
    gl_Position = projectionMatrix * p;
  }`;
const lineFragment = `
  varying vec3 vTint;
  void main(){gl_FragColor=vec4(vTint,1.);}
`;

export const UnitSphereAndAxes = memo(function UnitSphereAndAxes({
  visible,
}: {
  visible: boolean;
}) {
  if (!visible) return null;
  return (
    <group>
      <mesh renderOrder={-10}>
        <sphereGeometry args={[1, 160, 112]} />
        <shaderMaterial
          transparent
          depthWrite={false}
          blending={THREE.AdditiveBlending}
          vertexShader={shellVertex}
          fragmentShader={shellFragment}
        />
      </mesh>
      <lineSegments geometry={graticule} renderOrder={-9}>
        <shaderMaterial
          transparent
          depthWrite={false}
          vertexColors
          blending={THREE.AdditiveBlending}
          vertexShader={lineVertex}
          fragmentShader={lineFragment}
        />
      </lineSegments>
    </group>
  );
});

// Fixed seed keeps the depth cues stable across toggles and React Strict Mode.
const dust = new Float32Array(2100 * 3);
for (let i = 0; i < dust.length; i++) {
  const x = Math.sin(13.65 * (i + 1)) * 48756.123;
  dust[i] = (x - Math.floor(x) - 0.5) * 13;
}
// An opaque backdrop keeps additive line passes from punching dark seams
// through a transparent WebGL canvas during browser compositing.
const skyVertex = `
  varying vec2 vUv;
  void main(){
    vUv=uv;
    gl_Position=vec4(position.xy,1.,1.);
  }`;
const skyFragment = `
  uniform float dim;
  varying vec2 vUv;
  void main(){
    float r=length((vUv-vec2(.49,.54))*vec2(1.15,1.));
    vec3 glow=mix(vec3(.055,.151,.24),vec3(.019,.036,.078),smoothstep(.0,.72,r));
    gl_FragColor=vec4(glow*dim,1.);
  }`;
export function Starlight({ universe = false }: { universe?: boolean }) {
  return (
    <>
      <mesh frustumCulled={false} renderOrder={-20}>
        <planeGeometry args={[2, 2]} />
        <shaderMaterial
          depthTest={false}
          depthWrite={false}
          vertexShader={skyVertex}
          fragmentShader={skyFragment}
          uniforms={{ dim: { value: universe ? 0.46 : 1 } }}
        />
      </mesh>
      {!universe && (
        <points renderOrder={-12}>
          <bufferGeometry>
            <bufferAttribute attach="attributes-position" args={[dust, 3]} />
          </bufferGeometry>
          <pointsMaterial
            size={1.15}
            transparent
            depthWrite={false}
            opacity={0.42}
            color="#739dd1"
            toneMapped={false}
            sizeAttenuation={false}
          />
        </points>
      )}
    </>
  );
}
