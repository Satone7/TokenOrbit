import { useEffect, useMemo, useRef } from "react";
import { useFrame, useThree } from "@react-three/fiber";
import * as THREE from "three";
import type { Vec3 } from "@shared/schema";
import { colors, point, type Stars } from "../../universe/pack";
import type { UniverseState } from "../../universe/useUniverse";
import { scaleVec3 } from "../../utils/traceTimeline";
import { Beacon } from "./Beacon";

const vertex = `
 attribute float category, magnitude, density;
 uniform float uCategoryMask[6], uSpotlightRadius, uPixelRatio, uExposure;
 uniform vec3 uPalette[6], uSpotlightPos;
 uniform bool uSpotlightEnabled, uSelected;
 varying vec3 vTint;
 varying float vEnergy;
 void main(){
   int bin=int(category);
   if(uCategoryMask[bin]<.5){
     gl_Position=vec4(2.,2.,2.,1.);gl_PointSize=1.;return;
   }
   vec4 eye=modelViewMatrix*vec4(position,1.);
   float zoom=clamp(3.46/max(.02,-eye.z),.35,15.);
   float focus=uSpotlightEnabled ? 1.-smoothstep(.0,uSpotlightRadius,length(position-uSpotlightPos)) : 0.;
   float shine=clamp(.62*magnitude+.38*fract(sin(float(gl_VertexID)*.103)*4321.41),0.,1.);
   float spark=pow(shine,4.);
   float opacity=mix(density,1.,smoothstep(1.3,6.,zoom));
   float energy=(.28+spark*1.45)*opacity;
   vEnergy=energy*(uSelected ? .19 : uExposure*(uSpotlightEnabled ? .74 + focus*2.1 : 1.));
   vTint=mix(uPalette[bin],vec3(1.),.08*shine+.38*focus);
   gl_PointSize=uPixelRatio*clamp((3.6+4.*spark+1.3*focus)*sqrt(zoom)*(.78+.22*min(opacity,1.)),2.,14.);
   gl_Position=projectionMatrix*eye;
 }`;
const fragment = `
 varying vec3 vTint;
 varying float vEnergy;
 void main(){
   vec2 p=gl_PointCoord*2.-1.;
   float d=dot(p,p);
   float light=exp(-d*14.)+exp(-d*4.)*.19;
   gl_FragColor=vec4(vTint,vEnergy*light*(1.-smoothstep(.5,1.,d)));
 }`;

// A once-per-pack occupancy estimate keeps dense central groups translucent.
// No buffers or attributes change during playback or category filtering.
function geometryFor(stars: Stars) {
  const { positions: p, categories, magnitude, meta } = stars;
  const cells = new Uint32Array(40 ** 3);
  const slot = new Uint32Array(categories.length);
  const axis = (v: number) => Math.max(0, Math.min(39, Math.floor((v * 19) / meta.radius + 20)));
  for (let i = 0; i < slot.length; i++) {
    const j = 3 * i;
    const id = axis(p[j]) + 40 * axis(p[j + 1]) + 1600 * axis(p[j + 2]);
    slot[i] = id;
    cells[id]++;
  }
  const gain = THREE.MathUtils.clamp(Math.pow(30000 / slot.length, 0.36), 0.57, 1.52);
  const density = Float32Array.from(slot, (id) => gain / Math.sqrt(1 + cells[id] * 0.055));
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(p, 3));
  geometry.setAttribute("category", new THREE.BufferAttribute(categories, 1));
  geometry.setAttribute("magnitude", new THREE.BufferAttribute(magnitude, 1, true));
  geometry.setAttribute("density", new THREE.BufferAttribute(density, 1));
  return geometry;
}

function Constellation({ u, stars, scale }: { u: UniverseState; stars: Stars; scale: number }) {
  const { selected, neighbors } = u;
  const cluster = useMemo(() => {
    const center = scaleVec3(point(stars, selected), scale);
    const ends = neighbors.map(({ index }) => scaleVec3(point(stars, index), scale));
    const vertices = new Float32Array(ends.length * 6);
    const gradient = new Float32Array(ends.length * 6);
    ends.forEach((end, i) => {
      vertices.set(center, i * 6);
      vertices.set(end, i * 6 + 3);
      gradient.set([0.26, 0.74, 1, 0.05, 0.16, 0.29], i * 6);
    });
    return { center, ends, vertices, gradient };
  }, [stars, selected, neighbors, scale]);
  return (
    <>
      <lineSegments renderOrder={1}>
        <bufferGeometry>
          <bufferAttribute attach="attributes-position" args={[cluster.vertices, 3]} />
          <bufferAttribute attach="attributes-color" args={[cluster.gradient, 3]} />
        </bufferGeometry>
        <lineBasicMaterial
          vertexColors
          transparent
          depthWrite={false}
          opacity={0.65}
          blending={THREE.AdditiveBlending}
          toneMapped={false}
        />
      </lineSegments>
      <Beacon
        point={cluster.center}
        radius={4.8}
        reticle={1}
        orbit
        breathe
        color={colors[stars.categories[selected]]}
      />
      {cluster.ends.map((end, j) => (
        <Beacon
          key={neighbors[j].index}
          point={end}
          radius={1.6}
          color={colors[stars.categories[neighbors[j].index]]}
        />
      ))}
    </>
  );
}

// Draw the equatorial cross section of the search radius facing the viewer.
// The star shader itself always tests true XYZ distance.
function Searchlight({ center, radius }: { center: Vec3; radius: number }) {
  return (
    <mesh position={center} scale={radius} renderOrder={-5}>
      <planeGeometry args={[2, 2]} />
      <shaderMaterial
        transparent
        blending={THREE.AdditiveBlending}
        depthWrite={false}
        vertexShader={`
 varying vec2 p;
 void main(){
   p=position.xy;
   vec4 c=modelViewMatrix[3];
   c.xy+=p*length(modelViewMatrix[0].xyz);
   gl_Position=projectionMatrix*c;
 }`}
        fragmentShader={`
 varying vec2 p;
 void main(){
   float r=length(p),aa=max(.0001,fwidth(r));
   float wave=.5+.5*cos(4.*atan(p.y,p.x));
   float edge=(1.-smoothstep(.0,aa*1.3,abs(r-.984)))*pow(wave,3.);
   float energy=exp(-r*r*5.)*.095+exp(-r*r*40.)*.19+.2*edge;
   gl_FragColor=vec4(.2,.73,1.,energy);
 }`}
      />
    </mesh>
  );
}
export function UniverseStarfield({
  u,
  stars,
  scale,
  center,
  blockPick,
}: {
  blockPick: boolean;
  u: UniverseState;
  stars: Stars;
  scale: number;
  center: Vec3;
}) {
  const geometry = useMemo(() => geometryFor(stars), [stars]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const uniforms = useMemo(
    () => ({
      uCategoryMask: { value: new Float32Array(6) },
      uPixelRatio: { value: 1 },
      uExposure: { value: 1 },
      uSpotlightPos: { value: new THREE.Vector3() },
      uSpotlightRadius: { value: 1 },
      uSpotlightEnabled: { value: false },
      uSelected: { value: false },
      uPalette: { value: colors.map((hex) => new THREE.Color(hex).convertLinearToSRGB()) },
    }),
    []
  );
  const shader = useRef<THREE.ShaderMaterial>(null);
  const { gl, camera } = useThree();
  const { mask, select } = u;
  const visible = stars.meta.category_counts.reduce((n, c, i) => n + (mask & (1 << i) ? c : 0), 0);
  const exposure = Math.min(3.2, Math.sqrt(stars.ids.length / Math.max(visible, 1)));
  useFrame(() => {
    if (!shader.current) return;
    const v = shader.current.uniforms;
    v.uExposure.value = exposure;
    v.uPixelRatio.value = gl.getPixelRatio();
    v.uSpotlightPos.value.set(...center);
    v.uSpotlightRadius.value = u.radius * stars.meta.radius;
    v.uSpotlightEnabled.value = u.active;
    v.uSelected.value = u.selected >= 0;
    for (let i = 0; i < 6; i++) v.uCategoryMask.value[i] = (mask >> i) & 1;
  });
  // One allocation-free screen ray test per click. Never invoke Three's
  // O(vocabulary) Points.raycast on hover, wheel or an orbit drag.
  useEffect(() => {
    if (blockPick) return;
    const canvas = gl.domElement;
    const matrix = new THREE.Matrix4();
    let down: PointerEvent | null = null;
    const start = (e: PointerEvent) => {
      down = e.button === 0 ? e : null;
    };
    const end = (e: PointerEvent) => {
      const from = down;
      down = null;
      if (
        !from ||
        from.pointerId !== e.pointerId ||
        Math.hypot(e.clientX - from.clientX, e.clientY - from.clientY) > 4
      )
        return;
      const rect = canvas.getBoundingClientRect();
      const cx = rect.left + rect.width / 2 - e.clientX,
        cy = rect.top + rect.height / 2 - e.clientY;
      const m = matrix.multiplyMatrices(
        camera.projectionMatrix,
        camera.matrixWorldInverse
      ).elements;
      const { positions: p, categories } = stars;
      let best = 5.5 ** 2,
        hit = -1;
      for (let i = 0, j = 0; i < categories.length; i++, j += 3) {
        if (!(mask & (1 << categories[i]))) continue;
        const x = p[j] * scale,
          y = p[j + 1] * scale,
          z = p[j + 2] * scale;
        const w = m[3] * x + m[7] * y + m[11] * z + m[15];
        if (w < camera.near || w > camera.far) continue;
        const dx = cx + ((m[0] * x + m[4] * y + m[8] * z + m[12]) * rect.width) / (2 * w);
        if (Math.abs(dx) > 5.5) continue;
        const dy = cy - ((m[1] * x + m[5] * y + m[9] * z + m[13]) * rect.height) / (2 * w);
        const d = dx * dx + dy * dy;
        if (d < best) {
          best = d;
          hit = i;
        }
      }
      if (hit >= 0) select(hit);
    };
    canvas.addEventListener("pointerdown", start);
    canvas.addEventListener("pointerup", end);
    return () => {
      canvas.removeEventListener("pointerdown", start);
      canvas.removeEventListener("pointerup", end);
    };
  }, [gl, camera, stars, scale, mask, select, blockPick]);

  return (
    <>
      <points
        geometry={geometry}
        scale={scale}
        frustumCulled={false}
        renderOrder={-4}
        raycast={() => {}}
      >
        <shaderMaterial
          ref={shader}
          uniforms={uniforms}
          vertexShader={vertex}
          fragmentShader={fragment}
          transparent
          blending={THREE.AdditiveBlending}
          depthWrite={false}
        />
      </points>
      {u.active && u.selected < 0 && (
        <Searchlight
          center={scaleVec3(center, scale)}
          radius={scale * u.radius * stars.meta.radius}
        />
      )}
      {u.selected >= 0 && <Constellation u={u} stars={stars} scale={scale} />}
    </>
  );
}
