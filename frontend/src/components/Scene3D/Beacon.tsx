import { useFrame } from "@react-three/fiber";
import { useMemo, useRef } from "react";
import * as THREE from "three";
import type { Vec3 } from "@shared/schema";

const core = new THREE.SphereGeometry(1, 48, 32);
const glow = new THREE.PlaneGeometry(2, 2);
const hit = new THREE.SphereGeometry(1, 12, 8);

const billboard = `
  varying vec2 vPoint;
  void main(){
    vPoint = position.xy;
    vec4 center = modelViewMatrix[3];
    center.xy += position.xy * length(modelViewMatrix[0].xyz);
    gl_Position = projectionMatrix * center;
  }`;
const radial = `
  varying vec2 vPoint;
  uniform vec3 tint;
  uniform float reticle, orbit, intensity, breath;
  float line(float d,float radius,float weight) {
    float aa = max(fwidth(d),.001);
    return 1.-smoothstep(0.,aa*weight,abs(d-radius));
  }
  void main(){
    vec2 p=vPoint;
    float r=length(p);
    float light=exp(-r*r*7.)*.44 + exp(-r*r*53.)*.97;
    if (reticle>.0) {
      float arc=smoothstep(.15,.27,abs(sin(2.*atan(p.y,p.x))));
      float ticks=1.-smoothstep(0.,fwidth(p.x)*1.2,min(abs(p.x),abs(p.y)));
      light += reticle * (line(r,.47,1.05)*.82 + line(r,.64+breath*.06,1.)*arc*.53 +
        ticks*smoothstep(.47,.55,r)*(1.-smoothstep(.68,.76,r))*.94);
    }
    if (orbit>.0){
      vec2 q=mat2(.89,.456,-.456,.89)*p;
      float ellipse=length(q*vec2(1.,2.5));
      light += line(ellipse,.83,1.1)*.87;
    }
    gl_FragColor=vec4(tint,light*intensity*(1.+.16*breath)*(1.-smoothstep(.83,1.,r)));
  }`;

/** Camera-facing halo around a real spherical core. Sizes are in CSS pixels. */
export function Beacon({
  point,
  color,
  radius,
  intensity = 1,
  reticle = 0,
  orbit = false,
  breathe = false,
  onClick,
  onHover,
}: {
  point: Vec3;
  color: string;
  radius: number;
  intensity?: number;
  reticle?: number;
  orbit?: boolean;
  breathe?: boolean;
  onClick?: () => void;
  onHover?: (over: boolean) => void;
}) {
  const ref = useRef<THREE.Group>(null);
  const material = useRef<THREE.ShaderMaterial>(null);
  const uniforms = useMemo(
    () => ({
      tint: { value: new THREE.Color(color).convertLinearToSRGB() },
      reticle: { value: reticle },
      orbit: { value: orbit ? 1 : 0 },
      intensity: { value: intensity },
      breath: { value: 0 },
    }),
    [color, reticle, orbit, intensity]
  );

  useFrame(({ camera, size, clock }) => {
    if (!ref.current) return;
    const depth = Math.max(0.0001, ref.current.position.distanceTo(camera.position));
    const pixel = (2 * depth) / (size.height * camera.projectionMatrix.elements[5]);
    ref.current.scale.setScalar(pixel * THREE.MathUtils.clamp(Math.sqrt(3.5 / depth), 0.78, 1.65));
    if (breathe && material.current)
      material.current.uniforms.breath.value = Math.sin(clock.elapsedTime * 2.6);
  });

  return (
    <group ref={ref} position={point}>
      <mesh geometry={glow} scale={radius * (orbit ? 5.4 : reticle ? 5 : 4)} renderOrder={3}>
        <shaderMaterial
          ref={material}
          transparent
          uniforms={uniforms}
          vertexShader={billboard}
          fragmentShader={radial}
          depthWrite={false}
          blending={THREE.AdditiveBlending}
        />
      </mesh>
      <mesh geometry={core} scale={radius} renderOrder={4}>
        <meshBasicMaterial
          toneMapped={false}
          transparent
          opacity={intensity}
          depthWrite={false}
          color={new THREE.Color(color).lerp(new THREE.Color("white"), reticle > 0.8 ? 0.74 : 0.22)}
        />
      </mesh>
      {(onClick || onHover) && (
        <mesh
          visible={false}
          geometry={hit}
          userData={{ priority: orbit && !!onClick }}
          scale={Math.max(3.7, radius * 1.6)}
          onClick={
            onClick
              ? (e) => {
                  e.stopPropagation();
                  onClick();
                }
              : undefined
          }
          onPointerOver={(e) => {
            e.stopPropagation();
            onHover?.(true);
          }}
          onPointerOut={() => onHover?.(false)}
        />
      )}
    </group>
  );
}
