import { useFrame } from "@react-three/fiber";
import { memo, useMemo, type ReactNode } from "react";
import * as THREE from "three";
import type { Vec3 } from "@shared/schema";

export interface ScreenLabelItem {
  id: string;
  position: Vec3;
  /** Optional CSS pixel offset [dx, dy] applied after center alignment. */
  offsetPx?: [number, number];
  content: ReactNode;
}

/**
 * Runs inside the R3F <Canvas> and projects 3D world positions onto 2D screen pixels
 * every frame, updating DOM node transforms directly (zero React re-renders, zero
 * ReactDOM.createRoot portals — 100% compatible with React 19 StrictMode).
 */
export function ProjectedLabelsSync({
  items,
  domRefs,
}: {
  items: ScreenLabelItem[];
  domRefs: React.MutableRefObject<Map<string, HTMLDivElement>>;
}) {
  const scratch = useMemo(() => new THREE.Vector3(), []);

  useFrame(({ camera, size }) => {
    for (const item of items) {
      const el = domRefs.current.get(item.id);
      if (!el) continue;

      scratch.set(item.position[0], item.position[1], item.position[2]);
      scratch.project(camera);

      // Hide labels clipped behind camera or far outside NDC frustum
      if (scratch.z < -1 || scratch.z > 1) {
        el.style.opacity = "0";
        continue;
      }

      const x = (scratch.x * 0.5 + 0.5) * size.width;
      const y = (-scratch.y * 0.5 + 0.5) * size.height;
      const dx = item.offsetPx?.[0] ?? 0;
      const dy = item.offsetPx?.[1] ?? 0;

      el.style.opacity = "1";
      el.style.transform = `translate3d(${(x + dx).toFixed(1)}px, ${(y + dy).toFixed(1)}px, 0) translate(-50%, -50%)`;
    }
  });

  return null;
}

/** Single lightweight 2D HUD layer mounted outside <Canvas> at z-[5] (strictly under z-20 panels). */
export const ProjectedLabelsLayer = memo(function ProjectedLabelsLayer({
  items,
  domRefs,
}: {
  items: ScreenLabelItem[];
  domRefs: React.MutableRefObject<Map<string, HTMLDivElement>>;
}) {
  return (
    <div className="pointer-events-none absolute inset-0 z-[5] overflow-hidden">
      {items.map((item) => (
        <div
          key={item.id}
          ref={(el) => {
            if (el) {
              domRefs.current.set(item.id, el);
            } else {
              domRefs.current.delete(item.id);
            }
          }}
          style={{
            position: "absolute",
            top: 0,
            left: 0,
            opacity: 0,
            willChange: "transform",
          }}
        >
          {item.content}
        </div>
      ))}
    </div>
  );
});
