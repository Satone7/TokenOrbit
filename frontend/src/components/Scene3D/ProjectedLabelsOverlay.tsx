import { useFrame } from "@react-three/fiber";
import { memo, useMemo, type ReactNode, type RefObject } from "react";
import * as THREE from "three";
import type { Vec3 } from "@shared/schema";

export interface ScreenLabelItem {
  id: string;
  position: Vec3;
  priority: number;
  color: string;
  content: ReactNode;
}
type LabelProps = { items: ScreenLabelItem[]; domRefs: RefObject<Map<string, HTMLDivElement>> };
type Rect = { x: number; y: number; w: number; h: number };
type Point = { x: number; y: number };

function place(
  point: Point,
  w: number,
  h: number,
  width: number,
  height: number,
  occupied: Rect[],
  path: Point[],
  priority: number
) {
  const side = point.x < width * 0.5 ? -1 : 1;
  const gap = priority === 7 ? 39 : priority === 1 ? 12 : priority === 0 ? 34 : 22;
  const candidates = [side, -side].flatMap((sign) =>
    [0, -1, 1, -2, 2, -3, 3].map((row) => ({
      x: point.x + sign * (gap + w / 2),
      y: point.y + row * (h + 5),
    }))
  );
  for (const sign of [-1, 1]) candidates.push({ x: point.x, y: point.y + sign * (gap + h / 2) });
  let best: Rect | undefined,
    cost = Infinity;
  for (const p of candidates) {
    const x = Math.max(10, Math.min(width - w - 10, p.x - w / 2));
    const y = Math.max(10, Math.min(height - h - 53, p.y - h / 2));
    if (
      occupied.some(
        (b) => x < b.x + b.w + 6 && x + w + 6 > b.x && y < b.y + b.h + 5 && y + h + 5 > b.y
      )
    )
      continue;
    const dx = Math.max(x - point.x, 0, point.x - x - w),
      dy = Math.max(y - point.y, 0, point.y - y - h);
    if (dx + dy < 7) continue;
    const distance = Math.hypot(dx, dy);
    const blocked = path.some(
      (a) => a.x > x - 8 && a.x < x + w + 8 && a.y > y - 8 && a.y < y + h + 8
    );
    if ((priority < 2 && blocked) || (priority === 0 && distance > 103)) continue;
    const score = distance + (blocked ? 200 : 0) + Math.abs(p.y - point.y) * 0.1;
    if (score < cost) {
      cost = score;
      best = { x, y, w, h };
    }
  }
  return best;
}

/** Screen-space work only runs on camera/viewport or label changes. Batch DOM
 * reads before writes to avoid layout reflows while orbiting. */
export function ProjectedLabelsSync({ items, domRefs, path }: LabelProps & { path: Vec3[] }) {
  const cache = useMemo(
    () => ({
      previous: new THREE.Matrix4(),
      matrix: new THREE.Matrix4(),
      scratch: new THREE.Vector3(),
      width: 0,
      height: 0,
      ready: false,
      ordered: [...items].sort((a, b) => b.priority - a.priority),
    }),
    [items, path]
  );
  useFrame(({ camera, size: { width, height } }) => {
    const { matrix, previous, scratch } = cache;
    matrix.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);
    if (cache.ready && matrix.equals(previous) && cache.width === width && cache.height === height)
      return;
    previous.copy(matrix);
    cache.width = width;
    cache.height = height;
    cache.ready = true;
    function project(v: Vec3) {
      scratch.set(...v).applyMatrix4(matrix);
      return { x: (scratch.x + 1) * 0.5 * width, y: (1 - scratch.y) * 0.5 * height, z: scratch.z };
    }
    const projected = path.map(project);
    const guard: Point[] = [];
    projected.forEach((p, i) => {
      if (Math.abs(p.z) > 1) return;
      guard.push(p);
      const prev = projected[i - 1];
      if (!prev || Math.abs(prev.z) > 1) return;
      const n = Math.min(50, Math.ceil(Math.hypot(p.x - prev.x, p.y - prev.y) / 12));
      for (let j = 1; j < n; j++)
        guard.push({ x: p.x + ((prev.x - p.x) * j) / n, y: p.y + ((prev.y - p.y) * j) / n });
    });
    for (const label of items) {
      if (label.id.startsWith("anchor-") || label.id.startsWith("star-"))
        guard.push(project(label.position));
    }
    const occupied: Rect[] = [];
    for (const item of items) {
      if (item.priority === 7) {
        const p = project(item.position);
        if (Math.abs(p.z) <= 1) occupied.push({ x: p.x - 30, y: p.y - 30, w: 60, h: 60 });
      }
    }
    const labels = cache.ordered.map((item) => {
      const el = domRefs.current.get(item.id);
      return { item, el, w: el?.offsetWidth ?? 0, h: el?.offsetHeight ?? 0 };
    });
    const stage = labels[0]?.el?.closest(".stage");
    if (stage) {
      const bounds = stage.getBoundingClientRect();
      for (const control of stage.querySelectorAll(".stage-heading > *, .stage-footer")) {
        const b = control.getBoundingClientRect();
        occupied.push({ x: b.x - bounds.x, y: b.y - bounds.y, w: b.width, h: b.height });
      }
    }
    for (const { item, el, w, h } of labels) {
      if (!el || !w || !h) {
        cache.ready = false;
        continue;
      }
      const p = project(item.position);
      const clipped = Math.abs(p.z) > 1 || p.x < 0 || p.x > width || p.y < 0 || p.y > height;
      const box = clipped
        ? undefined
        : place(p, w, h, width, height, occupied, guard, item.priority);
      if (!box) {
        el.style.visibility = "hidden";
        continue;
      }
      occupied.push(box);
      el.style.visibility = "visible";
      el.style.opacity = item.priority === 0 ? ".83" : "1";
      el.style.transform = `translate3d(${Math.round(box.x)}px,${Math.round(box.y)}px,0)`;
      const line = el.firstElementChild as HTMLElement;
      const dx = p.x - box.x,
        dy = p.y - box.y;
      const sx = Math.max(0, Math.min(w, dx)),
        sy = Math.max(0, Math.min(h, dy));
      line.style.width = `${Math.max(0, Math.hypot(dx - sx, dy - sy) - 5)}px`;
      line.style.transform = `translate(${sx}px,${sy}px) rotate(${Math.atan2(dy - sy, dx - sx)}rad)`;
    }
  });
  return null;
}

export const ProjectedLabelsLayer = memo(function ProjectedLabelsLayer({
  items,
  domRefs,
}: LabelProps) {
  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden">
      {items.map((item) => (
        <div
          key={item.id}
          data-label={item.id}
          className="screen-label"
          ref={(el) => {
            if (el) domRefs.current.set(item.id, el);
            else domRefs.current.delete(item.id);
          }}
        >
          <span className="leader" style={{ backgroundColor: item.color }} />
          {item.content}
        </div>
      ))}
    </div>
  );
});
