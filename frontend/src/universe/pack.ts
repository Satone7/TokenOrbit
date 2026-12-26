import type { UniverseSpace, Vec3 } from "@shared/schema";

export const colors = ["#fbbf24", "#38bdf8", "#34d399", "#a78bfa", "#fb7185", "#94a3b8"];
export interface Meta {
  available_spaces?: UniverseSpace[];
  version: number;
  space: UniverseSpace;
  rendered_count: number;
  vocab_size: number;
  is_tied: boolean;
  is_full_vocab: boolean;
  pos_scale: number;
  magnitude_predictor: [number, number];
  radius: number;
  basis_id: string;
  category_counts: number[];
  explained_variance_ratio: Vec3;
  offset?: number;
  length: number;
  payload_sha256: string;
}

export interface Stars {
  meta: Meta;
  positions: Float32Array;
  ids: Uint32Array;
  categories: Uint8Array;
  magnitude: Uint8Array;
  norms: Float32Array;
  texts: string[];
  folded: string[];
}

export type Source =
  | { kind: "sample"; prefix: string; model?: string }
  | { kind: "library"; adapter: "catalog" | "local"; model: string; standalone?: string }
  | { kind: "local"; files: File[] }
  | { kind: "live"; base: string; adapter: string; model: string };

export async function readPack(
  source: Source,
  space: UniverseSpace,
  basis: string | undefined,
  normalization: string,
  full: boolean,
  signal: AbortSignal
): Promise<Stars> {
  const get = async (url: string) => {
    const response = await fetch(url, { signal });
    if (!response.ok) throw new Error("unavailable");
    return response;
  };
  let meta: Meta;
  let binary: ArrayBuffer;
  if (source.kind === "local") {
    const json = source.files.find(
      (f) => f.name === "universe.json" || f.name.endsWith(".universe.json")
    );
    const bin = source.files.find(
      (f) => f.name === "universe.bin" || f.name.endsWith(".universe.bin")
    );
    if (!json || !bin) throw new Error("missing");
    meta = JSON.parse(await json.text()).spaces[space];
    binary = await bin.arrayBuffer();
  } else if (source.kind === "sample" && !full) {
    const [index, data] = await Promise.all([
      get(source.prefix + ".universe.json"),
      get(source.prefix + ".universe.bin"),
    ]);
    meta = (await index.json()).spaces[space];
    binary = await data.arrayBuffer();
  } else {
    const { base, adapter, model } =
      source.kind === "sample"
        ? { base: "", adapter: "hf", model: source.model }
        : source.kind === "library"
          ? { ...source, base: "" }
          : source;
    const params = new URLSearchParams({
      adapter,
      space,
      normalization,
      max_points: "0",
    });
    if (basis) params.set("basis_id", basis);
    if (adapter === "hf" || source.kind === "library") {
      if (!model) throw new Error("missing");
      params.set("model_id", model);
    }
    const url = (part: string) => base + "/api/v1/universe/" + part + "?" + params;
    meta = await (await get(url("meta"))).json();
    if (basis && meta.basis_id !== basis) throw new Error("mismatch");
    params.set("basis_id", meta.basis_id);
    binary = await (await get(url("binary"))).arrayBuffer();
  }
  if (
    !meta ||
    meta.version !== 1 ||
    meta.space !== space ||
    (basis && meta.basis_id !== basis) ||
    !Number.isFinite(meta.radius) ||
    meta.radius <= 0 ||
    !Number.isFinite(meta.pos_scale) ||
    meta.pos_scale <= 0 ||
    !Array.isArray(meta.magnitude_predictor) ||
    meta.magnitude_predictor.length !== 2 ||
    !meta.magnitude_predictor.every(Number.isFinite) ||
    !Array.isArray(meta.category_counts) ||
    meta.category_counts.length !== 6 ||
    meta.category_counts.some((n) => !Number.isSafeInteger(n) || n < 0) ||
    meta.category_counts.reduce((a, b) => a + b, 0) !== meta.rendered_count ||
    !Number.isSafeInteger(meta.vocab_size) ||
    !Number.isSafeInteger(meta.offset ?? 0) ||
    (meta.offset ?? 0) < 0 ||
    !Number.isSafeInteger(meta.length) ||
    meta.length < 1 ||
    !Number.isInteger(meta.rendered_count) ||
    meta.rendered_count <= 0 ||
    meta.rendered_count > meta.vocab_size
  )
    throw new Error("mismatch");
  const start = meta.offset ?? 0;
  const payload = binary.slice(start, start + meta.length);
  if (payload.byteLength !== meta.length) throw new Error("incomplete");
  if (globalThis.crypto?.subtle) {
    const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", payload));
    if (Array.from(digest, (b) => b.toString(16).padStart(2, "0")).join("") !== meta.payload_sha256)
      throw new Error("mismatch");
  }
  const blob = new Blob([payload]);
  const raw = await new Response(
    blob.stream().pipeThrough(new DecompressionStream("gzip"))
  ).arrayBuffer();
  signal.throwIfAborted();
  const n = meta.rendered_count;
  const bytes = new Uint8Array(raw);
  if (bytes.length < n * 16) throw new Error("incomplete");
  // Invert the byte-plane shuffle directly into native typed arrays.
  function planes(offset: number, width: number) {
    const output = new Uint8Array(n * width);
    for (let plane = 0; plane < width; plane++) {
      const from = (offset + plane) * n;
      for (let i = 0; i < n; i++) output[width * i + plane] = bytes[from + i];
    }
    return output.buffer;
  }
  const positions = Float32Array.from(new Int16Array(planes(0, 6)), (v) => v * meta.pos_scale);
  const categories = new Uint8Array(raw, 6 * n, n);
  const magnitude = new Uint8Array(raw, 7 * n, n);
  const ids = new Uint32Array(planes(8, 4));
  const norms = new Float32Array(planes(12, 4));
  const text = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(
    bytes.subarray(16 * n)
  );
  const texts = text.split("\0");
  const [startNorm, gain] = meta.magnitude_predictor;
  if (texts.length !== n) throw new Error("invalid dictionary");
  for (let i = 0; i < n; i++) {
    if (
      categories[i] >= 6 ||
      ids[i] >= meta.vocab_size ||
      (i && ids[i] <= ids[i - 1]) ||
      !Number.isFinite(norms[i])
    )
      throw new Error("invalid star");
    const estimate = Math.min(255, Math.max(0, (norms[i] - startNorm) * gain));
    magnitude[i] += Math.trunc(estimate);
    if (texts[i] === "\x01#") texts[i] = "#" + ids[i];
    else if (texts[i].includes("\x01"))
      texts[i] = texts[i].replace(/\x01([\x010])/g, (_, v) => (v === "0" ? "\0" : "\x01"));
  }
  return {
    meta,
    positions,
    ids,
    categories,
    magnitude,
    norms,
    texts,
    folded: texts.map((t) => t.toLowerCase()),
  };
}

export function indexOfId(ids: Uint32Array, id: number) {
  let a = 0,
    b = ids.length - 1;
  while (a <= b) {
    const mid = (a + b) >>> 1;
    if (ids[mid] === id) return mid;
    if (ids[mid] < id) a = mid + 1;
    else b = mid - 1;
  }
  return -1;
}

export function search(stars: Stars, query: string) {
  if (!query) return [];
  if (/^#\d+$/.test(query)) {
    const i = indexOfId(stars.ids, Number(query.slice(1)));
    return i < 0 ? [] : [i];
  }
  const exact: number[] = [],
    prefix: number[] = [],
    matches: number[] = [];
  const q = query.toLowerCase();
  for (let i = 0; i < stars.folded.length; i++) {
    const text = stars.folded[i];
    if (!text.includes(q)) continue;
    if (stars.texts[i] === query) exact.unshift(i);
    else if (text === q || text.trim() === q) exact.push(i);
    else if (prefix.length < 8 && text.startsWith(q)) prefix.push(i);
    else if (matches.length < 8) matches.push(i);
  }
  return [...exact, ...prefix, ...matches].slice(0, 8);
}

export function point(stars: Stars, i: number): Vec3 {
  const p = stars.positions,
    k = i * 3;
  return [p[k], p[k + 1], p[k + 2]];
}

export interface Neighbor {
  index: number;
  distance: number;
}
// A bounded sorted list avoids sorting or allocating V distances per playback step.
export function nearest(
  stars: Stars,
  center: Vec3,
  mask: number,
  k: number,
  except = -1
): Neighbor[] {
  const { positions: p, categories } = stars;
  const indices = new Int32Array(k);
  const dist = new Float64Array(k).fill(Infinity);
  for (let i = 0, j = 0; i < categories.length; i++, j += 3) {
    if (i === except || !(mask & (1 << categories[i]))) continue;
    const d = (p[j] - center[0]) ** 2 + (p[j + 1] - center[1]) ** 2 + (p[j + 2] - center[2]) ** 2;
    if (d >= dist[k - 1]) continue;
    let r = k - 1;
    while (r > 0 && dist[r - 1] > d) {
      dist[r] = dist[r - 1];
      indices[r] = indices[r - 1];
      r--;
    }
    dist[r] = d;
    indices[r] = i;
  }
  return Array.from(indices, (index, i) => ({ index, distance: Math.sqrt(dist[i]) })).filter((n) =>
    Number.isFinite(n.distance)
  );
}
