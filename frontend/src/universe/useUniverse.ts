import type { TokenTrace, UniverseSpace } from "@shared/schema";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { indexOfId, nearest, point, readPack, type Source, type Stars } from "./pack";

export function useUniverse(token: TokenTrace | null, source: Source) {
  // Never apply the previous trace's space/full toggle to a newly selected model.
  const [capture, setCapture] = useState(source);
  const changing = capture !== source;
  const [enabled, setEnabled] = useState(false);
  const [space, setSpace] = useState<UniverseSpace>("output");
  const [overlay, setOverlay] = useState(true);
  const [spotlight, setSpotlight] = useState(true);
  const [radius, setRadius] = useState(0.48);
  const [mask, setMask] = useState(63);
  const [selection, setSelection] = useState<{ id: number } | null>(null);
  const [full, setFull] = useState(false);
  const [reload, setReload] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [data, setData] = useState<Stars | null>(null);
  const [focusRequest, setFocusRequest] = useState(0);
  const input = useRef<HTMLInputElement>(null);
  const views = token?.universe_projections;
  const view = views?.[space] ?? views?.output;
  const basis = view?.basis_id;
  const normalization = view?.metadata.normalization;
  const stars = !changing && enabled && data?.meta.basis_id === basis ? data : null;
  const selected = stars && selection ? indexOfId(stars.ids, selection.id) : -1;
  const neighbors = useMemo(
    () =>
      stars && selected >= 0 ? nearest(stars, point(stars, selected), mask, 10, selected) : [],
    [stars, selected, mask]
  );

  useEffect(() => {
    setCapture(source);
    setSpace("output");
    setFull(false);
    setSelection(null);
    setMask(63);
    setError("");
    setData(null);
    setOverlay(true);
  }, [source]);

  useEffect(() => {
    if (changing || !enabled || !basis || !normalization) return;
    const req = new AbortController();
    setBusy(true);
    setError("");
    readPack(source, space, basis, normalization, full, req.signal)
      .then((pack) => {
        if (!req.signal.aborted) {
          setData(pack);
          setBusy(false);
        }
      })
      .catch((err) => {
        if (req.signal.aborted) return;
        setError(err.message === "missing" ? "missing" : "unavailable");
        setBusy(false);
      });
    return () => req.abort();
  }, [changing, source, space, enabled, basis, normalization, full, reload]);

  const select = useCallback(
    (index: number) => {
      if (!stars) return;
      setMask((prev) => prev | (1 << stars.categories[index]));
      setSelection({ id: stars.ids[index] });
    },
    [stars]
  );
  const clear = useCallback(() => setSelection(null), []);
  const filter = (next: number) => {
    setMask(next);
    if (stars && selected >= 0 && !(next & (1 << stars.categories[selected]))) clear();
  };
  const toggle = useCallback(() => setEnabled((v) => !v), []);
  const focusSearch = useCallback(() => {
    setEnabled(true);
    setFocusRequest((v) => v + 1);
  }, []);
  const lastFocus = useRef(0);
  useEffect(() => {
    if (enabled && stars && input.current && lastFocus.current !== focusRequest) {
      input.current.focus();
      input.current.select();
      lastFocus.current = focusRequest;
    }
  }, [enabled, stars, focusRequest]);

  return {
    enabled,
    toggle,
    view: enabled ? view : null,
    space,
    setSpace,
    stars,
    busy,
    error,
    legacy: !views?.output,
    canLoadFull: source.kind === "sample" && !!source.model && !!stars && !stars.meta.is_full_vocab,
    loadFull: () => setFull(true),
    retry: () => setReload((n) => n + 1),
    full,
    overlay,
    setOverlay,
    spotlight,
    setSpotlight,
    radius,
    setRadius,
    mask,
    filter,
    selected,
    selection,
    select,
    clear,
    neighbors,
    input,
    focusSearch,
    active: !!stars && overlay && spotlight,
  };
}
export type UniverseState = ReturnType<typeof useUniverse>;
