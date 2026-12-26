import { useCallback, useEffect, useRef, useState } from "react";
import bundled from "../../../assets/model-catalog.json";

export type Bundle = "universe" | "head_output" | "head_full";
type Asset = { size_bytes: number; url: string; sha256: string };
export type Model = Omit<(typeof bundled.models)[number], "assets"> & {
  assets: Partial<Record<"lm_head" | "embed_tokens" | "meta" | "universe", Asset>>;
  universe_installed?: boolean;
  head_output_installed?: boolean;
  head_full_installed?: boolean;
  local_head_path?: string | null;
};
type LocalTrace = {
  id: string;
  title: string;
  model_name: string;
  token_count: number;
  has_local_universe: boolean;
  catalog_slug: string | null;
};
type Progress = {
  slug: string;
  bundle: Bundle;
  status: "downloading" | "installing" | "cancelling" | "complete" | "cancelled" | "failed";
  current_file: string;
  total_bytes: number;
  downloaded_bytes: number;
  mb_per_second: number;
  percent: number;
  error: string;
};
type Snapshot = {
  models: Model[];
  downloads: Progress[];
  refreshed?: boolean;
  local_traces_dir?: string;
};
const defaults: Snapshot = { models: bundled.models, downloads: [] };
const storageKey = "tokenorbit.mirror";
const endpoint = "/api/v1/catalog";

export function matches(model: Model, name: string) {
  const key = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, "");
  const id = key(name.split("/").pop() ?? name);
  return [model.model_id.split("/").pop()!, model.slug, model.display_name].some(
    (label) => key(label) && id.startsWith(key(label))
  );
}
export function running(job: Progress) {
  return ["downloading", "installing", "cancelling"].includes(job.status);
}
export function useHub() {
  const [open, setOpen] = useState(false);
  const [online, setOnline] = useState(false);
  const [catalog, setCatalog] = useState(defaults);
  const [traces, setTraces] = useState<LocalTrace[]>([]);
  const [notice, setNotice] = useState<"fallback" | "failed" | "refreshed" | null>(null);
  const [pending, setPending] = useState("");
  const [prefix, setPrefix] = useState(() => {
    try {
      return localStorage.getItem(storageKey) ?? "";
    } catch {
      return "";
    }
  });
  const valid =
    !prefix.trim() ||
    (URL.canParse(prefix.trim()) &&
      /^https?:\/\//i.test(prefix.trim()) &&
      !/[#\\\s]/.test(prefix.trim()) &&
      !new URL(prefix.trim()).username &&
      !new URL(prefix.trim()).password);
  useEffect(() => {
    try {
      if (valid) localStorage.setItem(storageKey, prefix.trim());
    } catch {
      /* storage is optional */
    }
  }, [prefix, valid]);

  const version = useRef(0);
  const sync = useCallback(async (signal?: AbortSignal) => {
    const request = ++version.current;
    try {
      const res = await fetch(endpoint, { signal, cache: "no-store" });
      if (!res.ok) throw new Error();
      const result: Snapshot = await res.json();
      if (!Array.isArray(result.models) || !Array.isArray(result.downloads)) throw new Error();
      if (!signal?.aborted && request === version.current) {
        setCatalog(result);
        setOnline(true);
      }
      return true;
    } catch {
      if (!signal?.aborted && request === version.current) setOnline(false);
      return false;
    }
  }, []);
  useEffect(() => {
    const req = new AbortController();
    const signal = req.signal;
    async function load() {
      if (!(await sync(signal)) || signal.aborted) return;
      try {
        const res = await fetch("/api/v1/local-traces", { signal, cache: "no-store" });
        if (!res.ok) throw new Error();
        const data = await res.json();
        if (!signal.aborted) setTraces(Array.isArray(data.traces) ? data.traces : []);
      } catch {
        if (!signal.aborted) setTraces([]);
      }
    }
    void load();
    return () => req.abort();
  }, [open, sync]);

  const active = catalog.downloads.filter(running);
  const polling = active.length > 0;
  useEffect(() => {
    if (!polling) return;
    const req = new AbortController();
    let timer: number;
    async function tick() {
      const ok = await sync(req.signal);
      if (!req.signal.aborted) timer = window.setTimeout(tick, ok ? 350 : 3000);
    }
    timer = window.setTimeout(tick, 250);
    return () => {
      req.abort();
      window.clearTimeout(timer);
    };
  }, [polling, sync]);

  async function action(
    op: "download" | "cancel" | "delete" | "refresh",
    slug?: string,
    bundle?: Bundle
  ) {
    setNotice(null);
    setPending(slug ?? op);
    try {
      const url =
        op === "delete"
          ? endpoint + "/" + encodeURIComponent(slug!) + "?bundle=" + bundle
          : endpoint + "/" + op;
      const res = await fetch(
        url,
        op === "delete"
          ? { method: "DELETE" }
          : {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(
                op === "cancel"
                  ? { slug }
                  : { slug, bundle, mirror_prefix: prefix.trim() || undefined }
              ),
            }
      );
      if (!res.ok) throw new Error();
      const data = await res.json();
      version.current++;
      if (op === "refresh" || op === "delete") {
        setCatalog(data);
        if (op === "refresh") setNotice(data.refreshed ? "refreshed" : "fallback");
      } else
        setCatalog((prev) => ({
          ...prev,
          downloads: [...prev.downloads.filter((d) => d.slug !== slug), data],
        }));
      setOnline(true);
    } catch {
      setNotice("failed");
      await sync();
    } finally {
      setPending("");
    }
  }
  const percent = active.length
    ? Math.floor(
        (100 * active.reduce((s, j) => s + j.downloaded_bytes, 0)) /
          Math.max(
            1,
            active.reduce((s, j) => s + j.total_bytes, 0)
          )
      )
    : null;
  return {
    ...catalog,
    open,
    setOpen,
    online,
    notice,
    pending,
    action,
    percent,
    prefix,
    setPrefix,
    valid,
    traces,
    sync,
  };
}
export type Hub = ReturnType<typeof useHub>;
