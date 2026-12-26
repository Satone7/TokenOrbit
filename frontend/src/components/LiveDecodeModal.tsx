import { useI18n } from "../i18n";
import { CheckCircle2, AlertCircle, Cpu, Play, Radio, RefreshCw, X } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import type { NormalizationMode, ProjectionMode } from "@shared/schema";
import {
  resolveBackendUrls,
  type LiveAdapterType,
  type LiveDecodeParams,
  type ModelsResponse,
} from "../types/liveApi";

export interface LiveDecodeModalProps {
  open: boolean;
  isStreaming: boolean;
  onClose: () => void;
  onStartLiveDecode: (params: LiveDecodeParams) => void;
}

export function LiveDecodeModal({
  open,
  isStreaming,
  onClose,
  onStartLiveDecode,
}: LiveDecodeModalProps) {
  const { t } = useI18n();
  const dialog = useRef<HTMLDialogElement>(null);
  const [backendUrl, setBackendUrl] = useState("");
  const [status, setStatus] = useState<"idle" | "loading" | "offline" | "online">("idle");
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [probe, setProbe] = useState(0);
  const [adapter, setAdapter] = useState<LiveAdapterType>("hf");
  const [modelId, setModelId] = useState("Qwen/Qwen2.5-0.5B-Instruct");
  const [prompt, setPrompt] = useState("The capital of France is");
  const [limit, setLimit] = useState("8");
  const [temperature, setTemperature] = useState("0");
  const [normalization, setNormalization] = useState<NormalizationMode>("unit_sphere");
  const [projection, setProjection] = useState<ProjectionMode>("semantic_target");
  const [followLatest, setFollowLatest] = useState(true);
  const [problem, setProblem] = useState<
    "modelRequired" | "promptRequired" | "invalidNumber" | null
  >(null);
  const controller = useRef<AbortController | null>(null);

  useEffect(() => {
    if (!open) return;
    const el = dialog.current!;
    el.showModal();
    setProblem(null);
    return () => el.close();
  }, [open]);

  // Probe on open or explicit request. Editing the endpoint cancels stale work.
  const endpoint = useRef(backendUrl);
  useEffect(() => {
    if (!open) return;
    const request = new AbortController();
    controller.current = request;
    const timer = window.setTimeout(() => request.abort("timeout"), 10000);
    const { restBase } = resolveBackendUrls(endpoint.current);
    setStatus("loading");
    setModels(null);
    async function run() {
      try {
        const response = await fetch(`${restBase}/api/v1/models`, { signal: request.signal });
        if (!response.ok) throw new Error();
        const data: ModelsResponse = await response.json();
        if (
          !data.runtime ||
          !Array.isArray(data.cached_models) ||
          !Array.isArray(data.local_hf_models) ||
          !Array.isArray(data.recommended_models)
        )
          throw new Error();
        if (request.signal.aborted) return;
        setModels(data);
        setStatus("online");
      } catch {
        if (!request.signal.aborted || request.signal.reason === "timeout") setStatus("offline");
      } finally {
        window.clearTimeout(timer);
      }
    }
    void run();
    return () => {
      window.clearTimeout(timer);
      request.abort();
    };
  }, [open, probe]);

  if (!open) return null;
  const runtime = models?.runtime;
  const recommendations =
    models?.recommended_models ??
    ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen3-0.6B", "Qwen/Qwen4-35B-A3B"].map((model_id) => ({
      model_id,
    }));
  const picker = (heading: string, options: { model_id: string; extra?: string }[]) =>
    options.length > 0 && (
      <div className="model-list">
        <span>{heading}</span>
        <div className="flex flex-wrap gap-1.5">
          {options.map((m) => (
            <button
              type="button"
              key={m.model_id}
              onClick={() => setModelId(m.model_id)}
              aria-pressed={modelId === m.model_id}
            >
              {m.model_id}
              {m.extra && ` · ${m.extra}`}
            </button>
          ))}
        </div>
      </div>
    );

  const submit = () => {
    if (adapter === "hf" && !modelId.trim()) return setProblem("modelRequired");
    if (!prompt.trim()) return setProblem("promptRequired");
    if (
      !Number.isInteger(+limit) ||
      +limit < 1 ||
      +limit > 64 ||
      (adapter === "hf" &&
        (!temperature || !Number.isFinite(+temperature) || +temperature < 0 || +temperature > 5))
    )
      return setProblem("invalidNumber");
    onStartLiveDecode({
      adapter,
      model_id: modelId.trim(),
      prompt,
      max_new_tokens: +limit,
      temperature: adapter === "hf" ? +temperature : 0,
      top_p: 0.95,
      seed: 42,
      device: "auto",
      dtype: "auto",
      normalization,
      default_projection: projection,
      followLatest,
      backendUrl,
    });
  };

  return (
    <dialog
      ref={dialog}
      className="live-dialog"
      aria-labelledby="decode-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="dialog-body">
        <div className="panel-heading">
          <Radio size={17} />
          <h2 id="decode-title">{t.liveTitle}</h2>
          <span className="ml-2 inline-flex gap-1 text-xs font-normal items-center" role="status">
            {status === "online" ? (
              <>
                <CheckCircle2 size={13} className="text-emerald-300" />
                {t.online}
              </>
            ) : status === "loading" ? (
              t.probing
            ) : status === "offline" ? (
              <>
                <AlertCircle size={13} className="text-amber-300" />
                {t.offline}
              </>
            ) : null}
          </span>
          {runtime && (
            <span className="ml-2 text-xs text-cyan-200 inline-flex items-center gap-1 font-normal">
              <Cpu size={13} />
              {runtime.torch_available
                ? `${runtime.cuda_available ? "CUDA" : runtime.mps_available ? "Apple MPS" : "CPU"} · PyTorch ${runtime.torch_version ?? ""}`
                : t.noTorch}
            </span>
          )}
          <button onClick={onClose} aria-label={t.close}>
            <X size={17} />
          </button>
        </div>
        <div className="instrument-scroll live-fields" onChange={() => setProblem(null)}>
          <div>
            <div className="flex justify-between">
              <label htmlFor="endpoint">{t.endpoint}</label>
              <span className="text-slate-400">{t.endpointHelp}</span>
            </div>
            <div className="flex gap-2 mt-1.5">
              <input
                type="text"
                id="endpoint"
                value={backendUrl}
                placeholder={t.endpointPlaceholder}
                onChange={(e) => {
                  controller.current?.abort();
                  setModels(null);
                  setStatus("idle");
                  setBackendUrl(e.target.value);
                  endpoint.current = e.target.value;
                }}
              />
              <button
                className="tool"
                onClick={() => setProbe((x) => x + 1)}
                disabled={status === "loading"}
              >
                <RefreshCw size={13} className={status === "loading" ? "animate-spin" : ""} />
                {t.check}
              </button>
            </div>
            {status === "offline" && (
              <p className="text-amber-200 mt-1" role="alert">
                {t.errors.connect}
              </p>
            )}
          </div>
          <div>
            <h3>{t.adapter}</h3>
            <div className="grid grid-cols-3 gap-2">
              {(["hf", "mock_qwen4", "mock_dense"] as const).map((id) => (
                <button
                  key={id}
                  className="engine"
                  onClick={() => {
                    setAdapter(id);
                    setProblem(null);
                  }}
                  aria-pressed={adapter === id}
                >
                  {t.engines[id][0]}
                  <span>{t.engines[id][1]}</span>
                </button>
              ))}
            </div>
          </div>
          {adapter === "hf" && (
            <div>
              <label>
                {t.modelId}
                <input
                  type="text"
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                  placeholder="Qwen/Qwen2.5-0.5B-Instruct"
                />
              </label>
              {models &&
                picker(
                  t.loaded,
                  models.cached_models.map((m) => ({ ...m, extra: m.device }))
                )}
              {models &&
                picker(
                  t.cached,
                  models.local_hf_models.map((m) => ({ ...m, extra: `${m.size_mb} MB` }))
                )}
              {picker(t.recommended, recommendations)}
            </div>
          )}
          <label>
            {t.prompt}
            <textarea rows={2} value={prompt} onChange={(e) => setPrompt(e.target.value)} />
          </label>
          {adapter !== "hf" && <p className="text-sky-200">{t.mockHint}</p>}
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
            <label>
              {t.maxTokens}
              <input
                type="number"
                min={1}
                max={64}
                value={limit}
                onChange={(e) => setLimit(e.target.value)}
              />
            </label>
            <label>
              {t.temperature}
              <input
                type="number"
                min={0}
                max={5}
                step={0.1}
                disabled={adapter !== "hf"}
                value={adapter === "hf" ? temperature : 0}
                onChange={(e) => setTemperature(e.target.value)}
              />
            </label>
            <label>
              {t.normalization}
              <select
                value={normalization}
                onChange={(e) => setNormalization(e.target.value as NormalizationMode)}
              >
                {Object.entries(t.norms).map(([id, label]) => (
                  <option key={id} value={id}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
            <label>
              {t.projection}
              <select
                value={projection}
                onChange={(e) => setProjection(e.target.value as ProjectionMode)}
              >
                {Object.entries(t.modes).map(([id, label]) => (
                  <option key={id} value={id}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
          </div>
          <label className="flex gap-2 items-center cursor-pointer">
            <input
              type="checkbox"
              checked={followLatest}
              onChange={(e) => setFollowLatest(e.target.checked)}
            />
            {t.followHint}
          </label>
        </div>
        {problem && (
          <p className="text-rose-200 text-xs px-5 pb-3" role="alert">
            {t[problem]}
          </p>
        )}
        <div className="live-actions">
          <span className="mr-auto text-slate-400">{t.offlineHint}</span>
          <button className="tool" onClick={onClose}>
            {t.cancel}
          </button>
          <button className="tool primary" disabled={isStreaming} onClick={submit}>
            <Play size={13} />
            {t.start}
          </button>
        </div>
      </div>
    </dialog>
  );
}
