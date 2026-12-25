import {
  AlertCircle,
  CheckCircle2,
  Cpu,
  HardDrive,
  Play,
  Radio,
  RefreshCw,
  Server,
  Sparkles,
  X,
  Zap,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";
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
  const [backendUrl, setBackendUrl] = useState("");
  const [modelsInfo, setModelsInfo] = useState<ModelsResponse | null>(null);
  const [statusLoading, setStatusLoading] = useState(false);
  const [statusError, setStatusError] = useState<string | null>(null);

  const [adapter, setAdapter] = useState<LiveAdapterType>("hf");
  const [modelId, setModelId] = useState("Qwen/Qwen2.5-0.5B-Instruct");
  const [prompt, setPrompt] = useState("The capital of France is");
  const [maxNewTokens, setMaxNewTokens] = useState(8);
  const [temperature, setTemperature] = useState(0.0);
  const [normalization, setNormalization] =
    useState<NormalizationMode>("unit_sphere");
  const [defaultProjection, setDefaultProjection] =
    useState<ProjectionMode>("semantic_target");
  const [followLatest, setFollowLatest] = useState(true);
  const [formError, setFormError] = useState<string | null>(null);

  const fetchModels = useCallback(async (urlOverride?: string) => {
    const targetUrl = urlOverride !== undefined ? urlOverride : backendUrl;
    const { restBase } = resolveBackendUrls(targetUrl);
    setStatusLoading(true);
    setStatusError(null);
    try {
      const res = await fetch(`${restBase}/api/v1/models`);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = (await res.json()) as ModelsResponse;
      setModelsInfo(data);
    } catch (err: unknown) {
      setModelsInfo(null);
      setStatusError(
        err instanceof Error
          ? `无法连接后端 (${err.message})。请先运行 make dev 或 uvicorn server.app:app --port 8000。`
          : "无法连接后端服务。"
      );
    } finally {
      setStatusLoading(false);
    }
  }, [backendUrl]);

  useEffect(() => {
    if (open) {
      setFormError(null);
      void fetchModels();
    }
  }, [open, fetchModels]);

  if (!open) return null;

  const runtime = modelsInfo?.runtime;
  const hwBadge = runtime
    ? runtime.cuda_available
      ? `CUDA · PyTorch ${runtime.torch_version ?? ""}`
      : runtime.mps_available
        ? `Apple MPS · PyTorch ${runtime.torch_version ?? ""}`
        : `CPU · PyTorch ${runtime.torch_version ?? ""}`
    : null;

  const handleSubmit = () => {
    setFormError(null);
    if (adapter === "hf" && !modelId.trim()) {
      setFormError("使用 Real PyTorch / HF 引擎时必须填写 HuggingFace model_id 或本地路径。");
      return;
    }
    if (!prompt.trim()) {
      setFormError("Prompt 不能为空。");
      return;
    }
    onStartLiveDecode({
      adapter,
      model_id: modelId.trim(),
      prompt,
      max_new_tokens: Math.max(1, Math.min(64, Number(maxNewTokens) || 8)),
      temperature: Math.max(0, Math.min(5, Number(temperature) || 0)),
      top_p: 0.95,
      seed: 42,
      device: "auto",
      dtype: "auto",
      normalization,
      default_projection: defaultProjection,
      followLatest,
      backendUrl,
    });
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/78 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="flex max-h-[90vh] w-full max-w-2xl flex-col overflow-hidden rounded-xl border border-slate-700/70 bg-[#0b101d] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        {/* Header */}
        <div className="flex items-center justify-between border-b border-slate-800 px-5 py-3.5">
          <div className="flex items-center gap-2.5">
            <span className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/15 text-cyan-300">
              <Radio className="h-4 w-4" />
            </span>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-slate-100">
                  Live Decode — 实时 3D 残差流推流
                </h2>
                {modelsInfo ? (
                  <span className="flex items-center gap-1 rounded-full border border-emerald-500/45 bg-emerald-500/15 px-2 py-0.5 font-mono text-[10px] text-emerald-300">
                    <CheckCircle2 className="h-3 w-3" />
                    ONLINE
                  </span>
                ) : (
                  <span className="flex items-center gap-1 rounded-full border border-amber-500/45 bg-amber-500/15 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                    <AlertCircle className="h-3 w-3" />
                    {statusLoading ? "PROBING" : "OFFLINE"}
                  </span>
                )}
              </div>
              <div className="mt-0.5 flex flex-wrap items-center gap-2 font-mono text-[10px] text-slate-400">
                <span>WS /ws/v1/trace · PyTorch + HuggingFace Transformers</span>
                {hwBadge && (
                  <span className="flex items-center gap-1 rounded bg-slate-800/90 px-1.5 py-0.5 text-cyan-300">
                    <Cpu className="h-2.5 w-2.5" />
                    {hwBadge}
                  </span>
                )}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="关闭 Live Decode 面板"
            className="rounded p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="instrument-scroll flex-1 space-y-4 overflow-y-auto px-5 py-4 text-xs">
          {/* Backend URL & Connection Probe */}
          <div className="space-y-1.5">
            <label className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-slate-400">
              <span className="flex items-center gap-1.5">
                <Server className="h-3 w-3 text-slate-400" />
                Backend Endpoint
              </span>
              <span className="normal-case text-slate-500">
                留空默认走当前同源代理（make dev 零配置）
              </span>
            </label>
            <div className="flex gap-2">
              <input
                type="text"
                value={backendUrl}
                onChange={(e) => setBackendUrl(e.target.value)}
                placeholder="默认同源 (例如 http://127.0.0.1:8000)"
                className="h-8 flex-1 rounded-md border border-slate-700/80 bg-slate-950/80 px-2.5 font-mono text-[11px] text-slate-100 placeholder:text-slate-600 focus:border-cyan-400 focus:outline-none"
              />
              <button
                type="button"
                onClick={() => void fetchModels()}
                disabled={statusLoading}
                className="flex h-8 items-center gap-1.5 rounded-md border border-slate-700/80 bg-slate-900 px-2.5 font-mono text-[11px] text-slate-200 transition hover:border-cyan-400/60 hover:text-cyan-200 disabled:opacity-50"
              >
                <RefreshCw
                  className={`h-3 w-3 ${statusLoading ? "animate-spin" : ""}`}
                />
                <span>检测</span>
              </button>
            </div>
            {statusError && (
              <div className="rounded-md border border-amber-500/40 bg-amber-950/50 px-2.5 py-1.5 text-[11px] text-amber-200">
                {statusError}
              </div>
            )}
          </div>

          {/* Adapter Selector */}
          <div className="space-y-1.5">
            <span className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
              Inference Adapter
            </span>
            <div className="grid grid-cols-3 gap-2">
              {(
                [
                  {
                    id: "hf",
                    title: "PyTorch + HF",
                    sub: "真实权重 Hook 捕获",
                  },
                  {
                    id: "mock_qwen4",
                    title: "Mock Qwen4-35B",
                    sub: "40L Hybrid MoE + PLE",
                  },
                  {
                    id: "mock_dense",
                    title: "Mock Dense 6L",
                    sub: "标准 Dense 基准",
                  },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setAdapter(opt.id)}
                  className={`rounded-lg border p-2.5 text-left transition ${
                    adapter === opt.id
                      ? "border-cyan-400/75 bg-cyan-500/15 text-cyan-100"
                      : "border-slate-800 bg-slate-950/60 text-slate-300 hover:border-slate-600"
                  }`}
                >
                  <div className="font-mono text-[11px] font-semibold">
                    {opt.title}
                  </div>
                  <div className="mt-0.5 text-[10px] text-slate-400">
                    {opt.sub}
                  </div>
                </button>
              ))}
            </div>
          </div>

          {/* Model ID + Quick Picks (for HF adapter) */}
          {adapter === "hf" && (
            <div className="space-y-2.5 rounded-lg border border-slate-800/90 bg-slate-950/55 p-3">
              <div className="space-y-1">
                <label className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                  HuggingFace Model ID 或本地权重路径
                </label>
                <input
                  type="text"
                  value={modelId}
                  onChange={(e) => setModelId(e.target.value)}
                  placeholder="Qwen/Qwen2.5-0.5B-Instruct 或 /path/to/local/model"
                  className="h-8 w-full rounded-md border border-slate-700/80 bg-slate-900/90 px-2.5 font-mono text-[11px] text-slate-100 placeholder:text-slate-600 focus:border-cyan-400 focus:outline-none"
                />
              </div>

              {/* Cached in RAM */}
              {modelsInfo && modelsInfo.cached_models.length > 0 && (
                <div className="space-y-1">
                  <div className="flex items-center gap-1 font-mono text-[9px] uppercase tracking-wider text-emerald-400">
                    <Zap className="h-2.5 w-2.5" />
                    已加载在内存（秒级响应）
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {modelsInfo.cached_models.map((m) => (
                      <button
                        key={m.model_id}
                        type="button"
                        onClick={() => setModelId(m.model_id)}
                        className={`rounded border px-2 py-0.5 font-mono text-[10px] transition ${
                          modelId === m.model_id
                            ? "border-emerald-400 bg-emerald-500/20 text-emerald-200"
                            : "border-emerald-500/35 bg-emerald-950/40 text-emerald-300 hover:border-emerald-400"
                        }`}
                      >
                        {m.model_id} ({m.device})
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Local HF Cache */}
              {modelsInfo && modelsInfo.local_hf_models.length > 0 && (
                <div className="space-y-1">
                  <div className="flex items-center gap-1 font-mono text-[9px] uppercase tracking-wider text-cyan-400">
                    <HardDrive className="h-2.5 w-2.5" />
                    本地 HF 缓存已下载模型
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {modelsInfo.local_hf_models.map((m) => (
                      <button
                        key={m.model_id}
                        type="button"
                        onClick={() => setModelId(m.model_id)}
                        className={`rounded border px-2 py-0.5 font-mono text-[10px] transition ${
                          modelId === m.model_id
                            ? "border-cyan-400 bg-cyan-500/20 text-cyan-100"
                            : "border-slate-700 bg-slate-900/80 text-slate-300 hover:border-cyan-400/60"
                        }`}
                      >
                        {m.model_id} · {m.size_mb} MB
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {/* Recommended Models */}
              <div className="space-y-1">
                <div className="flex items-center gap-1 font-mono text-[9px] uppercase tracking-wider text-slate-400">
                  <Sparkles className="h-2.5 w-2.5 text-amber-400" />
                  推荐模型快捷填入
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {(
                    modelsInfo?.recommended_models ?? [
                      {
                        model_id: "Qwen/Qwen2.5-0.5B-Instruct",
                        params: "0.5B",
                        role: "lightweight_smoke",
                      },
                      {
                        model_id: "Qwen/Qwen3-0.6B",
                        params: "0.6B",
                        role: "lightweight_smoke",
                      },
                      {
                        model_id: "Qwen/Qwen4-35B-A3B",
                        params: "35B-A3B",
                        role: "benchmark_target",
                      },
                    ]
                  ).map((m) => (
                    <button
                      key={m.model_id}
                      type="button"
                      onClick={() => setModelId(m.model_id)}
                      className={`rounded border px-2 py-0.5 font-mono text-[10px] transition ${
                        modelId === m.model_id
                          ? "border-amber-400/75 bg-amber-500/20 text-amber-200"
                          : "border-slate-700/80 bg-slate-900/75 text-slate-300 hover:border-slate-500"
                      }`}
                    >
                      {m.model_id}{" "}
                      <span className="text-slate-500">({m.params})</span>
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* Prompt */}
          <div className="space-y-1">
            <label className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
              Prompt
            </label>
            <textarea
              rows={2}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              className="w-full rounded-md border border-slate-700/80 bg-slate-950/80 px-2.5 py-2 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            />
          </div>

          {/* Numeric & Projection Parameters */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="space-y-1">
              <label className="font-mono text-[10px] text-slate-400">
                Max Tokens
              </label>
              <input
                type="number"
                min={1}
                max={64}
                value={maxNewTokens}
                onChange={(e) => setMaxNewTokens(Number(e.target.value))}
                className="h-8 w-full rounded-md border border-slate-700/80 bg-slate-950/80 px-2 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
            </div>

            <div className="space-y-1">
              <label className="font-mono text-[10px] text-slate-400">
                Temperature
              </label>
              <input
                type="number"
                min={0}
                max={2}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="h-8 w-full rounded-md border border-slate-700/80 bg-slate-950/80 px-2 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
            </div>

            <div className="space-y-1">
              <label className="font-mono text-[10px] text-slate-400">
                Normalization
              </label>
              <select
                value={normalization}
                onChange={(e) =>
                  setNormalization(e.target.value as NormalizationMode)
                }
                className="h-8 w-full rounded-md border border-slate-700/80 bg-slate-950/80 px-2 font-mono text-[11px] text-slate-100 focus:border-cyan-400 focus:outline-none"
              >
                <option value="unit_sphere">unit_sphere</option>
                <option value="rms_norm">rms_norm</option>
                <option value="none">none (raw)</option>
              </select>
            </div>

            <div className="space-y-1">
              <label className="font-mono text-[10px] text-slate-400">
                Projection
              </label>
              <select
                value={defaultProjection}
                onChange={(e) =>
                  setDefaultProjection(e.target.value as ProjectionMode)
                }
                className="h-8 w-full rounded-md border border-slate-700/80 bg-slate-950/80 px-2 font-mono text-[11px] text-slate-100 focus:border-cyan-400 focus:outline-none"
              >
                <option value="semantic_target">semantic_target</option>
                <option value="global_pca">global_pca</option>
                <option value="layer_pca">layer_pca</option>
              </select>
            </div>
          </div>

          {/* Follow Latest Checkbox */}
          <label className="flex cursor-pointer items-center gap-2 text-xs text-slate-300">
            <input
              type="checkbox"
              checked={followLatest}
              onChange={(e) => setFollowLatest(e.target.checked)}
              className="h-3.5 w-3.5 rounded border-slate-600 bg-slate-900 accent-cyan-400"
            />
            <span>
              流式解码时自动追踪最新生成的 Token（Follow Latest）
            </span>
          </label>

          {formError && (
            <div className="rounded-md border border-rose-500/50 bg-rose-950/60 px-3 py-2 text-xs text-rose-200">
              {formError}
            </div>
          )}
        </div>

        {/* Footer Actions */}
        <div className="flex items-center justify-between border-t border-slate-800 bg-slate-950/60 px-5 py-3">
          <span className="font-mono text-[10px] text-slate-500">
            离线静态模式可随时使用 Load JSON 或拖拽本地文件
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              className="rounded-md border border-slate-700 px-3 py-1.5 font-mono text-xs text-slate-300 transition hover:bg-slate-800"
            >
              取消
            </button>
            <button
              type="button"
              disabled={isStreaming}
              onClick={handleSubmit}
              className="flex items-center gap-1.5 rounded-md border border-cyan-400/70 bg-cyan-500/20 px-4 py-1.5 font-mono text-xs font-medium text-cyan-100 shadow-[0_0_14px_rgba(56,189,248,0.22)] transition hover:bg-cyan-500/30 disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              <span>Start Live Decode</span>
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
