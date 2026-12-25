import { AlertTriangle, FileJson, X } from "lucide-react";
import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type DragEvent,
} from "react";
import {
  TRACE_SCHEMA_VERSION,
  type ProjectionMode,
  type TraceDocument,
} from "@shared/schema";
import { BottomTimelineBar } from "./components/BottomTimelineBar";
import { LeftControlPanel } from "./components/LeftControlPanel";
import { LiveDecodeModal } from "./components/LiveDecodeModal";
import { RightInspectorPanel } from "./components/RightInspectorPanel";
import { ResidualSceneCanvas } from "./components/Scene3D/ResidualSceneCanvas";
import { TopTokenStrip } from "./components/TopTokenStrip";
import { SAMPLE_PRESETS, type PlaybackSpeed } from "./constants/colors";
import {
  resolveBackendUrls,
  type LiveDecodeParams,
  type LiveStreamStatus,
  type WsTraceMessage,
} from "./types/liveApi";
import {
  DEFAULT_VISIBILITY,
  type LayerVisibilityState,
} from "./types/visualizer";
import {
  buildTimelineSteps,
  getStepIndexForLayer,
  validateTraceDocument,
} from "./utils/traceTimeline";

const INITIAL_LIVE_STATUS: LiveStreamStatus = {
  active: false,
  connecting: false,
  receivedCount: 0,
  targetCount: 0,
  modelName: "",
  followLatest: true,
};

export function App() {
  const [trace, setTrace] = useState<TraceDocument | null>(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [selectedSampleId, setSelectedSampleId] = useState<string>(
    SAMPLE_PRESETS[0].id
  );
  const [customFileName, setCustomFileName] = useState<string | null>(null);

  const [activeTokenIndex, setActiveTokenIndex] = useState(0);
  const [projectionMode, setProjectionMode] =
    useState<ProjectionMode>("semantic_target");
  const [activeStepIndex, setActiveStepIndex] = useState(0);
  const [hoveredStepIndex, setHoveredStepIndex] = useState<number | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState<PlaybackSpeed>(1);
  const [progressiveMode, setProgressiveMode] = useState(false);
  const [visibility, setVisibility] =
    useState<LayerVisibilityState>(DEFAULT_VISIBILITY);

  const [leftCollapsed, setLeftCollapsed] = useState(false);
  const [rightCollapsed, setRightCollapsed] = useState(false);
  const [liveModalOpen, setLiveModalOpen] = useState(false);
  const [cameraResetCounter, setCameraResetCounter] = useState(0);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const dragDepthRef = useRef(0);

  // WebSocket live streaming state
  const wsRef = useRef<WebSocket | null>(null);
  const followLatestRef = useRef(true);
  const liveDraftRef = useRef<TraceDocument | null>(null);
  const [liveStatus, setLiveStatus] =
    useState<LiveStreamStatus>(INITIAL_LIVE_STATUS);

  const closeActiveSocket = useCallback(() => {
    if (wsRef.current) {
      const sock = wsRef.current;
      wsRef.current = null;
      sock.onopen = null;
      sock.onmessage = null;
      sock.onerror = null;
      sock.onclose = null;
      if (
        sock.readyState === WebSocket.OPEN ||
        sock.readyState === WebSocket.CONNECTING
      ) {
        sock.close(1000, "Client stopped stream");
      }
    }
    setLiveStatus((prev) => ({ ...prev, active: false, connecting: false }));
  }, []);

  useEffect(() => {
    return () => {
      closeActiveSocket();
    };
  }, [closeActiveSocket]);

  const applyTraceDocument = useCallback(
    (doc: TraceDocument, customName: string | null) => {
      setTrace(doc);
      setCustomFileName(customName);
      setErrorMsg(null);
      setIsPlaying(false);
      setHoveredStepIndex(null);
      const initialProj = doc.available_projections.includes(
        doc.default_projection
      )
        ? doc.default_projection
        : doc.available_projections[0] ?? "semantic_target";
      setProjectionMode(initialProj);
      setActiveTokenIndex(0);
      const initialSteps = buildTimelineSteps(doc.tokens[0], initialProj);
      setActiveStepIndex(Math.max(0, initialSteps.length - 1));
    },
    []
  );

  // Load sample preset by ID
  const loadSamplePreset = useCallback(
    async (sampleId: string) => {
      closeActiveSocket();
      const preset =
        SAMPLE_PRESETS.find((s) => s.id === sampleId) ?? SAMPLE_PRESETS[0];
      setLoading(true);
      setErrorMsg(null);
      setSelectedSampleId(preset.id);
      try {
        const res = await fetch(preset.url);
        if (!res.ok) {
          throw new Error(`HTTP ${res.status} 加载 ${preset.url} 失败`);
        }
        const json: unknown = await res.json();
        const checked = validateTraceDocument(json);
        if (!checked.ok) {
          throw new Error(checked.error);
        }
        applyTraceDocument(checked.doc, null);
      } catch (err: unknown) {
        setErrorMsg(err instanceof Error ? err.message : String(err));
      } finally {
        setLoading(false);
      }
    },
    [applyTraceDocument, closeActiveSocket]
  );

  useEffect(() => {
    void loadSamplePreset(SAMPLE_PRESETS[0].id);
  }, [loadSamplePreset]);

  // Handle uploaded or dragged Trace JSON file
  const handleLoadLocalFile = useCallback(
    async (file: File) => {
      closeActiveSocket();
      try {
        const text = await file.text();
        let parsed: unknown;
        try {
          parsed = JSON.parse(text);
        } catch {
          setErrorMsg(`文件 "${file.name}" 不是合法的 JSON 格式。`);
          return;
        }
        const checked = validateTraceDocument(parsed);
        if (!checked.ok) {
          setErrorMsg(`Trace 校验失败 (${file.name})：${checked.error}`);
          return;
        }
        applyTraceDocument(checked.doc, `Local: ${file.name}`);
      } catch (err: unknown) {
        setErrorMsg(
          `读取文件失败：${err instanceof Error ? err.message : String(err)}`
        );
      }
    },
    [applyTraceDocument, closeActiveSocket]
  );

  // One-click Export JSON of the active trace
  const handleExportJson = useCallback(() => {
    if (!trace || trace.tokens.length === 0) return;
    const jsonText = JSON.stringify(trace, null, 2);
    const blob = new Blob([jsonText], { type: "application/json;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const safeId = trace.trace_id.replace(/[^a-zA-Z0-9._-]+/g, "_");
    const link = document.createElement("a");
    link.href = url;
    link.download = `${safeId || "tokenorbit-trace"}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  }, [trace]);

  // Start Live WebSocket Streaming Decode
  const handleStartLiveDecode = useCallback(
    (params: LiveDecodeParams) => {
      closeActiveSocket();
      setErrorMsg(null);
      setIsPlaying(false);
      setHoveredStepIndex(null);
      setLiveModalOpen(false);

      followLatestRef.current = params.followLatest;
      liveDraftRef.current = null;

      const { wsTraceUrl } = resolveBackendUrls(params.backendUrl);
      setLiveStatus({
        active: true,
        connecting: true,
        receivedCount: 0,
        targetCount: params.max_new_tokens,
        modelName:
          params.adapter === "hf" ? params.model_id : params.adapter,
        followLatest: params.followLatest,
      });

      let ws: WebSocket;
      try {
        ws = new WebSocket(wsTraceUrl);
      } catch (err: unknown) {
        setLiveStatus(INITIAL_LIVE_STATUS);
        setErrorMsg(
          `无法创建 WebSocket 连接 (${wsTraceUrl})：${err instanceof Error ? err.message : String(err)}`
        );
        return;
      }
      wsRef.current = ws;

      ws.onopen = () => {
        ws.send(
          JSON.stringify({
            adapter: params.adapter,
            model_id: params.adapter === "hf" ? params.model_id : null,
            prompt: params.prompt,
            max_new_tokens: params.max_new_tokens,
            temperature: params.temperature,
            top_p: params.top_p,
            seed: params.seed,
            device: params.device,
            dtype: params.dtype,
            normalization: params.normalization,
            default_projection: params.default_projection,
          })
        );
      };

      ws.onmessage = (event: MessageEvent<string>) => {
        let msg: WsTraceMessage;
        try {
          msg = JSON.parse(event.data) as WsTraceMessage;
        } catch {
          return;
        }

        if (msg.type === "init") {
          liveDraftRef.current = {
            schema_version: TRACE_SCHEMA_VERSION,
            trace_id: msg.trace_id,
            created_at: new Date().toISOString(),
            model: msg.model,
            prompt: msg.prompt,
            prompt_tokens: msg.prompt_tokens,
            generated_text: "",
            normalization: params.normalization,
            default_projection: params.default_projection,
            available_projections: [
              "semantic_target",
              "global_pca",
              "layer_pca",
            ],
            global_projections: {},
            tokens: [],
          };
          setProjectionMode(params.default_projection);
          setLiveStatus((prev) => ({
            ...prev,
            connecting: false,
            modelName: msg.model.name,
          }));
        } else if (msg.type === "token") {
          const draft = liveDraftRef.current;
          if (!draft) return;
          const nextTokens = [...draft.tokens, msg.token];
          const updated: TraceDocument = {
            ...draft,
            generated_text: nextTokens
              .map((t) => t.output_token.token)
              .join(""),
            global_projections: {
              global_pca: msg.token.projections.global_pca.metadata,
            },
            tokens: nextTokens,
          };
          liveDraftRef.current = updated;
          setTrace(updated);
          setCustomFileName(`Live: ${updated.model.name}`);
          setLiveStatus((prev) => ({
            ...prev,
            connecting: false,
            receivedCount: nextTokens.length,
          }));

          const newTokenIdx = nextTokens.length - 1;
          if (followLatestRef.current || newTokenIdx === 0) {
            setActiveTokenIndex(newTokenIdx);
            const stepsForTok = buildTimelineSteps(
              msg.token,
              params.default_projection
            );
            setActiveStepIndex(Math.max(0, stepsForTok.length - 1));
          }
        } else if (msg.type === "complete") {
          // Swap in final authoritative TraceDocument (unified fixed global_pca)
          // while preserving the user's current projectionMode, visibility, camera & token index
          liveDraftRef.current = msg.trace;
          setTrace(msg.trace);
          setCustomFileName(`Live: ${msg.trace.model.name}`);
          setLiveStatus((prev) => ({
            ...prev,
            active: false,
            connecting: false,
            receivedCount: msg.trace.tokens.length,
          }));
          closeActiveSocket();
        } else if (msg.type === "error") {
          setErrorMsg(`Live Decode 错误：${msg.message}`);
          closeActiveSocket();
        }
      };

      ws.onerror = () => {
        setErrorMsg(
          `WebSocket 连接异常 (${wsTraceUrl})，请确认 FastAPI 后端已启动。`
        );
        closeActiveSocket();
      };

      ws.onclose = (ev: CloseEvent) => {
        if (wsRef.current === ws) {
          wsRef.current = null;
          setLiveStatus((prev) => ({
            ...prev,
            active: false,
            connecting: false,
          }));
          if (ev.code !== 1000 && ev.code !== 1005) {
            setErrorMsg(
              (prev) => prev ?? `WebSocket 已断开 (code=${ev.code})。`
            );
          }
        }
      };
    },
    [closeActiveSocket]
  );

  const handleToggleFollowLatest = useCallback(() => {
    setLiveStatus((prev) => {
      const next = !prev.followLatest;
      followLatestRef.current = next;
      return { ...prev, followLatest: next };
    });
  }, []);

  const activeToken = useMemo(() => {
    if (!trace || trace.tokens.length === 0) return null;
    return trace.tokens[activeTokenIndex] ?? trace.tokens[0] ?? null;
  }, [trace, activeTokenIndex]);

  const timelineSteps = useMemo(() => {
    if (!activeToken) return [];
    return buildTimelineSteps(activeToken, projectionMode);
  }, [activeToken, projectionMode]);

  const clampedStepIndex = Math.min(
    activeStepIndex,
    Math.max(timelineSteps.length - 1, 0)
  );
  const activeStep = timelineSteps[clampedStepIndex] ?? null;

  const handleSelectToken = useCallback(
    (nextIndex: number) => {
      if (!trace || trace.tokens.length === 0) return;
      const bounded = Math.max(0, Math.min(trace.tokens.length - 1, nextIndex));
      setActiveTokenIndex(bounded);
      setIsPlaying(false);
      setHoveredStepIndex(null);
      const nextSteps = buildTimelineSteps(
        trace.tokens[bounded],
        projectionMode
      );
      setActiveStepIndex((prev) =>
        Math.min(prev, Math.max(0, nextSteps.length - 1))
      );
    },
    [trace, projectionMode]
  );

  const handleStepDelta = useCallback(
    (delta: number) => {
      setIsPlaying(false);
      setActiveStepIndex((prev) =>
        Math.max(0, Math.min(Math.max(timelineSteps.length - 1, 0), prev + delta))
      );
    },
    [timelineSteps.length]
  );

  const handleTogglePlay = useCallback(() => {
    setIsPlaying((prev) => {
      if (!prev) {
        setProgressiveMode(true);
        setActiveStepIndex((curr) =>
          curr >= timelineSteps.length - 1 ? 0 : curr
        );
      }
      return !prev;
    });
  }, [timelineSteps.length]);

  const handleSelectLayer = useCallback(
    (layerIdx: number) => {
      setIsPlaying(false);
      setActiveStepIndex(getStepIndexForLayer(timelineSteps, layerIdx));
    },
    [timelineSteps]
  );

  const handleToggleVisibility = useCallback(
    (key: keyof LayerVisibilityState) => {
      setVisibility((prev) => ({ ...prev, [key]: !prev[key] }));
    },
    []
  );

  const handleResetCamera = useCallback(() => {
    setCameraResetCounter((c) => c + 1);
  }, []);

  // Playback timer
  useEffect(() => {
    if (!isPlaying || timelineSteps.length <= 1) return;
    const intervalMs = Math.max(45, Math.round(280 / speed));
    const timer = window.setInterval(() => {
      setActiveStepIndex((prev) => {
        if (prev >= timelineSteps.length - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [isPlaying, speed, timelineSteps.length]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (
        target &&
        (target.tagName === "INPUT" ||
          target.tagName === "TEXTAREA" ||
          target.tagName === "SELECT")
      ) {
        return;
      }
      if (e.metaKey || e.ctrlKey || e.altKey) return;

      if (e.code === "Space" && !liveModalOpen) {
        e.preventDefault();
        handleTogglePlay();
      } else if (e.key === "ArrowRight" && !liveModalOpen) {
        e.preventDefault();
        handleStepDelta(1);
      } else if (e.key === "ArrowLeft" && !liveModalOpen) {
        e.preventDefault();
        handleStepDelta(-1);
      } else if (e.key === "[" && !liveModalOpen) {
        e.preventDefault();
        handleSelectToken(activeTokenIndex - 1);
      } else if (e.key === "]" && !liveModalOpen) {
        e.preventDefault();
        handleSelectToken(activeTokenIndex + 1);
      } else if ((e.key === "r" || e.key === "R") && !liveModalOpen) {
        e.preventDefault();
        handleResetCamera();
      } else if (e.key === "Escape" && liveModalOpen) {
        setLiveModalOpen(false);
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    activeTokenIndex,
    handleResetCamera,
    handleSelectToken,
    handleStepDelta,
    handleTogglePlay,
    liveModalOpen,
  ]);

  // Full-window drag & drop handlers
  const handleDragEnter = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    dragDepthRef.current += 1;
    if (e.dataTransfer.types.includes("Files")) {
      setIsDraggingFile(true);
    }
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.dataTransfer.dropEffect = "copy";
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) {
      setIsDraggingFile(false);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    dragDepthRef.current = 0;
    setIsDraggingFile(false);
    const file = e.dataTransfer.files?.[0];
    if (file) {
      void handleLoadLocalFile(file);
    }
  };

  if (loading && !trace) {
    return (
      <div className="flex h-screen w-screen flex-col items-center justify-center gap-3 bg-[#060913] font-mono text-sm text-cyan-300">
        <div className="h-8 w-8 animate-spin rounded-full border-2 border-cyan-500/30 border-t-cyan-400" />
        <div>Loading TokenOrbit Residual Stream...</div>
      </div>
    );
  }

  if (!trace || !activeToken || !activeStep) {
    return (
      <div className="flex h-screen w-screen flex-col items-center justify-center gap-4 bg-[#060913] p-6 text-center">
        <AlertTriangle className="h-8 w-8 text-rose-400" />
        <div className="font-mono text-sm text-rose-200">
          {errorMsg ?? "未能加载任何有效的 Trace 数据。"}
        </div>
        <button
          type="button"
          onClick={() => void loadSamplePreset(SAMPLE_PRESETS[0].id)}
          className="rounded-md border border-cyan-500/50 bg-cyan-500/15 px-4 py-2 font-mono text-xs text-cyan-200 hover:bg-cyan-500/25"
        >
          重试加载默认样本
        </button>
      </div>
    );
  }

  const activeProjView = activeToken.projections[projectionMode];

  return (
    <div
      className="relative flex h-screen w-screen flex-col overflow-hidden bg-[#060913] text-slate-100 select-none"
      onDragEnter={handleDragEnter}
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
    >
      {/* Top Token Strip */}
      <TopTokenStrip
        trace={trace}
        activeTokenIndex={activeTokenIndex}
        selectedSampleId={selectedSampleId}
        customFileName={customFileName}
        liveStatus={liveStatus}
        onSelectToken={handleSelectToken}
        onSelectSample={(id) => void loadSamplePreset(id)}
        onUploadFile={(file) => void handleLoadLocalFile(file)}
        onExportJson={handleExportJson}
        onOpenLiveDecode={() => setLiveModalOpen(true)}
        onStopLiveDecode={closeActiveSocket}
        onToggleFollowLatest={handleToggleFollowLatest}
      />

      {/* Error Toast */}
      {errorMsg && (
        <div className="absolute top-16 left-1/2 z-40 flex max-w-lg -translate-x-1/2 items-center gap-2 rounded-lg border border-rose-500/60 bg-rose-950/92 px-3.5 py-2 text-xs text-rose-100 shadow-2xl backdrop-blur-md">
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <span className="flex-1">{errorMsg}</span>
          <button
            type="button"
            onClick={() => setErrorMsg(null)}
            className="rounded p-0.5 text-rose-300 hover:bg-rose-900/70"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Main 3D Viewport + Floating Left/Right Instrument Panels */}
      <main className="relative min-h-0 flex-1 overflow-hidden">
        <ResidualSceneCanvas
          trace={trace}
          activeTokenIndex={activeTokenIndex}
          projectionMode={projectionMode}
          steps={timelineSteps}
          activeStepIndex={clampedStepIndex}
          hoveredStepIndex={hoveredStepIndex}
          progressiveMode={progressiveMode}
          visibility={visibility}
          resetCounter={cameraResetCounter}
          onResetCamera={handleResetCamera}
          onSelectStep={(idx) => {
            setIsPlaying(false);
            setActiveStepIndex(idx);
          }}
          onHoverStep={setHoveredStepIndex}
          onSelectToken={handleSelectToken}
        />

        <LeftControlPanel
          trace={trace}
          projectionMode={projectionMode}
          projectionMetadata={activeProjView.metadata}
          visibility={visibility}
          collapsed={leftCollapsed}
          onToggleCollapse={() => setLeftCollapsed((c) => !c)}
          onChangeProjection={(mode) => {
            setProjectionMode(mode);
            setHoveredStepIndex(null);
          }}
          onToggleVisibility={handleToggleVisibility}
        />

        <RightInspectorPanel
          trace={trace}
          token={activeToken}
          activeStep={activeStep}
          collapsed={rightCollapsed}
          onToggleCollapse={() => setRightCollapsed((c) => !c)}
          onSelectLayer={handleSelectLayer}
        />
      </main>

      {/* Bottom Dual-Layer Playback Timeline */}
      <BottomTimelineBar
        trace={trace}
        steps={timelineSteps}
        activeStepIndex={clampedStepIndex}
        isPlaying={isPlaying}
        speed={speed}
        progressiveMode={progressiveMode}
        onChangeStep={(idx) => {
          setIsPlaying(false);
          setActiveStepIndex(idx);
        }}
        onStepDelta={handleStepDelta}
        onTogglePlay={handleTogglePlay}
        onChangeSpeed={setSpeed}
        onToggleProgressive={() => setProgressiveMode((p) => !p)}
      />

      {/* Full-Window Drag-and-Drop Overlay */}
      {isDraggingFile && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 backdrop-blur-sm">
          <div className="flex flex-col items-center gap-3 rounded-2xl border-2 border-dashed border-cyan-400/75 bg-[#0b101d]/95 px-10 py-8 shadow-[0_0_40px_rgba(56,189,248,0.25)]">
            <FileJson className="h-10 w-10 text-cyan-400" />
            <div className="text-base font-medium text-cyan-100">
              释放文件以加载 TokenOrbit Trace JSON
            </div>
            <div className="font-mono text-xs text-slate-400">
              支持 Schema v1.0.0（Qwen4 Hybrid MoE+PLE 及标准 Dense 模型）
            </div>
          </div>
        </div>
      )}

      {/* Live Decode Modal */}
      <LiveDecodeModal
        open={liveModalOpen}
        isStreaming={liveStatus.active}
        onClose={() => setLiveModalOpen(false)}
        onStartLiveDecode={handleStartLiveDecode}
      />
    </div>
  );
}
