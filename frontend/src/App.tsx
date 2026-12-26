import { useHub, matches } from "./hub/useHub";
import { ModelHub } from "./hub/ModelHub";
import { useUniverse } from "./universe/useUniverse";
import type { Source } from "./universe/pack";
import { LanguageSwitch, useI18n } from "./i18n";
import type { ErrorKey } from "./i18n/messages";
import { AlertTriangle, FileJson, X } from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import { TRACE_SCHEMA_VERSION, type ProjectionMode, type TraceDocument } from "@shared/schema";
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
import { DEFAULT_VISIBILITY, type LayerVisibilityState } from "./types/visualizer";
import {
  buildTimelineSteps,
  getStepIndexForLayer,
  tokenError,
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

interface Problem {
  key: ErrorKey;
  detail?: string;
  index?: number;
}

export function App() {
  const { t } = useI18n();
  const hub = useHub();
  const requestId = useRef(0);
  const [trace, setTrace] = useState<TraceDocument | null>(null);
  const [source, setSource] = useState<Source>({ kind: "sample", prefix: "" });
  const [loading, setLoading] = useState(true);
  const [error, setErrorMsg] = useState<Problem | null>(null);
  const errorMsg = error
    ? [
        t.errors[error.key],
        error.index !== undefined ? `${t.token} #${error.index + 1}` : "",
        error.key === "decode" ? null : error.detail,
      ]
        .filter(Boolean)
        .join(" · ")
    : null;
  const [selectedSampleId, setSelectedSampleId] = useState<string>(SAMPLE_PRESETS[0].id);
  const [customFileName, setCustomFileName] = useState<string | null>(null);

  const [activeTokenIndex, setActiveTokenIndex] = useState(0);
  const [projectionMode, setProjectionMode] = useState<ProjectionMode>("semantic_target");
  const [activeStepIndex, setActiveStepIndex] = useState(0);
  const [hoveredStepIndex, setHoveredStepIndex] = useState<number | null>(null);

  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState<PlaybackSpeed>(1);
  const [progressiveMode, setProgressiveMode] = useState(false);
  const [visibility, setVisibility] = useState<LayerVisibilityState>(DEFAULT_VISIBILITY);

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
  const [liveStatus, setLiveStatus] = useState<LiveStreamStatus>(INITIAL_LIVE_STATUS);

  const closeActiveSocket = useCallback(() => {
    if (wsRef.current) {
      const sock = wsRef.current;
      wsRef.current = null;
      sock.onopen = null;
      sock.onmessage = null;
      sock.onerror = null;
      sock.onclose = null;
      if (sock.readyState === WebSocket.OPEN || sock.readyState === WebSocket.CONNECTING) {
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

  const applyTraceDocument = useCallback((doc: TraceDocument, customName: string | null) => {
    setTrace(doc);
    setCameraResetCounter((c) => c + 1);
    setCustomFileName(customName);
    setErrorMsg(null);
    setIsPlaying(false);
    setHoveredStepIndex(null);
    const initialProj = doc.available_projections.includes(doc.default_projection)
      ? doc.default_projection
      : (doc.available_projections[0] ?? "semantic_target");
    setProjectionMode(initialProj);
    setActiveTokenIndex(0);
    const initialSteps = buildTimelineSteps(doc.tokens[0], initialProj);
    setActiveStepIndex(Math.max(0, initialSteps.length - 1));
  }, []);

  // Load sample preset by ID
  const loadSamplePreset = useCallback(
    async (sampleId: string, adjacent = false) => {
      const privateId = sampleId.startsWith("private:") ? sampleId.slice(8) : null;
      closeActiveSocket();
      const preset = SAMPLE_PRESETS.find((s) => s.id === sampleId) ?? SAMPLE_PRESETS[0];
      setLoading(true);
      setErrorMsg(null);
      const request = ++requestId.current;
      try {
        const res = await fetch(
          privateId ? "/api/v1/local-traces/" + encodeURIComponent(privateId) : preset.url
        );
        if (!res.ok) throw new Error();
        const checked = validateTraceDocument(await res.json());
        if (request !== requestId.current) return;
        if (!checked.ok) {
          setErrorMsg({ key: checked.error, index: checked.index });
          return;
        }
        setSelectedSampleId(privateId ? sampleId : preset.id);
        setSource(
          privateId
            ? adjacent
              ? { kind: "library", adapter: "local", model: privateId }
              : { kind: "local", files: [] }
            : {
                kind: "sample",
                model: preset.kind === "real" ? checked.doc.model.name : undefined,
                prefix: preset.url.replace(/\.json$/, ""),
              }
        );
        applyTraceDocument(checked.doc, null);
      } catch {
        if (request === requestId.current) setErrorMsg({ key: "sample" });
      } finally {
        if (request === requestId.current) setLoading(false);
      }
    },
    [applyTraceDocument, closeActiveSocket]
  );

  useEffect(() => {
    void loadSamplePreset(SAMPLE_PRESETS[0].id);
  }, [loadSamplePreset]);

  // Handle uploaded or dragged Trace JSON file
  const handleLoadLocalFile = useCallback(
    async (files: File[]) => {
      const file =
        files.find(
          (f) =>
            f.name.endsWith(".json") &&
            f.name !== "universe.json" &&
            !f.name.endsWith(".universe.json")
        ) ?? files[0];
      if (!file) return;
      closeActiveSocket();
      const request = ++requestId.current;
      setLoading(false);
      try {
        const text = await file.text();
        if (request !== requestId.current) return;
        const checked = validateTraceDocument(JSON.parse(text));
        if (!checked.ok) {
          setErrorMsg({ key: checked.error, detail: file.name, index: checked.index });
          return;
        }
        setSource({ kind: "local", files });
        applyTraceDocument(checked.doc, file.name);
      } catch (err) {
        if (request === requestId.current)
          setErrorMsg({ key: err instanceof SyntaxError ? "json" : "read", detail: file.name });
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

      requestId.current++;
      setLoading(false);
      followLatestRef.current = params.followLatest;
      liveDraftRef.current = null;

      const { wsTraceUrl, restBase } = resolveBackendUrls(params.backendUrl);
      setLiveStatus({
        active: true,
        connecting: true,
        receivedCount: 0,
        targetCount: params.max_new_tokens,
        modelName: params.adapter === "hf" ? params.model_id : params.adapter,
        followLatest: params.followLatest,
      });

      let ws: WebSocket;
      try {
        ws = new WebSocket(wsTraceUrl);
      } catch {
        setLiveStatus(INITIAL_LIVE_STATUS);
        setErrorMsg({ key: "connect", detail: wsTraceUrl });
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

      const failStream = (key: ErrorKey, detail?: string) => {
        setErrorMsg({ key, detail });
        closeActiveSocket();
      };

      ws.onmessage = (event: MessageEvent<string>) => {
        let msg: WsTraceMessage;
        try {
          msg = JSON.parse(event.data) as WsTraceMessage;
        } catch {
          return failStream("protocol");
        }
        if (!msg || !msg.type) return failStream("protocol");

        if (msg.type === "init") {
          if (!msg.model || typeof msg.model.name !== "string" || !Array.isArray(msg.prompt_tokens))
            return failStream("protocol");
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
            available_projections: ["semantic_target", "global_pca", "layer_pca"],
            global_projections: {},
            tokens: [],
          };
          setLiveStatus((prev) => ({
            ...prev,
            connecting: false,
            modelName: msg.model.name,
          }));
        } else if (msg.type === "token") {
          const draft = liveDraftRef.current;
          if (
            !draft ||
            tokenError(
              msg.token,
              draft.tokens.length,
              draft.model?.num_layers,
              draft.available_projections
            )
          )
            return failStream("protocol");
          const nextTokens = [...draft.tokens, msg.token];
          const updated: TraceDocument = {
            ...draft,
            generated_text: nextTokens.map((t) => t.output_token.token).join(""),
            global_projections: {
              global_pca: msg.token.projections.global_pca.metadata,
            },
            tokens: nextTokens,
          };
          const checked = draft.tokens.length ? null : validateTraceDocument(updated);
          if (checked && !checked.ok) return failStream(checked.error);
          if (!draft.tokens.length) {
            setSource({
              kind: "live",
              base: restBase,
              adapter: params.adapter,
              model: params.model_id,
            });
            setProjectionMode(params.default_projection);
            setCameraResetCounter((c) => c + 1);
          }
          liveDraftRef.current = updated;
          setTrace(updated);
          setCustomFileName(updated.model.name);
          setLiveStatus((prev) => ({
            ...prev,
            connecting: false,
            receivedCount: nextTokens.length,
          }));

          const newTokenIdx = nextTokens.length - 1;
          if (followLatestRef.current || newTokenIdx === 0) {
            setHoveredStepIndex(null);
            setActiveTokenIndex(newTokenIdx);
            const stepsForTok = buildTimelineSteps(msg.token, params.default_projection);
            setActiveStepIndex(Math.max(0, stepsForTok.length - 1));
          }
        } else if (msg.type === "complete") {
          // Swap in final authoritative TraceDocument (unified fixed global_pca)
          // while preserving the user's current projectionMode, visibility, camera & token index
          const checked = validateTraceDocument(msg.trace);
          if (!checked.ok) return failStream(checked.error);
          if (!liveDraftRef.current?.tokens.length) {
            applyTraceDocument(checked.doc, checked.doc.model.name);
          } else {
            setTrace(checked.doc);
            setProjectionMode((mode) =>
              checked.doc.available_projections.includes(mode)
                ? mode
                : checked.doc.default_projection
            );
            setActiveTokenIndex((i) => Math.min(i, checked.doc.tokens.length - 1));
          }
          closeActiveSocket();
        } else if (msg.type === "error") {
          failStream("decode", String(msg.message));
        } else {
          failStream("protocol");
        }
      };
      ws.onerror = () => failStream("connect", wsTraceUrl);
      ws.onclose = (ev: CloseEvent) => {
        if (wsRef.current === ws) failStream("disconnected", `WebSocket ${ev.code}`);
      };
    },
    [applyTraceDocument, closeActiveSocket]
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

  const canMatch =
    source.kind === "local"
      ? !source.files.some((f) => f.name.endsWith(".bin"))
      : source.kind === "sample" && !!source.model;
  const localSlug =
    selectedSampleId.startsWith("private:") && !customFileName
      ? hub.traces.find((item) => "private:" + item.id === selectedSampleId)?.catalog_slug
      : undefined;
  const matched =
    trace && canMatch && hub.online && activeToken?.universe_projections?.output
      ? hub.models.find(
          (m) =>
            (m.universe_installed || m.head_output_installed) &&
            (localSlug ? m.slug === localSlug : matches(m, trace.model.name))
        )?.slug
      : undefined;
  const skySource = useMemo<Source>(
    () => (matched ? { kind: "library", adapter: "catalog", model: matched } : source),
    [matched, source]
  );
  const universe = useUniverse(activeToken, skySource);
  const { leaveBrowse } = universe;
  useEffect(() => leaveBrowse(), [trace, leaveBrowse]);
  const timelineSteps = useMemo(() => {
    if (!activeToken) return [];
    return buildTimelineSteps(activeToken, projectionMode, universe.view ?? undefined);
  }, [activeToken, projectionMode, universe.view]);

  const clampedStepIndex = Math.min(activeStepIndex, Math.max(timelineSteps.length - 1, 0));
  const activeStep = timelineSteps[clampedStepIndex] ?? null;

  const handleSelectToken = useCallback(
    (nextIndex: number) => {
      if (!trace || trace.tokens.length === 0) return;
      const bounded = Math.max(0, Math.min(trace.tokens.length - 1, nextIndex));
      setActiveTokenIndex(bounded);
      setIsPlaying(false);
      setHoveredStepIndex(null);
      const nextSteps = buildTimelineSteps(trace.tokens[bounded], projectionMode);
      setActiveStepIndex((prev) => Math.min(prev, Math.max(0, nextSteps.length - 1)));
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
    if (!isPlaying) {
      setProgressiveMode(true);
      setActiveStepIndex((curr) => (curr >= timelineSteps.length - 1 ? 0 : curr));
    }
    setIsPlaying(!isPlaying);
  }, [isPlaying, timelineSteps.length]);

  const handleSelectLayer = useCallback(
    (layerIdx: number) => {
      setIsPlaying(false);
      setActiveStepIndex(getStepIndexForLayer(timelineSteps, layerIdx));
    },
    [timelineSteps]
  );

  const handleToggleVisibility = useCallback((key: keyof LayerVisibilityState) => {
    setVisibility((prev) => ({ ...prev, [key]: !prev[key] }));
  }, []);

  const handleResetCamera = useCallback(() => {
    setCameraResetCounter((c) => c + 1);
  }, []);

  // Playback timer
  useEffect(() => {
    if (!isPlaying || timelineSteps.length <= 1) return;
    if (activeStepIndex >= timelineSteps.length - 1) {
      setIsPlaying(false);
      return;
    }
    const timer = window.setTimeout(() => setActiveStepIndex((prev) => prev + 1), 280 / speed);
    return () => window.clearTimeout(timer);
  }, [isPlaying, activeStepIndex, speed, timelineSteps.length]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (
        e.defaultPrevented ||
        e.isComposing ||
        e.metaKey ||
        e.ctrlKey ||
        e.altKey ||
        hub.open ||
        liveModalOpen ||
        (universe.browseName && !["u", "/", "r"].includes(e.key.toLowerCase())) ||
        document.getElementById("reading-guide")?.getClientRects().length ||
        !activeStep
      )
        return;
      const target = e.target;
      if (
        target instanceof Element &&
        (target.closest(
          "input,textarea,select,[contenteditable]:not([contenteditable=false]),[role=textbox],[role=slider]"
        ) ||
          (e.code === "Space" && target.closest("button,summary,a[href]")))
      )
        return;
      if (e.repeat && (e.code === "Space" || e.key.toLowerCase() === "r")) return;

      if (e.key.toLowerCase() === "u") {
        e.preventDefault();
        if (!e.repeat) universe.toggle();
      } else if (e.key === "/") {
        e.preventDefault();
        universe.focusSearch();
      } else if (e.code === "Space") {
        e.preventDefault();
        handleTogglePlay();
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        handleStepDelta(1);
      } else if (e.key === "ArrowLeft") {
        e.preventDefault();
        handleStepDelta(-1);
      } else if (e.key === "[") {
        e.preventDefault();
        handleSelectToken(activeTokenIndex - 1);
      } else if (e.key === "]") {
        e.preventDefault();
        handleSelectToken(activeTokenIndex + 1);
      } else if (e.key.toLowerCase() === "r") {
        e.preventDefault();
        handleResetCamera();
      }
    };

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [
    activeTokenIndex,
    activeStep,
    hub.open,
    universe.browseName,
    universe.toggle,
    universe.focusSearch,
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
    void handleLoadLocalFile(Array.from(e.dataTransfer.files));
  };

  if (loading && !trace) {
    return (
      <div className="flex h-screen w-screen flex-col items-center justify-center gap-3 bg-[#060913] font-mono text-sm text-cyan-300">
        <div className="h-8 w-8 animate-spin rounded-full border-2 border-cyan-500/30 border-t-cyan-400" />
        <div>{t.loading}</div>
      </div>
    );
  }

  if (!trace || !activeToken || !activeStep) {
    return (
      <div className="flex h-screen w-screen flex-col items-center justify-center gap-4 bg-[#060913] p-6 text-center">
        <AlertTriangle className="h-8 w-8 text-rose-400" />
        <div className="font-mono text-sm text-rose-200">{errorMsg ?? t.errors.empty}</div>
        <button
          type="button"
          onClick={() => void loadSamplePreset(SAMPLE_PRESETS[0].id)}
          className="rounded-md border border-cyan-500/50 bg-cyan-500/15 px-4 py-2 font-mono text-xs text-cyan-200 hover:bg-cyan-500/25"
        >
          {t.retry}
        </button>
        <LanguageSwitch />
        <label className="tool cursor-pointer">
          {t.load}
          <input
            type="file"
            accept=".json,application/json"
            hidden
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) void handleLoadLocalFile([file]);
              e.target.value = "";
            }}
          />
        </label>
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
        hub={hub}
        universe={universe}
        trace={trace}
        activeTokenIndex={activeTokenIndex}
        selectedSampleId={selectedSampleId}
        customFileName={customFileName}
        liveStatus={liveStatus}
        onSelectToken={handleSelectToken}
        onSelectSample={(id) =>
          void loadSamplePreset(
            id,
            hub.traces.find((item) => "private:" + item.id === id)?.has_local_universe
          )
        }
        onUploadFile={(file) => void handleLoadLocalFile(file)}
        onExportJson={handleExportJson}
        onOpenLiveDecode={() => {
          setIsPlaying(false);
          setLiveModalOpen(true);
        }}
        onStopLiveDecode={closeActiveSocket}
        onToggleFollowLatest={handleToggleFollowLatest}
      />

      {/* Error Toast */}
      {errorMsg && (
        <div
          role="alert"
          className="absolute top-16 left-1/2 z-40 flex max-w-lg -translate-x-1/2 items-center gap-2 rounded-lg border border-rose-500/60 bg-rose-950/92 px-3.5 py-2 text-xs text-rose-100 shadow-2xl backdrop-blur-md"
        >
          <AlertTriangle className="h-4 w-4 shrink-0 text-rose-400" />
          <div className="flex-1 break-words max-h-44 overflow-y-auto">
            {errorMsg}
            {error?.key === "decode" && error.detail && (
              <details className="mt-1">
                <summary>{t.diagnostic}</summary>
                <pre className="whitespace-pre-wrap select-text">{error.detail}</pre>
              </details>
            )}
          </div>
          <button
            type="button"
            aria-label={t.close}
            onClick={() => setErrorMsg(null)}
            className="rounded p-0.5 text-rose-300 hover:bg-rose-900/70"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Main 3D Viewport + Floating Left/Right Instrument Panels */}
      <main className="workspace" data-left={!leftCollapsed} data-right={!rightCollapsed}>
        <ResidualSceneCanvas
          universe={universe}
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
          onOpenHub={() => hub.setOpen(true)}
          universe={universe}
          trace={trace}
          projectionMode={projectionMode}
          projectionMetadata={activeProjView.metadata}
          hasAnchors={activeProjView.anchors.length > 0}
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
          universe={universe}
          trace={trace}
          token={activeToken}
          activeStep={activeStep}
          collapsed={rightCollapsed}
          onToggleCollapse={() => setRightCollapsed((c) => !c)}
          onSelectLayer={handleSelectLayer}
        />
      </main>

      {/* Bottom Dual-Layer Playback Timeline */}
      {!universe.browseName && (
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
      )}
      <ModelHub
        hub={hub}
        onOpenSky={(m) => {
          setIsPlaying(false);
          universe.explore(m.slug, m.display_name);
          hub.setOpen(false);
        }}
      />

      {/* Full-Window Drag-and-Drop Overlay */}
      {isDraggingFile && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 backdrop-blur-sm">
          <div className="flex flex-col items-center gap-3 rounded-2xl border-2 border-dashed border-cyan-400/75 bg-[#0b101d]/95 px-10 py-8 shadow-[0_0_40px_rgba(56,189,248,0.25)]">
            <FileJson className="h-10 w-10 text-cyan-400" />
            <div className="text-base font-medium text-cyan-100">{t.drop}</div>
            <div className="font-mono text-xs text-slate-400">{t.supported}</div>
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
