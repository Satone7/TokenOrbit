import {
  FastForward,
  Pause,
  Play,
  SkipBack,
  SkipForward,
} from "lucide-react";
import type { TraceDocument } from "@shared/schema";
import {
  PLAYBACK_SPEEDS,
  VECTOR_COLORS,
  type PlaybackSpeed,
} from "../constants/colors";
import type { TimelineStep } from "../types/visualizer";

export interface BottomTimelineBarProps {
  trace: TraceDocument;
  steps: TimelineStep[];
  activeStepIndex: number;
  isPlaying: boolean;
  speed: PlaybackSpeed;
  progressiveMode: boolean;
  onChangeStep: (stepIndex: number) => void;
  onStepDelta: (delta: number) => void;
  onTogglePlay: () => void;
  onChangeSpeed: (speed: PlaybackSpeed) => void;
  onToggleProgressive: () => void;
}

export function BottomTimelineBar({
  trace,
  steps,
  activeStepIndex,
  isPlaying,
  speed,
  progressiveMode,
  onChangeStep,
  onStepDelta,
  onTogglePlay,
  onChangeSpeed,
  onToggleProgressive,
}: BottomTimelineBarProps) {
  const maxIndex = Math.max(steps.length - 1, 1);
  const activeStep = steps[activeStepIndex] ?? steps[0];

  // Build QSA & PLE rhythm markers aligned precisely to substep indices
  const qsaMarkers = steps.filter((s) => s.stage === "attn" && s.isQsa);
  const pleMarkers = steps.filter((s) => s.stage === "ple");

  // Clean tick labels along the bottom ruler (h0, every 4th/8th layer, and final layer)
  const labelSteps = steps.filter((s) => {
    if (s.stage === "h0") return true;
    if (s.stage !== "attn") return false;
    const totalLayers = trace.model.num_layers;
    if (s.layerIdx === totalLayers - 1) return true;
    if (totalLayers <= 12) return s.layerIdx % 2 === 0;
    return s.layerIdx === 0 || (s.layerIdx + 1) % 8 === 0;
  });

  const progressPct = (activeStepIndex / maxIndex) * 100;

  return (
    <footer className="relative z-20 shrink-0 border-t border-slate-800/80 bg-[#0b101d]/94 px-4 py-2.5 backdrop-blur-md">
      <div className="flex flex-wrap items-center gap-3">
        {/* Transport Buttons */}
        <div className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => onStepDelta(-1)}
            disabled={activeStepIndex <= 0}
            title="上一步 (←)"
            className="flex h-8 w-8 items-center justify-center rounded-md border border-slate-700/70 bg-slate-900/90 text-slate-200 transition hover:border-cyan-400/60 hover:text-cyan-200 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <SkipBack className="h-3.5 w-3.5" />
          </button>

          <button
            type="button"
            onClick={onTogglePlay}
            title={isPlaying ? "暂停 (Space)" : "播放 (Space)"}
            className="flex h-8 w-9 items-center justify-center rounded-md border border-cyan-400/60 bg-cyan-500/20 text-cyan-200 shadow-[0_0_12px_rgba(56,189,248,0.2)] transition hover:bg-cyan-500/30"
          >
            {isPlaying ? (
              <Pause className="h-4 w-4" />
            ) : (
              <Play className="h-4 w-4 translate-x-[0.5px]" />
            )}
          </button>

          <button
            type="button"
            onClick={() => onStepDelta(1)}
            disabled={activeStepIndex >= maxIndex}
            title="下一步 (→)"
            className="flex h-8 w-8 items-center justify-center rounded-md border border-slate-700/70 bg-slate-900/90 text-slate-200 transition hover:border-cyan-400/60 hover:text-cyan-200 disabled:cursor-not-allowed disabled:opacity-40"
          >
            <SkipForward className="h-3.5 w-3.5" />
          </button>
        </div>

        {/* Speed Selector */}
        <div className="flex items-center gap-0.5 rounded-md border border-slate-800 bg-slate-950/80 p-0.5 font-mono text-[10px]">
          <FastForward className="mx-1 h-3 w-3 text-slate-500" />
          {PLAYBACK_SPEEDS.map((spd) => (
            <button
              key={spd}
              type="button"
              onClick={() => onChangeSpeed(spd)}
              className={`rounded px-1.5 py-1 transition ${
                speed === spd
                  ? "bg-cyan-500/25 text-cyan-200"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              {spd}x
            </button>
          ))}
        </div>

        {/* Progressive vs Full Trajectory Switch */}
        <button
          type="button"
          onClick={onToggleProgressive}
          className={`flex h-8 items-center gap-1.5 rounded-md border px-2.5 font-mono text-[11px] transition ${
            progressiveMode
              ? "border-cyan-500/45 bg-cyan-500/12 text-cyan-200"
              : "border-slate-700/75 bg-slate-900/85 text-slate-300 hover:border-slate-600"
          }`}
          title="切换「渐进生长（含淡色未来预览）」与「全程完整轨迹」"
        >
          <span
            className={`h-2 w-2 rounded-full ${
              progressiveMode ? "bg-cyan-400" : "bg-emerald-400"
            }`}
          />
          <span>{progressiveMode ? "Progressive" : "Full Path"}</span>
        </button>

        {/* Active Substep Readout Pill */}
        <div className="flex min-w-[148px] items-center justify-between gap-2 rounded-md border border-slate-800 bg-slate-950/75 px-2.5 py-1 font-mono text-[11px]">
          <span className="font-medium text-cyan-300">
            {activeStep?.label ?? "h₀"}
          </span>
          <span className="text-[10px] text-slate-500 tabular-nums">
            {activeStepIndex}/{maxIndex}
          </span>
        </div>

        {/* Dual-Layer Scrubber Track + QSA / PLE Rhythm Ruler */}
        <div className="flex min-w-[240px] flex-1 flex-col gap-1">
          <div className="relative flex h-5 items-center">
            {/* Progress Glow Underlay */}
            <div className="pointer-events-none absolute right-0 left-0 h-1.5 overflow-hidden rounded-full bg-slate-800/80">
              <div
                className="h-full bg-gradient-to-r from-sky-500/75 via-cyan-400/85 to-emerald-400/85"
                style={{ width: `${progressPct}%` }}
              />
            </div>

            {/* QSA Amber Tick Overlays directly on track */}
            <div className="pointer-events-none absolute inset-x-[7px] top-0 bottom-0">
              {qsaMarkers.map((m) => {
                const left = `${(m.index / maxIndex) * 100}%`;
                return (
                  <span
                    key={`qsa-t-${m.index}`}
                    style={{
                      left,
                      backgroundColor: VECTOR_COLORS.qsa,
                    }}
                    className="absolute top-0.5 h-4 w-[2px] -translate-x-1/2 rounded-full opacity-80"
                  />
                );
              })}
              {pleMarkers.map((m) => {
                const left = `${(m.index / maxIndex) * 100}%`;
                return (
                  <span
                    key={`ple-t-${m.index}`}
                    style={{
                      left,
                      backgroundColor: VECTOR_COLORS.ple,
                    }}
                    className="absolute top-0 h-5 w-[2.5px] -translate-x-1/2 rounded-full opacity-95 shadow-[0_0_6px_rgba(168,85,247,0.8)]"
                  />
                );
              })}
            </div>

            <input
              type="range"
              aria-label="Residual decode timeline"
              min={0}
              max={maxIndex}
              step={1}
              value={activeStepIndex}
              onChange={(e) => onChangeStep(Number(e.target.value))}
              className="oscilloscope-slider relative z-10 w-full"
            />
          </div>

          {/* Architectural Rhythm Ruler + Labels */}
          <div className="relative h-4 font-mono text-[9px] text-slate-500">
            <div className="absolute inset-x-[7px] top-0 bottom-0">
              {labelSteps.map((s) => {
                const left = `${(s.index / maxIndex) * 100}%`;
                return (
                  <button
                    key={`lbl-${s.index}`}
                    type="button"
                    onClick={() => onChangeStep(s.index)}
                    style={{ left }}
                    className="absolute top-0 -translate-x-1/2 whitespace-nowrap transition hover:text-cyan-300"
                  >
                    {s.stage === "h0" ? "h₀" : `L${s.layerIdx}`}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* Ruler Key Legend */}
        <div className="hidden items-center gap-2.5 font-mono text-[9px] text-slate-400 xl:flex">
          {qsaMarkers.length > 0 && (
            <span className="flex items-center gap-1">
              <span
                className="inline-block h-2.5 w-1 rounded-full"
                style={{ backgroundColor: VECTOR_COLORS.qsa }}
              />
              QSA (3:1)
            </span>
          )}
          {pleMarkers.length > 0 && (
            <span className="flex items-center gap-1">
              <span
                className="inline-block h-2.5 w-1 rounded-full"
                style={{ backgroundColor: VECTOR_COLORS.ple }}
              />
              PLE
            </span>
          )}
        </div>
      </div>
    </footer>
  );
}
