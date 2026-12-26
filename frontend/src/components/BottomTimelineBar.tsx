import { useI18n } from "../i18n";
import { Pause, Play, SkipBack, SkipForward } from "lucide-react";
import type { TraceDocument } from "@shared/schema";
import { PLAYBACK_SPEEDS, VECTOR_COLORS, type PlaybackSpeed } from "../constants/colors";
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

  const { t } = useI18n();
  const depth = trace.model.num_layers;
  const stride = Math.max(1, Math.ceil(depth / 7));
  const ticks = steps.filter(
    (s) =>
      s.stage === "h0" ||
      (s.stage === "attn" &&
        (s.layerIdx === depth - 1 ||
          ((s.layerIdx + 1) % stride === 0 && depth - s.layerIdx - 1 >= stride / 2)))
  );
  const playLabel = isPlaying ? t.pause : t.play;
  const status = isPlaying ? t.playing : activeStepIndex === maxIndex ? t.end : t.paused;
  const percent = (idx: number) => `${(100 * idx) / maxIndex}%`;

  return (
    <footer className="timeline">
      <div className="flex items-center gap-1">
        <button
          className="transport"
          onClick={() => onStepDelta(-1)}
          disabled={activeStepIndex === 0}
          title={`${t.previous} (←)`}
        >
          <SkipBack size={16} />
        </button>
        <button
          className="transport play"
          onClick={onTogglePlay}
          aria-label={playLabel}
          title={`${playLabel} (${t.space})`}
        >
          {isPlaying ? <Pause size={16} /> : <Play size={16} fill="currentColor" />}
        </button>
        <button
          className="transport"
          onClick={() => onStepDelta(1)}
          disabled={activeStepIndex === maxIndex}
          title={`${t.next} (→)`}
        >
          <SkipForward size={16} />
        </button>
      </div>
      <div className="timeline-readout">
        <strong>{t.stepLabel(activeStep)}</strong>
        <span>
          {status} · {activeStepIndex} / {maxIndex}
        </span>
      </div>
      <div className="relative flex-1 h-[45px] min-w-0">
        <div className="absolute inset-x-[7px] top-0 h-6">
          <div className="absolute inset-x-0 top-2.5 h-1 bg-slate-700 rounded-full">
            <div
              className="h-full bg-gradient-to-r from-sky-500 to-cyan-300 rounded-full"
              style={{ width: percent(activeStepIndex) }}
            />
          </div>
          {steps.map((s) => {
            const highlightedAttention =
              s.stage === "attn" &&
              (s.isQsa ||
                (s.attnType === "standard" && trace.model.attention_pattern.includes("deltanet")));
            const major = s.stage === "ple" || highlightedAttention;
            const color =
              s.stage === "ple"
                ? VECTOR_COLORS.ple
                : highlightedAttention
                  ? VECTOR_COLORS.qsa
                  : "#597084";
            return (
              <span
                key={s.index}
                className="absolute w-[2px] rounded -translate-x-1/2"
                style={{
                  left: percent(s.index),
                  background: color,
                  top: major ? 4 : 17,
                  height: major ? 16 : 3,
                }}
              />
            );
          })}
          {ticks.map((s) => (
            <button
              key={s.index}
              className="ruler-label"
              onClick={() => onChangeStep(s.index)}
              title={t.stepLabel(s)}
              style={{ left: percent(s.index) }}
            >
              {s.stage === "h0" ? "h₀" : `L${s.layerIdx}`}
            </button>
          ))}
        </div>
        <input
          className="oscilloscope-slider absolute inset-x-0 top-0 h-6 w-full"
          type="range"
          aria-label={t.timeline}
          aria-valuetext={t.stepLabel(activeStep)}
          min={0}
          max={maxIndex}
          step={1}
          value={activeStepIndex}
          onChange={(e) => onChangeStep(Number(e.target.value))}
        />
      </div>
      <div className="segmented" role="group" aria-label={t.speed}>
        {PLAYBACK_SPEEDS.map((spd) => (
          <button key={spd} aria-pressed={speed === spd} onClick={() => onChangeSpeed(spd)}>
            {spd}×
          </button>
        ))}
      </div>
      <button
        className="tool path-mode"
        onClick={onToggleProgressive}
        aria-pressed={progressiveMode}
        title={t.pathHint}
      >
        <span className="dot" style={{ color: progressiveMode ? "#38bdf8" : "#34d399" }} />
        {progressiveMode ? t.progressive : t.full}
      </button>
    </footer>
  );
}
