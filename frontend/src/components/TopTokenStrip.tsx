import type { UniverseState } from "../universe/useUniverse";
import { ModeSwitch } from "../universe/Controls";
import { LanguageSwitch, useI18n } from "../i18n";
import { ChevronDown, CircleHelp, Download, Radio, Square, Upload } from "lucide-react";
import { useEffect, useRef, type ChangeEvent } from "react";
import type { TraceDocument } from "@shared/schema";
import { SAMPLE_PRESETS } from "../constants/colors";
import type { LiveStreamStatus } from "../types/liveApi";
import { formatPct, formatTokenDisplay } from "../utils/traceTimeline";

export interface TopTokenStripProps {
  trace: TraceDocument;
  universe: UniverseState;
  activeTokenIndex: number;
  selectedSampleId: string;
  customFileName: string | null;
  liveStatus: LiveStreamStatus;
  onSelectToken: (index: number) => void;
  onSelectSample: (sampleId: string) => void;
  onUploadFile: (files: File[]) => void;
  onExportJson: () => void;
  onOpenLiveDecode: () => void;
  onStopLiveDecode: () => void;
  onToggleFollowLatest: () => void;
}

export function TopTokenStrip({
  trace,
  universe,
  activeTokenIndex,
  selectedSampleId,
  customFileName,
  liveStatus,
  onSelectToken,
  onSelectSample,
  onUploadFile,
  onExportJson,
  onOpenLiveDecode,
  onStopLiveDecode,
  onToggleFollowLatest,
}: TopTokenStripProps) {
  const { t } = useI18n();
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const activeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    activeBtnRef.current?.scrollIntoView({
      behavior: "smooth",
      inline: "nearest",
      block: "nearest",
    });
  }, [activeTokenIndex, trace.tokens.length]);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(Array.from(e.target.files ?? []));
      e.target.value = "";
    }
  };

  const { model, tokens } = trace;
  const architecture = [
    t.layers(model.num_layers),
    model.attention_pattern.includes("deltanet") ? t.hybrid : t.dense,
    model.is_moe && "MoE",
    model.has_ple && "PLE",
  ]
    .filter(Boolean)
    .join(" · ");
  const source = customFileName?.replace(/\(Mock\)$/, `(${t.mock})`);
  const active = tokens[activeTokenIndex];
  const stepTitle = (tok: typeof active) =>
    `${t.step} ${tok.step_index + 1} · ${formatTokenDisplay(tok.input_token.token)} → ${formatTokenDisplay(tok.output_token.token)}` +
    (tok.output_prob > 0 ? ` · ${formatPct(tok.output_prob)}` : "");

  return (
    <header className="top-strip">
      <div className="flex items-center gap-3 px-4 h-[54px]">
        <div className="flex items-center gap-2 mr-2">
          <img src="/orbit.svg" width={32} height={32} alt="" />
          <strong className="text-[17px] tracking-tight">TokenOrbit</strong>
        </div>
        {liveStatus.active ? (
          <div className="flex items-center gap-2 text-xs text-emerald-300" role="status">
            <Radio size={15} />{" "}
            {liveStatus.connecting
              ? t.connecting
              : `${t.live} · ${liveStatus.receivedCount} / ${liveStatus.targetCount}`}
            <button
              className="tool"
              aria-pressed={liveStatus.followLatest}
              onClick={onToggleFollowLatest}
              title={t.followHint}
            >
              {t.follow}
            </button>
            <button className="tool text-rose-300" onClick={onStopLiveDecode}>
              <Square size={12} fill="currentColor" />
              {t.stop}
            </button>
          </div>
        ) : (
          <div className="relative">
            <select
              aria-label={t.sample}
              value={customFileName ? "__custom__" : selectedSampleId}
              onChange={(e) => onSelectSample(e.target.value)}
              title={source ?? t.sample}
              className="model-select"
            >
              {SAMPLE_PRESETS.map((s) => (
                <option value={s.id} key={s.id}>
                  {s.model} ({t[s.kind]})
                </option>
              ))}
              {customFileName && (
                <option disabled value="__custom__">
                  {source}
                </option>
              )}
            </select>
            <ChevronDown
              size={14}
              className="absolute right-2 top-2.5 pointer-events-none text-slate-400"
            />
          </div>
        )}
        <ModeSwitch u={universe} />
        <span
          className="model-meta"
          title={`${t.hiddenSize} · ${model.hidden_size} / v${trace.schema_version}`}
        >
          {architecture}
        </span>
        <div className="ml-auto flex items-center gap-2">
          <button
            className="guide-toggle"
            popoverTarget="reading-guide"
            title={t.help}
            aria-label={t.help}
          >
            <CircleHelp size={16} />
          </button>
          <div popover="auto" id="reading-guide">
            <h2>{t.help}</h2>
            <ol>
              {t.guide.map((line, i) => (
                <li key={i}>{line}</li>
              ))}
            </ol>
          </div>
          <LanguageSwitch />
          <input
            ref={fileInputRef}
            type="file"
            multiple
            accept=".json,.bin,application/json"
            hidden
            onChange={handleFileChange}
          />
          <button
            className="tool"
            onClick={() => fileInputRef.current?.click()}
            title={t.loadHint}
            aria-label={t.load}
          >
            <Upload size={14} />
            <span className="hidden lg:inline">{t.load}</span>
          </button>
          <button
            className="tool"
            onClick={onExportJson}
            title={t.exportHint}
            aria-label={t.export}
          >
            <Download size={14} />
            <span className="hidden lg:inline">{t.export}</span>
          </button>
          <button
            className="tool primary"
            onClick={onOpenLiveDecode}
            title={t.liveHint}
            disabled={liveStatus.active}
          >
            <Radio size={15} />
            {t.live}
          </button>
        </div>
      </div>
      <div className="tokens-row">
        <div className="instrument-scroll flex min-w-0 items-center flex-1 gap-2 overflow-x-auto">
          <span className="eyebrow">{t.prompt}</span>
          <div className="flex shrink-0">
            {!trace.prompt_tokens.length && (
              <span className="prompt-token">{trace.prompt || "—"}</span>
            )}
            {trace.prompt_tokens.map((tok, i) => (
              <span
                key={i}
                title={`${t.prompt} #${i} · ID ${tok.token_id}`}
                className="prompt-token"
              >
                {formatTokenDisplay(tok.token)}
              </span>
            ))}
          </div>
          <span className="text-slate-500">→</span>
          <span className="eyebrow text-cyan-300">{t.decode}</span>
          <div className="flex gap-1 shrink-0">
            {tokens.map((tok, i) => (
              <button
                key={i}
                ref={i === activeTokenIndex ? activeBtnRef : undefined}
                onClick={() => onSelectToken(i)}
                title={stepTitle(tok)}
                aria-pressed={i === activeTokenIndex}
                className="generated-token"
              >
                {formatTokenDisplay(tok.output_token.token)}
                <span style={{ width: formatPct(tok.output_prob) }} />
              </button>
            ))}
          </div>
        </div>
        <span className="shrink-0 text-xs text-slate-300 tabular-nums" title={stepTitle(active)}>
          {t.token} {activeTokenIndex + 1} / {tokens.length}
        </span>
      </div>
    </header>
  );
}
