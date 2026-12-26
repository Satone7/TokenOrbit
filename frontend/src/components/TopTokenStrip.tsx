import { Database, Orbit, Undo2 } from "lucide-react";
import type { Hub } from "../hub/useHub";
import { tokenWindow } from "../utils/tokenWindow";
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
  hub: Hub;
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
  hub,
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
      behavior: trace.tokens.length > 64 ? "instant" : "smooth",
      inline: "nearest",
      block: "nearest",
    });
  }, [activeTokenIndex, trace.tokens.length, universe.browseName]);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(Array.from(e.target.files ?? []));
      e.target.value = "";
    }
  };

  const { model, tokens } = trace;
  const { start, end } = tokenWindow(tokens.length, activeTokenIndex);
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
              value={
                universe.browseName ? "__stars__" : customFileName ? "__custom__" : selectedSampleId
              }
              onChange={(e) => onSelectSample(e.target.value)}
              title={universe.browseName ?? source ?? t.sample}
              className="model-select"
            >
              {SAMPLE_PRESETS.map((s) => (
                <option value={s.id} key={s.id}>
                  {s.model} ({t[s.kind]})
                </option>
              ))}
              {!!hub.traces.length && (
                <optgroup label={t.hub.local}>
                  {hub.traces.map((item) => (
                    <option key={item.id} value={"private:" + item.id}>
                      {item.title} · {item.token_count.toLocaleString("en-US")} {t.hub.vocab}
                    </option>
                  ))}
                </optgroup>
              )}
              {universe.browseName && (
                <option disabled value="__stars__">
                  {universe.browseName}
                </option>
              )}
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
          {!universe.browseName && architecture}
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
          <button
            className="tool hub-toggle"
            onClick={() => hub.setOpen(true)}
            aria-haspopup="dialog"
          >
            <Database size={15} />
            {t.hub.title}
            {hub.percent !== null && <small>{hub.percent}%</small>}
          </button>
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
            disabled={!!universe.browseName}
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
      {universe.browseName ? (
        <div className="tokens-row hub-browse">
          <Orbit size={16} />
          {universe.browseName}
          <button className="tool ml-auto" onClick={universe.toggle}>
            <Undo2 size={14} />
            {t.hub.back}
          </button>
        </div>
      ) : (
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
              {start > 0 && (
                <button
                  className="generated-token"
                  aria-label={t.hub.previous}
                  onClick={() => onSelectToken(start - 1)}
                >
                  …
                </button>
              )}
              {tokens.slice(start, end).map((tok, j) => {
                const i = j + start;
                return (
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
                );
              })}
              {end < tokens.length && (
                <button
                  className="generated-token"
                  aria-label={t.hub.next}
                  onClick={() => onSelectToken(end)}
                >
                  …
                </button>
              )}
            </div>
          </div>
          <span className="shrink-0 text-xs text-slate-300 tabular-nums" title={stepTitle(active)}>
            {t.token}{" "}
            {tokens.length > 64 ? (
              <input
                className="hub-jump"
                key={activeTokenIndex}
                type="number"
                min={1}
                max={tokens.length}
                defaultValue={activeTokenIndex + 1}
                aria-label={t.hub.jump}
                title={t.hub.jump}
                onFocus={(e) => e.currentTarget.select()}
                onKeyDown={(e) => {
                  if (e.key === "Enter") e.currentTarget.blur();
                }}
                onBlur={(e) => {
                  const n = e.currentTarget.valueAsNumber;
                  if (Number.isInteger(n) && n >= 1 && n <= tokens.length) onSelectToken(n - 1);
                  else e.currentTarget.value = String(activeTokenIndex + 1);
                }}
              />
            ) : (
              activeTokenIndex + 1
            )}{" "}
            / {tokens.length}
          </span>
        </div>
      )}
    </header>
  );
}
