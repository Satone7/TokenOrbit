import { Orbit, Radio, Upload } from "lucide-react";
import { useEffect, useRef, type ChangeEvent } from "react";
import type { TraceDocument } from "@shared/schema";
import { SAMPLE_PRESETS } from "../constants/colors";
import { formatPct, formatTokenDisplay } from "../utils/traceTimeline";

export interface TopTokenStripProps {
  trace: TraceDocument;
  activeTokenIndex: number;
  selectedSampleId: string;
  customFileName: string | null;
  onSelectToken: (index: number) => void;
  onSelectSample: (sampleId: string) => void;
  onUploadFile: (file: File) => void;
  onOpenLiveDecode: () => void;
}

export function TopTokenStrip({
  trace,
  activeTokenIndex,
  selectedSampleId,
  customFileName,
  onSelectToken,
  onSelectSample,
  onUploadFile,
  onOpenLiveDecode,
}: TopTokenStripProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const activeBtnRef = useRef<HTMLButtonElement | null>(null);

  useEffect(() => {
    activeBtnRef.current?.scrollIntoView({
      behavior: "smooth",
      inline: "nearest",
      block: "nearest",
    });
  }, [activeTokenIndex]);

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
      e.target.value = "";
    }
  };

  const hasHybrid =
    trace.model.attention_pattern.includes("deltanet") &&
    trace.model.attention_pattern.includes("qsa");

  return (
    <header className="relative z-30 flex h-14 shrink-0 items-center gap-3 border-b border-slate-800/80 bg-[#0b101d]/94 px-3.5 backdrop-blur-md">
      {/* Brand & Architecture Badge */}
      <div className="flex shrink-0 items-center gap-2.5 border-r border-slate-800/80 pr-2.5">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg border border-cyan-500/40 bg-cyan-500/10 text-cyan-300 shadow-[0_0_16px_rgba(56,189,248,0.18)]">
          <Orbit className="h-4 w-4" />
        </div>
        <div className="leading-tight">
          <div className="flex items-center gap-1.5">
            <span className="text-sm font-semibold tracking-tight text-slate-100">
              TokenOrbit
            </span>
            <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-1 py-0.2 font-mono text-[9px] text-cyan-300">
              v{trace.schema_version}
            </span>
          </div>
          <div className="font-mono text-[10px] text-slate-400">
            {trace.model.num_layers}L · d={trace.model.hidden_size} ·{" "}
            {hasHybrid ? "3:1 Hybrid" : "Dense"}
            {trace.model.is_moe ? " + MoE" : ""}
            {trace.model.has_ple ? " + PLE" : ""}
          </div>
        </div>
      </div>

      {/* Scrollable Prompt + Generated Token Strip */}
      <div className="instrument-scroll flex min-w-0 flex-1 items-center gap-1.5 overflow-x-auto py-1">
        {/* Prompt Context Capsules (compact muted pills) */}
        <span className="shrink-0 font-mono text-[9px] uppercase tracking-wider text-slate-500">
          Prompt
        </span>
        <div className="flex shrink-0 items-center gap-0.5">
          {trace.prompt_tokens.map((tok, idx) => (
            <span
              key={`p-${tok.token_id}-${idx}`}
              title={`Prompt token #${idx} (id=${tok.token_id})`}
              className="rounded border border-slate-800/80 bg-slate-900/55 px-1 py-0.5 font-mono text-[10px] text-slate-500"
            >
              {formatTokenDisplay(tok.token)}
            </span>
          ))}
        </div>

        <span className="mx-0.5 shrink-0 font-mono text-xs text-slate-600">→</span>

        <span className="shrink-0 font-mono text-[9px] uppercase tracking-wider text-cyan-400/80">
          Decode
        </span>

        {/* Generated Decode Token Capsules (clickable with output_prob micro bar) */}
        <div className="flex shrink-0 items-center gap-1">
          {trace.tokens.map((tok, idx) => {
            const isActive = idx === activeTokenIndex;
            const pct = Math.max(4, Math.min(100, tok.output_prob * 100));
            return (
              <button
                key={`g-${tok.step_index}-${tok.output_token.token_id}`}
                ref={isActive ? activeBtnRef : undefined}
                type="button"
                onClick={() => onSelectToken(idx)}
                title={`Step #${tok.step_index}: "${tok.input_token.token}" → "${tok.output_token.token}" (p=${formatPct(tok.output_prob, 1)})`}
                className={`group relative overflow-hidden rounded border px-2 pt-0.5 pb-1.5 font-mono text-[11px] transition ${
                  isActive
                    ? "border-cyan-400/80 bg-cyan-500/18 text-cyan-100 shadow-[0_0_12px_rgba(56,189,248,0.28)]"
                    : "border-slate-700/70 bg-slate-900/80 text-slate-200 hover:border-slate-500 hover:bg-slate-800/85"
                }`}
              >
                <span className="relative z-10 flex items-center gap-1">
                  <span className="text-[9px] text-slate-500">
                    {idx}
                  </span>
                  <span>{formatTokenDisplay(tok.output_token.token)}</span>
                </span>
                {/* Micro probability bar */}
                <span className="absolute right-0 bottom-0 left-0 h-[3px] bg-slate-800/90">
                  <span
                    className={`block h-full transition-all ${
                      isActive ? "bg-cyan-400" : "bg-emerald-400/75 group-hover:bg-cyan-400/80"
                    }`}
                    style={{ width: `${pct}%` }}
                  />
                </span>
              </button>
            );
          })}
        </div>

        <span className="ml-1 hidden shrink-0 font-mono text-[10px] text-slate-500 xl:inline">
          [ / ]
        </span>
      </div>

      {/* Right Controls: Sample Switcher + Local JSON + Live Decode */}
      <div className="flex shrink-0 items-center gap-2 border-l border-slate-800/80 pl-2.5">
        <select
          aria-label="选择样本 Trace"
          value={customFileName ? "__custom__" : selectedSampleId}
          onChange={(e) => {
            if (e.target.value !== "__custom__") {
              onSelectSample(e.target.value);
            }
          }}
          className="h-8 max-w-[205px] truncate rounded border border-slate-700/75 bg-slate-900/90 px-2 font-mono text-[11px] text-slate-200 outline-none transition hover:border-slate-500 focus:border-cyan-400"
        >
          {SAMPLE_PRESETS.map((sample) => (
            <option key={sample.id} value={sample.id}>
              {sample.label}
            </option>
          ))}
          {customFileName && (
            <option value="__custom__">Local: {customFileName}</option>
          )}
        </select>

        <input
          ref={fileInputRef}
          type="file"
          accept=".json,application/json"
          className="hidden"
          onChange={handleFileChange}
        />
        <button
          type="button"
          onClick={() => fileInputRef.current?.click()}
          title="加载本地 Trace JSON（也支持直接拖拽文件到窗口）"
          className="flex h-8 items-center gap-1.5 rounded border border-slate-700/75 bg-slate-900/90 px-2.5 text-xs text-slate-200 transition hover:border-cyan-400/60 hover:bg-slate-800 hover:text-cyan-200"
        >
          <Upload className="h-3.5 w-3.5 text-cyan-400" />
          <span className="hidden sm:inline">Load JSON</span>
        </button>

        <button
          type="button"
          onClick={onOpenLiveDecode}
          title="Live Decode（Phase 4 实时推理接入预留入口）"
          className="flex h-8 items-center gap-1.5 rounded border border-amber-500/35 bg-amber-500/10 px-2.5 text-xs text-amber-200 transition hover:border-amber-400/65 hover:bg-amber-500/20"
        >
          <Radio className="h-3.5 w-3.5 text-amber-400" />
          <span className="hidden md:inline">Live Decode</span>
        </button>
      </div>
    </header>
  );
}
