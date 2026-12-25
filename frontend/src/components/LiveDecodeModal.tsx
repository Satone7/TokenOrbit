import { Radio, Server, X } from "lucide-react";

export interface LiveDecodeModalProps {
  open: boolean;
  onClose: () => void;
}

export function LiveDecodeModal({ open, onClose }: LiveDecodeModalProps) {
  if (!open) return null;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-950/75 p-4 backdrop-blur-sm"
      onClick={onClose}
    >
      <div
        className="w-full max-w-md rounded-xl border border-slate-700/70 bg-[#0b101d] p-5 shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-800 pb-3">
          <div className="flex items-center gap-2">
            <span className="flex h-7 w-7 items-center justify-center rounded-lg border border-amber-500/40 bg-amber-500/15 text-amber-300">
              <Radio className="h-4 w-4" />
            </span>
            <div>
              <h2 className="text-sm font-semibold text-slate-100">
                Live Decode — 实时推理捕获入口
              </h2>
              <p className="font-mono text-[10px] text-amber-300/90">
                STATUS: NOT CONNECTED (PHASE 4 RESERVED)
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <div className="mt-4 space-y-3 text-xs leading-relaxed text-slate-300">
          <p>
            当前版本（Phase 2）聚焦于离线 Trace JSON 的 3D 残差流可视化引擎与线性投影分析。实时解码后端接入将在后续阶段完成：
          </p>
          <div className="space-y-2 rounded-lg border border-slate-800 bg-slate-950/70 p-3 font-mono text-[11px] text-slate-300">
            <div className="flex items-center gap-2 text-cyan-300">
              <Server className="h-3.5 w-3.5" />
              <span>Phase 3/4 计划接入架构</span>
            </div>
            <ul className="list-disc space-y-1 pl-4 text-slate-400">
              <li>推理引擎：PyTorch + HuggingFace Transformers Forward Hooks</li>
              <li>捕获粒度：逐层 Δ_attn / Δ_ffn / Δ_ple 与真实 Logit Lens</li>
              <li>传输协议：沿用当前 Trace JSON v1.0.0 共享 Schema</li>
            </ul>
          </div>
          <p className="text-slate-400">
            目前可通过右上角 <strong className="text-slate-200">Load JSON</strong> 或直接拖拽任意兼容 Trace JSON 文件到窗口中立即查看。
          </p>
        </div>

        <div className="mt-5 flex justify-end">
          <button
            type="button"
            onClick={onClose}
            className="rounded-md border border-cyan-500/45 bg-cyan-500/15 px-3.5 py-1.5 font-mono text-xs text-cyan-200 transition hover:bg-cyan-500/25"
          >
            知道了
          </button>
        </div>
      </div>
    </div>
  );
}
