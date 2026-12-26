import { useEffect, useRef, useState } from "react";
import {
  Check,
  Copy,
  Database,
  Download,
  ExternalLink,
  FolderOpen,
  HardDrive,
  Orbit,
  RefreshCw,
  Trash2,
  X,
} from "lucide-react";
import { useI18n } from "../i18n";
import { running, type Bundle, type Hub, type Model } from "./useHub";

function bytes(n: number) {
  if (n >= 1e9) return (n / 1e9).toFixed(2) + " GB";
  if (n >= 1e6) return (n / 1e6).toFixed(1) + " MB";
  return n >= 1e3 ? (n / 1e3).toFixed(1) + " KB" : n + " B";
}
type Props = { hub: Hub; onOpenSky: (model: Model) => void };

function Card({ hub, onOpenSky, model: m }: Props & { model: Model }) {
  const { t } = useI18n();
  const h = t.hub;
  const job = hub.downloads.find((j) => j.slug === m.slug);
  const active = job && running(job);
  const locked = !!hub.pending || !!active || !hub.online;
  const [confirm, setConfirm] = useState<Bundle | null>(null);
  const [copy, setCopy] = useState<"copied" | "manual" | null>(null);
  const path = m.local_head_path;
  const command = path
    ? "tokenorbit-compile RAW_DIR --hf-model '" +
      path.replaceAll("'", "'\\''") +
      "' --universe -o trace.json"
    : "";
  async function copyCommand() {
    try {
      await navigator.clipboard.writeText(command);
      setCopy("copied");
    } catch {
      setCopy("manual");
    }
  }
  useEffect(() => {
    if (!confirm && !copy) return;
    const timer = setTimeout(() => {
      setConfirm(null);
      if (copy === "copied") setCopy(null);
    }, 3500);
    return () => clearTimeout(timer);
  }, [confirm, copy]);
  function remove(bundle: Bundle) {
    const label = h.remove + " · " + (bundle === "universe" ? h.sky : h.heads);
    return (
      <button
        className="hub-remove"
        disabled={locked}
        title={label}
        aria-label={confirm === bundle ? h.confirm : label}
        onClick={() => {
          if (confirm === bundle) {
            void hub.action("delete", m.slug, bundle);
            setConfirm(null);
          } else setConfirm(bundle);
        }}
      >
        <Trash2 size={14} />
        {confirm === bundle && h.confirm}
      </button>
    );
  }
  const { meta, lm_head, embed_tokens, universe } = m.assets;
  const outBytes = (meta?.size_bytes ?? 0) + (lm_head?.size_bytes ?? 0);
  function download(bundle: Bundle, label: string, size?: number) {
    return (
      <button
        disabled={!m.published || locked || !hub.valid}
        onClick={() => void hub.action("download", m.slug, bundle)}
        title={
          !m.published
            ? h.pending
            : !hub.online
              ? h.offline
              : bundle === "universe"
                ? h.download
                : h.downloadHead + " · " + label
        }
      >
        <Download size={13} />
        {label}
        {m.published && size != null && <small>{bytes(size)}</small>}
      </button>
    );
  }
  const failure = job?.error;
  return (
    <article className="hub-card" data-slug={m.slug}>
      <header>
        <h3 title={m.model_id}>{m.display_name}</h3>
        <span className="hub-kind">{m.is_tied ? h.tied : h.dual}</span>
        {!m.published && <span className="hub-pending">{h.pending}</span>}
      </header>
      <p className="hub-spec">
        <span>
          {t.layers(m.num_layers)} · {m.hidden_size} {h.width} ·{" "}
          {m.vocab_size.toLocaleString("en-US")} {h.vocab}
        </span>
        <span className="license">{m.license}</span>
      </p>
      <div className="hub-files">
        <div className="hub-file">
          <span>
            <Orbit size={15} />
            {h.sky}
          </span>
          {universe && <small>{bytes(universe.size_bytes)}</small>}
          <div className="hub-actions">
            {m.universe_installed ? (
              <>
                <button className="hub-open" disabled={!hub.online} onClick={() => onOpenSky(m)}>
                  <Orbit size={14} />
                  {h.open}
                </button>
                {remove("universe")}
              </>
            ) : (
              download("universe", h.download)
            )}
          </div>
        </div>
        <div className="hub-file">
          <span>
            <HardDrive size={15} />
            {h.heads}
          </span>
          <div className="hub-actions">
            {m.head_output_installed ? (
              <>
                <span className="hub-ready">
                  <Check size={14} />
                  {m.is_tied ? h.shared : m.head_full_installed ? h.full : h.output}
                </span>
                {remove("head_full")}
              </>
            ) : (
              download("head_output", m.is_tied ? h.shared : h.output, outBytes)
            )}
            {!m.is_tied &&
              !m.head_full_installed &&
              download("head_full", h.full, outBytes + (embed_tokens?.size_bytes ?? 0))}
          </div>
        </div>
        {command && (
          <div className="hub-command">
            <input
              aria-label={h.copy}
              readOnly
              value={copy === "manual" ? command : path!}
              title={command}
              onFocus={(e) => e.currentTarget.select()}
            />
            <button onClick={copyCommand}>
              <Copy size={13} />
              {copy === "copied" ? h.copied : h.copy}
            </button>
          </div>
        )}
      </div>
      {active && (
        <div className="hub-progress" role="status">
          <div>
            <span title={job.current_file}>
              {job.status === "downloading"
                ? job.current_file
                : h[job.status === "installing" ? "installing" : "cancelling"]}
            </span>
            <strong>{job.percent.toFixed(1)}%</strong>
            <button
              disabled={job.status === "cancelling" || !!hub.pending}
              onClick={() => void hub.action("cancel", m.slug)}
            >
              {h.cancel}
            </button>
          </div>
          <progress value={job.percent} max={100} />
          <div>
            {bytes(job.downloaded_bytes)} / {bytes(job.total_bytes)}{" "}
            <span>{job.mb_per_second.toFixed(1)} MB/s</span>
          </div>
        </div>
      )}
      {job?.status === "failed" && (
        <p className="hub-error" role="alert">
          {failure === "checksum" || failure === "size" || failure === "transfer"
            ? h[failure]
            : h.archive}
        </p>
      )}
      {job?.status === "cancelled" && <p role="status">{h.cancelled}</p>}
    </article>
  );
}

export function ModelHub({ hub, onOpenSky }: Props) {
  const {
    t: { hub: h },
  } = useI18n();
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = dialog.current!;
    if (hub.open) el.showModal();
    else el.close();
    return () => el.close();
  }, [hub.open]);
  return (
    <dialog
      className="hub-dialog instrument-scroll"
      aria-labelledby="hub-title"
      ref={dialog}
      onCancel={() => hub.setOpen(false)}
    >
      {hub.open && (
        <>
          <header className="hub-heading">
            <div className="hub-logo">
              <Database size={23} />
            </div>
            <div>
              <h2 id="hub-title">{h.title}</h2>
              <p>{h.subtitle}</p>
            </div>
            <span className={hub.online ? "hub-online" : "hub-offline"}>
              {hub.online ? h.online : h.offline}
            </span>
            <button aria-label={h.close} onClick={() => hub.setOpen(false)}>
              <X size={18} />
            </button>
          </header>
          <div className="hub-toolbar">
            <label>
              {h.mirror}
              <input
                type="url"
                value={hub.prefix}
                placeholder={h.direct}
                onChange={(e) => hub.setPrefix(e.target.value)}
                aria-invalid={!hub.valid}
              />
            </label>
            <button
              disabled={!!hub.pending || !hub.valid}
              onClick={() => (hub.online ? void hub.action("refresh") : void hub.sync())}
            >
              <RefreshCw size={14} className={hub.pending === "refresh" ? "animate-spin" : ""} />
              {hub.online ? h.refresh : h.reconnect}
            </button>
          </div>
          {!hub.valid ? (
            <p className="hub-error" role="alert">
              {h.invalid}
            </p>
          ) : (
            hub.notice && (
              <p className={hub.notice === "refreshed" ? "hub-ready" : "hub-error"} role="status">
                {h[hub.notice]}
              </p>
            )
          )}
          {!hub.online && (
            <p className="hub-static">
              {h.static}{" "}
              <a
                href="https://github.com/Satone7/TokenOrbit/releases"
                target="_blank"
                rel="noreferrer"
              >
                GitHub Releases <ExternalLink size={12} />
              </a>
            </p>
          )}
          <div className="hub-grid">
            {hub.models.map((model) => (
              <Card key={model.slug} hub={hub} onOpenSky={onOpenSky} model={model} />
            ))}
          </div>
          {hub.online && hub.local_traces_dir && (
            <footer>
              <FolderOpen size={15} />
              {h.library}
              <code>{hub.local_traces_dir}</code>
            </footer>
          )}
        </>
      )}
    </dialog>
  );
}
