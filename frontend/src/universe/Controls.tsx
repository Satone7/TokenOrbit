import {
  Orbit,
  Route,
  Search,
  X,
  Telescope,
  Crosshair,
  Sparkles,
  Link2,
  ArrowUpRight,
} from "lucide-react";
import { useMemo, useState } from "react";
import { useI18n } from "../i18n";
import type { TimelineStep } from "../types/visualizer";
import { formatTokenDisplay } from "../utils/traceTimeline";
import { colors, nearest, point, search, type Stars, type Neighbor } from "./pack";
import type { UniverseState } from "./useUniverse";

type Props = { u: UniverseState };
const number = (n: number) => n.toLocaleString("en-US");
function starName(s: Stars, i: number) {
  const text = s.texts[i];
  return text ? formatTokenDisplay(text, true) : "#" + s.ids[i];
}
export function ModeSwitch({ u }: Props) {
  const {
    t: { sky },
  } = useI18n();
  return (
    <div className="segmented sky-mode">
      {[false, true].map((enabled) => (
        <button
          key={String(enabled)}
          aria-pressed={enabled === u.enabled}
          title={(enabled ? sky.universe : sky.trajectory) + " (U)"}
          onClick={() => {
            if (enabled !== u.enabled) u.toggle();
          }}
        >
          {enabled ? <Orbit size={15} /> : <Route size={14} />}
          {enabled ? sky.universe : sky.trajectory}
        </button>
      ))}
    </div>
  );
}

export function UniverseNotice({ u }: Props) {
  const {
    t: { sky },
  } = useI18n();
  return (
    <div className="sky-notice" role="status">
      <Orbit size={26} className="text-cyan-300" />
      <p>
        {u.legacy
          ? sky.legacy
          : u.error === "missing"
            ? sky.missing
            : u.error
              ? sky.unavailable
              : sky.loading}
      </p>
      {(u.legacy || u.error) && (
        <button onClick={u.toggle} className="tool">
          {sky.back}
        </button>
      )}
    </div>
  );
}

export function UniverseControls({ u }: Props) {
  const {
    t: { sky },
  } = useI18n();
  const { stars, space, overlay, spotlight, radius, mask } = u;
  const meta = stars?.meta;
  if (!stars || !meta)
    return (
      <section>
        <h3>
          <Orbit size={15} />
          {sky.universe}
        </h3>
        {u.error && space === "input" && (
          <button className="tool" onClick={() => u.setSpace("output")}>
            {sky.output}
          </button>
        )}
      </section>
    );
  const visible = meta.category_counts.reduce((n, c, i) => n + (mask & (1 << i) ? c : 0), 0);
  return (
    <>
      <section className="sky-summary">
        <h3>
          <Orbit size={15} />
          {sky.space}
        </h3>
        <div className="sky-count">
          <strong>{number(visible)}</strong> {sky.stars}
          <span>{meta.is_full_vocab ? sky.full : sky.sample}</span>
        </div>
        {meta.is_tied ? (
          <div className="tied">
            <Link2 size={14} />
            {sky.tied}
            <code>lm_head = embed_tokens</code>
          </div>
        ) : (
          <div className="segmented spaces">
            {(["output", "input"] as const).map((name) => (
              <button
                key={name}
                disabled={name === "input" && !u.inputAvailable}
                aria-pressed={space === name}
                onClick={() => u.setSpace(name)}
              >
                {sky[name]}
                <code>{name === "output" ? "lm_head" : "embed_tokens"}</code>
              </button>
            ))}
          </div>
        )}
        {u.canLoadFull && (
          <button className="load-full" disabled={u.busy} onClick={u.error ? u.retry : u.loadFull}>
            {u.busy ? sky.loading : sky.load(number(meta.vocab_size))}
            <small>{sky.local}</small>
          </button>
        )}
        {u.error && <p className="sky-error">{sky.unavailable}</p>}
      </section>
      {!u.browseName && (
        <section>
          <h3>
            <Telescope size={15} />
            {sky.layers}
          </h3>
          <button
            className="layer-switch"
            role="switch"
            aria-checked={overlay}
            onClick={() => u.setOverlay(!overlay)}
          >
            {sky.overlay}
            <span className="switch-track">
              <span />
            </span>
          </button>
          <button
            className="layer-switch"
            role="switch"
            aria-checked={spotlight && overlay}
            disabled={!overlay}
            onClick={() => u.setSpotlight(!spotlight)}
          >
            {sky.spot}
            <span className="switch-track">
              <span />
            </span>
          </button>
          <label className="sky-radius">
            {sky.radius}
            <input
              type="range"
              min={0.02}
              max={1}
              step={0.01}
              value={radius}
              disabled={!u.active}
              onChange={(e) => u.setRadius(+e.target.value)}
            />
            <span>{(radius * meta.radius).toFixed(2)}</span>
          </label>
        </section>
      )}
      <section className="sky-categories">
        <h3>
          <Sparkles size={14} />
          {sky.filters}
          <button className="ml-auto text-cyan-300" onClick={() => u.filter(63)}>
            {sky.all}
          </button>
        </h3>
        {sky.categories.map((label, i) => (
          <div key={label} className="sky-row">
            <button aria-pressed={!!(mask & (1 << i))} onClick={() => u.filter(mask ^ (1 << i))}>
              <i style={{ color: colors[i] }} className="dot" />
              {label}
              <span>{number(meta.category_counts[i])}</span>
            </button>
            <button
              aria-label={sky.solo + " · " + label}
              aria-pressed={mask === 1 << i}
              onClick={() => u.filter(mask === 1 << i ? 63 : 1 << i)}
            >
              {sky.solo}
            </button>
          </div>
        ))}
      </section>
      <section className="key-help flex gap-2 items-center">
        <kbd>U</kbd>
        {sky.universe}
        <kbd>/</kbd>
        {sky.fly}
      </section>
    </>
  );
}

export function StarInspector({ u, step }: Props & { step: TimelineStep }) {
  const { t } = useI18n();
  const { sky } = t;
  const { stars, mask, selected: i, active } = u;
  const nearby = useMemo(
    () => (stars && active ? nearest(stars, step.endPos, mask, 8) : []),
    [stars, active, step, mask]
  );
  if (!stars) return null;
  function list(neighbors: Neighbor[], s: Stars) {
    return (
      <div className="sky-neighbors">
        {neighbors.map(({ index, distance }) => {
          const c = s.categories[index];
          return (
            <button
              key={index}
              onClick={() => u.select(index)}
              title={s.texts[index] + " · #" + s.ids[index]}
            >
              <i className="dot" style={{ color: colors[c] }} />
              <code>{starName(s, index)}</code>
              <small style={{ color: colors[c] }}>{sky.categories[c]}</small>
              <span>{distance.toFixed(4)}</span>
            </button>
          );
        })}
      </div>
    );
  }
  return (
    <>
      {i >= 0 && (
        <section className="sky-details">
          <h3>
            <Crosshair size={15} />
            {sky.details}
            <button className="ml-auto" aria-label={sky.cancel} onClick={u.clear}>
              <X size={16} />
            </button>
          </h3>
          <div className="sky-name">
            <code title={stars.texts[i]} style={{ color: colors[stars.categories[i]] }}>
              {starName(stars, i)}
            </code>
            <span>#{stars.ids[i]}</span>
          </div>
          <p>
            {sky.categories[stars.categories[i]]} · {t.norm} {stars.norms[i].toFixed(4)}
          </p>
          <p>{sky.coord}</p>
          <code className="sky-coord">
            {point(stars, i)
              .map((n) => n.toFixed(5))
              .join("  ")}
          </code>
        </section>
      )}
      {i >= 0 && (
        <section>
          <h3>
            {sky.cluster} · {u.neighbors.length}
            <small>{sky.distance}</small>
          </h3>
          {list(u.neighbors, stars)}
          <p className="sky-hint">{sky.unlock}</p>
        </section>
      )}
      {active && (
        <section>
          <h3>
            <Telescope size={15} />
            {sky.near} · {nearby.length}
            <small>{sky.distance}</small>
          </h3>
          <div className="sky-layer">{t.stepLabel(step)}</div>
          {list(nearby, stars)}
        </section>
      )}
      {!mask ? (
        <section className="sky-hint">{sky.noStars}</section>
      ) : i < 0 && !active ? (
        <section>
          <h3>
            <Crosshair size={15} />
            {sky.explore}
          </h3>
          <p className="sky-hint">{sky.pick}</p>
        </section>
      ) : (
        <p className="sky-hint pb-3">{sky.help}</p>
      )}
    </>
  );
}

export function TokenSearch({ u }: Props) {
  const {
    t: { sky },
  } = useI18n();
  const [query, change] = useState("");
  const [open, setOpen] = useState(false);
  const [cursor, move] = useState(0);
  const { stars } = u;
  const results = useMemo(() => (stars ? search(stars, query) : []), [stars, query]);
  if (!stars) return null;
  const choose = (index: number) => {
    u.select(index);
    change("");
    setOpen(false);
    u.input.current?.blur();
  };
  return (
    <div className="sky-search">
      <Search size={15} />
      <input
        ref={u.input}
        type="text"
        autoComplete="off"
        spellCheck={false}
        aria-label={sky.placeholder}
        placeholder={sky.placeholder}
        value={query}
        onChange={(e) => {
          change(e.target.value);
          move(0);
          setOpen(true);
        }}
        onFocus={() => setOpen(true)}
        onBlur={() => setOpen(false)}
        onKeyDown={(e) => {
          if (e.nativeEvent.isComposing) return;
          if (e.key === "Escape") {
            change("");
            e.currentTarget.blur();
          } else if (results.length) {
            if (e.key === "Enter") choose(results[cursor] ?? results[0]);
            if (e.key === "ArrowDown" || e.key === "ArrowUp") {
              e.preventDefault();
              move((cursor + results.length + (e.key === "ArrowDown" ? 1 : -1)) % results.length);
            }
          }
        }}
      />
      {query ? (
        <button
          aria-label={sky.cancel}
          onClick={() => {
            change("");
            u.input.current?.focus();
          }}
        >
          <X size={14} />
        </button>
      ) : (
        <kbd>/</kbd>
      )}
      {open && query && (
        <div className="sky-results">
          {results.length ? (
            results.map((index, k) => (
              <button
                key={index}
                onMouseDown={(e) => e.preventDefault()}
                data-active={k === cursor}
                onClick={() => choose(index)}
              >
                <i className="dot" style={{ color: colors[stars.categories[index]] }} />
                <code>{starName(stars, index)}</code>
                <span>#{stars.ids[index]}</span>
                <ArrowUpRight size={13} />
              </button>
            ))
          ) : (
            <span>{sky.noMatch}</span>
          )}
        </div>
      )}
    </div>
  );
}
