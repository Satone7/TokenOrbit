import { useI18n } from "../i18n";
import { useRef, type PointerEvent } from "react";
import type { TokenTrace } from "@shared/schema";
import { VECTOR_COLORS } from "../constants/colors";

export interface SparklineChartsProps {
  token: TokenTrace;
  /** -1 for h0, 0..L-1 for transformer layer. */
  activeLayerIdx: number;
  onSelectLayer: (layerIdx: number) => void;
}

interface ChartConfig {
  id: string;
  title: string;
  unit: string;
  values: number[];
  minVal: number;
  maxVal: number;
  stroke: string;
  fill: string;
  zeroLine?: boolean;
  formatValue: (v: number) => string;
}

export function SparklineCharts({ token, activeLayerIdx, onSelectLayer }: SparklineChartsProps) {
  const { t } = useI18n();
  const numPoints = token.layers.length + 1; // index 0 = h0, 1..L = L0..L-1
  const activePointIdx = activeLayerIdx + 1; // 0..L

  const normValues = [token.embedding.raw_norm, ...token.layers.map((l) => l.raw_norm)];
  const maxNorm = Math.max(...normValues, 1);

  const cosValues = [
    token.embedding.cosine_to_final,
    ...token.layers.map((l) => l.cosine_to_final),
  ];
  const minCos = Math.min(-0.1, ...cosValues);

  const charts: ChartConfig[] = [
    {
      id: "raw_norm",
      title: t.norm,
      unit: "",
      values: normValues,
      minVal: 0,
      maxVal: maxNorm * 1.06,
      stroke: "#38bdf8",
      fill: "rgba(56, 189, 248, 0.14)",
      formatValue: (v) => v.toFixed(1),
    },
    {
      id: "cosine",
      title: t.similarity,
      unit: "",
      values: cosValues,
      minVal: Math.max(-1, minCos - 0.05),
      maxVal: 1.04,
      stroke: "#10b981",
      fill: "rgba(16, 185, 129, 0.14)",
      zeroLine: true,
      formatValue: (v) => v.toFixed(3),
    },
  ];

  const qsaPointIndices = token.layers
    .filter((l) => l.attn_type === "qsa")
    .map((l) => l.layer_idx + 1);
  const plePointIndices = token.layers.filter((l) => l.has_ple).map((l) => l.layer_idx + 1);

  return (
    <div className="space-y-2.5">
      {charts.map((chart) => (
        <SingleSparkline
          key={chart.id}
          config={chart}
          numPoints={numPoints}
          activePointIdx={activePointIdx}
          qsaIndices={qsaPointIndices}
          pleIndices={plePointIndices}
          onSelectPoint={(ptIdx) => onSelectLayer(ptIdx - 1)}
        />
      ))}
    </div>
  );
}

function SingleSparkline({
  config,
  numPoints,
  activePointIdx,
  qsaIndices,
  pleIndices,
  onSelectPoint,
}: {
  config: ChartConfig;
  numPoints: number;
  activePointIdx: number;
  qsaIndices: number[];
  pleIndices: number[];
  onSelectPoint: (pointIndex: number) => void;
}) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const draggingRef = useRef(false);

  const width = 264;
  const height = 62;
  const padX = 4;
  const padTop = 6;
  const padBottom = 10;
  const plotW = width - padX * 2;
  const plotH = height - padTop - padBottom;
  const spanY = Math.max(config.maxVal - config.minVal, 1e-6);

  const xOf = (idx: number) => padX + (numPoints <= 1 ? 0 : (idx / (numPoints - 1)) * plotW);
  const yOf = (val: number) => padTop + (1 - (val - config.minVal) / spanY) * plotH;

  const polylinePts = config.values
    .map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`)
    .join(" ");

  const baselineY = yOf(Math.max(config.minVal, 0));
  const areaPath = `M ${xOf(0).toFixed(1)},${baselineY.toFixed(1)} L ${config.values
    .map((v, i) => `${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`)
    .join(" L ")} L ${xOf(numPoints - 1).toFixed(1)},${baselineY.toFixed(1)} Z`;

  const clampedActive = Math.max(0, Math.min(numPoints - 1, activePointIdx));
  const activeX = xOf(clampedActive);
  const activeVal = config.values[clampedActive] ?? 0;
  const activeY = yOf(activeVal);

  const pickPointFromEvent = (e: PointerEvent<SVGSVGElement>) => {
    const svg = svgRef.current;
    if (!svg) return;
    const rect = svg.getBoundingClientRect();
    const relX = (((e.clientX - rect.left) * width) / Math.max(rect.width, 1) - padX) / plotW;
    const normX = Math.max(0, Math.min(1, relX));
    const idx = Math.round(normX * (numPoints - 1));
    onSelectPoint(idx);
  };

  return (
    <div className="spark">
      <div className="mb-1 flex items-center justify-between text-[11px]">
        <span className="text-slate-400">{config.title}</span>
        <span className="tabular-nums text-slate-200">{config.formatValue(activeVal)}</span>
      </div>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${width} ${height}`}
        className="h-[46px] w-full cursor-crosshair select-none touch-none"
        preserveAspectRatio="none"
        role="slider"
        tabIndex={0}
        aria-label={config.title}
        aria-valuemin={0}
        aria-valuemax={numPoints - 1}
        aria-valuenow={clampedActive}
        onKeyDown={(e) => {
          if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
            e.preventDefault();
            onSelectPoint(
              Math.min(numPoints - 1, Math.max(0, clampedActive + (e.key === "ArrowLeft" ? -1 : 1)))
            );
          }
        }}
        onLostPointerCapture={() => {
          draggingRef.current = false;
        }}
        onPointerDown={(e) => {
          draggingRef.current = true;
          e.currentTarget.setPointerCapture(e.pointerId);
          pickPointFromEvent(e);
        }}
        onPointerMove={(e) => {
          if (draggingRef.current) {
            pickPointFromEvent(e);
          }
        }}
        onPointerUp={(e) => {
          draggingRef.current = false;
          e.currentTarget.releasePointerCapture(e.pointerId);
        }}
      >
        {/* Optional zero horizontal guide */}
        {config.zeroLine && config.minVal < 0 && config.maxVal > 0 && (
          <line
            x1={padX}
            x2={width - padX}
            y1={yOf(0)}
            y2={yOf(0)}
            stroke="rgba(148,163,184,0.22)"
            strokeDasharray="2 2"
            strokeWidth={0.8}
          />
        )}

        {/* QSA amber ticks & PLE violet ticks along bottom rail */}
        {qsaIndices.map((idx) => (
          <line
            key={`qsa-${idx}`}
            x1={xOf(idx)}
            x2={xOf(idx)}
            y1={height - 6}
            y2={height - 1}
            stroke={VECTOR_COLORS.qsa}
            strokeWidth={1.3}
            opacity={0.7}
          />
        ))}
        {pleIndices.map((idx) => (
          <line
            key={`ple-${idx}`}
            x1={xOf(idx)}
            x2={xOf(idx)}
            y1={height - 8}
            y2={height - 1}
            stroke={VECTOR_COLORS.ple}
            strokeWidth={1.6}
            opacity={0.85}
          />
        ))}

        {/* Area & Line */}
        <path d={areaPath} fill={config.fill} />
        <polyline
          points={polylinePts}
          fill="none"
          stroke={config.stroke}
          strokeWidth={1.5}
          strokeLinejoin="round"
        />

        {/* Active Layer Vertical Cursor */}
        <line
          x1={activeX}
          x2={activeX}
          y1={2}
          y2={height - 2}
          stroke="rgba(226,232,240,0.65)"
          strokeWidth={1}
          strokeDasharray="2 2"
        />
        <circle
          cx={activeX}
          cy={activeY}
          r={3.2}
          fill="#ffffff"
          stroke={config.stroke}
          strokeWidth={1.5}
        />
      </svg>
    </div>
  );
}
