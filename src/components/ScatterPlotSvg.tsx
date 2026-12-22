import { useMemo, useState } from 'react';
import type { ProjectSpec, RegressionSummary } from '../engine';

export interface ScatterExperimentPoint {
  id: string;
  name: string;
  stage: string;
  x: number;
  y: number;
  meetsAllSpecs: boolean;
  meetsAxisSpecs: boolean;
}

export interface ScatterSuggestionPoint {
  id: string;
  label: string;
  strategy: 'exploitation' | 'exploration';
  x: number;
  y: number;
  yStd: number;
  jointFeasibilityProb: number;
}

export interface ScatterPlotSvgProps {
  xLabel: string;
  xUnit: string;
  yLabel: string;
  yUnit: string;
  xSpec?: ProjectSpec | null;
  ySpec?: ProjectSpec | null;
  points: ScatterExperimentPoint[];
  suggestions: ScatterSuggestionPoint[];
  regression: RegressionSummary | null;
  showRegression: boolean;
  showSpc: boolean;
  showSuggestions: boolean;
  onSelectExperiment?: (experimentId: string) => void;
}

interface TooltipState {
  kind: 'experiment' | 'suggestion';
  title: string;
  subtitle: string;
  xVal: string;
  yVal: string;
  extra: string;
  pxX: number;
  pxY: number;
}

const SVG_W = 740;
const SVG_H = 410;
const PAD_L = 68;
const PAD_R = 30;
const PAD_T = 26;
const PAD_B = 54;
const PLOT_W = SVG_W - PAD_L - PAD_R;
const PLOT_H = SVG_H - PAD_T - PAD_B;

function formatTick(v: number): string {
  if (!Number.isFinite(v)) return '—';
  const abs = Math.abs(v);
  if (abs >= 1000) return v.toFixed(0);
  if (abs >= 100) return v.toFixed(1);
  if (abs >= 10) return v.toFixed(1);
  return v.toFixed(2);
}

function niceTicks(minVal: number, maxVal: number, count = 5): number[] {
  const span = maxVal - minVal;
  if (span <= 0 || !Number.isFinite(span)) {
    return [minVal];
  }
  const step = span / (count - 1);
  const ticks: number[] = [];
  for (let i = 0; i < count; i += 1) {
    ticks.push(minVal + step * i);
  }
  return ticks;
}

export function ScatterPlotSvg({
  xLabel,
  xUnit,
  yLabel,
  yUnit,
  xSpec,
  ySpec,
  points,
  suggestions,
  regression,
  showRegression,
  showSpc,
  showSuggestions,
  onSelectExperiment,
}: ScatterPlotSvgProps) {
  const [tooltip, setTooltip] = useState<TooltipState | null>(null);

  const bounds = useMemo(() => {
    const xs: number[] = points.map((p) => p.x);
    const ys: number[] = points.map((p) => p.y);

    if (showSuggestions) {
      for (const s of suggestions) {
        xs.push(s.x);
        ys.push(s.y - s.yStd, s.y + s.yStd);
      }
    }

    if (xSpec?.min !== undefined) xs.push(xSpec.min);
    if (xSpec?.max !== undefined) xs.push(xSpec.max);
    if (ySpec?.min !== undefined) ys.push(ySpec.min);
    if (ySpec?.max !== undefined) ys.push(ySpec.max);

    if (showSpc && regression) {
      ys.push(regression.ucl3Sigma, regression.lcl3Sigma);
    }

    if (xs.length === 0) xs.push(0, 100);
    if (ys.length === 0) ys.push(0, 100);

    let minX = Math.min(...xs);
    let maxX = Math.max(...xs);
    let minY = Math.min(...ys);
    let maxY = Math.max(...ys);

    const spanX = maxX - minX;
    const spanY = maxY - minY;

    const padX = spanX > 1e-9 ? spanX * 0.12 : Math.max(Math.abs(minX) * 0.2, 1);
    const padY = spanY > 1e-9 ? spanY * 0.14 : Math.max(Math.abs(minY) * 0.2, 1);

    minX -= padX;
    maxX += padX;
    minY -= padY;
    maxY += padY;

    return { minX, maxX, minY, maxY };
  }, [points, suggestions, showSuggestions, xSpec, ySpec, showSpc, regression]);

  const toSvgX = (x: number): number => {
    const ratio = (x - bounds.minX) / (bounds.maxX - bounds.minX || 1);
    return PAD_L + ratio * PLOT_W;
  };

  const toSvgY = (y: number): number => {
    const ratio = (y - bounds.minY) / (bounds.maxY - bounds.minY || 1);
    return PAD_T + PLOT_H - ratio * PLOT_H;
  };

  const xTicks = useMemo(() => niceTicks(bounds.minX, bounds.maxX, 6), [bounds]);
  const yTicks = useMemo(() => niceTicks(bounds.minY, bounds.maxY, 5), [bounds]);

  // Compute shaded target spec rectangle
  const specBox = useMemo(() => {
    if (!xSpec && !ySpec) return null;

    let rxMin = bounds.minX;
    let rxMax = bounds.maxX;
    if (xSpec) {
      if (xSpec.operator === '>=' && xSpec.min !== undefined) rxMin = xSpec.min;
      if (xSpec.operator === '<=' && xSpec.max !== undefined) rxMax = xSpec.max;
      if (xSpec.operator === 'range') {
        if (xSpec.min !== undefined) rxMin = xSpec.min;
        if (xSpec.max !== undefined) rxMax = xSpec.max;
      }
    }

    let ryMin = bounds.minY;
    let ryMax = bounds.maxY;
    if (ySpec) {
      if (ySpec.operator === '>=' && ySpec.min !== undefined) ryMin = ySpec.min;
      if (ySpec.operator === '<=' && ySpec.max !== undefined) ryMax = ySpec.max;
      if (ySpec.operator === 'range') {
        if (ySpec.min !== undefined) ryMin = ySpec.min;
        if (ySpec.max !== undefined) ryMax = ySpec.max;
      }
    }

    const x1 = Math.max(PAD_L, Math.min(PAD_L + PLOT_W, toSvgX(rxMin)));
    const x2 = Math.max(PAD_L, Math.min(PAD_L + PLOT_W, toSvgX(rxMax)));
    const yTop = Math.max(PAD_T, Math.min(PAD_T + PLOT_H, toSvgY(ryMax)));
    const yBot = Math.max(PAD_T, Math.min(PAD_T + PLOT_H, toSvgY(ryMin)));

    const w = Math.max(0, x2 - x1);
    const h = Math.max(0, yBot - yTop);
    if (w <= 0 || h <= 0) return null;
    return { x: x1, y: yTop, width: w, height: h };
  }, [xSpec, ySpec, bounds]);

  const xSpecLines = useMemo(() => {
    const vals: Array<{ val: number; tag: string }> = [];
    if (xSpec?.min !== undefined && (xSpec.operator === '>=' || xSpec.operator === 'range')) {
      vals.push({ val: xSpec.min, tag: `Min ${formatTick(xSpec.min)}` });
    }
    if (xSpec?.max !== undefined && (xSpec.operator === '<=' || xSpec.operator === 'range')) {
      vals.push({ val: xSpec.max, tag: `Max ${formatTick(xSpec.max)}` });
    }
    return vals;
  }, [xSpec]);

  const ySpecLines = useMemo(() => {
    const vals: Array<{ val: number; tag: string }> = [];
    if (ySpec?.min !== undefined && (ySpec.operator === '>=' || ySpec.operator === 'range')) {
      vals.push({ val: ySpec.min, tag: `Spec >= ${formatTick(ySpec.min)}` });
    }
    if (ySpec?.max !== undefined && (ySpec.operator === '<=' || ySpec.operator === 'range')) {
      vals.push({ val: ySpec.max, tag: `Spec <= ${formatTick(ySpec.max)}` });
    }
    return vals;
  }, [ySpec]);

  const regCoords = useMemo(() => {
    if (!showRegression || !regression) return null;
    const x1 = bounds.minX;
    const x2 = bounds.maxX;
    const y1 = regression.slope * x1 + regression.intercept;
    const y2 = regression.slope * x2 + regression.intercept;
    return {
      x1: toSvgX(x1),
      y1: toSvgY(y1),
      x2: toSvgX(x2),
      y2: toSvgY(y2),
    };
  }, [showRegression, regression, bounds]);

  const clipId = 'scatter-plot-clip-region';

  return (
    <div className="chart-container">
      <svg
        className="chart-svg"
        viewBox={`0 0 ${SVG_W} ${SVG_H}`}
        role="img"
        aria-label={`Scatter plot of ${yLabel} versus ${xLabel}`}
        onMouseLeave={() => setTooltip(null)}
      >
        <defs>
          <clipPath id={clipId}>
            <rect x={PAD_L} y={PAD_T} width={PLOT_W} height={PLOT_H} />
          </clipPath>
        </defs>

        {/* Plot background */}
        <rect
          x={PAD_L}
          y={PAD_T}
          width={PLOT_W}
          height={PLOT_H}
          fill="#F8FAFC"
          stroke="#CBD5E1"
          strokeWidth={1}
        />

        {/* Gridlines */}
        {xTicks.map((t, idx) => {
          const cx = toSvgX(t);
          return (
            <g key={`xg-${idx}`}>
              <line
                x1={cx}
                y1={PAD_T}
                x2={cx}
                y2={PAD_T + PLOT_H}
                stroke="#E2E8F0"
                strokeWidth={1}
              />
              <text
                x={cx}
                y={PAD_T + PLOT_H + 18}
                textAnchor="middle"
                fill="#475569"
                fontSize={11}
                fontFamily="JetBrains Mono, monospace"
              >
                {formatTick(t)}
              </text>
            </g>
          );
        })}

        {yTicks.map((t, idx) => {
          const cy = toSvgY(t);
          return (
            <g key={`yg-${idx}`}>
              <line
                x1={PAD_L}
                y1={cy}
                x2={PAD_L + PLOT_W}
                y2={cy}
                stroke="#E2E8F0"
                strokeWidth={1}
              />
              <text
                x={PAD_L - 10}
                y={cy + 4}
                textAnchor="end"
                fill="#475569"
                fontSize={11}
                fontFamily="JetBrains Mono, monospace"
              >
                {formatTick(t)}
              </text>
            </g>
          );
        })}

        {/* Clipped interior layer */}
        <g clipPath={`url(#${clipId})`}>
          {/* Shaded Target Spec Region */}
          {specBox && (
            <rect
              x={specBox.x}
              y={specBox.y}
              width={specBox.width}
              height={specBox.height}
              fill="rgba(5, 150, 105, 0.10)"
            />
          )}

          {/* X Spec threshold lines */}
          {xSpecLines.map((line, i) => {
            const lx = toSvgX(line.val);
            return (
              <g key={`xspec-${i}`}>
                <line
                  x1={lx}
                  y1={PAD_T}
                  x2={lx}
                  y2={PAD_T + PLOT_H}
                  stroke="#059669"
                  strokeWidth={1.5}
                  strokeDasharray="5 4"
                />
                <text
                  x={lx + 5}
                  y={PAD_T + 14}
                  fill="#047857"
                  fontSize={10.5}
                  fontWeight={600}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {line.tag}
                </text>
              </g>
            );
          })}

          {/* Y Spec threshold lines */}
          {ySpecLines.map((line, i) => {
            const ly = toSvgY(line.val);
            return (
              <g key={`yspec-${i}`}>
                <line
                  x1={PAD_L}
                  y1={ly}
                  x2={PAD_L + PLOT_W}
                  y2={ly}
                  stroke="#059669"
                  strokeWidth={1.5}
                  strokeDasharray="5 4"
                />
                <text
                  x={PAD_L + PLOT_W - 6}
                  y={ly - 5}
                  textAnchor="end"
                  fill="#047857"
                  fontSize={10.5}
                  fontWeight={600}
                  fontFamily="JetBrains Mono, monospace"
                >
                  {line.tag}
                </text>
              </g>
            );
          })}

          {/* 3-Sigma SPC Control Limits */}
          {showSpc && regression && (
            <g>
              <line
                x1={PAD_L}
                y1={toSvgY(regression.meanY)}
                x2={PAD_L + PLOT_W}
                y2={toSvgY(regression.meanY)}
                stroke="#64748B"
                strokeWidth={1.2}
                strokeDasharray="2 3"
              />
              <line
                x1={PAD_L}
                y1={toSvgY(regression.ucl3Sigma)}
                x2={PAD_L + PLOT_W}
                y2={toSvgY(regression.ucl3Sigma)}
                stroke="#D97706"
                strokeWidth={1.4}
                strokeDasharray="6 3"
              />
              <text
                x={PAD_L + PLOT_W - 6}
                y={toSvgY(regression.ucl3Sigma) - 4}
                textAnchor="end"
                fill="#B45309"
                fontSize={10}
                fontWeight={600}
                fontFamily="JetBrains Mono, monospace"
              >
                UCL (+3σ): {formatTick(regression.ucl3Sigma)}
              </text>
              <line
                x1={PAD_L}
                y1={toSvgY(regression.lcl3Sigma)}
                x2={PAD_L + PLOT_W}
                y2={toSvgY(regression.lcl3Sigma)}
                stroke="#D97706"
                strokeWidth={1.4}
                strokeDasharray="6 3"
              />
              <text
                x={PAD_L + 6}
                y={toSvgY(regression.lcl3Sigma) + 12}
                fill="#B45309"
                fontSize={10}
                fontWeight={600}
                fontFamily="JetBrains Mono, monospace"
              >
                LCL (-3σ): {formatTick(regression.lcl3Sigma)}
              </text>
            </g>
          )}

          {/* Best-fit Linear Regression Line */}
          {regCoords && regression && (
            <g>
              <line
                x1={regCoords.x1}
                y1={regCoords.y1}
                x2={regCoords.x2}
                y2={regCoords.y2}
                stroke="#1D4ED8"
                strokeWidth={2}
                strokeOpacity={0.85}
              />
            </g>
          )}

          {/* Experiment Points */}
          {points.map((pt) => {
            const cx = toSvgX(pt.x);
            const cy = toSvgY(pt.y);
            const fill = pt.meetsAllSpecs
              ? '#059669'
              : pt.meetsAxisSpecs
                ? '#D97706'
                : '#DC2626';
            return (
              <g
                key={pt.id}
                style={{ cursor: onSelectExperiment ? 'pointer' : 'default' }}
                onMouseEnter={() =>
                  setTooltip({
                    kind: 'experiment',
                    title: `${pt.id} — ${pt.name}`,
                    subtitle: `Stage: ${pt.stage}`,
                    xVal: `${xLabel}: ${formatTick(pt.x)}${xUnit ? ` ${xUnit}` : ''}`,
                    yVal: `${yLabel}: ${formatTick(pt.y)}${yUnit ? ` ${yUnit}` : ''}`,
                    extra: pt.meetsAllSpecs
                      ? 'Status: Meets all project specs'
                      : pt.meetsAxisSpecs
                        ? 'Status: Meets plotted specs (other spec missed)'
                        : 'Status: Out-of-spec on plotted axis',
                    pxX: cx,
                    pxY: cy,
                  })
                }
                onClick={() => onSelectExperiment?.(pt.id)}
              >
                <circle
                  cx={cx}
                  cy={cy}
                  r={6}
                  fill={fill}
                  stroke="#FFFFFF"
                  strokeWidth={2}
                />
              </g>
            );
          })}

          {/* ML Suggested Candidates with +/- 1 sigma vertical error bars */}
          {showSuggestions &&
            suggestions.map((s) => {
              const cx = toSvgX(s.x);
              const cy = toSvgY(s.y);
              const yTop = toSvgY(s.y + s.yStd);
              const yBot = toSvgY(s.y - s.yStd);
              const strokeColor = s.strategy === 'exploitation' ? '#1D4ED8' : '#020D4C';
              const fillColor = s.strategy === 'exploitation' ? '#DBEAFE' : '#E0E7FF';
              return (
                <g
                  key={s.id}
                  onMouseEnter={() =>
                    setTooltip({
                      kind: 'suggestion',
                      title: `ML Candidate ${s.label} (${s.strategy})`,
                      subtitle: `P(All Specs Met): ${(s.jointFeasibilityProb * 100).toFixed(1)}%`,
                      xVal: `${xLabel}: ${formatTick(s.x)}${xUnit ? ` ${xUnit}` : ''}`,
                      yVal: `${yLabel}: ${formatTick(s.y)} ± ${formatTick(s.yStd)}${yUnit ? ` ${yUnit}` : ''}`,
                      extra: 'Vertical error bar shows GP ±1σ predictive uncertainty',
                      pxX: cx,
                      pxY: cy,
                    })
                  }
                >
                  {/* Vertical +/- 1 sigma bar */}
                  <line
                    x1={cx}
                    y1={yTop}
                    x2={cx}
                    y2={yBot}
                    stroke={strokeColor}
                    strokeWidth={2}
                  />
                  <line
                    x1={cx - 5}
                    y1={yTop}
                    x2={cx + 5}
                    y2={yTop}
                    stroke={strokeColor}
                    strokeWidth={1.75}
                  />
                  <line
                    x1={cx - 5}
                    y1={yBot}
                    x2={cx + 5}
                    y2={yBot}
                    stroke={strokeColor}
                    strokeWidth={1.75}
                  />
                  {/* Diamond marker */}
                  <polygon
                    points={`${cx},${cy - 7} ${cx + 7},${cy} ${cx},${cy + 7} ${cx - 7},${cy}`}
                    fill={fillColor}
                    stroke={strokeColor}
                    strokeWidth={2.2}
                  />
                  <text
                    x={cx + 9}
                    y={cy + 3.5}
                    fill={strokeColor}
                    fontSize={10.5}
                    fontWeight={700}
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {s.label}
                  </text>
                </g>
              );
            })}
        </g>

        {/* Empty state */}
        {points.length === 0 && (
          <text
            x={PAD_L + PLOT_W / 2}
            y={PAD_T + PLOT_H / 2}
            textAnchor="middle"
            fill="#64748B"
            fontSize={13}
          >
            No experiments have non-null values for both selected axes.
          </text>
        )}

        {/* Regression badge top-right inside plot */}
        {showRegression && regression && (
          <g transform={`translate(${PAD_L + 10}, ${PAD_T + 10})`}>
            <rect
              x={0}
              y={0}
              width={168}
              height={22}
              rx={4}
              fill="rgba(255,255,255,0.92)"
              stroke="#BFDBFE"
            />
            <text
              x={8}
              y={14.5}
              fill="#1E40AF"
              fontSize={11}
              fontWeight={600}
              fontFamily="JetBrains Mono, monospace"
            >
              OLS Fit R² = {regression.rSquared.toFixed(3)} (n={points.length})
            </text>
          </g>
        )}

        {/* Axis Titles */}
        <text
          x={PAD_L + PLOT_W / 2}
          y={SVG_H - 12}
          textAnchor="middle"
          fill="#020D4C"
          fontSize={12}
          fontWeight={600}
        >
          {xLabel}
          {xUnit ? ` (${xUnit})` : ''}
        </text>
        <text
          x={18}
          y={PAD_T + PLOT_H / 2}
          textAnchor="middle"
          fill="#020D4C"
          fontSize={12}
          fontWeight={600}
          transform={`rotate(-90 18 ${PAD_T + PLOT_H / 2})`}
        >
          {yLabel}
          {yUnit ? ` (${yUnit})` : ''}
        </text>
      </svg>

      {/* Hover Tooltip */}
      {tooltip && (
        <div
          className="chart-tooltip"
          style={{
            left: `${Math.min(Math.max((tooltip.pxX / SVG_W) * 100, 12), 68)}%`,
            top: `${Math.min(Math.max((tooltip.pxY / SVG_H) * 100 - 18, 4), 68)}%`,
          }}
        >
          <div style={{ fontWeight: 700, marginBottom: 2 }}>{tooltip.title}</div>
          <div style={{ color: '#CBD5E1', marginBottom: 4 }}>{tooltip.subtitle}</div>
          <div className="mono">{tooltip.xVal}</div>
          <div className="mono">{tooltip.yVal}</div>
          <div style={{ color: '#93C5FD', marginTop: 4, fontSize: 11 }}>{tooltip.extra}</div>
        </div>
      )}

      {/* Legend */}
      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-dot" style={{ background: '#059669' }} />
          All Specs Met
        </span>
        <span className="legend-item">
          <span className="legend-dot" style={{ background: '#D97706' }} />
          Plotted Specs Met (Other Miss)
        </span>
        <span className="legend-item">
          <span className="legend-dot" style={{ background: '#DC2626' }} />
          Out-of-Spec
        </span>
        {showSuggestions && (
          <span className="legend-item">
            <span
              className="legend-swatch"
              style={{ background: '#DBEAFE', border: '1.5px solid #1D4ED8' }}
            />
            ML Candidates (±1σ GP Error Bars)
          </span>
        )}
        {specBox && (
          <span className="legend-item">
            <span
              className="legend-swatch"
              style={{ background: 'rgba(5, 150, 105, 0.16)', border: '1px dashed #059669' }}
            />
            Target Spec Region
          </span>
        )}
        {showRegression && regression && (
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#1D4ED8', height: 3 }} />
            OLS Linear Fit
          </span>
        )}
        {showSpc && regression && (
          <span className="legend-item">
            <span className="legend-swatch" style={{ background: '#D97706', height: 3 }} />
            3σ SPC Limits
          </span>
        )}
      </div>
    </div>
  );
}
