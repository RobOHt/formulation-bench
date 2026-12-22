import { useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Code2,
  Copy,
  FileSpreadsheet,
  Info,
  LineChart,
  Upload,
} from 'lucide-react';
import { getInstrumentSamples, parseInstrumentExport } from '../engine';
import type {
  CurveSeries,
  ExperimentRecord,
  InstrumentParseResult,
  InstrumentSamplePreset,
  ProjectDataset,
} from '../engine';

interface UploaderTabProps {
  projects: ProjectDataset[];
  project: ProjectDataset;
  onSelectProject: (projectId: string) => void;
  onCommitRows: (
    projectId: string,
    matchedUpdates: Array<{
      experimentId: string;
      outputs: Record<string, number | null>;
      note?: string;
    }>,
    newExperiments: ExperimentRecord[]
  ) => void;
}

type DelimiterChoice = 'auto' | ',' | ';' | '\t' | '|';

const DELIM_NAMES: Record<Exclude<DelimiterChoice, 'auto'>, string> = {
  ',': 'comma',
  ';': 'semicolon',
  '\t': 'tab',
  '|': 'pipe',
};

function parseWithDelimiterChoice(
  rawText: string,
  project: ProjectDataset,
  choice: DelimiterChoice
): InstrumentParseResult {
  const autoRes = parseInstrumentExport(rawText, project);
  if (choice === 'auto' || autoRes.delimiter === choice) {
    return autoRes;
  }

  const lines = rawText.replace(/\r\n/g, '\n').replace(/\r/g, '\n').split('\n');
  const dataLines = lines.filter((l) => {
    const t = l.trim();
    return t.length > 0 && !t.startsWith('#') && !t.startsWith('//');
  });
  const headerLine = dataLines[0] ?? '';
  const forcedCols = headerLine.split(choice).map((c) => c.trim());

  if (forcedCols.length <= 1) {
    const dName = DELIM_NAMES[choice];
    return {
      ...autoRes,
      delimiter: choice,
      delimiterName: `${dName} (forced)`,
      singleChannelAvoided: false,
      columns: headerLine
        ? [
            {
              rawHeader: headerLine,
              index: 0,
              detectedType: 'text',
              mappedFieldId: null,
              mappedFieldLabel: null,
              confidence: 0,
              detectedUnit: null,
              censoredCount: 0,
              euroDecimalCount: 0,
              nullCount: 0,
              sampleValues: dataLines.slice(1, 4),
            },
          ]
        : [],
      rows: [],
      curves: [],
      warnings: [
        {
          code: 'FORCED_SINGLE_CHANNEL_ERROR',
          severity: 'error',
          message: `Forced ${dName} delimiter yielded only 1 column on header row ("single-channel error"). Switch back to Auto-Detect (${autoRes.delimiterName}) to parse all ${autoRes.columns.length} channels cleanly.`,
        },
      ],
      parserSpec: {
        ...autoRes.parserSpec,
        delimiter: choice,
      },
    };
  }

  // Re-delimit with tab so the engine parses columns using the user's chosen delimiter
  const rewritten = lines
    .map((line) => {
      const t = line.trim();
      if (!t || t.startsWith('#') || t.startsWith('//')) return line;
      return line.split(choice).join('\t');
    })
    .join('\n');
  const reparsed = parseInstrumentExport(rewritten, project);
  return {
    ...reparsed,
    delimiter: choice,
    delimiterName: `${DELIM_NAMES[choice]} (override)`,
    parserSpec: {
      ...reparsed.parserSpec,
      delimiter: choice,
    },
  };
}

const CURVE_COLORS = ['#1D4ED8', '#059669', '#D97706', '#DC2626', '#020D4C', '#7C3AED'];

function CurvePreviewSvg({ curves }: { curves: CurveSeries[] }) {
  const width = 700;
  const height = 270;
  const padL = 64;
  const padR = 24;
  const padT = 20;
  const padB = 44;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const { minX, maxX, minY, maxY, xLabel, yLabel } = useMemo(() => {
    const xs: number[] = [];
    const ys: number[] = [];
    for (const series of curves) {
      for (const pt of series.points) {
        if (Number.isFinite(pt.x) && Number.isFinite(pt.y)) {
          xs.push(pt.x);
          ys.push(pt.y);
        }
      }
    }
    const loX = xs.length ? Math.min(...xs) : 0;
    const hiX = xs.length ? Math.max(...xs) : 10;
    const loY = ys.length ? Math.min(...ys) : 0;
    const hiY = ys.length ? Math.max(...ys) : 100;
    const padXVal = (hiX - loX) * 0.05 || 1;
    const padYVal = (hiY - loY) * 0.1 || 1;
    return {
      minX: loX - padXVal,
      maxX: hiX + padXVal,
      minY: loY - padYVal,
      maxY: hiY + padYVal,
      xLabel: curves[0]?.xLabel ?? 'X',
      yLabel: curves[0]?.yLabel ?? 'Y',
    };
  }, [curves]);

  const toX = (x: number) => padL + ((x - minX) / (maxX - minX || 1)) * plotW;
  const toY = (y: number) => padT + plotH - ((y - minY) / (maxY - minY || 1)) * plotH;

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => minX + f * (maxX - minX));
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((f) => minY + f * (maxY - minY));

  return (
    <div className="chart-container">
      <svg
        className="chart-svg"
        viewBox={`0 0 ${width} ${height}`}
        role="img"
        aria-label={`Instrument curve preview: ${yLabel} vs ${xLabel}`}
      >
        <rect
          x={padL}
          y={padT}
          width={plotW}
          height={plotH}
          fill="#F8FAFC"
          stroke="#CBD5E1"
        />

        {xTicks.map((t, i) => {
          const cx = toX(t);
          return (
            <g key={`cx-${i}`}>
              <line x1={cx} y1={padT} x2={cx} y2={padT + plotH} stroke="#E2E8F0" />
              <text
                x={cx}
                y={padT + plotH + 16}
                textAnchor="middle"
                fill="#475569"
                fontSize={10.5}
                fontFamily="JetBrains Mono, monospace"
              >
                {Math.abs(t) >= 100 ? t.toFixed(0) : t.toFixed(2)}
              </text>
            </g>
          );
        })}

        {yTicks.map((t, i) => {
          const cy = toY(t);
          return (
            <g key={`cy-${i}`}>
              <line x1={padL} y1={cy} x2={padL + plotW} y2={cy} stroke="#E2E8F0" />
              <text
                x={padL - 8}
                y={cy + 3.5}
                textAnchor="end"
                fill="#475569"
                fontSize={10.5}
                fontFamily="JetBrains Mono, monospace"
              >
                {Math.abs(t) >= 100 ? t.toFixed(0) : t.toFixed(1)}
              </text>
            </g>
          );
        })}

        {curves.map((series, idx) => {
          const color = CURVE_COLORS[idx % CURVE_COLORS.length];
          const sorted = [...series.points].sort((a, b) => a.x - b.x);
          const poly = sorted.map((p) => `${toX(p.x).toFixed(1)},${toY(p.y).toFixed(1)}`).join(' ');
          return (
            <g key={series.experimentName}>
              <polyline
                fill="none"
                stroke={color}
                strokeWidth={2.2}
                points={poly}
              />
              {sorted.map((p, pi) => (
                <circle
                  key={`${series.experimentName}-${pi}`}
                  cx={toX(p.x)}
                  cy={toY(p.y)}
                  r={3.5}
                  fill={color}
                  stroke="#FFFFFF"
                  strokeWidth={1.2}
                />
              ))}
            </g>
          );
        })}

        <text
          x={padL + plotW / 2}
          y={height - 8}
          textAnchor="middle"
          fill="#020D4C"
          fontSize={11.5}
          fontWeight={600}
        >
          {xLabel}
        </text>
        <text
          x={16}
          y={padT + plotH / 2}
          textAnchor="middle"
          fill="#020D4C"
          fontSize={11.5}
          fontWeight={600}
          transform={`rotate(-90 16 ${padT + plotH / 2})`}
        >
          {yLabel}
        </text>
      </svg>

      <div className="chart-legend">
        {curves.map((series, idx) => (
          <span key={series.experimentName} className="legend-item mono">
            <span
              className="legend-dot"
              style={{ background: CURVE_COLORS[idx % CURVE_COLORS.length] }}
            />
            {series.experimentName} ({series.points.length} pts)
          </span>
        ))}
      </div>
    </div>
  );
}

export function UploaderTab({
  projects,
  project,
  onSelectProject,
  onCommitRows,
}: UploaderTabProps) {
  const samples = useMemo(() => getInstrumentSamples(), []);

  const [selectedSampleId, setSelectedSampleId] = useState<string>(
    () => samples[0]?.id ?? ''
  );
  const [rawText, setRawText] = useState<string>(() => samples[0]?.rawText ?? '');
  const [delimiterOverride, setDelimiterOverride] = useState<DelimiterChoice>('auto');
  const [columnOverrides, setColumnOverrides] = useState<Record<string, string | null>>({});
  const [specExpanded, setSpecExpanded] = useState<boolean>(false);
  const [copiedKey, setCopiedKey] = useState<'spec' | 'sdk' | null>(null);
  const [commitMessage, setCommitMessage] = useState<string | null>(null);

  const handleSelectSample = (sample: InstrumentSamplePreset) => {
    setSelectedSampleId(sample.id);
    setRawText(sample.rawText);
    setDelimiterOverride('auto');
    setColumnOverrides({});
    setCommitMessage(null);
    if (sample.projectId !== project.id && projects.some((p) => p.id === sample.projectId)) {
      onSelectProject(sample.projectId);
    }
  };

  const handleFileUpload = (file: File | null) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setSelectedSampleId('custom_upload');
        setRawText(reader.result);
        setColumnOverrides({});
        setCommitMessage(null);
      }
    };
    reader.readAsText(file);
  };

  const parseResult = useMemo(() => {
    return parseWithDelimiterChoice(rawText, project, delimiterOverride);
  }, [rawText, project, delimiterOverride]);

  // Available target fields for interactive column mapping overrides
  const targetOptions = useMemo(() => {
    const opts: Array<{ id: string; label: string; group: string }> = [
      { id: 'experiment_name', label: 'Experiment ID / Name', group: 'Identifier' },
    ];
    for (const out of project.outputs) {
      opts.push({
        id: out.id,
        label: `${out.label}${out.unit ? ` (${out.unit})` : ''}`,
        group: 'Measured Output',
      });
    }
    for (const pp of project.processParams) {
      opts.push({
        id: pp.id,
        label: `${pp.name}${pp.unit ? ` (${pp.unit})` : ''}`,
        group: 'Process Param',
      });
    }
    return opts;
  }, [project]);

  // Resolve effective column mappings with user overrides
  const effectiveColumns = useMemo(() => {
    return parseResult.columns.map((col) => {
      const hasOverride = Object.prototype.hasOwnProperty.call(columnOverrides, col.rawHeader);
      const effectiveFieldId = hasOverride ? columnOverrides[col.rawHeader] : col.mappedFieldId;
      const opt = targetOptions.find((o) => o.id === effectiveFieldId);
      return {
        ...col,
        effectiveFieldId,
        effectiveFieldLabel: opt?.label ?? (effectiveFieldId ? effectiveFieldId : 'Unmapped (Skip)'),
        isOverridden: hasOverride,
      };
    });
  }, [parseResult.columns, columnOverrides, targetOptions]);

  // Remap parsed row values according to any user column override
  const effectiveRows = useMemo(() => {
    const remapMap = new Map<string, string | null>();
    for (const col of effectiveColumns) {
      if (col.mappedFieldId && col.mappedFieldId !== 'experiment_name') {
        remapMap.set(col.mappedFieldId, col.effectiveFieldId);
      }
    }
    return parseResult.rows.map((row) => {
      const nextValues: Record<string, number | null> = {};
      for (const [origKey, val] of Object.entries(row.values)) {
        const destKey = remapMap.has(origKey) ? remapMap.get(origKey) : origKey;
        if (destKey && destKey !== 'experiment_name') {
          nextValues[destKey] = val;
        }
      }
      return {
        ...row,
        effectiveValues: nextValues,
      };
    });
  }, [parseResult.rows, effectiveColumns]);

  // Effective parser spec JSON reflecting any manual overrides
  const effectiveParserSpec = useMemo(() => {
    const nextMappings: Record<
      string,
      { targetField: string | null; type: string; unit: string | null }
    > = {};
    for (const col of effectiveColumns) {
      nextMappings[col.rawHeader] = {
        targetField: col.effectiveFieldId,
        type: col.detectedType,
        unit: col.detectedUnit,
      };
    }
    return {
      ...parseResult.parserSpec,
      columnMappings: nextMappings,
    };
  }, [parseResult.parserSpec, effectiveColumns]);

  const matchedCount = effectiveRows.filter((r) => r.matchedExperimentId !== null).length;
  const newCount = effectiveRows.length - matchedCount;

  const activeNumericFieldIds = useMemo(() => {
    const ids = new Set<string>();
    for (const col of effectiveColumns) {
      if (
        col.effectiveFieldId &&
        col.effectiveFieldId !== 'experiment_name' &&
        (col.detectedType === 'numeric' || col.detectedType === 'curve_y')
      ) {
        ids.add(col.effectiveFieldId);
      }
    }
    for (const row of effectiveRows) {
      for (const k of Object.keys(row.effectiveValues)) {
        ids.add(k);
      }
    }
    return Array.from(ids);
  }, [effectiveColumns, effectiveRows]);

  const handleCommit = () => {
    if (effectiveRows.length === 0) return;

    const matchedUpdates: Array<{
      experimentId: string;
      outputs: Record<string, number | null>;
      note?: string;
    }> = [];
    const newExperiments: ExperimentRecord[] = [];
    const today = new Date().toISOString().slice(0, 10);
    const baselineExp = project.experiments[0];

    const seenNewIds = new Set(project.experiments.map((e) => e.id));

    const newByName = new Map<string, ExperimentRecord>();

    effectiveRows.forEach((row, idx) => {
      if (row.matchedExperimentId) {
        matchedUpdates.push({
          experimentId: row.matchedExperimentId,
          outputs: row.effectiveValues,
          note: `Imported via ANYinstrument (${parseResult.delimiterName})`,
        });
      } else {
        const cleanName = row.experimentName.trim() || `IMP-${String(idx + 1).padStart(2, '0')}`;
        const existingNew = newByName.get(cleanName);
        if (existingNew) {
          for (const out of project.outputs) {
            const v = row.effectiveValues[out.id];
            if (v !== null && v !== undefined) {
              existingNew.outputs[out.id] = v;
            }
          }
          return;
        }

        let newId = cleanName;
        if (seenNewIds.has(newId)) {
          newId = `${newId}-IMP${idx + 1}`;
        }
        seenNewIds.add(newId);

        const defaultIngredients: Record<string, number | null> = {};
        for (const ing of project.ingredients) {
          defaultIngredients[ing.id] = baselineExp?.ingredients[ing.id] ?? ing.minWt;
        }
        const defaultProcess: Record<string, number> = {};
        for (const pp of project.processParams) {
          defaultProcess[pp.id] = pp.defaultValue;
        }
        const outputs: Record<string, number | null> = {};
        for (const out of project.outputs) {
          outputs[out.id] = row.effectiveValues[out.id] ?? null;
        }

        const created: ExperimentRecord = {
          id: newId,
          name: cleanName,
          stage: 'Imported',
          createdBy: 'Instrument Uploader',
          createdAt: today,
          ingredients: defaultIngredients,
          processParams: defaultProcess,
          outputs,
          notes: `Imported from ${parseResult.delimiterName} instrument file (row ${row.rowNumber})`,
        };
        newByName.set(cleanName, created);
        newExperiments.push(created);
      }
    });

    onCommitRows(project.id, matchedUpdates, newExperiments);
    setCommitMessage(
      `Committed ${effectiveRows.length} instrument row(s) to ${project.name}: ${matchedUpdates.length} existing experiment(s) updated, ${newExperiments.length} new experiment(s) created.`
    );
  };

  const handleCopy = (key: 'spec' | 'sdk', content: string) => {
    if (navigator.clipboard) {
      void navigator.clipboard.writeText(content);
      setCopiedKey(key);
      window.setTimeout(() => setCopiedKey(null), 1800);
    }
  };

  return (
    <div className="stack-lg">
      {/* Sample Presets + File Upload + Delimiter Override */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <FileSpreadsheet size={16} />
              ANYinstrument Automated Lab File Uploader &amp; Schema Inference
            </h2>
            <p className="panel-subtitle">
              Deterministic delimiter sniffing, European decimal normalization, censored-value
              handling (&lt;LOD), and multi-point curve extraction.
            </p>
          </div>
          <div className="row-wrap">
            <label className="file-input-label">
              <Upload size={13} />
              Load Local .csv / .tsv / .txt
              <input
                type="file"
                accept=".csv,.tsv,.txt"
                className="sr-only"
                onChange={(e) => handleFileUpload(e.target.files?.[0] ?? null)}
              />
            </label>

            <label className="field-label">
              <span>Delimiter</span>
              <select
                className="select select-sm mono"
                value={delimiterOverride}
                onChange={(e) => setDelimiterOverride(e.target.value as DelimiterChoice)}
              >
                <option value="auto">Auto-Detect</option>
                <option value=",">Comma (,)</option>
                <option value=";">Semicolon (;)</option>
                <option value={'\t'}>Tab (\t)</option>
                <option value="|">Pipe (|)</option>
              </select>
            </label>
          </div>
        </div>

        <div className="panel-body stack-md">
          <div>
            <div style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 8 }}>
              Sample Instrument Export Presets
            </div>
            <div className="chip-list">
              {samples.map((sample) => (
                <button
                  key={sample.id}
                  type="button"
                  className={`chip ${selectedSampleId === sample.id ? 'active' : ''}`}
                  onClick={() => handleSelectSample(sample)}
                  title={sample.description}
                >
                  <span>{sample.name}</span>
                  <span style={{ opacity: 0.72, fontSize: 11 }}>({sample.instrument})</span>
                </button>
              ))}
            </div>
          </div>

          <div>
            <div className="row-between" style={{ marginBottom: 6 }}>
              <label
                htmlFor="raw-instrument-textarea"
                style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-secondary)' }}
              >
                Raw Instrument Export Payload (Editable)
              </label>
              <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                {rawText.split(/\r?\n/).length} lines · Target Project: {project.name}
              </span>
            </div>
            <textarea
              id="raw-instrument-textarea"
              className="textarea mono"
              rows={7}
              value={rawText}
              onChange={(e) => {
                setRawText(e.target.value);
                setCommitMessage(null);
              }}
              spellCheck={false}
            />
          </div>
        </div>
      </section>

      {/* Deterministic Inference Diagnostics Banner */}
      <section className="panel">
        <div className="panel-body-tight stack-sm">
          <div className="row-between">
            <div className="row-wrap">
              <span className="badge badge-navy">
                Delimiter: <span className="mono">{parseResult.delimiterName}</span>
              </span>
              {parseResult.singleChannelAvoided && (
                <span className="badge badge-pass">
                  <CheckCircle2 size={12} />
                  Single-Channel Error Avoided
                </span>
              )}
              <span className="badge badge-info">
                Decimal:{' '}
                <span className="mono">
                  {parseResult.decimalSeparator === ',' ? 'European (",")' : 'Standard (".")'}
                </span>
              </span>
              <span className="badge badge-neutral">
                Preamble Skipped: <span className="mono">{parseResult.preambleLines.length}</span>{' '}
                line(s)
              </span>
              <span className="badge badge-neutral">
                Header Row: <span className="mono">#{parseResult.headerRowIndex + 1}</span>
              </span>
              {parseResult.curves.length > 0 && (
                <span className="badge badge-navy">
                  <LineChart size={12} />
                  {parseResult.curves.length} Curve Series Extracted
                </span>
              )}
            </div>

            <button
              type="button"
              className="btn btn-primary"
              disabled={effectiveRows.length === 0}
              onClick={handleCommit}
            >
              <CheckCircle2 size={15} />
              Commit Measurements to Project ({effectiveRows.length} rows)
            </button>
          </div>

          {commitMessage && (
            <div className="banner banner-success" role="status">
              <div className="banner-content">
                <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                <span>{commitMessage}</span>
              </div>
            </div>
          )}

          {parseResult.warnings.length > 0 && (
            <div className="stack-sm" style={{ gap: 6 }}>
              {parseResult.warnings.map((w, idx) => (
                <div
                  key={`${w.code}-${idx}`}
                  className={`banner ${
                    w.severity === 'error'
                      ? 'banner-error'
                      : w.severity === 'warning'
                        ? 'banner-warning'
                        : 'banner-info'
                  }`}
                  style={{ padding: '8px 12px', fontSize: 12.5 }}
                >
                  <div className="banner-content">
                    {w.severity === 'info' ? (
                      <Info size={14} style={{ flexShrink: 0, marginTop: 2 }} />
                    ) : (
                      <AlertTriangle size={14} style={{ flexShrink: 0, marginTop: 2 }} />
                    )}
                    <span>
                      <strong className="mono">[{w.code}]</strong> {w.message}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </section>

      {/* Column Mapping & Type Inference Table */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h3 className="panel-title">Column Schema &amp; Field Mapping</h3>
            <p className="panel-subtitle">
              Override any inferred Uncountable output/parameter mapping interactively before
              committing measurements.
            </p>
          </div>
          <span className="badge badge-neutral mono">
            {effectiveColumns.length} detected column(s)
          </span>
        </div>

        <div className="table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th>Raw Header</th>
                <th>Inferred Type</th>
                <th>Mapped Uncountable Field</th>
                <th>Confidence</th>
                <th>Unit / Anomalies</th>
                <th>Sample Values</th>
              </tr>
            </thead>
            <tbody>
              {effectiveColumns.map((col) => {
                const confPct = Math.round(col.confidence * 100);
                return (
                  <tr key={`${col.index}-${col.rawHeader}`}>
                    <td className="mono" style={{ fontWeight: 600, color: 'var(--navy-900)' }}>
                      {col.rawHeader}
                    </td>
                    <td>
                      <span
                        className={`badge ${
                          col.detectedType === 'identifier'
                            ? 'badge-navy'
                            : col.detectedType === 'numeric'
                              ? 'badge-info'
                              : col.detectedType === 'curve_x' || col.detectedType === 'curve_y'
                                ? 'badge-pass'
                                : 'badge-neutral'
                        } mono`}
                      >
                        {col.detectedType}
                      </span>
                    </td>
                    <td>
                      <select
                        className="select select-sm"
                        aria-label={`Mapped field for ${col.rawHeader}`}
                        value={col.effectiveFieldId ?? ''}
                        onChange={(e) => {
                          const v = e.target.value === '' ? null : e.target.value;
                          setColumnOverrides((prev) => ({ ...prev, [col.rawHeader]: v }));
                        }}
                      >
                        <option value="">-- Unmapped (Skip) --</option>
                        {targetOptions.map((opt) => (
                          <option key={opt.id} value={opt.id}>
                            [{opt.group}] {opt.label}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td style={{ minWidth: 115 }}>
                      <div className="gauge-row">
                        <div className="gauge-meta mono" style={{ fontSize: 11 }}>
                          <span>{confPct}%</span>
                          {col.isOverridden && (
                            <span style={{ color: 'var(--blue-600)' }}>Manual</span>
                          )}
                        </div>
                        <div className="gauge-track">
                          <div
                            className={`gauge-fill ${
                              confPct >= 80 ? 'ok' : confPct >= 50 ? 'warn' : 'danger'
                            }`}
                            style={{ width: `${confPct}%` }}
                          />
                        </div>
                      </div>
                    </td>
                    <td>
                      <div className="row-wrap" style={{ gap: 4 }}>
                        {col.detectedUnit && (
                          <span className="badge badge-neutral mono">{col.detectedUnit}</span>
                        )}
                        {col.euroDecimalCount > 0 && (
                          <span className="badge badge-info mono">
                            Euro , ({col.euroDecimalCount})
                          </span>
                        )}
                        {col.censoredCount > 0 && (
                          <span className="badge badge-warn mono">
                            &lt;LOD ({col.censoredCount})
                          </span>
                        )}
                        {col.nullCount > 0 && (
                          <span className="badge badge-neutral mono">Null ({col.nullCount})</span>
                        )}
                        {!col.detectedUnit &&
                          col.euroDecimalCount === 0 &&
                          col.censoredCount === 0 &&
                          col.nullCount === 0 && (
                            <span style={{ color: 'var(--text-muted)', fontSize: 11.5 }}>Clean</span>
                          )}
                      </div>
                    </td>
                    <td className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                      {col.sampleValues.slice(0, 3).join(', ')}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Inline Curve Preview Chart (when curve data present) */}
      {parseResult.curves.length > 0 && (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h3 className="panel-title">
                <LineChart size={15} />
                Extracted Instrument Curve Preview
              </h3>
              <p className="panel-subtitle">
                Multi-point curve series grouped by experiment identifier (e.g., rheometer frequency
                sweep / viscosity profile).
              </p>
            </div>
            <span className="badge badge-pass mono">
              {parseResult.curves.length} curve(s) ready
            </span>
          </div>
          <div className="panel-body">
            <CurvePreviewSvg curves={parseResult.curves} />
          </div>
        </section>
      )}

      {/* Parsed Rows Preview Table */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h3 className="panel-title">Parsed Rows Preview</h3>
            <p className="panel-subtitle">
              Shows exact experiment linkage before committing measurements to the active project.
            </p>
          </div>
          <div className="row-wrap">
            <span className="badge badge-pass mono">{matchedCount} Matched Existing</span>
            <span className="badge badge-info mono">{newCount} New to Create</span>
          </div>
        </div>

        <div className="table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th className="num-col">Row</th>
                <th>Sample / Experiment ID</th>
                <th>Linkage</th>
                {activeNumericFieldIds.map((fid) => {
                  const opt = targetOptions.find((o) => o.id === fid);
                  return (
                    <th key={fid} className="num-col">
                      {opt ? opt.label : fid}
                    </th>
                  );
                })}
                <th>Row Warnings</th>
              </tr>
            </thead>
            <tbody>
              {effectiveRows.map((row) => (
                <tr key={`${row.rowNumber}-${row.experimentName}`}>
                  <td className="num-col mono" style={{ color: 'var(--text-muted)' }}>
                    {row.rowNumber}
                  </td>
                  <td className="mono" style={{ fontWeight: 600, color: 'var(--navy-900)' }}>
                    {row.experimentName}
                  </td>
                  <td>
                    {row.matchedExperimentId ? (
                      <span className="badge badge-pass mono">
                        Merge -&gt; {row.matchedExperimentId}
                      </span>
                    ) : (
                      <span className="badge badge-info">Create New (Imported)</span>
                    )}
                  </td>
                  {activeNumericFieldIds.map((fid) => {
                    const val = row.effectiveValues[fid];
                    const censored = row.censoredFlags[fid];
                    return (
                      <td key={fid} className="num-col mono">
                        {val === null || val === undefined ? (
                          <span style={{ color: 'var(--text-muted)' }}>—</span>
                        ) : (
                          <span>
                            {val.toFixed(3).replace(/\.?0+$/, '')}
                            {censored && (
                              <span
                                className="badge badge-warn"
                                style={{ marginLeft: 5, fontSize: 10 }}
                                title={`Censored raw token: ${censored}`}
                              >
                                {censored}
                              </span>
                            )}
                          </span>
                        )}
                      </td>
                    );
                  })}
                  <td>
                    {row.warnings.length > 0 ? (
                      <span className="badge badge-warn">{row.warnings.join('; ')}</span>
                    ) : (
                      <span style={{ color: 'var(--text-muted)', fontSize: 11.5 }}>OK</span>
                    )}
                  </td>
                </tr>
              ))}
              {effectiveRows.length === 0 && (
                <tr>
                  <td
                    colSpan={4 + activeNumericFieldIds.length}
                    style={{ textAlign: 'center', padding: 20, color: 'var(--text-muted)' }}
                  >
                    No parseable data rows detected. Check delimiter or raw payload above.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Expandable Immutable Parser Spec JSON & UncountablePythonSDK Snippet */}
      <section className="panel">
        <div
          className="panel-header row-clickable"
          style={{ cursor: 'pointer' }}
          onClick={() => setSpecExpanded((v) => !v)}
        >
          <div className="row-wrap">
            {specExpanded ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
            <Code2 size={15} />
            <h3 className="panel-title">
              Immutable Parser Spec JSON &amp; UncountablePythonSDK invoke_uploader Snippet
            </h3>
          </div>
          <span className="badge badge-navy mono">
            Spec v{parseResult.parserSpec.version}
          </span>
        </div>

        {specExpanded && (
          <div className="panel-body grid-2">
            <div className="code-card">
              <div className="code-header">
                <span>Deterministic Parser Spec (JSON)</span>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() =>
                    handleCopy('spec', JSON.stringify(effectiveParserSpec, null, 2))
                  }
                >
                  {copiedKey === 'spec' ? <Check size={12} /> : <Copy size={12} />}
                  {copiedKey === 'spec' ? 'Copied' : 'Copy JSON'}
                </button>
              </div>
              <pre className="code-pre" style={{ maxHeight: 300 }}>
                {JSON.stringify(effectiveParserSpec, null, 2)}
              </pre>
            </div>

            <div className="code-card">
              <div className="code-header">
                <span>UncountablePythonSDK — invoke_uploader()</span>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={() => handleCopy('sdk', parseResult.sdkSnippet)}
                >
                  {copiedKey === 'sdk' ? <Check size={12} /> : <Copy size={12} />}
                  {copiedKey === 'sdk' ? 'Copied' : 'Copy Python'}
                </button>
              </div>
              <pre className="code-pre" style={{ maxHeight: 300 }}>
                {parseResult.sdkSnippet}
              </pre>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
