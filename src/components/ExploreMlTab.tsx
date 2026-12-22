import { useEffect, useMemo, useState } from 'react';
import {
  Activity,
  ArrowRight,
  Beaker,
  CheckCircle2,
  FlaskConical,
  RefreshCw,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import {
  computeRegressionAndSpc,
  evaluateProjectCalculations,
  evaluateSpecStatus,
  formatSpecTarget,
  runBayesianSuggest,
  simulateLabMeasurements,
} from '../engine';
import type {
  ExperimentRecord,
  FormulaEvalResult,
  ProjectDataset,
  ProjectSpec,
  SuggestedCandidate,
} from '../engine';
import {
  ScatterPlotSvg,
  type ScatterExperimentPoint,
  type ScatterSuggestionPoint,
} from './ScatterPlotSvg';

interface ExploreMlTabProps {
  project: ProjectDataset;
  onAddExperiment: (experiment: ExperimentRecord, switchToRecipe?: boolean) => void;
  onJumpToExperiment: (experimentId: string) => void;
  onNotify: (kind: 'success' | 'info' | 'warning', text: string) => void;
}

interface AxisOption {
  key: string;
  label: string;
  unit: string;
  source: 'calculation' | 'output';
}

function toCalcMap(
  raw: Record<string, FormulaEvalResult> | FormulaEvalResult[]
): Record<string, FormulaEvalResult> {
  if (Array.isArray(raw)) {
    const out: Record<string, FormulaEvalResult> = {};
    for (const r of raw) out[r.calcId] = r;
    return out;
  }
  return raw;
}

function pickDefaultAxes(project: ProjectDataset): { xKey: string; yKey: string } {
  const hasPcr = project.calculations.some((c) => c.id === 'pcr_pct');
  const hasDart = project.outputs.some((o) => o.id === 'dart_impact');
  if (hasPcr && hasDart) {
    return { xKey: 'pcr_pct', yKey: 'dart_impact' };
  }
  const firstCalc =
    project.calculations.find((c) => c.id !== 'total_wt') ?? project.calculations[0];
  const firstOut = project.outputs[0];
  return {
    xKey: firstCalc?.id ?? firstOut?.id ?? '',
    yKey: firstOut?.id ?? firstCalc?.id ?? '',
  };
}

export function ExploreMlTab({
  project,
  onAddExperiment,
  onJumpToExperiment,
  onNotify,
}: ExploreMlTabProps) {
  const axisOptions = useMemo<AxisOption[]>(() => {
    const list: AxisOption[] = [];
    for (const calc of project.calculations) {
      list.push({
        key: calc.id,
        label: calc.label,
        unit: calc.unit,
        source: 'calculation',
      });
    }
    for (const out of project.outputs) {
      list.push({
        key: out.id,
        label: out.label,
        unit: out.unit,
        source: 'output',
      });
    }
    return list;
  }, [project]);

  const [xAxisKey, setXAxisKey] = useState<string>(() => pickDefaultAxes(project).xKey);
  const [yAxisKey, setYAxisKey] = useState<string>(() => pickDefaultAxes(project).yKey);
  const [primaryOutputId, setPrimaryOutputId] = useState<string>(
    () => project.outputs[0]?.id ?? ''
  );
  const [showRegression, setShowRegression] = useState<boolean>(true);
  const [showSpc, setShowSpc] = useState<boolean>(true);
  const [showSuggestions, setShowSuggestions] = useState<boolean>(true);
  const [retrainNonce, setRetrainNonce] = useState<number>(0);
  const [lastLoopBanner, setLastLoopBanner] = useState<string | null>(null);

  useEffect(() => {
    const defaults = pickDefaultAxes(project);
    setXAxisKey(defaults.xKey);
    setYAxisKey(defaults.yKey);
    setPrimaryOutputId(project.outputs[0]?.id ?? '');
    setLastLoopBanner(null);
  }, [project.id]);

  // Run RBF Gaussian Process Bayesian Suggest (recomputes whenever project experiments or target change)
  const mlResult = useMemo(() => {
    return runBayesianSuggest(project, {
      primaryOutputId: primaryOutputId || undefined,
      seed: 42 + retrainNonce * 17,
    });
  }, [project, primaryOutputId, retrainNonce]);

  const xAxisMeta = useMemo(
    () => axisOptions.find((a) => a.key === xAxisKey) ?? axisOptions[0],
    [axisOptions, xAxisKey]
  );
  const yAxisMeta = useMemo(
    () => axisOptions.find((a) => a.key === yAxisKey) ?? axisOptions[axisOptions.length - 1],
    [axisOptions, yAxisKey]
  );

  const specByKey = useMemo(() => {
    const map: Record<string, ProjectSpec> = {};
    for (const s of project.specs) {
      map[s.key] = s;
    }
    return map;
  }, [project.specs]);

  const xSpec = xAxisMeta ? specByKey[xAxisMeta.key] ?? null : null;
  const ySpec = yAxisMeta ? specByKey[yAxisMeta.key] ?? null : null;

  // Build scatter points for all experiments
  const scatterPoints = useMemo<ScatterExperimentPoint[]>(() => {
    if (!xAxisMeta || !yAxisMeta) return [];
    const pts: ScatterExperimentPoint[] = [];

    for (const exp of project.experiments) {
      const calcMap = toCalcMap(evaluateProjectCalculations(project, exp));
      const xVal =
        xAxisMeta.source === 'calculation'
          ? (calcMap[xAxisMeta.key]?.value ?? null)
          : (exp.outputs[xAxisMeta.key] ?? null);
      const yVal =
        yAxisMeta.source === 'calculation'
          ? (calcMap[yAxisMeta.key]?.value ?? null)
          : (exp.outputs[yAxisMeta.key] ?? null);

      if (xVal === null || yVal === null || !Number.isFinite(xVal) || !Number.isFinite(yVal)) {
        continue;
      }

      let meetsAll = true;
      for (const spec of project.specs) {
        const sv =
          spec.source === 'calculation'
            ? (calcMap[spec.key]?.value ?? null)
            : (exp.outputs[spec.key] ?? null);
        if (evaluateSpecStatus(spec, sv) !== 'pass') {
          meetsAll = false;
          break;
        }
      }

      const xPass = !xSpec || evaluateSpecStatus(xSpec, xVal) === 'pass';
      const yPass = !ySpec || evaluateSpecStatus(ySpec, yVal) === 'pass';

      pts.push({
        id: exp.id,
        name: exp.name,
        stage: exp.stage,
        x: xVal,
        y: yVal,
        meetsAllSpecs: meetsAll,
        meetsAxisSpecs: xPass && yPass,
      });
    }
    return pts;
  }, [project, xAxisMeta, yAxisMeta, xSpec, ySpec]);

  const regression = useMemo(() => {
    if (scatterPoints.length < 2) return null;
    return computeRegressionAndSpc(scatterPoints.map((p) => ({ x: p.x, y: p.y })));
  }, [scatterPoints]);

  // Build ML suggestion points with +/- 1 sigma error bars
  const suggestionPoints = useMemo<ScatterSuggestionPoint[]>(() => {
    if (!xAxisMeta || !yAxisMeta) return [];
    const pts: ScatterSuggestionPoint[] = [];
    for (const s of mlResult.suggestions) {
      const xVal =
        xAxisMeta.source === 'calculation'
          ? (s.calculations[xAxisMeta.key] ?? null)
          : (s.predictions[xAxisMeta.key]?.mean ?? null);
      const yVal =
        yAxisMeta.source === 'calculation'
          ? (s.calculations[yAxisMeta.key] ?? null)
          : (s.predictions[yAxisMeta.key]?.mean ?? null);
      const yStd =
        yAxisMeta.source === 'output' ? (s.predictions[yAxisMeta.key]?.std ?? 0) : 0;

      if (xVal === null || yVal === null || !Number.isFinite(xVal) || !Number.isFinite(yVal)) {
        continue;
      }

      pts.push({
        id: s.id,
        label: s.label,
        strategy: s.strategy,
        x: xVal,
        y: yVal,
        yStd,
        jointFeasibilityProb: s.jointFeasibilityProb,
      });
    }
    return pts;
  }, [mlResult.suggestions, xAxisMeta, yAxisMeta]);

  const nextExperimentId = () => {
    const existingIds = new Set(project.experiments.map((e) => e.id));
    let n = project.experiments.length + 1;
    let candidate = `exp-ml-${String(n).padStart(2, '0')}`;
    while (existingIds.has(candidate)) {
      n += 1;
      candidate = `exp-ml-${String(n).padStart(2, '0')}`;
    }
    return candidate;
  };

  const handlePromoteToRecipe = (candidate: SuggestedCandidate) => {
    const newId = nextExperimentId();
    const today = new Date().toISOString().slice(0, 10);
    const emptyOutputs: Record<string, number | null> = {};
    for (const out of project.outputs) {
      emptyOutputs[out.id] = null;
    }
    const newExp: ExperimentRecord = {
      id: newId,
      name: `ML ${candidate.label} (${candidate.strategy})`,
      stage: 'Suggested',
      createdBy: 'GP Bayesian Optimizer',
      createdAt: today,
      ingredients: { ...candidate.ingredients },
      processParams: { ...candidate.processParams },
      outputs: emptyOutputs,
      notes: `Promoted from ${candidate.label} · P(Specs)=${(candidate.jointFeasibilityProb * 100).toFixed(1)}%`,
    };
    onAddExperiment(newExp, true);
    onNotify(
      'success',
      `Promoted ML candidate ${candidate.label} as ${newId} and opened Enter Recipe & Solver.`
    );
  };

  const handleSimulateLabAndRetrain = (candidate: SuggestedCandidate) => {
    const newId = nextExperimentId();
    const today = new Date().toISOString().slice(0, 10);
    const simulated = simulateLabMeasurements(
      project,
      candidate.ingredients,
      candidate.processParams
    );

    const measuredOutputs: Record<string, number | null> = {};
    for (const out of project.outputs) {
      measuredOutputs[out.id] = simulated[out.id] ?? null;
    }

    const newExp: ExperimentRecord = {
      id: newId,
      name: `Lab Run ${candidate.label} (Closed-Loop)`,
      stage: 'Validated',
      createdBy: 'Closed-Loop Lab Sim',
      createdAt: today,
      ingredients: { ...candidate.ingredients },
      processParams: { ...candidate.processParams },
      outputs: measuredOutputs,
      notes: `Simulated lab test of ${candidate.label} (${candidate.strategy})`,
    };

    onAddExperiment(newExp, false);
    setRetrainNonce((n) => n + 1);

    const summaryStr = project.outputs
      .map((o) => {
        const v = measuredOutputs[o.id];
        return `${o.label}=${v !== null ? v.toFixed(2) : '—'}${o.unit ? ` ${o.unit}` : ''}`;
      })
      .join(' · ');

    setLastLoopBanner(
      `Closed-loop lab run ${newId} recorded from ${candidate.label} (${summaryStr}) — GP surrogate models retrained on ${project.experiments.length + 1} experiments.`
    );
    onNotify(
      'success',
      `Simulated lab run ${newId} from ${candidate.label} and retrained Gaussian Process models.`
    );
  };

  const primaryOutputDef = project.outputs.find((o) => o.id === primaryOutputId) ?? project.outputs[0];

  return (
    <div className="stack-lg">
      {lastLoopBanner && (
        <div className="banner banner-success" role="status">
          <div className="banner-content">
            <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>{lastLoopBanner}</span>
          </div>
        </div>
      )}

      {/* Top Row: Interactive Explore Data Scatter Plot + GP Model Diagnostics */}
      <div className="split-layout">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">
                <TrendingUp size={16} />
                Explore Data — Interactive Spec &amp; Uncertainty Scatter Plot
              </h2>
              <p className="panel-subtitle">
                Shaded target specification zone, OLS regression fit, 3σ SPC control limits, and
                GP candidate ±1σ error bars. Click any experiment dot to open in Enter Recipe.
              </p>
            </div>
          </div>

          <div className="panel-body stack-md">
            <div className="row-between">
              <div className="row-wrap">
                <label className="field-label">
                  <span>X-Axis</span>
                  <select
                    className="select select-sm"
                    value={xAxisKey}
                    onChange={(e) => setXAxisKey(e.target.value)}
                  >
                    {axisOptions.map((opt) => (
                      <option key={opt.key} value={opt.key}>
                        {opt.label} {opt.unit ? `(${opt.unit})` : ''}
                      </option>
                    ))}
                  </select>
                </label>

                <label className="field-label">
                  <span>Y-Axis</span>
                  <select
                    className="select select-sm"
                    value={yAxisKey}
                    onChange={(e) => setYAxisKey(e.target.value)}
                  >
                    {axisOptions.map((opt) => (
                      <option key={opt.key} value={opt.key}>
                        {opt.label} {opt.unit ? `(${opt.unit})` : ''}
                      </option>
                    ))}
                  </select>
                </label>
              </div>

              <div className="row-wrap" style={{ gap: 6 }}>
                <label className="checkbox-pill">
                  <input
                    type="checkbox"
                    checked={showRegression}
                    onChange={(e) => setShowRegression(e.target.checked)}
                  />
                  <span>OLS Fit (R²)</span>
                </label>
                <label className="checkbox-pill">
                  <input
                    type="checkbox"
                    checked={showSpc}
                    onChange={(e) => setShowSpc(e.target.checked)}
                  />
                  <span>3σ SPC</span>
                </label>
                <label className="checkbox-pill">
                  <input
                    type="checkbox"
                    checked={showSuggestions}
                    onChange={(e) => setShowSuggestions(e.target.checked)}
                  />
                  <span>ML ±1σ</span>
                </label>
              </div>
            </div>

            <ScatterPlotSvg
              xLabel={xAxisMeta?.label ?? xAxisKey}
              xUnit={xAxisMeta?.unit ?? ''}
              yLabel={yAxisMeta?.label ?? yAxisKey}
              yUnit={yAxisMeta?.unit ?? ''}
              xSpec={xSpec}
              ySpec={ySpec}
              points={scatterPoints}
              suggestions={suggestionPoints}
              regression={regression}
              showRegression={showRegression}
              showSpc={showSpc}
              showSuggestions={showSuggestions}
              onSelectExperiment={onJumpToExperiment}
            />
          </div>
        </section>

        {/* Right Column: GP Model Diagnostics Table */}
        <section className="panel">
          <div className="panel-header panel-header-navy">
            <div>
              <h3 className="panel-title">
                <Activity size={15} />
                Gaussian Process Surrogate Diagnostics
              </h3>
            </div>
            <span className="badge badge-info mono">RBF Kernel · LOO-CV</span>
          </div>

          <div className="panel-body stack-md">
            <div className="row-between">
              <label className="field-label">
                <span>Primary Target</span>
                <select
                  className="select select-sm"
                  value={primaryOutputId}
                  onChange={(e) => setPrimaryOutputId(e.target.value)}
                >
                  {project.outputs.map((out) => (
                    <option key={out.id} value={out.id}>
                      {out.label} ({out.unit})
                    </option>
                  ))}
                </select>
              </label>

              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => setRetrainNonce((n) => n + 1)}
              >
                <RefreshCw size={13} />
                Re-run Bayesian Suggest
              </button>
            </div>

            <div className="banner banner-info" style={{ padding: '9px 12px' }}>
              <div className="banner-content">
                <Sparkles size={15} style={{ flexShrink: 0, marginTop: 2 }} />
                <div style={{ fontSize: 12 }}>
                  Best observed{' '}
                  <strong>{primaryOutputDef?.label ?? mlResult.primaryOutputId}</strong>:{' '}
                  <strong className="mono">
                    {mlResult.bestObservedValue !== null
                      ? `${mlResult.bestObservedValue.toFixed(2)} ${primaryOutputDef?.unit ?? ''}`
                      : '—'}
                  </strong>{' '}
                  {mlResult.bestObservedExpId && (
                    <span>
                      on <span className="mono">{mlResult.bestObservedExpId}</span>
                    </span>
                  )}
                </div>
              </div>
            </div>

            <div className="table-wrap">
              <table className="lab-table" style={{ minWidth: 360 }}>
                <thead>
                  <tr>
                    <th>Output Model</th>
                    <th className="num-col">n</th>
                    <th className="num-col">LOO RMSE</th>
                    <th className="num-col">LOO R²</th>
                    <th className="num-col">ℓ / σ</th>
                  </tr>
                </thead>
                <tbody>
                  {mlResult.models.map((m) => (
                    <tr key={m.outputId}>
                      <td style={{ fontWeight: 600, color: 'var(--navy-900)' }}>{m.label}</td>
                      <td className="num-col mono">{m.trainingCount}</td>
                      <td className="num-col mono">{m.looRmse.toFixed(3)}</td>
                      <td className="num-col">
                        <span
                          className={`badge mono ${
                            m.looR2 >= 0.65
                              ? 'badge-pass'
                              : m.looR2 >= 0.3
                                ? 'badge-warn'
                                : 'badge-miss'
                          }`}
                        >
                          {m.looR2.toFixed(3)}
                        </span>
                      </td>
                      <td className="num-col mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                        {m.lengthScale.toFixed(2)} / {m.noiseSigma.toFixed(3)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {regression && (
              <div className="mini-kv-grid">
                <div className="mini-kv">
                  <span className="mini-kv-label">Plotted Mean Y</span>
                  <span className="mini-kv-val mono">
                    {regression.meanY.toFixed(2)} {yAxisMeta?.unit ?? ''}
                  </span>
                </div>
                <div className="mini-kv">
                  <span className="mini-kv-label">Plotted Std Dev (σ)</span>
                  <span className="mini-kv-val mono">{regression.stdY.toFixed(2)}</span>
                </div>
                <div className="mini-kv">
                  <span className="mini-kv-label">SPC UCL (+3σ)</span>
                  <span className="mini-kv-val mono">{regression.ucl3Sigma.toFixed(2)}</span>
                </div>
                <div className="mini-kv">
                  <span className="mini-kv-label">SPC LCL (-3σ)</span>
                  <span className="mini-kv-val mono">{regression.lcl3Sigma.toFixed(2)}</span>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Suggested Formulations (Exploitation vs Exploration) Cards */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h3 className="panel-title">
              <Sparkles size={16} />
              Bayesian Suggested Formulations — Exploitation vs. Exploration
            </h3>
            <p className="panel-subtitle">
              Feasible simplex candidates (sum = 100.0 wt%) ranked by constrained Expected
              Improvement and joint multi-spec probability. Close the loop by promoting to Enter
              Recipe or simulating a lab test to retrain the GP live.
            </p>
          </div>
          <span className="badge badge-navy mono">
            {mlResult.suggestions.length} Candidates Ranked
          </span>
        </div>

        <div className="panel-body">
          <div className="candidate-grid">
            {mlResult.suggestions.map((cand) => {
              const probPct = Math.round(cand.jointFeasibilityProb * 100);
              const totalWt = Object.values(cand.ingredients).reduce((acc, v) => acc + v, 0);
              return (
                <article key={cand.id} className="candidate-card">
                  <div className="row-between">
                    <div className="row-wrap" style={{ gap: 7 }}>
                      <span
                        className="mono"
                        style={{ fontSize: 15, fontWeight: 700, color: 'var(--navy-900)' }}
                      >
                        {cand.label}
                      </span>
                      <span
                        className={`badge ${
                          cand.strategy === 'exploitation' ? 'badge-info' : 'badge-navy'
                        }`}
                      >
                        {cand.strategy === 'exploitation' ? 'Exploitation' : 'Exploration'}
                      </span>
                      <span
                        className={`badge ${cand.meetsCalcSpecs ? 'badge-pass' : 'badge-warn'}`}
                      >
                        {cand.meetsCalcSpecs ? 'Calc Specs Met' : 'Boundary Calc'}
                      </span>
                    </div>
                    <span className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
                      EI: <strong>{cand.expectedImprovement.toFixed(3)}</strong>
                    </span>
                  </div>

                  {/* P(All Specs Met) Bar */}
                  <div className="gauge-row">
                    <div className="gauge-meta">
                      <span style={{ fontWeight: 600, color: 'var(--text-secondary)' }}>
                        P(All Specs Met)
                      </span>
                      <span className="mono" style={{ fontWeight: 700, color: 'var(--navy-900)' }}>
                        {probPct}%
                      </span>
                    </div>
                    <div className="gauge-track">
                      <div
                        className={`gauge-fill ${
                          probPct >= 65 ? 'ok' : probPct >= 35 ? 'warn' : 'danger'
                        }`}
                        style={{ width: `${Math.max(4, Math.min(100, probPct))}%` }}
                      />
                    </div>
                  </div>

                  <p style={{ margin: 0, fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.45 }}>
                    {cand.rationale}
                  </p>

                  {/* Ingredient Breakdown */}
                  <div>
                    <div className="row-between" style={{ marginBottom: 5 }}>
                      <span style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--navy-900)' }}>
                        Ingredient Breakdown
                      </span>
                      <span className="badge badge-neutral mono">
                        Sum = {totalWt.toFixed(1)}%
                      </span>
                    </div>
                    <div className="mini-kv-grid">
                      {project.ingredients.map((ing) => {
                        const wt = cand.ingredients[ing.id] ?? 0;
                        return (
                          <div key={ing.id} className="mini-kv">
                            <span className="mini-kv-label" title={ing.name}>
                              {ing.name}
                            </span>
                            <span className="mini-kv-val mono">{wt.toFixed(2)} wt%</span>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Predicted Outputs with +/- 1 sigma & Spec Badges */}
                  <div>
                    <div
                      style={{
                        fontSize: 11.5,
                        fontWeight: 700,
                        color: 'var(--navy-900)',
                        marginBottom: 5,
                      }}
                    >
                      GP Predicted Outputs (μ ± 1σ)
                    </div>
                    <div className="stack-sm" style={{ gap: 5 }}>
                      {project.outputs.map((out) => {
                        const pred = cand.predictions[out.id];
                        if (!pred) return null;
                        const spec = specByKey[out.id];
                        const status = spec ? evaluateSpecStatus(spec, pred.mean) : null;
                        return (
                          <div
                            key={out.id}
                            className="row-between"
                            style={{
                              background: 'var(--bg-canvas)',
                              border: '1px solid var(--border)',
                              borderRadius: 5,
                              padding: '5px 9px',
                              fontSize: 12,
                            }}
                          >
                            <span style={{ fontWeight: 500 }}>{out.label}</span>
                            <div className="row-wrap" style={{ gap: 6 }}>
                              <span className="mono" style={{ fontWeight: 600 }}>
                                {pred.mean.toFixed(2)} ± {pred.std.toFixed(2)} {out.unit}
                              </span>
                              {spec && (
                                <span
                                  className={`badge ${
                                    status === 'pass' ? 'badge-pass' : 'badge-miss'
                                  }`}
                                  title={`Spec: ${formatSpecTarget(spec)} · P(spec)=${(pred.specProb * 100).toFixed(0)}%`}
                                >
                                  {status === 'pass' ? 'PASS' : 'RISK'} ({Math.round(pred.specProb * 100)}%)
                                </span>
                              )}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Closed-Loop Actions */}
                  <div className="row-wrap" style={{ marginTop: 'auto', paddingTop: 4 }}>
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      style={{ flex: 1 }}
                      onClick={() => handlePromoteToRecipe(cand)}
                    >
                      <FlaskConical size={13} />
                      Promote to Enter Recipe
                      <ArrowRight size={13} />
                    </button>
                    <button
                      type="button"
                      className="btn btn-success btn-sm"
                      style={{ flex: 1 }}
                      onClick={() => handleSimulateLabAndRetrain(cand)}
                    >
                      <Beaker size={13} />
                      Simulate Lab Run &amp; Retrain
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </div>
      </section>
    </div>
  );
}
