import { useEffect, useMemo, useState } from 'react';
import {
  AlertOctagon,
  AlertTriangle,
  ArrowRight,
  Calculator,
  CheckCircle2,
  Eye,
  EyeOff,
  Info,
  Lock,
  Play,
  Plus,
  Sliders,
  Trash2,
  Unlock,
  Wrench,
} from 'lucide-react';
import {
  evaluateProjectCalculations,
  evaluateSpecStatus,
  formatSpecTarget,
  getInitialProjects,
  getSolverFailurePresets,
  solveFormulation,
} from '../engine';
import type {
  CalcLockConstraint,
  ConstraintOp,
  ExperimentRecord,
  FormulaEvalResult,
  IngredientLock,
  ProjectDataset,
  SolverFailurePreset,
  SolverRequest,
  SolverResult,
} from '../engine';

interface RecipeSolverTabProps {
  projects: ProjectDataset[];
  project: ProjectDataset;
  experiment: ExperimentRecord;
  onSelectProject: (projectId: string) => void;
  onSelectExperiment: (projectId: string, experimentId: string) => void;
  onUpdateProject: (
    projectId: string,
    updater: (prev: ProjectDataset) => ProjectDataset
  ) => void;
  onUpdateExperiment: (
    projectId: string,
    experimentId: string,
    updater: (prev: ExperimentRecord) => ExperimentRecord
  ) => void;
  onNotify: (kind: 'success' | 'info' | 'warning', text: string) => void;
}

type EntryMode = 'formula_first' | 'solver_first';
type ObjectiveMode = 'min_deviation' | 'min_cost' | 'max_pcr';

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

function buildDefaultConstraints(project: ProjectDataset): CalcLockConstraint[] {
  const list: CalcLockConstraint[] = [];
  const totalCalc = project.calculations.find(
    (c) => c.id === 'total_wt' || c.formula.toUpperCase().includes('SUM(WT)')
  );
  if (totalCalc && totalCalc.solverCompatible) {
    list.push({
      id: 'lock_total_wt',
      calcId: totalCalc.id,
      op: '=',
      target: 100,
    });
  }
  for (const spec of project.specs) {
    if (spec.source !== 'calculation') continue;
    const calc = project.calculations.find((c) => c.id === spec.key);
    if (!calc || !calc.solverCompatible) continue;
    if (spec.operator === '>=' && spec.min !== undefined) {
      list.push({
        id: `lock_${spec.key}_min`,
        calcId: calc.id,
        op: '>=',
        target: spec.min,
      });
    } else if (spec.operator === '<=' && spec.max !== undefined) {
      list.push({
        id: `lock_${spec.key}_max`,
        calcId: calc.id,
        op: '<=',
        target: spec.max,
      });
    } else if (spec.operator === 'range') {
      if (spec.min !== undefined) {
        list.push({
          id: `lock_${spec.key}_min`,
          calcId: calc.id,
          op: '>=',
          target: spec.min,
        });
      }
      if (spec.max !== undefined) {
        list.push({
          id: `lock_${spec.key}_max`,
          calcId: calc.id,
          op: '<=',
          target: spec.max,
        });
      }
    }
  }
  return list;
}

function formatNum(v: number | null | undefined, digits = 2): string {
  if (v === null || v === undefined || !Number.isFinite(v)) return '—';
  return v.toFixed(digits);
}

export function RecipeSolverTab({
  projects,
  project,
  experiment,
  onSelectProject,
  onSelectExperiment,
  onUpdateProject,
  onUpdateExperiment,
  onNotify,
}: RecipeSolverTabProps) {
  const presets = useMemo(() => getSolverFailurePresets(), []);
  const baselineProjects = useMemo(() => getInitialProjects(), []);

  const [entryMode, setEntryMode] = useState<EntryMode>('formula_first');
  const [enforceZeroRule, setEnforceZeroRule] = useState<boolean>(true);
  const [objectiveMode, setObjectiveMode] = useState<ObjectiveMode>('min_deviation');
  const [ingredientLocks, setIngredientLocks] = useState<Record<string, IngredientLock>>({});
  const [calcConstraints, setCalcConstraints] = useState<CalcLockConstraint[]>(() =>
    buildDefaultConstraints(project)
  );
  const [activePresetId, setActivePresetId] = useState<string | null>(null);
  const [pendingPreset, setPendingPreset] = useState<SolverFailurePreset | null>(null);
  const [selectedCalcId, setSelectedCalcId] = useState<string | null>(
    () => project.calculations[0]?.id ?? null
  );
  const [solverResult, setSolverResult] = useState<SolverResult | null>(null);
  const [showHiddenLocks, setShowHiddenLocks] = useState<boolean>(false);

  // Reset locks & constraints when switching projects (unless applying a preset)
  useEffect(() => {
    if (pendingPreset && pendingPreset.projectId === project.id) {
      setIngredientLocks(pendingPreset.ingredientLocks);
      setCalcConstraints(pendingPreset.calcConstraints);
      setShowHiddenLocks(false);
      setEnforceZeroRule(true);
      setSelectedCalcId(project.calculations[0]?.id ?? null);
      const req = buildRequest(
        project,
        pendingPreset.experimentId,
        pendingPreset.ingredientLocks,
        pendingPreset.calcConstraints,
        'min_deviation',
        true
      );
      setSolverResult(solveFormulation(req));
      setPendingPreset(null);
      return;
    }

    setIngredientLocks({});
    setCalcConstraints(buildDefaultConstraints(project));
    setActivePresetId(null);
    setSolverResult(null);
    setSelectedCalcId(project.calculations[0]?.id ?? null);
    setShowHiddenLocks(false);
  }, [project.id]);

  // Live evaluated calculations for active experiment
  const calcResults = useMemo(() => {
    return toCalcMap(evaluateProjectCalculations(project, experiment));
  }, [project, experiment]);

  // Comparison experiments (up to 2 other experiments in the project so matrix & locks stay unclipped)
  const comparisonExperiments = useMemo(() => {
    return project.experiments.filter((e) => e.id !== experiment.id).slice(0, 2);
  }, [project.experiments, experiment.id]);

  // Spec lookup by calculation id
  const specByCalcId = useMemo(() => {
    const map: Record<string, ProjectDataset['specs'][number]> = {};
    for (const s of project.specs) {
      if (s.source === 'calculation') {
        map[s.key] = s;
      }
    }
    return map;
  }, [project.specs]);

  // Live DOF calculation (matches solver view even before hitting Run)
  const liveDof = useMemo(() => {
    let adjustable = 0;
    for (const ing of project.ingredients) {
      const locked = Boolean(ingredientLocks[ing.id]?.locked);
      const val = experiment.ingredients[ing.id];
      const frozenZero = enforceZeroRule && (val === null || val === undefined || val === 0);
      if (!locked && !frozenZero) {
        adjustable += 1;
      }
    }
    const equalities = calcConstraints.filter((c) => c.op === '=').length;
    return {
      adjustable,
      equalities,
      dof: adjustable - equalities,
    };
  }, [project.ingredients, experiment.ingredients, ingredientLocks, enforceZeroRule, calcConstraints]);

  function buildRequest(
    proj: ProjectDataset,
    expId: string,
    locks: Record<string, IngredientLock>,
    constraints: CalcLockConstraint[],
    objMode: ObjectiveMode,
    zeroRule: boolean
  ): SolverRequest {
    let objective: SolverRequest['objective'] = { type: 'min_deviation' };
    if (objMode === 'min_cost') {
      const costCalc = proj.calculations.find(
        (c) => c.solverCompatible && (c.id.includes('cost') || c.attributeKey === 'cost_per_kg')
      );
      if (costCalc) {
        objective = { calcId: costCalc.id, direction: 'min' };
      }
    } else if (objMode === 'max_pcr') {
      const pcrCalc = proj.calculations.find(
        (c) =>
          c.solverCompatible &&
          (c.id.includes('pcr') || c.attributeKey === 'pcr_pct' || c.id.includes('solids'))
      );
      if (pcrCalc) {
        objective = { calcId: pcrCalc.id, direction: 'max' };
      }
    }
    return {
      project: proj,
      experimentId: expId,
      ingredientLocks: locks,
      calcConstraints: constraints,
      objective,
      enforceUncountableZeroRule: zeroRule,
    };
  }

  const runSolverWith = (
    projOverride: ProjectDataset = project,
    expIdOverride: string = experiment.id,
    locksOverride: Record<string, IngredientLock> = ingredientLocks,
    constraintsOverride: CalcLockConstraint[] = calcConstraints,
    objOverride: ObjectiveMode = objectiveMode,
    zeroRuleOverride: boolean = enforceZeroRule
  ) => {
    const req = buildRequest(
      projOverride,
      expIdOverride,
      locksOverride,
      constraintsOverride,
      objOverride,
      zeroRuleOverride
    );
    const res = solveFormulation(req);
    setSolverResult(res);
    return res;
  };

  const handleApplyPreset = (preset: SolverFailurePreset) => {
    setActivePresetId(preset.id);
    setEntryMode('solver_first');
    setObjectiveMode('min_deviation');
    setEnforceZeroRule(true);

    // Build updated project synchronously from current projects array
    const targetProject = projects.find((p) => p.id === preset.projectId);
    if (!targetProject) return;

    // First restore baseline ingredients/attributes for that project so presets don't pollute each other
    const freshBase = baselineProjects.find((p) => p.id === preset.projectId) ?? targetProject;

    const patchedProject: ProjectDataset = {
      ...targetProject,
      ingredients: freshBase.ingredients.map((ing) => {
        const attrPatch = preset.attributeOverrides?.[ing.id];
        if (!attrPatch) return { ...ing, attributes: { ...ing.attributes } };
        return {
          ...ing,
          attributes: { ...ing.attributes, ...attrPatch },
        };
      }),
      experiments: targetProject.experiments.map((exp) => {
        if (exp.id !== preset.experimentId) return exp;
        const baseExp = freshBase.experiments.find((b) => b.id === exp.id) ?? exp;
        const nextIngredients: Record<string, number | null> = { ...baseExp.ingredients };
        if (preset.ingredientOverrides) {
          for (const [k, v] of Object.entries(preset.ingredientOverrides)) {
            nextIngredients[k] = v;
          }
        }
        return {
          ...exp,
          ingredients: nextIngredients,
        };
      }),
    };

    onUpdateProject(preset.projectId, () => patchedProject);

    if (project.id !== preset.projectId) {
      setPendingPreset(preset);
      onSelectProject(preset.projectId);
      onSelectExperiment(preset.projectId, preset.experimentId);
    } else {
      onSelectExperiment(preset.projectId, preset.experimentId);
      setIngredientLocks(preset.ingredientLocks);
      setCalcConstraints(preset.calcConstraints);
      setShowHiddenLocks(false);
      runSolverWith(
        patchedProject,
        preset.experimentId,
        preset.ingredientLocks,
        preset.calcConstraints,
        'min_deviation',
        true
      );
    }

    onNotify('warning', `Loaded KB Failure Preset: ${preset.kbIssue} — ${preset.title}`);
  };

  const handleIngredientChange = (ingredientId: string, raw: string) => {
    const trimmed = raw.trim();
    const parsed = trimmed === '' ? null : Number(trimmed);
    if (trimmed !== '' && Number.isNaN(parsed)) return;
    onUpdateExperiment(project.id, experiment.id, (prev) => ({
      ...prev,
      ingredients: {
        ...prev.ingredients,
        [ingredientId]: parsed,
      },
    }));
  };

  const handleToggleIngredientLock = (ingredientId: string) => {
    setIngredientLocks((prev) => {
      const current = prev[ingredientId];
      const nextLocked = !current?.locked;
      return {
        ...prev,
        [ingredientId]: {
          ingredientId,
          locked: nextLocked,
        },
      };
    });
  };

  const handleAddCalcLock = (calcId: string) => {
    const val = calcResults[calcId]?.value;
    const spec = specByCalcId[calcId];
    let defaultOp: ConstraintOp = '=';
    let defaultTarget = val !== null && val !== undefined ? Number(val.toFixed(2)) : 0;
    if (spec) {
      if (spec.operator === '>=' && spec.min !== undefined) {
        defaultOp = '>=';
        defaultTarget = spec.min;
      } else if (spec.operator === '<=' && spec.max !== undefined) {
        defaultOp = '<=';
        defaultTarget = spec.max;
      }
    }
    const newLock: CalcLockConstraint = {
      id: `lock_${calcId}_${Date.now().toString(36)}`,
      calcId,
      op: defaultOp,
      target: defaultTarget,
      hidden: false,
    };
    setCalcConstraints((prev) => [...prev, newLock]);
  };

  const handleUpdateCalcLock = (
    lockId: string,
    patch: Partial<Pick<CalcLockConstraint, 'op' | 'target' | 'hidden'>>
  ) => {
    setCalcConstraints((prev) =>
      prev.map((c) => (c.id === lockId ? { ...c, ...patch } : c))
    );
  };

  const handleRemoveCalcLock = (lockId: string) => {
    setCalcConstraints((prev) => prev.filter((c) => c.id !== lockId));
  };

  const handleApplySolvedRecipe = () => {
    if (!solverResult || solverResult.status !== 'feasible') return;
    onUpdateExperiment(project.id, experiment.id, (prev) => {
      const nextIngredients: Record<string, number | null> = { ...prev.ingredients };
      for (const [id, val] of Object.entries(solverResult.solvedIngredients)) {
        nextIngredients[id] = Number(val.toFixed(2));
      }
      return {
        ...prev,
        ingredients: nextIngredients,
      };
    });
    onNotify(
      'success',
      `Applied solved formulation (${solverResult.iterations} simplex iterations) to ${experiment.id}.`
    );
  };

  const handleApplyFix = (
    actionType:
      | 'seed_zero_ingredients'
      | 'unlock_hidden_locks'
      | 'relax_constraint'
      | 'fill_attribute'
      | 'unlock_ingredient',
    targetId: string,
    suggestedValue?: number,
    affectedIds?: string[]
  ) => {
    if (actionType === 'seed_zero_ingredients') {
      const seedVal = suggestedValue ?? 1.0;
      const idsToSeed =
        affectedIds && affectedIds.length > 0
          ? affectedIds
          : project.ingredients
              .filter((ing) => {
                const v = experiment.ingredients[ing.id];
                return v === null || v === undefined || v === 0;
              })
              .map((ing) => ing.id);

      const patchedProject: ProjectDataset = {
        ...project,
        experiments: project.experiments.map((exp) => {
          if (exp.id !== experiment.id) return exp;
          const nextIng = { ...exp.ingredients };
          for (const id of idsToSeed) {
            nextIng[id] = seedVal;
          }
          if (targetId && nextIng[targetId] !== undefined) {
            nextIng[targetId] = seedVal;
          }
          return { ...exp, ingredients: nextIng };
        }),
      };

      onUpdateProject(project.id, () => patchedProject);
      runSolverWith(patchedProject, experiment.id, ingredientLocks, calcConstraints);
      onNotify(
        'success',
        `Seeded ${idsToSeed.length} blank/zero ingredient(s) to ${seedVal.toFixed(1)} wt% and re-solved.`
      );
      return;
    }

    if (actionType === 'unlock_hidden_locks') {
      const nextConstraints = calcConstraints.filter((c) => !c.hidden);
      setCalcConstraints(nextConstraints);
      setShowHiddenLocks(true);
      runSolverWith(project, experiment.id, ingredientLocks, nextConstraints);
      onNotify('success', 'Revealed and removed hidden conflicting calculation lock(s) and re-solved.');
      return;
    }

    if (actionType === 'relax_constraint') {
      if (suggestedValue === undefined) return;
      const nextConstraints = calcConstraints.map((c) =>
        c.id === targetId ? { ...c, target: Number(suggestedValue.toFixed(3)) } : c
      );
      setCalcConstraints(nextConstraints);
      runSolverWith(project, experiment.id, ingredientLocks, nextConstraints);
      onNotify(
        'success',
        `Relaxed constraint ${targetId} to ${suggestedValue.toFixed(2)} and re-solved.`
      );
      return;
    }

    if (actionType === 'unlock_ingredient') {
      const idsToUnlock =
        targetId === 'all'
          ? Object.keys(ingredientLocks)
          : affectedIds && affectedIds.length > 0 && !ingredientLocks[targetId]
            ? affectedIds
            : [targetId];
      const nextLocks: Record<string, IngredientLock> = { ...ingredientLocks };
      for (const id of idsToUnlock) {
        if (nextLocks[id]) {
          nextLocks[id] = { ...nextLocks[id], locked: false };
        }
      }
      setIngredientLocks(nextLocks);
      runSolverWith(project, experiment.id, nextLocks, calcConstraints);
      onNotify('success', `Unlocked ingredient lock(s) and re-solved.`);
      return;
    }

    if (actionType === 'fill_attribute') {
      const freshBase = baselineProjects.find((p) => p.id === project.id);
      const [parsedIngId, parsedAttrKey] = targetId.includes(':')
        ? targetId.split(':')
        : [targetId, undefined];

      const patchedProject: ProjectDataset = {
        ...project,
        ingredients: project.ingredients.map((ing) => {
          const isMatch =
            ing.id === parsedIngId ||
            (affectedIds && affectedIds.includes(ing.id)) ||
            Object.values(ing.attributes).some((v) => v === null);
          if (!isMatch) return ing;

          const baseIng = freshBase?.ingredients.find((b) => b.id === ing.id);
          const nextAttrs: Record<string, number | null> = { ...ing.attributes };
          for (const [attrKey, val] of Object.entries(nextAttrs)) {
            if (val === null || (parsedAttrKey && attrKey === parsedAttrKey)) {
              const restored = baseIng?.attributes[attrKey];
              nextAttrs[attrKey] =
                suggestedValue !== undefined
                  ? suggestedValue
                  : restored !== undefined && restored !== null
                    ? restored
                    : 1.0;
            }
          }
          return { ...ing, attributes: nextAttrs };
        }),
      };

      onUpdateProject(project.id, () => patchedProject);
      runSolverWith(patchedProject, experiment.id, ingredientLocks, calcConstraints);
      onNotify('success', 'Populated missing ingredient attribute metadata and re-solved.');
    }
  };

  const hiddenLockCount = useMemo(
    () => calcConstraints.filter((c) => c.hidden).length,
    [calcConstraints]
  );

  const iisSet = useMemo(
    () => new Set(solverResult?.iisConstraintIds ?? []),
    [solverResult]
  );

  const selectedCalc = useMemo(
    () => project.calculations.find((c) => c.id === selectedCalcId) ?? null,
    [project.calculations, selectedCalcId]
  );

  const selectedCalcEval = selectedCalc ? calcResults[selectedCalc.id] : null;

  return (
    <div className="stack-lg">
      {/* 4 One-Click Reproduce KB Failure Presets */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <AlertOctagon size={16} color="#DC2626" />
              Reproduce Uncountable Solver Troubleshooting KB Failures (One-Click)
            </h2>
            <p className="panel-subtitle">
              Reproduces real formulation solver failure modes documented in Uncountable&apos;s
              Solver Troubleshooting KB with automated IIS isolation and one-click fixes.
            </p>
          </div>
          <span className="badge badge-navy">KB Issues #1, #2, #3, #6</span>
        </div>
        <div className="panel-body">
          <div className="preset-grid">
            {presets.map((preset) => (
              <button
                key={preset.id}
                type="button"
                className={`preset-card ${activePresetId === preset.id ? 'active' : ''}`}
                onClick={() => handleApplyPreset(preset)}
              >
                <span className="preset-kicker">{preset.kbIssue}</span>
                <span className="preset-title">{preset.title}</span>
                <span className="preset-desc">{preset.description}</span>
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Workspace Controls Bar */}
      <section className="panel">
        <div className="panel-body-tight row-between">
          <div className="row-wrap">
            <label className="field-label">
              <span>Active Run</span>
              <select
                className="select select-sm"
                value={experiment.id}
                onChange={(e) => {
                  onSelectExperiment(project.id, e.target.value);
                  setSolverResult(null);
                }}
              >
                {project.experiments.map((exp) => (
                  <option key={exp.id} value={exp.id}>
                    {exp.id} — {exp.name} ({exp.stage})
                  </option>
                ))}
              </select>
            </label>

            <div className="segmented" role="group" aria-label="Recipe entry mode">
              <button
                type="button"
                className={entryMode === 'formula_first' ? 'active' : ''}
                onClick={() => setEntryMode('formula_first')}
              >
                Formula-First
              </button>
              <button
                type="button"
                className={entryMode === 'solver_first' ? 'active' : ''}
                onClick={() => setEntryMode('solver_first')}
              >
                Solver-First
              </button>
            </div>

            <label
              className="checkbox-pill"
              title="Mirrors Uncountable KB Issue #1: ingredients with blank or 0 wt% are frozen at 0 by the solver unless seeded."
            >
              <input
                type="checkbox"
                checked={enforceZeroRule}
                onChange={(e) => setEnforceZeroRule(e.target.checked)}
              />
              <span>Uncountable Zero-Ingredient Rule</span>
            </label>

            <label className="field-label">
              <span>Objective</span>
              <select
                className="select select-sm"
                value={objectiveMode}
                onChange={(e) => setObjectiveMode(e.target.value as ObjectiveMode)}
              >
                <option value="min_deviation">Min Deviation from Recipe</option>
                <option value="min_cost">Min Cost ($/kg)</option>
                <option value="max_pcr">Max PCR / Active Solids (%)</option>
              </select>
            </label>
          </div>

          <div className="row-wrap">
            {hiddenLockCount > 0 && (
              <button
                type="button"
                className="btn btn-warning btn-sm"
                onClick={() => setShowHiddenLocks((v) => !v)}
              >
                {showHiddenLocks ? <EyeOff size={14} /> : <Eye size={14} />}
                {showHiddenLocks ? 'Conceal Hidden Locks' : `Reveal Hidden Locks (${hiddenLockCount})`}
              </button>
            )}
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => runSolverWith()}
            >
              <Play size={14} />
              Run Constraint Solver
            </button>
          </div>
        </div>
      </section>

      {/* Main Split: Left Spreadsheet Grid + Formula Drill-Down, Right Solver Control & Diagnostics */}
      <div className="split-layout">
        <div className="stack-md">
          {/* Enter Recipe Spreadsheet Grid */}
          <section className="panel">
            <div className="panel-header">
              <div>
                <h3 className="panel-title">
                  <Sliders size={15} />
                  Enter Recipe Matrix — <span className="mono">{experiment.name}</span>
                </h3>
                <p className="panel-subtitle">
                  {entryMode === 'formula_first'
                    ? 'Formula-First: edit ingredient wt% directly to evaluate live calculations and spec status.'
                    : 'Solver-First: lock target calculation constraints below and run the LP simplex solver.'}
                </p>
              </div>
              <span className="badge badge-info">{experiment.stage}</span>
            </div>

            <div className="table-wrap">
              <table className="lab-table">
                <thead>
                  <tr>
                    <th>Step</th>
                    <th>Ingredient &amp; Supplier / Lot</th>
                    <th className="num-col">Bounds (wt%)</th>
                    <th className="num-col">
                      <span className="mono">{experiment.name}</span> (wt%)
                    </th>
                    <th>Lock</th>
                    {comparisonExperiments.map((ce) => (
                      <th key={ce.id} className="num-col">
                        <span className="mono">{ce.name}</span>
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {project.ingredients.map((ing) => {
                    const currentVal = experiment.ingredients[ing.id];
                    const isBlankOrZero =
                      currentVal === null || currentVal === undefined || currentVal === 0;
                    const isLocked = Boolean(ingredientLocks[ing.id]?.locked);
                    const missingAttrs = Object.entries(ing.attributes)
                      .filter(([, v]) => v === null)
                      .map(([k]) => k);
                    const isIis = iisSet.has(ing.id);

                    return (
                      <tr
                        key={ing.id}
                        className={
                          isIis
                            ? 'row-iis'
                            : isBlankOrZero && enforceZeroRule
                              ? 'row-zero-warn'
                              : undefined
                        }
                      >
                        <td>
                          <span className="badge badge-neutral">{ing.step}</span>
                        </td>
                        <td>
                          <div className="ing-name">{ing.name}</div>
                          <div className="ing-meta">
                            {ing.role} · {ing.supplier} ·{' '}
                            <span className="mono">{ing.lotNumber}</span>
                          </div>
                          {missingAttrs.length > 0 && (
                            <div style={{ marginTop: 3 }}>
                              <span className="badge badge-miss">
                                Missing attr: {missingAttrs.join(', ')} (KB #6)
                              </span>
                            </div>
                          )}
                        </td>
                        <td className="num-col mono" style={{ color: 'var(--text-secondary)' }}>
                          [{ing.minWt.toFixed(1)}, {ing.maxWt.toFixed(1)}]
                        </td>
                        <td className="num-col">
                          <input
                            type="number"
                            step="0.5"
                            className={`cell-input ${isBlankOrZero ? 'is-blank' : ''}`}
                            aria-label={`${ing.name} weight percent`}
                            value={currentVal === null || currentVal === undefined ? '' : currentVal}
                            placeholder="blank"
                            onChange={(e) => handleIngredientChange(ing.id, e.target.value)}
                          />
                        </td>
                        <td>
                          <button
                            type="button"
                            className={`lock-btn ${isLocked ? 'locked' : ''}`}
                            onClick={() => handleToggleIngredientLock(ing.id)}
                            title={isLocked ? 'Unlock ingredient' : 'Lock ingredient at current wt%'}
                          >
                            {isLocked ? <Lock size={11} /> : <Unlock size={11} />}
                            {isLocked ? 'Locked' : 'Free'}
                          </button>
                        </td>
                        {comparisonExperiments.map((ce) => {
                          const v = ce.ingredients[ing.id];
                          return (
                            <td
                              key={ce.id}
                              className="num-col mono"
                              style={{ color: 'var(--text-secondary)' }}
                            >
                              {v === null || v === undefined ? '—' : v.toFixed(1)}
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}

                  {/* Calculations Section */}
                  <tr className="section-divider">
                    <td colSpan={5 + comparisonExperiments.length}>
                      Live Calculations &amp; Solver Constraint Locks (Click any row for Formula
                      Drill-Down)
                    </td>
                  </tr>

                  {project.calculations.map((calc) => {
                    const ev = calcResults[calc.id];
                    const spec = specByCalcId[calc.id];
                    const specStatus = spec
                      ? evaluateSpecStatus(spec, ev?.value ?? null)
                      : null;
                    const locksForCalc = calcConstraints.filter((c) => c.calcId === calc.id);
                    const visibleLocks = locksForCalc.filter((c) => !c.hidden || showHiddenLocks);
                    const hiddenCountForRow = locksForCalc.filter((c) => c.hidden).length;
                    const rowInIis = locksForCalc.some((c) => iisSet.has(c.id));
                    const isSelected = selectedCalcId === calc.id;

                    return (
                      <tr
                        key={calc.id}
                        className={`row-clickable ${
                          rowInIis ? 'row-iis' : isSelected ? 'row-selected' : ''
                        }`}
                        onClick={() => setSelectedCalcId(calc.id)}
                      >
                        <td>
                          <span className="badge badge-navy">{calc.calcType}</span>
                        </td>
                        <td>
                          <div className="ing-name">{calc.label}</div>
                          <div style={{ marginTop: 3 }}>
                            <span className="formula-pill" title={calc.formula}>
                              {calc.formula}
                            </span>
                          </div>
                        </td>
                        <td className="num-col">
                          {calc.solverCompatible ? (
                            <span className="badge badge-pass">Solver-OK</span>
                          ) : (
                            <span
                              className="badge badge-warn"
                              title={
                                ev?.incompatibilityReason ??
                                'KB Issue #4: Non-linear / conditional / composite formulas cannot be locked in the LP simplex solver.'
                              }
                            >
                              Lock Disabled (KB #4)
                            </span>
                          )}
                        </td>
                        <td className="num-col">
                          <div className="mono" style={{ fontWeight: 700, color: 'var(--navy-900)' }}>
                            {ev?.display ?? '—'}
                          </div>
                          {spec && (
                            <div style={{ marginTop: 3 }}>
                              <span
                                className={`badge ${
                                  specStatus === 'pass'
                                    ? 'badge-pass'
                                    : specStatus === 'miss'
                                      ? 'badge-miss'
                                      : 'badge-neutral'
                                }`}
                              >
                                {specStatus === 'pass'
                                  ? 'PASS'
                                  : specStatus === 'miss'
                                    ? 'MISS'
                                    : 'N/A'}{' '}
                                {formatSpecTarget(spec)}
                              </span>
                            </div>
                          )}
                          {ev?.error && (
                            <div style={{ marginTop: 3 }}>
                              <span className="badge badge-miss">{ev.error}</span>
                            </div>
                          )}
                        </td>
                        <td
                          colSpan={1 + comparisonExperiments.length}
                          onClick={(e) => e.stopPropagation()}
                        >
                          <div className="stack-sm" style={{ gap: 6 }}>
                            {visibleLocks.map((lk) => (
                              <div key={lk.id} className="row-wrap" style={{ gap: 5 }}>
                                <select
                                  className="select select-sm mono"
                                  value={lk.op}
                                  aria-label={`Operator for ${calc.label}`}
                                  onChange={(e) =>
                                    handleUpdateCalcLock(lk.id, {
                                      op: e.target.value as ConstraintOp,
                                    })
                                  }
                                >
                                  <option value="=">=</option>
                                  <option value=">=">&gt;=</option>
                                  <option value="<=">&lt;=</option>
                                </select>
                                <input
                                  type="number"
                                  step="0.5"
                                  className="cell-input"
                                  style={{ width: 74 }}
                                  aria-label={`Target for ${calc.label}`}
                                  value={lk.target}
                                  onChange={(e) => {
                                    const n = Number(e.target.value);
                                    if (!Number.isNaN(n)) {
                                      handleUpdateCalcLock(lk.id, { target: n });
                                    }
                                  }}
                                />
                                <button
                                  type="button"
                                  className={`lock-btn ${lk.hidden ? 'hidden-lock' : ''}`}
                                  title="Hide Lock (demonstrates KB Issue #3 hidden-lock conflicts)"
                                  onClick={() =>
                                    handleUpdateCalcLock(lk.id, { hidden: !lk.hidden })
                                  }
                                >
                                  {lk.hidden ? <EyeOff size={11} /> : <Eye size={11} />}
                                  {lk.hidden ? 'Hidden' : 'Hide Lock'}
                                </button>
                                <button
                                  type="button"
                                  className="btn btn-xs btn-danger-outline"
                                  aria-label="Remove lock"
                                  onClick={() => handleRemoveCalcLock(lk.id)}
                                >
                                  <Trash2 size={11} />
                                </button>
                                {iisSet.has(lk.id) && (
                                  <span className="badge badge-miss">IIS Conflict</span>
                                )}
                              </div>
                            ))}

                            <div className="row-wrap" style={{ gap: 6 }}>
                              {calc.solverCompatible ? (
                                <button
                                  type="button"
                                  className="btn btn-xs"
                                  onClick={() => handleAddCalcLock(calc.id)}
                                >
                                  <Plus size={11} />
                                  Add Lock
                                </button>
                              ) : (
                                <span
                                  style={{ fontSize: 11, color: 'var(--text-muted)' }}
                                  title={
                                    ev?.incompatibilityReason ??
                                    'Non-linear or conditional formulas are evaluated post-solve only (KB Issue #4).'
                                  }
                                >
                                  Post-solve only (non-linear formula)
                                </span>
                              )}

                              {!showHiddenLocks && hiddenCountForRow > 0 && (
                                <span className="badge badge-warn">
                                  {hiddenCountForRow} hidden lock active
                                </span>
                              )}
                            </div>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>

          {/* Formula Drill-Down Panel */}
          {selectedCalc && (
            <section className="panel">
              <div className="panel-header">
                <h3 className="panel-title">
                  <Calculator size={15} />
                  Formula Drill-Down — {selectedCalc.label}
                </h3>
                <span className="mono" style={{ fontSize: 12, fontWeight: 700, color: 'var(--navy-900)' }}>
                  Result: {selectedCalcEval?.display ?? '—'}
                </span>
              </div>
              <div className="panel-body stack-sm">
                <div className="drilldown-card stack-sm">
                  <div className="row-between">
                    <span className="mono" style={{ fontSize: 12.5, fontWeight: 600 }}>
                      {selectedCalc.formula}
                    </span>
                    <span
                      className={`badge ${
                        selectedCalc.solverCompatible ? 'badge-pass' : 'badge-warn'
                      }`}
                    >
                      {selectedCalc.solverCompatible
                        ? 'LP Linear-Compatible'
                        : 'Non-Linear / Solver-Locked Disabled (KB #4)'}
                    </span>
                  </div>

                  {selectedCalcEval?.incompatibilityReason && (
                    <div style={{ fontSize: 12, color: 'var(--amber-700)' }}>
                      <Info size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
                      {selectedCalcEval.incompatibilityReason}
                    </div>
                  )}

                  <div className="row-wrap" style={{ gap: 6 }}>
                    <span style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-secondary)' }}>
                      Dependencies:
                    </span>
                    {(selectedCalcEval?.dependencies ?? []).length > 0 ? (
                      selectedCalcEval!.dependencies.map((dep) => (
                        <span key={dep} className="badge badge-navy mono">
                          {dep}
                        </span>
                      ))
                    ) : (
                      <span className="badge badge-neutral">Ingredient weights (wt%)</span>
                    )}
                  </div>
                </div>

                {selectedCalc.attributeKey && (
                  <div className="table-wrap">
                    <table className="lab-table" style={{ minWidth: 460 }}>
                      <thead>
                        <tr>
                          <th>Ingredient</th>
                          <th className="num-col">wt%</th>
                          <th className="num-col">Attr ({selectedCalc.attributeKey})</th>
                          <th className="num-col">
                            Contribution (÷ {selectedCalc.divisor ?? 100})
                          </th>
                        </tr>
                      </thead>
                      <tbody>
                        {project.ingredients.map((ing) => {
                          const w = experiment.ingredients[ing.id];
                          const attr = ing.attributes[selectedCalc.attributeKey!];
                          const div = selectedCalc.divisor ?? 100;
                          const contrib =
                            w !== null && w !== undefined && attr !== null && attr !== undefined
                              ? (w * attr) / div
                              : null;
                          return (
                            <tr key={ing.id}>
                              <td>{ing.name}</td>
                              <td className="num-col mono">{formatNum(w, 2)}</td>
                              <td className="num-col mono">
                                {attr === null || attr === undefined ? (
                                  <span className="badge badge-miss">NULL</span>
                                ) : (
                                  attr.toFixed(3)
                                )}
                              </td>
                              <td className="num-col mono" style={{ fontWeight: 600 }}>
                                {contrib === null ? '—' : contrib.toFixed(4)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </section>
          )}
        </div>

        {/* Right Column: Solver Control, DOF Meter & KB Diagnostics */}
        <aside className="stack-md">
          <section className="panel">
            <div className="panel-header panel-header-navy">
              <h3 className="panel-title">Constraint Solver &amp; DOF Telemetry</h3>
              {solverResult && (
                <span
                  className={`badge ${
                    solverResult.status === 'feasible' ? 'badge-pass' : 'badge-miss'
                  }`}
                >
                  {solverResult.status.toUpperCase()}
                </span>
              )}
            </div>
            <div className="panel-body stack-md">
              {/* Live DOF Meter */}
              <div className="dof-grid">
                <div className="dof-tile">
                  <div className="dof-label">Adjustable</div>
                  <div className="dof-value mono">
                    {solverResult ? solverResult.adjustableCount : liveDof.adjustable}
                  </div>
                </div>
                <div className="dof-tile">
                  <div className="dof-label">Eq. Locks</div>
                  <div className="dof-value mono">
                    {solverResult ? solverResult.equalityLockCount : liveDof.equalities}
                  </div>
                </div>
                <div className="dof-tile">
                  <div className="dof-label">DOF</div>
                  <div
                    className={`dof-value mono ${
                      (solverResult ? solverResult.degreesOfFreedom : liveDof.dof) < 0
                        ? 'dof-neg'
                        : 'dof-ok'
                    }`}
                  >
                    {solverResult ? solverResult.degreesOfFreedom : liveDof.dof}
                  </div>
                </div>
              </div>

              {!solverResult && (
                <div className="banner banner-info">
                  <div className="banner-content">
                    <Info size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                    <span>
                      Configure ingredient/calculation locks or select a KB Failure Preset above,
                      then click <strong>Run Constraint Solver</strong>.
                    </span>
                  </div>
                </div>
              )}

              {/* Feasible Solution Output */}
              {solverResult && solverResult.status === 'feasible' && (
                <div className="stack-md">
                  <div className="banner banner-success">
                    <div className="banner-content">
                      <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                      <div>
                        <strong>Feasible LP Solution Found</strong>
                        <div style={{ fontSize: 12, marginTop: 2 }}>
                          Converged in <span className="mono">{solverResult.iterations}</span>{' '}
                          iterations · Total L1 delta:{' '}
                          <span className="mono">{solverResult.totalDeviation.toFixed(2)} wt%</span>
                        </div>
                      </div>
                    </div>
                  </div>

                  <button
                    type="button"
                    className="btn btn-success"
                    style={{ width: '100%' }}
                    onClick={handleApplySolvedRecipe}
                  >
                    <CheckCircle2 size={15} />
                    Apply Solution to Recipe ({experiment.id})
                  </button>

                  {/* Before -> After Ingredient Deltas */}
                  <div className="table-wrap">
                    <table className="lab-table" style={{ minWidth: 300 }}>
                      <thead>
                        <tr>
                          <th>Ingredient</th>
                          <th className="num-col">Before</th>
                          <th className="num-col">Solved</th>
                          <th className="num-col">Delta</th>
                        </tr>
                      </thead>
                      <tbody>
                        {project.ingredients.map((ing) => {
                          const before = experiment.ingredients[ing.id] ?? 0;
                          const after = solverResult.solvedIngredients[ing.id] ?? 0;
                          const delta = after - before;
                          return (
                            <tr key={ing.id}>
                              <td style={{ fontWeight: 500 }}>{ing.name}</td>
                              <td className="num-col mono">{before.toFixed(2)}</td>
                              <td className="num-col mono" style={{ fontWeight: 700 }}>
                                {after.toFixed(2)}
                              </td>
                              <td
                                className="num-col mono"
                                style={{
                                  color:
                                    Math.abs(delta) < 0.01
                                      ? 'var(--text-muted)'
                                      : delta > 0
                                        ? 'var(--emerald-700)'
                                        : 'var(--red-700)',
                                  fontWeight: Math.abs(delta) >= 0.01 ? 600 : 400,
                                }}
                              >
                                {delta >= 0 ? '+' : ''}
                                {delta.toFixed(2)}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>

                  {/* Solved Calculations */}
                  <div>
                    <div
                      style={{
                        fontSize: 12,
                        fontWeight: 700,
                        color: 'var(--navy-900)',
                        marginBottom: 6,
                      }}
                    >
                      Solved Calculation Targets
                    </div>
                    <div className="mini-kv-grid">
                      {project.calculations.map((calc) => {
                        const solvedVal = solverResult.solvedCalculations[calc.id];
                        return (
                          <div key={calc.id} className="mini-kv">
                            <span className="mini-kv-label">{calc.label}</span>
                            <span className="mini-kv-val mono">
                              {formatNum(solvedVal, 2)} {calc.unit}
                            </span>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                </div>
              )}

              {/* Infeasible / Blocked Diagnostics */}
              {solverResult && solverResult.status !== 'feasible' && (
                <div className="stack-md">
                  <div className="banner banner-error">
                    <div className="banner-content">
                      <AlertOctagon size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                      <div>
                        <strong>
                          Solver {solverResult.status === 'blocked' ? 'Blocked' : 'Infeasible'}
                        </strong>
                        <div style={{ fontSize: 12, marginTop: 2 }}>
                          {solverResult.diagnostics.length} KB diagnostic(s) ·{' '}
                          {solverResult.iisConstraintIds.length} IIS conflicting constraint(s)
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* KB Diagnostic Cards */}
                  {solverResult.diagnostics.map((diag, idx) => (
                    <div
                      key={`${diag.code}-${idx}`}
                      className={`diag-card ${
                        diag.severity === 'error' ? 'diag-error' : 'diag-warning'
                      }`}
                    >
                      <div className="diag-header">
                        <span className="diag-kb">{diag.kbReference}</span>
                        <span
                          className={`badge ${
                            diag.severity === 'error' ? 'badge-miss' : 'badge-warn'
                          } mono`}
                        >
                          {diag.code}
                        </span>
                      </div>
                      <p className="diag-msg">{diag.message}</p>

                      {diag.affectedIds.length > 0 && (
                        <div className="row-wrap" style={{ gap: 5 }}>
                          <span style={{ fontSize: 11, color: 'var(--text-secondary)' }}>
                            Affected:
                          </span>
                          {diag.affectedIds.map((aid) => (
                            <span key={aid} className="badge badge-neutral mono">
                              {aid}
                            </span>
                          ))}
                        </div>
                      )}

                      {diag.fix && (
                        <div style={{ paddingTop: 2 }}>
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            onClick={() =>
                              handleApplyFix(
                                diag.fix!.actionType,
                                diag.fix!.targetId,
                                diag.fix!.suggestedValue,
                                diag.affectedIds
                              )
                            }
                          >
                            <Wrench size={13} />
                            {diag.fix.label}
                            <ArrowRight size={13} />
                          </button>
                        </div>
                      )}
                    </div>
                  ))}

                  {/* IIS Minimal Conflicting Constraints */}
                  {solverResult.iisConstraintIds.length > 0 && (
                    <div className="diag-card diag-error">
                      <div className="diag-header">
                        <span className="diag-kb">
                          <AlertTriangle size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
                          IIS Minimal Conflicting Constraints
                        </span>
                        <span className="badge badge-miss mono">
                          {solverResult.iisConstraintIds.length} active
                        </span>
                      </div>
                      <div className="stack-sm" style={{ gap: 5 }}>
                        {solverResult.iisConstraintIds.map((cid) => {
                          const matchingLock = calcConstraints.find((c) => c.id === cid);
                          const matchingCalc = matchingLock
                            ? project.calculations.find((c) => c.id === matchingLock.calcId)
                            : null;
                          const matchingIng = project.ingredients.find((i) => i.id === cid);
                          return (
                            <div
                              key={cid}
                              className="row-between"
                              style={{
                                background: '#FFFFFF',
                                border: '1px solid #FECACA',
                                borderRadius: 5,
                                padding: '6px 9px',
                                fontSize: 12,
                              }}
                            >
                              <span>
                                {matchingLock && matchingCalc
                                  ? `${matchingCalc.label} ${matchingLock.op} ${matchingLock.target} ${matchingCalc.unit}${matchingLock.hidden ? ' (HIDDEN)' : ''}`
                                  : matchingIng
                                    ? `${matchingIng.name} bounds [${matchingIng.minWt}, ${matchingIng.maxWt}]`
                                    : cid}
                              </span>
                              <span className="badge badge-miss mono">{cid}</span>
                            </div>
                          );
                        })}
                      </div>
                    </div>
                  )}

                  {/* Minimum Relaxation Options Table */}
                  {solverResult.relaxations.length > 0 && (
                    <div className="stack-sm">
                      <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--navy-900)' }}>
                        Minimum Relaxation Options
                      </div>
                      <div className="table-wrap">
                        <table className="lab-table" style={{ minWidth: 320 }}>
                          <thead>
                            <tr>
                              <th>Constraint</th>
                              <th className="num-col">Current</th>
                              <th className="num-col">Relaxed</th>
                              <th className="num-col">Action</th>
                            </tr>
                          </thead>
                          <tbody>
                            {solverResult.relaxations.map((rel) => (
                              <tr key={rel.constraintId}>
                                <td style={{ fontWeight: 500 }}>{rel.label}</td>
                                <td className="num-col mono">
                                  {rel.currentTarget.toFixed(2)} {rel.unit}
                                </td>
                                <td className="num-col mono" style={{ fontWeight: 700, color: 'var(--emerald-700)' }}>
                                  {rel.relaxedTarget.toFixed(2)} {rel.unit}
                                </td>
                                <td className="num-col">
                                  <button
                                    type="button"
                                    className="btn btn-xs btn-primary"
                                    onClick={() =>
                                      handleApplyFix(
                                        'relax_constraint',
                                        rel.constraintId,
                                        rel.relaxedTarget
                                      )
                                    }
                                  >
                                    Apply Relaxation
                                  </button>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </section>
        </aside>
      </div>
    </div>
  );
}
