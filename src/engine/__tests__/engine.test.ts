import { createHash } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import {
  computeRegressionAndSpc,
  evaluateFormulaExpression,
  evaluateProjectCalculations,
  evaluateSpecStatus,
  formatSpecTarget,
  getInitialProjects,
  getInstrumentSamples,
  getSolverFailurePresets,
  parseInstrumentExport,
  planStructuredQuery,
  rankObjectiveSearch,
  runBayesianSuggest,
  runDeterministicEvalHarness,
  simulateLabMeasurements,
  solveFormulation,
  validateSdkQueryBudget,
  parseNaturalLanguageQuery,
} from '../index';
import { canonicalJson, sha256Hex } from '../evalRunner';
import { computeSpecFeasibilityProb, fitGaussianProcessModel, predictGaussianProcess } from '../gpOptimizer';
import { computeColumnWidth } from '../queryPlanner';
import type { ProjectDataset } from '../types';

function getProject(id: string): ProjectDataset {
  const proj = getInitialProjects().find((p) => p.id === id);
  if (!proj) throw new Error(`Missing project ${id}`);
  return proj;
}

describe('Datasets & Spec Helpers', () => {
  it('loads all 3 industrial projects, 4 KB solver failure presets, and 5 instrument samples', () => {
    const projects = getInitialProjects();
    expect(projects.map((p) => p.id)).toEqual(['pcr30-film', 'ht-grease', 'low-voc-coating']);
    expect(projects[0].experiments).toHaveLength(11);
    expect(projects[1].experiments).toHaveLength(7);
    expect(projects[2].experiments).toHaveLength(8);

    // Every seed experiment must sum to exactly 100.0 wt%
    for (const proj of projects) {
      for (const exp of proj.experiments) {
        const sum = Object.values(exp.ingredients).reduce<number>((a, b) => a + (b ?? 0), 0);
        expect(sum).toBeCloseTo(100, 6);
      }
    }

    expect(getSolverFailurePresets()).toHaveLength(4);
    expect(getInstrumentSamples()).toHaveLength(5);
  });

  it('evaluates spec status and formats spec targets accurately', () => {
    const pcrProj = getProject('pcr30-film');
    const [specPcr, specMfi, , specCost] = pcrProj.specs;
    expect(evaluateSpecStatus(specPcr, 32)).toBe('pass');
    expect(evaluateSpecStatus(specPcr, 28)).toBe('miss');
    expect(evaluateSpecStatus(specPcr, null)).toBe('untested');
    expect(evaluateSpecStatus(specMfi, 1.0)).toBe('pass');
    expect(evaluateSpecStatus(specMfi, 1.25)).toBe('miss');
    expect(evaluateSpecStatus(specCost, 1.44)).toBe('pass');
    expect(evaluateSpecStatus(specCost, 1.46)).toBe('miss');

    expect(formatSpecTarget(specPcr)).toBe('>= 30 %');
    expect(formatSpecTarget(specMfi)).toBe('0.8-1.2 g/10 min');
    expect(formatSpecTarget(specCost)).toBe('<= 1.45 $/kg');
  });
});

describe('Formula Engine', () => {
  it('evaluates linear and composite formulas safely without eval()', () => {
    const proj = getProject('pcr30-film');
    const exp = proj.experiments[0]; // PCR-30 v1
    const calcs = evaluateProjectCalculations(proj, exp);

    expect(calcs.total_wt.value).toBeCloseTo(100, 6);
    expect(calcs.pcr_pct.value).toBeCloseTo(32, 6);
    expect(calcs.cost_per_kg.value).toBeCloseTo(1.46365, 5);
    expect(calcs.density.value).toBeCloseTo(0.92207, 5);
    expect(calcs.cost_efficiency_ratio.value).toBeCloseTo(1.46365 / 0.32, 5);

    expect(calcs.total_wt.solverCompatible).toBe(true);
    expect(calcs.pcr_pct.solverCompatible).toBe(true);
    expect(calcs.cost_efficiency_ratio.solverCompatible).toBe(false);
    expect(calcs.cost_efficiency_ratio.dependencies).toEqual(['cost_per_kg', 'pcr_pct']);
  });

  it('supports SUMIFS, IF lazy evaluation, arithmetic functions, and cycle detection', () => {
    const proj = getProject('pcr30-film');
    const exp = proj.experiments[0];

    const sumResins = evaluateFormulaExpression('SUMIFS(wt, step, "1. Extrusion Blend")', {
      ingredients: proj.ingredients,
      amounts: exp.ingredients,
    });
    expect(sumResins.value).toBeCloseTo(96, 6);
    expect(sumResins.solverCompatible).toBe(true);

    const mathFn = evaluateFormulaExpression('ROUND(SQRT(POW(3, 2) + POW(4, 2)) + AVG(1, 2, 3), 2)');
    expect(mathFn.value).toBeCloseTo(7, 6);

    const divZero = evaluateFormulaExpression('10 / 0');
    expect(divZero.value).toBeNull();
    expect(divZero.error).toContain('Division by zero');

    // Cycle detection
    proj.calculations.push(
      { id: 'c1', label: 'C1', unit: '', calcType: 'custom', formula: 'c2 + 1', solverCompatible: false },
      { id: 'c2', label: 'C2', unit: '', calcType: 'custom', formula: 'c1 + 1', solverCompatible: false },
    );
    const cycRes = evaluateProjectCalculations(proj, exp);
    expect(cycRes.c1.value).toBeNull();
    expect(cycRes.c1.error).toMatch(/circular/i);
    expect(cycRes.c2.error).toMatch(/circular/i);
  });
});

describe('Two-Phase Simplex LP Solver & Uncountable KB Diagnostics', () => {
  it('reproduces all 4 shipped solver failure presets and resolves each with its 1-click fix', () => {
    const presets = getSolverFailurePresets();
    expect(presets).toHaveLength(4);

    for (const preset of presets) {
      const proj = getProject(preset.projectId);
      const exp = proj.experiments.find((e) => e.id === preset.experimentId)!;
      if (preset.ingredientOverrides) {
        Object.assign(exp.ingredients, preset.ingredientOverrides);
      }

      const res = solveFormulation({
        project: proj,
        experimentId: preset.experimentId,
        ingredientLocks: preset.ingredientLocks,
        calcConstraints: preset.calcConstraints,
      });

      expect(res.status).not.toBe('feasible');
      expect(res.diagnostics.length).toBeGreaterThan(0);

      // Apply the suggested 1-click fix and verify feasibility is restored!
      const fix = res.diagnostics.find((d) => d.fix)?.fix;
      expect(fix).toBeDefined();

      if (fix?.actionType === 'seed_zero_ingredients') {
        exp.ingredients[fix.targetId] = fix.suggestedValue ?? 1.0;
        const fixedRes = solveFormulation({
          project: proj,
          experimentId: preset.experimentId,
          ingredientLocks: preset.ingredientLocks,
          calcConstraints: preset.calcConstraints,
        });
        expect(fixedRes.status).toBe('feasible');
      } else if (fix?.actionType === 'unlock_ingredient') {
        const nextLocks = { ...preset.ingredientLocks };
        delete nextLocks[fix.targetId];
        const fixedRes = solveFormulation({
          project: proj,
          experimentId: preset.experimentId,
          ingredientLocks: nextLocks,
          calcConstraints: preset.calcConstraints,
        });
        expect(fixedRes.status).toBe('feasible');
      } else if (fix?.actionType === 'unlock_hidden_locks') {
        const visibleOnly = preset.calcConstraints.filter((c) => !c.hidden);
        const fixedRes = solveFormulation({
          project: proj,
          experimentId: preset.experimentId,
          ingredientLocks: preset.ingredientLocks,
          calcConstraints: visibleOnly,
        });
        expect(fixedRes.status).toBe('feasible');
      } else if (fix?.actionType === 'relax_constraint') {
        const relaxedConstraints = preset.calcConstraints.map((c) =>
          c.id === fix.targetId ? { ...c, target: fix.suggestedValue! } : c,
        );
        const fixedRes = solveFormulation({
          project: proj,
          experimentId: preset.experimentId,
          ingredientLocks: preset.ingredientLocks,
          calcConstraints: relaxedConstraints,
        });
        expect(fixedRes.status).toBe('feasible');
      }
    }
  });

  it('solves cost minimization and min-deviation LPs accurately across projects', () => {
    const grease = getProject('ht-grease');
    const res = solveFormulation({
      project: grease,
      experimentId: 'exp-gr-26-008',
      ingredientLocks: {},
      calcConstraints: [
        { id: 'g-tot', calcId: 'total_wt', op: '=', target: 100 },
        { id: 'g-synth', calcId: 'synth_pct', op: '>=', target: 30 },
        { id: 'g-cost', calcId: 'cost_per_kg', op: '<=', target: 4.15 },
      ],
      objective: { calcId: 'cost_per_kg', direction: 'min' },
    });
    expect(res.status).toBe('feasible');
    expect(res.solvedCalculations.total_wt).toBeCloseTo(100, 4);
    expect(res.solvedCalculations.synth_pct!).toBeGreaterThanOrEqual(30 - 1e-4);
    expect(res.solvedCalculations.cost_per_kg!).toBeLessThanOrEqual(4.15 + 1e-4);
  });
});

describe('ANYinstrument Deterministic Parser', () => {
  it('parses all 5 instrument sample presets cleanly with SDK expanduser() snippet', () => {
    const pcrProj = getProject('pcr30-film');
    const samples = getInstrumentSamples();

    for (const sample of samples) {
      const parsed = parseInstrumentExport(sample.rawText, pcrProj);
      expect(parsed.columns.length).toBeGreaterThanOrEqual(4);
      expect(parsed.rows.length).toBeGreaterThanOrEqual(2);
      expect(parsed.sdkSnippet).toContain('.expanduser()');
      expect(parsed.sdkSnippet).toContain('invoke_uploader');
    }

    const curveSample = samples.find((s) => s.id === 'rheometer-curve-tsv')!;
    const curveParsed = parseInstrumentExport(curveSample.rawText, pcrProj);
    expect(curveParsed.curves).toHaveLength(2);
    expect(curveParsed.curves[0].points).toHaveLength(4);
    expect(curveParsed.parserSpec.hasCurveData).toBe(true);
  });
});

describe('Gaussian Process Regressor & Bayesian Optimizer', () => {
  it('computes exact OLS regression and 3-sigma SPC limits', () => {
    const reg = computeRegressionAndSpc([
      { x: 1, y: 3 },
      { x: 2, y: 5 },
      { x: 3, y: 7 },
      { x: 4, y: 9 },
    ]);
    expect(reg.slope).toBeCloseTo(2, 6);
    expect(reg.intercept).toBeCloseTo(1, 6);
    expect(reg.rSquared).toBeCloseTo(1, 6);
    expect(reg.meanY).toBeCloseTo(6, 6);
    expect(reg.ucl3Sigma).toBeGreaterThan(reg.meanY);
    expect(reg.lcl3Sigma).toBeLessThan(reg.meanY);
  });

  it('fits RBF GP with tight interpolation, positive extrapolation std, and valid Bayesian suggestions', () => {
    const proj = getProject('pcr30-film');
    const X = proj.experiments.map((e) => [
      ...proj.ingredients.map((i) => e.ingredients[i.id] ?? 0),
      ...proj.processParams.map((p) => e.processParams[p.id] ?? p.defaultValue),
    ]);
    const y = proj.experiments.map((e) => e.outputs.dart_impact!);
    const gp = fitGaussianProcessModel('dart_impact', 'Dart impact', X, y);

    expect(gp.looR2).toBeGreaterThan(0.8);
    const pTrain = predictGaussianProcess(gp, X[0]);
    expect(Math.abs(pTrain.mean - y[0])).toBeLessThan(0.5);

    const pFar = predictGaussianProcess(gp, [30, 55, 10, 4.5, 0.5, 234]);
    expect(pFar.std).toBeGreaterThan(pTrain.std * 3);

    const suggest = runBayesianSuggest(proj, 'dart_impact');
    expect(suggest.suggestions).toHaveLength(4);
    expect(suggest.suggestions.filter((s) => s.strategy === 'exploitation')).toHaveLength(2);
    expect(suggest.suggestions.filter((s) => s.strategy === 'exploration')).toHaveLength(2);

    const lab = simulateLabMeasurements(
      proj,
      suggest.suggestions[0].ingredients,
      suggest.suggestions[0].processParams,
    );
    expect(lab.dart_impact).toBeGreaterThan(250);
  });

  it('computes accurate Normal CDF spec probabilities', () => {
    expect(
      computeSpecFeasibilityProb(
        { id: 's', key: 'x', label: 'X', unit: '', operator: '>=', min: 100, source: 'output' },
        100,
        10,
      ),
    ).toBeCloseTo(0.5, 5);
  });
});

describe('Structured Query Planner & SDK v0.0.221 Budget Validator', () => {
  it('validates recursive column width, cursor caps, chunk splitting, and SQL planning', () => {
    expect(computeColumnWidth({ kind: 'direct', entityType: 'experiment', refName: 'id' })).toBe(1);
    const trans = {
      kind: 'transitive' as const,
      via: { kind: 'direct' as const, entityType: 'experiment', refName: 'lot_id' },
      target: { kind: 'direct' as const, entityType: 'lot', refName: 'supplier' },
    };
    expect(computeColumnWidth(trans)).toBe(3);
    expect(computeColumnWidth({ kind: 'id_resolving', source: trans })).toBe(3);

    const pcrProj = getProject('pcr30-film');
    const nl = 'PCR >= 30 and cost <= 1.45 and stage in (DOE, Validated) and since 2025';
    const filters = parseNaturalLanguageQuery(nl, pcrProj);
    expect(filters.length).toBe(4);
    const budget = validateSdkQueryBudget(filters);
    expect(budget.fetchPageAllowed).toBe(true);

    // Verify both overload argument orders work identically
    const planA = planStructuredQuery(pcrProj, nl);
    const planB = planStructuredQuery(nl, pcrProj);
    expect(planA.compiledSql).toBe(planB.compiledSql);
    expect(planA.sqlParams).toEqual(planB.sqlParams);
    expect(planA.compiledSql).toContain('$1');

    const ranked = rankObjectiveSearch(pcrProj);
    expect(ranked[0].experimentName).toBe('R-09');
    expect(ranked[0].missedCount).toBe(0);
  });
});

describe('Deterministic 56-Case Eval Harness & SHA-256 Parity', () => {
  it('passes all 56/56 eval cases across 5 domains and matches Node crypto SHA-256', () => {
    const report = runDeterministicEvalHarness();
    expect(report.total).toBe(56);
    expect(report.passed).toBe(56);
    expect(report.failed).toBe(0);
    expect(report.byDomain).toEqual({
      formula: { total: 12, passed: 12 },
      solver: { total: 12, passed: 12 },
      uploader: { total: 10, passed: 10 },
      ml_gp: { total: 10, passed: 10 },
      query_sdk: { total: 12, passed: 12 },
    });

    // Verify pure-JS sha256Hex matches Node's OpenSSL SHA-256 bit-for-bit
    const payload = canonicalJson(
      report.cases.map((c) => ({
        id: c.id,
        domain: c.domain,
        passed: c.passed,
        result: c.canonicalResult,
      })),
    );
    const nodeSha = createHash('sha256').update(payload, 'utf8').digest('hex');
    expect(report.parityDigestSha256).toBe(nodeSha);
    expect(sha256Hex('formulation-bench')).toBe(
      createHash('sha256').update('formulation-bench', 'utf8').digest('hex'),
    );
  });
});
