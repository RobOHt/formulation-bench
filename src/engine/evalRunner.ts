import evalCasesRaw from '../../shared/eval_cases.json';
import { evaluateSpecStatus, getInitialProjects, getInstrumentSamples } from './datasets';
import { evaluateFormulaExpression, evaluateProjectCalculations } from './formulaEngine';
import {
  computeSpecFeasibilityProb,
  fitGaussianProcessModel,
  predictGaussianProcess,
  runBayesianSuggest,
  simulateLabMeasurements,
} from './gpOptimizer';
import { parseInstrumentExport } from './instrumentParser';
import { solveFormulation } from './lpSolver';
import {
  computeColumnWidth,
  parseNaturalLanguageQuery,
  planStructuredQuery,
  rankObjectiveSearch,
  validateSdkQueryBudget,
} from './queryPlanner';
import type {
  CalcLockConstraint,
  CalculationDef,
  ColumnIdentifierSpec,
  EvalCaseOutcome,
  EvalHarnessReport,
  IngredientLock,
  ProjectDataset,
  ProjectSpec,
  StructuredFilterSpec,
} from './types';

interface EvalCaseSpec {
  id: string;
  domain: 'formula' | 'solver' | 'uploader' | 'ml_gp' | 'query_sdk';
  name: string;
  kind: string;
  projectId?: string;
  projectIds?: string[];
  experimentId?: string;
  sampleId?: string;
  outputId?: string;
  calcId?: string;
  formula?: string;
  query?: string;
  specPattern?: string;
  column?: ColumnIdentifierSpec;
  spec?: ProjectSpec;
  mean?: number;
  std?: number;
  targetExperiment?: string;
  fieldId?: string;
  ingredientOverrides?: Record<string, number | null>;
  attributeOverrides?: Record<string, Record<string, number | null>>;
  ingredientLocks?: Record<string, IngredientLock>;
  calcConstraints?: CalcLockConstraint[];
  objective?: { calcId: string; direction: 'min' | 'max' } | { type: 'min_deviation' };
  enforceUncountableZeroRule?: boolean;
  extraCalcs?: CalculationDef[];
  farPoint?: { ingredients: Record<string, number>; processParams: Record<string, number> };
  excludeExperimentIds?: string[];
  expected: Record<string, unknown>;
}

const EVAL_CASES = evalCasesRaw as unknown as EvalCaseSpec[];

function round6(value: number): number {
  const r = Math.round(value * 1000000) / 1000000;
  return Math.abs(r) < 1e-12 ? 0 : r;
}

// Canonical deterministic JSON serializer matching Python canonical_json() byte-for-byte
export function canonicalJson(value: unknown): string {
  if (value === null || value === undefined) return 'null';
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  if (typeof value === 'number') {
    const r = round6(value);
    if (Math.abs(r - Math.round(r)) < 1e-9 && Math.abs(r) < 1e15) {
      return String(Math.round(r));
    }
    return r.toFixed(6).replace(/\.?0+$/, '');
  }
  if (typeof value === 'string') {
    return JSON.stringify(value);
  }
  if (Array.isArray(value)) {
    return `[${value.map((v) => canonicalJson(v)).join(',')}]`;
  }
  const obj = value as Record<string, unknown>;
  const keys = Object.keys(obj)
    .filter((k) => obj[k] !== undefined)
    .sort();
  return `{${keys.map((k) => `${JSON.stringify(k)}:${canonicalJson(obj[k])}`).join(',')}}`;
}

// Pure-JS FIPS 180-4 SHA-256 (works identically in browser and Node without node:crypto)
export function sha256Hex(input: string): string {
  const bytes = new TextEncoder().encode(input);
  const K = new Uint32Array([
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
  ]);

  let h0 = 0x6a09e667;
  let h1 = 0xbb67ae85;
  let h2 = 0x3c6ef372;
  let h3 = 0xa54ff53a;
  let h4 = 0x510e527f;
  let h5 = 0x9b05688c;
  let h6 = 0x1f83d9ab;
  let h7 = 0x5be0cd19;

  const bitLen = bytes.length * 8;
  const paddedLen = Math.ceil((bytes.length + 9) / 64) * 64;
  const padded = new Uint8Array(paddedLen);
  padded.set(bytes);
  padded[bytes.length] = 0x80;
  const view = new DataView(padded.buffer);
  const hiBits = Math.floor(bitLen / 0x100000000);
  const loBits = bitLen >>> 0;
  view.setUint32(paddedLen - 8, hiBits, false);
  view.setUint32(paddedLen - 4, loBits, false);

  const W = new Uint32Array(64);
  for (let offset = 0; offset < paddedLen; offset += 64) {
    for (let i = 0; i < 16; i += 1) {
      W[i] = view.getUint32(offset + i * 4, false);
    }
    for (let i = 16; i < 64; i += 1) {
      const s0 =
        ((W[i - 15] >>> 7) | (W[i - 15] << 25)) ^
        ((W[i - 15] >>> 18) | (W[i - 15] << 14)) ^
        (W[i - 15] >>> 3);
      const s1 =
        ((W[i - 2] >>> 17) | (W[i - 2] << 15)) ^
        ((W[i - 2] >>> 19) | (W[i - 2] << 13)) ^
        (W[i - 2] >>> 10);
      W[i] = (W[i - 16] + s0 + W[i - 7] + s1) >>> 0;
    }

    let a = h0;
    let b = h1;
    let c = h2;
    let d = h3;
    let e = h4;
    let f = h5;
    let g = h6;
    let h = h7;

    for (let i = 0; i < 64; i += 1) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const temp1 = (h + S1 + ch + K[i] + W[i]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const temp2 = (S0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + temp1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (temp1 + temp2) >>> 0;
    }

    h0 = (h0 + a) >>> 0;
    h1 = (h1 + b) >>> 0;
    h2 = (h2 + c) >>> 0;
    h3 = (h3 + d) >>> 0;
    h4 = (h4 + e) >>> 0;
    h5 = (h5 + f) >>> 0;
    h6 = (h6 + g) >>> 0;
    h7 = (h7 + h) >>> 0;
  }

  return [h0, h1, h2, h3, h4, h5, h6, h7]
    .map((v) => v.toString(16).padStart(8, '0'))
    .join('');
}

function buildPatternFilters(pattern: string): StructuredFilterSpec[] {
  const makeDirect = (idx: number): StructuredFilterSpec => ({
    id: `p-${idx}`,
    label: `Filter ${idx}`,
    column: { kind: 'direct', entityType: 'experiment', refName: `col_${idx}` },
    operator: 'eq',
    value: `v${idx}`,
  });
  const makeIds = (n: number): string[] => Array.from({ length: n }, (_, i) => `ID-${i + 1}`);

  if (pattern === 'width_10') {
    return Array.from({ length: 10 }, (_, i) => makeDirect(i + 1));
  }
  if (pattern === 'width_9') {
    return Array.from({ length: 9 }, (_, i) => makeDirect(i + 1));
  }
  if (pattern === 'total_100_two_includes') {
    return [
      {
        id: 'inc-1',
        label: 'Batch A',
        column: { kind: 'direct', entityType: 'experiment', refName: 'id' },
        operator: 'includes',
        value: makeIds(50),
      },
      {
        id: 'inc-2',
        label: 'Batch B',
        column: { kind: 'direct', entityType: 'experiment', refName: 'name' },
        operator: 'includes',
        value: makeIds(50),
      },
    ];
  }
  if (pattern === 'single_includes_125') {
    return [
      {
        id: 'inc-125',
        label: 'Batch 125',
        column: { kind: 'direct', entityType: 'experiment', refName: 'id' },
        operator: 'includes',
        value: makeIds(125),
      },
    ];
  }
  if (pattern === 'cartesian_2x600') {
    return [
      {
        id: 'inc-a',
        label: 'IDs A',
        column: { kind: 'direct', entityType: 'experiment', refName: 'id' },
        operator: 'includes',
        value: makeIds(600),
      },
      {
        id: 'inc-b',
        label: 'IDs B',
        column: { kind: 'direct', entityType: 'experiment', refName: 'lot_id' },
        operator: 'includes',
        value: makeIds(600),
      },
    ];
  }
  return [];
}

function cloneProjectWithOverrides(
  baseProject: ProjectDataset,
  spec: EvalCaseSpec,
): ProjectDataset {
  const project = JSON.parse(JSON.stringify(baseProject)) as ProjectDataset;
  if (spec.ingredientOverrides && spec.experimentId) {
    const exp = project.experiments.find((e) => e.id === spec.experimentId);
    if (exp) {
      for (const [k, v] of Object.entries(spec.ingredientOverrides)) {
        exp.ingredients[k] = v;
      }
    }
  }
  if (spec.attributeOverrides) {
    for (const [ingId, attrs] of Object.entries(spec.attributeOverrides)) {
      const ing = project.ingredients.find((i) => i.id === ingId);
      if (ing) {
        for (const [ak, av] of Object.entries(attrs)) {
          ing.attributes[ak] = av;
        }
      }
    }
  }
  if (spec.extraCalcs) {
    project.calculations.push(...spec.extraCalcs);
  }
  if (spec.excludeExperimentIds && spec.excludeExperimentIds.length > 0) {
    const exSet = new Set(spec.excludeExperimentIds);
    project.experiments = project.experiments.filter((e) => !exSet.has(e.id));
  }
  return project;
}

function runFormulaCase(spec: EvalCaseSpec, projectsById: Map<string, ProjectDataset>): EvalCaseOutcome {
  const baseProj = projectsById.get(spec.projectId ?? 'pcr30-film')!;
  const project = cloneProjectWithOverrides(baseProj, spec);
  const exp = project.experiments.find((e) => e.id === spec.experimentId) ?? project.experiments[0];

  if (spec.kind === 'expression') {
    const out = evaluateFormulaExpression(spec.formula!, {
      ingredients: project.ingredients,
      amounts: exp.ingredients,
      processParams: exp.processParams,
      outputs: exp.outputs,
    });
    const expVal = spec.expected.value as number;
    const expCompat = spec.expected.solverCompatible as boolean;
    const expHasErr = spec.expected.hasError as boolean;
    const valOk = out.value !== null && Math.abs(out.value - expVal) <= 1e-4;
    const passed = valOk && out.solverCompatible === expCompat && (out.error !== null) === expHasErr;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: `val=${expVal}, compat=${expCompat}`,
      actualSummary: `val=${out.value !== null ? round6(out.value) : null}, compat=${out.solverCompatible}`,
      canonicalResult: {
        value: out.value !== null ? round6(out.value) : null,
        solverCompatible: out.solverCompatible,
        hasError: out.error !== null,
      },
    };
  }

  if (spec.kind === 'project_custom_calc') {
    project.calculations.push({
      id: 'custom_probe',
      label: 'Custom Probe',
      unit: '',
      calcType: 'custom',
      formula: spec.formula!,
      solverCompatible: true,
    });
    const res = evaluateProjectCalculations(project, exp).custom_probe;
    const expVal = spec.expected.value as number;
    const expCompat = spec.expected.solverCompatible as boolean;
    const passed =
      res.value !== null &&
      Math.abs(res.value - expVal) <= 1e-4 &&
      res.solverCompatible === expCompat &&
      res.error === null;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: `val=${expVal}, compat=${expCompat}`,
      actualSummary: `val=${res.value !== null ? round6(res.value) : null}, compat=${res.solverCompatible}`,
      canonicalResult: {
        value: res.value !== null ? round6(res.value) : null,
        solverCompatible: res.solverCompatible,
        hasError: res.error !== null,
      },
    };
  }

  if (spec.kind === 'project_calc' || spec.kind === 'project_calc_with_overrides') {
    const res = evaluateProjectCalculations(project, exp)[spec.calcId!];
    const expVal = spec.expected.value as number;
    const expCompat = spec.expected.solverCompatible as boolean;
    const expDeps = spec.expected.dependencies as string[] | undefined;
    const valOk = res.value !== null && Math.abs(res.value - expVal) <= 1e-4;
    const depsOk = !expDeps || JSON.stringify(res.dependencies) === JSON.stringify(expDeps);
    const passed = valOk && res.solverCompatible === expCompat && res.error === null && depsOk;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: `val=${expVal}, compat=${expCompat}`,
      actualSummary: `val=${res.value !== null ? round6(res.value) : null}, deps=[${res.dependencies.join(',')}]`,
      canonicalResult: {
        value: res.value !== null ? round6(res.value) : null,
        dependencies: res.dependencies,
        solverCompatible: res.solverCompatible,
        hasError: res.error !== null,
      },
    };
  }

  if (spec.kind === 'cycle_detection') {
    const allRes = evaluateProjectCalculations(project, exp);
    const affected = (spec.expected.affectedIds as string[]).filter(
      (id) => allRes[id]?.error !== null && allRes[id]?.error?.toLowerCase().includes('circular'),
    );
    const passed = affected.length === (spec.expected.affectedIds as string[]).length;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: `cycleDetected=true on ${(spec.expected.affectedIds as string[]).join(',')}`,
      actualSummary: `detected=${affected.join(',')}`,
      canonicalResult: {
        cycleDetected: passed,
        affectedIds: affected.sort(),
      },
    };
  }

  // project_compat_map
  const allRes = evaluateProjectCalculations(project, exp);
  const actualMap: Record<string, boolean> = {};
  let passed = true;
  for (const [k, expectedFlag] of Object.entries(spec.expected)) {
    actualMap[k] = allRes[k]?.solverCompatible ?? false;
    if (actualMap[k] !== expectedFlag) passed = false;
  }
  return {
    id: spec.id,
    domain: spec.domain,
    name: spec.name,
    passed,
    expectedSummary: canonicalJson(spec.expected),
    actualSummary: canonicalJson(actualMap),
    canonicalResult: actualMap,
  };
}

function runSolverCase(spec: EvalCaseSpec, projectsById: Map<string, ProjectDataset>): EvalCaseOutcome {
  const baseProj = projectsById.get(spec.projectId ?? 'pcr30-film')!;
  const project = cloneProjectWithOverrides(baseProj, spec);
  const res = solveFormulation({
    project,
    experimentId: spec.experimentId ?? project.experiments[0].id,
    ingredientLocks: spec.ingredientLocks ?? {},
    calcConstraints: spec.calcConstraints ?? [],
    objective: spec.objective,
    enforceUncountableZeroRule: spec.enforceUncountableZeroRule ?? true,
  });

  if (spec.kind === 'solve_and_relax') {
    const firstRelax = res.relaxations[0];
    let relaxedStatus = 'none';
    if (firstRelax) {
      const relaxedConstraints = (spec.calcConstraints ?? []).map((c) =>
        c.id === firstRelax.constraintId ? { ...c, target: firstRelax.relaxedTarget } : c,
      );
      const secondRes = solveFormulation({
        project,
        experimentId: spec.experimentId ?? project.experiments[0].id,
        ingredientLocks: spec.ingredientLocks ?? {},
        calcConstraints: relaxedConstraints,
        objective: spec.objective,
        enforceUncountableZeroRule: spec.enforceUncountableZeroRule ?? true,
      });
      relaxedStatus = secondRes.status;
    }
    const passed =
      res.status === spec.expected.initialStatus &&
      relaxedStatus === spec.expected.relaxedStatus &&
      res.relaxations.length >= (spec.expected.minRelaxations as number);

    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: `initial=${spec.expected.initialStatus}, relaxed=${spec.expected.relaxedStatus}`,
      actualSummary: `initial=${res.status}, relaxed=${relaxedStatus}, options=${res.relaxations.length}`,
      canonicalResult: {
        initialStatus: res.status,
        relaxedStatus,
        relaxationCount: res.relaxations.length,
        firstRelaxTarget: firstRelax ? round6(firstRelax.relaxedTarget) : null,
      },
    };
  }

  let passed = res.status === spec.expected.status;
  if (spec.expected.calcs) {
    for (const [k, v] of Object.entries(spec.expected.calcs as Record<string, number>)) {
      const actual = res.solvedCalculations[k];
      if (actual === null || actual === undefined || Math.abs(actual - v) > 1e-3) {
        passed = false;
      }
    }
  }
  if (spec.expected.minCalcs) {
    for (const [k, v] of Object.entries(spec.expected.minCalcs as Record<string, number>)) {
      const actual = res.solvedCalculations[k];
      if (actual === null || actual === undefined || actual < v - 1e-4) {
        passed = false;
      }
    }
  }
  if (spec.expected.maxCalcs) {
    for (const [k, v] of Object.entries(spec.expected.maxCalcs as Record<string, number>)) {
      const actual = res.solvedCalculations[k];
      if (actual === null || actual === undefined || actual > v + 1e-4) {
        passed = false;
      }
    }
  }
  if (spec.expected.totalDeviation !== undefined) {
    if (Math.abs(res.totalDeviation - (spec.expected.totalDeviation as number)) > 1e-3) {
      passed = false;
    }
  }
  if (spec.expected.degreesOfFreedom !== undefined) {
    if (res.degreesOfFreedom !== spec.expected.degreesOfFreedom) {
      passed = false;
    }
  }
  const diagCodes = res.diagnostics.map((d) => d.code).sort();
  if (spec.expected.diagnosticCode) {
    if (!diagCodes.includes(spec.expected.diagnosticCode as typeof diagCodes[number])) {
      passed = false;
    }
  }
  if (spec.expected.iisContains) {
    for (const reqId of spec.expected.iisContains as string[]) {
      if (!res.iisConstraintIds.includes(reqId)) {
        passed = false;
      }
    }
  }

  const canonicalCalcs: Record<string, number | null> = {};
  for (const k of Object.keys(res.solvedCalculations).sort()) {
    const v = res.solvedCalculations[k];
    canonicalCalcs[k] = v !== null ? round6(v) : null;
  }

  return {
    id: spec.id,
    domain: spec.domain,
    name: spec.name,
    passed,
    expectedSummary: canonicalJson(spec.expected),
    actualSummary: `status=${res.status}, dof=${res.degreesOfFreedom}, diags=[${diagCodes.join(',')}]`,
    canonicalResult: {
      status: res.status,
      degreesOfFreedom: res.degreesOfFreedom,
      diagnosticCodes: diagCodes,
      iisConstraintIds: [...res.iisConstraintIds].sort(),
      totalDeviation: round6(res.totalDeviation),
      solvedCalculations: canonicalCalcs,
    },
  };
}

function runUploaderCase(
  spec: EvalCaseSpec,
  projectsById: Map<string, ProjectDataset>,
  samplesById: Map<string, string>,
): EvalCaseOutcome {
  const project = projectsById.get(spec.projectId ?? 'pcr30-film');
  const rawText = samplesById.get(spec.sampleId!) ?? '';
  const parsed = parseInstrumentExport(rawText, project);

  if (spec.kind === 'parse_check') {
    let passed = true;
    if (spec.expected.delimiter !== undefined && parsed.delimiter !== spec.expected.delimiter) passed = false;
    if (
      spec.expected.singleChannelAvoided !== undefined &&
      parsed.singleChannelAvoided !== spec.expected.singleChannelAvoided
    ) {
      passed = false;
    }
    if (spec.expected.rowCount !== undefined && parsed.rows.length !== spec.expected.rowCount) passed = false;
    if (spec.expected.columnCount !== undefined && parsed.columns.length !== spec.expected.columnCount) {
      passed = false;
    }
    if (spec.expected.preambleCount !== undefined && parsed.preambleLines.length !== spec.expected.preambleCount) {
      passed = false;
    }
    if (spec.expected.headerRowIndex !== undefined && parsed.headerRowIndex !== spec.expected.headerRowIndex) {
      passed = false;
    }
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: canonicalJson(spec.expected),
      actualSummary: `delim=${JSON.stringify(parsed.delimiter)}, rows=${parsed.rows.length}, preamble=${parsed.preambleLines.length}`,
      canonicalResult: {
        delimiter: parsed.delimiter,
        singleChannelAvoided: parsed.singleChannelAvoided,
        preambleCount: parsed.preambleLines.length,
        headerRowIndex: parsed.headerRowIndex,
        columnCount: parsed.columns.length,
        rowCount: parsed.rows.length,
      },
    };
  }

  if (spec.kind === 'row_value_check') {
    const row = parsed.rows.find((r) => r.experimentName === spec.targetExperiment);
    let passed = Boolean(row);
    if (spec.expected.decimalSeparator && parsed.decimalSeparator !== spec.expected.decimalSeparator) {
      passed = false;
    }
    const actualVals: Record<string, number | null> = {};
    if (row && spec.expected.values) {
      for (const [k, v] of Object.entries(spec.expected.values as Record<string, number>)) {
        const av = row.values[k] ?? null;
        actualVals[k] = av !== null ? round6(av) : null;
        if (av === null || Math.abs(av - v) > 1e-4) passed = false;
      }
    }
    const actualUnits: Record<string, string | null> = {};
    if (spec.expected.units) {
      for (const [hdr, expUnit] of Object.entries(spec.expected.units as Record<string, string>)) {
        const col = parsed.columns.find((c) => c.rawHeader === hdr);
        actualUnits[hdr] = col?.detectedUnit ?? null;
        if (col?.detectedUnit !== expUnit) passed = false;
      }
    }
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: canonicalJson(spec.expected),
      actualSummary: `dec=${parsed.decimalSeparator}, vals=${canonicalJson(actualVals)}`,
      canonicalResult: {
        decimalSeparator: parsed.decimalSeparator,
        values: actualVals,
        units: actualUnits,
      },
    };
  }

  if (spec.kind === 'censored_check') {
    const row = parsed.rows.find((r) => r.experimentName === spec.targetExperiment);
    const val = row?.values[spec.fieldId!] ?? null;
    const flag = row?.censoredFlags[spec.fieldId!] ?? null;
    const passed =
      val !== null &&
      Math.abs(val - (spec.expected.numericValue as number)) < 1e-6 &&
      flag === spec.expected.censoredFlag;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: canonicalJson(spec.expected),
      actualSummary: `val=${val}, flag=${flag}`,
      canonicalResult: {
        numericValue: val !== null ? round6(val) : null,
        censoredFlag: flag,
      },
    };
  }

  if (spec.kind === 'mapping_check') {
    const actualMap: Record<string, string | null> = {};
    let passed = true;
    for (const [hdr, expField] of Object.entries(spec.expected as Record<string, string>)) {
      const col = parsed.columns.find((c) => c.rawHeader === hdr);
      actualMap[hdr] = col?.mappedFieldId ?? null;
      if (actualMap[hdr] !== expField) passed = false;
    }
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: canonicalJson(spec.expected),
      actualSummary: canonicalJson(actualMap),
      canonicalResult: actualMap,
    };
  }

  if (spec.kind === 'curve_schema_check') {
    const xCol = parsed.columns.find((c) => c.detectedType === 'curve_x');
    const yCol = parsed.columns.find((c) => c.detectedType === 'curve_y');
    const passed =
      parsed.delimiter === spec.expected.delimiter &&
      parsed.singleChannelAvoided === spec.expected.singleChannelAvoided &&
      parsed.parserSpec.hasCurveData === spec.expected.hasCurveData &&
      xCol?.rawHeader === spec.expected.curveXHeader &&
      yCol?.rawHeader === spec.expected.curveYHeader;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: canonicalJson(spec.expected),
      actualSummary: `delim=${JSON.stringify(parsed.delimiter)}, curveX=${xCol?.rawHeader}, curveY=${yCol?.rawHeader}`,
      canonicalResult: {
        delimiter: parsed.delimiter,
        singleChannelAvoided: parsed.singleChannelAvoided,
        hasCurveData: parsed.parserSpec.hasCurveData,
        curveXHeader: xCol?.rawHeader ?? null,
        curveYHeader: yCol?.rawHeader ?? null,
      },
    };
  }

  if (spec.kind === 'curve_series_check') {
    const ptsCounts = parsed.curves.map((c) => c.points.length);
    const passed =
      parsed.curves.length === spec.expected.curveCount &&
      ptsCounts.every((n) => n === spec.expected.pointsPerCurve) &&
      parsed.rows.length === spec.expected.scalarRowCount;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: canonicalJson(spec.expected),
      actualSummary: `curves=${parsed.curves.length}, pts=[${ptsCounts.join(',')}], scalarRows=${parsed.rows.length}`,
      canonicalResult: {
        curveCount: parsed.curves.length,
        pointsPerCurve: ptsCounts,
        scalarRowCount: parsed.rows.length,
      },
    };
  }

  // warning_check
  const codes = Array.from(new Set(parsed.warnings.map((w) => w.code))).sort();
  const reqCodes = spec.expected.warningCodes as string[];
  const passed =
    parsed.delimiter === spec.expected.delimiter && reqCodes.every((c) => codes.includes(c));
  return {
    id: spec.id,
    domain: spec.domain,
    name: spec.name,
    passed,
    expectedSummary: canonicalJson(spec.expected),
    actualSummary: `delim=${parsed.delimiter}, warnings=[${codes.join(',')}]`,
    canonicalResult: {
      delimiter: parsed.delimiter,
      warningCodes: codes,
    },
  };
}

function buildFeatureX(
  project: ProjectDataset,
  ingredients: Record<string, number | null>,
  processParams: Record<string, number>,
): number[] {
  const vec: number[] = [];
  for (const ing of project.ingredients) vec.push(ingredients[ing.id] ?? 0);
  for (const pp of project.processParams) vec.push(processParams[pp.id] ?? pp.defaultValue);
  return vec;
}

function runMlGpCase(spec: EvalCaseSpec, projectsById: Map<string, ProjectDataset>): EvalCaseOutcome {
  if (spec.kind === 'spec_prob') {
    const prob = computeSpecFeasibilityProb(spec.spec, spec.mean!, spec.std!);
    const expProb = spec.expected.prob as number;
    const tol = spec.expected.tol as number;
    const passed = Math.abs(prob - expProb) <= tol;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: `prob=${expProb} +/- ${tol}`,
      actualSummary: `prob=${round6(prob)}`,
      canonicalResult: { prob: round6(prob) },
    };
  }

  if (spec.kind === 'gp_interpolation' || spec.kind === 'gp_uncertainty_growth' || spec.kind === 'gp_loo_metrics') {
    const project = projectsById.get(spec.projectId ?? 'pcr30-film')!;
    const outDef = project.outputs.find((o) => o.id === spec.outputId)!;
    const X: number[][] = [];
    const y: number[] = [];
    for (const exp of project.experiments) {
      const v = exp.outputs[outDef.id];
      if (v !== null && v !== undefined) {
        X.push(buildFeatureX(project, exp.ingredients, exp.processParams));
        y.push(v);
      }
    }
    const model = fitGaussianProcessModel(outDef.id, outDef.label, X, y);

    if (spec.kind === 'gp_interpolation') {
      const targetExp = project.experiments.find((e) => e.id === spec.experimentId)!;
      const feat = buildFeatureX(project, targetExp.ingredients, targetExp.processParams);
      const pred = predictGaussianProcess(model, feat);
      const actual = targetExp.outputs[outDef.id]!;
      const absErr = Math.abs(pred.mean - actual);
      const passed = absErr <= (spec.expected.maxAbsError as number);
      return {
        id: spec.id,
        domain: spec.domain,
        name: spec.name,
        passed,
        expectedSummary: `absErr <= ${spec.expected.maxAbsError}`,
        actualSummary: `pred=${round6(pred.mean)}, actual=${actual}, absErr=${round6(absErr)}`,
        canonicalResult: {
          predictedMean: round6(pred.mean),
          predictedStd: round6(pred.std),
          absError: round6(absErr),
        },
      };
    }

    if (spec.kind === 'gp_uncertainty_growth') {
      const trainExp = project.experiments.find((e) => e.id === spec.experimentId)!;
      const trainPred = predictGaussianProcess(
        model,
        buildFeatureX(project, trainExp.ingredients, trainExp.processParams),
      );
      const farPred = predictGaussianProcess(
        model,
        buildFeatureX(project, spec.farPoint!.ingredients, spec.farPoint!.processParams),
      );
      const ratio = farPred.std / Math.max(trainPred.std, 1e-9);
      const passed = ratio >= (spec.expected.minStdRatio as number) && farPred.std > trainPred.std;
      return {
        id: spec.id,
        domain: spec.domain,
        name: spec.name,
        passed,
        expectedSummary: `stdRatio >= ${spec.expected.minStdRatio}`,
        actualSummary: `trainStd=${round6(trainPred.std)}, farStd=${round6(farPred.std)}, ratio=${round6(ratio)}`,
        canonicalResult: {
          trainStd: round6(trainPred.std),
          farStd: round6(farPred.std),
          stdRatio: round6(ratio),
        },
      };
    }

    // gp_loo_metrics
    const passed =
      model.looR2 >= (spec.expected.minLooR2 as number) &&
      model.looRmse <= (spec.expected.maxLooRmse as number);
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: `looR2 >= ${spec.expected.minLooR2}, looRmse <= ${spec.expected.maxLooRmse}`,
      actualSummary: `looR2=${round6(model.looR2)}, looRmse=${round6(model.looRmse)}`,
      canonicalResult: {
        looR2: round6(model.looR2),
        looRmse: round6(model.looRmse),
        lengthScale: round6(model.lengthScale),
      },
    };
  }

  if (spec.kind === 'suggest_simplex') {
    const project = projectsById.get(spec.projectId ?? 'pcr30-film')!;
    const res = runBayesianSuggest(project, { seed: 42 });
    const sums = res.suggestions.map((s) =>
      round6(Object.values(s.ingredients).reduce((a, b) => a + b, 0)),
    );
    const boundsOk = res.suggestions.every((s) =>
      project.ingredients.every((ing) => {
        const v = s.ingredients[ing.id];
        return v >= ing.minWt - 1e-6 && v <= ing.maxWt + 1e-6;
      }),
    );
    const tol = spec.expected.tol as number;
    const passed =
      res.suggestions.length === spec.expected.candidateCount &&
      sums.every((sm) => Math.abs(sm - (spec.expected.sumTarget as number)) <= tol) &&
      boundsOk;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: `4 candidates summing to 100 within bounds`,
      actualSummary: `count=${res.suggestions.length}, sums=[${sums.join(',')}], boundsOk=${boundsOk}`,
      canonicalResult: {
        candidateCount: res.suggestions.length,
        sums,
        boundsOk,
      },
    };
  }

  if (spec.kind === 'suggest_split') {
    const project = projectsById.get(spec.projectId ?? 'pcr30-film')!;
    const res = runBayesianSuggest(project, { seed: 42 });
    const exploit = res.suggestions.filter((s) => s.strategy === 'exploitation');
    const explore = res.suggestions.filter((s) => s.strategy === 'exploration');
    const avgExploitStd =
      exploit.reduce((a, s) => a + (s.predictions[res.primaryOutputId]?.std ?? 0), 0) /
      Math.max(1, exploit.length);
    const avgExploreStd =
      explore.reduce((a, s) => a + (s.predictions[res.primaryOutputId]?.std ?? 0), 0) /
      Math.max(1, explore.length);
    const passed =
      exploit.length === spec.expected.exploitationCount &&
      explore.length === spec.expected.explorationCount &&
      avgExploreStd > avgExploitStd;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: `2 exploit + 2 explore, exploreStd > exploitStd`,
      actualSummary: `exploitStd=${round6(avgExploitStd)}, exploreStd=${round6(avgExploreStd)}`,
      canonicalResult: {
        exploitationCount: exploit.length,
        explorationCount: explore.length,
        avgExploitStd: round6(avgExploitStd),
        avgExploreStd: round6(avgExploreStd),
      },
    };
  }

  if (spec.kind === 'multi_project_suggest') {
    const summaries: Record<string, { count: number; primaryR2: number }> = {};
    let passed = true;
    for (const pid of spec.projectIds ?? []) {
      const proj = projectsById.get(pid)!;
      const res = runBayesianSuggest(proj, { seed: 42 });
      const primaryMetric = res.models.find((m) => m.outputId === res.primaryOutputId);
      const r2 = primaryMetric ? round6(primaryMetric.looR2) : 0;
      summaries[pid] = { count: res.suggestions.length, primaryR2: r2 };
      if (
        res.suggestions.length !== spec.expected.suggestionsPerProject ||
        r2 < (spec.expected.minR2 as number)
      ) {
        passed = false;
      }
    }
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: canonicalJson(spec.expected),
      actualSummary: canonicalJson(summaries),
      canonicalResult: summaries,
    };
  }

  // closed_loop_improve
  const baseProj = projectsById.get(spec.projectId ?? 'pcr30-film')!;
  const project = cloneProjectWithOverrides(baseProj, spec);
  const baseline = project.experiments.find((e) => e.id === 'exp-pcr30-v1')!;
  const suggestRes = runBayesianSuggest(project, { seed: 42 });
  const topCandidate = suggestRes.suggestions[0];
  const labOutputs = simulateLabMeasurements(
    project,
    topCandidate.ingredients,
    topCandidate.processParams,
  );
  const calcs = evaluateProjectCalculations(
    project,
    topCandidate.ingredients,
    topCandidate.processParams,
  );

  let passesAllSpecs = true;
  for (const s of project.specs) {
    const actual = s.source === 'calculation' ? calcs[s.key]?.value : labOutputs[s.key];
    if (evaluateSpecStatus(s, actual) !== 'pass') {
      passesAllSpecs = false;
      break;
    }
  }
  const beatsBaselineDart = (labOutputs.dart_impact ?? 0) > (baseline.outputs.dart_impact ?? 0);
  const passed = passesAllSpecs && beatsBaselineDart;

  return {
    id: spec.id,
    domain: spec.domain,
    name: spec.name,
    passed,
    expectedSummary: `beatsBaselineDart=true, passesAllSpecs=true`,
    actualSummary: `dart=${labOutputs.dart_impact} vs ${baseline.outputs.dart_impact}, allPass=${passesAllSpecs}`,
    canonicalResult: {
      candidateLabel: topCandidate.label,
      simulatedDart: round6(labOutputs.dart_impact ?? 0),
      simulatedMfi: round6(labOutputs.mfi ?? 0),
      beatsBaselineDart,
      passesAllSpecs,
    },
  };
}

function runQuerySdkCase(spec: EvalCaseSpec, projectsById: Map<string, ProjectDataset>): EvalCaseOutcome {
  if (spec.kind === 'column_width') {
    const width = computeColumnWidth(spec.column!);
    const passed = width === spec.expected.width;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: `width=${spec.expected.width}`,
      actualSummary: `width=${width}`,
      canonicalResult: { width },
    };
  }

  if (spec.kind === 'sdk_budget') {
    const filters = buildPatternFilters(spec.specPattern!);
    const budget = validateSdkQueryBudget(filters);
    let passed = true;
    for (const [k, expV] of Object.entries(spec.expected)) {
      const actV = (budget as unknown as Record<string, unknown>)[k];
      if (actV !== expV) passed = false;
    }
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: canonicalJson(spec.expected),
      actualSummary: `width=${budget.filterWidth}(+${1}), vals=${budget.totalValueCount}, page=${budget.fetchPageAllowed}, all=${budget.allAllowed}, splits=${budget.splitRequestCount}`,
      canonicalResult: {
        filterWidth: budget.filterWidth,
        filterWidthWithCursor: budget.filterWidthWithCursor,
        totalValueCount: budget.totalValueCount,
        totalValueCountWithCursor: budget.totalValueCountWithCursor,
        exceedsPerFilterCap: budget.exceedsPerFilterCap,
        exceedsTotalValueCap: budget.exceedsTotalValueCap,
        exceedsWidthCap: budget.exceedsWidthCap,
        fetchPageAllowed: budget.fetchPageAllowed,
        allAllowed: budget.allAllowed,
        splitRequestCount: budget.splitRequestCount,
        chunkSize: budget.chunkSize,
      },
    };
  }

  if (spec.kind === 'nl_parse') {
    const project = projectsById.get(spec.projectId ?? 'pcr30-film')!;
    const filters = parseNaturalLanguageQuery(spec.query!, project);
    const budget = validateSdkQueryBudget(filters);
    const hasTransitive = filters.some((f) => f.column.kind === 'transitive');
    const passed =
      filters.length === spec.expected.filterCount &&
      budget.filterWidth === spec.expected.filterWidth &&
      hasTransitive === spec.expected.hasTransitive;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: canonicalJson(spec.expected),
      actualSummary: `filters=${filters.length}, width=${budget.filterWidth}, transitive=${hasTransitive}`,
      canonicalResult: {
        filterCount: filters.length,
        filterWidth: budget.filterWidth,
        hasTransitive,
        operators: filters.map((f) => f.operator),
      },
    };
  }

  if (spec.kind === 'sql_plan') {
    const project = projectsById.get(spec.projectId ?? 'pcr30-film')!;
    const plan = planStructuredQuery(project, spec.query!);
    const hasLotJoin = plan.compiledSql.includes('JOIN ingredient_lots');
    const hasPlaceholders =
      plan.compiledSql.includes('$1') &&
      plan.compiledSql.includes(`$${plan.sqlParams.length}`) &&
      !plan.compiledSql.includes("'Dow'");
    const passed =
      plan.sqlParams.length === spec.expected.paramCount &&
      hasLotJoin === spec.expected.hasLotJoin &&
      hasPlaceholders === spec.expected.hasPlaceholders;
    return {
      id: spec.id,
      domain: spec.domain,
      name: spec.name,
      passed,
      expectedSummary: canonicalJson(spec.expected),
      actualSummary: `params=${plan.sqlParams.length}, lotJoin=${hasLotJoin}, parameterized=${hasPlaceholders}`,
      canonicalResult: {
        paramCount: plan.sqlParams.length,
        hasLotJoin,
        hasPlaceholders,
        matchedCount: plan.matchedExperiments.length,
      },
    };
  }

  // objective_rank
  const project = projectsById.get(spec.projectId ?? 'pcr30-film')!;
  const ranked = rankObjectiveSearch(project);
  const top = ranked[0];
  const passed =
    Boolean(top) &&
    top.experimentName === spec.expected.topExperimentName &&
    top.missedCount === spec.expected.topMissedCount &&
    Math.abs(top.totalMissScore - (spec.expected.topMissScore as number)) < 1e-6;
  return {
    id: spec.id,
    domain: spec.domain,
    name: spec.name,
    passed,
    expectedSummary: canonicalJson(spec.expected),
    actualSummary: `top=${top?.experimentName}, missed=${top?.missedCount}, score=${top?.totalMissScore}`,
    canonicalResult: {
      topExperimentName: top?.experimentName ?? null,
      topMissedCount: top?.missedCount ?? null,
      topMissScore: top ? round6(top.totalMissScore) : null,
      rankedOrderTop3: ranked.slice(0, 3).map((r) => r.experimentName),
    },
  };
}

export function runDeterministicEvalHarness(): EvalHarnessReport {
  const projects = getInitialProjects();
  const projectsById = new Map<string, ProjectDataset>();
  for (const p of projects) projectsById.set(p.id, p);

  const samples = getInstrumentSamples();
  const samplesById = new Map<string, string>();
  for (const s of samples) samplesById.set(s.id, s.rawText);

  const cases: EvalCaseOutcome[] = [];
  const byDomain: Record<string, { total: number; passed: number }> = {};

  for (const spec of EVAL_CASES) {
    let outcome: EvalCaseOutcome;
    switch (spec.domain) {
      case 'formula':
        outcome = runFormulaCase(spec, projectsById);
        break;
      case 'solver':
        outcome = runSolverCase(spec, projectsById);
        break;
      case 'uploader':
        outcome = runUploaderCase(spec, projectsById, samplesById);
        break;
      case 'ml_gp':
        outcome = runMlGpCase(spec, projectsById);
        break;
      case 'query_sdk':
        outcome = runQuerySdkCase(spec, projectsById);
        break;
    }
    cases.push(outcome);
    if (!byDomain[spec.domain]) {
      byDomain[spec.domain] = { total: 0, passed: 0 };
    }
    byDomain[spec.domain].total += 1;
    if (outcome.passed) {
      byDomain[spec.domain].passed += 1;
    }
  }

  const passed = cases.filter((c) => c.passed).length;
  const total = cases.length;

  const parityPayload = cases.map((c) => ({
    id: c.id,
    domain: c.domain,
    passed: c.passed,
    result: c.canonicalResult,
  }));
  const parityDigestSha256 = sha256Hex(canonicalJson(parityPayload));

  return {
    total,
    passed,
    failed: total - passed,
    byDomain,
    parityDigestSha256,
    cases,
  };
}
