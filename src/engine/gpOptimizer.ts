import { evaluateSpecStatus } from './datasets';
import { evaluateProjectCalculations } from './formulaEngine';
import type {
  GPModelMetrics,
  MLSuggestResult,
  OutputDef,
  OutputPrediction,
  ProjectDataset,
  ProjectSpec,
  RegressionSummary,
  SuggestedCandidate,
} from './types';

export interface TrainedGPModel {
  outputId: string;
  label: string;
  xTrainNorm: number[][];
  xMean: number[];
  xStd: number[];
  yMean: number;
  yStd: number;
  lengthScale: number;
  noiseSigma: number;
  cholL: number[][];
  alpha: number[];
  looRmse: number;
  looR2: number;
  trainingCount: number;
}

export interface MLSuggestOptions {
  primaryOutputId?: string;
  numCandidates?: number;
  seed?: number;
  lengthScale?: number;
  noiseSigma?: number;
}

const HALTON_PRIMES = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];

export function normalPdf(z: number): number {
  return Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
}

// Abramowitz & Stegun 7.1.26 / 26.2.17 (max error < 7.5e-8, bit-consistent in JS and Python)
export function normalCdf(z: number): number {
  if (z < -8) return 0;
  if (z > 8) return 1;
  const sign = z < 0 ? -1 : 1;
  const x = Math.abs(z) / Math.sqrt(2);
  const t = 1 / (1 + 0.3275911 * x);
  const a1 = 0.254829592;
  const a2 = -0.284496736;
  const a3 = 1.421413741;
  const a4 = -1.453152027;
  const a5 = 1.061405429;
  const erf = 1 - (((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t) * Math.exp(-x * x);
  return 0.5 * (1 + sign * erf);
}

export function computeSpecFeasibilityProb(
  spec: ProjectSpec | undefined,
  mean: number,
  std: number,
): number {
  if (!spec) return 1;
  const s = Math.max(std, 1e-9);
  if (spec.operator === '>=') {
    const minVal = spec.min ?? -Infinity;
    return 1 - normalCdf((minVal - mean) / s);
  }
  if (spec.operator === '<=') {
    const maxVal = spec.max ?? Infinity;
    return normalCdf((maxVal - mean) / s);
  }
  const minVal = spec.min ?? -Infinity;
  const maxVal = spec.max ?? Infinity;
  const p = normalCdf((maxVal - mean) / s) - normalCdf((minVal - mean) / s);
  return Math.max(0, Math.min(1, p));
}

export function computeRegressionAndSpc(
  pointsOrXs: Array<{ x: number; y: number }> | number[],
  ys?: number[],
): RegressionSummary {
  const pts: Array<{ x: number; y: number }> = Array.isArray(pointsOrXs) &&
    pointsOrXs.length > 0 &&
    typeof pointsOrXs[0] === 'number'
    ? (pointsOrXs as number[]).map((x, idx) => ({ x, y: ys?.[idx] ?? 0 }))
    : (pointsOrXs as Array<{ x: number; y: number }>);

  const n = pts.length;
  if (n === 0) {
    return { slope: 0, intercept: 0, rSquared: 0, meanY: 0, stdY: 0, ucl3Sigma: 0, lcl3Sigma: 0 };
  }

  let sumX = 0;
  let sumY = 0;
  for (const p of pts) {
    sumX += p.x;
    sumY += p.y;
  }
  const meanX = sumX / n;
  const meanY = sumY / n;

  if (n === 1) {
    return {
      slope: 0,
      intercept: meanY,
      rSquared: 0,
      meanY,
      stdY: 0,
      ucl3Sigma: meanY,
      lcl3Sigma: meanY,
    };
  }

  let ssX = 0;
  let ssY = 0;
  let spXY = 0;
  for (const p of pts) {
    const dx = p.x - meanX;
    const dy = p.y - meanY;
    ssX += dx * dx;
    ssY += dy * dy;
    spXY += dx * dy;
  }

  const slope = ssX > 1e-12 ? spXY / ssX : 0;
  const intercept = meanY - slope * meanX;

  let ssRes = 0;
  for (const p of pts) {
    const pred = slope * p.x + intercept;
    const err = p.y - pred;
    ssRes += err * err;
  }
  const rSquared = ssY > 1e-12 ? Math.max(0, Math.min(1, 1 - ssRes / ssY)) : 0;
  const stdY = Math.sqrt(ssY / (n - 1));

  return {
    slope,
    intercept,
    rSquared,
    meanY,
    stdY,
    ucl3Sigma: meanY + 3 * stdY,
    lcl3Sigma: meanY - 3 * stdY,
  };
}

function rbfKernel(a: number[], b: number[], lengthScale: number): number {
  let sqDist = 0;
  for (let i = 0; i < a.length; i += 1) {
    const d = a[i] - b[i];
    sqDist += d * d;
  }
  return Math.exp(-sqDist / (2 * lengthScale * lengthScale));
}

function choleskyDecompose(A: number[][]): number[][] {
  const n = A.length;
  const jitters = [0, 1e-8, 1e-6, 1e-4];

  for (const jitter of jitters) {
    const L: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
    let ok = true;
    for (let i = 0; i < n; i += 1) {
      for (let j = 0; j <= i; j += 1) {
        let sum = A[i][j] + (i === j ? jitter : 0);
        for (let k = 0; k < j; k += 1) {
          sum -= L[i][k] * L[j][k];
        }
        if (i === j) {
          if (sum <= 1e-12) {
            ok = false;
            break;
          }
          L[i][j] = Math.sqrt(sum);
        } else {
          L[i][j] = sum / L[j][j];
        }
      }
      if (!ok) break;
    }
    if (ok) return L;
  }

  throw new Error('Cholesky decomposition failed: matrix not positive definite');
}

function solveLower(L: number[][], b: number[]): number[] {
  const n = L.length;
  const x = new Array<number>(n).fill(0);
  for (let i = 0; i < n; i += 1) {
    let sum = b[i];
    for (let k = 0; k < i; k += 1) {
      sum -= L[i][k] * x[k];
    }
    x[i] = sum / L[i][i];
  }
  return x;
}

function solveUpperFromLower(L: number[][], b: number[]): number[] {
  const n = L.length;
  const x = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i -= 1) {
    let sum = b[i];
    for (let k = i + 1; k < n; k += 1) {
      sum -= L[k][i] * x[k];
    }
    x[i] = sum / L[i][i];
  }
  return x;
}

function buildSingleGp(
  outputId: string,
  label: string,
  xTrainNorm: number[][],
  xMean: number[],
  xStd: number[],
  yRaw: number[],
  yMean: number,
  yStd: number,
  yNorm: number[],
  lengthScale: number,
  noiseSigma: number,
): TrainedGPModel {
  const n = xTrainNorm.length;
  const K: number[][] = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const noiseVar = noiseSigma * noiseSigma;

  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j <= i; j += 1) {
      const kval = rbfKernel(xTrainNorm[i], xTrainNorm[j], lengthScale) + (i === j ? noiseVar : 0);
      K[i][j] = kval;
      K[j][i] = kval;
    }
  }

  const L = choleskyDecompose(K);
  const u = solveLower(L, yNorm);
  const alpha = solveUpperFromLower(L, u);

  // Exact Leave-One-Out CV via K^{-1} diagonal (Rasmussen & Williams Eq. 5.12)
  let sse = 0;
  let sst = 0;
  for (let i = 0; i < n; i += 1) {
    const ei = new Array<number>(n).fill(0);
    ei[i] = 1;
    const li = solveLower(L, ei);
    const kInvCol = solveUpperFromLower(L, li);
    const diagInv = Math.max(kInvCol[i], 1e-12);
    const looPredNorm = yNorm[i] - alpha[i] / diagInv;
    const looPred = yMean + yStd * looPredNorm;
    const err = yRaw[i] - looPred;
    sse += err * err;
    const dy = yRaw[i] - yMean;
    sst += dy * dy;
  }

  const looRmse = Math.sqrt(sse / Math.max(1, n));
  const looR2 = sst > 1e-12 ? 1 - sse / sst : 0;

  return {
    outputId,
    label,
    xTrainNorm,
    xMean,
    xStd,
    yMean,
    yStd,
    lengthScale,
    noiseSigma,
    cholL: L,
    alpha,
    looRmse,
    looR2,
    trainingCount: n,
  };
}

export function fitGaussianProcessModel(
  outputId: string,
  label: string,
  X: number[][],
  y: number[],
  fixedLengthScale?: number,
  fixedNoiseSigma?: number,
): TrainedGPModel {
  const n = X.length;
  const d = X[0]?.length ?? 0;

  const xMean = new Array<number>(d).fill(0);
  const xStd = new Array<number>(d).fill(1);
  for (let j = 0; j < d; j += 1) {
    let s = 0;
    for (let i = 0; i < n; i += 1) s += X[i][j];
    xMean[j] = s / Math.max(1, n);
    let sq = 0;
    for (let i = 0; i < n; i += 1) {
      const diff = X[i][j] - xMean[j];
      sq += diff * diff;
    }
    const std = Math.sqrt(sq / Math.max(1, n));
    xStd[j] = std > 1e-6 ? std : 1;
  }

  const xTrainNorm = X.map((row) => row.map((v, j) => (v - xMean[j]) / xStd[j]));
  const yMean = y.reduce((a, b) => a + b, 0) / Math.max(1, n);
  const yVar = y.reduce((a, b) => a + (b - yMean) * (b - yMean), 0) / Math.max(1, n);
  const yStd = Math.sqrt(yVar) > 1e-6 ? Math.sqrt(yVar) : 1;
  const yNorm = y.map((v) => (v - yMean) / yStd);

  const noiseSigma = fixedNoiseSigma ?? 0.025;
  if (fixedLengthScale !== undefined) {
    return buildSingleGp(
      outputId,
      label,
      xTrainNorm,
      xMean,
      xStd,
      y,
      yMean,
      yStd,
      yNorm,
      fixedLengthScale,
      noiseSigma,
    );
  }

  // Deterministic length scale selection minimizing exact LOO RMSE
  const lengthCandidates = [1.2, 1.8, 2.6, 3.8, 5.2];
  let bestModel: TrainedGPModel | null = null;
  for (const ls of lengthCandidates) {
    const model = buildSingleGp(
      outputId,
      label,
      xTrainNorm,
      xMean,
      xStd,
      y,
      yMean,
      yStd,
      yNorm,
      ls,
      noiseSigma,
    );
    if (!bestModel || model.looRmse < bestModel.looRmse - 1e-9) {
      bestModel = model;
    }
  }
  return bestModel!;
}

export function predictGaussianProcess(
  model: TrainedGPModel,
  xRaw: number[],
): { mean: number; std: number } {
  const z = xRaw.map((v, j) => (v - model.xMean[j]) / model.xStd[j]);
  const n = model.xTrainNorm.length;
  const kStar = new Array<number>(n);
  let meanNorm = 0;

  for (let i = 0; i < n; i += 1) {
    const kv = rbfKernel(z, model.xTrainNorm[i], model.lengthScale);
    kStar[i] = kv;
    meanNorm += kv * model.alpha[i];
  }

  const v = solveLower(model.cholL, kStar);
  let vDotV = 0;
  for (let i = 0; i < n; i += 1) {
    vDotV += v[i] * v[i];
  }
  const varNorm = Math.max(1e-10, 1.0 - vDotV);

  return {
    mean: model.yMean + model.yStd * meanNorm,
    std: model.yStd * Math.sqrt(varNorm),
  };
}

function haltonValue(index: number, base: number): number {
  let f = 1;
  let r = 0;
  let i = index;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

function projectOntoBoxSimplex(
  raw: number[],
  lower: number[],
  upper: number[],
  targetSum = 100,
): number[] {
  const n = raw.length;
  const x = raw.map((v, i) => Math.max(lower[i], Math.min(upper[i], v)));

  for (let iter = 0; iter < 30; iter += 1) {
    let sum = 0;
    for (let i = 0; i < n; i += 1) sum += x[i];
    const deficit = targetSum - sum;
    if (Math.abs(deficit) < 1e-9) break;

    const freeIndices: number[] = [];
    for (let i = 0; i < n; i += 1) {
      if (deficit > 0 && x[i] < upper[i] - 1e-9) {
        freeIndices.push(i);
      } else if (deficit < 0 && x[i] > lower[i] + 1e-9) {
        freeIndices.push(i);
      }
    }
    if (freeIndices.length === 0) break;

    const delta = deficit / freeIndices.length;
    for (const idx of freeIndices) {
      x[idx] = Math.max(lower[idx], Math.min(upper[idx], x[idx] + delta));
    }
  }

  // Round to 2 decimal places while preserving exact targetSum = 100.00
  const rounded = x.map((v) => Math.round(v * 100) / 100);
  const roundedSum = Math.round(rounded.reduce((a, b) => a + b, 0) * 100) / 100;
  const residual = Math.round((targetSum - roundedSum) * 100) / 100;

  if (Math.abs(residual) > 1e-9) {
    // Apply residual to largest slack variable that remains within [lower, upper]
    let adjustIdx = -1;
    let bestRoom = -1;
    for (let i = 0; i < n; i += 1) {
      const candidate = Math.round((rounded[i] + residual) * 100) / 100;
      if (candidate >= lower[i] - 1e-9 && candidate <= upper[i] + 1e-9) {
        const room = Math.min(candidate - lower[i], upper[i] - candidate);
        if (room > bestRoom) {
          bestRoom = room;
          adjustIdx = i;
        }
      }
    }
    if (adjustIdx !== -1) {
      rounded[adjustIdx] = Math.round((rounded[adjustIdx] + residual) * 100) / 100;
    }
  }

  return rounded;
}

function l1Distance(a: Record<string, number>, b: Record<string, number>, keys: string[]): number {
  let d = 0;
  for (const k of keys) {
    d += Math.abs((a[k] ?? 0) - (b[k] ?? 0));
  }
  return d;
}

function computeExpectedImprovement(
  outputDef: OutputDef,
  mean: number,
  std: number,
  bestObserved: number,
): number {
  const s = Math.max(std, 1e-9);
  if (outputDef.higherIsBetter === true) {
    const imp = mean - bestObserved;
    const z = imp / s;
    return Math.max(0, imp * normalCdf(z) + s * normalPdf(z));
  }
  if (outputDef.higherIsBetter === false) {
    const imp = bestObserved - mean;
    const z = imp / s;
    return Math.max(0, imp * normalCdf(z) + s * normalPdf(z));
  }
  // Target-centered output
  const target = outputDef.targetCenter ?? bestObserved;
  const bestDist = Math.abs(bestObserved - target);
  const predDist = Math.abs(mean - target);
  const imp = bestDist - predDist;
  const z = imp / s;
  return Math.max(0, imp * normalCdf(z) + s * normalPdf(z));
}

function extractFeatureVector(
  project: ProjectDataset,
  ingredients: Record<string, number | null>,
  processParams: Record<string, number>,
): number[] {
  const vec: number[] = [];
  for (const ing of project.ingredients) {
    vec.push(ingredients[ing.id] ?? 0);
  }
  for (const pp of project.processParams) {
    vec.push(processParams[pp.id] ?? pp.defaultValue);
  }
  return vec;
}

export function simulateLabMeasurements(
  project: ProjectDataset,
  ingredients: Record<string, number>,
  processParams: Record<string, number>,
): Record<string, number> {
  if (project.id === 'pcr30-film') {
    const lldpe = ingredients.lldpe_c6 ?? 0;
    const pcr = ingredients.pcr_pe ?? 0;
    const ldpe = ingredients.ldpe ?? 0;
    const slip = ingredients.slip_mb ?? 0;
    const ao = ingredients.ao_mb ?? 0;
    const meltTemp = processParams.melt_temp ?? 215;

    const pcrExcess = Math.max(0, pcr - 36);
    const dartImpact =
      40 +
      3.05 * lldpe +
      0.72 * pcr +
      1.45 * ldpe +
      11.0 * ao -
      4.2 * slip -
      0.055 * (meltTemp - 210) * (meltTemp - 210) -
      0.045 * pcrExcess * pcrExcess;
    const mfi =
      0.42 +
      0.0042 * lldpe +
      0.0085 * pcr +
      0.0135 * ldpe -
      0.02 * ao +
      0.009 * (meltTemp - 210);
    const haze =
      4.2 +
      0.04 * lldpe +
      0.165 * pcr +
      0.06 * ldpe +
      0.45 * slip +
      0.02 * Math.abs(meltTemp - 212);

    return {
      dart_impact: Math.round(dartImpact * 100) / 100,
      mfi: Math.round(mfi * 1000) / 1000,
      haze: Math.round(haze * 100) / 100,
    };
  }

  if (project.id === 'ht-grease') {
    const g3 = ingredients.group3_oil ?? 0;
    const pao = ingredients.pao6 ?? 0;
    const ester = ingredients.synth_ester ?? 0;
    const soap = ingredients.li_12hsa ?? 0;
    const acid = ingredients.complexing_acid ?? 0;
    const ao = ingredients.ao_pack ?? 0;
    const cookTemp = processParams.cook_temp ?? 210;

    const droppingPoint =
      212 +
      2.4 * soap +
      9.2 * acid +
      0.25 * pao +
      0.4 * ester -
      0.08 * (cookTemp - 212) * (cookTemp - 212);
    const workedPen =
      378 - 6.4 * soap - 4.2 * acid + 0.12 * g3 - 0.08 * pao - 0.15 * (cookTemp - 210);
    const oxidationH =
      155 + 3.4 * pao + 5.8 * ester + 72.0 * ao - 0.12 * (cookTemp - 210) * (cookTemp - 210);

    return {
      dropping_point: Math.round(droppingPoint * 100) / 100,
      worked_pen: Math.round(workedPen * 100) / 100,
      oxidation_h: Math.round(oxidationH * 100) / 100,
    };
  }

  if (project.id === 'low-voc-coating') {
    const acrylic = ingredients.acrylic_emulsion ?? 0;
    const tio2 = ingredients.tio2_rutile ?? 0;
    const caco3 = ingredients.caco3_extender ?? 0;
    const coal = ingredients.coalescent ?? 0;
    const disp = ingredients.dispersant ?? 0;
    const rpm = processParams.grind_rpm ?? 1800;

    const tio2Shortfall = Math.max(0, 20 - tio2);
    const contrastRatio =
      86.2 +
      0.42 * tio2 +
      0.08 * caco3 +
      0.35 * disp +
      0.0012 * (rpm - 1500) -
      0.02 * tio2Shortfall * tio2Shortfall;
    const scrubCycles =
      420 + 22.5 * acrylic + 115 * coal - 10.5 * caco3 + 38 * disp + 0.04 * (rpm - 1600);

    return {
      contrast_ratio: Math.round(contrastRatio * 100) / 100,
      scrub_cycles: Math.round(scrubCycles * 100) / 100,
    };
  }

  // Generic fallback: predict via GP
  const results: Record<string, number> = {};
  const feat = extractFeatureVector(project, ingredients, processParams);
  for (const out of project.outputs) {
    const X: number[][] = [];
    const y: number[] = [];
    for (const exp of project.experiments) {
      const v = exp.outputs[out.id];
      if (v !== null && v !== undefined) {
        X.push(extractFeatureVector(project, exp.ingredients, exp.processParams));
        y.push(v);
      }
    }
    if (X.length >= 2) {
      const gp = fitGaussianProcessModel(out.id, out.label, X, y);
      results[out.id] = Math.round(predictGaussianProcess(gp, feat).mean * 1000) / 1000;
    } else {
      results[out.id] = y[0] ?? 0;
    }
  }
  return results;
}

export function runBayesianSuggest(
  project: ProjectDataset,
  optionsOrPrimaryOutputId?: string | MLSuggestOptions,
): MLSuggestResult {
  const opts: MLSuggestOptions =
    typeof optionsOrPrimaryOutputId === 'string'
      ? { primaryOutputId: optionsOrPrimaryOutputId }
      : (optionsOrPrimaryOutputId ?? {});

  const primaryOutput =
    project.outputs.find((o) => o.id === opts.primaryOutputId) ?? project.outputs[0];
  const primaryOutputId = primaryOutput.id;
  const seed = opts.seed ?? 42;
  const totalCandidates = opts.numCandidates ?? 240;

  // 1. Train independent RBF Gaussian Process per output
  const trainedModels = new Map<string, TrainedGPModel>();
  const metrics: GPModelMetrics[] = [];

  for (const out of project.outputs) {
    const X: number[][] = [];
    const y: number[] = [];
    for (const exp of project.experiments) {
      const val = exp.outputs[out.id];
      if (val !== null && val !== undefined) {
        X.push(extractFeatureVector(project, exp.ingredients, exp.processParams));
        y.push(val);
      }
    }
    if (X.length >= 2) {
      const model = fitGaussianProcessModel(
        out.id,
        out.label,
        X,
        y,
        opts.lengthScale,
        opts.noiseSigma,
      );
      trainedModels.set(out.id, model);
      metrics.push({
        outputId: out.id,
        label: out.label,
        trainingCount: model.trainingCount,
        looRmse: Math.round(model.looRmse * 10000) / 10000,
        looR2: Math.round(model.looR2 * 10000) / 10000,
        lengthScale: model.lengthScale,
        noiseSigma: model.noiseSigma,
      });
    }
  }

  // 2. Find best observed value on primary output (preferring experiments that satisfy all specs)
  const specByKey = new Map<string, ProjectSpec>();
  for (const spec of project.specs) {
    specByKey.set(spec.key, spec);
  }

  let bestObservedValue: number | null = null;
  let bestObservedExpId: string | null = null;
  let bestAllSpecValue: number | null = null;
  let bestAllSpecExpId: string | null = null;

  const isBetter = (a: number, b: number): boolean => {
    if (primaryOutput.higherIsBetter === true) return a > b;
    if (primaryOutput.higherIsBetter === false) return a < b;
    const center = primaryOutput.targetCenter ?? 0;
    return Math.abs(a - center) < Math.abs(b - center);
  };

  for (const exp of project.experiments) {
    const val = exp.outputs[primaryOutputId];
    if (val === null || val === undefined) continue;

    if (bestObservedValue === null || isBetter(val, bestObservedValue)) {
      bestObservedValue = val;
      bestObservedExpId = exp.id;
    }

    const calcRes = evaluateProjectCalculations(project, exp);
    let allPass = true;
    for (const spec of project.specs) {
      const actual = spec.source === 'calculation' ? calcRes[spec.key]?.value : exp.outputs[spec.key];
      if (evaluateSpecStatus(spec, actual) !== 'pass') {
        allPass = false;
        break;
      }
    }
    if (allPass && (bestAllSpecValue === null || isBetter(val, bestAllSpecValue))) {
      bestAllSpecValue = val;
      bestAllSpecExpId = exp.id;
    }
  }

  const eiRefBest = bestAllSpecValue ?? bestObservedValue ?? 0;
  const reportedBestVal = bestAllSpecValue ?? bestObservedValue;
  const reportedBestId = bestAllSpecExpId ?? bestObservedExpId;

  // 3. Generate deterministic Halton simplex candidates (global + local refinement around top observed)
  const ingIds = project.ingredients.map((i) => i.id);
  const lower = project.ingredients.map((i) => i.minWt);
  const upper = project.ingredients.map((i) => i.maxWt);
  const numIng = ingIds.length;
  const numProc = project.processParams.length;

  interface ScoredCandidate {
    ingredients: Record<string, number>;
    processParams: Record<string, number>;
    calculations: Record<string, number | null>;
    predictions: Record<string, OutputPrediction>;
    jointFeasibilityProb: number;
    expectedImprovement: number;
    relUncertainty: number;
    minTrainDist: number;
    meetsCalcSpecs: boolean;
  }

  const candidatePoints: Array<{ ing: Record<string, number>; proc: Record<string, number> }> = [];

  // Global Halton simplex samples
  const globalCount = Math.max(40, totalCandidates - 40);
  for (let k = 0; k < globalCount; k += 1) {
    const idx = seed + k + 1;
    const rawIng: number[] = [];
    for (let j = 0; j < numIng; j += 1) {
      const h = haltonValue(idx, HALTON_PRIMES[j % HALTON_PRIMES.length]);
      rawIng.push(lower[j] + h * (upper[j] - lower[j]));
    }
    const simplexIng = projectOntoBoxSimplex(rawIng, lower, upper, 100);
    const ingMap: Record<string, number> = {};
    for (let j = 0; j < numIng; j += 1) {
      ingMap[ingIds[j]] = simplexIng[j];
    }

    const procMap: Record<string, number> = {};
    for (let p = 0; p < numProc; p += 1) {
      const pp = project.processParams[p];
      const h = haltonValue(idx, HALTON_PRIMES[(numIng + p) % HALTON_PRIMES.length]);
      const val = pp.min + h * (pp.max - pp.min);
      procMap[pp.id] = Math.round(val * 10) / 10;
    }
    candidatePoints.push({ ing: ingMap, proc: procMap });
  }

  // Local refinement Halton perturbations around top 2 observed experiments
  const rankedExps = [...project.experiments]
    .filter((e) => e.outputs[primaryOutputId] !== null && e.outputs[primaryOutputId] !== undefined)
    .sort((a, b) => {
      const va = a.outputs[primaryOutputId] ?? 0;
      const vb = b.outputs[primaryOutputId] ?? 0;
      return isBetter(va, vb) ? -1 : 1;
    })
    .slice(0, 2);

  for (let eIdx = 0; eIdx < rankedExps.length; eIdx += 1) {
    const anchor = rankedExps[eIdx];
    for (let k = 0; k < 20; k += 1) {
      const idx = seed + 500 + eIdx * 50 + k + 1;
      const rawIng: number[] = [];
      for (let j = 0; j < numIng; j += 1) {
        const h = haltonValue(idx, HALTON_PRIMES[j % HALTON_PRIMES.length]);
        const span = Math.min(8, (upper[j] - lower[j]) * 0.25);
        const base = anchor.ingredients[ingIds[j]] ?? lower[j];
        rawIng.push(base + (h - 0.5) * 2 * span);
      }
      const simplexIng = projectOntoBoxSimplex(rawIng, lower, upper, 100);
      const ingMap: Record<string, number> = {};
      for (let j = 0; j < numIng; j += 1) {
        ingMap[ingIds[j]] = simplexIng[j];
      }

      const procMap: Record<string, number> = {};
      for (let p = 0; p < numProc; p += 1) {
        const pp = project.processParams[p];
        const h = haltonValue(idx, HALTON_PRIMES[(numIng + p) % HALTON_PRIMES.length]);
        const baseP = anchor.processParams[pp.id] ?? pp.defaultValue;
        const spanP = (pp.max - pp.min) * 0.2;
        const val = Math.max(pp.min, Math.min(pp.max, baseP + (h - 0.5) * 2 * spanP));
        procMap[pp.id] = Math.round(val * 10) / 10;
      }
      candidatePoints.push({ ing: ingMap, proc: procMap });
    }
  }

  // 4. Score all candidates via GP posterior
  const scored: ScoredCandidate[] = [];
  const trainIngredients: Array<Record<string, number>> = project.experiments.map((e) => {
    const m: Record<string, number> = {};
    for (const id of ingIds) m[id] = e.ingredients[id] ?? 0;
    return m;
  });

  for (const cand of candidatePoints) {
    const calcRes = evaluateProjectCalculations(project, cand.ing, cand.proc);
    const calculations: Record<string, number | null> = {};
    for (const [k, v] of Object.entries(calcRes)) {
      calculations[k] = v.value !== null ? Math.round(v.value * 10000) / 10000 : null;
    }

    let meetsCalcSpecs = true;
    for (const spec of project.specs) {
      if (spec.source !== 'calculation') continue;
      if (evaluateSpecStatus(spec, calculations[spec.key]) !== 'pass') {
        meetsCalcSpecs = false;
        break;
      }
    }

    const feat = extractFeatureVector(project, cand.ing, cand.proc);
    const predictions: Record<string, OutputPrediction> = {};
    let jointProb = meetsCalcSpecs ? 1.0 : 0.05;
    let relUncSum = 0;
    let relUncCount = 0;

    for (const out of project.outputs) {
      const model = trainedModels.get(out.id);
      if (!model) continue;
      const pred = predictGaussianProcess(model, feat);
      const spec = specByKey.get(out.id);
      const prob = computeSpecFeasibilityProb(spec, pred.mean, pred.std);
      predictions[out.id] = {
        outputId: out.id,
        mean: Math.round(pred.mean * 10000) / 10000,
        std: Math.round(pred.std * 10000) / 10000,
        specProb: Math.round(prob * 10000) / 10000,
      };
      if (spec) {
        jointProb *= prob;
      }
      relUncSum += pred.std / Math.max(model.yStd, 1e-6);
      relUncCount += 1;
    }

    const primaryPred = predictions[primaryOutputId];
    const ei = primaryPred
      ? computeExpectedImprovement(primaryOutput, primaryPred.mean, primaryPred.std, eiRefBest)
      : 0;

    let minTrainDist = Infinity;
    for (const tIng of trainIngredients) {
      const d = l1Distance(cand.ing, tIng, ingIds);
      if (d < minTrainDist) minTrainDist = d;
    }

    scored.push({
      ingredients: cand.ing,
      processParams: cand.proc,
      calculations,
      predictions,
      jointFeasibilityProb: Math.round(jointProb * 10000) / 10000,
      expectedImprovement: Math.round(ei * 10000) / 10000,
      relUncertainty: relUncCount > 0 ? relUncSum / relUncCount : 0,
      minTrainDist,
      meetsCalcSpecs,
    });
  }

  const maxEi = Math.max(1e-6, ...scored.map((c) => c.expectedImprovement));
  const maxUnc = Math.max(1e-6, ...scored.map((c) => c.relUncertainty));

  // 5. Select 2 Exploitation candidates (S-1, S-2) & 2 Exploration candidates (S-3, S-4)
  const exploitRank = scored
    .map((c) => ({
      cand: c,
      score:
        (c.meetsCalcSpecs ? 1.5 : 0) +
        c.jointFeasibilityProb * (0.65 + 0.35 * (c.expectedImprovement / maxEi)) +
        0.15 * (c.expectedImprovement / maxEi),
    }))
    .sort((a, b) => b.score - a.score);

  const selected: Array<{ cand: ScoredCandidate; strategy: 'exploitation' | 'exploration'; score: number }> = [];

  for (const item of exploitRank) {
    if (selected.length >= 2) break;
    if (item.cand.minTrainDist < 0.8) continue;
    const tooClose = selected.some((s) => l1Distance(s.cand.ingredients, item.cand.ingredients, ingIds) < 3.5);
    if (tooClose) continue;
    selected.push({ cand: item.cand, strategy: 'exploitation', score: item.score });
  }

  // Fallback if diversity threshold was tight
  for (const item of exploitRank) {
    if (selected.length >= 2) break;
    const already = selected.some((s) => l1Distance(s.cand.ingredients, item.cand.ingredients, ingIds) < 0.5);
    if (!already) {
      selected.push({ cand: item.cand, strategy: 'exploitation', score: item.score });
    }
  }

  const exploreRank = scored
    .map((c) => ({
      cand: c,
      score:
        (c.meetsCalcSpecs ? 0.6 : 0) +
        (c.relUncertainty / maxUnc) * (0.45 + 0.55 * c.jointFeasibilityProb) +
        Math.min(1, c.minTrainDist / 25) * 0.25,
    }))
    .sort((a, b) => b.score - a.score);

  for (const item of exploreRank) {
    if (selected.length >= 4) break;
    const tooClose = selected.some((s) => l1Distance(s.cand.ingredients, item.cand.ingredients, ingIds) < 7.0);
    if (tooClose) continue;
    selected.push({ cand: item.cand, strategy: 'exploration', score: item.score });
  }

  for (const item of exploreRank) {
    if (selected.length >= 4) break;
    const already = selected.some((s) => l1Distance(s.cand.ingredients, item.cand.ingredients, ingIds) < 1.0);
    if (!already) {
      selected.push({ cand: item.cand, strategy: 'exploration', score: item.score });
    }
  }

  const suggestions: SuggestedCandidate[] = selected.map((item, idx) => {
    const label = `S-${idx + 1}`;
    const pPred = item.cand.predictions[primaryOutputId];
    const probPct = Math.round(item.cand.jointFeasibilityProb * 100);
    const rationale =
      item.strategy === 'exploitation'
        ? `High-confidence exploitation candidate: ${probPct}% joint spec feasibility with predicted ${primaryOutput.label} ${pPred?.mean.toFixed(1) ?? '—'} ± ${pPred?.std.toFixed(1) ?? '—'} ${primaryOutput.unit} (EI ${item.cand.expectedImprovement.toFixed(3)}).`
        : `High-uncertainty exploration candidate (L1 distance ${item.cand.minTrainDist.toFixed(1)} wt% from prior runs): reduces GP variance (σ=${pPred?.std.toFixed(2) ?? '—'} ${primaryOutput.unit}) while retaining ${probPct}% spec feasibility.`;

    return {
      id: `sug-${project.id}-${idx + 1}`,
      label,
      strategy: item.strategy,
      ingredients: item.cand.ingredients,
      processParams: item.cand.processParams,
      calculations: item.cand.calculations,
      predictions: item.cand.predictions,
      jointFeasibilityProb: item.cand.jointFeasibilityProb,
      expectedImprovement: item.cand.expectedImprovement,
      acquisitionScore: Math.round(item.score * 10000) / 10000,
      meetsCalcSpecs: item.cand.meetsCalcSpecs,
      rationale,
    };
  });

  return {
    projectId: project.id,
    primaryOutputId,
    models: metrics,
    suggestions,
    bestObservedValue: reportedBestVal,
    bestObservedExpId: reportedBestId,
  };
}
