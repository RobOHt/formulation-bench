import { evaluateProjectCalculations } from './formulaEngine';
import type {
  CalcLockConstraint,
  CalculationDef,
  ConstraintOp,
  IngredientDef,
  ProjectDataset,
  RelaxationOption,
  SolverDiagnostic,
  SolverRequest,
  SolverResult,
} from './types';

interface LpRow {
  coeffs: number[];
  op: ConstraintOp;
  rhs: number;
}

interface SimplexSolution {
  status: 'optimal' | 'infeasible' | 'unbounded';
  x: number[];
  objective: number;
  iterations: number;
}

const PIVOT_EPS = 1e-9;
const FEAS_EPS = 1e-7;
const RATIO_TIE_EPS = 1e-12;

function pivotTableau(tab: number[][], leaveRow: number, enterCol: number): void {
  const numRows = tab.length;
  const numCols = tab[0].length;
  const pivot = tab[leaveRow][enterCol];

  const leaveArr = tab[leaveRow];
  for (let j = 0; j < numCols; j += 1) {
    leaveArr[j] /= pivot;
  }
  leaveArr[enterCol] = 1;

  for (let r = 0; r < numRows; r += 1) {
    if (r === leaveRow) continue;
    const rowArr = tab[r];
    const factor = rowArr[enterCol];
    if (Math.abs(factor) < 1e-15) continue;
    for (let j = 0; j < numCols; j += 1) {
      rowArr[j] -= factor * leaveArr[j];
    }
    rowArr[enterCol] = 0;
  }
}

function runSimplexIterations(
  tab: number[][],
  basis: number[],
  activeCols: number,
  maxIter: number,
): { status: 'optimal' | 'unbounded' | 'max_iter'; iterations: number } {
  const m = basis.length;
  const rhsCol = tab[0].length - 1;
  let iterations = 0;

  while (iterations < maxIter) {
    // Bland's rule: pick smallest variable index with negative reduced cost
    let enterCol = -1;
    const objRow = tab[m];
    for (let j = 0; j < activeCols; j += 1) {
      if (objRow[j] < -PIVOT_EPS) {
        enterCol = j;
        break;
      }
    }
    if (enterCol === -1) {
      return { status: 'optimal', iterations };
    }

    let leaveRow = -1;
    let bestRatio = Infinity;
    for (let i = 0; i < m; i += 1) {
      const a = tab[i][enterCol];
      if (a > PIVOT_EPS) {
        const rhs = tab[i][rhsCol] < 0 && tab[i][rhsCol] > -1e-12 ? 0 : tab[i][rhsCol];
        const ratio = rhs / a;
        if (
          ratio < bestRatio - RATIO_TIE_EPS ||
          (Math.abs(ratio - bestRatio) <= RATIO_TIE_EPS &&
            leaveRow !== -1 &&
            basis[i] < basis[leaveRow])
        ) {
          bestRatio = ratio;
          leaveRow = i;
        }
      }
    }

    if (leaveRow === -1) {
      return { status: 'unbounded', iterations };
    }

    pivotTableau(tab, leaveRow, enterCol);
    basis[leaveRow] = enterCol;
    iterations += 1;
  }

  return { status: 'max_iter', iterations };
}

export function solveTwoPhaseSimplex(
  numVars: number,
  objectiveC: number[],
  rows: LpRow[],
): SimplexSolution {
  if (numVars === 0) {
    for (const row of rows) {
      if (row.op === '=' && Math.abs(row.rhs) > FEAS_EPS) {
        return { status: 'infeasible', x: [], objective: 0, iterations: 0 };
      }
      if (row.op === '<=' && 0 > row.rhs + FEAS_EPS) {
        return { status: 'infeasible', x: [], objective: 0, iterations: 0 };
      }
      if (row.op === '>=' && 0 < row.rhs - FEAS_EPS) {
        return { status: 'infeasible', x: [], objective: 0, iterations: 0 };
      }
    }
    return { status: 'optimal', x: [], objective: 0, iterations: 0 };
  }

  // Normalize rows so rhs >= 0
  const normRows: LpRow[] = rows.map((row) => {
    if (row.rhs < -1e-12) {
      const flippedOp: ConstraintOp =
        row.op === '<=' ? '>=' : row.op === '>=' ? '<=' : '=';
      return {
        coeffs: row.coeffs.map((v) => -v),
        op: flippedOp,
        rhs: -row.rhs,
      };
    }
    return {
      coeffs: [...row.coeffs],
      op: row.op,
      rhs: Math.abs(row.rhs) <= 1e-12 ? 0 : row.rhs,
    };
  });

  const m = normRows.length;
  let nextCol = numVars;
  const slackOrSurplusCols: Array<{ row: number; col: number; sign: number }> = [];
  const artCols: Array<{ row: number; col: number }> = [];

  for (let i = 0; i < m; i += 1) {
    const op = normRows[i].op;
    if (op === '<=') {
      slackOrSurplusCols.push({ row: i, col: nextCol, sign: 1 });
      nextCol += 1;
    } else if (op === '>=') {
      slackOrSurplusCols.push({ row: i, col: nextCol, sign: -1 });
      nextCol += 1;
    }
  }

  const nonArtCols = nextCol;
  for (let i = 0; i < m; i += 1) {
    const op = normRows[i].op;
    if (op === '>=' || op === '=') {
      artCols.push({ row: i, col: nextCol });
      nextCol += 1;
    }
  }

  const totalCols = nextCol;
  const rhsCol = totalCols;
  const tab: number[][] = Array.from({ length: m + 1 }, () => new Array<number>(totalCols + 1).fill(0));
  const basis = new Array<number>(m).fill(-1);

  for (let i = 0; i < m; i += 1) {
    for (let j = 0; j < numVars; j += 1) {
      tab[i][j] = normRows[i].coeffs[j] ?? 0;
    }
    tab[i][rhsCol] = normRows[i].rhs;
  }

  for (const s of slackOrSurplusCols) {
    tab[s.row][s.col] = s.sign;
    if (s.sign === 1) {
      basis[s.row] = s.col;
    }
  }

  const artSet = new Set<number>();
  for (const a of artCols) {
    tab[a.row][a.col] = 1;
    basis[a.row] = a.col;
    artSet.add(a.col);
  }

  let totalIterations = 0;

  // Phase I: minimize sum of artificial variables
  if (artCols.length > 0) {
    for (const a of artCols) {
      tab[m][a.col] = 1;
    }
    for (let i = 0; i < m; i += 1) {
      if (artSet.has(basis[i])) {
        for (let j = 0; j <= rhsCol; j += 1) {
          tab[m][j] -= tab[i][j];
        }
      }
    }

    const p1 = runSimplexIterations(tab, basis, totalCols, 600);
    totalIterations += p1.iterations;

    const phase1Obj = -tab[m][rhsCol];
    if (phase1Obj > FEAS_EPS) {
      return {
        status: 'infeasible',
        x: new Array<number>(numVars).fill(0),
        objective: phase1Obj,
        iterations: totalIterations,
      };
    }

    // Drive any remaining zero-valued artificial variables out of the basis
    const keepRows: boolean[] = new Array<boolean>(m).fill(true);
    for (let i = 0; i < m; i += 1) {
      if (!artSet.has(basis[i])) continue;
      let pivotCol = -1;
      for (let j = 0; j < nonArtCols; j += 1) {
        if (Math.abs(tab[i][j]) > PIVOT_EPS) {
          pivotCol = j;
          break;
        }
      }
      if (pivotCol !== -1) {
        pivotTableau(tab, i, pivotCol);
        basis[i] = pivotCol;
      } else {
        keepRows[i] = false;
      }
    }

    // Build compact Phase II tableau without artificial columns or redundant rows
    const activeRowIndices: number[] = [];
    for (let i = 0; i < m; i += 1) {
      if (keepRows[i]) activeRowIndices.push(i);
    }
    const m2 = activeRowIndices.length;
    const p2Tab: number[][] = Array.from({ length: m2 + 1 }, () =>
      new Array<number>(nonArtCols + 1).fill(0),
    );
    const p2Basis = new Array<number>(m2).fill(0);

    for (let r = 0; r < m2; r += 1) {
      const origRow = activeRowIndices[r];
      for (let j = 0; j < nonArtCols; j += 1) {
        p2Tab[r][j] = tab[origRow][j];
      }
      p2Tab[r][nonArtCols] = tab[origRow][rhsCol];
      p2Basis[r] = basis[origRow];
    }

    for (let j = 0; j < numVars; j += 1) {
      p2Tab[m2][j] = objectiveC[j] ?? 0;
    }
    for (let r = 0; r < m2; r += 1) {
      const cb = p2Tab[m2][p2Basis[r]];
      if (Math.abs(cb) > 1e-15) {
        for (let j = 0; j <= nonArtCols; j += 1) {
          p2Tab[m2][j] -= cb * p2Tab[r][j];
        }
      }
    }

    const p2 = runSimplexIterations(p2Tab, p2Basis, nonArtCols, 600);
    totalIterations += p2.iterations;
    if (p2.status === 'unbounded') {
      return {
        status: 'unbounded',
        x: new Array<number>(numVars).fill(0),
        objective: -Infinity,
        iterations: totalIterations,
      };
    }

    const sol = new Array<number>(numVars).fill(0);
    for (let r = 0; r < m2; r += 1) {
      if (p2Basis[r] < numVars) {
        const val = p2Tab[r][nonArtCols];
        sol[p2Basis[r]] = val < 0 && val > -1e-9 ? 0 : val;
      }
    }
    return {
      status: 'optimal',
      x: sol,
      objective: -p2Tab[m2][nonArtCols],
      iterations: totalIterations,
    };
  }

  // No artificial variables -> direct Phase II
  for (let j = 0; j < numVars; j += 1) {
    tab[m][j] = objectiveC[j] ?? 0;
  }
  for (let i = 0; i < m; i += 1) {
    const cb = tab[m][basis[i]];
    if (Math.abs(cb) > 1e-15) {
      for (let j = 0; j <= rhsCol; j += 1) {
        tab[m][j] -= cb * tab[i][j];
      }
    }
  }

  const p2 = runSimplexIterations(tab, basis, nonArtCols, 600);
  totalIterations += p2.iterations;
  if (p2.status === 'unbounded') {
    return {
      status: 'unbounded',
      x: new Array<number>(numVars).fill(0),
      objective: -Infinity,
      iterations: totalIterations,
    };
  }

  const sol = new Array<number>(numVars).fill(0);
  for (let i = 0; i < m; i += 1) {
    if (basis[i] < numVars) {
      const val = tab[i][rhsCol];
      sol[basis[i]] = val < 0 && val > -1e-9 ? 0 : val;
    }
  }
  return {
    status: 'optimal',
    x: sol,
    objective: -tab[m][rhsCol],
    iterations: totalIterations,
  };
}

function getLinearCalcCoeffs(
  project: ProjectDataset,
  calc: CalculationDef,
): { coeffs: Record<string, number>; constant: number } {
  const coeffs: Record<string, number> = {};
  if (calc.calcType === 'weighted_sum' || calc.calcType === 'manual_total') {
    const divisor = calc.divisor ?? (calc.attributeKey ? 100 : 1);
    for (const ing of project.ingredients) {
      if (!calc.attributeKey) {
        coeffs[ing.id] = 1 / divisor;
      } else {
        const attrVal = ing.attributes[calc.attributeKey] ?? 0;
        coeffs[ing.id] = attrVal / divisor;
      }
    }
    return { coeffs, constant: 0 };
  }

  // Fallback for linear custom formulas (e.g., SUMIFS): basis probing
  const zeroMap: Record<string, number | null> = {};
  for (const ing of project.ingredients) {
    zeroMap[ing.id] = 0;
  }
  const baseEval = evaluateProjectCalculations(project, zeroMap)[calc.id];
  const constant = baseEval?.value ?? 0;
  for (const ing of project.ingredients) {
    const probe = { ...zeroMap, [ing.id]: 1 };
    const probeEval = evaluateProjectCalculations(project, probe)[calc.id];
    coeffs[ing.id] = (probeEval?.value ?? constant) - constant;
  }
  return { coeffs, constant };
}

interface PreparedLPContext {
  project: ProjectDataset;
  adjustable: IngredientDef[];
  lowerBounds: number[];
  upperBounds: number[];
  initialVals: number[];
  fixedValues: Record<string, number>;
  calcMap: Map<string, CalculationDef>;
}

function solveWithConstraints(
  ctx: PreparedLPContext,
  constraints: CalcLockConstraint[],
  mode:
    | { kind: 'feasibility' }
    | { kind: 'min_deviation' }
    | { kind: 'linear_calc'; calcId: string; direction: 'min' | 'max' }
    | { kind: 'min_abs_calc'; calcId: string; target: number },
): {
  feasible: boolean;
  values: Record<string, number>;
  objective: number;
  iterations: number;
} {
  const n = ctx.adjustable.length;

  // Check box bound validity
  for (let j = 0; j < n; j += 1) {
    if (ctx.lowerBounds[j] > ctx.upperBounds[j] + FEAS_EPS) {
      return { feasible: false, values: { ...ctx.fixedValues }, objective: Infinity, iterations: 0 };
    }
  }

  let numVars = n;
  if (mode.kind === 'min_deviation') {
    numVars = 3 * n; // y_0..y_{n-1}, d+_0..d+_{n-1}, d-_0..d-_{n-1}
  } else if (mode.kind === 'min_abs_calc') {
    numVars = n + 2; // y_0..y_{n-1}, s+, s-
  }

  const objC = new Array<number>(numVars).fill(0);
  const rows: LpRow[] = [];

  // Upper bounds: y_j <= u_j - l_j
  for (let j = 0; j < n; j += 1) {
    const coeffs = new Array<number>(numVars).fill(0);
    coeffs[j] = 1;
    rows.push({
      coeffs,
      op: '<=',
      rhs: ctx.upperBounds[j] - ctx.lowerBounds[j],
    });
  }

  // Calculation constraints
  for (const constraint of constraints) {
    const calc = ctx.calcMap.get(constraint.calcId);
    if (!calc) continue;
    const { coeffs: ingCoeffs, constant } = getLinearCalcCoeffs(ctx.project, calc);

    let fixedSum = constant;
    for (const [ingId, val] of Object.entries(ctx.fixedValues)) {
      fixedSum += (ingCoeffs[ingId] ?? 0) * val;
    }

    const rowCoeffs = new Array<number>(numVars).fill(0);
    let lowerShift = 0;
    for (let j = 0; j < n; j += 1) {
      const a = ingCoeffs[ctx.adjustable[j].id] ?? 0;
      rowCoeffs[j] = a;
      lowerShift += a * ctx.lowerBounds[j];
    }

    rows.push({
      coeffs: rowCoeffs,
      op: constraint.op,
      rhs: constraint.target - fixedSum - lowerShift,
    });
  }

  if (mode.kind === 'min_deviation') {
    for (let j = 0; j < n; j += 1) {
      const dPlus = n + j;
      const dMinus = 2 * n + j;
      objC[dPlus] = 1;
      objC[dMinus] = 1;
      const rowCoeffs = new Array<number>(numVars).fill(0);
      rowCoeffs[j] = 1;
      rowCoeffs[dPlus] = -1;
      rowCoeffs[dMinus] = 1;
      rows.push({
        coeffs: rowCoeffs,
        op: '=',
        rhs: ctx.initialVals[j] - ctx.lowerBounds[j],
      });
    }
  } else if (mode.kind === 'linear_calc') {
    const calc = ctx.calcMap.get(mode.calcId);
    if (calc) {
      const { coeffs: ingCoeffs } = getLinearCalcCoeffs(ctx.project, calc);
      const sign = mode.direction === 'min' ? 1 : -1;
      for (let j = 0; j < n; j += 1) {
        objC[j] = sign * (ingCoeffs[ctx.adjustable[j].id] ?? 0);
      }
    }
  } else if (mode.kind === 'min_abs_calc') {
    const calc = ctx.calcMap.get(mode.calcId);
    if (calc) {
      const { coeffs: ingCoeffs, constant } = getLinearCalcCoeffs(ctx.project, calc);
      let fixedSum = constant;
      for (const [ingId, val] of Object.entries(ctx.fixedValues)) {
        fixedSum += (ingCoeffs[ingId] ?? 0) * val;
      }
      const rowCoeffs = new Array<number>(numVars).fill(0);
      let lowerShift = 0;
      for (let j = 0; j < n; j += 1) {
        const a = ingCoeffs[ctx.adjustable[j].id] ?? 0;
        rowCoeffs[j] = a;
        lowerShift += a * ctx.lowerBounds[j];
      }
      rowCoeffs[n] = -1; // -s+
      rowCoeffs[n + 1] = 1; // +s-
      objC[n] = 1;
      objC[n + 1] = 1;
      rows.push({
        coeffs: rowCoeffs,
        op: '=',
        rhs: mode.target - fixedSum - lowerShift,
      });
    }
  }

  const sol = solveTwoPhaseSimplex(numVars, objC, rows);
  if (sol.status !== 'optimal') {
    return {
      feasible: false,
      values: { ...ctx.fixedValues },
      objective: sol.objective,
      iterations: sol.iterations,
    };
  }

  const solved: Record<string, number> = { ...ctx.fixedValues };
  for (let j = 0; j < n; j += 1) {
    solved[ctx.adjustable[j].id] = ctx.lowerBounds[j] + sol.x[j];
  }

  return {
    feasible: true,
    values: solved,
    objective: sol.objective,
    iterations: sol.iterations,
  };
}

function evalCalcAtValues(
  project: ProjectDataset,
  calc: CalculationDef,
  values: Record<string, number>,
): number {
  const { coeffs, constant } = getLinearCalcCoeffs(project, calc);
  let total = constant;
  for (const ing of project.ingredients) {
    total += (coeffs[ing.id] ?? 0) * (values[ing.id] ?? 0);
  }
  return total;
}

export function solveFormulation(request: SolverRequest): SolverResult {
  const { project, experimentId, ingredientLocks, calcConstraints } = request;
  const enforceZeroRule = request.enforceUncountableZeroRule ?? true;
  const experiment = project.experiments.find((e) => e.id === experimentId) ?? project.experiments[0];

  const calcMap = new Map<string, CalculationDef>();
  for (const c of project.calculations) {
    calcMap.set(c.id, c);
  }

  const diagnostics: SolverDiagnostic[] = [];
  const fixedValues: Record<string, number> = {};
  const adjustable: IngredientDef[] = [];
  const lowerBounds: number[] = [];
  const upperBounds: number[] = [];
  const initialVals: number[] = [];
  const zeroFrozenIds: string[] = [];
  const lockedIds: string[] = [];
  const originalAmounts: Record<string, number> = {};

  for (const ing of project.ingredients) {
    const rawVal = experiment?.ingredients[ing.id] ?? null;
    const numericVal = rawVal ?? 0;
    originalAmounts[ing.id] = numericVal;
    const lock = ingredientLocks[ing.id];

    if (lock?.locked) {
      lockedIds.push(ing.id);
      fixedValues[ing.id] = numericVal;
    } else if (enforceZeroRule && (rawVal === null || rawVal === 0)) {
      zeroFrozenIds.push(ing.id);
      fixedValues[ing.id] = 0;
    } else {
      adjustable.push(ing);
      lowerBounds.push(Math.max(0, lock?.minWt ?? ing.minWt));
      upperBounds.push(lock?.maxWt ?? ing.maxWt);
      initialVals.push(numericVal);
    }
  }

  const adjustableCount = adjustable.length;
  const equalityLockCount = calcConstraints.filter((c) => c.op === '=').length;
  const degreesOfFreedom = adjustableCount - equalityLockCount;

  // Evaluate formulas once to verify compatibility flags
  const baselineCalcEvals = evaluateProjectCalculations(project, experiment ?? originalAmounts);

  // KB Issue #4: Non-solver-compatible calculation
  let hardBlocked = false;
  const referencedCalcIds = new Set<string>(calcConstraints.map((c) => c.calcId));
  if (request.objective && 'calcId' in request.objective) {
    referencedCalcIds.add(request.objective.calcId);
  }

  for (const calcId of referencedCalcIds) {
    const calc = calcMap.get(calcId);
    const evalRes = baselineCalcEvals[calcId];
    if (!calc || !calc.solverCompatible || (evalRes && !evalRes.solverCompatible)) {
      hardBlocked = true;
      diagnostics.push({
        code: 'NON_SOLVER_COMPATIBLE_CALC',
        kbReference: 'KB Issue 4: Non-Solver-Compatible (Composite/Custom) Calculation',
        severity: 'error',
        message: `Calculation '${calc?.label ?? calcId}' uses a non-linear/composite formula (${calc?.formula ?? 'unknown'}) and cannot be locked in the linear solver.`,
        affectedIds: [calcId],
      });
    }
  }

  // KB Issue #5: Missing attribute data
  for (const calcId of referencedCalcIds) {
    const calc = calcMap.get(calcId);
    if (!calc || !calc.solverCompatible || !calc.attributeKey) continue;
    const attrKey = calc.attributeKey;
    const missingIngs: IngredientDef[] = [];
    const presentVals: number[] = [];

    for (const ing of project.ingredients) {
      const val = ing.attributes[attrKey];
      const isRelevant =
        adjustable.some((a) => a.id === ing.id) || (fixedValues[ing.id] ?? 0) > 0;
      if (val !== null && val !== undefined) {
        presentVals.push(val);
      } else if (isRelevant) {
        missingIngs.push(ing);
      }
    }

    if (missingIngs.length > 0) {
      hardBlocked = true;
      const meanVal =
        presentVals.length > 0
          ? Math.round((presentVals.reduce((a, b) => a + b, 0) / presentVals.length) * 1000) / 1000
          : 0;
      diagnostics.push({
        code: 'MISSING_ATTRIBUTE_DATA',
        kbReference: 'KB Issue 5: Missing Ingredient Attribute Data',
        severity: 'error',
        message: `Attribute '${attrKey}' required by '${calc.label}' is missing on: ${missingIngs.map((i) => i.name).join(', ')}.`,
        affectedIds: missingIngs.map((i) => i.id),
        fix: {
          actionType: 'fill_attribute',
          label: `Fill '${attrKey}' on ${missingIngs[0].name} with ${meanVal}`,
          targetId: missingIngs[0].id,
          suggestedValue: meanVal,
        },
      });
    }
  }

  // KB Issue #1: Zero / blank ingredient frozen diagnostic (severity updated post-solve)
  let zeroDiagIndex = -1;
  if (zeroFrozenIds.length > 0) {
    zeroDiagIndex = diagnostics.length;
    const names = zeroFrozenIds
      .map((id) => project.ingredients.find((i) => i.id === id)?.name ?? id)
      .join(', ');
    diagnostics.push({
      code: 'ZERO_OR_BLANK_INGREDIENT',
      kbReference: 'KB Issue 1: Blank or Zero Ingredient Amounts',
      severity: 'warning',
      message: `Ingredient(s) ${names} start at 0 or blank and are held frozen at 0 under Uncountable's zero-ingredient solver rule. Seed with a small non-zero amount (e.g., 1 wt%) to unlock.`,
      affectedIds: zeroFrozenIds,
      fix: {
        actionType: 'seed_zero_ingredients',
        label: `Seed ${names} to 1.0 wt%`,
        targetId: zeroFrozenIds[0],
        suggestedValue: 1.0,
      },
    });
  }

  // KB Issue #2: Over-constrained degrees of freedom
  const isOverConstrained =
    degreesOfFreedom < 0 || (adjustableCount === 0 && calcConstraints.length > 0);
  if (isOverConstrained) {
    const unlockTarget = lockedIds[0] ?? zeroFrozenIds[0] ?? project.ingredients[0]?.id ?? '';
    const unlockName = project.ingredients.find((i) => i.id === unlockTarget)?.name ?? unlockTarget;
    diagnostics.push({
      code: 'OVER_CONSTRAINED_DOF',
      kbReference: 'KB Issue 2: Over-Constrained System (Insufficient Degrees of Freedom)',
      severity: 'error',
      message: `Only ${adjustableCount} adjustable ingredient(s) for ${equalityLockCount} equality calculation lock(s) (DOF = ${degreesOfFreedom}). Unlock at least ${Math.max(1, -degreesOfFreedom)} ingredient(s) or relax an equality lock.`,
      affectedIds: lockedIds.length > 0 ? lockedIds : calcConstraints.filter((c) => c.op === '=').map((c) => c.id),
      fix: unlockTarget
        ? {
            actionType: 'unlock_ingredient',
            label: `Unlock ${unlockName} to restore DOF`,
            targetId: unlockTarget,
          }
        : undefined,
    });
  }

  if (hardBlocked) {
    const calcSummary: Record<string, number | null> = {};
    for (const [k, v] of Object.entries(baselineCalcEvals)) {
      calcSummary[k] = v.value;
    }
    return {
      status: 'blocked',
      solvedIngredients: originalAmounts,
      solvedCalculations: calcSummary,
      adjustableCount,
      equalityLockCount,
      degreesOfFreedom,
      diagnostics,
      iisConstraintIds: [],
      relaxations: [],
      iterations: 0,
      totalDeviation: 0,
    };
  }

  const lpCtx: PreparedLPContext = {
    project,
    adjustable,
    lowerBounds,
    upperBounds,
    initialVals,
    fixedValues,
    calcMap,
  };

  const mode =
    request.objective && 'calcId' in request.objective
      ? ({
          kind: 'linear_calc',
          calcId: request.objective.calcId,
          direction: request.objective.direction,
        } as const)
      : ({ kind: 'min_deviation' } as const);

  const primarySol = solveWithConstraints(lpCtx, calcConstraints, mode);

  if (primarySol.feasible) {
    const roundedSolved: Record<string, number> = {};
    let totalDeviation = 0;
    for (const ing of project.ingredients) {
      const val = primarySol.values[ing.id] ?? 0;
      const cleanVal = Math.abs(val) < 1e-9 ? 0 : Math.round(val * 1000000) / 1000000;
      roundedSolved[ing.id] = cleanVal;
      totalDeviation += Math.abs(cleanVal - (originalAmounts[ing.id] ?? 0));
    }

    const solvedEval = evaluateProjectCalculations(project, roundedSolved, experiment?.processParams);
    const solvedCalculations: Record<string, number | null> = {};
    for (const [k, v] of Object.entries(solvedEval)) {
      solvedCalculations[k] = v.value;
    }

    return {
      status: 'feasible',
      solvedIngredients: roundedSolved,
      solvedCalculations,
      adjustableCount,
      equalityLockCount,
      degreesOfFreedom,
      diagnostics,
      iisConstraintIds: [],
      relaxations: [],
      iterations: primarySol.iterations,
      totalDeviation: Math.round(totalDeviation * 1000000) / 1000000,
    };
  }

  // Infeasible path!
  if (zeroDiagIndex !== -1) {
    diagnostics[zeroDiagIndex].severity = 'error';
  }

  // KB Issue #3: Check hidden calculation locks
  const hiddenConstraints = calcConstraints.filter(
    (c) => c.hidden === true || calcMap.get(c.calcId)?.hidden === true,
  );
  if (hiddenConstraints.length > 0) {
    const visibleOnly = calcConstraints.filter(
      (c) => !(c.hidden === true || calcMap.get(c.calcId)?.hidden === true),
    );
    const withoutHidden = solveWithConstraints(lpCtx, visibleOnly, { kind: 'feasibility' });
    const hiddenLabels = hiddenConstraints
      .map((c) => {
        const calc = calcMap.get(c.calcId);
        return `${calc?.label ?? c.calcId} ${c.op} ${c.target}`;
      })
      .join(', ');
    diagnostics.push({
      code: 'HIDDEN_LOCK_CONFLICT',
      kbReference: 'KB Issue 3: Hidden Calculation Lock Conflict',
      severity: 'error',
      message: withoutHidden.feasible
        ? `Hidden calculation lock (${hiddenLabels}) conflicts with active visible targets. Unlocking hidden constraints restores feasibility.`
        : `Hidden calculation lock (${hiddenLabels}) is active alongside infeasible constraints.`,
      affectedIds: hiddenConstraints.map((c) => c.id),
      fix: {
        actionType: 'unlock_hidden_locks',
        label: `Unlock hidden constraint(s): ${hiddenLabels}`,
        targetId: hiddenConstraints[0].id,
      },
    });
  }

  // Compute exact minimal Irreducible Inconsistent Subsystem (IIS) via deletion filtering
  let iisIds = calcConstraints.map((c) => c.id);
  for (const c of calcConstraints) {
    const candidateSubsetIds = iisIds.filter((id) => id !== c.id);
    const subsetConstraints = calcConstraints.filter((item) => candidateSubsetIds.includes(item.id));
    const check = solveWithConstraints(lpCtx, subsetConstraints, { kind: 'feasibility' });
    if (!check.feasible) {
      iisIds = candidateSubsetIds;
    }
  }

  // Compute verified one-click minimum-slack relaxations for IIS constraints
  const relaxations: RelaxationOption[] = [];
  const candidateRelaxIds = iisIds.filter((id) => {
    const c = calcConstraints.find((x) => x.id === id);
    return c && c.calcId !== 'total_wt';
  });
  const idsToRelax = candidateRelaxIds.length > 0 ? candidateRelaxIds : iisIds;

  for (const cid of idsToRelax) {
    const targetC = calcConstraints.find((c) => c.id === cid);
    if (!targetC) continue;
    const calc = calcMap.get(targetC.calcId);
    if (!calc) continue;
    const otherConstraints = calcConstraints.filter((c) => c.id !== cid);

    let relaxedTarget: number | null = null;
    if (targetC.op === '<=') {
      const opt = solveWithConstraints(lpCtx, otherConstraints, {
        kind: 'linear_calc',
        calcId: targetC.calcId,
        direction: 'min',
      });
      if (opt.feasible) {
        const minAchievable = evalCalcAtValues(project, calc, opt.values);
        relaxedTarget = Math.ceil((minAchievable + 1e-6) * 1000) / 1000;
      }
    } else if (targetC.op === '>=') {
      const opt = solveWithConstraints(lpCtx, otherConstraints, {
        kind: 'linear_calc',
        calcId: targetC.calcId,
        direction: 'max',
      });
      if (opt.feasible) {
        const maxAchievable = evalCalcAtValues(project, calc, opt.values);
        relaxedTarget = Math.floor((maxAchievable - 1e-6) * 1000) / 1000;
      }
    } else if (targetC.op === '=') {
      const opt = solveWithConstraints(lpCtx, otherConstraints, {
        kind: 'min_abs_calc',
        calcId: targetC.calcId,
        target: targetC.target,
      });
      if (opt.feasible) {
        const closest = evalCalcAtValues(project, calc, opt.values);
        relaxedTarget = Math.round(closest * 10000) / 10000;
      }
    }

    if (relaxedTarget !== null) {
      // Verify applying this relaxation actually yields a feasible LP
      const relaxedConstraints = calcConstraints.map((c) =>
        c.id === cid ? { ...c, target: relaxedTarget } : c,
      );
      const verify = solveWithConstraints(lpCtx, relaxedConstraints, { kind: 'feasibility' });
      if (verify.feasible) {
        relaxations.push({
          constraintId: cid,
          label: `${calc.label} (${targetC.op})`,
          currentTarget: targetC.target,
          relaxedTarget,
          delta: Math.round((relaxedTarget - targetC.target) * 10000) / 10000,
          unit: calc.unit,
        });
      }
    }
  }

  // KB Issue #6: Infeasible polytope diagnostic when no pre-solve/hidden/zero cause explains it
  const hasSpecificCause = diagnostics.some(
    (d) =>
      d.severity === 'error' &&
      (d.code === 'ZERO_OR_BLANK_INGREDIENT' ||
        d.code === 'OVER_CONSTRAINED_DOF' ||
        d.code === 'HIDDEN_LOCK_CONFLICT'),
  );

  if (!hasSpecificCause) {
    const iisSummary = iisIds
      .map((id) => {
        const c = calcConstraints.find((x) => x.id === id);
        if (!c) return id;
        const calc = calcMap.get(c.calcId);
        return `${calc?.label ?? c.calcId} ${c.op} ${c.target}`;
      })
      .join(' vs ');
    const topRelax = relaxations[0];
    diagnostics.push({
      code: 'INFEASIBLE_POLYTOPE',
      kbReference: 'KB Issue 6: Infeasible Polytope (Conflicting Constraint Bounds)',
      severity: 'error',
      message: `No feasible formulation exists within ingredient bounds. Conflicting constraint subset (IIS): ${iisSummary}.`,
      affectedIds: iisIds,
      fix: topRelax
        ? {
            actionType: 'relax_constraint',
            label: `Relax ${topRelax.label} from ${topRelax.currentTarget} to ${topRelax.relaxedTarget} ${topRelax.unit}`,
            targetId: topRelax.constraintId,
            suggestedValue: topRelax.relaxedTarget,
          }
        : undefined,
    });
  }

  const calcSummary: Record<string, number | null> = {};
  for (const [k, v] of Object.entries(baselineCalcEvals)) {
    calcSummary[k] = v.value;
  }

  return {
    status: isOverConstrained ? 'blocked' : 'infeasible',
    solvedIngredients: originalAmounts,
    solvedCalculations: calcSummary,
    adjustableCount,
    equalityLockCount,
    degreesOfFreedom,
    diagnostics,
    iisConstraintIds: iisIds,
    relaxations,
    iterations: primarySol.iterations,
    totalDeviation: 0,
  };
}
