import { evaluateSpecStatus, formatSpecTarget } from './datasets';
import { evaluateProjectCalculations } from './formulaEngine';
import type {
  ColumnIdentifierSpec,
  ExperimentRecord,
  FilterOperator,
  ObjectiveRankRow,
  ProjectDataset,
  QueryPlanResult,
  SDKBudgetReport,
  StructuredFilterSpec,
} from './types';

// Verbatim UncountablePythonSDK v0.0.217 QueryBuilder constants
export const MAX_FILTER_VALUES = 50;
export const MAX_TOTAL_FILTER_VALUES = 100;
export const MAX_FILTER_WIDTH = 10;
export const CURSOR_FILTER_VALUE_COUNT = 1;
export const CURSOR_FILTER_WIDTH = 1;
export const MAX_SPLIT_REQUESTS = 100;

export function computeColumnWidth(col: ColumnIdentifierSpec): number {
  if (col.kind === 'direct') {
    return 1;
  }
  if (col.kind === 'transitive') {
    return computeColumnWidth(col.via) + computeColumnWidth(col.target) + 1;
  }
  return computeColumnWidth(col.source);
}

export function validateSdkQueryBudget(filters: StructuredFilterSpec[]): SDKBudgetReport {
  let scalarValueCount = 0;
  const includesSizes: number[] = [];
  let filterWidth = 0;
  const errors: string[] = [];
  const warnings: string[] = [];

  for (const f of filters) {
    filterWidth += computeColumnWidth(f.column);
    if (f.operator === 'includes') {
      const size = Array.isArray(f.value) ? f.value.length : 1;
      includesSizes.push(size);
    } else if (f.operator === 'datetime_range') {
      scalarValueCount += Array.isArray(f.value) ? f.value.length : 2;
    } else {
      scalarValueCount += 1;
    }
  }

  const totalIncludesValues = includesSizes.reduce((a, b) => a + b, 0);
  const totalValueCount = scalarValueCount + totalIncludesValues;
  const totalValueCountWithCursor = totalValueCount + CURSOR_FILTER_VALUE_COUNT;
  const filterWidthWithCursor = filterWidth + CURSOR_FILTER_WIDTH;

  const exceedsPerFilterCap = includesSizes.some((sz) => sz > MAX_FILTER_VALUES);
  const exceedsTotalValueCap = totalValueCountWithCursor > MAX_TOTAL_FILTER_VALUES;
  const exceedsWidthCap = filterWidthWithCursor > MAX_FILTER_WIDTH;

  if (exceedsWidthCap) {
    errors.push(
      `Filter width ${filterWidth} (+${CURSOR_FILTER_WIDTH} cursor = ${filterWidthWithCursor}) exceeds SDK _MAX_FILTER_WIDTH (${MAX_FILTER_WIDTH}).`,
    );
  }
  if (exceedsPerFilterCap) {
    const worst = Math.max(...includesSizes);
    errors.push(
      `An 'includes' filter contains ${worst} values, exceeding _MAX_FILTER_VALUES (${MAX_FILTER_VALUES}) for single fetch_page().`,
    );
  }
  if (exceedsTotalValueCap) {
    errors.push(
      `Total filter values ${totalValueCount} (+${CURSOR_FILTER_VALUE_COUNT} cursor = ${totalValueCountWithCursor}) exceeds _MAX_TOTAL_FILTER_VALUES (${MAX_TOTAL_FILTER_VALUES}) for single fetch_page().`,
    );
  }

  const fetchPageAllowed = !exceedsPerFilterCap && !exceedsTotalValueCap && !exceedsWidthCap;

  // Evaluate QueryBuilder.all() automatic chunk splitting across `includes` filters
  let splitRequestCount = 1;
  let chunkSize: number | null = null;
  let allAllowed = !exceedsWidthCap;

  if (includesSizes.length === 0) {
    if (exceedsTotalValueCap) {
      allAllowed = false;
    }
  } else {
    const remainingBudget = MAX_TOTAL_FILTER_VALUES - (scalarValueCount + CURSOR_FILTER_VALUE_COUNT);
    if (remainingBudget < includesSizes.length) {
      allAllowed = false;
      errors.push(
        `Scalar filter values (${scalarValueCount}) + cursor (${CURSOR_FILTER_VALUE_COUNT}) leave insufficient budget (${remainingBudget}) to split ${includesSizes.length} includes filter(s).`,
      );
    } else {
      const capPerIncludes = Math.min(
        MAX_FILTER_VALUES,
        Math.floor(remainingBudget / includesSizes.length),
      );
      if (exceedsPerFilterCap || exceedsTotalValueCap) {
        chunkSize = capPerIncludes;
        let product = 1;
        for (const sz of includesSizes) {
          product *= Math.max(1, Math.ceil(sz / capPerIncludes));
        }
        splitRequestCount = product;
        if (splitRequestCount > MAX_SPLIT_REQUESTS) {
          allAllowed = false;
          errors.push(
            `Cartesian split of includes filters requires ${splitRequestCount} requests, exceeding _MAX_SPLIT_REQUESTS (${MAX_SPLIT_REQUESTS}) guard.`,
          );
        } else if (allAllowed) {
          warnings.push(
            `fetch_page() rejected; QueryBuilder.all() will automatically split into ${splitRequestCount} sequential requests (chunk size <= ${capPerIncludes}).`,
          );
        }
      }
    }
  }

  if (filterWidth === MAX_FILTER_WIDTH - 1 && !exceedsWidthCap) {
    warnings.push(
      `Filter width ${filterWidth} (+1 cursor = ${filterWidthWithCursor}) is right at the _MAX_FILTER_WIDTH (${MAX_FILTER_WIDTH}) ceiling.`,
    );
  }

  return {
    maxFilterValues: MAX_FILTER_VALUES,
    maxTotalFilterValues: MAX_TOTAL_FILTER_VALUES,
    maxFilterWidth: MAX_FILTER_WIDTH,
    maxSplitRequests: MAX_SPLIT_REQUESTS,
    scalarValueCount,
    includesSizes,
    totalValueCount,
    totalValueCountWithCursor,
    filterWidth,
    filterWidthWithCursor,
    exceedsPerFilterCap,
    exceedsTotalValueCap,
    exceedsWidthCap,
    fetchPageAllowed,
    allAllowed,
    splitRequestCount,
    chunkSize,
    errors,
    warnings,
  };
}

interface MetricPattern {
  refName: string;
  entityType: string;
  label: string;
  regexFragment: string;
}

const METRIC_PATTERNS: MetricPattern[] = [
  { refName: 'pcr_pct', entityType: 'calculation', label: 'Bio/recycled content', regexFragment: '(?:pcr|recycled\\s*content|pcr_pct)' },
  { refName: 'cost_per_kg', entityType: 'calculation', label: 'Raw material cost', regexFragment: '(?:cost_per_kg|raw\\s*material\\s*cost|cost)' },
  { refName: 'density', entityType: 'calculation', label: 'Composite density', regexFragment: '(?:density)' },
  { refName: 'dart_impact', entityType: 'output', label: 'Dart impact', regexFragment: '(?:dart_impact|dart\\s*impact|dart)' },
  { refName: 'mfi', entityType: 'output', label: 'Melt flow index', regexFragment: '(?:melt\\s*flow\\s*index|melt\\s*flow|mfi)' },
  { refName: 'haze', entityType: 'output', label: 'Haze', regexFragment: '(?:haze)' },
  { refName: 'dropping_point', entityType: 'output', label: 'Dropping point', regexFragment: '(?:dropping_point|dropping\\s*point)' },
  { refName: 'worked_pen', entityType: 'output', label: 'Worked penetration', regexFragment: '(?:worked_pen|worked\\s*penetration|penetration)' },
  { refName: 'oxidation_h', entityType: 'output', label: 'Oxidation stability', regexFragment: '(?:oxidation_h|oxidation|rpvot)' },
  { refName: 'voc_g_l', entityType: 'calculation', label: 'Calculated VOC', regexFragment: '(?:voc_g_l|voc)' },
  { refName: 'contrast_ratio', entityType: 'output', label: 'Contrast ratio', regexFragment: '(?:contrast_ratio|contrast\\s*ratio|opacity)' },
  { refName: 'scrub_cycles', entityType: 'output', label: 'Scrub resistance', regexFragment: '(?:scrub_cycles|scrub)' },
];

function mapSymbolToOp(sym: string): FilterOperator {
  const s = sym.trim().toLowerCase();
  if (s === '>=' || s === 'at least' || s === 'min') return 'gte';
  if (s === '<=' || s === 'at most' || s === 'max' || s === 'under' || s === 'below') return 'lte';
  if (s === '>' || s === 'above' || s === 'over' || s === 'greater than') return 'gt';
  if (s === '<' || s === 'less than') return 'lt';
  return 'eq';
}

export function parseNaturalLanguageQuery(
  nl: string,
  project?: ProjectDataset,
): StructuredFilterSpec[] {
  const filters: StructuredFilterSpec[] = [];
  const text = nl.trim();
  if (!text) return filters;

  const allowedRefs = new Set<string>();
  if (project) {
    for (const c of project.calculations) allowedRefs.add(c.id);
    for (const o of project.outputs) allowedRefs.add(o.id);
    for (const p of project.processParams) allowedRefs.add(p.id);
  }

  let idx = 1;

  for (const pat of METRIC_PATTERNS) {
    if (project && !allowedRefs.has(pat.refName)) continue;

    // 1. Range form: "mfi between 0.8 and 1.2" or "mfi 0.8-1.2"
    const rangeRegex = new RegExp(
      `\\b${pat.regexFragment}\\b\\s*(?:between\\s+|range\\s+|is\\s+)?\\$?(-?\\d+(?:\\.\\d+)?)\\s*(?:to|and|-)\\s*\\$?(-?\\d+(?:\\.\\d+)?)`,
      'i',
    );
    const rangeMatch = rangeRegex.exec(text);
    if (rangeMatch) {
      const lo = Number(rangeMatch[1]);
      const hi = Number(rangeMatch[2]);
      filters.push({
        id: `f-${idx++}`,
        label: `${pat.label} >= ${lo}`,
        column: { kind: 'direct', entityType: pat.entityType, refName: pat.refName },
        operator: 'gte',
        value: lo,
      });
      filters.push({
        id: `f-${idx++}`,
        label: `${pat.label} <= ${hi}`,
        column: { kind: 'direct', entityType: pat.entityType, refName: pat.refName },
        operator: 'lte',
        value: hi,
      });
      continue;
    }

    // 2. Single comparison: "PCR >= 30%", "cost <= $1.45", "dart above 250"
    const cmpRegex = new RegExp(
      `\\b${pat.regexFragment}\\b\\s*(>=|<=|>|<|==|=|at\\s+least|at\\s+most|under|below|above|over|greater\\s+than|less\\s+than)\\s*\\$?(-?\\d+(?:\\.\\d+)?)`,
      'i',
    );
    const cmpMatch = cmpRegex.exec(text);
    if (cmpMatch) {
      const op = mapSymbolToOp(cmpMatch[1]);
      const val = Number(cmpMatch[2]);
      filters.push({
        id: `f-${idx++}`,
        label: `${pat.label} ${op} ${val}`,
        column: { kind: 'direct', entityType: pat.entityType, refName: pat.refName },
        operator: op,
        value: val,
      });
    }
  }

  // Stage filter: "stage in (DOE, Validated)" or "stage = DOE"
  const stageIncludesMatch = /\bstage\s+in\s*\(([^)]+)\)/i.exec(text);
  if (stageIncludesMatch) {
    const vals = stageIncludesMatch[1]
      .split(',')
      .map((s) => s.trim().replace(/^['"]|['"]$/g, ''))
      .filter((s) => s.length > 0);
    if (vals.length > 0) {
      filters.push({
        id: `f-${idx++}`,
        label: `Stage in (${vals.join(', ')})`,
        column: { kind: 'direct', entityType: 'experiment', refName: 'stage' },
        operator: 'includes',
        value: vals,
      });
    }
  } else {
    const stageEqMatch = /\bstage\s*(?:=|is)\s*['"]?(Baseline|DOE|Suggested|Imported|Validated)['"]?/i.exec(text);
    if (stageEqMatch) {
      filters.push({
        id: `f-${idx++}`,
        label: `Stage = ${stageEqMatch[1]}`,
        column: { kind: 'direct', entityType: 'experiment', refName: 'stage' },
        operator: 'eq',
        value: stageEqMatch[1],
      });
    }
  }

  // Date range: "from 2024-01-01 to 2026-12-31" or "since 2025" / "after 2025-01-01"
  const dateRangeMatch = /\bfrom\s+(\d{4}(?:-\d{2}-\d{2})?)\s+to\s+(\d{4}(?:-\d{2}-\d{2})?)/i.exec(text);
  if (dateRangeMatch) {
    const start = dateRangeMatch[1].length === 4 ? `${dateRangeMatch[1]}-01-01` : dateRangeMatch[1];
    const end = dateRangeMatch[2].length === 4 ? `${dateRangeMatch[2]}-12-31` : dateRangeMatch[2];
    filters.push({
      id: `f-${idx++}`,
      label: `Created ${start}..${end}`,
      column: { kind: 'direct', entityType: 'experiment', refName: 'created_at' },
      operator: 'datetime_range',
      value: [start, end],
    });
  } else {
    const sinceMatch = /\b(?:since|after)\s+(\d{4}(?:-\d{2}-\d{2})?)/i.exec(text);
    if (sinceMatch) {
      const start = sinceMatch[1].length === 4 ? `${sinceMatch[1]}-01-01` : sinceMatch[1];
      filters.push({
        id: `f-${idx++}`,
        label: `Created >= ${start}`,
        column: { kind: 'direct', entityType: 'experiment', refName: 'created_at' },
        operator: 'gte',
        value: start,
      });
    }
  }

  // Transitive supplier filter: "supplier Dow" (width 3: via ingredient_lot -> supplier_name)
  const supplierMatch = /\bsupplier\s*(?:=|is|:)?\s*['"]?([A-Za-z0-9][A-Za-z0-9 _-]{1,24}?)['"]?(?:\s+(?:and|with|where|,|$))/i.exec(
    `${text} `,
  );
  if (supplierMatch) {
    const supplier = supplierMatch[1].trim();
    filters.push({
      id: `f-${idx++}`,
      label: `Ingredient Lot -> Supplier = ${supplier}`,
      column: {
        kind: 'transitive',
        via: { kind: 'direct', entityType: 'experiment', refName: 'ingredient_lot_id' },
        target: { kind: 'direct', entityType: 'ingredient_lot', refName: 'supplier' },
      },
      operator: 'eq',
      value: supplier,
    });
  }

  return filters;
}

function getColumnSqlExpr(col: ColumnIdentifierSpec): string {
  if (col.kind === 'direct') {
    if (col.entityType === 'experiment') {
      return `e.${col.refName}`;
    }
    if (col.entityType === 'calculation') {
      return `(e.calculations->>'${col.refName}')::numeric`;
    }
    if (col.entityType === 'output') {
      return `(e.outputs->>'${col.refName}')::numeric`;
    }
    return `e.${col.refName}`;
  }
  if (col.kind === 'transitive') {
    const targetRef = col.target.kind === 'direct' ? col.target.refName : 'ref_val';
    return `l.${targetRef}`;
  }
  return getColumnSqlExpr(col.source);
}

function getColumnPythonExpr(col: ColumnIdentifierSpec): string {
  if (col.kind === 'direct') {
    return `Column.direct("${col.entityType}", "${col.refName}")`;
  }
  if (col.kind === 'transitive') {
    return `Column.transitive(via=${getColumnPythonExpr(col.via)}, target=${getColumnPythonExpr(col.target)})`;
  }
  return `Column.id_resolving(${getColumnPythonExpr(col.source)})`;
}

function compileParameterizedSql(
  projectId: string,
  filters: StructuredFilterSpec[],
): { sql: string; params: Array<string | number | string[]>; indexPlan: string[] } {
  const params: Array<string | number | string[]> = [projectId];
  const whereClauses: string[] = ['e.project_id = $1'];
  const indexPlan: string[] = ['Index Scan on idx_experiments_project_created_at (project_id, created_at DESC)'];

  let needsLotJoin = false;
  let usesCalc = false;
  let usesOutput = false;

  for (const f of filters) {
    if (f.column.kind === 'transitive') {
      needsLotJoin = true;
    }
    if (f.column.kind === 'direct' && f.column.entityType === 'calculation') {
      usesCalc = true;
    }
    if (f.column.kind === 'direct' && f.column.entityType === 'output') {
      usesOutput = true;
    }

    const colSql = getColumnSqlExpr(f.column);
    if (f.operator === 'includes') {
      const vals = Array.isArray(f.value) ? f.value.map(String) : [String(f.value)];
      params.push(vals);
      whereClauses.push(`${colSql} = ANY($${params.length})`);
    } else if (f.operator === 'datetime_range') {
      const pair = Array.isArray(f.value) ? f.value : [String(f.value), String(f.value)];
      params.push(String(pair[0]));
      const p1 = params.length;
      params.push(String(pair[1]));
      const p2 = params.length;
      whereClauses.push(`${colSql} BETWEEN $${p1} AND $${p2}`);
    } else {
      const sqlOp =
        f.operator === 'eq'
          ? '='
          : f.operator === 'gte'
            ? '>='
            : f.operator === 'lte'
              ? '<='
              : f.operator === 'gt'
                ? '>'
                : '<';
      params.push(f.value as string | number);
      whereClauses.push(`${colSql} ${sqlOp} $${params.length}`);
    }
  }

  if (usesCalc) {
    indexPlan.push('GIN Expression Index on idx_experiments_calcs_gin (calculations)');
  }
  if (usesOutput) {
    indexPlan.push('Bitmap Index Scan on idx_experiment_outputs_key_num (project_id, output_key, numeric_value)');
  }
  if (needsLotJoin) {
    indexPlan.push('Nested Loop Semi Join on idx_ingredient_lots_supplier (lot_id, supplier)');
  }
  indexPlan.push('Keyset Cursor Pagination on (created_at DESC, id ASC) [+1 width, +1 value budget]');

  const joinClause = needsLotJoin
    ? '\n  JOIN experiment_ingredients ei ON ei.experiment_id = e.id\n  JOIN ingredient_lots l ON l.id = ei.ingredient_lot_id'
    : '';

  const sql = [
    'SELECT DISTINCT e.id, e.name, e.stage, e.created_at',
    `FROM experiments e${joinClause}`,
    `WHERE ${whereClauses.join('\n  AND ')}`,
    'ORDER BY e.created_at DESC, e.id ASC',
    'LIMIT 100;',
  ].join('\n');

  return { sql, params, indexPlan };
}

function buildSdkPythonCode(
  projectId: string,
  filters: StructuredFilterSpec[],
  budget: SDKBudgetReport,
): string {
  const lines: string[] = [
    'from uncountable_sdk import QueryBuilder, Column  # UncountablePythonSDK v0.0.217',
    '',
    `qb = QueryBuilder(entity="experiment", project_ref=${JSON.stringify(projectId)})`,
  ];

  for (const f of filters) {
    const colExpr = getColumnPythonExpr(f.column);
    const valRepr = JSON.stringify(f.value);
    lines.push(`qb = qb.filter(${colExpr}, op=${JSON.stringify(f.operator)}, value=${valRepr})`);
  }

  if (budget.fetchPageAllowed) {
    lines.push('page = qb.fetch_page(limit=100)  # Budget OK: single cursor page allowed');
  } else if (budget.allAllowed) {
    lines.push(
      `rows = list(qb.all())  # Auto-splits into ${budget.splitRequestCount} requests (chunk <= ${budget.chunkSize ?? MAX_FILTER_VALUES})`,
    );
  } else {
    lines.push('# BLOCKED: Reduce filter width/values to fit SDK v0.0.217 query limits before calling fetch_page() or all()');
  }

  return lines.join('\n');
}

function experimentMatchesFilter(
  project: ProjectDataset,
  exp: ExperimentRecord,
  calcs: Record<string, number | null>,
  filter: StructuredFilterSpec,
): boolean {
  let actual: string | number | null = null;

  if (filter.column.kind === 'transitive') {
    // Match ingredient supplier across active ingredients (> 0)
    const targetSupplier = String(filter.value).toLowerCase();
    for (const ing of project.ingredients) {
      if ((exp.ingredients[ing.id] ?? 0) > 0 && ing.supplier.toLowerCase().includes(targetSupplier)) {
        return true;
      }
    }
    return false;
  }

  const col = filter.column.kind === 'id_resolving' ? filter.column.source : filter.column;
  if (col.kind !== 'direct') return true;

  if (col.entityType === 'calculation') {
    actual = calcs[col.refName] ?? null;
  } else if (col.entityType === 'output') {
    actual = exp.outputs[col.refName] ?? null;
  } else if (col.refName === 'stage') {
    actual = exp.stage;
  } else if (col.refName === 'created_at') {
    actual = exp.createdAt;
  } else if (col.refName === 'name') {
    actual = exp.name;
  } else if (col.refName === 'id') {
    actual = exp.id;
  } else if (col.refName === 'created_by') {
    actual = exp.createdBy;
  }

  if (actual === null || actual === undefined) return false;

  if (filter.operator === 'includes') {
    const allowed = Array.isArray(filter.value) ? filter.value.map((v) => String(v).toLowerCase()) : [String(filter.value).toLowerCase()];
    return allowed.includes(String(actual).toLowerCase());
  }

  if (filter.operator === 'datetime_range') {
    const pair = Array.isArray(filter.value) ? filter.value : [String(filter.value), String(filter.value)];
    const s = String(actual);
    return s >= String(pair[0]) && s <= String(pair[1]);
  }

  if (typeof actual === 'number' && typeof filter.value === 'number') {
    switch (filter.operator) {
      case 'eq':
        return Math.abs(actual - filter.value) < 1e-9;
      case 'gte':
        return actual >= filter.value - 1e-9;
      case 'lte':
        return actual <= filter.value + 1e-9;
      case 'gt':
        return actual > filter.value + 1e-9;
      case 'lt':
        return actual < filter.value - 1e-9;
      default:
        return false;
    }
  }

  const aStr = String(actual).toLowerCase();
  const vStr = String(filter.value).toLowerCase();
  if (filter.operator === 'eq') return aStr === vStr;
  if (filter.operator === 'gte') return aStr >= vStr;
  if (filter.operator === 'lte') return aStr <= vStr;
  if (filter.operator === 'gt') return aStr > vStr;
  if (filter.operator === 'lt') return aStr < vStr;
  return false;
}

export function rankObjectiveSearch(
  project: ProjectDataset,
  experimentsOrFilters?: ExperimentRecord[] | StructuredFilterSpec[],
): ObjectiveRankRow[] {
  let targetExperiments: ExperimentRecord[] = project.experiments;

  if (Array.isArray(experimentsOrFilters) && experimentsOrFilters.length > 0) {
    const first = experimentsOrFilters[0];
    if ('ingredients' in first) {
      targetExperiments = experimentsOrFilters as ExperimentRecord[];
    } else {
      const filters = experimentsOrFilters as StructuredFilterSpec[];
      targetExperiments = project.experiments.filter((exp) => {
        const calcEval = evaluateProjectCalculations(project, exp);
        const calcVals: Record<string, number | null> = {};
        for (const [k, v] of Object.entries(calcEval)) calcVals[k] = v.value;
        return filters.every((f) => experimentMatchesFilter(project, exp, calcVals, f));
      });
    }
  }

  const scoredRows = targetExperiments.map((exp) => {
    const calcEval = evaluateProjectCalculations(project, exp);
    let totalMissScore = 0;
    let totalMargin = 0;
    let missedCount = 0;
    let untestedCount = 0;

    const specChecks = project.specs.map((spec) => {
      const actual =
        spec.source === 'calculation'
          ? (calcEval[spec.key]?.value ?? null)
          : (exp.outputs[spec.key] ?? null);
      const status = evaluateSpecStatus(spec, actual);
      let normalizedMiss = 0;

      if (status === 'untested') {
        untestedCount += 1;
      } else if (status === 'miss' && actual !== null) {
        missedCount += 1;
        if (spec.operator === '>=') {
          const minVal = spec.min ?? 0;
          normalizedMiss = (minVal - actual) / Math.max(Math.abs(minVal), 1);
        } else if (spec.operator === '<=') {
          const maxVal = spec.max ?? 0;
          normalizedMiss = (actual - maxVal) / Math.max(Math.abs(maxVal), 1);
        } else {
          const minVal = spec.min ?? 0;
          const maxVal = spec.max ?? 0;
          const span = Math.max(maxVal - minVal, 1);
          normalizedMiss = actual < minVal ? (minVal - actual) / span : (actual - maxVal) / span;
        }
        totalMissScore += normalizedMiss;
      } else if (status === 'pass' && actual !== null) {
        if (spec.operator === '>=') {
          const minVal = spec.min ?? 0;
          totalMargin += (actual - minVal) / Math.max(Math.abs(minVal), 1);
        } else if (spec.operator === '<=') {
          const maxVal = spec.max ?? 0;
          totalMargin += (maxVal - actual) / Math.max(Math.abs(maxVal), 1);
        } else {
          const minVal = spec.min ?? 0;
          const maxVal = spec.max ?? 0;
          const span = Math.max(maxVal - minVal, 1);
          totalMargin += Math.min(actual - minVal, maxVal - actual) / span;
        }
      }

      return {
        specId: spec.id,
        label: spec.label,
        actual: actual !== null ? Math.round(actual * 10000) / 10000 : null,
        targetText: formatSpecTarget(spec),
        status,
        normalizedMiss: Math.round(normalizedMiss * 10000) / 10000,
      };
    });

    const row: ObjectiveRankRow = {
      experimentId: exp.id,
      experimentName: exp.name,
      stage: exp.stage,
      createdAt: exp.createdAt,
      specChecks,
      totalMissScore: Math.round(totalMissScore * 10000) / 10000,
      missedCount,
      untestedCount,
    };
    return { row, totalMargin };
  });

  scoredRows.sort((a, b) => {
    if (a.row.missedCount !== b.row.missedCount) return a.row.missedCount - b.row.missedCount;
    if (a.row.untestedCount !== b.row.untestedCount) return a.row.untestedCount - b.row.untestedCount;
    if (Math.abs(a.row.totalMissScore - b.row.totalMissScore) > 1e-9) {
      return a.row.totalMissScore - b.row.totalMissScore;
    }
    if (Math.abs(a.totalMargin - b.totalMargin) > 1e-9) {
      return b.totalMargin - a.totalMargin;
    }
    return a.row.experimentName.localeCompare(b.row.experimentName);
  });

  return scoredRows.map((item) => item.row);
}

export function planStructuredQuery(
  project: ProjectDataset,
  naturalLanguage: string,
  customFilters?: StructuredFilterSpec[],
): QueryPlanResult;
export function planStructuredQuery(
  naturalLanguage: string,
  project: ProjectDataset,
  customFilters?: StructuredFilterSpec[],
): QueryPlanResult;
export function planStructuredQuery(
  first: ProjectDataset | string,
  second: string | ProjectDataset,
  customFilters?: StructuredFilterSpec[],
): QueryPlanResult {
  const project = typeof first === 'string' ? (second as ProjectDataset) : first;
  const naturalLanguage = typeof first === 'string' ? first : (second as string);

  const filters =
    customFilters && customFilters.length > 0
      ? customFilters
      : parseNaturalLanguageQuery(naturalLanguage, project);

  const sdkBudget = validateSdkQueryBudget(filters);
  const { sql, params, indexPlan } = compileParameterizedSql(project.id, filters);
  const sdkPythonCode = buildSdkPythonCode(project.id, filters, sdkBudget);

  const matchingExperiments = project.experiments.filter((exp) => {
    const calcEval = evaluateProjectCalculations(project, exp);
    const calcVals: Record<string, number | null> = {};
    for (const [k, v] of Object.entries(calcEval)) calcVals[k] = v.value;
    return filters.every((f) => experimentMatchesFilter(project, exp, calcVals, f));
  });

  const matchedExperiments = rankObjectiveSearch(project, matchingExperiments);

  return {
    naturalLanguage,
    filters,
    sdkBudget,
    compiledSql: sql,
    sqlParams: params,
    estimatedIndexPlan: indexPlan,
    sdkPythonCode,
    matchedExperiments,
  };
}
