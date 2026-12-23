import { describe, expect, it } from 'vitest';
import contract from '../../../shared/sdk_contract.json';
import { getInitialProjects } from '../datasets';
import { planStructuredQuery, validateSdkQueryBudget } from '../queryPlanner';
import { buildSdkUploadCode, SDK_VERSION } from '../sdkCodegen';
import type { ColumnIdentifierSpec, FilterOperator, StructuredFilterSpec } from '../types';

// shared/sdk_contract.json is written by python/sdk_contract.py from the published
// UncountablePythonSDK, so these tests hold the TypeScript engine to the real package.

const direct = (entityType: string, refName: string): ColumnIdentifierSpec => ({
  kind: 'direct',
  entityType,
  refName,
});
const transitive = (via: ColumnIdentifierSpec, target: ColumnIdentifierSpec): ColumnIdentifierSpec => ({
  kind: 'transitive',
  via,
  target,
});

const COLUMNS: Record<string, ColumnIdentifierSpec> = {
  direct: direct('experiment', 'col'),
  date: direct('experiment', 'created_at'),
  supplier: transitive(
    transitive(direct('experiment', 'recipe_id'), direct('recipe', 'ingredient_id')),
    direct('ingredient', 'supplier_name'),
  ),
  lot: transitive(direct('experiment', 'ingredient_lot_id'), direct('ingredient_lot', 'supplier')),
  resolving: { kind: 'id_resolving', source: direct('experiment', 'batch_id') },
};

function expand(compact: Array<Array<string | number>>): StructuredFilterSpec[] {
  return compact.map(([column, operator, size], i) => {
    let value: StructuredFilterSpec['value'] = Number(size);
    if (operator === 'includes') value = Array.from({ length: Number(size) }, (_, n) => `v${n}`);
    if (operator === 'datetime_range') value = ['2025-01-01', '2026-12-31'];
    if (operator === 'eq') value = 'x';
    return { id: `${i}`, label: '', column: COLUMNS[column], operator: operator as FilterOperator, value };
  });
}

describe('UncountablePythonSDK contract', () => {
  it('names the SDK version the fixture was generated from', () => {
    expect(SDK_VERSION).toBe(contract.sdkVersion);
  });

  it('gives the same verdict as the SDK on 400 random filter sets', () => {
    expect(contract.budgets).toHaveLength(400);
    for (const { filters, sdk } of contract.budgets) {
      const budget = validateSdkQueryBudget(expand(filters));
      expect({
        width: budget.filterWidth,
        fetchPage: budget.fetchPageAllowed,
        all: budget.allAllowed,
        requests: sdk.requests === null ? null : budget.splitRequestCount,
      }).toEqual(sdk);
    }
  });

  it('prints the same query code that was run against the SDK', () => {
    const projects = new Map(getInitialProjects().map((p) => [p.id, p]));
    for (const { projectId, query, filters, code } of contract.queries) {
      const custom = filters?.map((f, i) => ({ id: `${i}`, label: '', ...f })) as StructuredFilterSpec[] | undefined;
      expect(planStructuredQuery(projects.get(projectId)!, query, custom).sdkPythonCode).toBe(code);
    }
  });

  it('prints the same upload code that was run against the SDK', () => {
    for (const { projectId, code } of contract.uploads) expect(buildSdkUploadCode(projectId)).toBe(code);
  });
});
