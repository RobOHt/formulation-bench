import type { ColumnIdentifierSpec, SDKBudgetReport, StructuredFilterSpec } from './types';

/**
 * Generates Python for the published UncountablePythonSDK.
 *
 * python/test_sdk_contract.py runs this output against the real package, and
 * shared/sdk_contract.json holds this file and its Python twin (python/sdk_codegen.py)
 * to the same text.
 */
export const SDK_VERSION = '0.0.221';

// Experiments are `recipe` entities in the SDK. Suppliers have no built-in entity type.
const ENTITY_TYPES: Record<string, string> = {
  experiment: 'RECIPE',
  calculation: 'RECIPE',
  output: 'RECIPE',
  recipe: 'RECIPE_INGREDIENT',
  ingredient: 'INGREDIENT',
  lot: 'INGREDIENT_LOT',
  ingredient_lot: 'INGREDIENT_LOT',
  supplier: 'CUSTOM_ENTITY',
};

const CLIENT_LINES = [
  'client = Client(',
  '    base_url=os.environ["UNC_BASE_URL"],',
  '    auth_details=AuthDetailsApiKey(',
  '        api_id=os.environ["UNC_API_ID"],',
  '        api_secret_key=os.environ["UNC_API_SECRET_KEY"],',
  '    ),',
  ')',
];

export function isDatetimeFilter(filter: StructuredFilterSpec): boolean {
  return (
    filter.operator === 'datetime_range' ||
    (filter.column.kind === 'direct' && filter.column.refName === 'created_at')
  );
}

function entityExpr(entityType: string): string {
  const name = ENTITY_TYPES[entityType] ?? 'CUSTOM_ENTITY';
  return name === 'RECIPE' ? 'RECIPE' : `entity_t.EntityType.${name}`;
}

function baseEntityExpr(col: ColumnIdentifierSpec): string {
  if (col.kind === 'direct') return entityExpr(col.entityType);
  return baseEntityExpr(col.kind === 'transitive' ? col.via : col.source);
}

function leafRefName(col: ColumnIdentifierSpec): string {
  if (col.kind === 'direct') return col.refName;
  return leafRefName(col.kind === 'transitive' ? col.target : col.source);
}

/** Indents every line after the first. */
function hang(text: string, spaces: number): string {
  return text.split('\n').join(`\n${' '.repeat(spaces)}`);
}

function identifierExpr(col: ColumnIdentifierSpec): string {
  if (col.kind === 'direct') {
    return `field(${entityExpr(col.entityType)}, ${JSON.stringify(col.refName)})`;
  }
  if (col.kind === 'transitive') {
    return [
      'listing_t.ColumnIdentifierTransitive(',
      `    entity_type=${baseEntityExpr(col.target)},`,
      `    via=${hang(identifierExpr(col.via), 4)},`,
      `    target=${hang(identifierExpr(col.target), 4)},`,
      ')',
    ].join('\n');
  }
  return [
    'listing_t.ColumnIdentifierIdResolving(',
    `    source=${hang(identifierExpr(col.source), 4)},`,
    '    resolve=listing_t.LoadResolveType.LABEL,',
    ')',
  ].join('\n');
}

function numberText(value: number): string {
  return Number.isInteger(value) ? value.toFixed(0) : String(value);
}

function datetimeText(day: string, endOfDay: boolean): string {
  const [year, month, date] = day.split('-').map(Number);
  return `datetime(${year}, ${month}, ${date}, ${endOfDay ? '23, 59, 59, ' : ''}tzinfo=UTC)`;
}

function tupleText(values: string[]): string {
  const quoted = values.map((v) => JSON.stringify(v));
  if (quoted.length === 1) return `(${quoted[0]},)`;
  if (quoted.length <= 4) return `(${quoted.join(', ')})`;
  const rows: string[] = [];
  for (let i = 0; i < quoted.length; i += 5) rows.push(`    ${quoted.slice(i, i + 5).join(', ')},`);
  return ['(', ...rows, ')'].join('\n');
}

function conditionText(prop: string, filter: StructuredFilterSpec): string {
  const column = `Experiment.${prop}`;
  if (isDatetimeFilter(filter)) {
    const bounds: string[] = [];
    if (Array.isArray(filter.value)) {
      bounds.push(`start=${datetimeText(filter.value[0], false)}`);
      bounds.push(`end=${datetimeText(filter.value[1], true)}`);
    } else if (filter.operator === 'lte' || filter.operator === 'lt') {
      bounds.push(`end=${datetimeText(String(filter.value), true)}`);
    } else {
      bounds.push(`start=${datetimeText(String(filter.value), false)}`);
    }
    return [
      `${column}.datetime_range(`,
      '    value=listing_t.DatetimeRange(',
      ...bounds.map((b) => `        ${b},`),
      '    )',
      ')',
    ].join('\n');
  }
  if (filter.operator === 'includes') {
    const values = Array.isArray(filter.value) ? filter.value : [String(filter.value)];
    return `${column}.includes(${tupleText(values)})`;
  }
  if (typeof filter.value !== 'number') return `${column} == ${JSON.stringify(filter.value)}`;

  const value = `Decimal("${numberText(filter.value)}")`;
  if (filter.operator === 'lt') {
    // NumericColumn has no `<`, so this one goes through filter_specs().
    return `listing_t.FilterSpecLess(column=${column}.identifier, value=${value})`;
  }
  const symbol = { eq: '==', gte: '>=', lte: '<=', gt: '>' }[filter.operator as 'eq' | 'gte' | 'lte' | 'gt'];
  return `${column} ${symbol} ${value}`;
}

function fetchLine(budget: SDKBudgetReport): string {
  if (budget.fetchPageAllowed) return 'rows = query.fetch_page(limit=100)';
  if (!budget.allAllowed) {
    return budget.filterWidth > budget.maxFilterWidth
      ? `# Not sent. These filters are ${budget.filterWidth} wide and the API allows ${budget.maxFilterWidth}.`
      : '# Not sent. all() raises ValueError for these filters, so filter on fewer values.';
  }
  const requests = budget.splitRequestCount === 1 ? '1 request' : `${budget.splitRequestCount} requests`;
  return `rows = query.all()  # ${requests}`;
}

export function buildSdkQueryCode(filters: StructuredFilterSpec[], budget: SDKBudgetReport): string {
  const propByColumn = new Map<string, string>();
  const declarations: string[] = [];
  const columnClasses = new Set<string>(['PrimaryKeyColumn']);
  const conditions: string[] = [];
  const specs: string[] = [];

  for (const filter of filters) {
    const key = JSON.stringify(filter.column);
    let prop = propByColumn.get(key);
    if (prop === undefined) {
      const leaf = leafRefName(filter.column).replace(/[^A-Za-z0-9_]/g, '_');
      const base = leaf === 'id' ? 'record_id' : leaf;
      const taken = new Set(propByColumn.values());
      prop = base;
      for (let n = 2; taken.has(prop); n += 1) prop = `${base}_${n}`;
      propByColumn.set(key, prop);

      const columnClass = isDatetimeFilter(filter)
        ? 'DatetimeColumn'
        : typeof filter.value === 'number'
          ? 'NumericColumn'
          : 'TextColumn';
      columnClasses.add(columnClass);
      columnClasses.add('NullableColumn');
      const identifier = identifierExpr(filter.column);
      declarations.push(
        identifier.includes('\n')
          ? `    ${prop} = ${columnClass}(\n        ${hang(identifier, 8)},\n        NullableColumn,\n    )`
          : `    ${prop} = ${columnClass}(${identifier}, NullableColumn)`,
      );
    }
    const text = conditionText(prop, filter);
    (text.startsWith('listing_t.FilterSpecLess') ? specs : conditions).push(text);
  }

  const usesDecimal = [...conditions, ...specs].some((c) => c.includes('Decimal('));
  const block = (method: string, items: string[]) => [
    `    .${method}(`,
    ...items.map((item) => `        ${hang(item, 8)},`),
    '    )',
  ];

  return [
    'import os',
    ...(columnClasses.has('DatetimeColumn') ? ['from datetime import UTC, datetime'] : []),
    ...(usesDecimal ? ['from decimal import Decimal'] : []),
    '',
    'from uncountable.core import AuthDetailsApiKey, Client',
    'from uncountable.core.query.builder import QueryBuilder',
    'from uncountable.core.query.column import (',
    ...[...columnClasses].sort().map((name) => `    ${name},`),
    ')',
    'from uncountable.core.query.row import QueryRow',
    `from uncountable.types import entity_t${declarations.length > 0 ? ', listing_t' : ''}`,
    '',
    'RECIPE = entity_t.EntityType.RECIPE',
    '',
    '',
    ...(declarations.length > 0
      ? [
          'def field(entity_type: entity_t.EntityType, ref_name: str):',
          '    return listing_t.ColumnIdentifierEntityRefName(',
          '        entity_type=entity_type, ref_name=ref_name',
          '    )',
          '',
          '',
          "# These ref names come from the demo's sample data, so swap in your own.",
        ]
      : []),
    'class Experiment(QueryRow):',
    '    id = PrimaryKeyColumn(RECIPE)',
    ...declarations,
    '',
    '',
    ...CLIENT_LINES,
    'query = (',
    '    QueryBuilder(client=client, model=Experiment)',
    ...(conditions.length > 0 ? block('filter', conditions) : []),
    ...(specs.length > 0 ? block('filter_specs', specs) : []),
    ')',
    fetchLine(budget),
  ].join('\n');
}

export function buildSdkUploadCode(projectSlug: string): string {
  return [
    'import os',
    'from pathlib import Path',
    '',
    'from uncountable.core import AuthDetailsApiKey, Client, MediaFileUpload',
    'from uncountable.types import generic_upload_t',
    'from uncountable.types.identifier_t import IdentifierKeyId',
    '',
    ...CLIENT_LINES,
    '',
    '# MediaFileUpload opens the path exactly as given, so expand ~ before passing it in.',
    `export_path = Path("~/lab_exports/${projectSlug}_export.csv").expanduser()`,
    'uploaded_file = client.upload_files(',
    '    file_uploads=[MediaFileUpload(path=str(export_path))]',
    ')[0]',
    '',
    '# Swap in the uploader and material family ids from your own platform.',
    'client.invoke_uploader(',
    '    file_ids=[uploaded_file.file_id],',
    '    uploader_key=IdentifierKeyId(id=1),',
    '    destination=generic_upload_t.UploadDestinationMaterialFamily(',
    '        material_family_key=IdentifierKeyId(id=1)',
    '    ),',
    ')',
  ].join('\n');
}
