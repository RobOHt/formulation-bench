import { useEffect, useMemo, useState } from 'react';
import {
  AlertOctagon,
  AlertTriangle,
  ArrowUpRight,
  Check,
  CheckCircle2,
  Code2,
  Copy,
  Database,
  Filter,
  GitBranch,
  Plus,
  Search,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import {
  parseNaturalLanguageQuery,
  planStructuredQuery,
  validateSdkQueryBudget,
} from '../engine';
import type {
  ColumnIdentifierSpec,
  FilterOperator,
  ProjectDataset,
  StructuredFilterSpec,
} from '../engine';
import { SDK_VERSION } from '../engine/sdkCodegen';

interface QueryPlannerTabProps {
  project: ProjectDataset;
  onJumpToExperiment: (experimentId: string) => void;
}

function formatColumnPath(col: ColumnIdentifierSpec): string {
  if (col.kind === 'direct') {
    return `${col.entityType}.${col.refName}`;
  }
  if (col.kind === 'id_resolving') {
    return `resolve_id(${formatColumnPath(col.source)})`;
  }
  return `${formatColumnPath(col.via)} -> ${formatColumnPath(col.target)}`;
}

function countColumnWidth(col: ColumnIdentifierSpec): number {
  if (col.kind === 'direct') return 1;
  if (col.kind === 'id_resolving') return countColumnWidth(col.source);
  return countColumnWidth(col.via) + countColumnWidth(col.target) + 1;
}

function makeTransitiveSupplierFilter(): StructuredFilterSpec {
  return {
    id: `tx_supplier_${Date.now().toString(36)}`,
    label: 'Recipe -> Ingredient -> Supplier',
    column: {
      kind: 'transitive',
      via: {
        kind: 'transitive',
        via: { kind: 'direct', entityType: 'experiment', refName: 'recipe_id' },
        target: { kind: 'direct', entityType: 'recipe', refName: 'ingredient_id' },
      },
      target: { kind: 'direct', entityType: 'ingredient', refName: 'supplier_name' },
    },
    operator: 'eq',
    value: 'GreenLoop Polymers',
  };
}

function makeDeepTransitiveCertFilter(): StructuredFilterSpec {
  return {
    id: `tx_deep_${Date.now().toString(36)}`,
    label: 'Recipe -> Ing -> Lot -> Supplier -> ISO Cert (W=9)',
    column: {
      kind: 'transitive',
      via: {
        kind: 'transitive',
        via: {
          kind: 'transitive',
          via: {
            kind: 'transitive',
            via: { kind: 'direct', entityType: 'experiment', refName: 'recipe_id' },
            target: { kind: 'direct', entityType: 'recipe', refName: 'ingredient_id' },
          },
          target: { kind: 'direct', entityType: 'ingredient', refName: 'lot_id' },
        },
        target: { kind: 'direct', entityType: 'lot', refName: 'supplier_id' },
      },
      target: { kind: 'direct', entityType: 'supplier', refName: 'iso_certification' },
    },
    operator: 'eq',
    value: 'ISO-9001',
  };
}

function buildIncludesFilter(count: number): StructuredFilterSpec {
  const ids: string[] = [];
  for (let i = 1; i <= count; i += 1) {
    ids.push(`BATCH-${String(i).padStart(4, '0')}`);
  }
  return {
    id: 'filter_batch_includes',
    label: `Batch ID IN (${count} values)`,
    column: {
      kind: 'id_resolving',
      source: { kind: 'direct', entityType: 'experiment', refName: 'batch_id' },
    },
    operator: 'includes',
    value: ids,
  };
}

const DEFAULT_QUERY_CHIPS = [
  {
    id: 'chip_pcr_spec',
    label: 'PCR >= 30 & Dart >= 250 & Cost <= 1.45',
    query: 'PCR >= 30 and dart impact >= 250 and cost <= 1.45',
    stressSdk: false,
  },
  {
    id: 'chip_mfi',
    label: 'High Melt Flow > 1.1',
    query: 'experiments with high melt flow > 1.1',
    stressSdk: false,
  },
  {
    id: 'chip_low_cost',
    label: 'Cost <= 1.45 & PCR >= 28',
    query: 'cost <= 1.45 and pcr >= 28',
    stressSdk: false,
  },
  {
    id: 'chip_stress_sdk',
    label: 'Stress-Test SDK Filter Caps (Transitive + 65 includes)',
    query: 'PCR >= 30 and dart impact >= 250',
    stressSdk: true,
  },
];

export function QueryPlannerTab({ project, onJumpToExperiment }: QueryPlannerTabProps) {
  const [nlQuery, setNlQuery] = useState<string>(DEFAULT_QUERY_CHIPS[0].query);
  const [customFilters, setCustomFilters] = useState<StructuredFilterSpec[]>(() =>
    parseNaturalLanguageQuery(DEFAULT_QUERY_CHIPS[0].query, project)
  );
  const [includesEnabled, setIncludesEnabled] = useState<boolean>(false);
  const [includesSize, setIncludesSize] = useState<number>(35);

  // Add scalar filter controls
  const filterableFields = useMemo(() => {
    const items: Array<{ refName: string; entityType: string; label: string }> = [];
    for (const c of project.calculations) {
      items.push({ refName: c.id, entityType: 'calculation', label: `${c.label} (${c.id})` });
    }
    for (const o of project.outputs) {
      items.push({ refName: o.id, entityType: 'output', label: `${o.label} (${o.id})` });
    }
    return items;
  }, [project]);

  const [newFieldRef, setNewFieldRef] = useState<string>(
    () => filterableFields[0]?.refName ?? ''
  );
  const [newOp, setNewOp] = useState<FilterOperator>('gte');
  const [newVal, setNewVal] = useState<string>('30');
  const [copiedBlock, setCopiedBlock] = useState<'sql' | 'sdk' | null>(null);

  useEffect(() => {
    setNewFieldRef(filterableFields[0]?.refName ?? '');
    const initial =
      project.id === 'pcr30-film'
        ? DEFAULT_QUERY_CHIPS[0].query
        : project.specs[0]
          ? `${project.specs[0].label} >= ${project.specs[0].min ?? project.specs[0].max ?? 0}`
          : '';
    setNlQuery(initial);
    setCustomFilters(parseNaturalLanguageQuery(initial, project));
    setIncludesEnabled(false);
  }, [project.id]);

  // Combine user filters + optional interactive includes slider filter
  const effectiveFilters = useMemo(() => {
    const base = customFilters.filter((f) => f.id !== 'filter_batch_includes');
    if (includesEnabled) {
      return [...base, buildIncludesFilter(includesSize)];
    }
    return base;
  }, [customFilters, includesEnabled, includesSize]);

  // Live SDK budget validation + full structured plan
  const sdkBudget = useMemo(
    () => validateSdkQueryBudget(effectiveFilters),
    [effectiveFilters]
  );

  const queryPlan = useMemo(
    () => planStructuredQuery(project, nlQuery, effectiveFilters),
    [project, nlQuery, effectiveFilters]
  );

  const handleParseNl = (queryStr: string) => {
    setNlQuery(queryStr);
    const parsed = parseNaturalLanguageQuery(queryStr, project);
    setCustomFilters(parsed);
  };

  const handleSelectChip = (chip: (typeof DEFAULT_QUERY_CHIPS)[number]) => {
    setNlQuery(chip.query);
    const parsed = parseNaturalLanguageQuery(chip.query, project);
    if (chip.stressSdk) {
      setCustomFilters([
        ...parsed,
        makeTransitiveSupplierFilter(),
        makeDeepTransitiveCertFilter(),
      ]);
      setIncludesEnabled(true);
      setIncludesSize(65);
    } else {
      setCustomFilters(parsed);
      setIncludesEnabled(false);
    }
  };

  const handleAddScalarFilter = () => {
    const field = filterableFields.find((f) => f.refName === newFieldRef);
    const num = Number(newVal);
    if (!field || Number.isNaN(num)) return;
    const opSymbol: Record<string, string> = {
      eq: '=',
      gte: '>=',
      lte: '<=',
      gt: '>',
      lt: '<',
    };
    const nextFilter: StructuredFilterSpec = {
      id: `scalar_${field.refName}_${Date.now().toString(36)}`,
      label: `${field.refName} ${opSymbol[newOp] ?? newOp} ${num}`,
      column: { kind: 'direct', entityType: field.entityType, refName: field.refName },
      operator: newOp,
      value: num,
    };
    setCustomFilters((prev) => [...prev, nextFilter]);
  };

  const handleRemoveFilter = (id: string) => {
    if (id === 'filter_batch_includes') {
      setIncludesEnabled(false);
      return;
    }
    setCustomFilters((prev) => prev.filter((f) => f.id !== id));
  };

  const handleCopy = (kind: 'sql' | 'sdk', text: string) => {
    if (navigator.clipboard) {
      void navigator.clipboard.writeText(text);
      setCopiedBlock(kind);
      window.setTimeout(() => setCopiedBlock(null), 1800);
    }
  };

  const widthPct = Math.min(
    100,
    Math.round((sdkBudget.filterWidthWithCursor / sdkBudget.maxFilterWidth) * 100)
  );
  const valuesPct = Math.min(
    100,
    Math.round((sdkBudget.totalValueCountWithCursor / sdkBudget.maxTotalFilterValues) * 100)
  );
  const splitPct = Math.min(
    100,
    Math.round((sdkBudget.splitRequestCount / sdkBudget.maxSplitRequests) * 100)
  );

  return (
    <div className="stack-lg">
      {/* Bodie-AI Style Natural-Language Search Bar + 4 Example Query Chips */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <Search size={16} />
              Structured Query Planner &amp; UncountablePythonSDK v{SDK_VERSION} Budget Guard
            </h2>
            <p className="panel-subtitle">
              Translates natural-language R&amp;D queries into parameterized PostgreSQL SQL,
              transitive entity joins, Objective Search rankings, and the filter
              limits that UncountablePythonSDK v{SDK_VERSION} enforces.
            </p>
          </div>
          <span className="badge badge-navy mono">SDK v{SDK_VERSION} Caps Active</span>
        </div>

        <div className="panel-body stack-md">
          <form
            className="row-wrap"
            onSubmit={(e) => {
              e.preventDefault();
              handleParseNl(nlQuery);
            }}
          >
            <input
              type="text"
              className="input"
              style={{ flex: '1 1 320px' }}
              placeholder='e.g. "PCR >= 30 and dart impact >= 250 and cost <= 1.45"'
              aria-label="Natural language formulation search query"
              value={nlQuery}
              onChange={(e) => setNlQuery(e.target.value)}
            />
            <button type="submit" className="btn btn-primary">
              <Search size={14} />
              Parse &amp; Plan Query
            </button>
          </form>

          <div className="chip-list">
            {DEFAULT_QUERY_CHIPS.map((chip) => (
              <button
                key={chip.id}
                type="button"
                className={`chip ${chip.stressSdk ? 'active' : ''}`}
                onClick={() => handleSelectChip(chip)}
              >
                {chip.stressSdk && <AlertTriangle size={12} />}
                <span>{chip.label}</span>
              </button>
            ))}
          </div>
        </div>
      </section>

      {/* Filter Chip Builder + SDK Budget & Width Gauges */}
      <div className="split-layout-balanced">
        {/* Left: Interactive Filter Chip Builder */}
        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">
              <Filter size={15} />
              Interactive Filter Chip Builder
            </h3>
            <span className="badge badge-neutral mono">
              {effectiveFilters.length} active filter(s)
            </span>
          </div>

          <div className="panel-body stack-md">
            {/* Active Filter Chips */}
            <div className="filter-chip-list">
              {effectiveFilters.map((f) => {
                const isTx = f.column.kind === 'transitive';
                const isInc = f.operator === 'includes';
                const width = countColumnWidth(f.column);
                const valSummary = Array.isArray(f.value)
                  ? `[${f.value.length} items]`
                  : String(f.value);
                return (
                  <span
                    key={f.id}
                    className={`filter-chip ${
                      isInc ? 'includes-chip' : isTx ? 'transitive' : ''
                    }`}
                  >
                    <span className="mono" style={{ fontWeight: 600 }}>
                      {formatColumnPath(f.column)}
                    </span>
                    <span className="badge badge-neutral mono">{f.operator}</span>
                    <span className="mono">{valSummary}</span>
                    {width > 1 && (
                      <span className="badge badge-navy mono">W={width}</span>
                    )}
                    <button
                      type="button"
                      className="filter-chip-remove"
                      aria-label={`Remove filter ${f.label}`}
                      onClick={() => handleRemoveFilter(f.id)}
                    >
                      <X size={13} />
                    </button>
                  </span>
                );
              })}
              {effectiveFilters.length === 0 && (
                <span style={{ fontSize: 12.5, color: 'var(--text-muted)' }}>
                  No active filters — showing all project experiments ranked by Objective Search.
                </span>
              )}
            </div>

            {/* Add Scalar Filter Row */}
            <div
              style={{
                background: 'var(--bg-canvas)',
                border: '1px solid var(--border)',
                borderRadius: 'var(--radius-md)',
                padding: 12,
              }}
              className="stack-sm"
            >
              <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--navy-900)' }}>
                Add Scalar Filter
              </div>
              <div className="row-wrap" style={{ gap: 6 }}>
                <select
                  className="select select-sm"
                  style={{ flex: '1 1 150px' }}
                  value={newFieldRef}
                  onChange={(e) => setNewFieldRef(e.target.value)}
                >
                  {filterableFields.map((f) => (
                    <option key={f.refName} value={f.refName}>
                      {f.label}
                    </option>
                  ))}
                </select>
                <select
                  className="select select-sm mono"
                  value={newOp}
                  onChange={(e) => setNewOp(e.target.value as FilterOperator)}
                >
                  <option value="gte">&gt;=</option>
                  <option value="lte">&lt;=</option>
                  <option value="gt">&gt;</option>
                  <option value="lt">&lt;</option>
                  <option value="eq">=</option>
                </select>
                <input
                  type="number"
                  step="0.5"
                  className="input input-sm mono"
                  style={{ width: 82 }}
                  value={newVal}
                  onChange={(e) => setNewVal(e.target.value)}
                />
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={handleAddScalarFilter}
                >
                  <Plus size={13} />
                  Add
                </button>
              </div>
            </div>

            {/* Transitive Linked-Entity Filters */}
            <div className="stack-sm">
              <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--navy-900)' }}>
                <GitBranch size={13} style={{ verticalAlign: 'middle', marginRight: 5 }} />
                Add Transitive Linked-Entity Join Filters
              </div>
              <div className="row-wrap" style={{ gap: 8 }}>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    setCustomFilters((prev) => [...prev, makeTransitiveSupplierFilter()])
                  }
                >
                  <Plus size={13} />
                  Exp -&gt; Recipe -&gt; Ing -&gt; Supplier (Width +5)
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    setCustomFilters((prev) => [...prev, makeDeepTransitiveCertFilter()])
                  }
                >
                  <Plus size={13} />
                  Nested 5-Hop Cert Join (Width +9)
                </button>
              </div>
            </div>

            {/* Interactive includes List Size Slider (10 to 120 IDs) */}
            <div
              style={{
                background: 'var(--amber-50)',
                border: '1px solid #FDE68A',
                borderRadius: 'var(--radius-md)',
                padding: 12,
              }}
              className="stack-sm"
            >
              <div className="row-between">
                <label className="checkbox-pill" style={{ background: '#FFFFFF' }}>
                  <input
                    type="checkbox"
                    checked={includesEnabled}
                    onChange={(e) => setIncludesEnabled(e.target.checked)}
                  />
                  <span>
                    <SlidersHorizontal size={12} style={{ verticalAlign: 'middle', marginRight: 4 }} />
                    Batch ID <code className="mono">includes</code> List Filter
                  </span>
                </label>
                <span className="badge badge-warn mono">{includesSize} IDs</span>
              </div>

              <div className="row-wrap" style={{ gap: 10 }}>
                <span className="mono" style={{ fontSize: 11 }}>
                  10
                </span>
                <input
                  type="range"
                  min={10}
                  max={120}
                  step={1}
                  value={includesSize}
                  aria-label="Includes filter ID list size"
                  style={{ flex: 1, accentColor: '#1D4ED8' }}
                  onChange={(e) => {
                    setIncludesSize(Number(e.target.value));
                    if (!includesEnabled) setIncludesEnabled(true);
                  }}
                />
                <span className="mono" style={{ fontSize: 11 }}>
                  120
                </span>
              </div>
              <div style={{ fontSize: 11.5, color: 'var(--amber-700)' }}>
                Drag past <strong className="mono">50</strong> to trigger{' '}
                <code className="mono">_MAX_FILTER_VALUES</code> chunk splitting, or past{' '}
                <strong className="mono">99</strong> (with +1 cursor room) to hit{' '}
                <code className="mono">_MAX_TOTAL_FILTER_VALUES = 100</code>.
              </div>
            </div>
          </div>
        </section>

        {/* Right: SDK Budget & Width Gauges */}
        <section className="panel">
          <div className="panel-header panel-header-navy">
            <h3 className="panel-title">SDK v{SDK_VERSION} Budget &amp; Filter Width Telemetry</h3>
            <span className="badge badge-info mono">Cursor +1 Reserved</span>
          </div>

          <div className="panel-body stack-md">
            {/* Execution Status Cards */}
            <div className="grid-2">
              <div
                className="kpi-card"
                style={{
                  borderColor: sdkBudget.fetchPageAllowed ? '#A7F3D0' : '#FECACA',
                  background: sdkBudget.fetchPageAllowed ? 'var(--emerald-50)' : 'var(--red-50)',
                }}
              >
                <span className="kpi-label">query.fetch_page()</span>
                <div className="row-wrap" style={{ marginTop: 4 }}>
                  {sdkBudget.fetchPageAllowed ? (
                    <span className="badge badge-pass">
                      <CheckCircle2 size={12} />
                      ALLOWED
                    </span>
                  ) : (
                    <span className="badge badge-miss">
                      <AlertOctagon size={12} />
                      BLOCKED
                    </span>
                  )}
                </div>
                <span className="kpi-sub">Single-page request cap (&lt;=50 per filter)</span>
              </div>

              <div
                className="kpi-card"
                style={{
                  borderColor: sdkBudget.allAllowed ? '#A7F3D0' : '#FECACA',
                  background: sdkBudget.allAllowed ? 'var(--emerald-50)' : 'var(--red-50)',
                }}
              >
                <span className="kpi-label">query.all() Auto-Split</span>
                <div className="row-wrap" style={{ marginTop: 4 }}>
                  {sdkBudget.allAllowed ? (
                    <span className="badge badge-pass">
                      <CheckCircle2 size={12} />
                      ALLOWED ({sdkBudget.splitRequestCount} req)
                    </span>
                  ) : (
                    <span className="badge badge-miss">
                      <AlertOctagon size={12} />
                      BLOCKED
                    </span>
                  )}
                </div>
                <span className="kpi-sub">
                  {sdkBudget.chunkSize
                    ? `Chunked into ${sdkBudget.chunkSize} IDs / request`
                    : 'No chunk split required'}
                </span>
              </div>
            </div>

            {/* 3 Visual Progress Gauges */}
            <div className="stack-sm">
              <div className="gauge-row">
                <div className="gauge-meta">
                  <span style={{ fontWeight: 600 }}>
                    Filter Width (W + 1 Cursor Room / Max {sdkBudget.maxFilterWidth})
                  </span>
                  <span className="mono" style={{ fontWeight: 700 }}>
                    {sdkBudget.filterWidth} + 1 = {sdkBudget.filterWidthWithCursor} /{' '}
                    {sdkBudget.maxFilterWidth}
                  </span>
                </div>
                <div className="gauge-track">
                  <div
                    className={`gauge-fill ${
                      sdkBudget.exceedsWidthCap
                        ? 'danger'
                        : widthPct >= 75
                          ? 'warn'
                          : 'ok'
                    }`}
                    style={{ width: `${Math.max(4, widthPct)}%` }}
                  />
                </div>
              </div>

              <div className="gauge-row">
                <div className="gauge-meta">
                  <span style={{ fontWeight: 600 }}>
                    Total Filter Values (V + 1 Cursor Room / Max {sdkBudget.maxTotalFilterValues})
                  </span>
                  <span className="mono" style={{ fontWeight: 700 }}>
                    {sdkBudget.totalValueCount} + 1 = {sdkBudget.totalValueCountWithCursor} /{' '}
                    {sdkBudget.maxTotalFilterValues}
                  </span>
                </div>
                <div className="gauge-track">
                  <div
                    className={`gauge-fill ${
                      sdkBudget.exceedsTotalValueCap
                        ? 'danger'
                        : sdkBudget.exceedsPerFilterCap
                          ? 'warn'
                          : 'ok'
                    }`}
                    style={{ width: `${Math.max(4, valuesPct)}%` }}
                  />
                </div>
              </div>

              <div className="gauge-row">
                <div className="gauge-meta">
                  <span style={{ fontWeight: 600 }}>
                    Auto-Split Request Count (Max {sdkBudget.maxSplitRequests})
                  </span>
                  <span className="mono" style={{ fontWeight: 700 }}>
                    {sdkBudget.splitRequestCount} / {sdkBudget.maxSplitRequests}
                    {sdkBudget.chunkSize ? ` (chunk=${sdkBudget.chunkSize})` : ''}
                  </span>
                </div>
                <div className="gauge-track">
                  <div
                    className={`gauge-fill ${
                      sdkBudget.splitRequestCount > sdkBudget.maxSplitRequests
                        ? 'danger'
                        : sdkBudget.splitRequestCount > 1
                          ? 'warn'
                          : 'ok'
                    }`}
                    style={{ width: `${Math.max(4, splitPct)}%` }}
                  />
                </div>
              </div>
            </div>

            {/* SDK Errors & Warnings */}
            {sdkBudget.errors.map((err, i) => (
              <div key={`err-${i}`} className="banner banner-error" style={{ padding: '9px 12px' }}>
                <div className="banner-content">
                  <AlertOctagon size={15} style={{ flexShrink: 0, marginTop: 2 }} />
                  <span style={{ fontSize: 12.5 }}>{err}</span>
                </div>
              </div>
            ))}

            {sdkBudget.warnings.map((warn, i) => (
              <div
                key={`warn-${i}`}
                className="banner banner-warning"
                style={{ padding: '9px 12px' }}
              >
                <div className="banner-content">
                  <AlertTriangle size={15} style={{ flexShrink: 0, marginTop: 2 }} />
                  <span style={{ fontSize: 12.5 }}>{warn}</span>
                </div>
              </div>
            ))}

            {sdkBudget.errors.length === 0 && sdkBudget.warnings.length === 0 && (
              <div className="banner banner-success" style={{ padding: '9px 12px' }}>
                <div className="banner-content">
                  <CheckCircle2 size={15} style={{ flexShrink: 0, marginTop: 2 }} />
                  <span style={{ fontSize: 12.5 }}>
                    Query fits comfortably within UncountablePythonSDK v{SDK_VERSION} single-request
                    caps.
                  </span>
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* Split SQL & SDK Python Code Panel */}
      <div className="grid-2">
        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">
              <Database size={15} />
              PostgreSQL SQL &amp; Index Plan (sample schema)
            </h3>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => handleCopy('sql', queryPlan.compiledSql)}
            >
              {copiedBlock === 'sql' ? <Check size={12} /> : <Copy size={12} />}
              {copiedBlock === 'sql' ? 'Copied' : 'Copy SQL'}
            </button>
          </div>
          <div className="panel-body stack-sm">
            <pre className="code-pre" style={{ borderRadius: 6, maxHeight: 250 }}>
              {queryPlan.compiledSql}
            </pre>

            <div>
              <div style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--navy-900)', marginBottom: 4 }}>
                Bound Parameters ($1..${queryPlan.sqlParams.length})
              </div>
              <div className="chip-list">
                {queryPlan.sqlParams.map((param, idx) => (
                  <span key={idx} className="badge badge-neutral mono">
                    ${idx + 1} ={' '}
                    {Array.isArray(param)
                      ? `[${param.length} IDs: ${param.slice(0, 2).join(', ')}...]`
                      : JSON.stringify(param)}
                  </span>
                ))}
                {queryPlan.sqlParams.length === 0 && (
                  <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>None</span>
                )}
              </div>
            </div>

            <div>
              <div style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--navy-900)', marginBottom: 4 }}>
                Indexes this query would want on the sample schema (not from EXPLAIN)
              </div>
              <div className="stack-sm" style={{ gap: 4 }}>
                {queryPlan.estimatedIndexPlan.map((step, i) => (
                  <div
                    key={i}
                    className="mono"
                    style={{
                      fontSize: 11.5,
                      background: 'var(--bg-canvas)',
                      border: '1px solid var(--border)',
                      borderRadius: 4,
                      padding: '4px 8px',
                      color: 'var(--text-secondary)',
                    }}
                  >
                    {step}
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h3 className="panel-title">
              <Code2 size={15} />
              QueryBuilder Code, Tested on UncountablePythonSDK v{SDK_VERSION}
            </h3>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => handleCopy('sdk', queryPlan.sdkPythonCode)}
            >
              {copiedBlock === 'sdk' ? <Check size={12} /> : <Copy size={12} />}
              {copiedBlock === 'sdk' ? 'Copied' : 'Copy Python'}
            </button>
          </div>
          <div className="panel-body">
            <pre className="code-pre" style={{ borderRadius: 6, maxHeight: 360 }}>
              {queryPlan.sdkPythonCode}
            </pre>
          </div>
        </section>
      </div>

      {/* Objective Search Ranking Table */}
      <section className="panel">
        <div className="panel-header">
          <div>
            <h3 className="panel-title">Objective Search Ranking — Spec Distance Score</h3>
            <p className="panel-subtitle">
              Ranks matched experiments by normalized distance to all project specifications (0.000
              = every specification met).
            </p>
          </div>
          <span className="badge badge-pass mono">
            {queryPlan.matchedExperiments.length} Ranked Experiment(s)
          </span>
        </div>

        <div className="table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th className="num-col">Rank</th>
                <th>Experiment</th>
                <th>Stage</th>
                <th className="num-col">Total Miss Score</th>
                <th>Specification Checks</th>
                <th className="num-col">Open</th>
              </tr>
            </thead>
            <tbody>
              {queryPlan.matchedExperiments.map((row, idx) => (
                <tr key={row.experimentId}>
                  <td className="num-col mono" style={{ fontWeight: 700, color: 'var(--navy-900)' }}>
                    #{idx + 1}
                  </td>
                  <td>
                    <div className="ing-name mono">{row.experimentId}</div>
                    <div className="ing-meta">
                      {row.experimentName} · {row.createdAt}
                    </div>
                  </td>
                  <td>
                    <span className="badge badge-neutral">{row.stage}</span>
                  </td>
                  <td className="num-col">
                    <span
                      className={`badge mono ${
                        row.totalMissScore === 0 && row.untestedCount === 0
                          ? 'badge-pass'
                          : row.missedCount === 0
                            ? 'badge-info'
                            : 'badge-miss'
                      }`}
                    >
                      {row.totalMissScore.toFixed(3)}
                    </span>
                    <div className="ing-meta" style={{ marginTop: 2 }}>
                      {row.missedCount} miss · {row.untestedCount} untested
                    </div>
                  </td>
                  <td>
                    <div className="row-wrap" style={{ gap: 5 }}>
                      {row.specChecks.map((sc) => (
                        <span
                          key={sc.specId}
                          className={`badge mono ${
                            sc.status === 'pass'
                              ? 'badge-pass'
                              : sc.status === 'miss'
                                ? 'badge-miss'
                                : 'badge-neutral'
                          }`}
                          title={`Target: ${sc.targetText}`}
                        >
                          {sc.label}: {sc.actual === null ? 'N/A' : sc.actual.toFixed(2)} (
                          {sc.targetText})
                        </span>
                      ))}
                    </div>
                  </td>
                  <td className="num-col">
                    <button
                      type="button"
                      className="btn btn-xs"
                      onClick={() => onJumpToExperiment(row.experimentId)}
                    >
                      Recipe
                      <ArrowUpRight size={12} />
                    </button>
                  </td>
                </tr>
              ))}
              {queryPlan.matchedExperiments.length === 0 && (
                <tr>
                  <td
                    colSpan={6}
                    style={{ textAlign: 'center', padding: 22, color: 'var(--text-muted)' }}
                  >
                    No experiments match the active scalar filters. Try loosening a threshold above.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
