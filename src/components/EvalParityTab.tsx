import { useMemo, useState } from 'react';
import {
  CheckCircle2,
  XCircle,
  RefreshCw,
  ShieldCheck,
  Copy,
  Check,
  Terminal,
  ChevronDown,
  ChevronRight,
} from 'lucide-react';
import { runDeterministicEvalHarness } from '../engine';
import type { EvalCaseOutcome, EvalHarnessReport } from '../engine';
import { SDK_VERSION } from '../engine/sdkCodegen';

const DOMAIN_META: Record<
  EvalCaseOutcome['domain'],
  { label: string; short: string; badgeClass: string }
> = {
  formula: { label: 'Formula Engine', short: 'Formula', badgeClass: 'badge-navy' },
  solver: { label: 'LP Solver & KB', short: 'Solver', badgeClass: 'badge-info' },
  uploader: { label: 'Instrument Uploader', short: 'Uploader', badgeClass: 'badge-warn' },
  ml_gp: { label: 'GP Bayesian ML', short: 'ML / GP', badgeClass: 'badge-pass' },
  query_sdk: { label: 'Query & SDK Caps', short: 'Query / SDK', badgeClass: 'badge-neutral' },
};

const DOMAIN_ORDER: EvalCaseOutcome['domain'][] = [
  'formula',
  'solver',
  'uploader',
  'ml_gp',
  'query_sdk',
];

export function EvalParityTab() {
  const [runState, setRunState] = useState<{
    report: EvalHarnessReport;
    durationMs: number;
    runCount: number;
  }>(() => {
    const t0 = performance.now();
    const report = runDeterministicEvalHarness();
    const durationMs = Math.max(0.1, performance.now() - t0);
    return { report, durationMs, runCount: 1 };
  });

  const [selectedDomain, setSelectedDomain] = useState<string>('all');
  const [statusFilter, setStatusFilter] = useState<'all' | 'pass' | 'fail'>('all');
  const [expandedCaseId, setExpandedCaseId] = useState<string | null>(null);
  const [copiedDigest, setCopiedDigest] = useState(false);

  const { report, durationMs, runCount } = runState;

  const handleRerun = () => {
    const t0 = performance.now();
    const nextReport = runDeterministicEvalHarness();
    const nextDuration = Math.max(0.1, performance.now() - t0);
    setRunState((prev) => ({
      report: nextReport,
      durationMs: nextDuration,
      runCount: prev.runCount + 1,
    }));
  };

  const handleCopyDigest = () => {
    if (navigator.clipboard) {
      void navigator.clipboard.writeText(report.parityDigestSha256);
      setCopiedDigest(true);
      window.setTimeout(() => setCopiedDigest(false), 1800);
    }
  };

  const filteredCases = useMemo(() => {
    return report.cases.filter((c) => {
      if (selectedDomain !== 'all' && c.domain !== selectedDomain) return false;
      if (statusFilter === 'pass' && !c.passed) return false;
      if (statusFilter === 'fail' && c.passed) return false;
      return true;
    });
  }, [report.cases, selectedDomain, statusFilter]);

  const allPassed = report.failed === 0 && report.total > 0;

  return (
    <div className="stack-lg">
      {/* Header Action Bar */}
      <div className="panel">
        <div className="panel-header">
          <div>
            <h2 className="panel-title">
              <ShieldCheck size={17} />
              Deterministic 56-Case Evaluation &amp; Cross-Language Parity Harness
            </h2>
            <p className="panel-subtitle">
              Runs live in-browser across Formula AST, LP Simplex Solver &amp; KB Diagnostics,
              ANYinstrument Uploader, Gaussian Process ML, and SDK v{SDK_VERSION} Query Budget validation.
            </p>
          </div>
          <div className="row-wrap">
            <span className="badge badge-neutral mono">
              Run #{runCount} · {durationMs.toFixed(1)} ms
            </span>
            <button type="button" className="btn btn-primary btn-sm" onClick={handleRerun}>
              <RefreshCw size={14} />
              Re-run 56-Case Suite
            </button>
          </div>
        </div>

        <div className="panel-body stack-md">
          {/* Hero KPI Grid */}
          <div className="grid-4">
            <div className="kpi-card">
              <span className="kpi-label">Suite Pass Rate</span>
              <span
                className="kpi-val mono"
                style={{ color: allPassed ? 'var(--emerald-600)' : 'var(--red-600)' }}
              >
                {report.passed} / {report.total}
              </span>
              <span className="kpi-sub">
                {allPassed ? '100% deterministic pass' : `${report.failed} failing case(s)`}
              </span>
            </div>

            {DOMAIN_ORDER.slice(0, 3).map((domainKey) => {
              const stats = report.byDomain[domainKey] ?? { total: 0, passed: 0 };
              const ok = stats.passed === stats.total;
              return (
                <div className="kpi-card" key={domainKey}>
                  <span className="kpi-label">{DOMAIN_META[domainKey].label}</span>
                  <span
                    className="kpi-val mono"
                    style={{ color: ok ? 'var(--navy-900)' : 'var(--red-600)' }}
                  >
                    {stats.passed} / {stats.total}
                  </span>
                  <span className="kpi-sub">
                    {ok ? 'All assertions verified' : `${stats.total - stats.passed} failed`}
                  </span>
                </div>
              );
            })}
          </div>

          <div className="grid-2">
            {DOMAIN_ORDER.slice(3).map((domainKey) => {
              const stats = report.byDomain[domainKey] ?? { total: 0, passed: 0 };
              const ok = stats.passed === stats.total;
              return (
                <div className="kpi-card" key={domainKey}>
                  <span className="kpi-label">{DOMAIN_META[domainKey].label}</span>
                  <span
                    className="kpi-val mono"
                    style={{ color: ok ? 'var(--navy-900)' : 'var(--red-600)' }}
                  >
                    {stats.passed} / {stats.total}
                  </span>
                  <span className="kpi-sub">
                    {ok ? 'All assertions verified' : `${stats.total - stats.passed} failed`}
                  </span>
                </div>
              );
            })}
          </div>

          {/* SHA-256 Parity Digest + Side-by-Side CLI Verification */}
          <div className="split-layout-balanced">
            <div className="digest-box">
              <div className="row-between">
                <span style={{ fontSize: 12, fontWeight: 700, letterSpacing: '0.03em' }}>
                  CANONICAL SHA-256 PARITY DIGEST (TS &lt;-&gt; PYTHON)
                </span>
                <button
                  type="button"
                  className="btn btn-xs"
                  onClick={handleCopyDigest}
                  style={{
                    background: 'rgba(255,255,255,0.12)',
                    color: '#FFFFFF',
                    borderColor: 'rgba(255,255,255,0.24)',
                  }}
                >
                  {copiedDigest ? <Check size={12} /> : <Copy size={12} />}
                  {copiedDigest ? 'Copied' : 'Copy Digest'}
                </button>
              </div>
              <div className="digest-hash">{report.parityDigestSha256}</div>
              <span style={{ fontSize: 11.5, color: '#CBD5E1' }}>
                Computed over canonical sorted JSON of all {report.total} case outputs (rounded to
                4 decimal places). Identical digest guarantees bit-exact parity between browser
                TypeScript and offline Python engines.
              </span>
            </div>

            <div className="code-card">
              <div className="code-header">
                <span className="row-wrap" style={{ gap: 6 }}>
                  <Terminal size={14} />
                  Reproduce Parity Digest Locally (CLI)
                </span>
                <span className="badge badge-pass">Zero External Deps</span>
              </div>
              <pre className="code-pre">{`# 1. Run TypeScript deterministic eval harness
npm run eval:ts

# 2. Run standalone Python parity engine
python python/formulation_engine.py --eval

# Both commands print the exact same 64-char SHA-256 digest:
# ${report.parityDigestSha256}`}</pre>
            </div>
          </div>
        </div>
      </div>

      {/* Filterable Cases Table */}
      <div className="panel">
        <div className="panel-header">
          <div className="chip-list">
            <button
              type="button"
              className={`chip ${selectedDomain === 'all' ? 'active' : ''}`}
              onClick={() => setSelectedDomain('all')}
            >
              All Cases ({report.total})
            </button>
            {DOMAIN_ORDER.map((dom) => {
              const st = report.byDomain[dom] ?? { total: 0, passed: 0 };
              return (
                <button
                  key={dom}
                  type="button"
                  className={`chip ${selectedDomain === dom ? 'active' : ''}`}
                  onClick={() => setSelectedDomain(dom)}
                >
                  {DOMAIN_META[dom].short} ({st.passed}/{st.total})
                </button>
              );
            })}
          </div>

          <div className="segmented" role="group" aria-label="Filter by case status">
            <button
              type="button"
              className={statusFilter === 'all' ? 'active' : ''}
              onClick={() => setStatusFilter('all')}
            >
              All ({filteredCases.length})
            </button>
            <button
              type="button"
              className={statusFilter === 'pass' ? 'active' : ''}
              onClick={() => setStatusFilter('pass')}
            >
              Passed
            </button>
            <button
              type="button"
              className={statusFilter === 'fail' ? 'active' : ''}
              onClick={() => setStatusFilter('fail')}
            >
              Failed ({report.failed})
            </button>
          </div>
        </div>

        <div className="table-wrap">
          <table className="lab-table">
            <thead>
              <tr>
                <th style={{ width: 32 }} />
                <th>Case ID</th>
                <th>Domain</th>
                <th>Evaluation Case</th>
                <th>Status</th>
                <th>Expected</th>
                <th>Actual</th>
              </tr>
            </thead>
            <tbody>
              {filteredCases.map((c) => {
                const meta = DOMAIN_META[c.domain];
                const isExpanded = expandedCaseId === c.id;
                return (
                  <FragmentRow
                    key={c.id}
                    item={c}
                    domainLabel={meta.short}
                    domainBadgeClass={meta.badgeClass}
                    isExpanded={isExpanded}
                    onToggle={() => setExpandedCaseId(isExpanded ? null : c.id)}
                  />
                );
              })}
              {filteredCases.length === 0 && (
                <tr>
                  <td colSpan={7} style={{ textAlign: 'center', color: 'var(--text-muted)', padding: 24 }}>
                    No evaluation cases match the active filter.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}

interface FragmentRowProps {
  item: EvalCaseOutcome;
  domainLabel: string;
  domainBadgeClass: string;
  isExpanded: boolean;
  onToggle: () => void;
}

function FragmentRow({
  item,
  domainLabel,
  domainBadgeClass,
  isExpanded,
  onToggle,
}: FragmentRowProps) {
  return (
    <>
      <tr className="row-clickable" onClick={onToggle}>
        <td>
          {isExpanded ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        </td>
        <td className="mono" style={{ fontWeight: 600, color: 'var(--navy-900)', whiteSpace: 'nowrap' }}>
          {item.id}
        </td>
        <td>
          <span className={`badge ${domainBadgeClass}`}>{domainLabel}</span>
        </td>
        <td style={{ fontWeight: 500 }}>{item.name}</td>
        <td>
          {item.passed ? (
            <span className="badge badge-pass">
              <CheckCircle2 size={12} />
              PASS
            </span>
          ) : (
            <span className="badge badge-miss">
              <XCircle size={12} />
              FAIL
            </span>
          )}
        </td>
        <td className="mono" style={{ fontSize: 11.5, color: 'var(--text-secondary)' }}>
          {item.expectedSummary}
        </td>
        <td className="mono" style={{ fontSize: 11.5, color: 'var(--navy-900)' }}>
          {item.actualSummary}
        </td>
      </tr>
      {isExpanded && (
        <tr>
          <td colSpan={7} style={{ background: 'var(--bg-canvas)', padding: '10px 16px' }}>
            <div style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--text-secondary)', marginBottom: 6 }}>
              Canonical Hash Payload ({item.id})
            </div>
            <pre
              className="code-pre"
              style={{ borderRadius: 6, fontSize: 11.5, maxHeight: 220 }}
            >
              {JSON.stringify(item.canonicalResult, null, 2)}
            </pre>
          </td>
        </tr>
      )}
    </>
  );
}
