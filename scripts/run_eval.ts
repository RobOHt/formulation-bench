import { runDeterministicEvalHarness } from '../src/engine/evalRunner';

const report = runDeterministicEvalHarness();

console.log(`FormulationBench TypeScript Eval Harness: ${report.passed}/${report.total} passed`);
for (const [domain, stats] of Object.entries(report.byDomain)) {
  console.log(`  - ${domain}: ${stats.passed}/${stats.total}`);
}

const failures = report.cases.filter((c) => !c.passed);
if (failures.length > 0) {
  console.error('\nFailed cases:');
  for (const f of failures) {
    console.error(`  [${f.id}] ${f.name}`);
    console.error(`    expected: ${f.expectedSummary}`);
    console.error(`    actual:   ${f.actualSummary}`);
  }
}

console.log(`PARITY_SHA256=${report.parityDigestSha256}`);

if (report.failed > 0) {
  process.exit(1);
}
