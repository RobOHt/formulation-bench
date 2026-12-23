// Canonical domain types shared by TypeScript engine, React UI, and Python parity engine.

export type SpecOperator = '>=' | '<=' | 'range';

export interface ProjectSpec {
  id: string;
  key: string; // matches output key or calculation id (e.g., "pcr_pct", "dart_impact", "mfi", "cost_per_kg")
  label: string;
  unit: string;
  operator: SpecOperator;
  min?: number;
  max?: number;
  source: 'calculation' | 'output';
}

export interface IngredientDef {
  id: string;
  name: string;
  role: string;
  supplier: string;
  lotNumber: string;
  step: string;
  minWt: number;
  maxWt: number;
  attributes: Record<string, number | null>; // e.g., cost_per_kg, pcr_pct, density, voc_g_l, solids_pct
}

export interface ProcessParamDef {
  id: string;
  name: string;
  unit: string;
  min: number;
  max: number;
  defaultValue: number;
}

export interface OutputDef {
  id: string;
  label: string;
  unit: string;
  higherIsBetter?: boolean; // undefined for target range
  targetCenter?: number;
}

export type CalcType = 'weighted_sum' | 'weighted_avg' | 'custom' | 'composite' | 'manual_total';

export interface CalculationDef {
  id: string;
  label: string;
  unit: string;
  calcType: CalcType;
  formula: string; // e.g. "SUM(wt)", "WEIGHTED_SUM(wt, cost_per_kg) / 100", "IF(pcr_pct >= 30, 1, 0)"
  attributeKey?: string; // for linear solver weighted_sum (sum(wt_i * attr_i) / divisor)
  divisor?: number; // default 100 for wt% weighted sums, 1 for total wt
  solverCompatible: boolean;
  hidden?: boolean;
}

export interface ExperimentRecord {
  id: string;
  name: string;
  stage: 'Baseline' | 'DOE' | 'Suggested' | 'Imported' | 'Validated';
  createdBy: string;
  createdAt: string; // YYYY-MM-DD
  ingredients: Record<string, number | null>; // ingredientId -> wt % (null = blank)
  processParams: Record<string, number>;
  outputs: Record<string, number | null>; // outputId -> measured value
  notes?: string;
}

export interface ProjectDataset {
  id: string;
  materialFamily: string;
  name: string;
  subtitle: string;
  specs: ProjectSpec[];
  ingredients: IngredientDef[];
  processParams: ProcessParamDef[];
  outputs: OutputDef[];
  calculations: CalculationDef[];
  experiments: ExperimentRecord[];
}

// --- Formula Engine ---

export interface FormulaEvalResult {
  calcId: string;
  value: number | null;
  display: string;
  error: string | null;
  dependencies: string[];
  solverCompatible: boolean;
  incompatibilityReason: string | null;
}

// --- Constraint Solver & KB Diagnostics ---

export type ConstraintOp = '=' | '>=' | '<=';

export interface CalcLockConstraint {
  id: string;
  calcId: string;
  op: ConstraintOp;
  target: number;
  hidden?: boolean;
}

export interface IngredientLock {
  ingredientId: string;
  locked: boolean;
  minWt?: number;
  maxWt?: number;
}

export type SolverDiagnosticCode =
  | 'ZERO_OR_BLANK_INGREDIENT'
  | 'OVER_CONSTRAINED_DOF'
  | 'HIDDEN_LOCK_CONFLICT'
  | 'NON_SOLVER_COMPATIBLE_CALC'
  | 'MISSING_ATTRIBUTE_DATA'
  | 'INFEASIBLE_POLYTOPE';

export interface SolverFixAction {
  actionType: 'seed_zero_ingredients' | 'unlock_hidden_locks' | 'relax_constraint' | 'fill_attribute' | 'unlock_ingredient';
  label: string;
  targetId: string;
  suggestedValue?: number;
}

export interface SolverDiagnostic {
  code: SolverDiagnosticCode;
  kbReference: string; // e.g. "KB Issue 1: Blank or Zero Ingredient Amounts"
  severity: 'error' | 'warning';
  message: string;
  affectedIds: string[];
  fix?: SolverFixAction;
}

export interface SolverRequest {
  project: ProjectDataset;
  experimentId: string;
  ingredientLocks: Record<string, IngredientLock>;
  calcConstraints: CalcLockConstraint[];
  objective?: { calcId: string; direction: 'min' | 'max' } | { type: 'min_deviation' };
  enforceUncountableZeroRule?: boolean; // default true: mirrors KB Issue 1 (blank/0 ingredients stay frozen)
}

export interface RelaxationOption {
  constraintId: string;
  label: string;
  currentTarget: number;
  relaxedTarget: number;
  delta: number;
  unit: string;
}

export interface SolverResult {
  status: 'feasible' | 'infeasible' | 'blocked';
  solvedIngredients: Record<string, number>;
  solvedCalculations: Record<string, number | null>;
  adjustableCount: number;
  equalityLockCount: number;
  degreesOfFreedom: number;
  diagnostics: SolverDiagnostic[];
  iisConstraintIds: string[];
  relaxations: RelaxationOption[];
  iterations: number;
  totalDeviation: number;
}

export interface SolverFailurePreset {
  id: string;
  title: string;
  kbIssue: string;
  description: string;
  projectId: string;
  experimentId: string;
  ingredientOverrides?: Record<string, number | null>;
  attributeOverrides?: Record<string, Record<string, number | null>>;
  ingredientLocks: Record<string, IngredientLock>;
  calcConstraints: CalcLockConstraint[];
}

// --- Instrument Uploader (ANYinstrument) ---

export interface InstrumentSamplePreset {
  id: string;
  name: string;
  instrument: string;
  projectId: string;
  description: string;
  rawText: string;
}

export type ChannelDataType = 'identifier' | 'numeric' | 'curve_x' | 'curve_y' | 'text';

export interface ParsedColumnProfile {
  rawHeader: string;
  index: number;
  detectedType: ChannelDataType;
  mappedFieldId: string | null; // "experiment_name" | outputId | processParamId
  mappedFieldLabel: string | null;
  confidence: number; // 0..1
  detectedUnit: string | null;
  censoredCount: number;
  euroDecimalCount: number;
  nullCount: number;
  sampleValues: string[];
}

export interface ParsedInstrumentRow {
  rowNumber: number;
  experimentName: string;
  matchedExperimentId: string | null;
  values: Record<string, number | null>; // fieldId -> numeric value
  censoredFlags: Record<string, string>; // fieldId -> e.g. "<0.5"
  warnings: string[];
}

export interface CurveSeries {
  experimentName: string;
  xLabel: string;
  yLabel: string;
  points: Array<{ x: number; y: number }>;
}

export interface InstrumentParseWarning {
  code: string;
  severity: 'info' | 'warning' | 'error';
  message: string;
}

export interface DeterministicParserSpec {
  version: string;
  delimiter: string;
  decimalSeparator: '.' | ',';
  preambleLinesSkipped: number;
  hasCurveData: boolean;
  columnMappings: Record<string, { targetField: string | null; type: ChannelDataType; unit: string | null }>;
}

export interface InstrumentParseResult {
  delimiter: string;
  delimiterName: string;
  decimalSeparator: '.' | ',';
  preambleLines: string[];
  headerRowIndex: number;
  singleChannelAvoided: boolean;
  columns: ParsedColumnProfile[];
  rows: ParsedInstrumentRow[];
  curves: CurveSeries[];
  warnings: InstrumentParseWarning[];
  parserSpec: DeterministicParserSpec;
  sdkSnippet: string;
}

// --- Explore Data & Gaussian Process Bayesian Optimization ---

export interface RegressionSummary {
  slope: number;
  intercept: number;
  rSquared: number;
  meanY: number;
  stdY: number;
  ucl3Sigma: number;
  lcl3Sigma: number;
}

export interface OutputPrediction {
  outputId: string;
  mean: number;
  std: number;
  specProb: number; // 0..1 probability of meeting project spec
}

export interface SuggestedCandidate {
  id: string;
  label: string; // "S-1", "S-2", "S-3", "S-4"
  strategy: 'exploitation' | 'exploration';
  ingredients: Record<string, number>;
  processParams: Record<string, number>;
  calculations: Record<string, number | null>;
  predictions: Record<string, OutputPrediction>;
  jointFeasibilityProb: number; // 0..1
  expectedImprovement: number;
  acquisitionScore: number;
  meetsCalcSpecs: boolean;
  rationale: string;
}

export interface GPModelMetrics {
  outputId: string;
  label: string;
  trainingCount: number;
  looRmse: number;
  looR2: number;
  lengthScale: number;
  noiseSigma: number;
}

export interface MLSuggestResult {
  projectId: string;
  primaryOutputId: string;
  models: GPModelMetrics[];
  suggestions: SuggestedCandidate[];
  bestObservedValue: number | null;
  bestObservedExpId: string | null;
}

// --- Structured Query Planner & SDK v0.0.221 Budget Validator ---

export type ColumnIdentifierSpec =
  | { kind: 'direct'; entityType: string; refName: string }
  | { kind: 'transitive'; via: ColumnIdentifierSpec; target: ColumnIdentifierSpec }
  | { kind: 'id_resolving'; source: ColumnIdentifierSpec };

export type FilterOperator = 'eq' | 'gte' | 'lte' | 'gt' | 'lt' | 'includes' | 'datetime_range';

export interface StructuredFilterSpec {
  id: string;
  label: string;
  column: ColumnIdentifierSpec;
  operator: FilterOperator;
  value: string | number | string[] | [string, string];
}

export interface SDKBudgetReport {
  maxFilterValues: number; // 50
  maxTotalFilterValues: number; // 100
  maxFilterWidth: number; // 10
  maxSplitRequests: number; // 100
  scalarValueCount: number;
  includesSizes: number[];
  totalValueCount: number;
  totalValueCountWithCursor: number;
  filterWidth: number;
  filterWidthWithCursor: number;
  exceedsPerFilterCap: boolean;
  exceedsTotalValueCap: boolean;
  exceedsWidthCap: boolean;
  fetchPageAllowed: boolean;
  allAllowed: boolean;
  splitRequestCount: number;
  chunkSize: number | null;
  errors: string[];
  warnings: string[];
}

export interface ObjectiveRankRow {
  experimentId: string;
  experimentName: string;
  stage: string;
  createdAt: string;
  specChecks: Array<{
    specId: string;
    label: string;
    actual: number | null;
    targetText: string;
    status: 'pass' | 'miss' | 'untested';
    normalizedMiss: number; // 0 if pass
  }>;
  totalMissScore: number;
  missedCount: number;
  untestedCount: number;
}

export interface QueryPlanResult {
  naturalLanguage: string;
  filters: StructuredFilterSpec[];
  sdkBudget: SDKBudgetReport;
  compiledSql: string;
  sqlParams: Array<string | number | string[]>;
  estimatedIndexPlan: string[];
  sdkPythonCode: string;
  matchedExperiments: ObjectiveRankRow[];
}

// --- Deterministic Eval Harness ---

export interface EvalCaseOutcome {
  id: string;
  domain: 'formula' | 'solver' | 'uploader' | 'ml_gp' | 'query_sdk';
  name: string;
  passed: boolean;
  expectedSummary: string;
  actualSummary: string;
  canonicalResult: Record<string, unknown>;
}

export interface EvalHarnessReport {
  total: number;
  passed: number;
  failed: number;
  byDomain: Record<string, { total: number; passed: number }>;
  parityDigestSha256: string;
  cases: EvalCaseOutcome[];
}
