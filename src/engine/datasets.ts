import projectsBundle from '../../shared/projects.json';
import instrumentSamplesRaw from '../../shared/instrument_samples.json';
import type {
  InstrumentSamplePreset,
  ProjectDataset,
  ProjectSpec,
  SolverFailurePreset,
} from './types';

interface ProjectsBundleJson {
  projects: ProjectDataset[];
  solverFailurePresets: SolverFailurePreset[];
}

const bundle = projectsBundle as unknown as ProjectsBundleJson;
const samples = instrumentSamplesRaw as unknown as InstrumentSamplePreset[];

function deepClone<T>(value: T): T {
  return JSON.parse(JSON.stringify(value)) as T;
}

export function getInitialProjects(): ProjectDataset[] {
  return deepClone(bundle.projects);
}

export function getSolverFailurePresets(): SolverFailurePreset[] {
  return deepClone(bundle.solverFailurePresets);
}

export function getInstrumentSamples(): InstrumentSamplePreset[] {
  return deepClone(samples);
}

export function evaluateSpecStatus(
  spec: ProjectSpec,
  value: number | null | undefined,
): 'pass' | 'miss' | 'untested' {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return 'untested';
  }
  const eps = 1e-9;
  if (spec.operator === '>=') {
    const minVal = spec.min ?? -Infinity;
    return value >= minVal - eps ? 'pass' : 'miss';
  }
  if (spec.operator === '<=') {
    const maxVal = spec.max ?? Infinity;
    return value <= maxVal + eps ? 'pass' : 'miss';
  }
  const minVal = spec.min ?? -Infinity;
  const maxVal = spec.max ?? Infinity;
  return value >= minVal - eps && value <= maxVal + eps ? 'pass' : 'miss';
}

export function formatSpecTarget(spec: ProjectSpec): string {
  const suffix = spec.unit ? ` ${spec.unit}` : '';
  if (spec.operator === '>=') {
    return `>= ${spec.min ?? 0}${suffix}`;
  }
  if (spec.operator === '<=') {
    return `<= ${spec.max ?? 0}${suffix}`;
  }
  return `${spec.min ?? 0}-${spec.max ?? 0}${suffix}`;
}
