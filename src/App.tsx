import { useEffect, useMemo, useState } from 'react';
import {
  FlaskConical,
  FileSpreadsheet,
  Sparkles,
  Database,
  ShieldCheck,
  RotateCcw,
  Layers,
  CheckCircle2,
  AlertTriangle,
  X,
} from 'lucide-react';
import {
  getInitialProjects,
  evaluateProjectCalculations,
  evaluateSpecStatus,
} from './engine';
import type { ExperimentRecord, ProjectDataset } from './engine';
import { RecipeSolverTab } from './components/RecipeSolverTab';
import { UploaderTab } from './components/UploaderTab';
import { ExploreMlTab } from './components/ExploreMlTab';
import { QueryPlannerTab } from './components/QueryPlannerTab';
import { EvalParityTab } from './components/EvalParityTab';
import { SDK_VERSION } from './engine/sdkCodegen';

export type WorkspaceTabId = 'recipe' | 'uploader' | 'explore' | 'query' | 'eval';

interface ToastNotice {
  kind: 'success' | 'info' | 'warning';
  text: string;
}

const TABS: Array<{ id: WorkspaceTabId; label: string; icon: typeof FlaskConical }> = [
  { id: 'recipe', label: 'Enter Recipe & Solver', icon: FlaskConical },
  { id: 'uploader', label: 'Instrument Uploader', icon: FileSpreadsheet },
  { id: 'explore', label: 'Explore Data & ML Suggest', icon: Sparkles },
  { id: 'query', label: 'Structured Query & SDK', icon: Database },
  { id: 'eval', label: '56-Case Eval & Parity', icon: ShieldCheck },
];

export function App() {
  const [projects, setProjects] = useState<ProjectDataset[]>(() => getInitialProjects());
  const [activeProjectId, setActiveProjectId] = useState<string>(() => {
    const initial = getInitialProjects();
    return initial[0]?.id ?? '';
  });
  const [activeExpByProject, setActiveExpByProject] = useState<Record<string, string>>(() => {
    const initial = getInitialProjects();
    const map: Record<string, string> = {};
    for (const p of initial) {
      if (p.experiments[0]) {
        map[p.id] = p.experiments[0].id;
      }
    }
    return map;
  });
  // A link ending in #query or #uploader opens that tab directly
  const [activeTab, setActiveTab] = useState<WorkspaceTabId>(
    () => TABS.find((tab) => window.location.hash === `#${tab.id}`)?.id ?? 'recipe',
  );
  useEffect(() => {
    document.getElementById(`tab-${activeTab}`)?.scrollIntoView({ inline: 'center', block: 'nearest' });
  }, [activeTab]);
  const [toast, setToast] = useState<ToastNotice | null>(null);

  const activeProject = useMemo(() => {
    return projects.find((p) => p.id === activeProjectId) ?? projects[0];
  }, [projects, activeProjectId]);

  const activeExperimentId = useMemo(() => {
    if (!activeProject) return '';
    const candidate = activeExpByProject[activeProject.id];
    if (candidate && activeProject.experiments.some((e) => e.id === candidate)) {
      return candidate;
    }
    return activeProject.experiments[0]?.id ?? '';
  }, [activeProject, activeExpByProject]);

  const activeExperiment = useMemo(() => {
    if (!activeProject) return undefined;
    return (
      activeProject.experiments.find((e) => e.id === activeExperimentId) ??
      activeProject.experiments[0]
    );
  }, [activeProject, activeExperimentId]);

  const activeSpecSummary = useMemo(() => {
    if (!activeProject || !activeExperiment) {
      return { met: 0, total: 0 };
    }
    const calcMap = evaluateProjectCalculations(activeProject, activeExperiment);
    let met = 0;
    for (const spec of activeProject.specs) {
      const val =
        spec.source === 'calculation'
          ? (calcMap[spec.key]?.value ?? null)
          : (activeExperiment.outputs[spec.key] ?? null);
      if (evaluateSpecStatus(spec, val) === 'pass') {
        met += 1;
      }
    }
    return { met, total: activeProject.specs.length };
  }, [activeProject, activeExperiment]);

  const showNotice = (kind: ToastNotice['kind'], text: string) => {
    setToast({ kind, text });
  };

  const handleSelectProject = (projectId: string) => {
    setActiveProjectId(projectId);
  };

  const handleSelectExperiment = (projectId: string, experimentId: string) => {
    setActiveExpByProject((prev) => ({ ...prev, [projectId]: experimentId }));
  };

  const handleUpdateProject = (
    projectId: string,
    updater: (prev: ProjectDataset) => ProjectDataset
  ) => {
    setProjects((prev) => prev.map((p) => (p.id === projectId ? updater(p) : p)));
  };

  const handleUpdateExperiment = (
    projectId: string,
    experimentId: string,
    updater: (prev: ExperimentRecord) => ExperimentRecord
  ) => {
    setProjects((prev) =>
      prev.map((p) => {
        if (p.id !== projectId) return p;
        return {
          ...p,
          experiments: p.experiments.map((e) => (e.id === experimentId ? updater(e) : e)),
        };
      })
    );
  };

  const handleAddExperiment = (
    projectId: string,
    experiment: ExperimentRecord,
    switchToRecipe = false
  ) => {
    setProjects((prev) =>
      prev.map((p) => {
        if (p.id !== projectId) return p;
        return {
          ...p,
          experiments: [...p.experiments, experiment],
        };
      })
    );
    setActiveExpByProject((prev) => ({ ...prev, [projectId]: experiment.id }));
    if (switchToRecipe) {
      setActiveProjectId(projectId);
      setActiveTab('recipe');
    }
  };

  const handleCommitInstrumentRows = (
    projectId: string,
    matchedUpdates: Array<{
      experimentId: string;
      outputs: Record<string, number | null>;
      note?: string;
    }>,
    newExperiments: ExperimentRecord[]
  ) => {
    setProjects((prev) =>
      prev.map((p) => {
        if (p.id !== projectId) return p;
        const updateById = new Map<
          string,
          { outputs: Record<string, number | null>; notes: string[] }
        >();
        for (const u of matchedUpdates) {
          const existing = updateById.get(u.experimentId) ?? { outputs: {}, notes: [] };
          for (const [k, v] of Object.entries(u.outputs)) {
            if (v !== null) existing.outputs[k] = v;
          }
          if (u.note && !existing.notes.includes(u.note)) {
            existing.notes.push(u.note);
          }
          updateById.set(u.experimentId, existing);
        }
        const updatedExisting = p.experiments.map((exp) => {
          const patch = updateById.get(exp.id);
          if (!patch) return exp;
          const mergedOutputs: Record<string, number | null> = { ...exp.outputs };
          for (const [k, v] of Object.entries(patch.outputs)) {
            if (v !== null) {
              mergedOutputs[k] = v;
            }
          }
          const combinedNote = patch.notes.join(' | ');
          return {
            ...exp,
            outputs: mergedOutputs,
            notes: combinedNote
              ? exp.notes
                ? `${exp.notes} | ${combinedNote}`
                : combinedNote
              : exp.notes,
          };
        });
        return {
          ...p,
          experiments: [...updatedExisting, ...newExperiments],
        };
      })
    );
    showNotice(
      'success',
      `Committed instrument measurements: ${matchedUpdates.length} existing run(s) updated, ${newExperiments.length} new experiment(s) added to ${activeProject?.name ?? projectId}.`
    );
  };

  const handleResetProject = () => {
    if (!activeProject) return;
    const freshList = getInitialProjects();
    const freshProject = freshList.find((p) => p.id === activeProject.id);
    if (!freshProject) return;
    setProjects((prev) => prev.map((p) => (p.id === activeProject.id ? freshProject : p)));
    if (freshProject.experiments[0]) {
      setActiveExpByProject((prev) => ({
        ...prev,
        [freshProject.id]: freshProject.experiments[0].id,
      }));
    }
    showNotice('info', `Reset "${freshProject.name}" to baseline dataset.`);
  };

  const handleJumpToExperiment = (experimentId: string) => {
    if (!activeProject) return;
    setActiveExpByProject((prev) => ({ ...prev, [activeProject.id]: experimentId }));
    setActiveTab('recipe');
  };

  if (!activeProject || !activeExperiment) {
    return (
      <div className="main-container">
        <div className="banner banner-error">
          No formulation projects loaded from engine datasets.
        </div>
      </div>
    );
  }

  const allMet = activeSpecSummary.total > 0 && activeSpecSummary.met === activeSpecSummary.total;

  return (
    <>
      <header className="topbar">
        <div className="topbar-upper">
          <div className="brand-block">
            <div className="brand-mark" aria-hidden="true">
              <FlaskConical size={20} />
            </div>
            <div>
              <h1 className="brand-title">FormulationBench</h1>
              <p className="brand-subtitle">
                R&amp;D Formulation Solver, Instrument Pipeline &amp; Closed-Loop ML
              </p>
            </div>
          </div>

          <div className="topbar-controls">
            <div className="project-switcher" role="group" aria-label="Select formulation project">
              {projects.map((proj) => (
                <button
                  key={proj.id}
                  type="button"
                  className={`project-btn ${proj.id === activeProject.id ? 'active' : ''}`}
                  onClick={() => handleSelectProject(proj.id)}
                >
                  {proj.name}
                </button>
              ))}
            </div>

            <button
              type="button"
              className="reset-btn"
              onClick={handleResetProject}
              title="Reset active project experiments and edits to baseline"
            >
              <RotateCcw size={13} />
              Reset Project
            </button>
          </div>
        </div>

        <div className="topbar-meta">
          <div className="topbar-meta-inner">
            <nav className="tab-nav" role="tablist" aria-label="FormulationBench workspaces">
              {TABS.map((tab) => {
                const Icon = tab.icon;
                const isSelected = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    role="tab"
                    id={`tab-${tab.id}`}
                    aria-selected={isSelected}
                    aria-controls={`panel-${tab.id}`}
                    className={`tab-btn ${isSelected ? 'active' : ''}`}
                    onClick={() => setActiveTab(tab.id)}
                  >
                    <Icon size={15} />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </nav>

            <div className="header-pills">
              <span className="summary-pill">
                <Layers size={12} />
                <span>{activeProject.materialFamily}</span>
              </span>
              <span className="summary-pill">
                <strong className="mono">{activeProject.experiments.length}</strong> experiments
              </span>
              <span className={`summary-pill ${allMet ? 'pill-pass' : 'pill-warn'}`}>
                {allMet ? <CheckCircle2 size={12} /> : <AlertTriangle size={12} />}
                <strong className="mono">
                  {activeSpecSummary.met}/{activeSpecSummary.total}
                </strong>{' '}
                specs met on <span className="mono">{activeExperiment.name}</span>
              </span>
            </div>
          </div>
        </div>
      </header>

      <main className="main-container">
        {toast && (
          <div
            className={`banner ${
              toast.kind === 'success'
                ? 'banner-success'
                : toast.kind === 'warning'
                  ? 'banner-warning'
                  : 'banner-info'
            }`}
            role="status"
          >
            <div className="banner-content">
              {toast.kind === 'success' ? (
                <CheckCircle2 size={16} style={{ flexShrink: 0, marginTop: 2 }} />
              ) : (
                <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
              )}
              <span>{toast.text}</span>
            </div>
            <button
              type="button"
              className="btn btn-xs"
              onClick={() => setToast(null)}
              aria-label="Dismiss notification"
            >
              <X size={13} />
            </button>
          </div>
        )}

        <div
          id={`panel-${activeTab}`}
          role="tabpanel"
          aria-labelledby={`tab-${activeTab}`}
        >
          {activeTab === 'recipe' && (
            <RecipeSolverTab
              projects={projects}
              project={activeProject}
              experiment={activeExperiment}
              onSelectProject={handleSelectProject}
              onSelectExperiment={handleSelectExperiment}
              onUpdateProject={handleUpdateProject}
              onUpdateExperiment={handleUpdateExperiment}
              onNotify={showNotice}
            />
          )}

          {activeTab === 'uploader' && (
            <UploaderTab
              projects={projects}
              project={activeProject}
              onSelectProject={handleSelectProject}
              onCommitRows={handleCommitInstrumentRows}
            />
          )}

          {activeTab === 'explore' && (
            <ExploreMlTab
              project={activeProject}
              onAddExperiment={(exp, switchToRecipe) =>
                handleAddExperiment(activeProject.id, exp, switchToRecipe)
              }
              onJumpToExperiment={handleJumpToExperiment}
              onNotify={showNotice}
            />
          )}

          {activeTab === 'query' && (
            <QueryPlannerTab
              project={activeProject}
              onJumpToExperiment={handleJumpToExperiment}
            />
          )}

          {activeTab === 'eval' && <EvalParityTab />}
        </div>
      </main>

      <footer className="app-footer">
        <div className="app-footer-inner">
          <span>
            <strong>FormulationBench</strong> — Deterministic LP Simplex Solver, ANYinstrument
            Parser, RBF Gaussian Process BO &amp; SDK v{SDK_VERSION} Query Planner
          </span>
          <span className="mono">
            Active Project: {activeProject.name} ({activeProject.id})
          </span>
        </div>
      </footer>
    </>
  );
}
