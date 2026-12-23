# FormulationBench

**Live Workbench:** [https://roboht.github.io/formulation-bench/](https://roboht.github.io/formulation-bench/)

![FormulationBench Enter Recipe Grid and Constraint Solver Infeasibility Debugger](docs/uat/01-recipe-solver-kb-infeasible.png)

A browser-runnable R&D formulation workbench, Two-Phase Simplex constraint solver with infeasibility diagnostics (IIS and minimum slack relaxations), deterministic instrument export parser (`ANYinstrument` style), Gaussian Process multi-objective Bayesian optimizer, structured query planner that applies the same filter limits as `UncountablePythonSDK` v0.0.221, and a 56-case TypeScript/Python bit-exact parity evaluation harness with a runnable Flask 3 API.

Built after testing Uncountable's public Platform Overview tour, Bodie AI tour, Sourdough Experiment DOE simulator, Off-Shade Tin Data Historian walkthrough, Knowledgebase (`Solver Troubleshooting`, `Troubleshooting Uploaders`, `Input Calculations`), and `UncountablePythonSDK` from PyPI.

## What It Does

1. **Enter Recipe & Constraint Solver (`Enter Recipe & Solver`)**
   - Preloaded with three multi-experiment industrial formulation datasets (`PCR-30 Film Grade`, `High-Temp Lithium Complex Grease`, and `Low-VOC Architectural Matte Coating`) sharing one reactive experiment store across all five tabs.
   - Evaluates live formulation calculations (`Total`, `Bio/recycled content`, `Raw material cost`, `Composite density`, non-linear composites) via a safe recursive-descent Excel/Uncountable formula parser (`SUM`, `SUMIFS`, `IF`, `MIN`, `MAX`, `ABS`, `ROUND`, `WEIGHTED_SUM`, `WEIGHTED_AVG`) with 3-color cycle detection, formula drill-down, and solver-compatibility checks.
   - Runs a deterministic **Two-Phase Simplex LP Solver** (Bland's rule, box bounds, cost minimization or L1 minimal-deviation objective) paired with an automatic **Solver Troubleshooting Diagnostic Engine** covering the first six of the eight issues in Uncountable's [Solver Troubleshooting](https://www.support.uncountable.com/knowledge-base/solver-troubleshooting/) guide (`ZERO_OR_BLANK_INGREDIENT`, `OVER_CONSTRAINED_DOF`, `HIDDEN_LOCK_CONFLICT`, `NON_SOLVER_COMPATIBLE_CALC`, `MISSING_ATTRIBUTE_DATA`, and mathematically `INFEASIBLE_POLYTOPE` with deletion-filtering minimal IIS detection and verified one-click feasible relaxations).

2. **Deterministic Instrument Uploader (`Instrument Uploader`)**
   - Infers delimiters (`,`, `;`, `\t`, `|`) to avoid single-channel parsing errors on European semicolon CSVs, skips `#` metadata preambles, normalizes European comma decimals (`0,94` -> `0.94`), strips embedded units (`"262 g"`), preserves censored values (`"<0.5"`), classifies scalar numeric vs. multi-point X-Y curve channels (with inline SVG curve plots), and fuzzy-maps drifted column headers onto project outputs.
   - Emits the parser spec as JSON plus an upload script for `UncountablePythonSDK`, and commits parsed measurements directly into the live project experiments.

3. **Explore Data & Multi-Objective Bayesian Optimization (`Explore Data & ML Suggest`)**
   - Interactive SVG scatter plot with shaded project spec target bands, OLS linear regression (`R²`), toggleable 3-sigma SPC control limits (`UCL`/`LCL`), and clickable experiment markers.
   - Fits a live **RBF Gaussian Process Regressor** (z-score feature standardization, Cholesky decomposition, exact Leave-One-Out CV `RMSE` and `R²` via the inverse precision matrix) across all project outputs, samples simplex-valid candidate formulations (`sum = 100 wt%`), computes joint `P(all specs met)` via Abramowitz-Stegun normal CDF + Expected Improvement (`EI`), and separates **Exploitation** vs. **Exploration** candidates with `± 1σ` error bars.
   - Supports live closed-loop iteration: **Promote to Enter Recipe** adds a candidate directly into the recipe grid, and **Simulate Lab Run & Retrain** generates measured outputs and retrains the GP in place.

4. **Structured Query Planner & `UncountablePythonSDK` Budget Validator (`Structured Query & SDK`)**
   - Translates plain-English queries into structured filters (including transitive linked-entity joins and bulk `includes` lists) and says what the SDK will do with them, from `fetch_page()` keeping room for its cursor to how many requests `all()` splits a long `includes` list into. The limits come from `uncountable/core/query/builder.py`.
   - Prints `QueryBuilder` code for the query, plus parameterized PostgreSQL (`$1..$N`) for this demo's sample schema, and ranks matching experiments by **Objective Search** normalized spec-miss distance.

5. **56-Case Deterministic Evaluation Harness & Python/Flask Parity (`56-Case Eval & Parity`)**
   - Both the TypeScript browser engine and the zero-dependency Python 3 engine (`python/formulation_engine.py`) execute all 56 cases in `shared/eval_cases.json` and produce the exact same SHA-256 parity digest (`812c749991c3d1b7a53ebe8f59779154fef9788a2eb4ca19b1caaddac8bd85f9`).
   - Includes a runnable **Flask 3 REST API** (`python/app.py`) exposing `/api/health`, `/api/projects`, `/api/solve`, `/api/parse-instrument`, `/api/suggest-ml`, `/api/plan-query`, and `/api/eval`.

## Local Verification & Flask API Usage

```bash
npm ci
npm test                                    # 16 Vitest tests, including the SDK contract fixture
npm run eval:ts                             # 56/56 TypeScript evals + SHA-256 parity digest
npm run build                               # Strict TypeScript check + Vite production build

python python/formulation_engine.py --eval  # 56/56 Python parity evals (identical SHA-256)
pytest python/test_formulation_engine.py -v # 5 Python parity, solver recovery & Flask API tests
python python/app.py                        # Start local Flask 3 JSON API on http://127.0.0.1:5000
```

## Checked Against the Real SDK

`python/test_sdk_contract.py` installs `UncountablePythonSDK` 0.0.221 from PyPI and holds the demo to it.

- **Planner.** The planner and the SDK's own `_require_page_filter_room()` and `_split_filters()` give the same answer on 20,000 random filter sets. The first version of this demo got `all()` wrong on about 4% of them, because it also reserved room there for a cursor that only `fetch_page()` sends.
- **Generated code.** Every query and upload script the demo prints is run as is by the real client against a local stub of the platform's API. It has not been run against a live Uncountable tenant, and the ref names and ids in it are placeholders.
- **TypeScript.** `shared/sdk_contract.json` is written from the SDK, and the Vitest suite holds the browser engine to it.

```bash
uv venv .venv-sdk --python 3.12
uv pip install --python .venv-sdk -r python/requirements-sdk.txt
.venv-sdk/bin/python -m pytest python
```

### An SDK example that fails

`examples/invoke_uploader.py` in 0.0.221 passes `"~/Downloads/my_file_to_upload.csv"` to `MediaFileUpload`, and `file_upload.py` hands that string straight to `open()`. Python does not expand `~`, so the example raises `FileNotFoundError` even when the file is there. `examples/set_recipe_output_file_sdk.py` already avoids this by building the path from `Path.home()`. Calling `expanduser()` on the path fixes it, either in the example or in `file_upload_data()` for every caller.

## Testing & Live UAT

- **Automated Suites:** 16 Vitest tests, 41 SDK contract tests, 56/56 TypeScript evals, 56/56 Python parity evals (bit-exact SHA-256 digest `812c749991c3d1b7a53ebe8f59779154fef9788a2eb4ca19b1caaddac8bd85f9`), and 5/5 pytest tests covering all 7 Flask endpoints.
- **Live Browser UAT:** End-to-end acceptance testing against the deployed GitHub Pages build (`https://roboht.github.io/formulation-bench/`) verified zero console errors across all five tabs, KB solver failure preset reproduction + one-click IIS relaxation recovery, European semicolon CSV + rheometer curve ingestion committed live into project state, GP Bayesian optimization closed-loop run & retrain, SDK filter width and split stress testing, live browser SHA-256 parity match, and zero-overflow responsive rendering at `390x844`.

### Live UAT Screenshots (`docs/uat/`)

| KB Solver Infeasibility IIS & One-Click Recovery | European Semicolon CSV & Rheometer Curve Pipeline |
|---|---|
| ![Solver Recovery](docs/uat/02-recipe-solver-recovered.png) | ![Instrument Uploader](docs/uat/03-instrument-uploader-curve.png) |

| Explore Data, 3-Sigma SPC & Closed-Loop GP Suggest | Structured Query & SDK Filter Budget |
|---|---|
| ![Explore ML](docs/uat/04-explore-ml-gp-suggest.png) | ![Structured Query SDK](docs/uat/05-structured-query-sdk.png) |

| 56-Case Deterministic Eval & TS/Python SHA-256 Parity | Mobile Responsive Check (`390x844`) |
|---|---|
| ![Eval Parity](docs/uat/06-eval-harness-parity.png) | ![Mobile Check](docs/uat/07-mobile-responsive.png) |
