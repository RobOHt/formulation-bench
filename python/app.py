"""
FormulationBench Flask 3 JSON API.

Exposes the zero-dependency Python parity engine over clean REST endpoints:
  - GET  /api/health
  - GET  /api/projects
  - POST /api/solve
  - POST /api/parse-instrument
  - POST /api/suggest-ml
  - POST /api/plan-query
  - GET  /api/eval
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional

from flask import Flask, jsonify, request

from formulation_engine import (
    get_initial_projects,
    get_instrument_samples,
    get_solver_failure_presets,
    parse_instrument_export,
    plan_structured_query,
    run_bayesian_suggest,
    run_deterministic_eval_harness,
    solve_formulation,
)

app = Flask(__name__)


def _resolve_project(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if isinstance(payload.get("project"), dict):
        return payload["project"]
    project_id = payload.get("projectId")
    if project_id:
        for p in get_initial_projects():
            if p["id"] == project_id:
                return p
    return None


@app.get("/api/health")
def health():
    return jsonify({"status": "ok", "service": "formulation-bench-python", "engine": "parity-v1"})


@app.get("/api/projects")
def projects():
    return jsonify(
        {
            "projects": get_initial_projects(),
            "solverFailurePresets": get_solver_failure_presets(),
            "instrumentSamples": get_instrument_samples(),
        }
    )


@app.post("/api/solve")
def solve():
    payload = request.get_json(silent=True) or {}
    project = _resolve_project(payload)
    if not project:
        return jsonify({"error": "Missing or unknown 'project' / 'projectId'"}), 400
    experiment_id = payload.get("experimentId") or project["experiments"][0]["id"]
    result = solve_formulation(
        {
            "project": project,
            "experimentId": experiment_id,
            "ingredientLocks": payload.get("ingredientLocks") or {},
            "calcConstraints": payload.get("calcConstraints") or [],
            "objective": payload.get("objective"),
            "enforceUncountableZeroRule": payload.get("enforceUncountableZeroRule", True),
        }
    )
    return jsonify(result)


@app.post("/api/parse-instrument")
def parse_instrument():
    payload = request.get_json(silent=True) or {}
    raw_text = payload.get("rawText")
    if not isinstance(raw_text, str):
        return jsonify({"error": "Missing 'rawText' string"}), 400
    project = _resolve_project(payload)
    result = parse_instrument_export(raw_text, project)
    return jsonify(result)


@app.post("/api/suggest-ml")
def suggest_ml():
    payload = request.get_json(silent=True) or {}
    project = _resolve_project(payload)
    if not project:
        return jsonify({"error": "Missing or unknown 'project' / 'projectId'"}), 400
    options = payload.get("options") or {}
    if "primaryOutputId" in payload and "primaryOutputId" not in options:
        options["primaryOutputId"] = payload["primaryOutputId"]
    if "seed" in payload and "seed" not in options:
        options["seed"] = payload["seed"]
    result = run_bayesian_suggest(project, options)
    return jsonify(result)


@app.post("/api/plan-query")
def plan_query():
    payload = request.get_json(silent=True) or {}
    project = _resolve_project(payload)
    if not project:
        return jsonify({"error": "Missing or unknown 'project' / 'projectId'"}), 400
    nl = payload.get("naturalLanguage", "")
    custom_filters = payload.get("filters")
    result = plan_structured_query(project, nl, custom_filters)
    return jsonify(result)


@app.get("/api/eval")
def run_eval():
    return jsonify(run_deterministic_eval_harness())


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5055"))
    app.run(host="127.0.0.1", port=port, debug=False)
