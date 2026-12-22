"""Pytest suite for FormulationBench Python parity engine, Flask API, and TS bit-exact parity."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

PYTHON_DIR = Path(__file__).resolve().parent
ROOT_DIR = PYTHON_DIR.parent
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from app import app
from formulation_engine import (
    compute_regression_and_spc,
    evaluate_formula_expression,
    evaluate_project_calculations,
    get_initial_projects,
    get_instrument_samples,
    get_solver_failure_presets,
    parse_instrument_export,
    run_deterministic_eval_harness,
    solve_formulation,
)


def _get_project(pid: str):
    return next(p for p in get_initial_projects() if p["id"] == pid)


def test_python_56_eval_cases_pass():
    report = run_deterministic_eval_harness()
    assert report["total"] == 56
    assert report["passed"] == 56
    assert report["failed"] == 0
    assert report["byDomain"] == {
        "formula": {"total": 12, "passed": 12},
        "solver": {"total": 12, "passed": 12},
        "uploader": {"total": 10, "passed": 10},
        "ml_gp": {"total": 10, "passed": 10},
        "query_sdk": {"total": 12, "passed": 12},
    }
    assert len(report["parityDigestSha256"]) == 64


def test_bit_exact_sha256_parity_with_typescript():
    py_report = run_deterministic_eval_harness()
    proc = subprocess.run(
        ["npm", "run", "eval:ts"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        shell=(sys.platform == "win32"),
        check=True,
    )
    match = re.search(r"PARITY_SHA256=([0-9a-f]{64})", proc.stdout)
    assert match is not None, f"PARITY_SHA256 not found in TS eval output:\n{proc.stdout}"
    ts_digest = match.group(1)
    assert py_report["parityDigestSha256"] == ts_digest


def test_solver_failure_presets_and_fixes():
    presets = get_solver_failure_presets()
    assert len(presets) == 4
    expected_codes = {
        "preset-kb1-zero-ingredient": "ZERO_OR_BLANK_INGREDIENT",
        "preset-kb2-overconstrained-dof": "OVER_CONSTRAINED_DOF",
        "preset-kb3-hidden-lock": "HIDDEN_LOCK_CONFLICT",
        "preset-kb6-infeasible-polytope": "INFEASIBLE_POLYTOPE",
    }

    for preset in presets:
        proj = _get_project(preset["projectId"])
        exp = next(e for e in proj["experiments"] if e["id"] == preset["experimentId"])
        if preset.get("ingredientOverrides"):
            exp["ingredients"].update(preset["ingredientOverrides"])
        res = solve_formulation(
            {
                "project": proj,
                "experimentId": preset["experimentId"],
                "ingredientLocks": preset["ingredientLocks"],
                "calcConstraints": preset["calcConstraints"],
            }
        )
        assert res["status"] != "feasible"
        codes = [d["code"] for d in res["diagnostics"]]
        assert expected_codes[preset["id"]] in codes

        fix = next((d["fix"] for d in res["diagnostics"] if d.get("fix")), None)
        assert fix is not None
        action = fix["actionType"]
        if action == "seed_zero_ingredients":
            exp["ingredients"][fix["targetId"]] = fix["suggestedValue"]
            fixed = solve_formulation(
                {
                    "project": proj,
                    "experimentId": preset["experimentId"],
                    "ingredientLocks": preset["ingredientLocks"],
                    "calcConstraints": preset["calcConstraints"],
                }
            )
            assert fixed["status"] == "feasible"
        elif action == "unlock_ingredient":
            locks = dict(preset["ingredientLocks"])
            locks.pop(fix["targetId"], None)
            fixed = solve_formulation(
                {
                    "project": proj,
                    "experimentId": preset["experimentId"],
                    "ingredientLocks": locks,
                    "calcConstraints": preset["calcConstraints"],
                }
            )
            assert fixed["status"] == "feasible"
        elif action == "unlock_hidden_locks":
            visible = [c for c in preset["calcConstraints"] if not c.get("hidden")]
            fixed = solve_formulation(
                {
                    "project": proj,
                    "experimentId": preset["experimentId"],
                    "ingredientLocks": preset["ingredientLocks"],
                    "calcConstraints": visible,
                }
            )
            assert fixed["status"] == "feasible"
        elif action == "relax_constraint":
            relaxed = [
                ({**c, "target": fix["suggestedValue"]} if c["id"] == fix["targetId"] else c)
                for c in preset["calcConstraints"]
            ]
            fixed = solve_formulation(
                {
                    "project": proj,
                    "experimentId": preset["experimentId"],
                    "ingredientLocks": preset["ingredientLocks"],
                    "calcConstraints": relaxed,
                }
            )
            assert fixed["status"] == "feasible"


def test_edge_cases_formula_spc_and_empty_uploader():
    div0 = evaluate_formula_expression("42 / 0")
    assert div0["value"] is None
    assert "Division by zero" in (div0["error"] or "")

    reg = compute_regression_and_spc([{"x": 1.0, "y": 2.0}, {"x": 2.0, "y": 4.0}, {"x": 3.0, "y": 6.0}])
    assert pytest.approx(reg["slope"], abs=1e-6) == 2.0
    assert pytest.approx(reg["rSquared"], abs=1e-6) == 1.0

    empty_parse = parse_instrument_export("   \n  ")
    assert empty_parse["rows"] == []
    assert empty_parse["warnings"][0]["code"] == "EMPTY_INPUT"

    proj = _get_project("low-voc-coating")
    calcs = evaluate_project_calculations(proj, proj["experiments"][-1])
    assert calcs["total_wt"]["value"] == pytest.approx(100.0, abs=1e-6)
    assert calcs["voc_g_l"]["value"] <= 50.0


def test_flask_api_endpoints():
    client = app.test_client()

    # 1. /api/health
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.get_json()["status"] == "ok"

    # 2. /api/projects
    r_proj = client.get("/api/projects")
    assert r_proj.status_code == 200
    proj_payload = r_proj.get_json()
    assert len(proj_payload["projects"]) == 3
    assert len(proj_payload["solverFailurePresets"]) == 4
    assert len(proj_payload["instrumentSamples"]) == 5

    # 3. /api/solve (feasible + infeasible + 400 validation)
    r_solve_bad = client.post("/api/solve", json={})
    assert r_solve_bad.status_code == 400

    r_solve = client.post(
        "/api/solve",
        json={
            "projectId": "pcr30-film",
            "experimentId": "exp-pcr30-v1",
            "ingredientLocks": {},
            "calcConstraints": [
                {"id": "c-tot", "calcId": "total_wt", "op": "=", "target": 100},
                {"id": "c-pcr", "calcId": "pcr_pct", "op": ">=", "target": 35},
            ],
            "objective": {"calcId": "cost_per_kg", "direction": "min"},
        },
    )
    assert r_solve.status_code == 200
    solve_data = r_solve.get_json()
    assert solve_data["status"] == "feasible"
    assert solve_data["solvedCalculations"]["cost_per_kg"] == pytest.approx(1.3463, abs=1e-3)

    # 4. /api/parse-instrument
    eu_sample = next(s for s in get_instrument_samples() if s["id"] == "euro-semicolon-mfi")
    r_parse = client.post(
        "/api/parse-instrument",
        json={"projectId": "pcr30-film", "rawText": eu_sample["rawText"]},
    )
    assert r_parse.status_code == 200
    parse_data = r_parse.get_json()
    assert parse_data["delimiter"] == ";"
    assert parse_data["singleChannelAvoided"] is True
    assert parse_data["decimalSeparator"] == ","

    r_parse_bad = client.post("/api/parse-instrument", json={})
    assert r_parse_bad.status_code == 400

    # 5. /api/suggest-ml
    r_ml = client.post("/api/suggest-ml", json={"projectId": "pcr30-film", "seed": 42})
    assert r_ml.status_code == 200
    ml_data = r_ml.get_json()
    assert len(ml_data["suggestions"]) == 4
    assert len(ml_data["models"]) == 3

    # 6. /api/plan-query
    r_query = client.post(
        "/api/plan-query",
        json={
            "projectId": "pcr30-film",
            "naturalLanguage": "PCR >= 30 and cost <= 1.45 and supplier Dow",
        },
    )
    assert r_query.status_code == 200
    q_data = r_query.get_json()
    assert q_data["sdkBudget"]["fetchPageAllowed"] is True
    assert "JOIN ingredient_lots" in q_data["compiledSql"]
    assert len(q_data["matchedExperiments"]) >= 1

    # 7. /api/eval
    r_eval = client.get("/api/eval")
    assert r_eval.status_code == 200
    eval_data = r_eval.get_json()
    assert eval_data["passed"] == 56
    assert eval_data["total"] == 56
    assert eval_data["parityDigestSha256"] == run_deterministic_eval_harness()["parityDigestSha256"]
