"""Checks everything this demo says about UncountablePythonSDK against the published package.

    uv venv .venv-sdk && uv pip install --python .venv-sdk -r python/requirements-sdk.txt
    .venv-sdk/bin/python -m pytest python/test_sdk_contract.py
    .venv-sdk/bin/python python/sdk_contract.py --write   # refresh shared/sdk_contract.json

The fixture this writes is what holds the TypeScript engine to the same results.
"""

import json
import os
import random
import sys
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

from uncountable.core.query import builder
from uncountable.types import entity_t, listing_t

sys.path.insert(0, str(Path(__file__).parent))

from formulation_engine import (  # noqa: E402
    get_initial_projects,
    plan_structured_query,
    validate_sdk_query_budget,
)
from sdk_codegen import SDK_VERSION, build_sdk_upload_code, is_datetime_filter  # noqa: E402

FIXTURE = Path(__file__).parent.parent / "shared" / "sdk_contract.json"
FILE_ID = 718

QUERIES = [
    "PCR >= 30 and dart impact >= 250 and cost <= 1.45",
    "experiments with high melt flow > 1.1",
    "cost <= 1.45 and pcr >= 28",
    "PCR >= 30 and cost <= 1.45 and stage in (DOE, Validated) and since 2025",
    "mfi between 0.8 and 1.2 and supplier Dow",
    "haze < 12.5 and stage = DOE",
    "haze < 12.5",
    "from 2025-01-01 to 2026-12-31 and stage in (Baseline)",
    "",
]


def direct(entity_type, ref_name):
    return {"kind": "direct", "entityType": entity_type, "refName": ref_name}


def transitive(via, target):
    return {"kind": "transitive", "via": via, "target": target}


SUPPLIER_COLUMN = transitive(
    transitive(direct("experiment", "recipe_id"), direct("recipe", "ingredient_id")),
    direct("ingredient", "supplier_name"),
)
CERT_COLUMN = transitive(
    transitive(
        transitive(
            transitive(direct("experiment", "recipe_id"), direct("recipe", "ingredient_id")),
            direct("ingredient", "lot_id"),
        ),
        direct("lot", "supplier_id"),
    ),
    direct("supplier", "iso_certification"),
)


def batch_ids(count):
    return {
        "column": {"kind": "id_resolving", "source": direct("experiment", "batch_id")},
        "operator": "includes",
        "value": [f"BATCH-{i:04d}" for i in range(1, count + 1)],
    }


def equals(column, value):
    return {"column": column, "operator": "eq", "value": value}


def at_least(column, value):
    return {"column": column, "operator": "gte", "value": value}


# The filters a visitor can add with the buttons on the Structured Query tab
CUSTOM_FILTERS = {
    "supplier": [equals(SUPPLIER_COLUMN, "GreenLoop Polymers")],
    "deep_cert": [equals(CERT_COLUMN, "ISO-9001")],
    "includes_65": [batch_ids(65)],
    "supplier_and_includes_65": [equals(SUPPLIER_COLUMN, "GreenLoop Polymers"), batch_ids(65)],
    "includes_125": [batch_ids(125)],
    "too_wide": [equals(CERT_COLUMN, "ISO-9001"), equals(SUPPLIER_COLUMN, "GreenLoop Polymers")],
    "stress_test_button": [
        at_least(direct("calculation", "pcr_pct"), 30),
        at_least(direct("output", "dart_impact"), 250),
        equals(SUPPLIER_COLUMN, "GreenLoop Polymers"),
        equals(CERT_COLUMN, "ISO-9001"),
        batch_ids(65),
    ],
}

# ------------------------------------------------------------------ planner vs the real builder

COLUMNS = {
    "direct": direct("experiment", "col"),
    "date": direct("experiment", "created_at"),
    "supplier": SUPPLIER_COLUMN,
    "lot": transitive(direct("experiment", "ingredient_lot_id"), direct("ingredient_lot", "supplier")),
    "resolving": {"kind": "id_resolving", "source": direct("experiment", "batch_id")},
}


def expand(compact):
    """[[column, operator, size]] -> filters. The TypeScript test expands these the same way."""
    filters = []
    for column, operator, size in compact:
        if operator == "includes":
            value = [f"v{i}" for i in range(size)]
        elif operator == "datetime_range":
            value = ["2025-01-01", "2026-12-31"]
        elif operator == "eq":
            value = "x"
        else:
            value = size
        filters.append({"column": COLUMNS[column], "operator": operator, "value": value})
    return filters


def random_compact(rng):
    compact = []
    for _ in range(rng.choice([0, 1, 1, 2, 2, 3, 4, 6, 9])):
        operator = rng.choice(["eq", "gte", "lte", "includes", "includes", "datetime_range"])
        if operator == "datetime_range":
            compact.append(["date", operator, 0])
        elif operator == "includes":
            size = rng.choice([1, 2, 10, 33, 48, 49, 50, 51, 65, 99, 100, 101, 125, 250, 600])
            compact.append([rng.choice(["direct", "resolving"]), operator, size])
        else:
            column = rng.choice(["direct", "direct", "lot", "supplier"]) if operator == "eq" else "direct"
            compact.append([column, operator, rng.randint(1, 99)])
    if rng.random() < 0.12:  # many scalar filters, to reach the total value cap
        compact += [["direct", "eq", 1]] * rng.randint(40, 101)
    return compact


def sdk_column(col):
    if col["kind"] == "direct":
        return listing_t.ColumnIdentifierEntityRefName(
            entity_type=entity_t.EntityType.RECIPE, ref_name=col["refName"]
        )
    if col["kind"] == "transitive":
        return listing_t.ColumnIdentifierTransitive(
            entity_type=entity_t.EntityType.RECIPE, via=sdk_column(col["via"]), target=sdk_column(col["target"])
        )
    return listing_t.ColumnIdentifierIdResolving(
        source=sdk_column(col["source"]), resolve=listing_t.LoadResolveType.LABEL
    )


def sdk_filter(spec):
    column = sdk_column(spec["column"])
    if is_datetime_filter(spec):
        return listing_t.FilterSpecDatetimeRange(
            column=column, value=listing_t.DatetimeRange(start=datetime(2025, 1, 1, tzinfo=UTC))
        )
    if spec["operator"] == "includes":
        return listing_t.FilterSpecInclude(column=column, value=tuple(spec["value"]))
    if spec["operator"] == "eq":
        return listing_t.FilterSpecEquals(column=column, value=spec["value"])
    spec_class = {"gte": listing_t.FilterSpecGeq, "lte": listing_t.FilterSpecLeq}[spec["operator"]]
    return spec_class(column=column, value=Decimal(spec["value"]))


def sdk_verdict(filters):
    """What the SDK's own functions do with these filters."""
    specs = tuple(sdk_filter(f) for f in filters)
    width = builder._filter_width(filters=specs)
    try:
        builder._require_page_filter_room(filters=specs)
        page = True
    except ValueError:
        page = False
    try:
        requests = len(builder._split_filters(filters=specs))
    except ValueError:
        requests = None
    return {
        "width": width,
        "fetchPage": page,
        # all() leaves the width check to the API, which has the same cap
        "all": requests is not None and width <= builder._MAX_FILTER_WIDTH,
        "requests": requests,
    }


def planner_verdict(filters, requests_known=True):
    budget = validate_sdk_query_budget(filters)
    return {
        "width": budget["filterWidth"],
        "fetchPage": budget["fetchPageAllowed"],
        "all": budget["allAllowed"],
        "requests": budget["splitRequestCount"] if requests_known else None,
    }


# ------------------------------------------------------------------ a stub of the platform's API


class StubPlatform:
    """Answers the endpoints the generated code calls, and records what it was sent."""

    def __init__(self):
        self.listing_requests, self.uploader_requests, self.uploaded = [], [], b""
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def reply(self, status, body=b"", **headers):
                self.send_response(status)
                for name, value in {"Tus-Resumable": "1.0.0", "Content-Length": str(len(body)), **headers}.items():
                    self.send_header(name.replace("_", "-"), value)
                self.end_headers()
                self.wfile.write(body)

            def body(self):
                return self.rfile.read(int(self.headers.get("Content-Length") or 0))

            def do_POST(self):
                body = self.body()
                if self.path.endswith("/file_upload/files"):
                    stub.uploaded, stub.length = b"", self.headers["Upload-Length"]
                    return self.reply(201, Location=f"http://{self.headers['Host']}{self.path}/{FILE_ID}")
                payload = json.loads(parse_qs(body.decode())["data"][0])  # the SDK posts JSON in a form field
                if self.path.endswith("/uploader/invoke_uploader"):
                    stub.uploader_requests.append(payload)
                    data = {"modificationMade": True}
                else:
                    assert self.path.endswith("/listing/fetch_listing"), self.path
                    stub.listing_requests.append(payload)
                    data = {"results": [{"columnValues": [1] + [None] * (len(payload["columns"]) - 1)}]}
                self.reply(200, json.dumps({"data": data}).encode(), Content_Type="application/json")

            def do_HEAD(self):
                self.reply(200, Upload_Offset=str(len(stub.uploaded)), Upload_Length=stub.length)

            def do_PATCH(self):
                stub.uploaded += self.body()
                self.reply(204, Upload_Offset=str(len(stub.uploaded)))

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)

    @contextmanager
    def running(self):
        threading.Thread(target=self.server.serve_forever, args=(0.02,), daemon=True).start()
        try:
            yield self
        finally:
            self.server.shutdown()
            self.server.server_close()


def run_generated(code, home=None):
    """Runs generated code exactly as printed, against the stub. Returns (stub, its variables)."""
    stub = StubPlatform()
    env = {
        "UNC_BASE_URL": f"http://127.0.0.1:{stub.server.server_port}",
        "UNC_API_ID": "id",
        "UNC_API_SECRET_KEY": "secret",
        **({"HOME": str(home)} if home else {}),
    }
    before = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    scope = {"__name__": "generated"}
    try:
        with stub.running():
            exec(compile(code, "<generated>", "exec"), scope)
    finally:
        for key, value in before.items():
            os.environ.pop(key) if value is None else os.environ.__setitem__(key, value)
    return stub, scope


# ------------------------------------------------------------------ fixture


def generated_queries():
    projects = get_initial_projects()
    for project in projects:
        for query in QUERIES:
            yield project["id"], query, None, plan_structured_query(project, query)
    for name, filters in CUSTOM_FILTERS.items():
        yield projects[0]["id"], name, filters, plan_structured_query(projects[0], name, filters)


def build_fixture():
    rng = random.Random(95)
    compacts = [random_compact(rng) for _ in range(400)]
    return {
        "sdkVersion": SDK_VERSION,
        "budgets": [{"filters": c, "sdk": sdk_verdict(expand(c))} for c in compacts],
        "queries": [
            {"projectId": pid, "query": query, "filters": filters, "code": plan["sdkPythonCode"]}
            for pid, query, filters, plan in generated_queries()
        ],
        "uploads": [{"projectId": p["id"], "code": build_sdk_upload_code(p["id"])} for p in get_initial_projects()],
    }


def fixture_text():
    fixture = build_fixture()
    lines = ["{", f' "sdkVersion": {json.dumps(fixture["sdkVersion"])},']
    for key in ("budgets", "queries", "uploads"):
        rows = ",\n".join("  " + json.dumps(row, ensure_ascii=False) for row in fixture[key])
        lines.append(f' "{key}": [\n{rows}\n ]' + ("," if key != "uploads" else ""))
    return "\n".join([*lines, "}"]) + "\n"


if __name__ == "__main__":
    if "--write" in sys.argv:
        FIXTURE.write_text(fixture_text(), encoding="utf-8")
        print("wrote", FIXTURE)
    else:
        sys.exit(__doc__)
