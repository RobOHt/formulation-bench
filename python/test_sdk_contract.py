"""Runs against the published UncountablePythonSDK. Skipped when it is not installed."""

import random
from importlib.metadata import version

import pytest

pytest.importorskip("uncountable")

import sdk_contract as contract
from sdk_codegen import SDK_VERSION, build_sdk_upload_code
from uncountable.core.file_upload import MediaFileUpload, file_upload_data

GENERATED = list(contract.generated_queries())


def test_installed_sdk_is_the_version_we_name():
    assert version("UncountablePythonSDK") == SDK_VERSION


def test_planner_agrees_with_the_sdk_on_random_filters():
    rng = random.Random(2026)
    seen = {"page": 0, "one_request": 0, "split": 0, "rejected": 0}
    for _ in range(20_000):
        filters = contract.expand(contract.random_compact(rng))
        sdk = contract.sdk_verdict(filters)
        assert contract.planner_verdict(filters, sdk["requests"] is not None) == sdk, filters
        if sdk["fetchPage"]:
            seen["page"] += 1
        elif not sdk["all"]:
            seen["rejected"] += 1
        else:
            seen["one_request" if sdk["requests"] == 1 else "split"] += 1
    assert min(seen.values()) > 50, f"the random filters miss a branch: {seen}"


@pytest.mark.parametrize(
    "plan", [g[3] for g in GENERATED], ids=[f"{pid}:{query or 'no filters'}" for pid, query, _, _ in GENERATED]
)
def test_generated_query_runs_on_the_sdk(plan):
    budget = plan["sdkBudget"]
    stub, scope = contract.run_generated(plan["sdkPythonCode"])

    if not budget["allAllowed"]:
        assert "rows" not in scope and stub.listing_requests == []
        return
    expected = 1 if budget["fetchPageAllowed"] else budget["splitRequestCount"]
    assert len(stub.listing_requests) == expected
    assert [row.id for row in scope["rows"]] == [1]
    for request in stub.listing_requests:
        assert request["entityType"] == "recipe"
        assert len(request["filters"]["filters"]) == len(plan["filters"])


@pytest.mark.parametrize("project", contract.get_initial_projects(), ids=lambda p: p["id"])
def test_generated_upload_runs_on_the_sdk(project, tmp_path):
    export = tmp_path / "lab_exports" / f"{project['id']}_export.csv"
    export.parent.mkdir()
    export.write_bytes(b"sample,mfr\nPCR-30,0.94\n")
    stub, _ = contract.run_generated(build_sdk_upload_code(project["id"]), home=tmp_path)
    assert stub.uploaded == export.read_bytes()
    assert [r["fileIds"] for r in stub.uploader_requests] == [[contract.FILE_ID]]


def test_sdk_does_not_expand_home_paths(tmp_path, monkeypatch):
    """Why the generated upload calls expanduser(). examples/invoke_uploader.py passes a ~ path."""
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "export.csv").write_text("a,b\n")
    with pytest.raises(FileNotFoundError), file_upload_data(MediaFileUpload(path="~/export.csv")):
        pass


def test_fixture_is_current():
    assert contract.FIXTURE.read_text(encoding="utf-8") == contract.fixture_text(), (
        "run python/sdk_contract.py --write"
    )
