"""CI-runnable harness self-tests: golden manifest schema + scorecard math.

The live harnesses (evals/smoke_live.py, evals/agent_eval.py) never run in CI;
these tests pin the parts that can rot silently - manifest integrity (ids,
tool names, contract flags) and the deterministic selection/aggregation logic.
"""

from __future__ import annotations

import pytest

from evals.scoring import (
    GATEWAY_TOOLS,
    KNOWN_TOOLS,
    aggregate,
    fits_or_names,
    load_manifest,
    selection_ok,
)
from evals.smoke_live import LARGE_LISTS
from sugra_api_mcp.catalog.loader import load_catalog

EXPECTED_QUERY_COUNT = 34  # M0 set minus deferred B8, plus D6/D7 entity_sources discoverability, plus F1-F3 listed instruments


def test_manifest_ids_unique_and_complete():
    manifest = load_manifest()
    ids = [q["id"] for q in manifest]
    assert len(ids) == len(set(ids)), "duplicate golden ids"
    assert len(ids) == EXPECTED_QUERY_COUNT
    assert "B8" not in ids, "B8 is intentionally excluded from the manifest"


def test_manifest_tool_references_are_known():
    for q in load_manifest():
        referenced = list(q["required_tools"])
        for alt in q.get("alt_tools") or []:
            referenced.extend(alt)
        referenced.extend(q.get("forbidden_tools") or [])
        referenced.extend((q.get("min_calls") or {}).keys())
        unknown = set(referenced) - KNOWN_TOOLS
        assert not unknown, f"{q['id']}: unknown tool refs {unknown}"
        assert q["query"].strip(), f"{q['id']}: empty query"
        assert q["required_tools"], f"{q['id']}: no required_tools"


def test_contract_queries_present():
    by_id = {q["id"]: q for q in load_manifest()}
    assert by_id["C5"]["contract"] == "ambiguity"
    assert by_id["E2"]["contract"] == "clean_not_found"
    assert by_id["D2"]["required_tools"] == ["sugra_entity_screen"]
    assert by_id["B1"].get("known_failure") is True


def test_selection_gateway_alias():
    spec = {"required_tools": ["gateway"]}
    for gateway_tool in GATEWAY_TOOLS:
        assert selection_ok(spec, [gateway_tool])
    assert not selection_ok(spec, ["get_snapshot"])


def test_selection_min_calls():
    spec = {"required_tools": ["get_timeseries"], "min_calls": {"get_timeseries": 2}}
    assert not selection_ok(spec, ["get_timeseries"])
    assert selection_ok(spec, ["get_timeseries", "get_timeseries"])


def test_selection_alt_sets_and_forbidden():
    spec = {
        "required_tools": ["get_snapshot"],
        "alt_tools": [["gateway"]],
        "forbidden_tools": ["resolve_entity"],
    }
    assert selection_ok(spec, ["fetch_data"])          # alt set satisfied
    assert selection_ok(spec, ["get_snapshot"])        # primary satisfied
    assert not selection_ok(spec, ["list_sources"])    # neither
    assert not selection_ok(spec, ["get_snapshot", "resolve_entity"])  # forbidden


def test_selection_extra_tools_are_harmless():
    spec = {"required_tools": ["get_snapshot"]}
    assert selection_ok(spec, ["search_endpoints", "resolve_entity", "get_snapshot"])


def _cut(hint: str) -> dict:
    return {"data": [], "meta": {"truncated": {"retry_hint": hint}}}


@pytest.mark.parametrize(
    ("result", "names", "expected"),
    [
        ({"data": [1], "meta": {}}, ["sector"], True),
        (_cut("pass a filter in params.sector"), ["sector"], True),
        (_cut("pass params.limit=3"), ["sector"], False),
        ({"error": "response_too_large", "message": "a lower params.markets_limit"}, ["markets_limit"], True),
        ({"error": "response_too_large", "message": "about 9 characters"}, ["markets_limit"], False),
        ({"error": "upstream_timeout", "message": "params.sector"}, ["sector"], False),
        (_cut("The source returns this whole dataset in one response."), [], True),
        (_cut("pass params.limit=3"), [], False),
        (None, [], False),
    ],
)
def test_a_large_answer_fits_or_names_what_narrows_it(result, names, expected):
    assert fits_or_names(result, names) is expected


def test_the_large_lists_are_catalog_operations_with_those_parameters():
    for operation_id, names in LARGE_LISTS.items():
        declared = {parameter.name for parameter in load_catalog().get(operation_id).parameters}
        assert set(names) <= declared if names else not declared


def test_aggregate_buckets_and_failed_ids():
    results = [
        {"id": "A1", "known_failure": False, "selection_ok": True, "relevance": 2, "error": None},
        {"id": "A2", "known_failure": False, "selection_ok": False, "relevance": 1, "error": None},
        {"id": "B1", "known_failure": True, "selection_ok": False, "relevance": 0, "error": None},
        {"id": "C1", "known_failure": False, "selection_ok": False, "relevance": None,
         "error": "TimeoutError: ..."},
    ]
    summary = aggregate(results)
    assert summary["total"] == 4
    assert summary["errored"] == 1
    assert summary["selection_accuracy_core"] == 0.5      # A1 ok, A2 miss; C1 errored out
    assert summary["selection_accuracy_known_failures"] == 0.0
    assert summary["relevance_mean"] == 1.0
    assert summary["failed_ids"] == ["A2"]


def test_aggregate_empty_is_honest():
    summary = aggregate([])
    assert summary["total"] == 0
    assert summary["selection_accuracy_core"] is None
    assert summary["relevance_mean"] is None
