"""The parameters a cut or refused answer names, read from the catalog."""

from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import pytest

from sugra_api_mcp.catalog.loader import load_catalog
from sugra_api_mcp.catalog.narrowing import (
    MAX_NAMED_COUNTS,
    MAX_NAMED_FILTERS,
    filters,
    other_counts,
    params_of,
    smaller_answer_hint,
)
from sugra_api_mcp.client import MAX_RESPONSE_CHARS
from tests.size_cut_bodies import call, chars, client_serving, events, notice


def _named(text: str) -> set[str]:
    return set(re.findall(r"params\.([A-Za-z_][A-Za-z0-9_]*)", text))


def _roots(count: int = 60) -> dict[str, Any]:
    roots = [
        {"root": f"R{i}", "name": f"Root {i}", "sector": "energy", "exchange": "NYMEX", "note": "r" * 700}
        for i in range(count)
    ]
    return {"data": {"count": count, "sectors": ["energy"], "roots": roots}, "meta": {}}


async def test_the_default_events_call_names_markets_limit(monkeypatch) -> None:
    # One event with hundreds of markets is over the cap by itself.
    result = await call(monkeypatch, "predictions_events", events(20, 600))

    assert result["error"] == "response_too_large"
    assert result["message"].endswith(
        " For a smaller answer, pass a lower params.markets_limit with a lower params.limit, "
        "or a filter in params.tag."
    )


async def test_a_cut_events_answer_names_markets_limit(monkeypatch) -> None:
    result = await call(monkeypatch, "predictions_events", events(100, 3))

    assert "params.markets_limit" in notice(result)["retry_hint"]


async def test_a_large_cross_venue_answer_names_its_pair_count_and_event_filter(monkeypatch) -> None:
    cut = await call(monkeypatch, "predictions_cross_venue", events(30, 8))
    refused = await call(monkeypatch, "predictions_cross_venue", events(3, 600))

    assert refused["error"] == "response_too_large"
    for text in (notice(cut)["retry_hint"], refused["message"]):
        assert {"pairs_limit", "slug"} <= _named(text)


async def test_a_cut_list_of_futures_roots_names_its_filters(monkeypatch) -> None:
    result = await call(monkeypatch, "futures_roots", _roots())

    assert chars(result) <= MAX_RESPONSE_CHARS
    assert "a filter in params.sector or params.exchange" in notice(result)["retry_hint"]


async def test_an_operation_without_parameters_names_none(monkeypatch) -> None:
    # Read from the catalog: a named operation can gain a parameter.
    bare = next(e.operation_id for e in load_catalog().endpoints if e.method == "GET" and not e.parameters)

    cut = await call(monkeypatch, bare, events(30, 8))
    refused = await call(monkeypatch, bare, events(3, 600))

    assert notice(cut)["retry_hint"].endswith(" The source returns this whole dataset in one response.")
    assert refused["error"] == "response_too_large"
    for text in (notice(cut)["retry_hint"], refused["message"]):
        assert _named(text) == set() and "For a smaller answer" not in text


async def test_a_typed_tool_is_never_told_a_parameter_it_does_not_take(monkeypatch) -> None:
    from sugra_api_mcp.tools import gateway
    from sugra_api_mcp.tools.typed import call_typed_tool

    items = [{"title": f"Item {i}", "summary": "s" * 400} for i in range(200)]
    client = client_serving({"data": {"items": items}, "meta": {}})
    monkeypatch.setattr(gateway, "get_client", lambda: client)
    try:
        typed = await call_typed_tool("get_latest_news", {"category": "tech"})
        plain = await gateway.call_endpoint("news_latest", params={"category": "tech"})
    finally:
        await client.aclose()

    # The operation also filters by region and source, which the tool omits.
    assert {"region", "source"} <= _named(notice(plain)["retry_hint"])
    assert {"region", "source"}.isdisjoint(_named(notice(typed)["retry_hint"]))
    assert "category" in _named(notice(typed)["retry_hint"])
    assert gateway.ACCEPTED_PARAMS.get() is None


def test_every_name_is_the_operations_own_and_optional() -> None:
    for endpoint in load_catalog().endpoints:
        params = params_of(endpoint)
        assert _named(smaller_answer_hint(endpoint)) <= set(params), endpoint.operation_id
        for name in (*other_counts(params), *filters(params)):
            assert params[name].location == "query" and not params[name].required, endpoint.operation_id
        assert len(other_counts(params)) <= MAX_NAMED_COUNTS
        assert len(filters(params)) <= MAX_NAMED_FILTERS


@pytest.mark.parametrize(
    ("operation_id", "counts", "narrowing"),
    [
        ("predictions_events", ["markets_limit"], ["tag"]),
        ("futures_roots", [], ["sector", "exchange"]),
        # offset skips and interval sets the bar size: neither narrows.
        ("quotes_symbol_historical", [], []),
    ],
)
def test_the_kinds_read_from_real_entries(operation_id, counts, narrowing) -> None:
    params = params_of(load_catalog().get(operation_id))
    assert other_counts(params) == counts
    assert filters(params) == narrowing


def _parameter(name: str, description: str | None, **schema: Any) -> SimpleNamespace:
    return SimpleNamespace(
        name=name, location="query", required=False, description=description, schema_=schema
    )


@pytest.mark.parametrize(
    "parameter",
    [
        _parameter("offset", "Number of records to skip (pagination).", type="integer"),
        _parameter("max_year", "Maximum year.", type="integer"),
        _parameter("access", "Access method filter.", type="string", default="all-access"),
        _parameter("sort", "Sort order.", type="string"),
        _parameter("silent", "", type="integer"),
        _parameter("bare", None),
    ],
)
def test_a_parameter_that_does_not_narrow_is_not_named(parameter) -> None:
    assert smaller_answer_hint(SimpleNamespace(parameters=[parameter])) == ""


def test_no_entry_names_nothing() -> None:
    assert smaller_answer_hint(None) == ""
