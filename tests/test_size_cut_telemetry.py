"""A result the size cap cut says so on its span: two counts and nothing else."""

from __future__ import annotations

from typing import Any

import pytest

from sugra_api_mcp import observability
from sugra_api_mcp.catalog import size_cut
from sugra_api_mcp.tools import gateway
from sugra_api_mcp.tools.typed import call_typed_tool
from tests.size_cut_bodies import bars, client_serving, events, notice

ORIGINAL = "mcp.result.original_count"
KEPT = "mcp.result.kept_count"


class _Span:
    def __init__(self, name: str) -> None:
        self.name = name
        self.attributes: dict[str, Any] = {}
        self.ended = False

    def set_attribute(self, key: str, value: Any) -> None:
        if not self.ended:
            self.attributes[key] = value

    def set_status(self, status: Any) -> None:
        pass

    def end(self) -> None:
        self.ended = True


class _Tracer:
    def __init__(self) -> None:
        self.spans: list[_Span] = []

    def start_span(self, name: str, start_time: int | None = None) -> _Span:
        self.spans.append(_Span(name))
        return self.spans[-1]


@pytest.fixture
def tracer(monkeypatch) -> _Tracer:
    made = _Tracer()
    monkeypatch.setattr(observability, "_TRACER", made)
    return made


async def _with_body(monkeypatch, body: Any, run) -> dict[str, Any]:
    client = client_serving(body)
    monkeypatch.setattr(gateway, "get_client", lambda: client)
    try:
        return await run()
    finally:
        await client.aclose()


def _bars_body(count: int) -> dict[str, Any]:
    return {"data": {"root": "6E", "data": bars(count)}, "meta": {}}


def _cut_spans(tracer: _Tracer) -> list[_Span]:
    return [span for span in tracer.spans if ORIGINAL in span.attributes or KEPT in span.attributes]


async def test_a_cut_call_carries_its_operation_and_both_counts(monkeypatch, tracer) -> None:
    result = await _with_body(
        monkeypatch, events(100, 3),
        lambda: gateway.call_endpoint(operation_id="predictions_events", params={"tag": "SECRETTAG"}),
    )

    span, = _cut_spans(tracer)
    cut = notice(result)
    assert span.attributes["mcp.operation_id"] == "predictions_events"
    assert span.attributes["mcp.success"] is True
    assert (span.attributes[ORIGINAL], span.attributes[KEPT]) == (100, cut["kept_count"])
    assert 0 < cut["kept_count"] < 100
    # Nothing else of the notice, no parameter value and no payload.
    for value in span.attributes.values():
        assert "SECRETTAG" not in str(value) and "Showing the" not in str(value)
        assert value != cut["path"]


async def test_a_cut_typed_call_carries_the_counts_too(monkeypatch, tracer) -> None:
    result = await _with_body(
        monkeypatch, _bars_body(2000),
        lambda: call_typed_tool("get_futures_price_history", {"root": "6E"}),
    )

    span, = _cut_spans(tracer)
    assert span.attributes["mcp.operation_id"] == "futures_root_historical"
    assert span.attributes[ORIGINAL] == 2000
    assert span.attributes[KEPT] == len(result["data"]["data"]["rows"]) < 2000


async def test_a_cut_fetch_data_call_carries_them_with_its_operation(monkeypatch, tracer) -> None:
    result = await _with_body(
        monkeypatch, events(100, 3),
        lambda: gateway.fetch_data(query="prediction market events"),
    )

    named = [span for span in _cut_spans(tracer) if "mcp.operation_id" in span.attributes]
    assert [span.attributes["mcp.operation_id"] for span in named] == [
        result["meta"]["fetch_data"]["operation_id"]
    ]
    assert named[0].attributes[ORIGINAL] == 100


@pytest.mark.parametrize("count", [20, 251])
async def test_a_result_that_kept_every_record_has_no_counts(monkeypatch, tracer, count) -> None:
    """As it came, and as the compact rows a year of bars becomes."""
    result = await _with_body(
        monkeypatch, _bars_body(count),
        lambda: gateway.call_endpoint(operation_id="futures_root_historical", params={"root": "6E"}),
    )

    assert "error" not in result and tracer.spans
    assert _cut_spans(tracer) == []


def test_the_reason_read_is_the_one_the_cut_writes() -> None:
    assert observability._CUT_REASON == size_cut.CUT_REASON


@pytest.mark.parametrize(
    "written",
    [
        None,
        "cut",
        {"original_count": 10, "kept_count": 3},
        {"reason": "another_reason", "original_count": 10, "kept_count": 3},
        {"reason": size_cut.CUT_REASON, "original_count": "10", "kept_count": 3},
        {"reason": size_cut.CUT_REASON, "original_count": 10, "kept_count": True},
        {"reason": size_cut.CUT_REASON, "original_count": 10},
        {"reason": size_cut.CUT_REASON, "original_count": 3, "kept_count": 10},
        {"reason": size_cut.CUT_REASON, "original_count": 3, "kept_count": -1},
    ],
)
def test_a_notice_that_is_not_the_cuts_own_is_not_counted(written) -> None:
    assert observability._cut_counts({"data": [], "meta": {"truncated": written}}) == {}


@pytest.mark.parametrize("result", [None, [], "text", {}, {"meta": None}, {"meta": []}])
def test_a_result_without_a_notice_has_no_counts(result) -> None:
    assert observability._cut_counts(result) == {}
