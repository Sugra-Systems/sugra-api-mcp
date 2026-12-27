"""A year of daily bars fits one answer, and the model can read it.

A response of price bars that does not fit as it came is answered with the
column names once and a row of values per bar. The bars here are synthetic
and shaped like the API's: prices stored in single precision and written with
double-precision digits (645.5499877929688 for 645.55).
"""

from __future__ import annotations

import copy
import json
import math
import random
import shutil
import struct
import subprocess
from datetime import date, timedelta
from typing import Any

import pytest

from sugra_api_mcp.catalog import bar_rows
from sugra_api_mcp.catalog.bar_rows import ROW_FORMAT, plain_number
from sugra_api_mcp.catalog.size_cut import cut_to_fit
from sugra_api_mcp.client import MAX_RESPONSE_CHARS
from tests.size_cut_bodies import bars, call, chars, client_serving, notice, records_of

YEAR = 251


def single(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _trading_days(count: int) -> list[str]:
    day, days = date(2025, 1, 2), []
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day.isoformat())
        day += timedelta(days=1)
    return days


def _year(base: float, step: float, digits: int, volume: int, count: int = YEAR) -> list[dict[str, Any]]:
    """Bars around base, each price rounded to digits and stored single."""
    out = []
    for i, day in enumerate(_trading_days(count)):
        middle = base + step * (i % 37)
        out.append({
            "date": day,
            "open": single(round(middle, digits)),
            "high": single(round(middle + 3 * step, digits)),
            "low": single(round(middle - 3 * step, digits)),
            "close": single(round(middle + step, digits)),
            "volume": volume + 997 * i,
        })
    return out


def _futures(root: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "data": {
            "root": root, "contract": "continuous", "expiration": None, "interval": "1d",
            "currency": "USD", "exchange": "CME", "timezone": "America/New_York", "data": records,
        },
        "meta": {"source": "sugra_finance"},
    }


def _quotes(symbol: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "data": {"symbol": symbol, "interval": "1d", "currency": "USD", "exchange": "PCX",
                 "timezone": "America/New_York", "data": records},
        "meta": {"source": "sugra_finance"},
    }


def _with_adjusted(records: list[dict[str, Any]], factor: float = 1.0) -> list[dict[str, Any]]:
    return [
        {**record, "adj_close": record["close"] if factor == 1.0 else single(record["close"] * factor)}
        for record in records
    ]


_YEARS = {
    "euro_fx_future": ("futures_root_historical", {"root": "6E"},
                       _futures("6E", _year(1.0713, 0.00035, 5, 76_639))),
    "yen_future": ("futures_root_historical", {"root": "6J"},
                   _futures("6J", _year(0.0062205, 0.0000015, 7, 59_722))),
    "gold_future": ("futures_root_historical", {"root": "GC"},
                    _futures("GC", _year(3641.6, 12.3, 1, 161_849))),
    "fund_quote": ("quotes_symbol_historical", {"symbol": "GBTC"},
                   _quotes("GBTC", _with_adjusted(_year(68.535, 0.115, 3, 4_199_700)))),
    "dividend_stock": ("quotes_symbol_historical", {"symbol": "BLK"},
                       _quotes("BLK", _with_adjusted(_year(938.72, 1.37, 2, 230_300), 0.9789))),
}


@pytest.mark.parametrize("name", _YEARS)
async def test_a_year_of_daily_bars_fits_whole(monkeypatch, name) -> None:
    operation_id, params, body = _YEARS[name]
    sent = body["data"]["data"]
    assert len(sent) == YEAR and chars(body) > MAX_RESPONSE_CHARS

    result = await call(monkeypatch, operation_id, body, params)

    assert chars(result) <= MAX_RESPONSE_CHARS
    assert "truncated" not in result["meta"]
    kept = records_of(result["data"]["data"])
    assert [record["date"] for record in kept] == [record["date"] for record in sent]
    for record, original in zip(kept, sent, strict=True):
        assert record["volume"] == original["volume"]
        for key in ("open", "high", "low", "close"):
            # Not merely near: the very number the source stored.
            assert single(record[key]) == original[key]


async def test_the_table_says_how_to_read_it(monkeypatch) -> None:
    operation_id, params, body = _YEARS["gold_future"]

    result = await call(monkeypatch, operation_id, body, params)

    table = result["data"]["data"]
    assert list(table) == ["row_format", "columns", "rows"]
    assert table["row_format"] == ROW_FORMAT
    assert table["columns"] == ["date", "open", "high", "low", "close", "volume"]
    assert table["rows"][0] == ["2025-01-02", 3641.6, 3678.5, 3604.7, 3653.9, 161_849]
    # Everything around the bars stays where it was.
    assert result["data"]["root"] == "GC" and result["data"]["currency"] == "USD"


async def test_an_adjusted_close_equal_to_close_is_left_out_and_said(monkeypatch) -> None:
    operation_id, params, body = _YEARS["fund_quote"]
    result = await call(monkeypatch, operation_id, body, params)
    table = result["data"]["data"]
    assert "adj_close" not in table["columns"]
    assert table["row_format"] == (
        ROW_FORMAT + " adj_close equals close in every row, so it is left out."
    )

    operation_id, params, body = _YEARS["dividend_stock"]
    result = await call(monkeypatch, operation_id, body, params)
    table = result["data"]["data"]
    assert table["columns"][-1] == "adj_close" and table["row_format"] == ROW_FORMAT
    first = body["data"]["data"][0]
    assert single(records_of(table)[0]["adj_close"]) == first["adj_close"] != first["close"]


async def test_one_differing_adjusted_close_keeps_the_column(monkeypatch) -> None:
    records = _with_adjusted(_year(68.535, 0.115, 3, 4_199_700))
    records[100]["adj_close"] = 60.5
    result = await call(
        monkeypatch, "quotes_symbol_historical", _quotes("GBTC", records), {"symbol": "GBTC"}
    )
    assert records_of(result["data"]["data"])[100]["adj_close"] == 60.5


async def test_bars_that_fit_are_answered_as_they_came(monkeypatch) -> None:
    body = _futures("6E", _year(1.0713, 0.00035, 5, 76_639, count=60))
    assert chars(body) < MAX_RESPONSE_CHARS

    result = await call(monkeypatch, "futures_root_historical", copy.deepcopy(body), {"root": "6E"})

    assert result["data"] == body["data"]
    # As text too: 1.0713000297546387 keeps its digits there.
    assert chars(result["data"]) == chars(body["data"])


async def test_bars_past_the_cap_even_as_rows_keep_the_newest(monkeypatch) -> None:
    body = _futures("6E", _year(1.0713, 0.00035, 5, 76_639, count=1000))

    result = await call(monkeypatch, "futures_root_historical", body, {"root": "6E"})

    assert chars(result) <= MAX_RESPONSE_CHARS
    cut, table = notice(result), result["data"]["data"]
    assert cut["path"] == "data.data.rows"
    assert cut["original_count"] == 1000 and cut["kept_count"] == len(table["rows"]) > YEAR
    assert table["rows"][-1][0] == body["data"]["data"][-1]["date"]
    assert (
        f"Showing the newest {len(table['rows']):,} of 1,000 records at data.data.rows "
        f"({table['rows'][0][0]} to {table['rows'][-1][0]})."
    ) in cut["retry_hint"]


async def test_the_limit_the_notice_names_fits_whole(monkeypatch) -> None:
    from sugra_api_mcp.tools import gateway

    client = client_serving(_futures("6E", _year(1.0713, 0.00035, 5, 76_639, count=1000)))
    monkeypatch.setattr(gateway, "get_client", lambda: client)
    try:
        cut = await gateway.call_endpoint("futures_root_historical", params={"root": "6E"})
        kept = notice(cut)["kept_count"]
        again = await gateway.call_endpoint(
            "futures_root_historical", params={"root": "6E"}, limit=kept
        )
    finally:
        await client.aclose()

    assert "truncated" not in again["meta"]
    assert again["data"]["data"] == cut["data"]["data"]


async def test_a_bar_list_beside_a_cut_list_is_compact_and_whole(monkeypatch) -> None:
    notes = [{"id": i, "text": "n" * 400} for i in range(200)]
    body = {"data": {"candles": _year(3641.6, 12.3, 1, 161_849, count=60), "notes": notes}}

    result = await call(monkeypatch, "market_chart_symbol", body, {"symbol": "AAPL"})

    assert chars(result) <= MAX_RESPONSE_CHARS
    assert notice(result)["path"] == "data.notes"
    assert len(result["data"]["candles"]["rows"]) == 60
    assert result["data"]["notes"] == notes[: notice(result)["kept_count"]]


async def test_a_typed_tool_answers_the_same_rows(monkeypatch) -> None:
    from sugra_api_mcp.tools import gateway
    from sugra_api_mcp.tools.typed import call_typed_tool

    client = client_serving(_YEARS["euro_fx_future"][2])
    monkeypatch.setattr(gateway, "get_client", lambda: client)
    try:
        result = await call_typed_tool("get_futures_price_history", {"root": "6E"})
    finally:
        await client.aclose()

    assert result["data"]["data"]["row_format"] == ROW_FORMAT
    assert len(result["data"]["data"]["rows"]) == YEAR


async def test_a_session_validates_the_rows_against_the_declared_output(monkeypatch) -> None:
    """The client checks structuredContent against the tool's output schema."""
    from mcp.shared.memory import create_connected_server_and_client_session

    import sugra_api_mcp.tools  # noqa: F401
    from sugra_api_mcp.server import mcp
    from sugra_api_mcp.tools import gateway

    operation_id, params, body = _YEARS["gold_future"]
    client = client_serving(body)
    monkeypatch.setattr(gateway, "get_client", lambda: client)
    try:
        async with create_connected_server_and_client_session(mcp) as session:
            listed = {tool.name: tool for tool in (await session.list_tools()).tools}
            assert listed["call_endpoint"].outputSchema is not None
            result = await session.call_tool(
                "call_endpoint", {"operation_id": operation_id, "params": params}
            )
    finally:
        await client.aclose()
    assert not result.isError
    assert len(result.structuredContent["data"]["data"]["rows"]) == YEAR


@pytest.mark.skipif(shutil.which("node") is None, reason="runs the widget's own script")
async def test_the_price_chart_draws_the_close_of_rows_and_of_records(monkeypatch) -> None:
    """The opt-in chart reads call_endpoint's answer: a row starts with the
    date and the open, and it must not draw that pair."""
    from sugra_api_mcp.tools.widgets import PRICE_CHART_TEMPLATE

    operation_id, params, body = _YEARS["gold_future"]
    rows = await call(monkeypatch, operation_id, body, params)
    start = PRICE_CHART_TEMPLATE.index("  var TIME_KEYS")
    script = PRICE_CHART_TEMPLATE[start:PRICE_CHART_TEMPLATE.index("  /* --- rendering", start)]
    script += (
        "const payloads = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "console.log(JSON.stringify(payloads.map(function (p) { return findSeries(p, 0); })));"
    )
    done = subprocess.run(
        ["node", "-e", script], input=json.dumps([rows, body]), capture_output=True,
        text=True, timeout=60, check=True,
    )

    from_rows, from_records = json.loads(done.stdout)
    assert len(from_rows) == len(from_records) == YEAR
    for drawn, sent, original in zip(from_rows, from_records, body["data"]["data"], strict=True):
        assert drawn["t"] == sent["t"] == original["date"]
        assert single(drawn["v"]) == sent["v"] == original["close"]


# ---- what is a list of bars ----

@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda r: r, True),
        # A settlement-only session has no traded prices.
        (lambda r: {**r, "open": None, "high": None, "low": None, "close": None, "settle": 22.9}, True),
        (lambda r: {key: value for key, value in r.items() if key != "low"}, False),
        (lambda r: {key: value for key, value in r.items() if key != "date"}, False),
        (lambda r: {**r, "close": "1.07"}, False),
        (lambda r: {**r, "close": True}, False),
        (lambda r: {**r, "contract": {"code": "6EH7"}}, False),
        (lambda r: [r["date"], r["open"]], False),
    ],
)
def test_only_flat_dated_price_records_are_bars(change, expected) -> None:
    records = [change(record) for record in bars(5)]
    assert (bar_rows.as_rows(records, lambda: None) is not None) is expected


def test_records_with_differing_keys_are_not_bars() -> None:
    records = bars(5)
    del records[3]["volume"]
    assert bar_rows.as_rows(records, lambda: None) is None
    records = bars(5)
    records[3] = dict(reversed(records[3].items()))
    assert bar_rows.as_rows(records, lambda: None) is None


def test_a_table_longer_than_its_list_is_not_used() -> None:
    body = {"data": {"candles": bars(1), "notes": [{"id": i, "t": "n" * 400} for i in range(200)]}}
    result = cut_to_fit(body, "test://one-bar", cap=MAX_RESPONSE_CHARS)
    assert result["data"]["candles"] == body["data"]["candles"]


# ---- numbers ----

@pytest.mark.parametrize(
    ("sent", "expected"),
    [
        # Stored in single precision: the price as it was quoted.
        (645.5499877929688, 645.55),
        (1.0819499492645264, 1.08195),
        (single(0.0062205), 0.0062205),
        (single(3.17e-06), 3.17e-06),
        (single(5.028), 5.028),
        # Arithmetic noise of a double.
        (1.1654499999999999, 1.16545),
        (0.30000000000000004, 0.3),
        (4.123000000000001e-09, 4.123e-09),
        # Short already: exact ticks, plain decimals and small quotes stay.
        (110.0078125, 110.0078125),
        (105.921875, 105.921875),
        (0.0000123456789, 0.0000123456789),
    ],
)
def test_a_price_loses_only_digits_its_source_never_had(sent, expected) -> None:
    assert plain_number(sent) == expected
    assert plain_number(-sent) == -expected


def test_a_whole_price_drops_only_its_point_zero() -> None:
    assert repr(plain_number(4568.0)) == "4568"


@pytest.mark.parametrize("value", [7, 0, -3, None, "1.10", True, math.inf, -math.inf, math.nan])
def test_what_is_not_a_finite_float_is_left_alone(value) -> None:
    assert plain_number(value) is value


def test_every_stored_single_reads_back_as_itself() -> None:
    rng = random.Random(2026)
    for _ in range(20_000):
        stored = single(rng.uniform(1, 10) * 10 ** rng.randint(-9, 9))
        plain = plain_number(stored)
        assert single(plain) == stored
        assert len(repr(plain)) <= len(repr(stored))


def test_no_double_moves_past_its_twelfth_digit() -> None:
    rng = random.Random(2027)
    for _ in range(20_000):
        value = rng.uniform(1, 10) * 10 ** rng.randint(-9, 9)
        assert abs(plain_number(value) - value) <= abs(value) * 5.1e-12


def test_every_pass_over_the_bars_reads_the_clock() -> None:
    reads = 0

    def tick() -> None:
        nonlocal reads
        reads += 1

    records = [{**record, "adj_close": record["close"]} for record in bars(400)]
    assert bar_rows.as_rows(records, tick) is not None
    # Reading the columns, comparing adj_close and writing the rows.
    assert reads >= 3 * 400
