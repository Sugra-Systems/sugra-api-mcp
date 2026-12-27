"""Listed instruments a trader names lead search to the symbol and its route.

A trader asked for the Si and Cr futures against the rouble and for USD/CNH
spot and futures. Search found the currency conversion, the US futures
routes, an ETF quote and weather zones, so the agent concluded the data was
not there, while SiH7.ME, CRH7.ME, CNH=X and CNH=F each answered: the
futures on the quote operations, the pair and the currency future on the
chart and the batch quotes (live check, 2026-12-25). Search now ranks those
operations first and lists the symbols on their hits; fetch_data hands the
symbols over when it asks for one; the quote operations' 400 for a pair or
a currency future names the route that serves it. Offline: the bundled
catalog, no HTTP.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from sugra_api_mcp.catalog.instruments import detect_instruments, front_contracts
from sugra_api_mcp.catalog.loader import load_catalog
from sugra_api_mcp.catalog.search import search_catalog
from sugra_api_mcp.tools import gateway

CHRISTMAS = date(2026, 12, 25)


def _symbols(query: str, today: date = CHRISTMAS) -> list[str]:
    return [instrument.symbol for instrument in detect_instruments(query, today)]


def _top(query: str, today: date = CHRISTMAS, limit: int = 4) -> list[dict[str, Any]]:
    return search_catalog(load_catalog(), query, limit=limit, today=today)


# ---- The nearest contract ----


@pytest.mark.parametrize("today,front,following", [
    # The December contract expired on its third Thursday, 2026-12-17.
    (CHRISTMAS, (2027, 3), (2027, 6)),
    (date(2026, 12, 17), (2026, 12), (2027, 3)),
    (date(2026, 12, 18), (2027, 3), (2027, 6)),
    (date(2026, 1, 5), (2026, 3), (2026, 6)),
    # March 2026: the first is a Sunday, the third Thursday the 19th.
    (date(2026, 3, 19), (2026, 3), (2026, 6)),
    (date(2026, 3, 20), (2026, 6), (2026, 9)),
])
def test_a_quarterly_root_trades_to_the_third_thursday(today: date, front: tuple,
                                                       following: tuple) -> None:
    assert front_contracts("Si", today) == (front, following)


def test_brent_lists_the_next_calendar_month() -> None:
    # On 2026-12-25 BRZ6 answered 404 and BRF7, BRG7 answered 200.
    assert front_contracts("BR", CHRISTMAS) == ((2027, 1), (2027, 2))
    assert _symbols("FORTS BR brent") == ["BRF7.ME"]


# ---- What the query names ----


@pytest.mark.parametrize("query,expected", [
    ("MOEX futures Si USD/RUB", ["SiH7.ME"]),
    ("Si/Cr spread", ["SiH7.ME", "CRH7.ME"]),
    ("Si vs the rouble", ["SiH7.ME"]),
    ("FORTS Eu CR RI MX", ["EuH7.ME", "CRH7.ME", "RIH7.ME", "MXH7.ME"]),
    ("SiM7 hourly", ["SiM7.ME"]),
    ("CRM7.ME and SiH7.ME", ["CRM7.ME", "SiH7.ME"]),
    ("USDRUBF price", ["USDRUBF.ME"]),
    ("CNYRUBF and EURRUBF", ["CNYRUBF.ME", "EURRUBF.ME"]),
    ("IMOEX history", ["IMOEX.ME"]),
    ("SBER share price on the Russian exchange", ["SBER.ME"]),
    ("OFZ yield FORTS", ["SU26238RMFS4.ME"]),
    ("CNYRUB_TOM.ME", ["CNYRUB_TOM.ME"]),
    ("USDCNH offshore yuan spot", ["CNH=X"]),
    ("offshore yuan", ["CNH=X"]),
    ("usd/cnh hourly chart", ["CNH=X"]),
    ("EURUSD", ["EURUSD=X"]),
    ("eurusd spot price", ["EURUSD=X"]),
    # A pair of the US dollar against another currency is that currency's code.
    ("USDJPY and usdrub", ["JPY=X", "RUB=X"]),
    ("EURRUB and GBPUSD", ["EURRUB=X", "GBPUSD=X"]),
    # The offshore yuan is quoted per US dollar whichever way it is written.
    ("CNH/USD spot", ["CNH=X"]),
    ("cnhusd", ["CNH=X"]),
    # A root or a .ME symbol beside a word in capitals: no share.
    ("FORTS Si EURO futures price", ["SiH7.ME"]),
    ("SiH7.ME vs NVDA", ["SiH7.ME"]),
    ("Russian stocks SBER GAZP", ["SBER.ME", "GAZP.ME"]),
    ("CME USD/CNH futures", ["CNH=F"]),
    ("USDCNH futures", ["CNH=F"]),
    ("EUR/USD futures CME", ["6E=F"]),
    ("USDCNH futures vs spot", ["CNH=X", "CNH=F"]),
    ("Si/Cr spread vs USDCNH with CME vs spot USDCNH",
     ["SiH7.ME", "CRH7.ME", "CNH=X", "CNH=F"]),
])
def test_the_instruments_a_query_names(query: str, expected: list[str]) -> None:
    assert _symbols(query) == expected


@pytest.mark.parametrize("query", [
    # Without the exchange's words a root is something else: SI the silver
    # future, Eu or EU the European Union, BR Brazil, MX Mexico.
    "Si futures",
    "silver futures SI",
    "SI",
    "EU GDP",
    "Russian exchange EU sanctions",
    "Brazil BR GDP",
    "MX inflation",
    "RI unemployment",
    "Cr",
    # A pair the forex operations serve stays theirs.
    "EUR USD exchange rate",
    "EUR/USD rate",
    "USD to EUR",
    # Words of four or five capitals are no share code off the exchange.
    "AAPL price",
    "NVDA earnings",
    # A pair in a mixed case is a word.
    "UsdCnh",
    "Eurusd",
])
def test_names_that_are_no_listed_instrument(query: str) -> None:
    assert _symbols(query) == []


def test_a_contract_names_its_month_and_the_next() -> None:
    [si] = detect_instruments("FORTS Si", CHRISTMAS)
    assert si.entry() == {
        "symbol": "SiH7.ME",
        "instrument": "USD/RUB futures (Si), March 2027 contract",
        "next": "SiM7.ME",
    }


def test_a_query_for_a_series_takes_the_history_first() -> None:
    [now] = detect_instruments("FORTS Si price", CHRISTMAS)
    [past] = detect_instruments("FORTS Si hourly", CHRISTMAS)
    assert now.operations == ("quotes_symbol_price", "quotes_symbol_historical")
    assert past.operations == ("quotes_symbol_historical", "quotes_symbol_price")


def test_a_pair_takes_the_chart_then_the_batch_quotes() -> None:
    [pair] = detect_instruments("USDCNH", CHRISTMAS)
    assert pair.operations == ("market_chart_symbol", "market_batch_quotes")


def test_a_pair_is_labelled_the_way_its_symbol_quotes_it() -> None:
    [reversed_pair] = detect_instruments("CNH/USD spot", CHRISTMAS)
    assert reversed_pair.entry() == {"symbol": "CNH=X", "instrument": "USD/CNH spot rate"}
    [future] = detect_instruments("EUR/USD futures CME", CHRISTMAS)
    assert future.entry() == {"symbol": "6E=F", "instrument": "EUR/USD futures, front month"}


def test_no_served_text_names_an_exchange_or_a_supplier() -> None:
    query = "MOEX Si Eu CR RI MX BR USDRUBF IMOEX OFZ SBER CME USDCNH EUR/USD futures spot"
    texts = [instrument.instrument for instrument in detect_instruments(query, CHRISTMAS)]
    assert texts
    for text in texts:
        for word in ("MOEX", "Moscow", "CME"):
            assert word.lower() not in text.lower(), text


# ---- Search ----


@pytest.mark.parametrize("query,operation,symbol", [
    ("MOEX futures Si USD/RUB", "quotes_symbol_price", "SiH7.ME"),
    ("USDCNH offshore yuan spot", "market_chart_symbol", "CNH=X"),
    ("CME USD/CNH futures", "market_chart_symbol", "CNH=F"),
])
def test_the_three_queries_rank_the_route_first_with_its_symbol(
    query: str, operation: str, symbol: str,
) -> None:
    top = _top(query)[0]
    assert top["operation_id"] == operation
    assert top["instruments"][0]["symbol"] == symbol
    assert "first:instrument" in top["why"]


def test_the_traders_query_ranks_every_leg() -> None:
    hits = _top("Si/Cr spread vs USDCNH with CME vs spot USDCNH as benchmark")
    assert [hit["operation_id"] for hit in hits] == [
        "quotes_symbol_price", "quotes_symbol_historical",
        "market_chart_symbol", "market_batch_quotes",
    ]
    assert [entry["symbol"] for entry in hits[0]["instruments"]] == ["SiH7.ME", "CRH7.ME"]
    assert [entry["symbol"] for entry in hits[2]["instruments"]] == ["CNH=X", "CNH=F"]


# ---- A basis question that names a root ----


@pytest.mark.parametrize("query,root", [
    ("Si USDCNH basis Moscow", "Si"),
    ("Si basis Moscow", "Si"),
    ("CR basis Moscow", "CR"),
    ("Eu basis Moscow", "Eu"),
    ("cr basis Russia", "CR"),
    # The root in any letter case is the canonical root.
    ("EU basis Moscow", "Eu"),
    ("SI basis Moscow", "Si"),
    ("eu basis Russia", "Eu"),
    # A contract the query writes out names its root.
    ("SiH7 basis Moscow", "Si"),
    ("SiH7.ME basis Moscow", "Si"),
    ("CRM7 basis Moscow", "CR"),
    ("EuH7.ME basis", "Eu"),
])
def test_a_basis_question_ranks_the_basis_route_first_with_its_root(query: str, root: str) -> None:
    top = _top(query, limit=3)[0]
    assert top["operation_id"] == "futures_root_me_basis"
    assert top["instruments"][0]["symbol"] == root
    assert "first:instrument" in top["why"]
    assert f"pass {root} as root" in top["instruments"][0]["instrument"]


def test_the_basis_route_leads_the_pair_a_basis_question_names() -> None:
    hits = _top("Si USDCNH basis Moscow", limit=3)
    assert [hit["operation_id"] for hit in hits] == [
        "futures_root_me_basis", "market_chart_symbol", "market_batch_quotes",
    ]
    assert hits[1]["instruments"] == [{"symbol": "CNH=X", "instrument": "USD/CNH spot rate"}]


def test_a_basis_question_beside_the_exchange_lists_the_basis_before_the_quote() -> None:
    hits = _top("MOEX Si basis", limit=3)
    assert [hit["operation_id"] for hit in hits] == [
        "futures_root_me_basis", "quotes_symbol_price", "quotes_symbol_historical",
    ]
    assert hits[1]["instruments"][0]["symbol"] == "SiH7.ME"


@pytest.mark.parametrize("query,expected", [
    ("Si basis Moscow", ["Si"]),
    ("Si Eu basis Moscow", ["Si", "Eu", "SiH7.ME", "EuH7.ME"]),
    ("MOEX Si basis", ["Si", "SiH7.ME"]),
    # The basis route serves Si, Eu and CR only.
    ("RI basis MOEX", ["RIH7.ME"]),
    # No basis asked, or none placed in Russia, or a unit of a rate: no root.
    ("Si Moscow", []),
    ("Si basis", []),
    ("EU basis Moscow", ["Eu"]),
    ("SI basis Moscow", ["Si"]),
    ("SiH7 basis Moscow", ["Si", "SiH7.ME"]),
    ("SiH7.ME basis Moscow", ["Si", "SiH7.ME"]),
    ("MOEX basis RIH7", ["RIH7.ME"]),
    ("SiH7 Moscow", ["SiH7.ME"]),
    ("Si basis points Moscow", []),
    ("silver futures SI basis", []),
    # Another exchange is not Moscow: SI there is silver, not the Si root.
    ("SI basis CME", []),
    ("Eu basis on CME", []),
])
def test_the_basis_root_a_query_names(query: str, expected: list[str]) -> None:
    assert _symbols(query) == expected


@pytest.mark.parametrize("query,words", [
    ("Si basis Moscow", "Si"),
    ("SI basis Moscow", "SI"),
    # A written contract names the basis route by the whole contract.
    ("SiH7 basis Moscow", "SiH7"),
    ("SiH7.ME basis Moscow", "SiH7.ME"),
    ("CRM7 basis Moscow", "CRM7"),
])
def test_the_basis_instrument_carries_the_words_that_named_it(query: str, words: str) -> None:
    basis = [instrument for instrument in detect_instruments(query, CHRISTMAS) if instrument.basis]
    assert [instrument.name for instrument in basis] == [words]
    assert f"name:{words}" in _top(query, limit=1)[0]["why"]


def test_a_basis_question_with_a_contract_keeps_the_quote_after_the_basis() -> None:
    hits = _top("SiH7 basis Moscow", limit=3)
    assert [hit["operation_id"] for hit in hits] == [
        "futures_root_me_basis", "quotes_symbol_price", "quotes_symbol_historical",
    ]
    assert [entry["symbol"] for entry in hits[1]["instruments"]] == ["SiH7.ME"]


def test_the_basis_instrument_leads_whatever_its_position() -> None:
    # The basis route is marked, not found by its operations: it leads even
    # when the contract is written first.
    found = detect_instruments("SiH7 Eu basis Moscow", CHRISTMAS)
    assert [instrument.symbol for instrument in found][:2] == ["Si", "Eu"]
    assert [instrument.basis for instrument in found] == [True, True, False]


def test_the_futures_roots_are_kept_in_one_place() -> None:
    from sugra_api_mcp.catalog import instruments

    assert {"Si", "Eu", "Cr"} == instruments._TRADER_CASE_ROOTS
    assert {root.upper() for root in instruments._TRADER_CASE_ROOTS} == {
        root.upper() for root in instruments._BASIS_ROOTS}
    assert all(root in instruments._ROOTS for root in instruments._BASIS_ROOTS)


def test_a_basis_hint_names_no_exchange_or_supplier() -> None:
    [entry] = [instrument.instrument for instrument in detect_instruments("Si basis Moscow", CHRISTMAS)]
    for word in ("MOEX", "Moscow", "CME"):
        assert word.lower() not in entry.lower(), entry


def test_search_without_an_instrument_lists_none() -> None:
    for hit in _top("EUR USD exchange rate", limit=10) + _top("silver futures SI", limit=10):
        assert "instruments" not in hit


def test_a_toolset_filter_leaves_out_an_operation_beyond_it() -> None:
    hits = search_catalog(load_catalog(), "USDCNH", limit=10, toolset="forex", today=CHRISTMAS)
    assert all(hit["toolset"] == "forex" for hit in hits)
    assert all("instruments" not in hit for hit in hits)


# ---- fetch_data and call_endpoint ----


class _FailingQuoteClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    async def get(self, path: str, params: dict[str, Any] | None = None,
                  **_kwargs: Any) -> dict[str, Any]:
        return dict(self.payload)

    async def request(self, method: str, path: str, **_kwargs: Any) -> dict[str, Any]:
        return dict(self.payload)


_REFUSAL = {"error": "Invalid symbol format", "status_code": 400,
            "url": "https://sugra.ai/api/v2/quotes/CNH=X/price", "elapsed_ms": 40}


async def test_fetch_data_hands_over_the_symbols_it_asks_for(monkeypatch) -> None:
    monkeypatch.setattr(gateway, "get_client", lambda: _FailingQuoteClient({"data": {}}))
    result = await gateway.fetch_data("FORTS futures Si USD/RUB")
    assert result["needs_params"] == ["symbol"]
    assert result["selected_endpoint"]["operation_id"] == "quotes_symbol_price"
    [si] = result["query_instruments"]
    assert si["symbol"].startswith("Si") and si["symbol"].endswith(".ME")
    assert "query_instruments" in result["hint"]


async def test_fetch_data_with_no_instrument_hands_over_none(monkeypatch) -> None:
    monkeypatch.setattr(gateway, "get_client", lambda: _FailingQuoteClient({"data": {}}))
    result = await gateway.fetch_data("AAPL historical price")
    assert "query_instruments" not in result


@pytest.mark.parametrize("operation", ["quotes_symbol_price", "quotes_symbol_historical"])
@pytest.mark.parametrize("symbol", ["CNH=X", "cnh=f"])
async def test_a_quote_refusal_of_a_pair_names_the_chart(monkeypatch, operation: str,
                                                         symbol: str) -> None:
    monkeypatch.setattr(gateway, "get_client", lambda: _FailingQuoteClient(_REFUSAL))
    result = await gateway.call_endpoint(operation, params={"symbol": symbol})
    assert result == {**_REFUSAL, "retry_hint": gateway._PAIR_SYMBOL_HINT}
    assert "market_chart_symbol" in result["retry_hint"]


@pytest.mark.parametrize("operation,symbol,payload", [
    # Another symbol, another operation, another status: left as sent.
    ("quotes_symbol_price", "SiZ6.ME", _REFUSAL),
    ("quotes_symbol_info", "CNH=X", _REFUSAL),
    ("quotes_symbol_price", "CNH=X", {**_REFUSAL, "status_code": 404}),
    # The API's own hint wins.
    ("quotes_symbol_price", "CNH=X", {**_REFUSAL, "retry_hint": "API text"}),
])
async def test_other_refusals_are_left_as_sent(monkeypatch, operation: str, symbol: str,
                                               payload: dict[str, Any]) -> None:
    monkeypatch.setattr(gateway, "get_client", lambda: _FailingQuoteClient(payload))
    result = await gateway.call_endpoint(operation, params={"symbol": symbol})
    assert result == payload
