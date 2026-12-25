"""Search relevance tests: pattern detection + top-1 contract.

Companion to the live ChatGPT MCP feedback loop. Baseline measurement
(2026-05-20 against the bundled 1293-endpoint catalog) before the
pattern-aware boosts: 16.7% top-1, 60% miss-rate. After: 56.7% top-1,
20% miss-rate. These tests pin the regressions that drove that gain so a
future search-algorithm change cannot silently regress equity / forex /
central-bank routing without explicit failures here.
"""

from __future__ import annotations

import itertools
import re

import pytest

from sugra_api_mcp.catalog.aliases import (
    CENTRAL_BANK_PLACES,
    CENTRAL_BANK_PREFIX_BOOSTS,
    ETF_TICKERS,
    OPERATION_COUNTRY_COVERAGE,
    SOURCE_ALSO_SERVES,
    country_statistic_words,
    detect_currency_pairs,
    detect_query_countries,
    detect_tickers,
    detect_us_macro_query,
    matching_central_bank_prefixes,
    query_names_a_period,
    query_period_words,
)
from sugra_api_mcp.catalog.loader import load_catalog
from sugra_api_mcp.catalog.search import _source_country, search_catalog

# ---- Pattern detection unit tests ----


@pytest.mark.parametrize(
    "query,expected",
    [
        ("AAPL price", ["AAPL"]),
        ("Apple stock price", []),  # 'Apple' lowercase 'a', not all-caps
        ("Compare MSFT and GOOG", ["MSFT", "GOOG"]),
        ("BRK.A holders", ["BRK.A"]),
        # Non-ticker uppercase words must be excluded.
        ("US CPI inflation", []),
        ("BTC market cap", []),
        ("USD JPY rate", []),
        ("FED interest rate", []),
        ("ETF flows", []),
        # Single-letter words and common business acronyms were previously
        # mis-classified as tickers; the detector requires >=2 chars and an
        # exclusion list.
        ("I need GDP data", []),       # "I" is one letter, regex now requires >=2
        ("A CPI endpoint", []),         # same
        ("CEO announcement", []),       # CEO in non-ticker list
        ("SEC filing", []),             # SEC in non-ticker list
        ("IRS form 1040", []),          # IRS in non-ticker list
        ("USDT price", []),             # major stablecoin, in non-ticker list
        # AI and IT are real NYSE tickers (C3.ai, Gartner). Without equity
        # context they stay generic English acronyms.
        ("AI revolution", []),          # no equity context -> not a ticker
        ("IT support team", []),        # no equity context -> not a ticker
        # WITH equity context, ambiguous tickers are re-admitted.
        ("AI stock price", ["AI"]),     # equity context "stock price" -> ticker
        ("IT price", ["IT"]),           # equity context "price" -> ticker
        ("AI dividend", ["AI"]),        # equity context "dividend" -> ticker
        ("AI market cap", ["AI"]),      # equity context "market cap" -> ticker
        # Networking acronyms (field test 2026-06-07: IXP parsed as a ticker
        # and routed a network query to top-20 quotes_symbol_*).
        ("IXP peering map", []),
        ("BGP hijack history", []),
        ("ASN lookup for Cogent", []),
        ("RIPE measurement results", []),
        ("CDN and VPN detection", []),
        ("TOR exit node list", []),
        # IP (International Paper) and NAT (Nordic American Tankers) are real
        # NYSE tickers AND core networking acronyms - equity-context gated.
        ("IP geolocation lookup", []),
        ("NAT traversal test", []),
        ("IP stock price", ["IP"]),
        ("NAT dividend history", ["NAT"]),
        # Equity vocabulary must match whole tokens, not
        # substrings - "Stockholm" satisfied "stock" and re-admitted IP as a
        # ticker; "stockpile" did the same for NAT.
        ("IP address geolocation Stockholm", []),
        ("NAT gateway stockpile audit", []),
        # Bare "exchange" was dropped from the equity vocabulary (collides
        # with internet exchange + exchange rate); the phrase survives.
        ("IP internet exchange map", []),
        ("IP stock exchange listing", ["IP"]),
    ],
)
def test_detect_tickers(query: str, expected: list[str]) -> None:
    assert detect_tickers(query) == expected


@pytest.mark.parametrize(
    "query,expected",
    [
        ("EUR USD exchange rate", [("EUR", "USD")]),
        ("EUR/USD", [("EUR", "USD")]),
        ("EURUSD", [("EUR", "USD")]),
        ("USD-JPY rate", [("USD", "JPY")]),
        # Two pairs in one query.
        ("EUR USD and GBP JPY", [("EUR", "USD"), ("GBP", "JPY")]),
        # Unknown currency code is rejected.
        ("FOO BAR exchange", []),
        # Same code twice is not a pair.
        ("USD USD spot", []),
        ("price of gold", []),
    ],
)
def test_detect_currency_pairs(query: str, expected: list[tuple[str, str]]) -> None:
    assert detect_currency_pairs(query) == expected


@pytest.mark.parametrize(
    "query,expected_prefixes",
    [
        ("FED interest rate", ["fed_"]),
        ("Federal Reserve policy rate", ["fed_"]),
        ("FOMC decision", ["fed_"]),
        ("ECB main rate", ["ecb_"]),
        ("European Central Bank deposit facility", ["ecb_"]),
        ("Bank of Japan policy rate", ["boj_"]),
        ("BOJ rate", ["boj_"]),
        ("BOE bank rate", ["boe_"]),
        ("RBA cash rate", ["rba_"]),
        # No central bank reference -> empty.
        ("Apple price", []),
        ("Crypto market data", []),
        # Substring matching previously gave false positives. All three
        # queries below must return empty now that we require word boundaries
        # (without it: "CNBC" matched cnb_, "Boca Raton" matched boc_,
        # "federal debt" matched fed_).
        ("CNBC news headlines", []),
        ("Boca Raton real estate", []),
        ("federal debt ceiling", []),  # "federal" alone isn't "fed"
        ("Greenland weather", []),     # contains "RBA" inside "greenlanRBA"? No - sanity
    ],
)
def test_matching_central_bank_prefixes(query: str, expected_prefixes: list[str]) -> None:
    assert matching_central_bank_prefixes(query) == expected_prefixes


# ---- Search relevance contract (against the bundled production catalog) ----


@pytest.fixture(scope="module")
def catalog():
    return load_catalog()


# ---- The answer property ----
#
# A resync adds operations that may rightly rank beside an answer, so a test
# on the bundled catalog pins a property, not a place: the answer is among the
# first ANSWER_TOP rows and no operation of another country ranks above it.
# The anchors (see EXACT_TOP_1_CASES) keep an exact first place. A question
# with several answers holds each to it (answer_rows). A catalog built inside
# a test keeps exact rankings; one copied from the bundled one pins the property.
ANSWER_TOP = 3

def _one_country(endpoint) -> str | None:
    """The one country an operation answers for, if it is one country's: a
    national source by its prefix; an untagged one (a resync just bundled
    it) by a summary that names exactly one country, whatever parameters it
    takes. An any-country operation whose summary names one country then
    fails the tests that meet it and is tagged, never passes them."""
    country = _source_country(endpoint)
    if country is not None:
        return country
    named = detect_query_countries(_NAMES_OF_NO_PLACE.sub(" ", endpoint.summary))
    return next(iter(named)) if len(named) == 1 else None


# Names that read as a country and name no place.
_NAMES_OF_NO_PLACE = re.compile(r"\bFama[- ]French\b", re.IGNORECASE)


def _another_country(endpoint, places: set[str]) -> str | None:
    """The country, or fixed set of places, an operation answers for when the
    places the question names hold none of it; None when it answers there."""
    country = _one_country(endpoint)
    if country is not None:
        if country in places or any(
            endpoint.operation_id.startswith(prefix) and not served.isdisjoint(places)
            for prefix, served in SOURCE_ALSO_SERVES.items()
        ):
            return None
        return country
    coverage = OPERATION_COUNTRY_COVERAGE.get(endpoint.operation_id)
    if coverage is not None and places and coverage.isdisjoint(places):
        return "+".join(sorted(coverage)[:3]) + "..."
    return None


def _accepts(expected):
    """A judge of result rows: an operation id, a prefix ending in "_", a
    tuple or set of either, or a callable that takes the row."""
    if callable(expected):
        return expected
    options = (expected,) if isinstance(expected, str) else tuple(expected)
    return lambda row: any(
        row["operation_id"] == o or (o.endswith("_") and row["operation_id"].startswith(o))
        for o in options
    )


def of_any_country(catalog, judge):
    """A judge of the answer to a statistic every country reports, asked for
    no country, held to an operation no one country's: a national source
    never stands in for that answer. The judges of such statistics go through
    here, with one named exemption: the commodity-word judges (oil, crude,
    coffee, cocoa, sugar, wheat, gasoline). A commodity is no country's
    statistic, yet FRED's world cocoa and gasoline series, which carry a US
    prefix, answer those words, so holding them here would refuse the answer."""
    return lambda row: _one_country(catalog.get(row["operation_id"])) is None and judge(row)


def takes_any_country(catalog):
    """A judge of an operation that answers for any country: it takes the
    country and is no one country's."""
    return of_any_country(catalog, lambda row: any(
        parameter.name.lower() == "country"
        for parameter in catalog.get(row["operation_id"]).parameters))


def macro_key(key: str):
    """A judge of the country macro operation answering with a curated key."""
    return lambda row: (row["operation_id"] == "macro_country_section"
                        and (row.get("macro_keys") or [{}])[0].get("key") == key)


def _named_places(query: str) -> set[str]:
    """The countries a question names: by a country's name, and by the name
    of its central bank ("Fed", "BoJ", "ECB" name the US, Japan, the euro area)."""
    banks = {CENTRAL_BANK_PLACES[p] for p in matching_central_bank_prefixes(query)
             if p in CENTRAL_BANK_PLACES}
    return set(detect_query_countries(query)) | banks


def answer_row(catalog, query: str, expected, *, rows: list[dict] | None = None,
               top: int = ANSWER_TOP, asked: frozenset[str] = frozenset()) -> dict:
    """The row of the expected answer to the query, asserted among the first
    `top` rows with no operation of another country above it.

    `rows` are the search's answer when the test already holds them (searched
    with at least `top` rows); otherwise the query is searched here. The
    places an answer may stand beside are the countries its question names
    and its own country when it is one country's. `asked` holds the operations
    the same question asks for beside it (answer_rows): each is held to the
    order the question gives, never to its country, so an unrelated operation
    of that country above the answer still fails.
    """
    if rows is None:
        rows = search_catalog(catalog, query, limit=max(top, 5))
    ids = [row["operation_id"] for row in rows]
    accepts = _accepts(expected)
    index = next((i for i, row in enumerate(rows[:top]) if accepts(row)), None)
    assert index is not None, (query, expected, ids[:top + 3])
    places = _named_places(query)
    own = _one_country(catalog.get(ids[index]))
    if own is not None:
        places.add(own)
    foreign = {op: c for op in ids[:index] if op not in asked
               if (c := _another_country(catalog.get(op), places)) is not None}
    assert not foreign, (query, expected, foreign, ids[:top + 3])
    return rows[index]


def answer_rows(catalog, query: str, expected: tuple, *, rows: list[dict],
                top: int = ANSWER_TOP, ordered: bool = False) -> list[dict]:
    """The rows of every answer to a question that asks for several (two banks
    compared, two commodities named, an answer and the one that follows it),
    each held to answer_row: among the first `top` rows, and no operation of a
    country none of the answers or the question names above any of them.

    `ordered` also holds the answers to the order given: an order between the
    answers themselves, which no operation a resync adds can change unless it
    is one of them. The answers' operations may stand beside each other, as
    the question asks for both; no other operation is waived by the country
    an answer carries."""
    asked = frozenset(row["operation_id"] for row in rows[:top]
                      if any(_accepts(one)(row) for one in expected))
    found = [answer_row(catalog, query, one, rows=rows, top=top, asked=asked)
             for one in expected]
    if ordered:
        places = [next(i for i, row in enumerate(rows) if row is one) for one in found]
        assert all(a < b for a, b in itertools.pairwise(places)), (
            query, expected, [r["operation_id"] for r in rows[:top + 3]])
    return found


def test_the_answer_property_holds_a_place_among_the_first_rows_not_the_first() -> None:
    """A new operation ranked above the answer keeps it an answer; one of
    another country does not, nor does an answer pushed out of the first rows."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint

    def endpoint(op: str, summary: str, *params: str) -> Endpoint:
        return Endpoint(operation_id=op, method="GET", path=f"/api/v1/{op}", summary=summary,
                        parameters=[{"name": p, "location": "query"} for p in params])

    tiny = Catalog(source="test", endpoints=[
        endpoint("macro_any", "Inflation of any country", "country"),
        endpoint("new_global_index", "World inflation index"),
        endpoint("new_bank_survey", "Bank survey of inflation for Russia"),
        endpoint("new_factor_data", "Fama-French inflation factor"),
        endpoint("new_only_survey", "Russia-only inflation survey"),
        endpoint("new_partner_trade", "Russia inflation of imports by partner", "partner"),
        endpoint("new_region_survey", "Russia-only inflation survey by region", "geo"),
        endpoint("new_country_index", "Russia inflation index", "country"),
        endpoint("ons_cpi", "UK consumer price inflation"),
        endpoint("boj_rate", "Bank of Japan policy rate"),
        endpoint("other_a", "a"), endpoint("other_b", "b"),
    ])

    def rows(*ops: str) -> list[dict]:
        return [{"operation_id": op} for op in ops]

    beside = rows("new_global_index", "new_factor_data", "macro_any")
    assert answer_row(tiny, "inflation", "macro_any", rows=beside)["operation_id"] == "macro_any"
    assert answer_row(tiny, "inflation", "macro_", rows=beside)["operation_id"] == "macro_any"
    # An untagged national source, read from its summary, above the answer.
    with pytest.raises(AssertionError, match="new_bank_survey"):
        answer_row(tiny, "inflation", "macro_any", rows=rows("new_bank_survey", "macro_any"))
    # A country in a hyphenated word still names it; only a person's name does not.
    with pytest.raises(AssertionError, match="new_only_survey"):
        answer_row(tiny, "Germany inflation", "macro_any", rows=rows("new_only_survey", "macro_any"))
    # No parameter name makes an operation its summary names for one country
    # any country's: a partner, a geography or a country selector alike.
    for national in ("new_partner_trade", "new_region_survey", "new_country_index"):
        with pytest.raises(AssertionError, match=national):
            answer_row(tiny, "Germany inflation", "macro_any", rows=rows(national, "macro_any"))
    # Nor does a parameter, the search's note or a word make one the answer to
    # a question of no place: each judge takes both, and the national one ranks
    # above the answer.
    noted = [{"operation_id": op, "why": ["pattern:any-country->param"]}
             for op in ("new_country_index", "macro_any")]
    for judge in (takes_any_country(tiny),
                  of_any_country(tiny, lambda row: "pattern:any-country->param" in row["why"]),
                  of_any_country(tiny, lambda row: "inflation" in tiny.get(
                      row["operation_id"]).summary.lower())):
        assert answer_row(tiny, "inflation", judge, rows=noted[::-1])["operation_id"] == "macro_any"
        with pytest.raises(AssertionError, match="'new_country_index': 'RU'"):
            answer_row(tiny, "inflation", judge, rows=noted)
    # A tagged one, unless the question names its country.
    with pytest.raises(AssertionError, match="ons_cpi"):
        answer_row(tiny, "Germany inflation", "macro_any", rows=rows("ons_cpi", "macro_any"))
    assert answer_row(tiny, "UK inflation", "macro_any", rows=rows("ons_cpi", "macro_any"))
    # The answer's own country is no other country.
    assert answer_row(tiny, "inflation", "new_bank_survey",
                      rows=rows("new_bank_survey", "macro_any"))["operation_id"] == "new_bank_survey"
    # Pushed out of the first rows.
    with pytest.raises(AssertionError):
        answer_row(tiny, "inflation", "macro_any",
                   rows=rows("new_global_index", "other_a", "other_b", "macro_any"))
    # Several answers: each is held to the countries its question names, so a
    # question naming both places puts each one's country beside the other,
    # and a country none of them names is above either answer.
    both = ("ons_cpi", "boj_rate")
    assert [r["operation_id"] for r in answer_rows(
        tiny, "UK and Japan rates", both, rows=rows("boj_rate", "ons_cpi", "other_a"))] == list(both)
    for order in (("new_bank_survey", "ons_cpi", "boj_rate"),
                  ("ons_cpi", "new_bank_survey", "boj_rate")):
        with pytest.raises(AssertionError, match="new_bank_survey"):
            answer_rows(tiny, "UK and Japan rates", both, rows=rows(*order))
    # The answers the question asks for stand beside each other whatever it
    # names; the question's places are not widened by them.
    answer_rows(tiny, "UK rates", both, rows=rows("boj_rate", "ons_cpi", "other_a"))
    # Held to the order given: the answers in it pass, the other way round fails.
    answer_rows(tiny, "UK and Japan rates", both,
                rows=rows("ons_cpi", "other_a", "boj_rate"), ordered=True)
    with pytest.raises(AssertionError, match="ons_cpi"):
        answer_rows(tiny, "UK and Japan rates", both,
                    rows=rows("boj_rate", "ons_cpi", "other_a"), ordered=True)


# Two contract levels:
# - EXACT_TOP_1: the anchor questions, each with one answer no new operation
#   may take. These fail if the catalog renames or splits these endpoints.
#   The other anchors: the natural-language price prompt, the US CPI, GDP and
#   unemployment series, and the screening-metadata questions. An anchor is a
#   question an agent asks every day, with one answer that no new operation
#   may take; nothing else earns an exact pin.
# - Everything else, NAMESPACE_TOP_1 included: the answer property. A test
#   name that says "first" reads as that property.

EXACT_TOP_1_CASES = [
    # Foundational equity endpoint, stable since v0.4.0.
    ("AAPL price", {"quotes_symbol_price"}),
    ("Apple stock price", {"quotes_symbol_price"}),
    # Bitcoin via the primary crypto coin endpoint or the bitcoin-specific
    # onchain endpoints (mempool_price was renamed to onchain_bitcoin_price
    # in the Tier-C cleanup, see feedback_mcp_registry_sync_with_route_renames).
    ("Bitcoin price", {"crypto_coin_id_price", "mempool_price", "onchain_bitcoin_price"}),
]


@pytest.mark.parametrize("query,must_be_in_top_1", EXACT_TOP_1_CASES)
def test_search_top_1_exact_for_stable_endpoints(catalog, query: str, must_be_in_top_1: set[str]) -> None:
    results = search_catalog(catalog, query, limit=5)
    assert results, f"search returned no results for {query!r}"
    actual = results[0]["operation_id"]
    assert actual in must_be_in_top_1, (
        f"top-1 for {query!r} was {actual!r}; expected one of {sorted(must_be_in_top_1)}. "
        f"Full top-5: {[r['operation_id'] for r in results]}"
    )


def test_natural_language_price_prompt_beats_logo_redirect(catalog) -> None:
    """OpenAI ChatGPT App submission case (2026-07-03): the natural-language
    price prompt tied quotes_symbol_logo_png (a 302 image redirect with a prose
    description) with quotes_symbol_price on English filler ("the"/"for"/"has"),
    and the alphabetical operation_id tie-break surfaced the logo PNG top-1 - so
    fetch_data returned a logo image instead of a price. Query-stopword stripping
    must let the real price endpoint win.
    """
    query = "What is the latest price for NVDA and how has it moved over the past week?"
    results = search_catalog(catalog, query, limit=5)
    assert results
    assert results[0]["operation_id"] == "quotes_symbol_price", (
        f"expected quotes_symbol_price top-1, got {[r['operation_id'] for r in results[:5]]}"
    )
    top_3 = [r["operation_id"] for r in results[:3]]
    assert "quotes_symbol_logo_png" not in top_3, (
        f"logo image redirect leaked into top-3 for a price prompt: {top_3}"
    )


def test_query_stopwords_conservative_and_do_not_break_routing(catalog) -> None:
    """The stopword set must stay pure grammatical filler AND stripping must not
    wipe routing for queries whose meaningful token is short. End-to-end against
    the real catalog, not just a set-intersection check.

    Scope guards: every entry is >= 3 letters (so 2-letter ISO codes / short
    tickers are never stripped), the US-macro token "us" is absent, and no
    data-semantic word leaked in.
    """
    from sugra_api_mcp.catalog.search import _QUERY_STOPWORDS

    assert all(len(word) >= 3 for word in _QUERY_STOPWORDS), (
        f"2-letter stopwords risk ISO codes / tickers: "
        f"{[w for w in _QUERY_STOPWORDS if len(w) < 3]}"
    )
    assert "us" not in _QUERY_STOPWORDS
    data_words = {
        "price", "rate", "gdp", "cpi", "news", "cap", "week", "day", "year",
        "flows", "list", "order", "inflation", "yield", "series", "may",
    }
    leaked = data_words & _QUERY_STOPWORDS
    assert not leaked, f"data-semantic words wrongly in stopword set: {leaked}"

    # End-to-end: filler-heavy and short-token queries still return results,
    # and US-macro routing still lands the US series.
    for query in ("US CPI inflation", "IT sector data", "What is the GDP of India?"):
        results = search_catalog(catalog, query, limit=5)
        assert results, f"stopword filter wiped all results for {query!r}"
    top = search_catalog(catalog, "US CPI inflation", limit=1)[0]
    assert (top["operation_id"], top["macro_keys"][0]["key"]) == ("macro_country_section", "us/cpi")


NAMESPACE_TOP_1_CASES = [
    # query, allowed top-1 operation_id prefixes (any match)
    # MSFT earnings: finnhub_* were renamed in Tier-C scrub - accept the
    # current top-1 winner `earnings` (the standalone equity-earnings endpoint),
    # `calendar_earnings`, and the ticker-routed quotes_symbol_earnings_*.
    # 2026-07-18 catalog resync: the market-wide earnings calendar moved to
    # /api/v2 as `market_calendar_earnings` - same already-allowed namespace
    # under a new operation_id, so it joins the tuple.
    ("MSFT earnings", ("earnings", "calendar_earnings", "market_calendar_earnings", "quotes_symbol_earnings", "quotes_symbol_calendar")),
    ("Apple dividends", ("quotes_symbol_dividend", "quotes_symbol_actions", "market_calendar_dividends")),
    ("Tesla market cap", ("quotes_symbol_market_cap", "quotes_symbol_summary", "quotes_symbol_info")),
    ("FED interest rate", ("fed_rates", "fed_policy")),
    ("Federal Reserve policy rate", ("fed_rates", "fed_policy")),
    ("EUR USD exchange rate", ("forex_", "frankfurter_", "exchangerate_")),
    # ENTSO-E / EU grid discovery after A44 day-ahead prices.
    # Exact top-1 where possible - startswith("energy_grid") would also match
    # energy_grid_fuel_mix, so price/load queries require exact energy_grid.
    ("ENTSO-E day-ahead electricity price", ("energy_grid",)),
    ("ENTSO-E bidding zone load", ("energy_grid",)),
    ("EU electricity grid demand", ("energy_grid",)),
    ("grid fuel mix Germany", ("energy_grid_fuel_mix",)),
]


@pytest.mark.parametrize("query,allowed_prefixes", NAMESPACE_TOP_1_CASES)
def test_search_lands_in_correct_namespace(
    catalog, query: str, allowed_prefixes: tuple[str, ...]
) -> None:
    # energy_* ids must match exactly - startswith("energy_grid")
    # also accepts energy_grid_fuel_mix. Other cases keep prefix matching.
    if any(p.startswith("energy_") for p in allowed_prefixes):
        answer_row(catalog, query, allowed_prefixes)
    else:
        answer_row(catalog, query, lambda row: row["operation_id"].startswith(allowed_prefixes))


# Entity screening-corpus metadata discoverability. The screening
# benchmark found agents could not reach /entity/sources via the gateway
# queries below are the exact agent-vocabulary
# queries that must now surface the coverage/staleness manifest top-1.
# Anchors: each keeps its exact first place.
ENTITY_SOURCES_TOP_1_QUERIES = [
    "ofac_sdn max_age_hours",
    "ofac sdn staleness",
    "sanctions source attribution",
    "covered_regimes order",
    "staleness thresholds for sanctions lists",
    "sanctions screening corpus coverage",
    "source configuration for screening",
]


@pytest.mark.parametrize("query", ENTITY_SOURCES_TOP_1_QUERIES)
def test_entity_sources_is_top_1_for_screening_metadata(catalog, query: str) -> None:
    results = search_catalog(catalog, query, limit=5)
    assert results, f"search returned no results for {query!r}"
    actual = results[0]["operation_id"]
    assert actual == "entity_sources", (
        f"top-1 for {query!r} was {actual!r}; expected entity_sources. "
        f"Full top-5: {[r['operation_id'] for r in results]}"
    )


def test_crypto_context_query_surfaces_crypto_namespace(catalog) -> None:
    """Crypto-context queries must surface crypto-namespace endpoints in top-3.

    Before the crypto-context boost, "BTC market cap" returned five equity
    quotes_symbol_* endpoints with zero crypto results visible.
    """
    results = search_catalog(catalog, "BTC market cap", limit=5)
    assert results
    top_3_ops = [r["operation_id"] for r in results[:3]]
    crypto_in_top_3 = sum(
        1 for op in top_3_ops
        if op.startswith(("crypto_", "mempool_", "onchain_"))
    )
    assert crypto_in_top_3 >= 1, (
        f"BTC query produced no crypto-namespace endpoint in top-3: {top_3_ops}"
    )


def test_crypto_context_suppresses_ticker_boost_for_real_ticker_shape(catalog) -> None:
    """The strongest anti-boost proof: a token that LOOKS like a ticker but is
    a crypto symbol must NOT trigger ticker -> quotes_symbol boost.

    BTC is already in _NON_TICKER_WORDS, so detect_tickers() returns [] before
    the crypto suppression even matters. USDT / USDC also start as 4-letter
    uppercase tokens that detect_tickers() would happily return as tickers
    if they weren't in the exclusion list. Combined with the crypto-context
    check, "USDT price" must concentrate the top-3 in crypto-namespace
    endpoints rather than landing on quotes_symbol_price.
    """
    # USDT is a 4-letter uppercase token that without _NON_TICKER_WORDS
    # exclusion would be detected as a ticker by detect_tickers().
    results = search_catalog(catalog, "USDT price", limit=5)
    assert results
    top_3_ops = [r["operation_id"] for r in results[:3]]
    quotes_symbol_count = sum(1 for op in top_3_ops if op.startswith("quotes_symbol_"))
    assert quotes_symbol_count == 0, (
        f"USDT (crypto stablecoin) query leaked to equity endpoints: {top_3_ops}"
    )


def test_network_field_log_query_routes_to_network_endpoints(catalog) -> None:
    """Field test 2026-06-07 (Claude Desktop + hosted MCP, RIPE Labs use case):
    this exact query returned top-20 all quotes_symbol_* because IXP passed
    the ticker regex (score 25 = pure ticker boost, zero token relevance).
    After the fix the ticker boost must not fire and Sugra Net Atlas
    endpoints must dominate.
    """
    query = "network country internet exchange IXP traceroute ping measurement create"
    results = search_catalog(catalog, query, limit=20)
    assert results
    ops = [r["operation_id"] for r in results]
    quotes_leaks = [op for op in ops if op.startswith("quotes_symbol_")]
    assert not quotes_leaks, (
        f"network field-log query still leaks equity endpoints: {quotes_leaks}"
    )
    top_5 = ops[:5]
    network_in_top_5 = sum(1 for op in top_5 if op.startswith("network_"))
    assert network_in_top_5 >= 3, (
        f"expected network_* to dominate top-5, got {top_5}"
    )


def test_network_dominance_suppresses_unknown_ticker_shaped_token(catalog) -> None:
    """A token that LOOKS like a ticker (unknown 4-letter uppercase) must not
    trigger the quotes_symbol_* boost when the query is dominated by
    network-domain vocabulary - mirrors the crypto-context suppression.
    """
    results = search_catalog(catalog, "ZZXQ traceroute peering probe", limit=5)
    top_ops = [r["operation_id"] for r in results[:5]]
    quotes_count = sum(1 for op in top_ops if op.startswith("quotes_symbol_"))
    assert quotes_count == 0, (
        f"network-dominated query leaked to equity endpoints: {top_ops}"
    )


def test_network_dominance_survives_equity_substring_false_positives(catalog) -> None:
    """'Stockholm' must not satisfy the 'stock' equity
    override (substring match) and 'internet exchange' must not satisfy
    'exchange' - either would re-enable the ticker boost on a clearly
    network-domain query carrying a ticker-shaped token.
    """
    for query in (
        "ZZXQ traceroute peering Stockholm",
        "ZZXQ internet exchange peering map",
    ):
        results = search_catalog(catalog, query, limit=5)
        top_ops = [r["operation_id"] for r in results[:5]]
        quotes_count = sum(1 for op in top_ops if op.startswith("quotes_symbol_"))
        assert quotes_count == 0, (
            f"equity-substring false positive re-enabled ticker boost for "
            f"{query!r}: {top_ops}"
        )


def test_single_generic_network_token_does_not_suppress_equity_boost(catalog) -> None:
    """Dominance needs >=2 distinct network terms: one generic word like
    'network' alongside a real ticker must keep the equity routing intact.
    """
    answer_row(catalog, "AAPL price network", "quotes_symbol_")


def test_central_bank_boost_narrows_to_correct_namespace(catalog) -> None:
    """An ECB query ranks no other central bank: the ECB's policy rate, a
    curated series of the country macro operation, or an ecb_* operation
    answers it, and no other central bank's operation is in the top 5."""
    results = search_catalog(catalog, "ECB interest rate", limit=5)
    answer_row(catalog, "ECB interest rate", ("macro_country_section", "ecb_"), rows=results)
    other_banks = tuple(set(CENTRAL_BANK_PREFIX_BOOSTS.values()) - {"ecb_"})
    top_5_ops = [r["operation_id"] for r in results[:5]]
    assert not [op for op in top_5_ops if op.startswith(other_banks)], top_5_ops


def test_forex_boost_does_not_mask_non_forex_results(catalog) -> None:
    """Sanity: queries without a currency pair should not get forex-skewed results."""
    results = search_catalog(catalog, "Apple stock price", limit=5)
    top_5_ops = [r["operation_id"] for r in results[:5]]
    forex_count = sum(1 for op in top_5_ops if op.startswith(("forex_", "frankfurter_", "exchangerate_")))
    assert forex_count == 0, (
        f"Apple stock price query incorrectly pulled in forex endpoints: {top_5_ops}"
    )


# ---- US-macro detection + FRED boost (live ChatGPT MCP feedback 2026-05-20) ----


@pytest.mark.parametrize(
    "query,expected",
    [
        # Positive: US context + macro keyword.
        ("US CPI inflation", True),
        ("US GDP", True),
        ("US unemployment rate", True),
        ("USA Treasury yield curve", True),
        ("United States consumer price index", True),
        ("American M2 money supply", True),
        # US context alone, no macro keyword -> no boost.
        ("US news", False),
        ("US stocks", False),
        ("US weather", False),
        # Macro keyword alone, no US context -> no boost.
        ("UK CPI", False),
        ("Germany GDP", False),
        ("Australia unemployment", False),
        ("Eurozone inflation", False),
        # "USD" / "USDT" must NOT match _US_CONTEXT_PATTERN (word boundary).
        ("USD JPY rate", False),
        ("USDT price", False),
        # Substring "us" inside another word must not match.
        ("Russia GDP", False),
        ("Aussie CPI", False),
    ],
)
def test_detect_us_macro_query(query: str, expected: bool) -> None:
    assert detect_us_macro_query(query) is expected


def test_us_macro_query_lands_the_us_series_first(catalog) -> None:
    """Live ChatGPT MCP feedback (2026-05-20): the LLM skipped MCP entirely
    for "US CPI inflation" because non-US country endpoints (ons_cpi, rba_cpi)
    out-ranked fred_series_series_id. The US-macro boost made FRED dominant;
    now the curated macro key that names the series ranks first, and the
    boost stays for the US series no key names. The three are anchors.
    """
    for query, key in (
        ("US CPI inflation", "us/cpi"),
        ("US GDP", "us/gdp"),
        ("US unemployment rate", "us/unrate"),
    ):
        results = search_catalog(catalog, query, limit=3)
        assert results, f"no results for {query!r}"
        top = results[0]
        assert (top["operation_id"], top.get("macro_keys", [{}])[0].get("key")) == (
            "macro_country_section", key,
        ), f"top-3 for {query!r}: {[r['operation_id'] for r in results]}"
    answer_row(catalog, "US CPI airline fares", "fred_")


# A curated series by its everyday name: the macro operation answers with the
# series' key first, and for a US series FRED's generic proxy stays among the
# six hits fetch_data selects from, for a call that sends a FRED series id.
MACRO_KEY_TOP_1 = [
    ("US nonfarm payrolls", "us/payrolls"),
    ("US housing starts", "us/housing-starts"),
    ("US real interest rate", "us/reaintratrearat10y"),
    ("US debt to GDP ratio", "us/gfdegdq188s"),
    ("US 30-year mortgage rate", "us/mortgage-30y"),
    ("US 10-year Treasury yield", "us/t10y"),
    ("Japan GDP growth", "jp/gdp"),
    ("China GDP growth", "cn/chngdpnqdsmei"),
    ("euro area HICP inflation", "eu/cpi"),
]


@pytest.mark.parametrize("query,key", MACRO_KEY_TOP_1)
def test_a_curated_series_lands_its_macro_key_first(catalog, query: str, key: str) -> None:
    results = search_catalog(catalog, query, limit=5)
    ids = [r["operation_id"] for r in results]

    answer_row(catalog, query, macro_key(key), rows=results)
    if key.startswith("us/"):
        assert "fred_series_series_id" in ids, ids


@pytest.mark.parametrize("query,expected", [
    ("next FOMC meeting date", "macro_cb_calendar"),
    ("when is the next Fed meeting", "macro_cb_calendar"),
    ("ECB meeting dates", "macro_cb_calendar"),
    ("next BoE meeting", "macro_cb_calendar"),
    ("central bank meeting calendar", "macro_cb_calendar_bank"),
    # A rate decision asked about by its date is the meeting's question.
    ("when is the next ECB rate decision", "macro_cb_calendar"),
    ("next Fed rate decision date", "macro_cb_calendar"),
])
def test_a_central_bank_meeting_lands_the_meeting_calendar(catalog, query: str, expected: str) -> None:
    """The bank's own operations hold its rates, not its meeting dates."""
    answer_row(catalog, query, expected)


@pytest.mark.parametrize("query", [
    "OPEC meeting",
    "congress committee meeting",
    "shareholder meeting AAPL",
    # The calendar does not publish the Bank of Canada's meetings.
    "BoC meeting",
])
def test_a_meeting_the_calendar_does_not_cover_names_no_calendar(query: str) -> None:
    from sugra_api_mcp.catalog.aliases import MEETING_CALENDAR_OPERATIONS, detect_named_operations

    named = detect_named_operations(query).operations
    assert not MEETING_CALENDAR_OPERATIONS & set(dict(named)), named


def test_non_us_macro_query_does_not_boost_fred(catalog) -> None:
    """Anti-regression: UK / Germany / Australia macro queries must keep
    landing on their country-specific endpoints, not get pulled into FRED.
    """
    for query in ("UK CPI", "Germany GDP", "Australia unemployment"):
        results = search_catalog(catalog, query, limit=3)
        if not results:
            continue
        # FRED should not be top-1; ideally not in top-3 either.
        assert not results[0]["operation_id"].startswith("fred_"), (
            f"FRED incorrectly boosted for non-US query {query!r}: "
            f"top-3 {[r['operation_id'] for r in results]}"
        )


def test_us_context_without_macro_keyword_does_not_boost_fred(catalog) -> None:
    """'US news' has US context but no macro keyword - boost must not fire."""
    results = search_catalog(catalog, "US news", limit=3)
    assert results
    assert not results[0]["operation_id"].startswith("fred_"), (
        f"FRED incorrectly boosted for US-but-non-macro query: "
        f"top-3 {[r['operation_id'] for r in results[:3]]}"
    )


# ---- Unemployment: the rate itself, never the participation rate ----
# "unemployment rate Germany" ranked ilostat_labor_force first: the
# unemployment alias expanded to "labor force", which only the
# participation-rate operation carries, so a different measure won.


@pytest.mark.parametrize(
    "query",
    [
        "unemployment rate Germany",
        "Germany unemployment rate",
        "unemployment rate Germany France",
    ],
)
def test_unemployment_rate_by_country_lands_the_unemployment_rate(catalog, query: str) -> None:
    results = search_catalog(catalog, query, limit=3)
    top_3_ops = [r["operation_id"] for r in results]
    # ilostat_youth_unemployment scores the same on these words; the
    # operation_id tie-break puts the general measure first.
    answer_row(catalog, query, "ilostat_unemployment", rows=results)
    assert "ilostat_labor_force" not in top_3_ops, top_3_ops


def test_jobless_rate_lands_an_unemployment_measure(catalog) -> None:
    """The alias needs an anchor on the measure itself: without one,
    "jobless rate" fell to a central bank's prime rate."""
    answer_row(catalog, "jobless rate",
               of_any_country(catalog, lambda row: "unemployment" in row["operation_id"]))


# ---- Symbol-aware relevance: ticker queries prefer symbol-routed endpoints ----
# "MSFT earnings" ranked market_calendar_earnings (market-wide,
# parameters from/to only) above quotes_symbol_earnings_events (symbol-routed).
# The symbol-input boost fires only when the raw query carries a ticker-like
# token and must leave every no-ticker query byte-identical to the pre-boost
# ranking.


def _is_symbol_routed(result: dict) -> bool:
    """True when the endpoint takes a symbol-like input: a {symbol}/{ticker}
    path segment or a required parameter named symbol/ticker."""
    path = result["path"].lower()
    if "{symbol}" in path or "{ticker}" in path:
        return True
    return any(name.lower() in ("symbol", "ticker") for name in result["required_parameters"])


def test_msft_earnings_prefers_symbol_routed_endpoint(catalog) -> None:
    """A ticker plus "earnings" must land on a SYMBOL-TAKING earnings endpoint,
    never the market-wide earnings calendar (params from/to only - it cannot
    answer a single-ticker question). The pin is semantic, not name-based:
    after the toolset-coverage change the v1 `earnings` endpoint
    (required symbol param, markets toolset) legitimately outranks
    quotes_symbol_earnings_events - both satisfy the symbol-aware goal."""
    results = search_catalog(catalog, "MSFT earnings", limit=5)
    assert results, "search returned no results for 'MSFT earnings'"
    assert results[0]["operation_id"] != "market_calendar_earnings", (
        f"market-wide calendar won a ticker query. "
        f"Full top-5: {[r['operation_id'] for r in results]}"
    )
    symbol_reasons = {"pattern:ticker->quotes_symbol", "pattern:ticker->symbol-path",
                      "pattern:ticker->symbol-param"}
    answer_row(catalog, "MSFT earnings",
               lambda row: _is_symbol_routed(row) and bool(symbol_reasons & set(row["why"])),
               rows=results)


def test_aapl_dividends_answer_is_symbol_routed(catalog) -> None:
    answer_row(catalog, "AAPL dividends", _is_symbol_routed)


def test_no_ticker_token_leaves_ranking_unchanged(catalog) -> None:
    """NEGATIVE pin: "federal funds rate" carries no ticker-like token, so the
    symbol-input boost must not fire on any result. Top-1 captured on main
    (2026-07-19, v0.9.0 bundled catalog) BEFORE the boost landed:
    fred_series_series_id at score 18. The winner, by the answer property, and
    the absence of any symbol-input boost reason on every row are pinned; the
    order below it was pinned too until a resync's new rate operations moved
    it with no scoring change.
    """
    results = search_catalog(catalog, "federal funds rate", limit=5)
    assert results, "search returned no results for 'federal funds rate'"
    answer_row(catalog, "federal funds rate", "fred_series_series_id", rows=results)
    for result in results:
        symbol_reasons = [
            reason for reason in result["why"]
            if reason.startswith("pattern:ticker->symbol")
        ]
        assert not symbol_reasons, (
            f"symbol-input boost fired without a ticker token on "
            f"{result['operation_id']!r}: {symbol_reasons}"
        )


ORG_ACRONYMS = [
    "IMF", "BIS", "OECD", "WTO", "WHO", "UN", "ILO", "FAO", "OPEC", "NATO",
    "EIA", "BLS", "BEA", "CBO", "GAO", "ONS", "EIB", "EBRD", "ADB", "IFC",
    "WB",
]


@pytest.mark.parametrize("org", ORG_ACRONYMS)
def test_org_acronyms_are_not_tickers(org) -> None:
    """Intergovernmental and statistical org acronyms never pass as tickers
    (field find: "IMF reserves" ranked quotes_symbol_* top-3 before the
    blacklist covered them)."""
    from sugra_api_mcp.catalog.aliases import detect_tickers

    assert detect_tickers(f"{org} data report") == [], org


def test_imf_reserves_lands_in_the_imf_namespace(catalog) -> None:
    answer_row(catalog, "IMF reserves", "imf_")


# ---- Versioned semantic eval set ---------------------------------------------
# The six evaluation scenarios with semantic top-1 oracles plus acronym negatives.
# PASS is stricter than "technically callable": right domain, right geography,
# right data type, never a deprecated route above its available replacement.

AUDIT_EVAL_TOP1 = [
    # (query, oracle: top-1 operation_id predicate description)
    ("current AAPL stock price", lambda op: op == "quotes_symbol_price"),
    ("weather forecast Tbilisi next 5 days",
     lambda op: op == "v2_weather_forecast"),
    ("geocode a postal address",
     lambda op: op.startswith("geocoding_")),
    ("search FRED series for gold", lambda op: op.startswith("fred_")),
    ("Apple earnings news from the last 7 days",
     lambda op: op.startswith("news_")),
]


@pytest.mark.parametrize("query,oracle", AUDIT_EVAL_TOP1,
                         ids=[q for q, _ in AUDIT_EVAL_TOP1])
def test_audit_eval_semantic_top1(catalog, query, oracle) -> None:
    answer_row(catalog, query, lambda row: oracle(row["operation_id"]))


def test_audit_eval_georgia_cpi_no_silent_country_substitution(catalog) -> None:
    """'Georgia CPI' must not silently return another country's CPI top-1."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES

    results = search_catalog(catalog, "Georgia CPI inflation", limit=5)
    assert results
    top = results[0]["operation_id"]
    for prefix, country in SOURCE_COUNTRY_PREFIXES.items():
        if top.startswith(prefix):
            assert country == "GE", (
                f"top-1 {top!r} belongs to {country}, silently substituted "
                f"for the Georgia query")


def test_audit_eval_deprecated_never_above_replacement(catalog) -> None:
    """Property over the whole bundle: for every deprecated endpoint whose
    replacement exists in the catalog, a query built from its summary must not
    rank the deprecated route above the replacement."""
    deprecated = [e for e in catalog.endpoints
                  if e.deprecated and e.replaced_by]
    assert deprecated, "bundle carries no deprecated endpoints - rebuild it"
    by_id = {e.operation_id: e for e in catalog.endpoints}
    for endpoint in deprecated:
        replacement = by_id.get(endpoint.replaced_by)
        if replacement is None:
            continue
        results = search_catalog(catalog, endpoint.summary or endpoint.path,
                                 limit=len(catalog.endpoints))
        ranks = {r["operation_id"]: i for i, r in enumerate(results)}
        dep_rank = ranks.get(endpoint.operation_id)
        rep_rank = ranks.get(replacement.operation_id)
        if dep_rank is not None and rep_rank is not None:
            assert rep_rank < dep_rank, (
                f"deprecated {endpoint.operation_id} (rank {dep_rank}) above "
                f"its replacement {replacement.operation_id} (rank {rep_rank})")


@pytest.mark.parametrize("query", [
    "search FRED series for gold",
    "AIS vessel density in the North Sea",
    "RF propagation for MMSI vessel tracking",
])
def test_audit_eval_acronyms_are_not_tickers(query) -> None:
    assert detect_tickers(query) == []


# ---- Regression pins: tickers, countries and route coverage -----------------

@pytest.mark.parametrize("query,expected", [
    ("PLTR", ["PLTR"]),               # sole substantive token = quote lookup
    ("PLTR today", ["PLTR"]),         # temporal filler does not change it
    ("search FRED series for gold", []),   # multi-token stays context-gated
])
def test_bare_sole_ticker_is_admitted(query, expected) -> None:
    assert detect_tickers(query) == expected


def test_bare_ticker_routes_to_quotes(catalog) -> None:
    answer_row(catalog, "PLTR today", "quotes_symbol_")


def test_unlisted_country_is_still_detected(catalog) -> None:
    """The closed vocabulary recreated silent substitution for
    every omitted country - the generated module must know them all."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES, detect_query_countries

    assert detect_query_countries("Netherlands CPI inflation") == {"NL"}
    results = search_catalog(catalog, "Netherlands CPI inflation", limit=3)
    assert results
    top = results[0]["operation_id"]
    for prefix, country in SOURCE_COUNTRY_PREFIXES.items():
        if top.startswith(prefix):
            assert country == "NL", (
                f"top-1 {top!r} is a {country} national source for a NL query")


def test_source_country_prefixes_match_live_operations(catalog) -> None:
    """Dead-prefix guard (bcra_/bcrp_ mapped a namespace that
    does not exist in the bundle while central_banks_bcra_ evaded the
    penalty). Every mapped prefix must match at least one bundled op."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES

    ids = [e.operation_id for e in catalog.endpoints]
    dead = [p for p in SOURCE_COUNTRY_PREFIXES
            if not any(op.startswith(p) for op in ids)]
    assert not dead, f"country prefixes matching no bundled operation: {dead}"


def test_central_bank_prefixes_match_live_operations(catalog) -> None:
    """"BCRA policy rate" earned no namespace boost: the prefix bcra_ matched
    no operation, the bank's live under central_banks_bcra_. The Reserve
    Banks of New Zealand and India have no operation yet; their prefixes
    keep the bank's place and the penalty on every other bank."""
    from sugra_api_mcp.catalog.aliases import CENTRAL_BANK_PREFIX_BOOSTS

    ids = [e.operation_id for e in catalog.endpoints]
    dead = {p for p in CENTRAL_BANK_PREFIX_BOOSTS.values()
            if not any(op.startswith(p) for op in ids)}
    assert dead == {"rbnz_", "rbi_"}, dead


def test_the_argentine_central_bank_answers_its_policy_rate(catalog) -> None:
    other_banks = tuple(set(CENTRAL_BANK_PREFIX_BOOSTS.values()) - {"central_banks_bcra_"})
    for query in ("BCRA interest rate", "Argentina central bank interest rate"):
        results = search_catalog(catalog, query, limit=3)
        answer_row(catalog, query, "central_banks_bcra_policy_rate", rows=results)
        assert not [r for r in results if r["operation_id"].startswith(other_banks)], (
            query, [r["operation_id"] for r in results])


def test_every_deprecated_operation_resolves_or_is_allowlisted(catalog) -> None:
    from sugra_api_mcp.catalog.builder import DEPRECATED_WITHOUT_REPLACEMENT

    unresolved = [e.operation_id for e in catalog.endpoints
                  if e.deprecated and not e.replaced_by
                  and e.operation_id not in DEPRECATED_WITHOUT_REPLACEMENT]
    assert not unresolved, f"deprecated without twin or allowlist: {unresolved}"


def test_empty_toolset_gets_no_intent_boost() -> None:
    """startswith('') is True for every term - a toolset-less
    endpoint must never collect the intent boost."""
    from sugra_api_mcp.catalog.models import Endpoint
    from sugra_api_mcp.catalog.search import _score

    endpoint = Endpoint(operation_id="x_op", method="GET", path="/x",
                        summary="anything at all", toolset="")
    _score_value, why = _score(
        endpoint, ["anything"], {},
        boost_quotes_symbol=False, boost_markets_toolset=False,
        boost_symbol_input=False, boost_forex=False, boost_crypto=False,
        boost_us_macro=False, central_bank_prefixes=[], query_countries=set())
    assert not any(w.startswith("toolset-intent") for w in why), why


def _bare_score(endpoint, terms: list[str]) -> tuple[int, list[str]]:
    from sugra_api_mcp.catalog.search import _score

    return _score(
        endpoint, terms, {},
        boost_quotes_symbol=False, boost_markets_toolset=False,
        boost_symbol_input=False, boost_forex=False, boost_crypto=False,
        boost_us_macro=False, central_bank_prefixes=[], query_countries=set())


def test_a_repeated_word_scores_once() -> None:
    from sugra_api_mcp.catalog.models import Endpoint

    endpoint = Endpoint(operation_id="gdp_op", method="GET", path="/gdp",
                        summary="gdp by country", toolset="")
    assert _bare_score(endpoint, ["gdp", "gdp"])[0] == _bare_score(endpoint, ["gdp"])[0]


@pytest.mark.parametrize(("terms", "pinned"), [
    (["central"], False),
    (["real", "home", "prices"], False),
    (["central", "bank", "rates"], True),
    (["real", "estate"], True),
    (["hedge", "funds"], True),
])
def test_a_toolset_of_several_words_needs_two_of_them(terms: list[str], pinned: bool) -> None:
    """"central" alone handed the central_banks toolset its intent boost,
    and "real" of "real home prices" the real_estate one."""
    from sugra_api_mcp.catalog.models import Endpoint

    toolset = {"central": "central_banks", "real": "real_estate",
               "hedge": "hedge_fund_intelligence"}[terms[0]]
    endpoint = Endpoint(operation_id="zz_op", method="GET", path="/zz",
                        summary="unrelated", toolset=toolset)
    why = _bare_score(endpoint, terms)[1]
    assert any(w.startswith("toolset-intent") for w in why) is pinned, why


def test_a_toolset_of_one_word_keeps_its_stem() -> None:
    from sugra_api_mcp.catalog.models import Endpoint

    endpoint = Endpoint(operation_id="zz_op", method="GET", path="/zz",
                        summary="unrelated", toolset="markets")
    assert "toolset-intent:market" in _bare_score(endpoint, ["market"])[1]


# ---- Regression pins: country and code disambiguation -----------------------

def test_georgia_us_state_cues_suppress_the_country_reading(catalog) -> None:
    """'Georgia census states' is a US-state query - the sovereign
    GE reading must not strip the US census namespace out of the results."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries

    assert detect_query_countries("Georgia census states") == set()
    assert detect_query_countries("Georgia CPI inflation") == {"GE"}
    results = search_catalog(catalog, "Georgia census states", limit=10)
    assert any(r["operation_id"].startswith("census_") for r in results), (
        f"US census ops vanished: {[r['operation_id'] for r in results][:5]}")


def test_bare_iso2_code_is_recognized(catalog) -> None:
    """'NL CPI inflation' must trigger geography protection."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES, detect_query_countries

    assert detect_query_countries("NL CPI inflation") == {"NL"}
    results = search_catalog(catalog, "NL CPI inflation", limit=3)
    assert results
    top = results[0]["operation_id"]
    for prefix, country in SOURCE_COUNTRY_PREFIXES.items():
        if top.startswith(prefix):
            assert country == "NL"


def test_ambiguous_iso2_words_are_not_countries() -> None:
    from sugra_api_mcp.catalog.aliases import detect_query_countries

    assert detect_query_countries("IT support costs") == set()
    assert detect_query_countries("IN the beginning") == set()
    assert detect_query_countries("US CPI inflation") == {"US"}


@pytest.mark.parametrize(("query", "expected"), [
    ("U.S. current account", {"US"}),
    ("u.s. current account", {"US"}),
    ("U.S.A. current account", {"US"}),
    ("current account of the U.S.", {"US"}),
    ("show us Japan GDP", {"JP"}),
    ("U.S.S.R. history", set()),
])
def test_us_with_dots_names_the_united_states(query: str, expected: set[str]) -> None:
    """"U.S. current account" read no country: its tokens "u" and "s" match
    no term, so the country profile got no country parameter boost."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries

    assert detect_query_countries(query) == expected


@pytest.mark.parametrize("query", ["U.S. current account", "U.S.A. current account"])
def test_a_current_account_of_the_dotted_us_ranks_the_profile_first(
        catalog, query: str) -> None:
    """The Swiss National Bank's current account ranked first on the dotted
    spelling, which gave the country profile no country parameter boost."""
    answer_row(catalog, query, "macro_country_profile")


def test_unmatched_replacement_clamps_the_deprecated_route_out(catalog) -> None:
    """A deprecated route whose replacement matches nothing must not
    stand on its legacy text alone."""
    from sugra_api_mcp.catalog.search import search_catalog as sc

    results = sc(catalog, "deprecated legacy maritime vessels density grid",
                 limit=50)
    ids = [r["operation_id"] for r in results]
    for dep in ("maritime_vessels_density", "maritime_history_density"):
        if dep in ids:
            rep = next(e.replaced_by for e in catalog.endpoints
                       if e.operation_id == dep)
            assert rep in ids and ids.index(rep) < ids.index(dep)


@pytest.mark.parametrize("query", ["geocode Berlin", "geocode a location name"])
def test_a_deprecated_route_without_a_replacement_ranks_below_every_live_answer(
        catalog, query: str) -> None:
    """"geocode Berlin" ranked the deprecated weather_geocode first, on the
    word its id spells, above geocoding_search."""
    results = search_catalog(catalog, query, limit=50)
    ids = [r["operation_id"] for r in results]
    assert "geocoding_search" in ids, ids
    live = [r["score"] for r in results
            if not catalog.get(r["operation_id"]).deprecated]
    for r in results:
        if r["operation_id"] == "weather_geocode":
            assert r["score"] < min(live), ids


def test_a_deprecated_route_without_a_replacement_keeps_its_place_in_the_results(
        catalog) -> None:
    """The pipelines route is the one operation that answers pipelines:
    ranked below the live answers, it is not dropped."""
    ids = [r["operation_id"] for r in search_catalog(catalog, "crude oil pipelines", limit=50)]
    assert "environment_osm_pipelines" in ids, ids
    assert ids[0] != "environment_osm_pipelines", ids


def test_geocode_a_city_ranks_a_live_geocoder_first(catalog) -> None:
    answer_row(catalog, "geocode Berlin", "geocoding_")


def test_a_deprecated_route_without_a_replacement_stays_when_nothing_live_matches(
        catalog) -> None:
    from sugra_api_mcp.catalog.models import Catalog, Endpoint

    deprecated = Endpoint(operation_id="old_op", method="GET", path="/old",
                          summary="zyxwv lookup", toolset="", deprecated=True)
    alone = Catalog(source="test", endpoints=[deprecated])
    ids = [r["operation_id"] for r in search_catalog(alone, "zyxwv", limit=5)]
    assert ids == ["old_op"], ids


def test_us_postal_country_collisions_resolve_by_intent() -> None:
    """Colliding codes read as a
    COUNTRY under macro vocabulary, as postal under state cues or none."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries

    assert detect_query_countries("CA CPI inflation") == {"CA"}
    assert detect_query_countries("IL unemployment") == {"IL"}
    assert detect_query_countries("AZ housing") == set()
    assert detect_query_countries("Canada CPI inflation") == {"CA"}
    assert detect_query_countries("Israel CPI") == {"IL"}


def test_compound_country_phrases_resolve_longest_first() -> None:
    """'American Samoa' is AS alone - component matches (american
    -> US, samoa -> WS) must not survive and defeat the geo guard."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries

    assert detect_query_countries("American Samoa CPI inflation") == {"AS"}


def test_colliding_codes_resolve_by_intent() -> None:
    from sugra_api_mcp.catalog.aliases import detect_query_countries

    assert detect_query_countries("IL CPI inflation") == {"IL"}
    assert detect_query_countries("CA central bank rate") == {"CA"}
    assert detect_query_countries("IL state census") == set()
    assert detect_query_countries("AZ housing permits") == set()


def test_bare_dotted_ticker_is_sole_token() -> None:
    assert detect_tickers("HEI.A") == ["HEI.A"]
    assert detect_tickers("HEI.A today") == ["HEI.A"]


def test_postal_iso2_countries_resolve_by_intent_everywhere() -> None:
    """EVERY postal/ISO2 collision resolves by intent - the
    blanket drop suppressed valid country queries like DE CPI (Germany)."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries as d

    assert d("DE CPI inflation") == {"DE"}
    assert d("AR central bank rate") == {"AR"}
    assert d("CO inflation") == {"CO"}
    assert d("DE state census") == set()


def test_component_country_survives_outside_the_compound() -> None:
    """A component term dies only where its span lies inside
    a longer match - separate occurrences survive."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries as d

    assert d("American Samoa and American government TIPS") == {"AS", "US"}
    assert d("American Samoa CPI inflation") == {"AS"}


def test_all_territory_postal_codes_pass_the_intent_gate() -> None:
    from sugra_api_mcp.catalog.aliases import detect_query_countries as d

    assert d("IN CPI inflation") == {"IN"}
    assert d("PR CPI inflation") == {"PR"}
    assert d("ME state census") == set()


def test_uniform_iso2_intent_gate() -> None:
    """grok terminal round: NO enumerated collision sets - every bare
    uppercase ISO2 code resolves through one macro-vs-state rule, so there
    is no list to leak the next collision (AS, MP, AI, TV, HR...)."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries as d

    assert d("AS CPI inflation") == {"AS"}
    assert d("IT CPI inflation") == {"IT"}
    assert d("MP CPI inflation") == {"MP"}
    assert d("HR unemployment") == {"HR"}
    assert d("US CPI inflation") == {"US"}
    assert d("IS THE MARKET OPEN") == set()
    assert d("IT support costs") == set()
    assert d("IL state census") == set()

def test_american_samoa_macro_does_not_route_to_fred(catalog) -> None:
    """Cross-detector conflict - 'American' inside 'American
    Samoa' must not arm the US-macro FRED boost. End-to-end ranking pin."""
    for q in ("American Samoa CPI inflation", "American Samoa GDP"):
        results = search_catalog(catalog, q, limit=3)
        assert results, q
        top = results[0]["operation_id"]
        assert not top.startswith(("fred_", "fed_")), (
            f"{q!r} routed to the US source {top!r}: "
            f"{[r['operation_id'] for r in results]}")


def test_adjectival_compound_territories_do_not_read_as_us(catalog) -> None:
    """'American Samoan GDP' is the adjectival form - it
    must resolve AS (longest phrase) and never arm the US FRED boost."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries as d

    assert d("American Samoan GDP") == {"AS"}
    results = search_catalog(catalog, "American Samoan GDP", limit=3)
    assert results
    assert not results[0]["operation_id"].startswith(("fred_", "fed_")), (
        f"adjectival AS query routed US: {[r['operation_id'] for r in results]}")


def test_ticker_whitelist_never_shadows_a_country_code() -> None:
    """An unconditional whitelist entry that is ALSO a valid ISO2 country
    defeats the geography guard ('BA CPI inflation' read as Boeing).
    Invariant: no whitelist entry is a country code; the bare quote
    lookups still work through sole-token and equity-context admission."""
    from sugra_api_mcp.catalog.aliases import (
        _ISO2_CODES_ALL,
        _TICKER_WHITELIST,
        detect_query_countries,
        detect_tickers,
    )

    overlap = {t for t in _TICKER_WHITELIST if t in _ISO2_CODES_ALL}
    assert not overlap, f"whitelist entries shadowing countries: {sorted(overlap)}"
    assert detect_tickers("BA CPI inflation") == []
    assert detect_query_countries("BA CPI inflation") == {"BA"}
    assert detect_tickers("BA") == ["BA"]          # sole token
    assert detect_tickers("GS today") == ["GS"]    # sole + filler
    assert detect_tickers("BA stock price") == ["BA"]  # equity context


def test_uk_short_form_resolves_to_gb() -> None:
    """'UK' is not an ISO2 code (ISO assigns GB), so the uppercase ISO2
    intent gate cannot admit it; the curated vocabulary short form must.
    Word-boundary matching keeps 'ukulele'/'Ukraine' unaffected."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries

    assert detect_query_countries("UK CPI inflation") == {"GB"}
    assert detect_query_countries("uk unemployment rate") == {"GB"}
    assert detect_query_countries("Ukraine GDP") == {"UA"}
    assert detect_query_countries("ukulele market size") == set()


def test_untagged_us_source_no_longer_wins_german_cpi() -> None:
    """fixed_income_treasury (US TIPS) escaped the wrong-country
    penalty and ranked top-1 for 'Germany CPI inflation' (measured live
    2026-08-21). The full-bundle sweep tagged it - and every other
    single-country prefix - so no untagged national source outruns the
    geography guard again."""
    from sugra_api_mcp.catalog.loader import load_catalog
    from sugra_api_mcp.catalog.search import search_catalog

    catalog = load_catalog()
    results = search_catalog(catalog, "Germany CPI inflation", limit=3)
    ids = [r["operation_id"] for r in results]
    assert not ids[0].startswith("fixed_income_treasury_"), ids
    assert not ids[0].startswith("fred_"), ids


def test_country_tag_sweep_examples() -> None:
    """Representative pins from the verified sweep: the tagged national
    sources win their OWN country's queries."""
    from sugra_api_mcp.catalog.loader import load_catalog

    catalog = load_catalog()
    answer_row(catalog, "Sweden CPI", "scb_")
    answer_row(catalog, "Japan corporate filings EDINET", "edinet_")


def test_all_country_prefixes_cover_live_operations() -> None:
    """Both directions of drift are loud: every map entry matches at least
    one bundled operation (no phantom tags), and the measured single-country
    prefixes from the single-country sweep are all present."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES
    from sugra_api_mcp.catalog.loader import load_catalog

    catalog = load_catalog()
    ids = [e.operation_id for e in catalog.endpoints]
    for prefix in SOURCE_COUNTRY_PREFIXES:
        assert any(i.startswith(prefix) for i in ids), prefix
    for prefix, country in (("fixed_income_treasury_", "US"), ("scb_", "SE"),
                            ("edinet_", "JP"), ("data_gov_", "HK"),
                            ("fca_shorts_", "GB"), ("insee_", "FR"),
                            ("statistical_agencies_ssb_", "NO")):
        assert SOURCE_COUNTRY_PREFIXES.get(prefix) == country, prefix


def test_market_parameterized_cot_stays_untagged() -> None:
    """cot_index_traders takes a free market parameter over
    CFTC futures including globally-relevant commodities - the same class
    as its six sibling clusters the sweep refuted. No cot_ prefix may
    carry a country tag."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES

    assert not any(p.startswith("cot_") for p in SOURCE_COUNTRY_PREFIXES)


# ---- Regression pins: keyword-indexed everyday goods and country boost -----

_COMMODITY_KEYWORD_CANDIDATES = frozenset({
    "fred_series_series_id", "commodities_prices", "commodities_commodity_id",
    "futures_root_historical", "futures_root_curve", "futures_root_contracts",
    "futures_root_info",
})


@pytest.mark.parametrize("word", ["coffee", "cocoa", "sugar", "wheat", "gasoline"])
def test_everyday_commodity_words_find_their_series_endpoint(catalog, word: str) -> None:
    """These everyday-goods words appear nowhere in the operations' own
    path/summary/description - only in the x-sugra-keywords vendor extension.
    Before keyword indexing, every one of these queries returned nothing."""
    results = search_catalog(catalog, word, limit=5)
    assert results, f"{word!r} returned no candidates"
    top_ids = {r["operation_id"] for r in results}
    assert top_ids & _COMMODITY_KEYWORD_CANDIDATES, (
        f"{word!r} top-5 {sorted(top_ids)} missed every known commodity endpoint")
    # A commodity is no country's statistic: a world price a national source
    # carries (FRED's cocoa and gasoline series) answers it, so no of_any_country.
    answer_row(catalog, word, lambda row: f"keyword:{word}" in row["why"], rows=results)


def test_country_named_query_boosts_country_parameterized_endpoints(catalog) -> None:
    """'Portugal' alone matched almost nothing before this boost: the only
    prior hits were a handful of ILOSTAT operations whose parameter
    description happens to name Portugal as an example. A generic
    country-scoped endpoint whose OWN text never mentions Portugal at all -
    worldbank_country_overview takes a bare ISO country code and its spec
    text uses only 'US, CN, KZ, AZ, GE, UZ' as examples - must now surface
    too, and only the pattern:country->param boost can put it there."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries

    assert detect_query_countries("Portugal") == {"PT"}
    endpoint = catalog.get("worldbank_country_overview")
    haystack = " ".join(
        [endpoint.summary, endpoint.description]
        + [f"{p.description} {p.example or ''}" for p in endpoint.parameters]
    ).lower()
    assert "portugal" not in haystack, "fixture assumption broke: text now names Portugal"

    results = search_catalog(catalog, "Portugal", limit=200)
    ids = {r["operation_id"] for r in results}
    assert "worldbank_country_overview" in ids, (
        f"a country-parameterized endpoint with no textual Portugal mention "
        f"did not surface for a bare country-name query: {sorted(ids)[:10]}")
    hit = next(r for r in results if r["operation_id"] == "worldbank_country_overview")
    assert hit["why"] == ["pattern:country->param"], hit["why"]


def test_country_param_boost_fires_only_when_query_names_a_country() -> None:
    """The boost is additive and gated on query_countries alone - it must
    not fire for a country-parameterized endpoint when the query names no
    country, and its magnitude must be exactly COUNTRY_PARAM_BOOST."""
    from sugra_api_mcp.catalog.models import Endpoint, EndpointParameter
    from sugra_api_mcp.catalog.search import COUNTRY_PARAM_BOOST, _score

    endpoint = Endpoint(
        operation_id="generic_country_overview",
        method="GET",
        path="/x",
        summary="Country overview",
        toolset="macro",
        parameters=[EndpointParameter(name="country", location="query", required=True)],
    )
    kwargs = dict(
        boost_quotes_symbol=False, boost_markets_toolset=False,
        boost_symbol_input=False, boost_forex=False, boost_crypto=False,
        boost_us_macro=False, central_bank_prefixes=[],
    )
    score_without, why_without = _score(
        endpoint, ["overview"], {}, query_countries=set(), **kwargs)
    score_with, why_with = _score(
        endpoint, ["overview"], {}, query_countries={"PT"}, **kwargs)
    assert "pattern:country->param" not in why_without
    assert "pattern:country->param" in why_with
    assert score_with - score_without == COUNTRY_PARAM_BOOST


def test_country_param_boost_needs_the_topic_when_the_query_has_one() -> None:
    """'Portugal weather' asks about weather: a country-scoped endpoint that
    matches nothing but the country must not earn the boost, or every such
    endpoint becomes a candidate for every country query. One that matches
    the topic still does."""
    from sugra_api_mcp.catalog.models import Endpoint, EndpointParameter
    from sugra_api_mcp.catalog.search import COUNTRY_PARAM_BOOST, _score

    def endpoint(summary: str, description: str = "") -> Endpoint:
        return Endpoint(
            operation_id="generic_country_op", method="GET", path="/x",
            summary=summary, description=description, toolset="macro",
            parameters=[EndpointParameter(name="country", location="query", required=True)],
        )

    kwargs = dict(
        boost_quotes_symbol=False, boost_markets_toolset=False,
        boost_symbol_input=False, boost_forex=False, boost_crypto=False,
        boost_us_macro=False, central_bank_prefixes=[], query_countries={"PT"},
        country_terms=frozenset({"portugal"}),
    )
    off_topic_score, off_topic_why = _score(endpoint("Trade balance"), ["portugal", "weather"], {}, **kwargs)
    assert "pattern:country->param" not in off_topic_why
    assert off_topic_score == 0

    on_topic_score, on_topic_why = _score(endpoint("Weather by country"), ["portugal", "weather"], {}, **kwargs)
    assert "pattern:country->param" in on_topic_why
    assert on_topic_score == 3 + COUNTRY_PARAM_BOOST

    only_country_score, only_country_why = _score(endpoint("Trade balance"), ["portugal"], {}, **kwargs)
    assert only_country_why == ["pattern:country->param"]
    assert only_country_score == COUNTRY_PARAM_BOOST

    # Naming the country is not the topic, whatever field names it.
    _, names_country_why = _score(endpoint("Portugal trade balance"), ["portugal", "weather"], {}, **kwargs)
    assert "pattern:country->param" not in names_country_why

    # A topic match in the description alone is still a topic match.
    described_score, described_why = _score(
        endpoint("Trade balance", "Includes weather effects"), ["portugal", "weather"], {}, **kwargs)
    assert "pattern:country->param" in described_why
    assert described_score == 1 + COUNTRY_PARAM_BOOST


@pytest.mark.parametrize("query", [
    "Portugal weather", "Portugal GDP", "Sweden CPI", "Portuguese wine exports",
    "United Kingdom unemployment", "PT inflation",
])
def test_a_country_plus_topic_query_surfaces_nothing_on_the_country_alone(catalog, query: str) -> None:
    """Before the topic gate, each of these queries surfaced 80 to 100
    country-scoped endpoints whose only reason was the country boost. Every
    boosted result must now carry a reason for a word that is not the country
    (the reasons before the boost in `why` are never cut by its cap)."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries
    from sugra_api_mcp.catalog.search import _country_terms, _tokens

    fields = ("operation_id", "tag_toolset", "summary", "path", "params", "keyword", "description")
    country_words = _country_terms(query, _tokens(query), detect_query_countries(query))
    assert country_words
    results = search_catalog(catalog, query, limit=500)
    assert results
    for result in results:
        if "pattern:country->param" not in result["why"]:
            continue
        topic_reasons = []
        for reason in result["why"][:result["why"].index("pattern:country->param")]:
            kind, _, term = reason.partition(":")
            if kind == "alias" or (kind in fields and term not in country_words):
                topic_reasons.append(reason)
        assert topic_reasons, f"{query!r}: {result['operation_id']} boosted on the country alone: {result['why']}"


def test_country_terms_are_the_whole_name_of_a_named_country() -> None:
    from sugra_api_mcp.catalog.aliases import detect_query_countries
    from sugra_api_mcp.catalog.search import _country_terms

    query = "United Kingdom unemployment"
    terms = ["united", "kingdom", "unemployment"]
    assert _country_terms(query, terms, detect_query_countries(query)) == {"united", "kingdom"}
    assert _country_terms("unemployment", ["unemployment"], set()) == frozenset()


def test_endpoint_without_keywords_gets_no_keyword_boost() -> None:
    """An operation the API never annotated with x-sugra-keywords must score
    exactly as it did before keyword indexing existed - no keyword: reason
    may appear in its why list, and none of the query words this test uses
    are commodity words that could tempt some OTHER field into a spurious
    match."""
    from sugra_api_mcp.catalog.models import Endpoint
    from sugra_api_mcp.catalog.search import _score

    endpoint = Endpoint(
        operation_id="legacy_op", method="GET", path="/legacy",
        summary="Legacy widget summary", toolset="core",
    )
    assert endpoint.keywords == []
    score, why = _score(
        endpoint, ["widget"], {},
        boost_quotes_symbol=False, boost_markets_toolset=False,
        boost_symbol_input=False, boost_forex=False, boost_crypto=False,
        boost_us_macro=False, central_bank_prefixes=[], query_countries=set())
    assert not any(w.startswith("keyword:") for w in why), why
    # The only possible hit is the summary field (weight 3); no coverage
    # bonus applies for a single matched term.
    assert score == 3


# ---- Everyday names: currencies, benchmarks, waterways, ports ---------------
# People ask for "dollar to yen" or "ships through Suez", not for an
# operation_id. Before these names counted, each query below ranked an
# unrelated operation first on a shared word ("to", "in", "sea", "rates").

_SCORE_FLAGS = dict(
    boost_quotes_symbol=False, boost_markets_toolset=False,
    boost_symbol_input=False, boost_forex=False, boost_crypto=False,
    boost_us_macro=False, central_bank_prefixes=[], query_countries=set(),
)

EVERYDAY_NAME_TOP_1 = [
    ("dollar to yen exchange rate", "forex_convert"),
    ("How many Turkish lira for one US dollar", "forex_convert"),
    ("EUR/USD", "forex_convert"),
    ("usd to jpy", "forex_convert"),
    ("How much is 100 euros in dollars", "forex_convert"),
    ("euro exchange rate", "forex_rates"),
    ("Indian rupee rate", "forex_rates"),
    ("dollar to yen history", "forex_history"),
    ("EUR/USD history", "forex_history"),
    ("oil price today", "commodities_energy_petroleum"),
    ("oil price", "commodities_energy_petroleum"),
    ("Brent crude oil price", "commodities_energy_petroleum"),
    ("WTI crude oil price", "commodities_energy_petroleum"),
    ("Henry Hub natural gas", "commodities_energy_natural_gas"),
    ("European natural gas price TTF this winter", "commodities_commodity_id"),
    ("US crude oil inventory", "commodities_energy_petroleum_stocks"),
    ("are trucking freight rates going up in the US", "fred_series_series_id"),
    ("how many ships are going through the Suez Canal and Red Sea now",
     "maritime_chokepoints_activity"),
    ("Strait of Hormuz transits", "maritime_chokepoints_hormuz_transits"),
    ("Panama Canal transits", "maritime_chokepoints_panama_transits"),
    ("Malacca strait throughput", "maritime_chokepoints_malacca_throughput"),
    ("port congestion", "transport_ports_congestion"),
    ("how busy are ports", "transport_ports_congestion"),
    ("ship calls at Rotterdam", "transport_ports_congestion"),
    ("Rotterdam port", "transport_ports_congestion"),
    ("Finnish port calls", "transport_ports_port_calls"),
    # The FAO food prices answered first.
    ("rent prices", "real_estate_rents_geo_type"),
]


@pytest.mark.parametrize("query,expected", EVERYDAY_NAME_TOP_1)
def test_everyday_names_land_their_operation(catalog, query: str, expected: str) -> None:
    answer_row(catalog, query, expected)


# An exchange rate asked of no currency asks for every currency: "exchange
# rate" ranked Peru's sol against one currency first.
@pytest.mark.parametrize("query,expected", [
    ("exchange rate", "forex_rates"),
    ("exchange rates", "forex_rates"),
    ("currency exchange rate", "forex_rates"),
    ("foreign exchange rates", "forex_rates"),
    ("what is the exchange rate today", "forex_rates"),
    ("what's the exchange rate today", "forex_rates"),
    ("exchange rate for today", "forex_rates"),
    ("exchange rate history", "forex_history"),
    ("exchange rates since 2020", "forex_history"),
    ("exchange rate 2020", "forex_history"),
    ("exchange rates this week", "forex_history"),
    ("what were exchange rates in 2020", "forex_history"),
    ("what was the exchange rate in 2020", "forex_history"),
    ("world's exchange rates", "forex_rates"),
    # A date, a count before "ago" or after "last", and "yesterday" are periods.
    ("what was the exchange rate on 2020-01-01", "forex_history"),
    ("exchange rate 2020-01-01", "forex_history"),
    ("exchange rate on 1 March 2020", "forex_history"),
    ("exchange rate March 2020", "forex_history"),
    ("what were exchange rates 20 years ago", "forex_history"),
    ("exchange rates over the last 5 years", "forex_history"),
    ("exchange rate yesterday", "forex_history"),
])
def test_an_exchange_rate_of_no_currency_ranks_every_currency_first(
    catalog, query: str, expected: str,
) -> None:
    row = answer_row(catalog, query, of_any_country(catalog, _accepts(expected)))
    assert "name:exchange rates" in row["why"], row


@pytest.mark.parametrize("query,expected", [
    ("real effective exchange rate", "bis_fx_effective"),
    ("Peru exchange rate", "central_banks_bcrp_fx_currency"),
    ("Peru exchange rate yesterday", "central_banks_bcrp_fx_currency"),
    ("dollar to yen exchange rate", "forex_convert"),
    ("euro exchange rate", "forex_rates"),
])
def test_an_exchange_rate_that_names_more_keeps_its_answer(
    catalog, query: str, expected: str,
) -> None:
    results = search_catalog(catalog, query, limit=5)
    answer_row(catalog, query, expected, rows=results)
    assert not any(note == "name:exchange rates" for r in results for note in r["why"]), results


@pytest.mark.parametrize("query", [
    # What an exchange rate is, not what the rates are.
    "what is a currency exchange rate",
    "what is the exchange rate",
    "what was the exchange rate",
    "what's the exchange rate",
    # A number that is neither a year from 1900 to 2099 nor part of a period.
    "exchange rate in 1899",
    "exchange rate in 99",
    "exchange rates 5 years",
    "exchange rate on Monday",
    # A currency code in capitals names one currency.
    "ALL exchange rate",
])
def test_an_exchange_rate_question_that_asks_no_rates_names_no_panel(catalog, query: str) -> None:
    results = search_catalog(catalog, query, limit=5)
    assert not any(note == "name:exchange rates" for r in results for note in r["why"]), results


# A policy rate asked of no country asks for every central bank's: "policy
# rate" ranked eight operations of six national banks first.
@pytest.mark.parametrize("query", [
    "policy rate",
    "policy rates",
    "central bank rates",
    "central bank policy rates",
    "central bank interest rates",
    "the policy rate",
])
def test_a_policy_rate_of_no_country_ranks_every_central_bank_first(catalog, query: str) -> None:
    results = search_catalog(catalog, query, limit=5)
    # The rates by country follow, the answer once a country is named.
    row, _ = answer_rows(catalog, query, ("bis_cb_rates", "bis_cb_rates_country"),
                         rows=results, ordered=True)
    assert "name:central bank policy rates" in row["why"], row


@pytest.mark.parametrize("query", [
    # A bank, a country or any other word keeps its own answer.
    "Fed policy rate",
    "Canada policy rate",
    "policy rate history",
    "current policy rate",
    "interest rate",
    "interest rates",
    "mortgage interest rate",
])
def test_a_policy_rate_that_names_more_names_no_every_bank_panel(catalog, query: str) -> None:
    results = search_catalog(catalog, query, limit=5)
    assert not any(note == "name:central bank policy rates" for r in results for note in r["why"]), results


@pytest.mark.parametrize("query,expected_prefix", [
    # Futures have operations of their own, which carry the benchmark names.
    ("WTI crude oil futures", "futures_root_"),
    # "euro rates" also names the euro interest rates: no exchange-rate question.
    ("euro rates", "riksbank_euro_rates_"),
    # Crypto context keeps a conversion into dollars a crypto price.
    ("convert bitcoin to dollars", "onchain_bitcoin_price"),
])
def test_everyday_names_leave_narrower_questions_alone(
    catalog, query: str, expected_prefix: str,
) -> None:
    answer_row(catalog, query, lambda row: row["operation_id"].startswith(expected_prefix))


def test_an_exchange_rate_question_ranks_no_central_bank_of_another_country(catalog) -> None:
    """Before currencies counted, "dollar to yen exchange rate" ranked the
    central banks of Peru, South Africa, Argentina and Malaysia first."""
    results = search_catalog(catalog, "dollar to yen exchange rate", limit=5)
    answer_row(catalog, "dollar to yen exchange rate", "forex_", rows=results)
    national = [r["operation_id"] for r in results if _one_country(catalog.get(r["operation_id"]))]
    assert not national, [r["operation_id"] for r in results]


def test_container_shipping_question_ranks_no_filler_match(catalog) -> None:
    """No operation answers container freight rates, and the short-sale
    fails-to-deliver operation ranked first on the word "to" alone."""
    results = search_catalog(
        catalog, "how much does it cost to ship a container from China to Europe", limit=5)
    assert "short_side_fails_to_deliver" not in [r["operation_id"] for r in results]


def test_lowercase_two_letter_words_are_filler_and_capitals_stay(catalog) -> None:
    """"to", "up" and "in" ranked operations that matched nothing else. In
    capitals the same word is a country code or a ticker and still counts,
    and "us" names the United States as often as the pronoun."""
    from sugra_api_mcp.catalog.search import _TWO_LETTER_FILLER

    assert all(len(word) == 2 and word.islower() for word in _TWO_LETTER_FILLER)
    assert "us" not in _TWO_LETTER_FILLER

    def reason_words(query: str) -> set[str]:
        return {reason.rsplit(":", 1)[-1]
                for result in search_catalog(catalog, query, limit=50)
                for reason in result["why"]}

    trucking = reason_words("are trucking freight rates going up in the US")
    assert not trucking & {"up", "in"}, trucking
    assert "us" in trucking
    assert "to" not in reason_words("dollar to yen")
    assert "in" in reason_words("IN GDP")


@pytest.mark.parametrize("query,absent", [
    ("cotton price", "cot"),
    ("cryptocurrency exchange", "exchange rate"),
    ("environmental data", "air quality"),
    ("Iraqi oil exports", "air quality"),
])
def test_alias_phrases_match_whole_words_only(query: str, absent: str) -> None:
    from sugra_api_mcp.catalog.aliases import matching_aliases

    assert absent not in matching_aliases(query)


@pytest.mark.parametrize("query,present", [
    ("exchange rates", "exchange rate"),
    ("currency list", "exchange rate"),
    ("COT report", "cot"),
    ("air quality Beijing", "air quality"),
])
def test_alias_phrases_still_match_their_own_words(query: str, present: str) -> None:
    from sugra_api_mcp.catalog.aliases import matching_aliases

    assert present in matching_aliases(query)


@pytest.mark.parametrize("query,limit,absent", [
    ("inflation in Italy", 5, ("cboe_index_symbol", "fama_french_international_index")),
    ("rent prices", 3, ("cboe_index_symbol",)),
    ("rent prices in Austin", 3, ("cboe_index_symbol",)),
])
def test_the_index_of_an_alias_expansion_alone_lifts_no_index_quote(
    catalog, query: str, limit: int, absent: tuple[str, ...],
) -> None:
    """"inflation" expands to "consumer price index" and "rent" to a rent
    index; their "index" alone lifted the index quote, and for "inflation in
    Italy" the international factor index too, into these answers."""
    ids = [h["operation_id"] for h in search_catalog(catalog, query, limit=limit)]
    hits = set(absent) & set(ids)
    assert not hits, hits


@pytest.mark.parametrize("query", ["Japan CPI index", "S&P 500 index"])
def test_a_question_that_says_index_keeps_the_index_quote(catalog, query: str) -> None:
    ids = [h["operation_id"] for h in search_catalog(catalog, query, limit=5)]
    assert "cboe_index_symbol" in ids, ids


def test_one_word_of_a_longer_alias_expansion_alone_scores_only_when_asked() -> None:
    """"gdp" expands to "gross domestic product" and "national accounts"; the
    "product" of a dairy product sales report and the "national" of a
    national VAT table are no GDP, unless the question says the word itself.
    An operation that says "national" only in its description keeps it: the
    cross-country indicators panel lost its first answer to dozens of GDP
    questions without it."""
    from sugra_api_mcp.catalog.models import Endpoint
    from sugra_api_mcp.catalog.search import _expansion_terms, _profile

    dairy = _profile(Endpoint(operation_id="dairy_product_sales", method="GET",
                              path="/dairy", summary="Weekly dairy product sales", toolset=""))
    vat = _profile(Endpoint(operation_id="national_tax_vat_rates", method="GET",
                            path="/vat", summary="VAT rates", toolset=""))
    panel = _profile(Endpoint(operation_id="indicators_panel", method="GET", path="/panel",
                              summary="Indicators panel", toolset="",
                              description="Official national series."))
    gdp = _profile(Endpoint(operation_id="gdp_by_country", method="GET", path="/gdp",
                            summary="Gross domestic product by country", toolset=""))
    hicp = _profile(Endpoint(operation_id="stock_index_quote", method="GET", path="/q",
                             summary="Stock index quote", toolset=""))
    assert "product" not in _expansion_terms(dairy, "gross domestic product", ["gdp"])
    assert "product" in _expansion_terms(dairy, "gross domestic product", ["dairy", "product"])
    assert "national" not in _expansion_terms(vat, "national accounts", ["gdp"])
    assert "national" in _expansion_terms(panel, "national accounts", ["gdp"])
    assert _expansion_terms(gdp, "gross domestic product", ["gdp"]) == [
        "gross", "domestic", "product"]
    # "index" in the middle of an expansion scores alone, as it always did.
    assert "index" in _expansion_terms(hicp, "harmonised index of consumer prices", ["hicp"])


def test_a_word_of_gdp_alone_lifts_no_operation_above_its_answer(catalog) -> None:
    """The weekly dairy product sales report and the VAT table outside the EU
    tied the Penn World Table for "Venezuelan GDP" on "product" and "national"
    alone, and the tie-break put them first."""
    ids = [h["operation_id"] for h in search_catalog(catalog, "Venezuelan GDP", limit=5)]
    assert not {"commodities_agriculture_dairy_product_sales", "national_tax_vat_rates"} & set(ids), ids


@pytest.mark.parametrize("query", [
    "TTF gas price", "European natural gas price TTF this winter", "WTI crude oil price",
])
def test_commodity_benchmarks_are_not_tickers(query: str) -> None:
    assert detect_tickers(query) == []


@pytest.mark.parametrize("query,operation,name", [
    ("oil price today", "commodities_energy_petroleum", "oil price"),
    ("Brent crude", "commodities_energy_petroleum", "brent"),
    ("TTF gas price", "commodities_commodity_id", "ttf"),
    ("Henry Hub natural gas", "commodities_energy_natural_gas", "henry hub"),
    ("ships through Suez", "maritime_chokepoints_activity", "suez"),
    ("trucking freight rates", "fred_series_series_id", "trucking price"),
    ("truckload rates", "fred_series_series_id", "trucking price"),
    ("how much does trucking cost", "fred_series_series_id", "trucking price"),
    ("truck freight prices", "fred_series_series_id", "trucking price"),
    ("port congestion", "transport_ports_congestion", "port"),
])
def test_everyday_names_point_to_their_operation(query: str, operation: str, name: str) -> None:
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    assert detect_named_operations(query).operations.get(operation) == name


# Crude oil and the trucking price index are named only as the subject of a
# price word (PRICED_SUBJECTS): the price word follows the subject, or comes
# before it directly or through "of", "for" or "per", past qualifiers and, but
# before "oil" alone, places and grades; the subject's phrase then ends at a
# word such as a month, a place or a currency code. A subject joined to other
# list items by "and", "or" or "vs" or by a list mark is named by its own price
# or by the price of the whole list; crude oil whose phrase goes on past its
# price keeps the names it had before the rule. The near misses, in both word
# orders, put trucking before another noun, another oil inside the subject, a
# word that claims the price before it, a traded instrument after it or a list
# item that makes it another product or a company.
_OIL = "commodities_energy_petroleum"
_TRUCKING = "fred_series_series_id"

PRICED_SUBJECT_NAMED = [
    ("crude oil price", _OIL),
    ("WTI", _OIL),
    ("crude price", _OIL),
    ("price of crude", _OIL),
    ("price of crude oil", _OIL),
    ("crude oil spot price", _OIL),
    ("oil barrel price", _OIL),
    ("price of oil per barrel", _OIL),
    ("oil prices of the 1970s", _OIL),
    ("what's the price of oil", _OIL),
    ("why is the price of oil going up", _OIL),
    ("price of oil and gas", _OIL),
    ("palm oil vs crude oil price", _OIL),
    ("price of crude vs palm oil", _OIL),
    ("Russian oil price", _OIL),
    ("US price of crude", _OIL),
    ("oil price Germany", _OIL),
    ("price of oil Germany", _OIL),
    ("light sweet crude oil price", _OIL),
    ("price of Russian crude", _OIL),
    ("price of light sweet crude oil", _OIL),
    ("price of spot crude", _OIL),
    ("spot crude price", _OIL),
    ("price of a barrel of oil", _OIL),
    ("price of a barrel of oil, today", _OIL),
    ("price per barrel of crude", _OIL),
    ("oil price per barrel", _OIL),
    ("oil's price", _OIL),
    ("price of Venezuelan crude", _OIL),
    ("Venezuelan oil price", _OIL),
    # A demonym that names a country keeps naming an origin of the oil.
    ("Iraqi oil price", _OIL),
    ("Kuwaiti oil price", _OIL),
    ("Angolan oil price", _OIL),
    ("price of Libyan crude", _OIL),
    ("Iranian crude oil price", _OIL),
    ("annual price of oil", _OIL),
    ("price of United States crude oil", _OIL),
    ("price of U.S. crude", _OIL),
    ("U.S. crude oil price", _OIL),
    ("price of North Sea crude", _OIL),
    ("price of West Texas Intermediate crude", _OIL),
    ("West Texas Intermediate crude price", _OIL),
    ("gold and oil prices", _OIL),
    ("palm oil and crude oil prices", _OIL),
    ("OPEC price of oil", _OIL),
    ("OPEC oil price", _OIL),
    ("what affects oil prices", _OIL),
    ("what drives oil prices", _OIL),
    ("price of Saudi Arabian crude oil", _OIL),
    ("Saudi Arabian oil price", _OIL),
    ("price of Moroccan crude oil", _OIL),
    ("price of the world's oil", _OIL),
    ("synthetic crude price", _OIL),
    ("live oil price", _OIL),
    ("yesterday's oil price", _OIL),
    ("price of oil yesterday", _OIL),
    ("price of oil March 2020", _OIL),
    ("price of crude Texas", _OIL),
    ("price of oil EIA", _OIL),
    ("USD price of oil", _OIL),
    ("price of crude oil USD per barrel", _OIL),
    ("European oil prices", _OIL),
    ("price of European crude", _OIL),
    ("Middle East oil prices", _OIL),
    ("price of Middle East crude", _OIL),
    ("EIA oil price", _OIL),
    ("war oil prices", _OIL),
    ("truckload cost", _TRUCKING),
    ("cost per truckload", _TRUCKING),
    ("price per truckload", _TRUCKING),
    ("rates for truckload freight", _TRUCKING),
    ("freight rates for trucking", _TRUCKING),
    ("truckload spot rates", _TRUCKING),
    ("trucking PPI", _TRUCKING),
    ("producer price index for trucking", _TRUCKING),
    ("trucking producer price index", _TRUCKING),
    ("price of long distance trucking", _TRUCKING),
    ("is the price of trucking going up", _TRUCKING),
    ("average cost of trucking", _TRUCKING),
    ("cost of trucking goods from Chicago to Dallas", _TRUCKING),
    ("cost of trucking March 2020", _TRUCKING),
    ("truck freight rate per mile", _TRUCKING),
    ("trucking rates in Texas", _TRUCKING),
    ("less than truckload rates", _TRUCKING),
    ("long-haul trucking rates", _TRUCKING),
    ("rates for spot trucking", _TRUCKING),
    ("spot trucking rates", _TRUCKING),
    ("price of refrigerated trucking", _TRUCKING),
    ("refrigerated trucking price", _TRUCKING),
    ("rates for flatbed trucking", _TRUCKING),
    ("rates for flatbed trucking, Texas", _TRUCKING),
    ("flatbed trucking rates", _TRUCKING),
    ("trucking and rail freight rates", _TRUCKING),
    ("price index of trucking", _TRUCKING),
    ("PPI trucking", _TRUCKING),
    # The words of the name score for the named operation alone: "history"
    # and "predict" matched the prediction-market operations' own names, and
    # a repeated "price" the operations named after it.
    ("price history of oil", _OIL),
    ("oil price history", _OIL),
    ("predict the price of oil", _OIL),
    ("price of oil vs price of gold", _OIL),
]

# Named in either word order, though another operation ranks first: natural
# gas is named beside oil, and inflation has operations of its own.
PRICED_SUBJECT_NAMED_BESIDE_OTHERS = [
    ("price of oil and natural gas", _OIL),
    ("how does the price of oil affect inflation", _OIL),
]

PRICED_SUBJECT_NOT_NAMED = [
    # Trucking beside another subject, with or without a price word.
    ("trucking stocks", _TRUCKING),
    ("trucking accidents", _TRUCKING),
    ("trucking jobs", _TRUCKING),
    ("trucking companies", _TRUCKING),
    ("trucking stock price", _TRUCKING),
    ("stock price of trucking companies", _TRUCKING),
    ("price of trucking stocks", _TRUCKING),
    ("trucking index fund", _TRUCKING),
    ("cost of trucking accidents", _TRUCKING),
    ("cost of trucking school", _TRUCKING),
    ("price of trucking permits", _TRUCKING),
    ("insurance cost of trucking", _TRUCKING),
    ("environmental cost of trucking", _TRUCKING),
    ("accident rate of trucking", _TRUCKING),
    ("injury rate for trucking", _TRUCKING),
    ("rate of trucking accidents", _TRUCKING),
    ("trucking rate of growth", _TRUCKING),
    ("truckload price of corn", _TRUCKING),
    ("price per truckload of apples", _TRUCKING),
    ("a truckload of apples", _TRUCKING),
    # Freight alone also goes by sea, air and rail; a truck alone is a vehicle.
    ("freight cost per mile", _TRUCKING),
    ("container freight rates", _TRUCKING),
    ("truck prices", _TRUCKING),
    # Another oil in any word order, crude another commodity.
    ("palm oil crude price", _OIL),
    ("crude palm oil futures", _OIL),
    ("crude palm oil price", _OIL),
    ("price of crude palm oil", _OIL),
    ("palm crude price", _OIL),
    ("price of oil palm", _OIL),
    ("heating oil price", _OIL),
    ("oil price ETF", _OIL),
    ("crude steel price", _OIL),
    ("crude prices for palm oil", _OIL),
    ("palm oil price of crude", _OIL),
    ("palm oil price crude", _OIL),
    ("price of shipping oil", _OIL),
    # A word between the price and "oil" that is no grade, place or qualifier
    # may name another oil.
    ("price of car oil", _OIL),
    ("price of beard oil", _OIL),
    ("price of lemon oil", _OIL),
    ("price of synthetic oil", _OIL),
    ("price of base oil", _OIL),
    ("price of furnace oil", _OIL),
    ("price of cutting oil", _OIL),
    ("price of gas oil", _OIL),
    # A place before "oil" alone may name another oil: Moroccan oil is argan
    # oil, Italian oil olive oil.
    ("price of Moroccan oil", _OIL),
    ("price of Italian oil", _OIL),
    # A company, a traded instrument or another subject the price belongs to,
    # also beside a subject joined to another word.
    ("oil and gas company prices", _OIL),
    ("oil and the price of gold", _OIL),
    ("oil price per share", _OIL),
    ("price of oil per share", _OIL),
    ("price of oil index fund", _OIL),
    ("oil price index fund", _OIL),
    ("price of oil ETF", _OIL),
    ("oil and gas ETF prices", _OIL),
    ("oil price options", _OIL),
    ("price of oil options", _OIL),
    ("oil and gas stock prices", _OIL),
    ("price of oil and gas stocks", _OIL),
    ("trucking and logistics stock prices", _TRUCKING),
    ("price of oil and gas companies", _OIL),
    ("price of oil and gas ETF", _OIL),
    ("price of trucking and logistics stocks", _TRUCKING),
    # Oil and vinegar is a dressing.
    ("price of oil and vinegar", _OIL),
    ("vinegar and oil prices", _OIL),
    ("trucking rate per share", _TRUCKING),
    ("price of trucking per share", _TRUCKING),
    ("price of trucking index fund", _TRUCKING),
    ("trucking price index fund", _TRUCKING),
    ("truckload price of the corn", _TRUCKING),
    ("accident rate for trucking", _TRUCKING),
    ("trucking accident rate", _TRUCKING),
    ("trucking insurance cost", _TRUCKING),
]


@pytest.mark.parametrize("query,operation", PRICED_SUBJECT_NAMED)
def test_a_priced_subject_names_its_operation_first(
    catalog, query: str, operation: str,
) -> None:
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    assert operation in detect_named_operations(query).operations
    answer_row(catalog, query, operation)


@pytest.mark.parametrize("query,operation", PRICED_SUBJECT_NAMED_BESIDE_OTHERS)
def test_a_priced_subject_is_named_beside_other_words(query: str, operation: str) -> None:
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    assert operation in detect_named_operations(query).operations


def test_natural_gas_named_beside_oil_ranks_first(catalog) -> None:
    """Its own words still score for the gas operation: only the words of
    the oil's name score for the oil operation alone."""
    query = "price of oil and natural gas"
    results = search_catalog(catalog, query, limit=5)
    # The gas operation is the question's own answer and may stand above the
    # oil; no other US operation above the oil is waived by its country.
    answer_rows(catalog, query, ("commodities_energy_natural_gas", _OIL),
                rows=results, ordered=True)


def test_the_words_of_a_name_score_for_the_named_operation_alone() -> None:
    from sugra_api_mcp.catalog.models import Endpoint
    from sugra_api_mcp.catalog.search import _score

    endpoint = Endpoint(operation_id="widget_price_history", method="GET", path="/x",
                        summary="Price history", toolset="markets")
    terms = ["oil", "price", "history"]
    _, why = _score(endpoint, terms, {}, named_words=frozenset({"oil", "price"}), **_SCORE_FLAGS)
    assert "summary:price" not in why and "summary:history" in why, why
    _, why = _score(endpoint, terms, {}, named_words=frozenset({"oil", "price"}),
                    own_named_words=frozenset({"oil", "price"}),
                    named_operations={"widget_price_history": "oil price"}, **_SCORE_FLAGS)
    assert "summary:price" in why, why


@pytest.mark.parametrize("query,operation", PRICED_SUBJECT_NOT_NAMED)
def test_a_near_miss_names_no_priced_subject(catalog, query: str, operation: str) -> None:
    """FRED holds the producer price index of general freight trucking and the
    petroleum operation crude oil spot prices; neither answers jobs,
    accidents, companies, stocks, funds, options, another oil or another crude
    commodity."""
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    assert operation not in detect_named_operations(query).operations
    results = search_catalog(catalog, query, limit=1)
    assert not results or results[0]["operation_id"] != operation, results


@pytest.mark.parametrize("query,operation,name", [
    # A price of its own.
    ("gold price and oil price", _OIL, "oil price"),
    ("gas price or oil price", _OIL, "oil price"),
    ("coffee price and crude price", _OIL, "oil price"),
    ("house and oil price", _OIL, "oil price"),
    ("price of oil and house", _OIL, "oil price"),
    ("price of house and oil price", _OIL, "oil price"),
    ("price of oil and house price", _OIL, "oil price"),
    ("price of oil and the dollar", _OIL, "oil price"),
    ("rail rates and trucking rates", _TRUCKING, "trucking price"),
    ("rail rates and trucking cost", _TRUCKING, "trucking price"),
    ("cost of trucking and rail", _TRUCKING, "trucking price"),
    ("gold, crude price", _OIL, "oil price"),
    ("rail rates, trucking cost", _TRUCKING, "trucking price"),
    # A pair item with a price of its own claims nothing.
    ("vinegar price and oil price", _OIL, "oil price"),
    ("vinegar prices and oil prices", _OIL, "oil price"),
    ("oil price and vinegar price", _OIL, "oil price"),
    ("oil prices and vinegar prices", _OIL, "oil price"),
    ("price of oil and vinegar price", _OIL, "oil price"),
    ("prices of oil and vinegar prices", _OIL, "oil price"),
    ("price of oil, salt and vinegar price", _OIL, "oil price"),
    # The price of the whole list, before it or after it.
    ("oil and gas prices", _OIL, "oil price"),
    ("oil and natural gas prices", _OIL, "oil price"),
    ("crude oil and palm oil prices", _OIL, "oil price"),
    ("oil, gas and coal prices", _OIL, "oil price"),
    ("trucking and rail freight rates", _TRUCKING, "trucking price"),
    ("trucking & rail freight rates", _TRUCKING, "trucking price"),
    ("price of gold and oil", _OIL, "oil price"),
    ("price of palm oil and crude oil", _OIL, "oil price"),
    ("price of gold, oil", _OIL, "oil price"),
    ("price of gold, silver and oil", _OIL, "oil price"),
    ("rates of rail freight, trucking", _TRUCKING, "trucking price"),
    # A list item that makes the subject another product or a company's.
    ("oil and gas company prices", _OIL, None),
    ("oil and gas ETF prices", _OIL, None),
    ("price of oil and gas companies", _OIL, None),
    ("price of oil and gas ETF", _OIL, None),
    ("trucking and logistics stock prices", _TRUCKING, None),
    ("price of trucking and logistics stocks", _TRUCKING, None),
    ("price of oil and vinegar", _OIL, None),
    ("oil and vinegar prices", _OIL, None),
    ("vinegar and oil prices", _OIL, None),
    ("price of vinegar and oil", _OIL, None),
    ("oil, salt and vinegar prices", _OIL, None),
    ("price of vinegar, salt and oil", _OIL, None),
    ("price of oil, gas and coal companies", _OIL, None),
    ("oil and the price of gold", _OIL, None),
    # Each run reads its own list.
    ("gold and crude outlook; price of a barrel of oil", _OIL, "oil price"),
    ("oil and vinegar; price of oil paintings", _OIL, "price of oil"),
])
def test_a_joined_priced_subject_reads_its_list(
    query: str, operation: str, name: str | None,
) -> None:
    """A subject joined to other list items by "and", "or" or "vs" or by a
    list mark is named by a price of its own or by the price that precedes or
    follows the whole list, unless an item makes it another product or names
    a company or an instrument it modifies."""
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    assert detect_named_operations(query).operations.get(operation) == name


@pytest.mark.parametrize("query,words", [
    ("price of gold and oil", {"price", "of", "oil"}),
    ("price of gold, silver and oil", {"price", "of", "oil"}),
    ("rates of rail freight, trucking", {"rates", "of", "trucking"}),
    ("oil and gas prices", {"oil", "prices"}),
])
def test_a_list_price_leaves_the_other_items_their_words(query: str, words: set[str]) -> None:
    """A subject named by the price of its list holds the price and its own
    run, never the words of the other items, which keep their own score."""
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    named = detect_named_operations(query)
    assert set().union(*named.operation_words.values()) == words


@pytest.mark.parametrize("query,name", [
    ("price of oil California", "price of oil"),
    ("price of oil Bloomberg", "price of oil"),
    ("price of oil Gulf Coast", "price of oil"),
    ("price of crude Texas refineries", "price of crude"),
    ("oil price of California", "oil price"),
    ("price of oil change", "price of oil"),
    ("price of oil paintings", "price of oil"),
    ("price of crude steel", "price of crude"),
    ("price of a barrel of oil California", None),
    ("price of oil ETF", None),
])
def test_crude_oil_past_its_phrase_keeps_its_names(query: str, name: str | None) -> None:
    """Crude oil whose phrase goes on past the words its price reaches, after
    the subject or after the price's "of", is named only by its names in
    NAMED_OPERATIONS, as before the price rule; a traded instrument there
    still claims the price."""
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    assert detect_named_operations(query).operations.get(_OIL) == name


@pytest.mark.parametrize("query", [
    "price of oil California", "price of oil Bloomberg", "price of oil Gulf Coast",
    "price of crude Texas refineries", "oil price of California",
])
def test_crude_oil_past_its_phrase_ranks_first(catalog, query: str) -> None:
    """Crude oil has no catalog keywords of its own: only its name ranks the
    petroleum operation first."""
    answer_row(catalog, query, _OIL)


@pytest.mark.parametrize("query,operation", [
    ("price of oil, gold and silver", _OIL),
    ("price of oil/gas", _OIL),
    ("price of gold, price of oil", _OIL),
    ("price of a barrel of oil, today", _OIL),
    ("cost of trucking, rail and air freight", _TRUCKING),
])
def test_a_list_mark_after_a_priced_subject_ends_its_phrase(query: str, operation: str) -> None:
    """A list mark after a subject whose price precedes it ends the subject's
    phrase as the end of the query does, so its price names it."""
    from sugra_api_mcp.catalog.aliases import PRICED_SUBJECTS, detect_named_operations

    label = next(subject.label for subject in PRICED_SUBJECTS if subject.operation == operation)
    assert detect_named_operations(query).operations.get(operation) == label


def test_priced_subject_words_keep_apart() -> None:
    """A word that ends a phrase among the words of other subjects would read
    "price of oil rose" as another oil; "of" ending a phrase would read "a
    truckload of apples" as trucking; a conjunction that ended no phrase would
    leave "gold and price of oil" unnamed; a grade among the words of other
    subjects would both keep and break the subject; a modified head that is no
    head would let no place or grade precede the subject."""
    from sugra_api_mcp.catalog.aliases import (
        _CONJUNCTIONS,
        _PHRASE_ENDS,
        _PRICE_LEADS,
        PRICED_SUBJECTS,
    )

    assert "of" not in _PRICE_LEADS
    assert _CONJUNCTIONS <= _PHRASE_ENDS
    for subject in PRICED_SUBJECTS:
        assert not subject.words & subject.others, subject.label
        assert not subject.others & _PRICE_LEADS, subject.label
        assert not subject.modifiers & subject.others, subject.label
        assert all(set(head.split()) <= subject.words for head in subject.heads), subject.label
        assert set(subject.modified_heads) <= set(subject.heads), subject.label


@pytest.mark.parametrize("query", [
    "crude oil", "crude oil pipelines",
    "Brent inventories", "WTI crude oil futures", "TTF futures", "European gas storage",
    "US crude oil inventory",
])
def test_no_price_name_without_a_spot_price_question(query: str) -> None:
    """"crude oil" alone also asks about pipelines and stocks; futures, stocks
    and output have operations of their own."""
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    operations = detect_named_operations(query).operations
    assert not [op for op in operations if op.startswith("commodities_")], operations


def test_a_named_port_asks_for_port_activity_in_its_country() -> None:
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    named = detect_named_operations("ship calls at Rotterdam")
    assert named.operations == {"transport_ports_congestion": "rotterdam"}
    assert named.countries == {"NL"}
    assert named.words == {"rotterdam"}


@pytest.mark.parametrize("query", [
    "weather in Rotterdam", "traffic congestion in Los Angeles", "busy airports",
    "hotels in Dubai",
])
def test_a_city_without_a_shipping_cue_names_no_port(query: str) -> None:
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    assert detect_named_operations(query).operations == {}


def test_a_named_port_steps_the_single_country_port_source_down(catalog) -> None:
    """Fintraffic Portnet covers Finnish ports only; untagged, it ranked
    first for ship calls at Rotterdam."""
    from sugra_api_mcp.catalog.search import WRONG_COUNTRY_PENALTY, _score

    endpoint = catalog.get("transport_ports_port_calls")
    plain, _ = _score(endpoint, ["port", "calls"], {}, **_SCORE_FLAGS)
    stepped, _ = _score(endpoint, ["port", "calls"], {}, penalty_countries={"NL"}, **_SCORE_FLAGS)
    assert plain - stepped == WRONG_COUNTRY_PENALTY
    # `why` keeps six reasons; with no word matched the penalty is the only one.
    _, why = _score(endpoint, [], {}, penalty_countries={"NL"}, **_SCORE_FLAGS)
    assert why == ["geo-mismatch:FI"]


@pytest.mark.parametrize("query,currencies,pair,over_time", [
    ("dollar to yen", ("USD", "JPY"), True, False),
    ("How many Turkish lira for one US dollar", ("TRY", "USD"), True, False),
    ("EUR/USD", ("EUR", "USD"), True, False),
    ("usd to jpy", ("USD", "JPY"), True, False),
    ("How much is 100 euros in dollars", ("EUR", "USD"), True, False),
    ("euro exchange rate", ("EUR",), False, False),
    ("Indian rupee rate", ("INR",), False, False),
    ("dollar to yen history", ("USD", "JPY"), True, True),
    ("Japanese yen exchange rate history", ("JPY",), False, True),
])
def test_detect_fx_request(
    query: str, currencies: tuple[str, ...], pair: bool, over_time: bool,
) -> None:
    from sugra_api_mcp.catalog.aliases import detect_fx_request

    fx = detect_fx_request(query)
    assert fx is not None
    assert (fx.currencies, fx.pair, fx.over_time) == (currencies, pair, over_time)


@pytest.mark.parametrize("query", [
    "price of coffee per pound in dollars",
    "how much is a pound of beef in euros",
    "coffee price in dollars",
    "dollar and euro",
    "euro rates",
    "try again later",
])
def test_detect_fx_request_asks_nothing_without_a_rate_question(query: str) -> None:
    from sugra_api_mcp.catalog.aliases import detect_fx_request

    assert detect_fx_request(query) is None


def test_fx_request_names_its_words_and_issuers() -> None:
    from sugra_api_mcp.catalog.aliases import detect_fx_request

    fx = detect_fx_request("dollar to yen")
    assert fx is not None
    assert fx.words == {"dollar", "yen"}
    assert fx.issuer_countries == {"US", "JP"}


@pytest.mark.parametrize("query,currency", [
    ("Mexican peso", "MXN"),
    ("yen", "JPY"),
    ("Indian rupee", "INR"),
    ("British pound", "GBP"),
    ("the dollar today", "USD"),
])
def test_a_currency_named_alone_asks_for_its_rate(catalog, query: str, currency: str) -> None:
    """"Mexican peso" found no operation at all, and "yen" the futures."""
    from sugra_api_mcp.catalog.aliases import detect_fx_request

    fx = detect_fx_request(query)
    assert fx is not None and fx.alone and fx.currencies == (currency,)
    answer_row(catalog, query, "forex_rates")


@pytest.mark.parametrize("query", ["euro exchange rate", "dollar to yen"])
def test_a_rate_question_is_no_currency_named_alone(query: str) -> None:
    from sugra_api_mcp.catalog.aliases import detect_fx_request

    fx = detect_fx_request(query)
    assert fx is not None and not fx.alone


_CRYPTO_PREFIXES = ("crypto_", "onchain_", "mempool_")


@pytest.mark.parametrize("query,expected", [
    ("peruvian sol to dollar", "forex_convert"),
    ("Peruvian sol to USD", "forex_convert"),
    ("convert peruvian sol to euro", "forex_convert"),
    ("Peruvian sol", "forex_rates"),
])
def test_the_peruvian_sol_is_no_crypto_token(catalog, query: str, expected: str) -> None:
    """"peruvian sol to dollar" found the Solana token."""
    results = search_catalog(catalog, query, limit=3)
    ids = [hit["operation_id"] for hit in results]
    answer_row(catalog, query, expected, rows=results)
    assert not any(op.startswith(_CRYPTO_PREFIXES) for op in ids), ids


@pytest.mark.parametrize("query", ["sol usd", "sol to usd", "SOL price", "peruvian sol vs bitcoin"])
def test_a_bare_sol_stays_the_solana_token(catalog, query: str) -> None:
    answer_row(catalog, query, _CRYPTO_PREFIXES)


def test_every_detectable_currency_has_an_issuer() -> None:
    from sugra_api_mcp.catalog.aliases import _CURRENCY_ISSUERS, _KNOWN_CURRENCIES, CURRENCY_NAMES

    codes = set(CURRENCY_NAMES.values()) | _KNOWN_CURRENCIES
    assert codes <= set(_CURRENCY_ISSUERS), sorted(codes - set(_CURRENCY_ISSUERS))


def test_every_named_target_is_a_bundled_operation(catalog) -> None:
    """A renamed or removed operation would silently disarm the name that
    points to it; fail loudly instead, like the country-prefix map."""
    import re

    from sugra_api_mcp.catalog.aliases import (
        CENTRAL_BANK_POLICY_RATES,
        COMPOUND_NAMED_OPERATIONS,
        FX_CONVERT_OPERATION,
        NAMED_OPERATIONS,
        NAMED_PLACES,
        OPERATION_INPUT_WORDS,
        PORT_OPERATIONS,
        TOPIC_DEFAULT_OPERATIONS,
        US_WEATHER_OPERATION,
        WEATHER_FORECAST_OPERATION,
        WEATHER_HISTORY_OPERATION,
    )

    ids = {endpoint.operation_id for endpoint in catalog.endpoints}
    targets = {op for ops in NAMED_OPERATIONS.values() for op in ops}
    targets |= {*PORT_OPERATIONS, FX_CONVERT_OPERATION, *TOPIC_DEFAULT_OPERATIONS.values()}
    targets |= {WEATHER_FORECAST_OPERATION, WEATHER_HISTORY_OPERATION, US_WEATHER_OPERATION}
    targets |= {*CENTRAL_BANK_POLICY_RATES.values(), *OPERATION_INPUT_WORDS}
    assert targets <= ids, f"names pointing to no bundled operation: {sorted(targets - ids)}"
    dead = [prefix for prefix in COMPOUND_NAMED_OPERATIONS
            if not any(op.startswith(prefix) for op in ids)]
    assert not dead, f"compound prefixes matching no bundled operation: {dead}"
    for heads, tails in COMPOUND_NAMED_OPERATIONS.values():
        assert heads and tails and all(
            re.fullmatch(r"[a-z0-9]+", word) for word in (*heads, *tails)), (heads, tails)
    assert set(NAMED_PLACES) <= set(NAMED_OPERATIONS)


# ---- Weather: the topic default and the space-weather compound ---------------

WEATHER_TOP_1 = [
    ("Paris weather", "v2_weather_forecast"),
    ("weather in Paris", "v2_weather_forecast"),
    ("weather in Rotterdam", "v2_weather_forecast"),
    ("weather today", "v2_weather_forecast"),
    ("weather forecast Paris", "v2_weather_forecast"),
    ("weather history in London", "v2_weather_history"),
    ("weather alerts in Texas", "weather_us_alerts"),
    ("Hong Kong weather", "data_gov_hk_hko_current_weather"),
    ("space weather alerts", "space_weather_alerts"),
    ("Kp index", "space_weather_kp_index"),
    # Everyday words: the Hong Kong Observatory ("current"), NOAA water
    # temperature, a climate projection, the forecast's past_days parameter and
    # a deprecated operation's "New York" example answered these first.
    ("current weather in Berlin", "v2_weather_forecast"),
    ("current weather in berlin", "v2_weather_forecast"),
    ("temperature in Dubai", "v2_weather_forecast"),
    ("will it rain in Rome tomorrow", "v2_weather_forecast"),
    ("is it raining in London", "v2_weather_forecast"),
    ("weather in New York", "v2_weather_forecast"),
    ("past weather in London", "v2_weather_history"),
    # A past season: "last" read alone found the Polish central bank's last
    # exchange rate and NOAA water temperature first.
    ("Phoenix temperature last summer", "v2_weather_history"),
    ("rain in London last winter", "v2_weather_history"),
    ("weather in USA", "weather_us_forecast"),
    ("temperature in US", "weather_us_forecast"),
    ("sea level forecast", "weather_marine_sea_level"),
    ("Weather Station Observations", "weather_nws_station_station_id_observations"),
    # The storm's everyday names and a temperature anomaly: a mining-cost
    # chart, the tsunami hazards and NOAA water temperature answered first.
    ("hurricane damage cost", "hazards_tropical_cyclones"),
    ("hurricane warning puerto rico", "hazards_tropical_cyclones"),
    ("typhoon warning guam", "hazards_tropical_cyclones"),
    ("global temperature anomaly", "climate_historical"),
]


@pytest.mark.parametrize("query,expected", WEATHER_TOP_1)
def test_weather_questions_land_their_operation(catalog, query: str, expected: str) -> None:
    answer_row(catalog, query, expected)


def test_space_weather_still_answers_space_weather(catalog) -> None:
    top_3 = [r["operation_id"] for r in search_catalog(catalog, "space weather", limit=3)]
    assert all(op.startswith("space_weather_") for op in top_3), top_3


def test_equal_scores_put_the_topic_default_operation_first() -> None:
    """The word "weather" alone scores nine operations equally, and the
    operation_id order put the Hong Kong Observatory first for Paris. "Paris
    weather" now names the forecast outright; a question that names nothing
    ("weather data") still ties."""
    from sugra_api_mcp.catalog.aliases import topic_default_operations
    from sugra_api_mcp.catalog.models import Catalog, Endpoint

    def endpoint(operation_id: str) -> Endpoint:
        return Endpoint(operation_id=operation_id, method="GET", path="/x",
                        summary="Weather report", toolset="environment")

    two = Catalog(source="test", endpoints=[endpoint("a_weather"), endpoint("v2_weather_forecast")])
    ranked = [(r["operation_id"], r["score"]) for r in search_catalog(two, "weather data", limit=5)]
    assert [op for op, _ in ranked] == ["v2_weather_forecast", "a_weather"]
    assert ranked[0][1] == ranked[1][1]
    # Without the topic word the tie stays in operation_id order.
    ranked = [r["operation_id"] for r in search_catalog(two, "report", limit=5)]
    assert ranked == ["a_weather", "v2_weather_forecast"]

    assert topic_default_operations("Weather in Paris") == {"v2_weather_forecast"}
    assert topic_default_operations("whether it rains") == frozenset()


def test_a_foreign_euro_area_operation_never_sets_the_wrong_country_floor() -> None:
    """The floor foreign operations are clamped to counted an ECB operation
    as answering, so on a question about Japan its own low score became the
    floor and pulled a national source with a higher score down to a tie
    with it. Both already rank below the operation that answers."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint, EndpointParameter

    def endpoint(operation_id: str, path: str, *, country: bool = False) -> Endpoint:
        params = [EndpointParameter(name="country", location="query", required=True)] if country else []
        return Endpoint(operation_id=operation_id, method="GET", path=path, summary="Widget output",
                        description="Widget output", toolset="macro", parameters=params)

    widgets = Catalog(source="test", endpoints=[
        endpoint("profile_widget", "/x", country=True),
        endpoint("ecb_widget_output", "/widget/output"),
        endpoint("statcan_widget_output", "/widget/output/series"),
    ])
    results = search_catalog(widgets, "Japan widget output series", limit=5)
    assert [r["operation_id"] for r in results] == [
        "profile_widget", "statcan_widget_output", "ecb_widget_output"]
    assert results[1]["score"] > results[2]["score"]


def test_a_compound_named_operation_answers_its_last_word_only_beside_its_first() -> None:
    """"space weather" is solar activity: an operation named for it must not
    answer the weather in Paris, and must still answer space weather."""
    from sugra_api_mcp.catalog.models import Endpoint
    from sugra_api_mcp.catalog.search import _score

    def endpoint(operation_id: str) -> Endpoint:
        return Endpoint(operation_id=operation_id, method="GET", path="/x",
                        summary="Space weather scales", toolset="environment")

    space = endpoint("space_weather_widget")
    assert _score(space, ["paris", "weather"], {}, **_SCORE_FLAGS) == (0, [])
    _, why = _score(space, ["space", "weather"], {}, **_SCORE_FLAGS)
    assert {"summary:space", "summary:weather"} <= set(why), why
    # Only the compound's operations go quiet on the word.
    _, why = _score(endpoint("v2_weather_widget"), ["paris", "weather"], {}, **_SCORE_FLAGS)
    assert "summary:weather" in why


@pytest.mark.parametrize("statistic", ["GDP", "inflation", "CPI"])
def test_french_names_france_not_the_fama_french_data(catalog, statistic) -> None:
    """Fama-French is two people's names: "French GDP" asks what "France GDP"
    asks, and no Fama-French dataset scores on the word "French"."""
    rows = search_catalog(catalog, f"French {statistic}", limit=400)
    france = search_catalog(catalog, f"France {statistic}", limit=1)
    assert rows[0]["operation_id"] == france[0]["operation_id"], (rows[:3], france)
    on_the_name = [r["operation_id"] for r in rows
                   if r["operation_id"].startswith("fama_french_")
                   and any(w.endswith(":french") for w in r["why"])]
    assert not on_the_name, on_the_name


@pytest.mark.parametrize("query", ["Fama French factors", "Ken French data library"])
def test_the_fama_french_data_still_answers_its_own_name(catalog, query) -> None:
    answer_row(catalog, query, "fama_french_")


@pytest.mark.parametrize("query,dropped,kept", [
    ("Russian oil price", {"post_entity_rf_watchlists_screen", "countries_language_language"},
     {"commodities_energy_petroleum"}),
    ("price of Russian crude", {"post_entity_rf_watchlists_screen", "countries_language_language"},
     {"commodities_energy_petroleum"}),
    ("Germany bond yield", {"destatis_table", "fama_french_country_portfolio"},
     {"macro_country_profile"}),
    ("Italy bond yield", {"istat_series", "faostat_data_domain", "fama_french_country_portfolio"},
     {"macro_country_profile"}),
    ("Sweden interest rate decision", {"scb_construction", "fama_french_country_portfolio"},
     {"riksbank_policy_rate"}),
    ("Portugal trade balance", {"ilostat_child_labor"}, {"imf_direction_of_trade"}),
])
def test_a_place_word_alone_lifts_no_operation(
        catalog, monkeypatch, query: str, dropped: set[str], kept: set[str]) -> None:
    """A word that names the place the question names says where, not what:
    "Russian oil price" listed the Russian watchlists and the languages
    second and third on the word "Russian" alone, "Germany bond yield" a
    Fama-French portfolio on "Germany", and "Sweden interest rate decision"
    the Swedish construction statistics on "Sweden": a national source of the
    place answers nothing asked on its name alone either. The hits dropped
    are the ones search itself judged on every reason it read."""
    from sugra_api_mcp.catalog import search

    judged: set[str] = set()
    score = search._score

    def recording(*args: object, **kwargs: object) -> tuple[int, list[str]]:
        result = score(*args, **kwargs)
        if isinstance(kwargs.get("place_only"), set):
            judged.update(kwargs["place_only"])
        return result

    monkeypatch.setattr(search, "_score", recording)
    ids = {row["operation_id"] for row in search_catalog(catalog, query, limit=400)}
    assert dropped <= judged, judged
    assert not judged & ids, judged & ids
    assert kept <= ids, ids


def test_a_place_word_scores_beside_a_word_of_what_is_asked() -> None:
    from sugra_api_mcp.catalog.models import Endpoint
    from sugra_api_mcp.catalog.search import _score

    def endpoint(operation_id: str, summary: str) -> Endpoint:
        return Endpoint(operation_id=operation_id, method="GET", path="/x",
                        summary=summary, toolset="research")

    french = frozenset({"french"})
    flags = {**_SCORE_FLAGS, "country_terms": french, "place_words": french}
    terms = ["french", "gdp"]

    def place_only(widget: Endpoint, **extra: object) -> set[str]:
        found: set[str] = set()
        _score(widget, terms, {}, **{**flags, **extra}, place_only=found)
        return found

    assert place_only(endpoint("research_widget", "French portfolios")) == {"research_widget"}
    assert place_only(endpoint("research_widget", "French GDP portfolios")) == set()
    # A national source of the place is judged on its words too.
    assert place_only(endpoint("insee_widget", "French portfolios"),
                      query_countries={"FR"}) == {"insee_widget"}
    assert place_only(endpoint("insee_widget", "French GDP portfolios"),
                      query_countries={"FR"}) == set()
    # Read before the reasons are cut to six: the place word fills them here.
    many = Endpoint(operation_id="french_widget", method="GET", path="/french",
                    summary="French", description="French GDP", toolset="french",
                    keywords=["french"])
    assert place_only(many) == set()


@pytest.mark.parametrize("query,survivor", [
    # A national source of another country, below the dropped hit.
    ("Portugal port tariffs", "census_port_tariffs_widget"),
    ("Puerto Rico port tariffs", "census_port_tariffs_widget"),
    # The euro-area source, for a country of the euro area.
    ("Portugal port tariffs", "ecb_port_tariffs_widget"),
    # A national source that also answers for the place named.
    ("Puerto Rico port tariffs", "weather_us_alerts_port_tariffs"),
])
def test_a_hit_that_matched_what_is_asked_stays_beside_a_dropped_one(
        query: str, survivor: str) -> None:
    """Each hit is judged on its own words: a hit that matched a word of what
    is asked stays, whatever it scored beside a hit dropped for matching only
    the place: the census and euro-area widgets score below the atlas."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint

    def endpoint(operation_id: str, summary: str, path: str, keywords: list[str]) -> Endpoint:
        return Endpoint(operation_id=operation_id, method="GET", path=path, summary=summary,
                        description=", ".join(keywords), keywords=keywords, toolset="geo")

    tariffs = ["port tariffs"]
    widgets = Catalog(source="test", endpoints=[
        endpoint("atlas_portugal_widget", "Portugal and Puerto Rico maps",
                 "/portugal/puerto-rico", ["portugal", "puerto rico"]),
        endpoint("census_port_tariffs_widget", "Port tariffs by partner", "/port_tariffs", tariffs),
        endpoint("ecb_port_tariffs_widget", "Port tariffs of the euro area", "/port_tariffs",
                 tariffs),
        endpoint("weather_us_alerts_port_tariffs", "Port tariffs at ports", "/port_tariffs",
                 tariffs),
    ])
    rows = search_catalog(widgets, query, limit=10)
    ids = [row["operation_id"] for row in rows]
    assert "atlas_portugal_widget" not in ids, ids
    assert survivor in ids, ids


def test_a_question_that_is_only_a_place_still_scores_its_word(catalog) -> None:
    """"Portugal" asks for anything about Portugal: its word still scores,
    and an operation that names it and nothing else still answers. Beside a
    word of what is asked it answers nothing, so a catalog that holds nothing
    else finds nothing: fetch_data answers no_endpoint_found, and
    search_endpoints an empty list."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint

    rows = search_catalog(catalog, "Portugal", limit=5)
    assert any("params:portugal" in row["why"] for row in rows), rows
    atlas = Catalog(source="test", endpoints=[
        Endpoint(operation_id="atlas_widget", method="GET", path="/x",
                 summary="Maps of Portugal", toolset="geo"),
    ])
    assert [r["operation_id"] for r in search_catalog(atlas, "Portugal", limit=5)] == ["atlas_widget"]
    assert search_catalog(atlas, "Portugal rainfall", limit=5) == []


# ---- Weather questions in everyday words ---------------------------------------
# The terms below are what search_catalog passes: the query's words with its
# filler ("will", "it", "in", "for") already dropped.

def test_an_everyday_weather_question_names_the_forecast_or_the_history() -> None:
    from sugra_api_mcp.catalog.aliases import (
        WEATHER_FORECAST_OPERATION,
        WEATHER_HISTORY_OPERATION,
        detect_weather_request,
    )

    rome = detect_weather_request("will it rain in Rome tomorrow", ["rain", "rome", "tomorrow"])
    assert rome is not None
    assert rome.operation == WEATHER_FORECAST_OPERATION
    # The weather and time words are consumed; the place stays a search term.
    assert rome.words == {"rain", "tomorrow"}

    past = detect_weather_request("past weather in London", ["past", "weather", "london"])
    assert past is not None
    assert (past.operation, past.name) == (WEATHER_HISTORY_OPERATION, "past weather")

    # "weather" asks by itself; a word after "in" names a place in lowercase too.
    for query, terms in [
        ("weather", ["weather"]),
        ("current weather in berlin", ["current", "weather", "berlin"]),
        ("temperature in Dubai", ["temperature", "dubai"]),
        ("weather forecast Paris", ["weather", "forecast", "paris"]),
        ("South America weather", ["south", "america", "weather"]),
    ]:
        request = detect_weather_request(query, terms)
        assert request is not None and request.operation == WEATHER_FORECAST_OPERATION, query


def test_a_us_weather_question_names_the_national_weather_service() -> None:
    from sugra_api_mcp.catalog.aliases import (
        US_WEATHER_OPERATION,
        WEATHER_FORECAST_OPERATION,
        WEATHER_HISTORY_OPERATION,
        detect_weather_request,
    )

    for query, terms in [
        ("weather in USA", ["weather", "usa"]),
        ("US weather", ["us", "weather"]),
        ("temperature in US", ["temperature", "us"]),
        ("weather in the United States", ["weather", "united", "states"]),
    ]:
        request = detect_weather_request(query, terms)
        assert request is not None and request.operation == US_WEATHER_OPERATION, query
    # Beside another place the worldwide forecast answers; the past is the
    # worldwide history's; Hong Kong's own words find the Observatory.
    miami = detect_weather_request("weather in Miami USA", ["weather", "miami", "usa"])
    assert miami is not None and miami.operation == WEATHER_FORECAST_OPERATION
    past = detect_weather_request("past weather in USA", ["past", "weather", "usa"])
    assert past is not None and past.operation == WEATHER_HISTORY_OPERATION
    assert detect_weather_request("Hong Kong weather", ["hong", "kong", "weather"]) is None


@pytest.mark.parametrize("query,terms", [
    ("marine weather", ["marine", "weather"]),
    ("weather alerts in Texas", ["weather", "alerts", "texas"]),
    ("temperature anomaly 2023", ["temperature", "anomaly", "2023"]),
    ("water temperature in Miami", ["water", "temperature", "miami"]),
    ("weather station observations", ["weather", "station", "observations"]),
    # Capitals mark nothing in a query written all in title case.
    ("Weather Station Observations", ["weather", "station", "observations"]),
    # Another weather word needs a place or a time beside it.
    ("temperature", ["temperature"]),
    # "forecast" and "wind" also name an economic forecast and wind power.
    ("forecast for Germany", ["forecast", "germany"]),
    ("wind in Germany", ["wind", "germany"]),
    # A two-letter word after "in" is no town.
    ("weather in NY", ["weather", "ny"]),
])
def test_a_question_that_asks_something_else_is_no_weather_request(query: str, terms: list[str]) -> None:
    from sugra_api_mcp.catalog.aliases import detect_weather_request

    assert detect_weather_request(query, terms) is None


def test_weather_questions_that_ask_something_else_keep_their_operations(catalog) -> None:
    for query, prefix in [("marine weather", "weather_marine_"), ("US weather alerts", "weather_us_alerts")]:
        answer_row(catalog, query, lambda row, prefix=prefix: row["operation_id"].startswith(prefix))
    top = search_catalog(catalog, "wind in Germany", limit=1)[0]["operation_id"]
    assert top != "v2_weather_forecast"


def test_the_national_weather_countries_are_those_of_the_weather_sources(catalog) -> None:
    """A country whose own weather service joins the catalog joins the list,
    or its questions go to the worldwide forecast."""
    from sugra_api_mcp.catalog.aliases import NATIONAL_WEATHER_COUNTRIES, SOURCE_COUNTRY_PREFIXES

    ids = [endpoint.operation_id for endpoint in catalog.endpoints]
    countries = {
        country for prefix, country in SOURCE_COUNTRY_PREFIXES.items()
        if any(op.startswith(prefix) and "weather" in op for op in ids)
    }
    assert countries == NATIONAL_WEATHER_COUNTRIES


# ---- Central banks' policy rates ---------------------------------------------------
# A rate word beside a bank's name, with nothing else asked, names the
# operation that holds the bank's policy rate. Before, "Bank of Canada rate
# decision" ranked the Bank Rate and the prime rate above it, and no ECB rate
# question reached the ECB's policy rate, a curated series.

POLICY_RATE_TOP_1 = [
    ("BoC rate decision", "boc_policy_rate", None),
    ("Bank of Canada rate decision", "boc_policy_rate", None),
    # The meeting calendar does not publish the Bank of Canada's meetings.
    ("when is the next Bank of Canada rate decision", "boc_policy_rate", None),
    ("ECB rate decision", "macro_country_section", "eu/ecbdfr"),
    ("ECB interest rate", "macro_country_section", "eu/ecbdfr"),
    ("ECB interest rates", "macro_country_section", "eu/ecbdfr"),
    ("ECB deposit rate", "macro_country_section", "eu/ecbdfr"),
    ("ECB deposit facility rate", "macro_country_section", "eu/ecbdfr"),
    # The series is the history; the words pass for it alone.
    ("ECB interest rate history", "macro_country_section", "eu/ecbdfr"),
    ("historical ECB deposit rate", "macro_country_section", "eu/ecbdfr"),
    ("BoJ rate decision", "boj_rates", None),
    ("SNB rate decision", "snb_policy_rate", None),
    ("Riksbank rate decision", "riksbank_policy_rate", None),
    ("Norges Bank rate decision", "norges_bank_policy_rate", None),
    ("RBA rate decision", "rba_cash_rate", None),
    ("Bank of England rate decision", "boe_rate", None),
    ("Fed rate decision", "fed_rates_rate_type", None),
    ("Fed funds rate", "fed_rates_rate_type", None),
    ("Bank Negara Malaysia interest rate", "bnm_opr", None),
    ("BCB interest rate", "bcb_selic", None),
    # A bank's key or main rate is its policy rate.
    ("ECB main rate", "macro_country_section", "eu/ecbdfr"),
    ("ECB key rate", "macro_country_section", "eu/ecbdfr"),
    ("ECB key rates", "macro_country_section", "eu/ecbdfr"),
    ("ECB key interest rate", "macro_country_section", "eu/ecbdfr"),
    ("ECB main interest rate", "macro_country_section", "eu/ecbdfr"),
    ("Bank of Canada key rate", "boc_policy_rate", None),
    ("SNB main rate", "snb_policy_rate", None),
    ("Fed key rate", "fed_rates_rate_type", None),
]


@pytest.mark.parametrize("query,operation,key", POLICY_RATE_TOP_1)
def test_a_central_bank_rate_question_lands_its_policy_rate_first(
    catalog, query: str, operation: str, key: str | None,
) -> None:
    keyed = macro_key(key) if key is not None else None
    answer_row(catalog, query, operation if keyed is None
               else lambda row: row["operation_id"] == operation and keyed(row))


@pytest.mark.parametrize("query", [
    "ECB balance sheet", "ECB total assets", "ECB assets",
    "European Central Bank balance sheet", "ECB balance sheet history",
])
def test_the_ecb_balance_sheet_lands_the_eurosystem_assets(catalog, query: str) -> None:
    """"ECB balance sheet" found the ECB's insurance statistics: the
    Eurosystem's assets are a curated series of the country macro
    operation."""
    answer_row(catalog, query, macro_key("eu/ecbassetsw"))


@pytest.mark.parametrize("query", [
    "ECB insurance assets", "ECB insurance corporations balance sheet",
    "ECB pension fund assets", "ECB assets purchases",
    "ECB deposit rate and total assets",
])
def test_assets_of_another_ecb_series_read_no_curated_key(catalog, query: str) -> None:
    """A word left beside the bank and the assets names another series."""
    for hit in search_catalog(catalog, query, limit=5):
        assert "eu/ecbassetsw" not in [k["key"] for k in hit.get("macro_keys") or []]


def test_a_balance_sheet_beside_two_banks_reads_no_curated_key(catalog) -> None:
    """No key holds the Fed's side of "ECB and Fed balance sheet"."""
    ids = [r["operation_id"] for r in search_catalog(catalog, "ECB and Fed balance sheet", limit=5)]
    assert "fed_soma" in ids


# A question that asks more than the policy rate asks for another series of
# the bank, and keeps it first.
POLICY_RATE_QUALIFIED_TOP_1 = [
    ("Norges Bank interest rate swaps", "norges_bank_irs"),
    ("Norges Bank policy rate announcements", "norges_bank_policy_rate_announcements"),
    ("SARB prime interest rate", "central_banks_sarb_prime_rate"),
    ("CNB policy rate history", "cnb_policy_rate_history"),
    ("RBA housing interest rates", "rba_housing_rates"),
    ("BoE household interest rates", "boe_household_rates"),
    ("SNB sight deposit rate", "snb_sight_deposit_rate"),
    ("Riksbank policy rates all", "riksbank_policy_rates_all"),
    ("BNM interbank interest rate", "bnm_interest_rate"),
]


@pytest.mark.parametrize("query,operation", POLICY_RATE_QUALIFIED_TOP_1)
def test_a_qualified_rate_question_keeps_its_series_first(catalog, query: str, operation: str) -> None:
    answer_row(catalog, query, operation)


def test_the_main_refinancing_rate_is_not_read_as_the_deposit_rate(catalog) -> None:
    """"main" and "rate" apart name another ECB rate, which no curated key holds."""
    for hit in search_catalog(catalog, "ECB main refinancing rate", limit=5):
        assert "eu/ecbdfr" not in [k["key"] for k in hit.get("macro_keys") or []]


@pytest.mark.parametrize("query,operation", [
    ("Canada interest rate", "boc_policy_rate"),
    ("Canada key rate", "boc_policy_rate"),
    ("interest rate in Canada", "boc_policy_rate"),
    ("Japan interest rate", "boj_rates"),
    ("UK interest rate", "boe_rate"),
    ("Brazil policy rate", "bcb_selic"),
    ("Sweden interest rate decision", "riksbank_policy_rate"),
])
def test_a_countrys_interest_rate_is_its_central_banks_policy_rate(
        catalog, query: str, operation: str) -> None:
    """"Canada interest rate" found the Bank of Canada's prime rate first and
    its policy rate fourth."""
    row = answer_row(catalog, query, operation)
    assert any(w.startswith("name:") for w in row["why"]), row


@pytest.mark.parametrize("query", [
    "Canada interest rate history",
    "Canada and Japan interest rates",
    "Canada mortgage interest rate",
    # The country stands in for the bank only beside a rate word.
    "Canada decision",
    "Japan decision",
])
def test_a_countrys_rate_question_that_asks_more_names_no_policy_rate(
        catalog, query: str) -> None:
    results = search_catalog(catalog, query, limit=10)
    assert not any(w.startswith("name:") and r["operation_id"] in {"boc_policy_rate", "boj_rates"}
                   for r in results for w in r["why"]), [
        (r["operation_id"], r["why"]) for r in results]


@pytest.mark.parametrize("query", [
    "euro area interest rate", "eurozone interest rate", "euro zone interest rate",
    "interest rate in the euro area", "euro area policy rate", "eurozone key rate",
    "EU interest rate",
    # The series is the history, as for the ECB by name.
    "euro area interest rate history",
])
def test_the_euro_areas_interest_rate_is_the_ecb_policy_rate(catalog, query: str) -> None:
    """The euro area is no country: "eurozone interest rate" found the
    prediction markets' open interest, "euro area interest rate" the yield
    curve."""
    answer_row(catalog, query, macro_key("eu/ecbdfr"))


@pytest.mark.parametrize("query", [
    "euro area interest rate swaps", "eurozone mortgage interest rate",
    "Germany and euro area interest rates",
    # The euro area stands in for the bank only beside a rate word.
    "eurozone decision",
])
def test_a_euro_area_rate_question_that_asks_more_reads_no_policy_rate(
        catalog, query: str) -> None:
    for hit in search_catalog(catalog, query, limit=5):
        assert "eu/ecbdfr" not in [k["key"] for k in hit.get("macro_keys") or []], query


# "FOMC decision" tied four Federal Reserve releases at 15 and the policy rate
# was not among them: a bank's "decision" is its rate decision.
@pytest.mark.parametrize("query,expected", [
    ("FOMC decision", "fed_rates_rate_type"),
    ("Fed decision", "fed_rates_rate_type"),
    ("BoJ decision", "boj_rates"),
])
def test_a_central_banks_decision_is_its_policy_rate(catalog, query: str, expected: str) -> None:
    answer_row(catalog, query, expected)


# Each bank's rate operation owns the shared policy-rate words and its own
# bank's phrase, never another bank's: the Fed's rate owned "deposit" and
# "facility" of the ECB's deposit facility rate.
def test_a_policy_rate_operation_owns_only_its_own_banks_words() -> None:
    from sugra_api_mcp.catalog.aliases import (
        detect_policy_rate_request,
        matching_central_bank_prefixes,
    )

    query = "Fed interest rate and ECB deposit facility"
    request = detect_policy_rate_request(
        query, ["fed", "interest", "rate", "ecb", "deposit", "facility"],
        matching_central_bank_prefixes(query))
    assert request.operation_words == {"fed_rates_rate_type": frozenset({"interest", "rate"})}
    assert request.keys == {"eu/ecbdfr"}
    assert request.words == {"interest", "rate", "deposit", "facility"}


# Two banks compared: "vs" and "compare" left the request, and the ECB's rate
# fell below its catalog and dataset listings.
@pytest.mark.parametrize("query,expected", [
    ("ECB vs Fed rate decision", ("fed_rates_rate_type", "eu/ecbdfr")),
    ("BoE vs ECB interest rates", ("boe_rate", "eu/ecbdfr")),
    ("compare Fed and BoJ policy rates", ("fed_rates_rate_type", "boj_rates")),
    ("Fed interest rate and ECB deposit facility", ("fed_rates_rate_type", "eu/ecbdfr")),
])
def test_two_central_banks_compared_rank_both_policy_rates_first(
        catalog, query: str, expected: tuple[str, str]) -> None:
    """Both answers among the first rows, the ECB's as the country macro
    operation with its deposit rate key, and no other country's operation
    above either: the place a bank's rate holds beside the other bank's is no
    property of the answer."""
    results = search_catalog(catalog, query, limit=5)
    answer_rows(catalog, query,
                tuple(macro_key(e) if "/" in e else e for e in expected), rows=results)


# The terms below are what search_catalog passes: the query's words with its
# filler dropped.
@pytest.mark.parametrize("query,terms,operations,keys,words", [
    ("Bank of Canada rate decision", ["bank", "canada", "rate", "decision"],
     {"boc_policy_rate": "rate decision"}, set(), {"rate", "decision"}),
    ("ECB deposit rate", ["ecb", "deposit", "rate"], {}, {"eu/ecbdfr"}, {"deposit", "rate"}),
    ("Fed and ECB interest rates", ["fed", "ecb", "interest", "rates"],
     {"fed_rates_rate_type": "interest rate"}, {"eu/ecbdfr"}, {"interest", "rates"}),
    ("when is the next ECB rate decision", ["next", "ecb", "rate", "decision"],
     {"macro_cb_calendar": "rate decision", "macro_cb_calendar_bank": "rate decision"},
     set(), {"rate", "decision"}),
])
def test_detect_policy_rate_request(
    query: str, terms: list[str], operations: dict[str, str], keys: set[str], words: set[str],
) -> None:
    from sugra_api_mcp.catalog.aliases import (
        detect_policy_rate_request,
        matching_central_bank_prefixes,
    )

    request = detect_policy_rate_request(query, terms, matching_central_bank_prefixes(query))
    assert (request.operations, request.keys, request.words) == (operations, keys, words)


@pytest.mark.parametrize("query,terms", [
    # Another word asks for another series of the bank.
    ("Norges Bank interest rate swaps", ["norges", "bank", "interest", "rate", "swaps"]),
    ("CNB policy rate history", ["cnb", "policy", "rate", "history"]),
    # A history passes only when every bank named is answered by a series.
    ("ECB and RBI interest rate history", ["ecb", "rbi", "interest", "rate", "history"]),
    ("ECB deposit rate and RBI history", ["ecb", "deposit", "rate", "rbi", "history"]),
    ("Fed and ECB interest rate history", ["fed", "ecb", "interest", "rate", "history"]),
    # Every bank named must be answered: the RBI has no policy rate here.
    ("ECB vs RBI interest rates", ["ecb", "vs", "rbi", "interest", "rates"]),
    ("Fed and RBI interest rate", ["fed", "rbi", "interest", "rate"]),
    # No rate word.
    ("ECB yield curve", ["ecb", "yield", "curve"]),
    ("BoC meeting", ["boc", "meeting"]),
    # No bank named.
    ("Canada interest rate", ["canada", "interest", "rate"]),
])
def test_a_question_that_asks_more_names_no_policy_rate(query: str, terms: list[str]) -> None:
    from sugra_api_mcp.catalog.aliases import (
        detect_policy_rate_request,
        matching_central_bank_prefixes,
    )

    request = detect_policy_rate_request(query, terms, matching_central_bank_prefixes(query))
    assert (request.operations, request.keys, request.words) == ({}, frozenset(), frozenset())


def test_every_policy_rate_belongs_to_its_bank(catalog) -> None:
    """A bank prefix that left the boost map, an operation of another bank or
    a curated key no operation carries would silently disarm a policy rate."""
    from sugra_api_mcp.catalog.aliases import (
        CENTRAL_BANK_POLICY_RATE_KEYS,
        CENTRAL_BANK_POLICY_RATES,
        CENTRAL_BANK_PREFIX_BOOSTS,
    )

    banks = set(CENTRAL_BANK_POLICY_RATES) | set(CENTRAL_BANK_POLICY_RATE_KEYS)
    assert banks <= set(CENTRAL_BANK_PREFIX_BOOSTS.values())
    assert not set(CENTRAL_BANK_POLICY_RATES) & set(CENTRAL_BANK_POLICY_RATE_KEYS)
    for prefix, operation in CENTRAL_BANK_POLICY_RATES.items():
        assert operation.startswith(prefix), (prefix, operation)
    carried = {key.key for endpoint in catalog.endpoints for key in endpoint.macro_keys or ()}
    assert set(CENTRAL_BANK_POLICY_RATE_KEYS.values()) <= carried


# ---- "real": adjusted for inflation, or real estate -------------------------------
# "real" alone means adjusted for inflation, as in real wages or real GDP, and
# names the real-estate operations only beside a word for property. The word
# alone ranked them first for "real wages UK".

@pytest.mark.parametrize("query", [
    "real wages UK", "real interest rate", "real disposable income",
    "US real interest rate", "real GDP Germany",
])
def test_real_alone_ranks_no_real_estate(catalog, query: str) -> None:
    top_5 = [r["operation_id"] for r in search_catalog(catalog, query, limit=5)]
    assert not [op for op in top_5 if op.startswith("real_estate_")], top_5


@pytest.mark.parametrize("query,expected", [
    ("real estate prices", "real_estate_"),
    ("realty prices", "real_estate_"),
    ("real home prices", "real_estate_home_values_geo_type"),
])
def test_real_beside_a_property_word_ranks_real_estate_first(catalog, query: str, expected: str) -> None:
    answer_row(catalog, query, lambda row: row["operation_id"].startswith(expected))


def test_real_house_prices_rank_a_house_price_series_first(catalog) -> None:
    """The BIS residential property prices are the house prices of 61 countries."""
    answer_row(catalog, "real house prices", of_any_country(
        catalog, lambda row: (row["operation_id"].endswith("_house_prices")
                              or row["operation_id"] == "bis_property")))


@pytest.mark.parametrize("query", ["home prices", "US home prices"])
def test_home_prices_rank_the_home_value_index_first(catalog, query: str) -> None:
    """"home prices" ranked the FAO agricultural producer prices first."""
    answer_row(catalog, query, "real_estate_home_values_geo_type")


@pytest.mark.parametrize("query", [
    "UK home prices", "Germany home prices", "home prices in Canada",
    "home prices Germany", "Swiss home prices", "UK home price index",
])
def test_home_prices_of_another_country_rank_the_bis_series_first(catalog, query: str) -> None:
    """The home value index covers United States regions only, and "UK home
    prices" ranked it first."""
    answer_row(catalog, query, "bis_property")


@pytest.mark.parametrize("query", ["real home prices", "home prices in Atlanta"])
def test_home_prices_without_another_country_keep_the_home_value_index(catalog, query: str) -> None:
    answer_row(catalog, "home prices", "real_estate_home_values_geo_type")
    answer_row(catalog, query, "real_estate_home_values_geo_type")


@pytest.mark.parametrize("query", [
    "home prices", "US home prices", "home prices in Atlanta", "home prices in the US and UK",
    "eurozone home prices", "UK homes for sale",
])
def test_home_prices_stay_as_asked_without_another_country_alone(query: str) -> None:
    from sugra_api_mcp.catalog.aliases import read_home_prices_as_house_prices

    assert read_home_prices_as_house_prices(query) == query


@pytest.mark.parametrize("query,country", [
    ("Nigeria house prices", "NG"),
    ("Kenya housing prices", "KE"),
    ("house prices in Vietnam", "VN"),
])
def test_house_prices_of_an_uncovered_country_say_so(catalog, query: str, country: str) -> None:
    """The BIS property prices ranked first for Nigeria, a country they lack;
    the national house prices of another country must not take their place."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES

    hits = search_catalog(catalog, query, limit=5)
    answer_row(catalog, query, lambda row: row["why"][:1] == [f"geo-uncovered:{country}"], rows=hits)
    national = [h["operation_id"] for h in hits
                if h["operation_id"].startswith(tuple(SOURCE_COUNTRY_PREFIXES))]
    assert not national, (query, national)


@pytest.mark.parametrize("query", [
    "UK house prices", "house prices in Germany", "Thailand house prices", "euro area house prices",
])
def test_house_prices_of_a_covered_country_rank_bis_first(catalog, query: str) -> None:
    row = answer_row(catalog, query, "bis_property")
    assert not [r for r in row["why"] if r.startswith("geo-uncovered:")], row["why"]


def test_an_operation_that_covers_the_country_ranks_above_one_that_does_not(catalog) -> None:
    """The commercial property prices lack Thailand; the residential ones hold it."""
    ids = [h["operation_id"] for h in search_catalog(catalog, "Thailand commercial property prices")]
    assert ids.index("bis_property") < ids.index("bis_property_commercial"), ids


def test_a_question_naming_the_us_beside_another_country_keeps_the_us_index(catalog) -> None:
    """The coverage marks the BIS series only; the US housing market keeps
    answering a question that names the United States."""
    answer_row(catalog, "home prices in the US and UK", "real_estate_home_values_geo_type")


def test_country_coverage_names_live_operations_and_countries(catalog) -> None:
    """A renamed operation would silently drop its coverage."""
    from sugra_api_mcp.catalog.aliases import OPERATION_COUNTRY_COVERAGE

    ids = {endpoint.operation_id for endpoint in catalog.endpoints}
    assert set(OPERATION_COUNTRY_COVERAGE) <= ids, set(OPERATION_COUNTRY_COVERAGE) - ids
    for operation_id, countries in OPERATION_COUNTRY_COVERAGE.items():
        assert all(len(code) == 2 and code.isupper() for code in countries), operation_id


def test_real_answers_the_real_estate_operations_only_beside_a_property_word() -> None:
    from sugra_api_mcp.catalog.models import Endpoint
    from sugra_api_mcp.catalog.search import _score

    estate = Endpoint(operation_id="real_estate_widget", method="GET", path="/x",
                      summary="Real home values", toolset="real_estate")
    _, why = _score(estate, ["real", "wages"], {}, **_SCORE_FLAGS)
    assert not [reason for reason in why if reason.endswith(":real")], why
    for word in ("estate", "realty", "home", "houses", "housing"):
        _, why = _score(estate, ["real", word], {}, **_SCORE_FLAGS)
        assert "summary:real" in why, (word, why)
    # Only the real-estate operations go quiet on the word.
    wages = Endpoint(operation_id="earnings_widget", method="GET", path="/x",
                     summary="Real wages", toolset="macro")
    _, why = _score(wages, ["real", "wages"], {}, **_SCORE_FLAGS)
    assert "summary:real" in why, why


# ---- A country without curated keys, and the demonyms that name it ----------------

@pytest.mark.parametrize("demonym,country", [
    ("Afghan", "AF"), ("Algerian", "DZ"), ("Angolan", "AO"), ("Bahraini", "BH"),
    ("Bangladeshi", "BD"), ("Ghanaian", "GH"), ("Iranian", "IR"), ("Iraqi", "IQ"),
    ("Jordanian", "JO"), ("Kuwaiti", "KW"), ("Lebanese", "LB"), ("Libyan", "LY"),
    ("Omani", "OM"), ("Qatari", "QA"), ("Syrian", "SY"), ("Tunisian", "TN"),
    ("Venezuelan", "VE"), ("Yemeni", "YE"),
])
def test_a_demonym_names_its_country(demonym: str, country: str) -> None:
    from sugra_api_mcp.catalog.aliases import detect_query_countries

    assert detect_query_countries(f"{demonym} inflation") == {country}


@pytest.mark.parametrize("query,expected", [
    ("Netherlands CPI inflation", {"bis_cpi"}),
    # The two operations that answer for the country tie.
    ("Dutch inflation", {"macro_country_profile", "worldbank_country_overview"}),
    ("Iranian inflation rate", {"macro_country_profile"}),
    ("Venezuelan GDP", {"research_pwt_country_iso3"}),
])
def test_a_country_without_curated_keys_lands_an_operation_that_answers_for_it(
    catalog, query: str, expected: set[str],
) -> None:
    """A telecom-demand heuristic, a US series and the GDP of Spain ranked
    first; each expected operation takes the country as a parameter."""
    top = [r["operation_id"] for r in search_catalog(catalog, query, limit=3)]
    assert top[0] in expected, top


def test_a_national_source_of_another_country_ranks_below_the_answers(catalog) -> None:
    results = search_catalog(catalog, "Venezuelan GDP", limit=200)
    ranks = {r["operation_id"]: i for i, r in enumerate(results)}
    answer = ranks["research_pwt_country_iso3"]
    for operation in ("ine_gdp", "ons_gdp", "stat_finland_gdp"):
        assert ranks.get(operation, len(ranks)) > answer, (operation, ranks.get(operation))


def test_an_operation_computed_from_inflation_is_no_inflation_series(catalog) -> None:
    """The telecom-demand heuristic is computed from growth, income and
    inflation; it ranked first for "Dutch inflation" and still answers for
    telecom demand."""
    top_5 = [r["operation_id"] for r in search_catalog(catalog, "Dutch inflation", limit=5)]
    assert "imf_signals_telecom_demand_country" not in top_5, top_5
    answer_row(catalog, "telecom demand Netherlands", "imf_signals_telecom_demand_country")


# ---- A statistic every country reports, asked for no country -----------------------

@pytest.mark.parametrize("query", [
    "inflation", "inflation rate", "current inflation rate", "what drives inflation",
    "how do oil prices affect inflation", "how does the price of oil affect inflation",
    "oil prices and inflation", "inflation and oil prices", "oil price inflation",
    "how does inflation affect gold", "inflation in emerging markets",
    "unemployment", "unemployment rate", "GDP", "real GDP growth", "CPI",
])
def test_a_statistic_asked_for_no_country_finds_an_operation_that_takes_the_country(
    catalog, query: str,
) -> None:
    """The inflation of Argentina, the unemployment of Finland and the GDP of
    Spain ranked first for a question that names no country."""
    answer_row(catalog, query, takes_any_country(catalog))


def test_a_national_source_stepped_down_keeps_its_rank_over_unrelated_operations(catalog) -> None:
    """Pushed below the weakest operation that takes the country, FRED fell
    below price histories of prediction-market tokens, which match only
    "history" and a word of the CPI alias."""
    results = search_catalog(catalog, "inflation history since 1970", limit=200)
    ranks = {r["operation_id"]: i for i, r in enumerate(results)}
    fred = ranks["fred_series_series_id"]
    for operation in ("predictions_price_history_token_id", "onchain_bitcoin_price_history"):
        assert ranks.get(operation, len(ranks)) > fred, (operation, ranks.get(operation), fred)


@pytest.mark.parametrize("query,expected", [
    ("Argentina inflation", "central_banks_bcra_inflation"),
    ("Australia inflation", "rba_cpi"),
    # No operation that takes the country holds the coffee price; FRED does.
    ("coffee prices and inflation", "fred_series_series_id"),
])
def test_a_national_source_keeps_first_place_where_the_question_asks_for_it(
    catalog, query: str, expected: str,
) -> None:
    answer_row(catalog, query, expected, top=1)


@pytest.mark.parametrize("query", [
    "coffee CPI",
    "gasoline CPI",
    "coffee consumer prices",
    "gasoline consumer prices",
])
def test_a_product_named_before_a_price_statistic_is_the_subject(catalog, query: str) -> None:
    """The CPI of every country ranked above FRED, which holds the coffee and
    the gasoline price index: no operation that takes the country answers
    the product."""
    row = answer_row(catalog, query, "fred_series_series_id")
    assert any(note.startswith("lifted-above:") for note in row["why"]), row["why"]


@pytest.mark.parametrize("query", [
    # Coffee says which countries.
    "CPI for countries producing coffee",
    # Two things asked, not the coffee CPI.
    "coffee, CPI",
    "coffee; CPI",
])
def test_a_product_named_elsewhere_in_the_question_is_no_subject(catalog, query: str) -> None:
    """The question asks for the CPI, so FRED keeps its own rank below the
    CPI of every country."""
    results = search_catalog(catalog, query, limit=5)
    _, fred = answer_rows(catalog, query, ("bis_cpi", "fred_series_series_id"),
                          rows=results, ordered=True)
    assert not any(note.startswith(("lifted-above:", "clamped-below:"))
                   for note in fred["why"]), fred["why"]


def test_a_product_before_one_of_two_statistics_is_no_subject() -> None:
    """In "coffee GDP; inflation" coffee comes before the GDP, so a national
    source keyed on coffee that answers the inflation is not the subject of
    the question, and both operations keep their own ranks."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint, EndpointParameter

    country = EndpointParameter(name="country", location="query")
    takes = Endpoint(operation_id="world_widget", method="GET", path="/inflation",
                     summary="Inflation", description="Inflation and GDP", parameters=[country])
    keyed = Endpoint(operation_id="ine_widget", method="GET", path="/y",
                     summary="Prices", description="Inflation", keywords=["coffee"])
    results = search_catalog(Catalog(source="test", endpoints=[takes, keyed]),
                             "coffee GDP; inflation", limit=5)
    assert [r["operation_id"] for r in results] == ["world_widget", "ine_widget"], results
    for result in results:
        assert not any(note.startswith(("lifted-above:", "clamped-below:"))
                       for note in result["why"]), result["why"]


def test_a_companion_answer_grants_its_country_to_no_other_answer() -> None:
    """The FRED series of a question about CPI is a US operation, but the US
    grants nothing to the BIS answer: an unrelated US operation above bis_cpi
    fails, and the same operation below it passes."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint, EndpointParameter

    country = EndpointParameter(name="country", location="query")
    series = EndpointParameter(name="series_id", location="query")
    tiny = Catalog(source="test", endpoints=[
        Endpoint(operation_id="bis_cpi", method="GET", path="/bis/cpi",
                 summary="Consumer price inflation of any country", parameters=[country]),
        Endpoint(operation_id="fred_series_series_id", method="GET", path="/fred/series",
                 summary="A FRED series by its id", parameters=[series]),
        Endpoint(operation_id="fred_unrelated_retail", method="GET", path="/fred/retail",
                 summary="Retail sales of the US"),
    ])
    answers = ("bis_cpi", "fred_series_series_id")
    with pytest.raises(AssertionError, match="fred_unrelated_retail"):
        answer_rows(tiny, "CPI", answers, rows=[
            {"operation_id": "fred_unrelated_retail"},
            {"operation_id": "bis_cpi"},
            {"operation_id": "fred_series_series_id"},
        ])
    found = answer_rows(tiny, "CPI", answers, rows=[
        {"operation_id": "bis_cpi"},
        {"operation_id": "fred_series_series_id"},
        {"operation_id": "fred_unrelated_retail"},
    ])
    assert [r["operation_id"] for r in found] == list(answers)


@pytest.mark.parametrize("query,expected", [
    ("CPI", "bis_cpi"),
    ("consumer prices", "bis_cpi"),
    ("inflation", "macro_country_profile"),
    ("food inflation", "macro_country_profile"),
    ("core inflation", "macro_country_profile"),
    ("wage growth and inflation", "macro_country_profile"),
    # Words that only a summary, a path or a parameter of a national source
    # names are no subject of the question.
    ("inflation forecast", "macro_country_profile"),
    ("inflation history since 1970", "macro_country_profile"),
])
def test_a_price_statistic_without_a_product_keeps_its_any_country_answer(
    catalog, query: str, expected: str,
) -> None:
    answer_row(catalog, query, expected)


def test_only_a_keyword_makes_a_national_source_the_subject() -> None:
    """A word the national source names in its keywords lifts it above the
    operation that takes the country; the same word in its summary keeps
    its rank only."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint, EndpointParameter

    country = EndpointParameter(name="country", location="query")
    takes = Endpoint(operation_id="world_widget", method="GET", path="/inflation",
                     summary="Inflation", description="Inflation", parameters=[country])
    keyed = Endpoint(operation_id="ine_widget", method="GET", path="/y",
                     summary="Prices", description="Inflation", keywords=["coffee"])
    worded = Endpoint(operation_id="ons_widget", method="GET", path="/z",
                      summary="Prices coffee", description="Inflation")
    results = search_catalog(Catalog(source="test", endpoints=[takes, keyed, worded]),
                             "coffee inflation", limit=5)
    assert [r["operation_id"] for r in results] == ["ine_widget", "world_widget", "ons_widget"], results
    assert "lifted-above:any-country-answers" in results[0]["why"], results[0]["why"]
    assert "clamped-below:subject-answers" in results[1]["why"], results[1]["why"]
    # The summary-only operation scores and explains itself as it does alone.
    alone = search_catalog(Catalog(source="test", endpoints=[worded]), "coffee inflation", limit=1)
    assert (results[2]["score"], results[2]["why"]) == (alone[0]["score"], alone[0]["why"]), (
        results[2], alone)


def test_a_subject_names_only_what_it_moved_past() -> None:
    """A subject that overtakes only a national source says so, not that it
    overtook an operation that takes the country, which it ranked above
    already; the national source it overtook names the operation that takes
    the country, which overtook it too."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint, EndpointParameter

    country = EndpointParameter(name="country", location="query")
    # Before the trade: the national source 32, the subject 30, the operation
    # that takes the country 18.
    national = Endpoint(operation_id="ine_inflation", method="GET", path="/inflation",
                        summary="Inflation", description="Inflation")
    keyed = Endpoint(operation_id="ons_widget", method="GET", path="/y",
                     summary="Prices", description="Inflation", keywords=["coffee", "inflation"])
    takes = Endpoint(operation_id="world_widget", method="GET", path="/x",
                     summary="Prices", description="Inflation", parameters=[country])
    results = search_catalog(Catalog(source="test", endpoints=[national, keyed, takes]),
                             "coffee inflation", limit=5)
    assert [r["operation_id"] for r in results] == ["ons_widget", "world_widget", "ine_inflation"], results
    assert "lifted-above:national-sources" in results[0]["why"], results[0]["why"]
    assert "lifted-above:national-sources" in results[1]["why"], results[1]["why"]
    assert "clamped-below:any-country-answers" in results[2]["why"], results[2]["why"]


@pytest.mark.parametrize("query,words", [
    ("GDP", {"gdp"}),
    ("CPI inflation", {"cpi", "inflation"}),
    ("the exchange rate and unemployment", {"unemployment"}),
    ("interest rate", set()),
    ("bond yield and the trade balance", set()),
])
def test_only_a_one_word_statistic_asks_for_any_country(query: str, words: set[str]) -> None:
    """One query word matched in an operation's fields says the operation
    answers the statistic, so the cues of two words stay out."""
    assert country_statistic_words(query) == words


_ANY_COUNTRY_NOTES = {"pattern:any-country->param", "lifted-above:national-sources",
                      "clamped-below:any-country-answers"}


@pytest.mark.parametrize("query", [
    "Henry Hub and inflation",  # a benchmark's market
    "Fed interest rate and inflation",  # a central bank
    "ECB inflation",
    "AAPL inflation",  # a listing
    "us inflation",  # the United States, in any spelling
    "U.S. inflation",
    # A statistic in other words, beside a place.
    "Spain consumer prices",
    "ECB consumer prices",
    "Fed jobless claims",
    "TLT consumer prices",
])
def test_a_question_that_names_a_place_asks_for_no_other_country(catalog, query: str) -> None:
    for row in search_catalog(catalog, query, limit=2000):
        assert not _ANY_COUNTRY_NOTES & set(row["why"]), (row["operation_id"], row["why"])


@pytest.mark.parametrize(("query", "place"), [
    ("ECB inflation", "EU"),  # the euro area: no national source answers it
    ("Fed inflation", "US"),
    ("Bank of England inflation", "GB"),
    ("Fed unemployment", "US"),
    ("us inflation", "US"),  # the United States, in any spelling
    ("U.S. inflation", "US"),
])
def test_a_named_central_bank_or_the_united_states_names_its_place(catalog, query: str, place: str) -> None:
    """A national source of another country is never among the first answers
    about a named central bank or the United States: the inflation of Argentina
    ranked first for "Fed inflation" and third for "U.S. inflation"."""
    from sugra_api_mcp.catalog.search import _source_country

    for row in search_catalog(catalog, query, limit=3):
        country = _source_country(catalog.get(row["operation_id"]))
        assert country in (None, place), (query, row["operation_id"], country)


def test_a_named_place_still_wins_over_the_word_us(catalog) -> None:
    """"show us Japan inflation" asks about Japan: the word "us" names the
    United States only when no other place is named."""
    from sugra_api_mcp.catalog.search import _source_country

    for row in search_catalog(catalog, "show us Japan inflation", limit=3):
        assert _source_country(catalog.get(row["operation_id"])) != "US", row["operation_id"]


def test_every_central_bank_names_its_place() -> None:
    from sugra_api_mcp.catalog.aliases import (
        CENTRAL_BANK_PLACES,
        CENTRAL_BANK_PREFIX_BOOSTS,
        SOURCE_COUNTRY_PREFIXES,
    )

    assert set(CENTRAL_BANK_PLACES) == set(CENTRAL_BANK_PREFIX_BOOSTS.values())
    for prefix, place in CENTRAL_BANK_PLACES.items():
        assert SOURCE_COUNTRY_PREFIXES.get(prefix, place) == place, prefix


@pytest.mark.parametrize("query", [
    "current account",
    "current account balance",
    "current account deficit",
    "current account surplus",
])
def test_a_current_account_of_no_country_ranks_the_country_profile_first(catalog, query: str) -> None:
    """The country profile holds the current account to GDP of any country:
    "current account" ranked the Swiss National Bank's first and the profile
    38th."""
    results = search_catalog(catalog, query, limit=200)
    row = answer_row(catalog, query, of_any_country(
        catalog, _accepts("macro_country_profile")), rows=results)
    assert "pattern:any-country->param" in row["why"], row["why"]
    ranks = {r["operation_id"]: i for i, r in enumerate(results)}
    assert "clamped-below:any-country-answers" in results[ranks["snb_current_account"]]["why"]


@pytest.mark.parametrize(("query", "first"), [
    ("Swiss current account", "snb_current_account"),
    ("euro area current account", "ecb_balance_of_payments"),
])
def test_a_current_account_of_a_named_place_keeps_its_source(catalog, query: str, first: str) -> None:
    row = answer_row(catalog, query, first)
    assert not _ANY_COUNTRY_NOTES & set(row["why"]), row["why"]


@pytest.mark.parametrize("query", [
    "bond yields",
    "government bond yield",
    "government bond yields",
    "sovereign bond yields",
    "bond yield",
    "10 year bond yield",
])
def test_a_bond_yield_of_no_country_ranks_the_any_country_answers_first(
        catalog, query: str) -> None:
    """The indicator panel serves the 10-year government bond yield of any
    country (symbol Y10YD), with the daily official rows of its compilers
    beside the harmonized ones, and the country profile holds its latest
    value: the two answer first, the panel, which names the bond yield,
    before the profile, which names a "10Y yield". "government bond yields"
    ranked the Reserve Bank of Australia's first and the profile 198th."""
    results = search_catalog(catalog, query, limit=200)
    for row in answer_rows(catalog, query, (
            of_any_country(catalog, _accepts("macro_indicators")),
            of_any_country(catalog, _accepts("macro_country_profile"))),
                           rows=results, ordered=True):
        assert "pattern:any-country->param" in row["why"], row["why"]
    rba = next((r for r in results if r["operation_id"] == "rba_bond_yields"), None)
    assert rba is not None, [r["operation_id"] for r in results[:10]]
    assert "clamped-below:any-country-answers" in rba["why"], rba["why"]


@pytest.mark.parametrize(("query", "first", "second"), [
    ("10-year yield", "macro_indicators", "macro_country_profile"),
    ("10 year yield", "macro_indicators", "macro_country_profile"),
    ("10y yield", "macro_country_profile", "macro_indicators"),
])
def test_a_10_year_yield_of_no_country_ranks_the_any_country_answers_first(
        catalog, query: str, first: str, second: str) -> None:
    """The panel, which names the "10-year government bond yield", and the
    profile, which names its "10Y yield", answer a 10-year yield of any
    country, each first for the spelling it holds. The Bundesbank's 10-year
    Bund yield answers for Germany alone, a place the question never named:
    it ranked first for all three."""
    results = search_catalog(catalog, query, limit=5)
    for row in answer_rows(catalog, query, (
            of_any_country(catalog, _accepts(first)),
            of_any_country(catalog, _accepts(second))), rows=results, ordered=True):
        assert "pattern:any-country->param" in row["why"], row["why"]
    bund = next((r for r in results if r["operation_id"] == "bundesbank_bund_10y"), None)
    assert bund is not None, [r["operation_id"] for r in results]
    assert "clamped-below:any-country-answers" in bund["why"], bund["why"]


def test_a_bond_yield_of_no_country_clamps_the_euro_area_curve(catalog) -> None:
    """The ECB answers for the euro area alone, one place the question never
    named: "bond yield" ranked the euro area yield curve first and the
    profile second."""
    results = search_catalog(catalog, "bond yield", limit=5)
    ids = [r["operation_id"] for r in results]
    answers = answer_rows(catalog, "bond yield", (
        of_any_country(catalog, _accepts("macro_indicators")),
        of_any_country(catalog, _accepts("macro_country_profile"))), rows=results)
    curve = next((r for r in results if r["operation_id"] == "ecb_yield_curve"), None)
    assert curve is not None, ids
    assert "clamped-below:any-country-answers" in curve["why"], curve["why"]
    assert all(results.index(row) < results.index(curve) for row in answers), ids


@pytest.mark.parametrize(("query", "first"), [
    ("Australia bond yields", "rba_bond_yields"),
    ("euro area yield curve", "ecb_yield_curve"),
    ("euro area bond yields", "ecb_yield_curve"),
    ("ECB bond yields", "ecb_yield_curve"),
    ("Germany bond yields", "bundesbank_bund_10y"),
    ("Germany bond yield", "bundesbank_bund_10y"),
    ("Germany 10 year yield", "bundesbank_bund_10y"),
])
def test_a_bond_yield_of_a_named_place_keeps_its_source(catalog, query: str, first: str) -> None:
    row = answer_row(catalog, query, first)
    assert not _ANY_COUNTRY_NOTES & set(row["why"]), row["why"]


@pytest.mark.parametrize("query", [
    "France 10 year yield",
    "Italy bond yield",
    "Japan bond yields",
    "UK bond yields",
])
def test_a_bond_yield_of_a_country_without_its_own_source_ranks_the_country_answers_first(
    catalog, query: str,
) -> None:
    """Neither the euro area curve, the US Treasury nor the Bundesbank answers
    for another country: "Germany bond yields", before Germany had a source of
    its own, ranked the US Treasury's exchange rates first, on the words "bond
    yield" reach through "treasury yield", "France 10 year yield" the euro
    area curve, and then the German Bund yield. The indicator panel, which
    serves the 10-year government bond yield of the named country, answers
    first, and the country profile second."""
    results = search_catalog(catalog, query, limit=5)
    ids = [r["operation_id"] for r in results]
    for row in answer_rows(catalog, query, ("macro_indicators", "macro_country_profile"),
                           rows=results, ordered=True):
        assert "pattern:country->param" in row["why"], row["why"]
    assert not any(i.startswith(("treasury_", "fixed_income_treasury_")) for i in ids), ids
    if "ecb_yield_curve" in ids:
        why = results[ids.index("ecb_yield_curve")]["why"]
        assert "clamped-below:country-answers" in why or "geo-mismatch:EU" in why, why
    if "bundesbank_bund_10y" in ids:
        why = results[ids.index("bundesbank_bund_10y")]["why"]
        assert "clamped-below:country-answers" in why or "geo-mismatch:DE" in why, why


def test_a_national_alias_keeps_its_source_for_its_own_country(catalog) -> None:
    """The US Treasury still answers the US's own bond yields."""
    answer_row(catalog, "US bond yields", "fixed_income_treasury_rates")


@pytest.mark.parametrize("query", [
    "Germany current account",
    "India current account",
    "UK current account",
])
def test_a_current_account_of_a_country_without_its_own_source_ranks_the_profile_first(
    catalog, query: str,
) -> None:
    """The words of "current account" score only where the statistic is
    spelled: "Germany current account" ranked the current air quality first,
    on the word "current", and the country profile fourth."""
    results = search_catalog(catalog, query, limit=5)
    ids = [r["operation_id"] for r in results]
    answer_row(catalog, query, "macro_country_profile", rows=results)
    assert "air_quality_current" not in ids, ids


@pytest.mark.parametrize("query", [
    "France current account deficit",
    "Japan current account balance",
    "Germany current account surplus",
])
def test_a_current_accounts_side_ranks_the_profile_first(catalog, query: str) -> None:
    """A word right after the statistic names its side: "Japan current account
    balance" ranked the Bank of Japan's balance sheet first, on the word
    "balance", and "France current account deficit" the crypto operations, on
    the "defi" that begins "deficit"."""
    results = search_catalog(catalog, query, limit=5)
    ids = [r["operation_id"] for r in results]
    answer_row(catalog, query, "macro_country_profile", rows=results)
    assert not any("balance" in w for r in results
                   if r["operation_id"] == "boj_balance_sheet" for w in r["why"]), ids
    assert not any("pattern:crypto" in w for r in results for w in r["why"]), ids


@pytest.mark.parametrize("query", [
    "US current account",
    "United States current account",
    "US current account deficit",
])
def test_a_current_account_of_the_united_states_ranks_the_profile_first(
    catalog, query: str,
) -> None:
    """An operation matching only the place's words ranks below the best
    operation spelling the statistic: "US current account" ranked the
    Fama-French US portfolios and the US weather forecasts first, on the word
    "us" alone."""
    results = search_catalog(catalog, query, limit=5)
    ids = [r["operation_id"] for r in results]
    answer_row(catalog, query, "macro_country_profile", rows=results)
    assert all("clamped-below:statistic" in r["why"] for r in results
               if r["operation_id"].startswith("weather_us_")), ids


@pytest.mark.parametrize(("query", "first"), [
    ("Swiss current account", "snb_current_account"),
    ("Japan balance sheet", "boj_balance_sheet"),
    ("DeFi protocols", "defi_protocols"),
    ("defi TVL", "defi_tvl"),
])
def test_the_words_of_a_current_accounts_side_keep_their_own_answers(
    catalog, query: str, first: str,
) -> None:
    answer_row(catalog, query, first)


@pytest.mark.parametrize("query", [
    "trade balance",
    "trade balance by country",
    "goods trade balance",
])
def test_a_trade_balance_of_no_country_ranks_the_imf_direction_of_trade_first(
    catalog, query: str,
) -> None:
    """The IMF Direction of Trade serves the trade balance of any reporter
    country: "trade balance" ranked the US Census source first."""
    answer_row(catalog, query, of_any_country(catalog, _accepts("imf_direction_of_trade")))


def test_a_us_trade_balance_keeps_the_census_source_above_the_imf(catalog) -> None:
    """A named place turns the any-country reading off: the US source stays
    above the source of every country."""
    results = search_catalog(catalog, "US trade balance", limit=5)
    answer_rows(catalog, "US trade balance", ("census_trade_balance", "imf_direction_of_trade"),
                rows=results, ordered=True)


@pytest.mark.parametrize("query", [
    "Germany trade balance",
    "France trade balance",
    "Japan trade balance",
    "India trade balance",
])
def test_a_trade_balance_of_a_country_without_its_own_source_ranks_no_other_countrys(
    catalog, query: str,
) -> None:
    """A national source of another country ranks below every operation that
    is no such source: "Germany trade balance" ranked the US and UK trade
    balances right after the IMF Direction of Trade."""
    results = search_catalog(catalog, query, limit=5)
    ids = [r["operation_id"] for r in results]
    answer_row(catalog, query, "imf_direction_of_trade", rows=results)
    assert not {"census_trade_balance", "ons_trade_balance", "stat_finland_trade_balance"} & set(ids[:3]), ids


def test_a_uk_trade_balance_keeps_its_own_source_second(catalog) -> None:
    results = search_catalog(catalog, "UK trade balance", limit=5)
    ids = [r["operation_id"] for r in results]
    answer_rows(catalog, "UK trade balance", ("imf_direction_of_trade", "ons_trade_balance"),
                rows=results, ordered=True)
    assert "census_trade_balance" not in ids[:3], ids


@pytest.mark.parametrize("query", [
    "house prices",
    "housing prices",
    "house prices by country",
    "UK house prices",
    "house prices in Germany",
    "Swiss house prices",
])
def test_a_house_price_of_no_country_or_a_bis_country_without_its_own_series_ranks_the_bis_first(
    catalog, query: str,
) -> None:
    """The BIS serves the residential property prices of 61 countries, the UK,
    Germany and Switzerland among them:
    "house prices" ranked Statistics Finland's first, and "housing prices"
    and "UK house prices" the FAO food prices."""
    results = search_catalog(catalog, query, limit=5)
    answer_row(catalog, query, of_any_country(catalog, _accepts("bis_property")), rows=results)
    assert "faostat_prices" not in [r["operation_id"] for r in results], results


@pytest.mark.parametrize("query,first", [
    ("Norway house prices", "statistical_agencies_ssb_house_prices"),
    ("Sweden house prices", "scb_house_prices"),
    ("Denmark house prices", "statistical_agencies_statbank_dk_house_prices"),
    ("Finland house prices", "stat_finland_house_prices"),
])
def test_a_house_price_of_a_country_with_its_own_series_keeps_it_first(
    catalog, query: str, first: str,
) -> None:
    results = search_catalog(catalog, query, limit=5)
    answer_rows(catalog, query, (first, "bis_property"), rows=results, ordered=True)


@pytest.mark.parametrize("query", [
    "wages",
    "average wages",
    "wages by country",
    "average salary",
    "average wages in France",
    "Nigeria wages",
    "UK wages",
])
def test_a_wage_of_no_country_or_a_country_without_its_own_series_ranks_the_ilo_first(
    catalog, query: str,
) -> None:
    """The ILO serves the average monthly wage of employees in any country:
    "wages" ranked Statistics Finland's first, and "average wages in France"
    the company earnings."""
    results = search_catalog(catalog, query, limit=5)
    answer_row(catalog, query, of_any_country(catalog, _accepts("ilostat_earnings")), rows=results)
    assert "earnings" not in [r["operation_id"] for r in results], results


@pytest.mark.parametrize("query,first", [
    ("Australia wages", "abs_wages"),
    ("Finland wages", "stat_finland_wages"),
    ("Norway real wages", "statistical_agencies_ssb_wages"),
])
def test_a_wage_of_a_country_with_its_own_series_keeps_it_first(
    catalog, query: str, first: str,
) -> None:
    results = search_catalog(catalog, query, limit=5)
    answer_rows(catalog, query, (first, "ilostat_earnings"), rows=results, ordered=True)


@pytest.mark.parametrize("query", [
    "oil production",
    "crude oil production",
    "oil production by country",
    "Saudi Arabia oil production",
    "Russia oil production",
    "US oil production",
    "world oil production",
    "OPEC oil production",
])
def test_an_oil_production_question_ranks_the_energy_outlook_first(catalog, query: str) -> None:
    """The EIA Short-Term Energy Outlook serves crude oil production by
    country: "oil production" ranked the FAO crop production first."""
    answer_row(catalog, query, "commodities_energy_steo")


def test_an_oil_price_question_keeps_the_petroleum_prices_first(catalog) -> None:
    answer_row(catalog, "oil price", "commodities_energy_petroleum")


def test_an_operation_that_answers_through_the_statistics_alias_takes_the_country(catalog) -> None:
    """The country profile answers "unemployment" with its jobless rate, a word
    of the statistic's alias. Counted by its own words alone, it would lose the
    boost, and the ILO gender gap would take first place."""
    results = search_catalog(catalog, "unemployment", limit=10)
    answer_row(catalog, "unemployment", of_any_country(
        catalog, _accepts("ilostat_unemployment")), rows=results)
    profile = next(r for r in results if r["operation_id"] == "macro_country_profile")
    assert "pattern:any-country->param" in profile["why"], profile["why"]


def test_an_operation_in_neither_group_keeps_its_rank(catalog) -> None:
    """The Penn World Table takes the country as an ISO3 code, so it neither
    earns the boost nor is a national source: the two groups trade slots
    between them and it keeps its own. Which national source lands next to it
    follows the group's slots: FRED's vintage dates, a national source that
    names GDP, added one and put Spain's GDP one place above it."""
    results = search_catalog(catalog, "GDP", limit=200)
    ranks = {r["operation_id"]: i for i, r in enumerate(results)}
    pwt = next(r for r in results if r["operation_id"] == "research_pwt_country_iso3")
    assert not any(note.startswith(("lifted-above:", "clamped-below:")) for note in pwt["why"])
    answers = [i for i, r in enumerate(results) if "pattern:any-country->param" in r["why"]]
    for operation in ("ine_gdp", "ons_gdp", "stat_finland_gdp"):
        assert ranks.get(operation, len(ranks)) > max(answers), (operation, ranks.get(operation))


@pytest.mark.parametrize("query", ["GDP in bn", "bn GDP"])
def test_a_two_letter_word_keeps_no_national_source_in_place(catalog, query: str) -> None:
    """Denmark's GDP table names "bn" in its summary; two letters are too
    short to be a word that only it answers."""
    row = next(r for r in search_catalog(catalog, query, limit=200)
               if r["operation_id"] == "statistical_agencies_statbank_dk_gdp")
    assert "clamped-below:any-country-answers" in row["why"], row["why"]


def test_the_euro_areas_penalty_ranks_denmarks_harmonised_index_below(catalog) -> None:
    """Denmark's EU-harmonised price index names the EU in its summary;
    "EU inflation" names the euro area, so the wrong-country penalty ranks
    it below every operation that takes the country. As every national
    source beside the euro area named alone, it falls below every operation
    that is none as well, at the floor of the ranking, where a score of zero
    lists it no more."""
    rows = search_catalog(catalog, "EU inflation", limit=2000)
    ranks = {row["operation_id"]: i for i, row in enumerate(rows)}
    answers = [ranks[row["operation_id"]] for row in rows
               if "pattern:any-country->param" in row["why"]]
    assert answers
    rank = ranks.get("statistical_agencies_statbank_dk_hicp")
    assert rank is None or rank > max(answers), ranks


def test_an_equal_score_never_ranks_a_national_source_first() -> None:
    """Equal scores fell back on operation_id order, so a national source
    could still rank above an operation that takes the country. An operation
    in neither group keeps its slot between them."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint, EndpointParameter

    country = EndpointParameter(name="country", location="query")
    # The country boost stands in for the path and the description: a tie.
    takes = Endpoint(operation_id="world_widget", method="GET", path="/x",
                     summary="Inflation", parameters=[country])
    national = Endpoint(operation_id="ine_widget", method="GET", path="/inflation",
                        summary="Inflation", description="Inflation")
    neither = Endpoint(operation_id="jj_widget", method="GET", path="/inflation",
                       summary="Inflation", description="Inflation")
    tied = Catalog(source="test", endpoints=[national, neither, takes])
    results = search_catalog(tied, "inflation", limit=5)
    assert len({r["score"] for r in results}) == 1, results
    assert [r["operation_id"] for r in results] == ["world_widget", "jj_widget", "ine_widget"]
    assert "lifted-above:national-sources" in results[0]["why"], results[0]["why"]
    assert "clamped-below:any-country-answers" in results[2]["why"], results[2]["why"]


@pytest.mark.parametrize(("texts", "bases"), [
    (["Credit-to-GDP gaps"], {"gdp"}),
    (["Government debt to GDP"], {"gdp"}),
    (["credit_to_gdp"], {"gdp"}),
    (["Debt as percent of GDP"], {"gdp"}),
    (["Debt as per cent of GDP"], {"gdp"}),
    (["Debt (% of GDP)"], {"gdp"}),
    (["Exports as a share of GDP"], {"gdp"}),
    (["GDP and debt to GDP"], set()),  # named on its own as well
    (["Debt to GDP", "Quarterly GDP"], set()),  # in another field
    (["Credit to", "GDP"], set()),  # a ratio never spans two fields
    (["Converted into GDP terms"], set()),  # "into" is no ratio
    (["Number of years of CPI"], set()),  # "of" alone is no ratio
    (["Price to earnings"], set()),  # no country statistic
])
def test_a_statistic_named_only_as_the_base_of_a_ratio(texts: list[str], bases: set[str]) -> None:
    from sugra_api_mcp.catalog.search import _ratio_base_statistics

    assert _ratio_base_statistics(texts) == bases


@pytest.mark.parametrize("query", ["GDP", "real GDP", "GDP forecast", "gdp per capita"])
def test_a_ratio_to_gdp_answers_no_question_about_gdp(catalog, query: str) -> None:
    """The credit-to-GDP gap ranked first for "GDP": it measures credit
    against GDP and names GDP only as the base of the ratio."""
    results = search_catalog(catalog, query, limit=200)
    assert "bis_credit_gap" not in [r["operation_id"] for r in results[:5]], results[:5]
    gap = next(r for r in results if r["operation_id"] == "bis_credit_gap")
    assert "pattern:any-country->param" not in gap["why"], gap["why"]


@pytest.mark.parametrize("query", ["credit to GDP gap", "credit-to-GDP gap"])
def test_a_question_that_names_the_ratio_still_finds_it(catalog, query: str) -> None:
    """A question that names GDP only as the base of a ratio asks for the
    ratio, and the operation that names it so answers it."""
    answer_row(catalog, query, "bis_credit_gap")


@pytest.mark.parametrize("query", [
    "Japan GDP", "Germany GDP", "GDP of France", "France GDP", "euro GDP", "Japan real GDP",
])
def test_a_ratio_to_gdp_answers_no_question_about_a_named_countrys_gdp(catalog, query: str) -> None:
    """The credit-to-GDP gap ranked third for "Japan GDP" and second for
    "GDP of France": GDP, the base of its ratio, earned it the country boost."""
    results = search_catalog(catalog, query, limit=200)
    assert "bis_credit_gap" not in [r["operation_id"] for r in results[:5]], results[:5]
    gap = next((r for r in results if r["operation_id"] == "bis_credit_gap"), None)
    assert gap is None or "pattern:country->param" not in gap["why"], gap["why"]


@pytest.mark.parametrize("query", ["credit to GDP gap for Japan", "Japan credit to GDP gap"])
def test_a_named_countrys_ratio_question_still_finds_the_ratio(catalog, query: str) -> None:
    answer_row(catalog, query, "bis_credit_gap")


@pytest.mark.parametrize(("text", "numerators"), [
    ("government debt to GDP", {"gdp": {"government", "debt"}}),
    ("debt-to-GDP", {"gdp": {"debt"}}),
    ("debt % of GDP", {"gdp": {"debt"}}),
    ("debt as a percent of GDP", {"gdp": {"debt"}}),
    ("budget deficit as a share of GDP", {"gdp": {"budget", "deficit"}}),
    ("debt ratio to GDP", {"gdp": {"debt"}}),
    ("credit to GDP gap", {"gdp": {"credit"}}),
    ("credit to GDP and debt to GDP", {"gdp": {"credit", "debt"}}),
    # Each base reads only the words back to the ratio before it.
    ("credit to inflation and government debt to GDP",
     {"inflation": {"credit"}, "gdp": {"government", "debt"}}),
    ("debt to GDP and ratio to GDP", {"gdp": {"debt"}}),
    ("ratio to GDP", {}),  # nothing before the ratio that measures
    ("share of GDP", {}),
    # Function words, request verbs, numbers and the words that say when,
    # where or how much measure nothing.
    ("what is the ratio to GDP", {}),
    ("show me the share of GDP", {}),
    ("what's the share of GDP", {}),
    ("whats the ratio to GDP", {}),
    ("get the ratio to GDP", {}),
    ("2024 ratio to GDP", {}),
    ("annual ratio to GDP", {}),
    ("quarterly share of GDP", {}),
    ("which country has the highest ratio to GDP", {}),
    ("which country has the highest debt to GDP", {"gdp": {"debt"}}),
    # Every phrasing of the numerator reads it.
    ("government debt 80% of GDP", {"gdp": {"government", "debt"}}),
    ("government debt is 80% of GDP", {"gdp": {"government", "debt"}}),
    ("debt 2024 ratio to GDP", {"gdp": {"debt"}}),
    ("debt and deficit to GDP", {"gdp": {"debt", "deficit"}}),
    ("debt and budget deficit to GDP", {"gdp": {"debt", "budget", "deficit"}}),
    ("exports or imports as a share of GDP", {"gdp": {"exports", "imports"}}),
    ("debt, deficit and spending to GDP", {"gdp": {"debt", "deficit", "spending"}}),
    ("in 2020, debt to GDP", {"gdp": {"debt"}}),
    ("GDP and debt to GDP", {"gdp": {"debt"}}),  # a country statistic is none
    ("M2 to GDP", {"gdp": {"m2"}}),
    ("inflation to GDP", {}),  # a country statistic is no numerator
    ("price to earnings", {}),  # no country statistic as the base
    ("GDP", {}),
])
def test_the_numerator_of_a_ratio(text: str, numerators: dict[str, set[str]]) -> None:
    from sugra_api_mcp.catalog.search import _ratio_numerators

    assert _ratio_numerators(text) == numerators


@pytest.mark.parametrize(("numerator", "token"), [
    ("taxes", "tax"), ("tax", "taxes"), ("liabilities", "liability"), ("liability", "liabilities"),
    ("debts", "debt"), ("debt", "debts"), ("expenses", "expense"), ("expense", "expenses"),
    ("gases", "gas"), ("gas", "gases"), ("assets", "asset"), ("loss", "loss"),
])
def test_a_numerator_matches_its_singular_and_its_plural(numerator: str, token: str) -> None:
    from sugra_api_mcp.catalog.search import _names_any

    assert _names_any(frozenset({numerator}), frozenset({token}))


@pytest.mark.parametrize(("numerator", "token"), [
    ("rates", "rat"), ("loss", "los"), ("gas", "ga"), ("debt", "credit"),
])
def test_a_numerator_matches_no_other_word(numerator: str, token: str) -> None:
    from sugra_api_mcp.catalog.search import _names_any

    assert not _names_any(frozenset({numerator}), frozenset({token}))


@pytest.mark.parametrize("query", [
    "government debt to GDP",
    "debt % of GDP",
    "debt as a percent of GDP",
    "debt-to-GDP",
    "debts to GDP",
    "household debt to GDP",
    "deficit to GDP",
    "budget deficit as a percent of GDP",
    "exports to GDP",
    "tax revenue as a percent of GDP",
    "debt to gross domestic product",
    "government debt 80% of GDP",
    "government debt is 80% of GDP",
    "debt and deficit to GDP",
    "which country has the highest debt to GDP",
])
def test_a_ratio_with_another_numerator_answers_no_ratio_question(catalog, query: str) -> None:
    """The credit-to-GDP gap ranked first for "government debt to GDP": it
    names GDP as the base of a ratio, but of credit, never of debt."""
    results = search_catalog(catalog, query, limit=200)
    assert results[0]["operation_id"] != "bis_credit_gap", results[:3]
    gap = next(r for r in results if r["operation_id"] == "bis_credit_gap")
    assert "pattern:any-country->param" not in gap["why"], gap["why"]


@pytest.mark.parametrize("query", ["government debt to GDP", "debt to GDP"])
def test_a_ratio_question_ranks_first_an_operation_that_names_its_measure(
        catalog, query: str) -> None:
    """GDP per capita ranked first for "government debt to GDP", an
    operation that names GDP but no debt."""
    from sugra_api_mcp.catalog.search import _profile

    answer_row(catalog, query, of_any_country(
        catalog, lambda row: ("debt" in _profile(catalog.get(row["operation_id"])).text
                              and "pattern:any-country->param" in row["why"])))


@pytest.mark.parametrize("query", ["national debt to GDP", "domestic debt to GDP"])
def test_a_nation_word_names_no_national_source(catalog, query: str) -> None:
    """"national debt to GDP" ranked Spain's quarterly national accounts
    first, on the word their summary holds: the word says the debt is a
    nation's, whichever nation the question means."""
    answer_row(catalog, query, of_any_country(catalog, _accepts("macro_country_profile")))


def test_gdp_per_capita_keeps_the_operation_that_names_it_first(catalog) -> None:
    answer_row(catalog, "GDP per capita", of_any_country(
        catalog, _accepts("owid_growth_population")))


@pytest.mark.parametrize("query", [
    "credit-to-GDP",
    "private credit to GDP",
    "credit to GDP ratio",
    "bank credit as a percent of GDP",
    "ratio to GDP",  # names no numerator
    "what is the ratio to GDP",
    "2024 ratio to GDP",
])
def test_a_ratio_question_with_its_own_numerator_finds_the_ratio(catalog, query: str) -> None:
    answer_row(catalog, query, "bis_credit_gap")


@pytest.mark.parametrize(("summary", "query", "answers"), [
    ("Government debt to GDP", "government debt to GDP", True),
    ("Government debts to GDP", "government debt to GDP", True),
    ("Credit-to-GDP gaps", "government debt to GDP", False),
    # The plural of either side: "taxes" and "tax", "liabilities" and "liability".
    ("Tax revenue to GDP", "taxes to GDP", True),
    ("Taxes to GDP", "tax to GDP", True),
    ("External liabilities to GDP", "external liability to GDP", True),
    ("Government expense to GDP", "government expenses to GDP", True),
    # A number between the numerator and its base hides neither.
    ("Credit-to-GDP gaps", "government debt 80% of GDP", False),
    ("Government debt to GDP", "government debt 80% of GDP", True),
    # Either of two numerators joined by "and" answers.
    ("Government debt to GDP", "debt and deficit to GDP", True),
    ("Credit-to-GDP gaps", "debt and deficit to GDP", False),
    ("Government debt to GDP", "debt and budget deficit to GDP", True),
    ("Government debt to GDP", "debt or private credit to GDP", True),
    ("Credit-to-GDP gaps", "government debt is 80% of GDP", False),
    ("Government debt to GDP", "government debt is 80% of GDP", True),
    # A numerator answers only its own base: credit is measured against
    # inflation here, and GDP against debt.
    ("Credit-to-GDP gaps", "credit to inflation and government debt to GDP", False),
    ("Government debt to GDP", "credit to inflation and government debt to GDP", True),
])
def test_an_operation_that_names_the_numerator_answers_the_ratio(
    summary: str, query: str, answers: bool,
) -> None:
    from sugra_api_mcp.catalog.models import Catalog, Endpoint, EndpointParameter

    country = EndpointParameter(name="country", location="query")
    ratio = Endpoint(operation_id="world_ratio", method="GET", path="/ratio",
                     summary=summary, parameters=[country])
    results = search_catalog(Catalog(source="test", endpoints=[ratio]), query, limit=1)
    assert ("pattern:any-country->param" in results[0]["why"]) is answers, results[0]["why"]


@pytest.mark.parametrize("query,places,words", [
    ("yen inflation", {"JP"}, {"yen"}),
    ("JPY inflation", {"JP"}, {"jpy"}),
    ("dollars inflation", {"US"}, {"dollars"}),
    ("Mexican peso inflation", {"MX"}, {"mexican", "peso"}),
    ("GBP CPI", {"GB"}, {"gbp"}),
    ("yuan GDP", {"CN"}, {"yuan"}),
    # The statistic in other words.
    ("yen consumer prices", {"JP"}, {"yen"}),
    ("dollar gross domestic product", {"US"}, {"dollar"}),
    ("pound jobless rate", {"GB"}, {"pound"}),
    ("yen consumer confidence", {"JP"}, {"yen"}),
    ("yen consumer spending", set(), set()),
    # A unit, a market, a weight or a word of several currencies: no place.
    ("GDP in dollars", set(), set()),
    ("coffee price in dollars and inflation", set(), set()),
    ("yen and inflation", set(), set()),
    ("dollar exchange rate and inflation", set(), set()),
    ("pound of coffee inflation", set(), set()),
    ("peso inflation", set(), set()),
    ("euro area inflation", set(), set()),
])
def test_a_currency_right_before_a_country_statistic_names_its_issuer(
    query: str, places: set[str], words: set[str],
) -> None:
    from sugra_api_mcp.catalog.aliases import currency_statistic_places

    assert currency_statistic_places(query) == (frozenset(places), frozenset(words))


@pytest.mark.parametrize("query,key", [
    ("yen inflation", "jp/cpi"),
    ("JPY inflation", "jp/cpi"),
    ("euro inflation", "eu/cpi"),
    ("dollars inflation", "us/cpi"),
    ("pound inflation", "gb/cpi"),
    ("GBP CPI", "gb/cpi"),
    ("euro unemployment", "eu/unrate"),
    ("yen consumer prices", "jp/cpi"),
    ("euro jobless rate", "eu/unrate"),
    ("dollar gross domestic product", "us/gdp"),
])
def test_a_currency_before_a_statistic_asks_about_its_country(catalog, query: str, key: str) -> None:
    """"yen inflation" ranked the composite country profile first, for any
    country, and not the inflation of Japan."""
    answer_row(catalog, query, lambda row: key in [series["key"] for series in row.get("macro_keys") or []])


@pytest.mark.parametrize("query", ["euro unemployment", "euro GDP"])
def test_the_word_that_names_the_currency_is_no_topic(catalog, query: str) -> None:
    """The euro area's balance of payments names the euro and answers
    neither statistic: the word names the place, as "Germany" does in
    "Germany unemployment", and takes no boost for the country."""
    row = next(r for r in search_catalog(catalog, query, limit=2000)
               if r["operation_id"] == "ecb_balance_of_payments")
    assert "pattern:country->param" not in row["why"], row["why"]


@pytest.mark.parametrize("query,key", [
    ("Japan consumer price index", "jp/cpi"),
    ("consumer price index Japan", "jp/cpi"),
    ("UK consumer price index", "gb/cpi"),
    ("Germany consumer prices index", "de/cpi"),
    ("Japan CPI index", "jp/cpi"),
    ("yen consumer price index", "jp/cpi"),
    ("US consumer price index", "us/cpi"),
])
def test_the_consumer_price_index_spelled_out_is_the_cpi(catalog, query: str, key: str) -> None:
    """Titles outside the US say "Consumer Prices" and no "index": "Japan
    consumer price index" found no key and ranked an equity index quote
    first on the word "index", while "Japan CPI" found jp/cpi."""
    answer_row(catalog, query, macro_key(key))


@pytest.mark.parametrize(("query", "place"), [
    ("yen inflation", "JP"),
    ("franc inflation", "CH"),
    ("pound inflation", "GB"),
    ("dollar inflation", "US"),
])
def test_a_currency_before_a_statistic_lists_no_other_country(catalog, query: str, place: str) -> None:
    from sugra_api_mcp.catalog.search import _source_country

    for row in search_catalog(catalog, query, limit=3):
        country = _source_country(catalog.get(row["operation_id"]))
        assert country in (None, place), (query, row["operation_id"], country)


@pytest.mark.parametrize("query", [
    "EU inflation", "euro area inflation", "eurozone inflation", "European Union inflation",
])
def test_the_euro_area_lists_no_other_country(catalog, query: str) -> None:
    """"EU inflation" listed the inflation of Argentina and US TIPS among its
    first answers: the euro area is the place of no national source."""
    from sugra_api_mcp.catalog.search import _source_country

    rows = search_catalog(catalog, query, limit=10)
    answer_row(catalog, query, lambda row: "eu/cpi" in [s["key"] for s in row.get("macro_keys") or []], rows=rows)
    for row in rows:
        country = _source_country(catalog.get(row["operation_id"]))
        assert country is None, (query, row["operation_id"], country)


def test_the_euro_areas_unemployment_answers_first(catalog) -> None:
    """Few operations answer unemployment, so national sources stay among
    the first ten under the wrong-country penalty; the euro area's own
    series answers first."""
    answer_row(catalog, "EU unemployment",
               lambda row: "eu/unrate" in [s["key"] for s in row.get("macro_keys") or []])


@pytest.mark.parametrize(("query", "named"), [
    ("EU inflation", True), ("euro zone GDP", True), ("Germany vs EU inflation", True),
    ("euro inflation", False), ("European stocks", False), ("Europe inflation", False),
])
def test_the_euro_area_is_named_in_its_own_words(query: str, named: bool) -> None:
    from sugra_api_mcp.catalog.macro_keys import query_names_euro_area

    assert query_names_euro_area(query) is named


@pytest.mark.parametrize("query", ["EU inflation", "eurozone inflation"])
def test_the_euro_area_keeps_the_operations_that_take_a_country(catalog, query: str) -> None:
    """The euro area is no country those operations boost for, so they keep
    the any-country reading right below the euro area's own series."""
    rows = search_catalog(catalog, query, limit=5)
    for answer in ("macro_country_profile", "worldbank_country_overview"):
        _, row = answer_rows(catalog, query, (macro_key("eu/cpi"), answer), rows=rows, ordered=True)
        assert "pattern:any-country->param" in row["why"], row["why"]


def test_a_country_beside_the_euro_area_keeps_its_own_sources(catalog) -> None:
    rows = search_catalog(catalog, "Germany vs EU inflation", limit=10)
    german = [row for row in rows if row["operation_id"].startswith("destatis_")]
    assert german, [row["operation_id"] for row in rows]
    assert not any("clamped-below:country-answers" in row["why"] for row in german)


@pytest.mark.parametrize("query", [
    "GDP in dollars",  # a unit
    "inflation in dollars",
    "coffee price in dollars and inflation",
    "yen and inflation",  # a market beside the statistic
])
def test_a_currency_elsewhere_in_the_question_names_no_place(catalog, query: str) -> None:
    rows = search_catalog(catalog, query, limit=2000)
    assert not [row["operation_id"] for row in rows if "pattern:country->param" in row["why"]]
    assert any("pattern:any-country->param" in row["why"] for row in rows)


def test_a_named_country_or_a_listing_wins_over_a_currency(catalog) -> None:
    """A currency names its country only where nothing else names a place:
    Turkey's inflation in euros, the chip maker's price."""
    for row in search_catalog(catalog, "euro inflation in Turkey", limit=5):
        assert not [series for series in row.get("macro_keys") or []
                    if series["key"].startswith("eu/")], row
    for row in search_catalog(catalog, "AMD inflation", limit=2000):
        assert "pattern:country->param" not in row["why"], row


@pytest.mark.parametrize("query,ticker", [
    ("TLT inflation", "TLT"),
    ("TLT since 2020", "TLT"),
    ("IEF yield", "IEF"),
    ("XLK flows", "XLK"),
])
def test_a_bond_or_sector_fund_is_a_listing_without_an_equity_word(catalog, query: str, ticker: str) -> None:
    """"TLT inflation" asks about the bond fund: it took the any-country
    reading and ranked the composite country profile first."""
    assert detect_tickers(query) == [ticker]
    answer_row(catalog, query,
               lambda row: bool({"pattern:ticker->quotes_symbol", "pattern:ticker->etf_symbol"} & set(row["why"])))


@pytest.mark.parametrize("query,first", [
    ("SPY flows", "etf_symbol_flows"),
    ("XLK flows", "etf_symbol_flows"),
    ("TLT flows", "etf_symbol_flows"),
    ("SPY snapshot", "etf_symbol_snapshot"),
    ("QQQ quote", "etf_symbol_quote_cboe"),
    ("XLF sector weightings", "etf_symbol_sector_weightings_history"),
    ("SPY top holdings changes", "etf_symbol_top_holdings_changes"),
    ("how did SPY's top holdings change", "etf_symbol_top_holdings_changes"),
])
def test_an_etf_ticker_reaches_the_etf_operations(catalog, query: str, first: str) -> None:
    """"SPY flows" ranked a company cash flow statement first and the ETF's
    own flows below the top 60: the ticker boosted only the quotes."""
    row = answer_row(catalog, query, first)
    assert "pattern:ticker->etf_symbol" in row["why"], row


@pytest.mark.parametrize("query", ["SPY ETF", "TLT ETF", "XLK ETF", "SPY ETFs"])
def test_an_etf_ticker_beside_etf_alone_ranks_the_snapshot_first(catalog, query: str) -> None:
    """The word "etf" lifts every per-ETF operation equally; the derived
    flows came first on operation_id order."""
    answer_row(catalog, query, "etf_symbol_snapshot")


@pytest.mark.parametrize("query,expected", [
    ("SPY", "quotes_symbol_price"),
    ("SPY flows", "etf_symbol_flows"),
    ("SPY ETF flows", "etf_symbol_flows"),
    ("AAPL SPY", "quotes_symbol_multiple"),
    ("SPY vs TLT", "quotes_symbol_multiple"),
])
def test_an_etf_ticker_asked_more_than_etf_keeps_its_first_answer(
        catalog, query: str, expected: str) -> None:
    answer_row(catalog, query, expected)


@pytest.mark.parametrize("query", ["SPY ETF price", "SPY TLT ETF"])
def test_the_snapshot_wins_no_tie_beyond_one_ticker_and_etf(catalog, query: str) -> None:
    """Another word or another ticker leaves the ties on operation_id order:
    the Cboe quote stays ahead of the snapshot it ties."""
    ids = [r["operation_id"] for r in search_catalog(catalog, query, limit=10)]
    assert ids.index("etf_symbol_quote_cboe") < ids.index("etf_symbol_snapshot"), ids


@pytest.mark.parametrize("query", [
    "SPY holdings", "SPY top holdings", "Show me VOO's NAV, AUM and top holdings",
])
def test_holdings_are_no_change_in_them(catalog, query: str) -> None:
    """The changes to an ETF's top holdings answer "top" and "holdings" only
    beside a word for change: VOO's top holdings ranked the churn between two
    dates first."""
    rows = search_catalog(catalog, query, limit=2000)
    answer_row(catalog, query, "etf_symbol_holdings_sec", rows=rows)
    changes = next(row for row in rows if row["operation_id"] == "etf_symbol_top_holdings_changes")
    assert "pattern:ticker->etf_symbol" not in changes["why"], changes


@pytest.mark.parametrize("query", ["SPY changes", "SPY churn", "what changed in SPY"])
def test_a_change_is_no_holdings_change(catalog, query: str) -> None:
    """And a word for change answers it only beside "top" or "holdings": "SPY
    changes" says nothing about holdings."""
    rows = search_catalog(catalog, query, limit=2000)
    assert rows[0]["operation_id"] != "etf_symbol_top_holdings_changes", rows[0]
    changes = next(row for row in rows if row["operation_id"] == "etf_symbol_top_holdings_changes")
    assert "pattern:ticker->etf_symbol" not in changes["why"], changes


@pytest.mark.parametrize("query,first", [
    # The topic word picks the quotes.
    ("SPY price", "quotes_symbol_price"),
    ("SPY cash flow", "quotes_symbol_periodicity_cash_flow"),
    ("SPY dividends", "quotes_symbol_actions"),
    ("AAPL cash flow", "quotes_symbol_periodicity_cash_flow"),
])
def test_an_etf_ticker_keeps_the_quotes_its_topic_names(catalog, query: str, first: str) -> None:
    answer_row(catalog, query, first)


@pytest.mark.parametrize("query", ["TLT", "SPY today", "AAPL flows", "AAPL holdings", "NVDA snapshot"])
def test_an_etf_boost_needs_an_etf_ticker_and_a_topic_word(catalog, query: str) -> None:
    """A stock ticker never lifts the ETF operations, and an ETF ticker
    alone, or beside a word only an ETF operation's description holds
    ("today"), lifts none of them and keeps the quotes an answer."""
    rows = search_catalog(catalog, query, limit=2000)
    answer_row(catalog, query, "quotes_symbol_", rows=rows)
    assert not [row for row in rows if "pattern:ticker->etf_symbol" in row["why"]]


@pytest.mark.parametrize("query", ["SPY flows crypto", "SPY peering traceroute flows"])
def test_crypto_or_network_context_suppresses_the_etf_boost(catalog, query: str) -> None:
    """The ETF boost takes the ticker gate the quotes take, which crypto
    context and network dominance switch off."""
    assert ETF_TICKERS.intersection(detect_tickers(query))
    rows = search_catalog(catalog, query, limit=2000)
    assert not [row for row in rows if any(
        reason in row["why"] for reason in ("pattern:ticker->etf_symbol", "pattern:ticker->quotes_symbol"))]


@pytest.mark.parametrize("query", ["PCE inflation", "HICP inflation", "TIPS inflation", "CPI inflation"])
def test_a_statistic_acronym_is_no_listing(query: str) -> None:
    assert detect_tickers(query) == []


@pytest.mark.parametrize("query", [
    "TLT since 2020", "SPY since 2020", "AAPL over the last five years",
    "How has QQQ done over the past decade?", "AAPL in 2008",
    # Level with a description-only word ("aapl", "month"): the tie default.
    "AAPL over the last month",
    # The period words narrow nothing: "last" and "year" found futures.
    "Tesla stock last year", "Tesla stock 5 years", "Apple stock since 2020",
    # "price" beside a period asks for the prices over it: the word, and the
    # aliases that read it as the current quote, ranked the quote first.
    "AAPL price since 2020", "TLT price over the last five years", "AAPL prices since 2020",
    "Apple stock price since 2020", "Tesla share price last year",
])
def test_a_listing_and_a_period_ask_for_the_price_history(catalog, query: str) -> None:
    """"TLT since 2020" ranked the dividends and splits first: the ticker
    scores the listing operations equally and their names broke the tie."""
    row = answer_row(catalog, query, "quotes_symbol_historical")
    assert "pattern:period->history" in row["why"], row


@pytest.mark.parametrize("query,named", [
    ("TLT since 2020", True), ("AAPL past week", True), ("SPY a month ago", True),
    ("AAPL over the last month", True), ("TLT over the decades", True),
    ("IWM Russell 2000", False), ("AAPL 2020", False), ("AAPL since open", False),
    ("AAPL 15 minutes ago", False), ("AAPL last close", False),
])
def test_a_period_is_days_or_longer(query: str, named: bool) -> None:
    assert query_names_a_period(query) is named


@pytest.mark.parametrize("query,words", [
    ("Tesla stock last year", {"last", "year"}), ("TLT since 2020", {"since", "2020"}),
    ("AAPL over the past five years", {"years"}), ("AAPL last close", set()),
])
def test_the_words_that_name_a_period(query: str, words: set[str]) -> None:
    assert query_period_words(query) == words


@pytest.mark.parametrize("query,first", [
    ("AAPL dividends since 2020", "quotes_symbol_actions"),
    ("NVDA earnings since 2020", "earnings"),
])
def test_a_period_leaves_the_operation_a_topic_word_names(catalog, query: str, first: str) -> None:
    answer_row(catalog, query, first)


@pytest.mark.parametrize("query", ["TLT", "XLE oil", "XLF banks", "PLTR today"])
def test_a_listing_no_word_narrows_asks_for_its_price(catalog, query: str) -> None:
    """No word lifts the price above the listing's other operations: it ranks
    on the tie order, at the score of a sibling listing operation."""
    rows = search_catalog(catalog, query, limit=5)
    row = answer_row(catalog, query, "quotes_symbol_price", rows=rows)
    assert "pattern:period->history" not in row["why"], row
    siblings = [r for r in rows if r["operation_id"].startswith("quotes_symbol_") and r is not row]
    assert any(r["score"] == row["score"] for r in siblings), rows


@pytest.mark.parametrize("query", [
    "AAPL price", "AAPL price today", "AAPL 52 week high price", "Apple stock price",
    # A period beside a word that asks for the price now keeps the quote.
    "AAPL current price since 2020",
    "What is the latest price for NVDA and how has it moved over the past week?",
])
def test_a_listing_price_with_no_period_or_asked_now_is_the_current_quote(catalog, query: str) -> None:
    answer_row(catalog, query, "quotes_symbol_price")


@pytest.mark.parametrize("query", [
    "inflation since 2020", "GDP of France since 2010",
    # No period of days or longer, or a listing named like a period word.
    "AAPL since open", "AAPL 15 minutes ago", "AAPL versus AGO", "AAPL dividend history",
    # A number in a name, and several listings with a period.
    "IWM Russell 2000", "TLT SPY since 2020",
])
def test_no_listing_period_lifts_no_price_history(catalog, query: str) -> None:
    rows = search_catalog(catalog, query, limit=2000)
    assert not any("pattern:period->history" in row["why"] for row in rows)


@pytest.mark.parametrize("query", ["TLT SPY", "TLT SPY since 2020"])
def test_several_listings_ask_for_their_prices(catalog, query: str) -> None:
    """No description names TLT or SPY: the tie order alone lifts the
    several-listings operation among the first rows."""
    assert len(detect_tickers(query)) == 2
    rows = search_catalog(catalog, query, limit=5)
    row = answer_row(catalog, query, "quotes_symbol_multiple", rows=rows)
    assert any(r["score"] == row["score"] and r["operation_id"].startswith("quotes_symbol_")
               for r in rows if r is not row), rows


def test_several_listings_one_described_ask_for_their_prices(catalog) -> None:
    assert len(detect_tickers("AAPL vs MSFT")) == 2
    answer_row(catalog, "AAPL vs MSFT", "quotes_symbol_multiple")


# ---- A statistic named in other words ------------------------------------------------

@pytest.mark.parametrize("query,spelled", [
    ("consumer prices", {"cpi": {"consumer", "prices"}}),
    ("consumer-price index", {"cpi": {"consumer", "price"}}),
    ("gross domestic products", {"gdp": {"gross", "domestic", "products"}}),
    ("jobless rate", {"unemployment": {"jobless"}}),
    ("consumer prices and the jobless rate",
     {"cpi": {"consumer", "prices"}, "unemployment": {"jobless"}}),
    # Named in its own word as well: the other words still name it.
    ("unemployment and jobless claims", {"unemployment": {"jobless"}}),
    ("current accounts", {"current account": {"current", "accounts"}}),
    ("government bond yields", {"bond yield": {"bond", "yields"}}),
    ("10Y yield", {"bond yield": {"10y", "yield"}}),
    ("10-year yield", {"bond yield": {"10", "year", "yield"}}),
    ("trade balances", {"trade balance": {"trade", "balances"}}),
    ("consumer confidence", {"consumer confidence": {"consumer", "confidence"}}),
    # Other statistics, part of a spelling, another word: none.
    ("consumer spending", {}),
    ("producer prices", {}),
    ("domestic product", {}),
    ("joblessness", {}),
    ("account", {}),
    ("current price", {}),
    ("bond", {}),
    ("dividend yield", {}),
    ("CPI", {}),
])
def test_a_statistic_named_in_other_words(query: str, spelled: dict[str, set[str]]) -> None:
    from sugra_api_mcp.catalog.aliases import spelled_country_statistics

    assert spelled_country_statistics(query) == {
        statistic: frozenset(words) for statistic, words in spelled.items()
    }


@pytest.mark.parametrize("query,rewritten", [
    ("debt to gross domestic product", "debt to gdp"),
    ("Debt as percent of Gross-Domestic-Products", "debt as percent of gdp"),
    ("consumer price index", "cpi index"),
    ("jobless claims", "unemployment claims"),
    ("domestic product", "domestic product"),
    ("consumer pricing", "consumer pricing"),
    ("superjobless rate", "superjobless rate"),
])
def test_a_statistic_in_other_words_is_written_as_its_word(query: str, rewritten: str) -> None:
    from sugra_api_mcp.catalog.aliases import with_statistic_words

    assert with_statistic_words(query) == rewritten


@pytest.mark.parametrize("query,word", [
    ("consumer prices", "CPI"),
    ("consumer price index", "CPI"),
    ("gross domestic product", "GDP"),
    ("jobless rate", "unemployment rate"),
    ("jobless claims", "unemployment claims"),
    ("jobless rate and inflation", "unemployment rate and inflation"),
    # The base of a ratio, in either spelling.
    ("debt to gross domestic product", "debt to GDP"),
    ("government debt as percent of gross domestic product", "government debt as percent of GDP"),
    ("credit to gross domestic product gap", "credit to GDP gap"),
    # Both spellings in one question.
    ("gross domestic product and GDP growth", "GDP growth"),
])
def test_a_statistic_in_other_words_ranks_as_its_own_word(catalog, query: str, word: str) -> None:
    """"consumer prices" ranked Spain's price index first and "jobless rate"
    Finland's unemployment: the question names no place, as "CPI" and
    "unemployment rate" name none, and is answered by its word's answer."""
    literal = search_catalog(catalog, word, limit=1)[0]["operation_id"]
    answer_row(catalog, query, of_any_country(catalog, _accepts(literal)))


@pytest.mark.parametrize("query", [
    "consumer prices", "consumer price index", "gross domestic product", "jobless rate",
    "jobless claims", "GDP and gross domestic product per capita",
])
def test_a_statistic_in_other_words_asks_for_any_country(catalog, query: str) -> None:
    """The question names no place: the operations that take the country
    answer it, and no national source ranks among the first three."""
    from sugra_api_mcp.catalog.search import _source_country

    rows = search_catalog(catalog, query, limit=2000)
    assert any("pattern:any-country->param" in row["why"] for row in rows), query
    for row in rows[:3]:
        assert _source_country(catalog.get(row["operation_id"])) is None, (query, row["operation_id"])


def test_a_national_source_that_names_the_statistic_in_other_words_answers_it() -> None:
    """A national source that writes the CPI as consumer prices answers
    "consumer prices" as one that writes CPI does, so it gives its slot to
    the operation that takes the country."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint, EndpointParameter

    country = EndpointParameter(name="country", location="query")
    takes = Endpoint(operation_id="world_widget", method="GET", path="/x",
                     summary="CPI", parameters=[country])
    national = Endpoint(operation_id="ine_widget", method="GET", path="/consumer-prices",
                        summary="Consumer prices", description="Consumer prices")
    tiny = Catalog(source="test", endpoints=[national, takes])
    results = search_catalog(tiny, "consumer prices", limit=5)
    assert [r["operation_id"] for r in results] == ["world_widget", "ine_widget"], results
    assert "clamped-below:any-country-answers" in results[1]["why"], results[1]["why"]


@pytest.mark.parametrize("query", [
    "Spain CPI", "Spain consumer prices", "Spain consumer price index",
    "Spain GDP", "Spain gross domestic product",
])
def test_a_named_country_keeps_its_own_source_first_in_other_words(catalog, query: str) -> None:
    """A question that names a place is read in its own words: Spain's own
    source answers "Spain consumer prices" first, as it answers "Spain CPI"."""
    from sugra_api_mcp.catalog.search import _source_country

    answer_row(catalog, query, lambda row: _source_country(catalog.get(row["operation_id"])) == "ES")


@pytest.mark.parametrize("query", [
    "consumer spending", "consumer credit", "consumer sentiment", "producer prices",
    "house price index", "domestic product", "national accounts",
])
def test_the_other_words_of_a_spelling_ask_for_no_country(catalog, query: str) -> None:
    for row in search_catalog(catalog, query, limit=2000):
        assert not _ANY_COUNTRY_NOTES & set(row["why"]), (row["operation_id"], row["why"])


# ---- Currency words, a country prefix, a singular strait ---------------------------

def test_every_currency_named_in_words_is_known_by_its_code() -> None:
    from sugra_api_mcp.catalog.aliases import _KNOWN_CURRENCIES, CURRENCY_NAMES

    named = set(CURRENCY_NAMES.values())
    assert named <= _KNOWN_CURRENCIES, sorted(named - _KNOWN_CURRENCIES)


def test_a_lowercase_code_word_is_a_known_currency_code() -> None:
    from sugra_api_mcp.catalog.aliases import _KNOWN_CURRENCIES, _LOWERCASE_CODE_WORDS

    assert {word.upper() for word in _LOWERCASE_CODE_WORDS} <= _KNOWN_CURRENCIES
    assert {"pen", "cop", "gel"} <= _LOWERCASE_CODE_WORDS


@pytest.mark.parametrize("query", [
    "price of a pen in dollars", "cop salary in dollars", "hair gel price in euros",
])
def test_a_lowercase_english_word_names_no_currency(query: str) -> None:
    from sugra_api_mcp.catalog.aliases import detect_fx_request

    assert detect_fx_request(query) is None


@pytest.mark.parametrize("query,currencies", [
    ("PEN to USD", ("PEN", "USD")),
    ("COP to USD", ("COP", "USD")),
    ("GEL to USD", ("GEL", "USD")),
])
def test_a_capital_code_still_names_its_currency(catalog, query: str, currencies: tuple[str, ...]) -> None:
    from sugra_api_mcp.catalog.aliases import detect_fx_request

    fx = detect_fx_request(query)
    assert fx is not None and (fx.currencies, fx.pair) == (currencies, True)
    answer_row(catalog, query, "forex_convert")


@pytest.mark.parametrize("query,ticker", [("AMD stock price", "AMD"), ("COP stock price", "COP")])
def test_a_currency_code_that_is_also_a_listing_stays_a_ticker(query: str, ticker: str) -> None:
    assert detect_tickers(query) == [ticker]


def test_no_country_prefix_misses_the_operation_it_is_named_for(catalog) -> None:
    """A trailing underscore misses the operation the prefix names itself:
    "weather_us_forecast_" never stepped weather_us_forecast down."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES

    ids = {endpoint.operation_id for endpoint in catalog.endpoints}
    missed = [prefix for prefix in SOURCE_COUNTRY_PREFIXES if prefix.endswith("_") and prefix[:-1] in ids]
    assert not missed, missed


def test_a_question_about_another_country_steps_the_us_forecast_down(catalog) -> None:
    from sugra_api_mcp.catalog.search import WRONG_COUNTRY_PENALTY, _score

    endpoint = catalog.get("weather_us_forecast")
    plain, _ = _score(endpoint, ["weather", "forecast"], {}, **_SCORE_FLAGS)
    stepped, _ = _score(endpoint, ["weather", "forecast"], {}, penalty_countries={"FR"}, **_SCORE_FLAGS)
    assert plain - stepped == WRONG_COUNTRY_PENALTY


@pytest.mark.parametrize("query", ["Turkish strait", "Turkish straits", "ships through the Turkish strait"])
def test_the_turkish_strait_is_named_in_the_singular_and_the_plural(query: str) -> None:
    from sugra_api_mcp.catalog.aliases import detect_named_operations

    assert detect_named_operations(query).operations == {"maritime_chokepoints_activity": "turkish strait"}


# ---- The US territories, and two names in one question ------------------------------
# The National Weather Service warns, forecasts and observes for Puerto Rico,
# Guam, the US Virgin Islands, American Samoa and the Northern Mariana Islands.
# Marked a national source of the United States alone, it was stepped down as
# another country's source there: a worldwide forecast, a network outage list
# and an air-quality forecast ranked first.

_NWS_ALERTS = {"weather_nws_alerts_active", "weather_us_alerts"}


@pytest.mark.parametrize("query,expected", [
    ("weather alerts puerto rico", _NWS_ALERTS),
    ("active weather alerts in puerto rico", _NWS_ALERTS),
    ("guam weather alerts", _NWS_ALERTS),
    ("nws alerts guam", _NWS_ALERTS),
    ("weather alerts us virgin islands", _NWS_ALERTS),
    ("american samoa weather alerts", _NWS_ALERTS),
    ("northern mariana islands weather alerts", _NWS_ALERTS),
    ("nws forecast puerto rico", {"weather_nws_forecast", "weather_nws_forecast_hourly"}),
    ("weather stations in puerto rico", {"weather_nws_stations"}),
    ("radar guam", {"weather_nws_radar_stations"}),
])
def test_the_weather_service_answers_for_the_us_territories(catalog, query: str, expected: set[str]) -> None:
    answer_row(catalog, query, expected)


@pytest.mark.parametrize("query", ["weather alerts in mexico", "weather alerts venezuela"])
def test_the_weather_service_still_steps_down_for_another_country(catalog, query: str) -> None:
    top_3 = [r["operation_id"] for r in search_catalog(catalog, query, limit=3)]
    assert not any(op.startswith(("weather_nws_", "weather_us_")) for op in top_3), top_3


@pytest.mark.parametrize("query", ["Puerto Rico GDP", "Guam GDP", "American Samoa GDP", "American Samoan GDP"])
def test_a_territory_gdp_question_finds_no_weather_text_product(catalog, query: str) -> None:
    """The word "product" of gross domestic product matches the weather
    service's text product listing, which therefore serves no territory."""
    top = search_catalog(catalog, query, limit=1)[0]["operation_id"]
    assert not top.startswith("weather_"), top


def test_a_source_that_also_serves_a_place_is_no_foreign_source_there(catalog) -> None:
    from sugra_api_mcp.catalog.search import _is_foreign_source

    alerts = catalog.get("weather_nws_alerts_active")
    assert not _is_foreign_source(alerts, {"PR"})
    assert not _is_foreign_source(alerts, {"GU", "MX"})
    assert _is_foreign_source(alerts, {"MX"})
    assert _is_foreign_source(catalog.get("weather_nws_product_type_id_location_id_latest"), {"PR"})


def test_every_place_a_source_also_serves_belongs_to_a_live_national_source(catalog) -> None:
    """A prefix that matches no operation serves nothing, and an operation
    that is no national source has no country to add places to."""
    from sugra_api_mcp.catalog.aliases import SOURCE_ALSO_SERVES, SOURCE_COUNTRY_PREFIXES

    ids = [endpoint.operation_id for endpoint in catalog.endpoints]
    for prefix, places in SOURCE_ALSO_SERVES.items():
        matched = [op for op in ids if op.startswith(prefix)]
        assert matched, prefix
        for op in matched:
            countries = {c for p, c in SOURCE_COUNTRY_PREFIXES.items() if op.startswith(p)}
            assert countries and countries.isdisjoint(places), (prefix, op, countries)


def test_a_word_of_another_operations_name_is_silenced() -> None:
    from sugra_api_mcp.catalog.models import Endpoint
    from sugra_api_mcp.catalog.search import _score

    endpoint = Endpoint(operation_id="gas_hub_price", method="GET", path="/x",
                        summary="Hub gas price", toolset="markets")
    terms = ["oil", "price", "henry", "hub"]
    _, why = _score(endpoint, terms, {}, named_words=frozenset(terms),
                    own_named_words=frozenset({"henry", "hub"}),
                    named_operations={"gas_hub_price": "henry hub", "oil_spot": "oil price"},
                    **_SCORE_FLAGS)
    assert "summary:hub" in why and "summary:price" not in why, why


def _scored_words(why: list[str]) -> set[str]:
    return {reason.split(":", 1)[1] for reason in why if not reason.startswith("name:")}


@pytest.mark.parametrize("query,operation,other_name", [
    ("oil price and henry hub", "commodities_energy_natural_gas", {"oil", "price"}),
    ("oil price and henry hub", _OIL, {"henry", "hub"}),
    ("ttf and brent", "commodities_commodity_id", {"brent"}),
    ("trucking freight rates and oil price", _TRUCKING, {"oil"}),
])
def test_in_a_question_with_two_names_each_operation_scores_its_own(
    catalog, query: str, operation: str, other_name: set[str],
) -> None:
    """The commodity operation's description lists Brent, and "ttf and
    brent" ranked it first on the oil's name as well as its own."""
    results = {r["operation_id"]: r for r in search_catalog(catalog, query, limit=3)}
    assert operation in results, list(results)
    assert not _scored_words(results[operation]["why"]) & other_name, results[operation]["why"]


@pytest.mark.parametrize("query", [
    "Tesla stock", "Apple stock", "Microsoft stock", "Amazon stock chart", "Berkshire stock",
    "Buy Tesla stock", "Is Tesla Stock up",
])
def test_a_company_named_before_stock_lands_its_listing(catalog, query: str) -> None:
    """The query "Tesla stock" ranked the Japanese treasury-stock filings
    first, on the word "stock": a company named before it asks for its listing."""
    answer_row(catalog, query, "quotes_symbol_")


@pytest.mark.parametrize("query", [
    # A kind of stock, a stopword, a place, a word an operation names, crypto
    # context, and the plural, which names a sector as often as a company.
    "Treasury stock", "Common stock", "Penny stock", "Tech stock", "Which stock should I buy",
    "My stock", "Chinese stock", "Bank stock", "Energy stock", "Bitcoin stock",
    "Pharma stocks", "Tesla stocks",
])
def test_a_word_before_stock_that_names_no_company_reads_no_listing(catalog, query: str) -> None:
    for result in search_catalog(catalog, query, limit=5):
        assert "pattern:ticker->quotes_symbol" not in result["why"], (query, result["operation_id"])


@pytest.mark.parametrize("query", ["treasury stock Toyota", "Toyota treasury stock"])
def test_treasury_stock_with_a_company_keeps_the_filings(catalog, query: str) -> None:
    answer_row(catalog, query, "edinet_ticker_treasury_stock")


@pytest.mark.parametrize("query", ["Tesla stock", "TSLA stock", "Apple stock", "PEN stock",
                                   "Buy Tesla stock"])
def test_stock_after_a_listing_name_ranks_the_price_first(catalog, query: str) -> None:
    """"Tesla stock" ranked the splits first, on the word "stock" their
    summary holds, above the price."""
    answer_row(catalog, query, "quotes_symbol_price")


def test_a_listing_question_that_names_the_splits_keeps_them_first(catalog) -> None:
    answer_row(catalog, "Tesla stock splits", "quotes_symbol_splits")


def test_the_words_a_catalog_names_are_read_once(catalog) -> None:
    from sugra_api_mcp.catalog.search import _catalog_named_words

    assert _catalog_named_words(catalog) is _catalog_named_words(catalog)


@pytest.mark.parametrize("query", [
    "MSFT revenue", "MSFT revenue over the last five years", "NVDA revenue growth",
    "AAPL quarterly revenue", "AAPL sales", "AAPL profit margin", "TSLA operating margin",
    "Tesla stock profit",
])
def test_a_listing_revenue_sales_profit_or_margin_is_its_income_statement(
        catalog, query: str) -> None:
    """"MSFT revenue" ranked the batch quotes first, on the ticker their
    description names, and "AAPL sales" the fund purchase info, on its "sales
    loads": the income statement names those words in its description alone."""
    row = answer_row(catalog, query, "quotes_symbol_periodicity_income_statement")
    assert "pattern:statement-word->income-statement" in row["why"], row


@pytest.mark.parametrize("query,expected", [
    # A word an operation's id, summary and path all hold still picks it.
    ("AAPL revenue estimates", "quotes_symbol_forward_estimates"),
    ("AAPL revenue timeseries", "quotes_symbol_timeseries"),
    ("AAPL profit margin statistics", "quotes_symbol_statistics"),
    # A fund has no income statement.
    ("SPY sales", "quotes_symbol_fund_purchase_info"),
])
def test_a_listing_statement_word_beside_a_stronger_word_or_a_fund(
        catalog, query: str, expected: str) -> None:
    answer_row(catalog, query, expected)


@pytest.mark.parametrize("query", ["retail sales", "tax revenue", "US retail sales"])
def test_a_statement_word_with_no_listing_is_no_income_statement(catalog, query: str) -> None:
    ids = [hit["operation_id"] for hit in search_catalog(catalog, query, limit=3)]
    assert "quotes_symbol_periodicity_income_statement" not in ids, ids


@pytest.mark.parametrize("query,series", [
    ("compare US and Japan GDP", "us/gdp,jp/gdp"),
    ("US GDP vs Japan GDP", "us/gdp,jp/gdp"),
    ("US unemployment and inflation", "us/unrate,us/cpi"),
    ("US CPI and core CPI", "us/cpi,us/core-cpi"),
    ("Compare unemployment in the US vs the Eurozone", "us/unrate,eu/unrate"),
])
def test_a_question_about_several_series_calls_them_in_one(catalog, query: str, series: str) -> None:
    """Two series, or one series of two places: the multi-series operation
    answers first, and its one call names every key."""
    row = answer_row(catalog, query, "macro_multi")
    assert "first:several-series" in row["why"], row
    assert [key["key"] for key in row["macro_keys"]] == series.split(","), row
    assert row["params"] == {"series": series}, row


@pytest.mark.parametrize("query", [
    # A join the series' own title spells.
    "US imports of goods and services",
    "US CPI less food and energy",
    # One spread series.
    "US 10-year vs 2-year treasury",
    # A part that names only a span of time.
    "US federal debt level now and its 10-year trend",
    "US GDP",
    # A part that names only a place every topic already has: which series it
    # asks for is not read, so nothing is routed rather than part of it.
    "US GDP and Japan inflation compared with US",
])
def test_a_question_about_one_series_stays_off_the_multi_series_operation(catalog, query: str) -> None:
    ids = [hit["operation_id"] for hit in search_catalog(catalog, query, limit=3)]
    assert ids[0] != "macro_multi", ids


@pytest.mark.parametrize("query,series", [
    # A list of places apart from the topics: every topic for every place.
    ("Compare GDP and inflation in the US and Japan", {"us/gdp", "jp/gdp", "us/cpi", "jp/cpi"}),
    # Each part names its own place.
    ("US GDP and Japan inflation", {"us/gdp", "jp/cpi"}),
    ("US unemployment and inflation in Japan", {"us/unrate", "jp/cpi"}),
])
def test_each_series_of_a_question_is_asked_for_the_places_it_names(
        catalog, query: str, series: set[str]) -> None:
    row = answer_row(catalog, query, "macro_multi")
    assert {key["key"] for key in row["macro_keys"]} == series, row


@pytest.mark.parametrize("query,word_only,first", [
    ("daily streamflow Potomac", {"sec_edgar_daily_index_by_form", "short_interest_daily_volume"},
     "environment_usgs_water_dv"),
    ("cost of trucking accidents", {"blockchain_charts_mining"}, "transport_road_events"),
    ("Phoenix temperature last summer", {"nbp_fx_last"}, "v2_weather_history"),
])
def test_a_generic_word_alone_carries_no_hit_beside_a_subject(
        catalog, query: str, word_only: set[str], first: str) -> None:
    """"daily", "cost" and "last" name no subject: an operation they alone
    matched ranked above the one that says streamflow or road events, which
    now answers first."""
    results = search_catalog(catalog, query, limit=5)
    ids = [hit["operation_id"] for hit in results]
    assert word_only.isdisjoint(ids), ids
    answer_row(catalog, query, first, rows=results)


def test_a_subject_word_only_a_cut_hit_matches_drops_no_generic_hit(catalog) -> None:
    """A hit whose score falls to zero or below is cut and never returned, so
    the subject word it alone matched is no subject the answer holds: the
    generic word keeps its operations, as it does on its own. The retired
    operation matches the three subject words in three fields each, so it
    scores above zero before its successor, which matches nothing, clamps it
    to -1."""
    words = ["quokka", "wombat", "numbat"]
    cut = catalog.model_copy(update={"endpoints": [
        endpoint.model_copy(update={
            "summary": f"{endpoint.summary} {' '.join(words)}",
            "description": f"{endpoint.description} {' '.join(words)}",
            "keywords": [*endpoint.keywords, *words],
            "deprecated": True, "replaced_by": "geocoding_status"})
        if endpoint.operation_id == "transport_road_events" else endpoint
        for endpoint in catalog.endpoints]})
    every = search_catalog(cut, "daily quokka wombat numbat", limit=50)
    assert "transport_road_events" not in [hit["operation_id"] for hit in every], every
    answer_row(cut, "daily quokka wombat numbat", "sec_edgar_daily_index_by_form", rows=every)


@pytest.mark.parametrize("query,word_only", [
    ("daily last streamflow", {"snb_fx_daily", "bcb_fx", "cnb_fx", "macro_country_section"}),
    ("daily global streamflow", {"maritime_chokepoints_activity", "maritime_chokepoints_panama_transits",
                                 "maritime_ports_activity", "news_wikipedia_pageviews_aggregate"}),
])
def test_the_coverage_count_of_two_generic_words_is_no_subject_word(
        catalog, query: str, word_only: set[str]) -> None:
    """A hit that matches two generic words carries the coverage count "2";
    the count is a mark, not a word the question said, so it must not keep
    the hit beside the operation that says streamflow."""
    results = search_catalog(catalog, query, limit=5)
    ids = [hit["operation_id"] for hit in results]
    assert word_only.isdisjoint(ids), ids
    answer_row(catalog, query, "environment_usgs_water_dv", rows=results)


@pytest.mark.parametrize("mark", [
    "clamped-below:live", "lifted-above:national-sources", "first:several-series", "coverage:2",
    "geo-mismatch:JP", "geo-uncovered:CA,MX", "cb-mismatch:boe_", "deprecated->transport_road_events",
    # A kind no part of the search writes today stands for the next mark.
    "later-mark:streamflow",
])
def test_a_mark_on_a_hit_is_no_word_the_question_said(mark: str) -> None:
    from sugra_api_mcp.catalog.search import _generic_only, _matched_values

    assert _matched_values([mark]) == []
    assert _generic_only(["summary:daily", mark])
    assert not _generic_only([mark])


# The module-level functions of search.py whose strings write no reason: the
# reason helpers themselves and the over-long query reply.
_NO_REASON_FUNCTIONS = frozenset({"_reason", "_successor_pointer", "_reason_parts", "query_limit_error"})


def _literal_parts(expr: object) -> list:
    """The string literals an expression is spelled from: the expression
    itself, the parts of a concatenation or an f-string and both branches of
    a conditional, but nothing inside a call or a name, so a reason a call
    builds there is still read."""
    import ast

    if isinstance(expr, ast.Constant):
        return [expr]
    if isinstance(expr, ast.BinOp):
        return _literal_parts(expr.left) + _literal_parts(expr.right)
    if isinstance(expr, ast.JoinedStr):
        return [part for part in expr.values if isinstance(part, ast.Constant)]
    if isinstance(expr, ast.IfExp):
        return _literal_parts(expr.body) + _literal_parts(expr.orelse)
    return []


def _reason_kinds_written(source: str) -> set[str]:
    """The kind of every reason the source writes through _reason, read from
    the literal kind of each call. Any other string holding ":" or "->" is a
    reason written past the helper - whole, split, formatted or joined - and
    fails, as does a _reason call whose kind is no literal and a _reason that
    is passed around instead of called. Docstrings hold no reason, and
    neither do the literals a regular expression's pattern, an exception's
    message or a _reason call's value is spelled from (_literal_parts): a
    value may hold a ":" or a "->", the kind before it is the literal. Every
    call or name inside those is still read."""
    import ast

    tree = ast.parse(source)
    passed: set[int] = set()
    called: set[int] = set()
    kinds: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in _NO_REASON_FUNCTIONS:
            passed.update(id(inner) for inner in ast.walk(node))
    for node in ast.walk(tree):
        if id(node) in passed:
            continue
        if isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            passed.update(id(part) for arg in node.exc.args for part in _literal_parts(arg))
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.args
                and isinstance(node.func.value, ast.Name) and node.func.value.id == "re"):
            passed.update(id(part) for part in _literal_parts(node.args[0]))
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            passed.add(id(node.value))
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_reason":
            called.add(id(node.func))
            kind = node.args[0] if node.args else None
            assert (len(node.args) == 2 and not node.keywords and isinstance(kind, ast.Constant)
                    and isinstance(kind.value, str)), f"line {node.lineno}: a reason kind that is no literal"
            kinds.add(kind.value)
            passed.update(id(part) for part in [kind, *_literal_parts(node.args[1])])
    for node in ast.walk(tree):
        if id(node) in passed:
            continue
        if isinstance(node, ast.Name) and node.id == "_reason":
            assert id(node) in called, f"line {node.lineno}: _reason passed around instead of called"
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            assert ":" not in node.value and "->" not in node.value, (
                f"line {node.lineno}: {node.value!r} writes a reason past _reason")
    return kinds


def test_the_reason_guard_reads_every_reason_written_through_the_helper() -> None:
    source = (
        'why.append(_reason("summary", term))\n'
        'why.insert(0, _reason("pattern", f"cb->{prefix}"))\n'
        'note = _reason("clamped-below", "any" if passed else "subject")\n'
        'why.append(_reason("pattern", "cb->" + prefix if prefix else "cb->any"))\n'
        'marks = [*why, _reason("first", "several-series")]\n'
        '_RE = re.compile(r"\\b(?:" + "|".join(names) + r")\\b")\n'
        'raise ValueError("query_too_long: past the bounds")\n'
        'def f():\n    """A docstring: with a colon and an -> arrow."""\n'
        'def query_limit_error():\n    return {"hint": "characters: name the series"}\n'
    )
    assert _reason_kinds_written(source) == {"summary", "pattern", "clamped-below", "first"}


@pytest.mark.parametrize("writer", [
    'why.append("summary:x")',
    'why.append(f"summary:{v}")',
    'why.extend(["later-match:x"])',
    'why.append("later" + "-match:x")',
    'why.append("later-match" + ":" + v)',
    'why.append("{}:{}".format(kind, v))',
    'why.append("%s:%s" % (kind, v))',
    'why.append(":".join((kind, v)))',
    'why.append(f"mark {kind}:{v}")',
    'why.append(f"{kind}:{v}")',
    'why.append("top10:x")',
    'why.append("Later:x")',
    'why.append(kind + "->" + v)',
    'why.append(_reason(kind, v))',
    'why.append(_reason("summary", value=v))',
    'add = _reason',
    'why.append(_reason("summary", _reason))',
    'raise ValueError(why.append("summary:x"))',
    'raise ValueError("bad " + str(why.append("summary:x")))',
    'why.append(re.sub(pattern, "summary:x", v))',
    'why.append(re.sub(r"\\s" + str(why.append("summary:x")), "", v))',
    'def g():\n    def query_limit_error():\n        why.append("later:x")',
])
def test_the_reason_guard_refuses_a_reason_written_past_the_helper(writer: str) -> None:
    with pytest.raises(AssertionError):
        _reason_kinds_written(writer + "\n")


def test_every_reason_search_writes_goes_through_the_checked_helper() -> None:
    """A kind written but named in neither set would read as a mark with no
    one deciding it; a renamed match kind would silently stop arming the
    generic-word filter. Both sets must also hold only kinds still written."""
    import inspect

    from sugra_api_mcp.catalog import search
    from sugra_api_mcp.catalog.search import _MARK_KINDS, _MATCH_KINDS

    kinds = _reason_kinds_written(inspect.getsource(search))
    assert _MATCH_KINDS.isdisjoint(_MARK_KINDS)
    assert kinds == _MATCH_KINDS | _MARK_KINDS, (
        sorted(kinds - _MATCH_KINDS - _MARK_KINDS), sorted((_MATCH_KINDS | _MARK_KINDS) - kinds))
    assert all(callable(getattr(search, name, None)) for name in _NO_REASON_FUNCTIONS)


@pytest.mark.parametrize("kind", ["later-match", "top10", "Summary", "summary ", "", "deprecated", "summary:x"])
def test_the_reason_helper_refuses_a_kind_named_in_neither_set(kind: str) -> None:
    from sugra_api_mcp.catalog.search import _reason

    with pytest.raises(ValueError):
        _reason(kind, "x")


def test_the_reason_helpers_write_what_the_search_wrote_before() -> None:
    from sugra_api_mcp.catalog.search import _reason, _reason_parts, _successor_pointer

    assert _reason("summary", "daily") == "summary:daily"
    assert _reason("coverage", 2) == "coverage:2"
    assert _reason("pattern", "ticker->markets") == "pattern:ticker->markets"
    assert _successor_pointer("geocoding_status") == "deprecated->geocoding_status"
    assert _reason_parts("alias:consumer price index") == ("alias", "consumer price index")
    assert _reason_parts("deprecated->geocoding_status") == ("", "")


@pytest.mark.parametrize("match", [
    "summary:streamflow", "alias:consumer price index", "name:currency pair", "macro-key:us/gdp",
    "pattern:ticker->markets", "toolset-intent:weather",
])
def test_a_match_beside_a_generic_word_keeps_the_hit(match: str) -> None:
    from sugra_api_mcp.catalog.search import _generic_only

    assert not _generic_only(["summary:daily", match])


@pytest.mark.parametrize("query,first", [
    ("status", "geocoding_status"),
    ("market status", "market_status"),
    ("daily", "sec_edgar_daily_index_by_form"),
])
def test_a_generic_word_with_no_subject_beside_it_still_finds_its_operations(
        catalog, query: str, first: str) -> None:
    answer_row(catalog, query, first)


def test_a_clamped_retired_operation_is_no_subject_word(catalog) -> None:
    """A retired operation with no successor is marked when it is clamped
    below the live ones; that mark is not a word the question said, so it
    must not drop the live daily tables and leave the retired one alone."""
    retired = catalog.model_copy(update={"endpoints": [
        endpoint.model_copy(update={"deprecated": True, "replaced_by": None})
        if endpoint.operation_id == "short_interest_daily_volume" else endpoint
        for endpoint in catalog.endpoints]})
    answer_row(retired, "daily", "sec_edgar_daily_index_by_form")


@pytest.mark.parametrize("query", [
    "Buy Tesla stock", "AAPL over the last five years", "TLT SPY since 2020", "AAPL sales",
])
def test_a_listing_operations_description_scores_nothing_in_a_listing_question(
        catalog, query: str) -> None:
    """A description spells out every field a listing operation returns:
    "Buy Tesla stock" ranked the fund purchase info and the analyst
    recommendations above the price, on the "buy" their descriptions hold."""
    for row in search_catalog(catalog, query, limit=2000):
        if row["operation_id"].startswith("quotes_symbol_"):
            assert not any(reason.startswith("description:") for reason in row["why"]), row


def test_a_listing_operations_description_still_scores_outside_a_listing_question(
        catalog) -> None:
    row = answer_row(catalog, "fund sales loads", "quotes_symbol_fund_purchase_info")
    assert "description:fund" in row["why"], row


@pytest.mark.parametrize("query", [
    "Germany current account", "current account", "Japan current account balance",
])
def test_the_external_pressure_heuristic_is_computed_from_the_current_account(
        catalog, query: str) -> None:
    """Its description names the current account outlook as an input:
    "Germany current account" found it above the country profile."""
    row = next((row for row in search_catalog(catalog, query, limit=2000)
                if row["operation_id"] == "imf_signals_external_pressure_country"), None)
    assert row is None or not any(
        reason.endswith((":current", ":account")) for reason in row["why"]), row


def test_the_external_pressure_heuristic_keeps_its_own_question(catalog) -> None:
    answer_row(catalog, "Germany external pressure", "imf_signals_external_pressure_country")


_OECD_INPUT_REASONS = (":earnings", ":government", ":gross", ":national", ":wage")


@pytest.mark.parametrize("query", [
    "government debt to GDP", "national debt to GDP", "ratio to GDP", "wages by country",
    "average earnings", "gross domestic product",
])
def test_the_oecd_indicator_names_its_tax_bases_and_survey_method_as_inputs(
        catalog, query: str) -> None:
    """Its description names the base and the setter of its tax rates ("in
    percent of gross wage earnings", "the central government rate") and the
    method of its surveys ("national methodology"): "government debt to GDP"
    and "national debt to GDP" found it above the country profile, "ratio to
    GDP" above the credit-to-GDP gap and "wages by country" above the ILO."""
    row = next((row for row in search_catalog(catalog, query, limit=2000)
                if row["operation_id"] == "oecd_country_indicator"), None)
    assert row is None or not any(
        reason.endswith(_OECD_INPUT_REASONS) for reason in row["why"]), row


def test_a_wage_the_oecd_indicator_names_only_as_a_tax_base_earns_no_country_boost(
        catalog) -> None:
    """The spelling "wage" of the wage statistic is a word it names only as an
    input, so it is no wage the operation answers for any country."""
    row = next((row for row in search_catalog(catalog, "wages by country", limit=2000)
                if row["operation_id"] == "oecd_country_indicator"), None)
    assert row is not None, "the OECD indicator is among no results for 'wages by country'"
    assert "pattern:any-country->param" not in row["why"], row


@pytest.mark.parametrize("query", [
    "Germany top personal income tax rate",
    "OECD business confidence",
])
def test_the_oecd_indicator_keeps_its_own_questions(catalog, query: str) -> None:
    answer_row(catalog, query, "oecd_country_indicator")


# One country's confidence and tendency surveys, bundled by the 2026-11-06
# resync: each answers for its own country alone, every operation of it
# served under one API path.
_CONFIDENCE_SOURCES = (
    ("gus_", "PL", "/api/v1/gus/"),
    ("statistical_agencies_cbs_confidence_", "NL",
     "/api/v1/statistical-agencies/cbs-confidence/"),
    ("statistical_agencies_cbs_israel_", "IL",
     "/api/v1/statistical-agencies/cbs-israel-confidence/"),
    ("central_banks_nbb_", "BE", "/api/v1/central-banks/nbb/"),
    ("statistical_agencies_czso_", "CZ", "/api/v1/statistical-agencies/czso/"),
    ("statistical_agencies_dst_", "DK", "/api/v1/statistical-agencies/dst-confidence/"),
    ("statistical_agencies_nier_", "SE",
     "/api/v1/statistical-agencies/nier-economic-tendency/"),
    ("macro_consumer_sentiment_switzerland", "CH", "/api/v1/macro/consumer-sentiment/switzerland"),
    ("macro_consumer_confidence_canada_weekly", "CA",
     "/api/v1/macro/consumer-confidence/canada/weekly"),
    ("macro_manufacturing_survey_us_south_atlantic", "US",
     "/api/v1/macro/manufacturing-survey/us-south-atlantic"),
)


@pytest.mark.parametrize("prefix,country,path", _CONFIDENCE_SOURCES)
def test_a_single_country_confidence_survey_carries_its_country(
        catalog, prefix: str, country: str, path: str) -> None:
    """The prefix tags every operation it catches with one country, so it
    may catch only that source's: an operation of another source whose id
    began with the same stem would be read as that country's alone."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES

    assert SOURCE_COUNTRY_PREFIXES.get(prefix) == country, prefix
    caught = {e.operation_id: e.path for e in catalog.endpoints
              if e.operation_id.startswith(prefix)}
    assert caught, f"{prefix} catches no operation"
    stray = {op: p for op, p in caught.items() if not p.startswith(path)}
    assert not stray, (prefix, stray)


def _national_sources(rows: list[dict]) -> dict[str, str]:
    """The national sources among the rows, each with its country."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES

    return {
        row["operation_id"]: country
        for row in rows
        for prefix, country in SOURCE_COUNTRY_PREFIXES.items()
        if row["operation_id"].startswith(prefix)
    }


@pytest.mark.parametrize("query", [
    "consumer confidence", "consumer confidence index",
])
def test_consumer_confidence_with_no_country_ranks_the_any_country_indicator_first(
        catalog, query: str) -> None:
    """The OECD indicator serves consumer confidence for any area; Statistics
    Poland's survey ranked first for "consumer confidence", and after the
    2026-11-27 resync the EU's indicator and ISTAT's."""
    answer_row(catalog, query, of_any_country(catalog, _accepts("oecd_country_indicator")))


@pytest.mark.parametrize("query", [
    "latest consumer confidence", "corporate tax rate by country",
])
def test_the_latest_value_of_every_country_ranks_the_country_table_first(
        catalog, query: str) -> None:
    """The Sugra Macro country tables hold the latest value per country of
    consumer confidence, business confidence and the corporate tax rate, so a
    question for the latest value or a value by country is theirs; the OECD
    indicator, which answers one country a call, comes right after."""
    results = search_catalog(catalog, query, limit=5)
    answer_rows(catalog, query, (
        of_any_country(catalog, _accepts("macro_country_tables_table")),
        of_any_country(catalog, _accepts("oecd_country_indicator"))),
                rows=results, ordered=True)


@pytest.mark.parametrize("query,own,first", [
    ("consumer confidence Poland", "gus_consumer_confidence", None),
    ("Netherlands consumer confidence", "statistical_agencies_cbs_confidence_series", None),
    ("Denmark consumer confidence", "statistical_agencies_dst_confidence_series", None),
    ("Israel consumer confidence", "statistical_agencies_cbs_israel_confidence_series", None),
    ("Belgium consumer confidence", "central_banks_nbb_consumer_confidence", None),
    ("Canada consumer confidence", "macro_consumer_confidence_canada_weekly", None),
    # The three CZSO operations tie, ordered by id, behind the OECD indicator
    # and the two country tables: one of them ranks in the first five.
    ("Czech consumer confidence", "statistical_agencies_czso_", None),
    ("Japan consumer confidence", None, "oecd_country_indicator"),
    # Germany has no consumer survey of its own here; the European
    # Commission's harmonised survey serves it.
    ("consumer confidence Germany", None, "eurostat_consumer_confidence"),
])
def test_consumer_confidence_of_a_named_country_finds_no_other_countrys_survey(
        catalog, query: str, own: str | None, first: str | None) -> None:
    """A named country keeps its own survey among the first answers, and no
    other country's survey ranks there: "Czech consumer confidence" and
    "Japan consumer confidence" ranked Statistics Poland's first."""
    from sugra_api_mcp.catalog.aliases import detect_query_countries

    rows = search_catalog(catalog, query, limit=5)
    ids = [row["operation_id"] for row in rows]
    named = detect_query_countries(query)
    foreign = {op: c for op, c in _national_sources(rows).items() if c not in named}
    assert not foreign, (query, foreign, ids)
    if first is not None:
        answer_row(catalog, query, first, rows=rows)
    if own is not None:
        assert any(i == own or (own.endswith("_") and i.startswith(own)) for i in ids), (
            query, ids)


@pytest.mark.parametrize("query,prefix", [
    ("Statistics Poland consumer confidence", "gus_"),
    ("GUS consumer confidence", "gus_"),
    ("CBS consumer confidence", "statistical_agencies_cbs_"),
    ("Statistics Netherlands consumer confidence", "statistical_agencies_cbs_confidence_"),
    ("Statistics Denmark consumer confidence", "statistical_agencies_dst_"),
    ("DST consumer confidence", "statistical_agencies_dst_"),
    ("Czech Statistical Office consumer confidence", "statistical_agencies_czso_"),
    ("NIER economic tendency", "statistical_agencies_nier_"),
    ("National Bank of Belgium consumer confidence", "central_banks_nbb_"),
    ("Swiss consumer sentiment", "macro_consumer_sentiment_switzerland"),
])
def test_a_confidence_question_that_names_its_source_ranks_that_source_first(
        catalog, query: str, prefix: str) -> None:
    """Reading consumer confidence as a statistic every country reports lifts
    the OECD indicator for a question that names no country; a question that
    names the survey's own source still finds that source first."""
    answer_row(catalog, query, lambda row: row["operation_id"].startswith(prefix))


@pytest.mark.parametrize("query", ["unemployment data", "inflation data", "GDP data"])
def test_a_common_word_of_a_source_prefix_names_no_source(catalog, query: str) -> None:
    """"data" is a word of the Hong Kong source's prefix, data_gov_, and of
    countless questions that name no source: its operations stay below the
    answers for whichever country is meant."""
    top_3 = [h["operation_id"] for h in search_catalog(catalog, query, limit=3)]
    assert not [op for op in top_3 if op.startswith("data_gov_")], top_3


def test_a_source_is_named_by_its_own_prefix_word_never_by_a_family_word() -> None:
    from sugra_api_mcp.catalog.models import Endpoint
    from sugra_api_mcp.catalog.search import _source_name_words

    def words(op: str) -> frozenset[str]:
        return _source_name_words(Endpoint(operation_id=op, method="GET", path="/x"))

    assert "cbs" in words("statistical_agencies_cbs_israel_confidence_series")
    assert "nbb" in words("central_banks_nbb_consumer_confidence")
    assert not {"statistical", "agencies"} & words("statistical_agencies_cbs_confidence_series")
    assert not {"central", "banks"} & words("central_banks_nbb_consumer_confidence")
    assert words("macro_country_tables_table") == frozenset()


def test_a_source_a_country_table_names_only_in_its_description_keeps_its_rank(catalog) -> None:
    """The consumer confidence country table says in its description that its
    Israel row comes from the CBS; that word put both country tables and the
    OECD indicator above every CBS operation for "CBS consumer confidence"."""
    ids = [row["operation_id"] for row in search_catalog(catalog, "CBS consumer confidence", limit=5)]
    assert ids[0].startswith("statistical_agencies_cbs_"), ids


_INDICATOR_KEY_RE = re.compile(r"[a-z0-9]+(?:_[a-z0-9]+)*")
_AREA_CODE_RE = re.compile(r"[A-Z]{2,3}[0-9]*")
_EG_MARKER_RE = re.compile(r"e\.g\.", re.IGNORECASE)
_EG_LIST_RE = re.compile(r"\(e\.g\.,?\s+([^)]*)\)", re.IGNORECASE)


def _listed_keys(items: list[object], where: str) -> set[str]:
    """The keys among listed values: an area code (USA, EA20) is skipped, and a
    value that is neither that nor a lowercase key fails, so a format drift
    cannot shrink the set unseen."""
    keys: set[str] = set()
    for item in items:
        assert isinstance(item, str), f"{where}: {item!r} is no indicator key"
        item = item.strip()
        if _AREA_CODE_RE.fullmatch(item):
            continue
        assert _INDICATOR_KEY_RE.fullmatch(item), f"{where}: {item!r} is no indicator key"
        keys.add(item)
    return keys


def _indicator_keys(texts: list[str], parameter_names: set[str]) -> set[str]:
    """The indicator keys the texts name, in every shape the OECD operation's
    texts use: each item of every "(e.g. ...)" list, and every snake_case word
    and every word in backticks that is no parameter name.

    Every "e.g." of a text must open a parenthesised list this reads, and every
    item of it must be a lowercase key or an area code; anything else fails, so
    no format drift shrinks the set unseen. A one-word key written in plain
    prose, outside a list and backticks, cannot be told from the prose words
    the set silences ("gross wage earnings")."""
    keys: set[str] = set()
    for text in texts:
        lists = _EG_LIST_RE.findall(text)
        assert len(lists) == len(_EG_MARKER_RE.findall(text)), (
            f"an e.g. opens no list this reads: {text!r}")
        for listed in lists:
            keys |= _listed_keys(listed.split(","), f"e.g. list {listed!r}")
        keys.update(re.findall(r"\b[a-z0-9]+(?:_[a-z0-9]+)+\b", text))
        keys.update(word for word in re.findall(r"`([a-z0-9_]+)`", text)
                    if word not in parameter_names)
    return keys


def _keys_named_by(keys: set[str], silenced: frozenset[str]) -> dict[str, set[str]]:
    """Each key that a silenced word names, in either number: "wage" names
    average_wages, "earnings" names earning_growth."""
    from sugra_api_mcp.catalog.search import _singulars

    forms = frozenset().union(*(_singulars(word) for word in silenced))
    named = {key: forms & frozenset().union(*(_singulars(part) for part in key.split("_")))
             for key in keys}
    return {key: set(words) for key, words in named.items() if words}


def _oecd_indicator_keys(catalog) -> set[str]:
    endpoint = catalog.get("oecd_country_indicator")
    parameter = next((p for p in endpoint.parameters if p.name == "indicator"), None)
    assert parameter is not None, [p.name for p in endpoint.parameters]
    texts = [endpoint.description, endpoint.summary,
             *(p.description for p in endpoint.parameters)]
    values = [*([] if parameter.example is None else [parameter.example]),
              *(parameter.schema_.get("enum") or [])]
    return (_indicator_keys([text for text in texts if text], {p.name for p in endpoint.parameters})
            | _listed_keys(values, "indicator example or enum"))


def test_no_oecd_indicator_is_named_by_a_word_it_silences(catalog) -> None:
    """The silenced words hold for the whole operation, whichever indicator a
    call asks for, so none may name a series it serves: an earnings or a
    government-debt indicator would lose its own question. No key the catalog
    names does; a resync that names one fails here, and the set must narrow
    first. (Nor did any of the 17 keys the live OECD catalog served on
    2026-11-07, read outside this test.)"""
    from sugra_api_mcp.catalog.aliases import OPERATION_INPUT_WORDS

    keys = _oecd_indicator_keys(catalog)
    assert {"gdp_growth", "cpi", "unemployment", "top_personal_income_tax_rate"} <= keys, keys
    named = _keys_named_by(keys, OPERATION_INPUT_WORDS["oecd_country_indicator"])
    assert not named, named


_SILENCED = frozenset({"earnings", "government", "gross", "national", "wage"})


@pytest.mark.parametrize(("description", "indicator", "named"), [
    # a forbidden key in a later list of the parameter, beside both sentinels
    ("Fetch a series.", "Key (e.g. gdp_growth, cpi). Also (e.g. government_debt_to_gdp).",
     {"government_debt_to_gdp"}),
    # a one-word key in backticks in the operation description
    ("`earnings` is the average earnings series.", "Key (e.g. gdp_growth).", {"earnings"}),
    # the other number of a silenced word, in a key and in a list
    ("average_wages and earning_growth are monthly.", "Key (e.g. gdp_growth).",
     {"average_wages", "earning_growth"}),
    ("Fetch a series.", "Key (e.g. gdp_growth, wages).", {"wages"}),
    # another opener spelling: a newline, a comma, a capital
    ("Fetch a series.", "Key (e.g.\nearnings, gdp_growth, cpi).", {"earnings"}),
    ("Fetch a series (E.g., wages).", "Key (e.g. gdp_growth).", {"wages"}),
])
def test_the_indicator_key_guard_finds_a_key_a_silenced_word_names(
        description: str, indicator: str, named: set[str]) -> None:
    keys = _indicator_keys([description, indicator], {"country", "indicator"})
    assert set(_keys_named_by(keys, _SILENCED)) == named, keys


@pytest.mark.parametrize(("texts", "message"), [
    (["Key (e.g. gdp_growth, Average Wages)."], "is no indicator key"),
    (["Key, e.g. wages, or gdp_growth."], "opens no list"),
    (["Key (e.g. gdp_growth) or e.g. wages."], "opens no list"),
])
def test_the_indicator_key_guard_refuses_a_list_it_cannot_read(
        texts: list[str], message: str) -> None:
    with pytest.raises(AssertionError, match=message):
        _indicator_keys(texts, set())


@pytest.mark.parametrize("values", [["Average wages"], ["gdp_growth", 7]])
def test_the_indicator_key_guard_refuses_an_example_or_enum_value_it_cannot_read(
        values: list[object]) -> None:
    with pytest.raises(AssertionError, match="is no indicator key"):
        _listed_keys(values, "indicator example or enum")


def test_wages_by_country_ranks_the_ilo_earnings_first(catalog) -> None:
    """The ILO earnings answer any country's wages; the OECD indicator ranked
    first while it scored "wage", a word it names only as a tax base."""
    answer_row(catalog, "wages by country", of_any_country(
        catalog, _accepts("ilostat_earnings")))


@pytest.mark.parametrize("query", [
    "wages by country", "average earnings by country", "average wage earnings by country",
])
def test_an_earnings_question_ranks_the_ilo_earnings_above_the_oecd_indicator(
        catalog, query: str) -> None:
    ids = [r["operation_id"] for r in search_catalog(catalog, query, limit=2000)]
    assert "ilostat_earnings" in ids, ids[:10]
    oecd = ids.index("oecd_country_indicator") if "oecd_country_indicator" in ids else len(ids)
    assert ids.index("ilostat_earnings") < oecd, ids[:15]


@pytest.mark.parametrize("query", [
    "government debt to GDP",
    "national debt to GDP",
    "government debt as a percent of GDP",
    "national debt as a percent of GDP",
    "government deficit to GDP",
    "government spending to GDP",
    "government revenue to GDP",
])
def test_a_ratio_slot_goes_to_the_profile_that_names_the_numerator_not_the_oecd_indicator(
        catalog, query: str) -> None:
    """Both answer any country's ratio to GDP. The country profile names the
    numerator; the OECD indicator names "government" and "national" only as
    inputs, so its measures name none and it takes the later slot. Read from
    its whole text, it ranked above the profile for six of these and first
    for five."""
    rows = {r["operation_id"]: r for r in search_catalog(catalog, query, limit=200)}
    ids = list(rows)
    for op in ("macro_country_profile", "oecd_country_indicator"):
        assert op in rows, (op, ids[:10])
        # both hold a slot of the operations that answer any country
        assert "pattern:any-country->param" in rows[op]["why"], (op, rows[op]["why"])
    assert ids.index("macro_country_profile") < ids.index("oecd_country_indicator"), ids[:8]


# One country's sources bundled by the 2026-11-27 resync: each answers for its
# own country alone, every operation of it served under one API path.
_RESYNC_SINGLE_COUNTRY_SOURCES = (
    ("central_banks_cbr_", "RU", "/api/v1/central-banks/cbr/"),
    ("istat_", "IT", "/api/v1/istat/"),
    ("mas_", "SG", "/api/v1/mas/"),
    ("macro_manufacturing_survey_us_plains_mountain", "US",
     "/api/v1/macro/manufacturing-survey/us-plains-mountain"),
    ("energy_grid_market_index", "GB", "/api/v2/energy/grid/market-index"),
    ("entity_us_verify", "US", "/api/v1/entity/us/verify"),
)


@pytest.mark.parametrize("prefix,country,path", _RESYNC_SINGLE_COUNTRY_SOURCES)
def test_a_single_country_source_of_the_resync_carries_its_country(
        catalog, prefix: str, country: str, path: str) -> None:
    """The prefix tags every operation it catches with one country, so it may
    catch only that source's."""
    from sugra_api_mcp.catalog.aliases import SOURCE_COUNTRY_PREFIXES

    assert SOURCE_COUNTRY_PREFIXES.get(prefix) == country, prefix
    caught = {e.operation_id: e.path for e in catalog.endpoints
              if e.operation_id.startswith(prefix)}
    assert caught, f"{prefix} catches no operation"
    stray = {op: p for op, p in caught.items() if not p.startswith(path)}
    assert not stray, (prefix, stray)


@pytest.mark.parametrize("query,prefix", [
    ("Russia consumer sentiment", "central_banks_cbr_"),
    ("Russia inflation expectations", "central_banks_cbr_"),
    ("Bank of Russia inflation expectations", "central_banks_cbr_"),
    ("Italy consumer confidence", "istat_"),
    ("ISTAT consumer confidence", "istat_"),
])
def test_a_single_country_source_of_the_resync_keeps_its_own_country(
        catalog, query: str, prefix: str) -> None:
    answer_row(catalog, query, lambda row: row["operation_id"].startswith(prefix))


@pytest.mark.parametrize("query", [
    "inflation", "CPI", "Sweden CPI", "Netherlands CPI inflation", "Swiss consumer sentiment",
])
def test_the_bank_of_russias_household_survey_answers_no_other_countrys_inflation(
        catalog, query: str) -> None:
    """It names consumer price inflation and the consumer sentiment of Russia
    alone; untagged, it ranked first for questions of no country or another."""
    rows = search_catalog(catalog, query, limit=200)
    ids = [row["operation_id"] for row in rows]
    assert not ids[0].startswith("central_banks_cbr_"), (query, ids[:5])
    for row in rows:
        if row["operation_id"].startswith("central_banks_cbr_"):
            assert {"clamped-below:any-country-answers", "geo-mismatch:RU",
                    "clamped-below:country-answers"} & set(row["why"]), (query, row["why"])


@pytest.mark.parametrize("operation", ["eurostat_consumer_confidence", "eurostat_economic_sentiment"])
def test_the_eu_surveys_cover_the_members_the_euro_area_and_the_candidates(
        catalog, operation: str) -> None:
    """The coverage holds the 27 members, the euro area and nine candidates,
    and no other country."""
    from sugra_api_mcp.catalog.aliases import OPERATION_COUNTRY_COVERAGE

    coverage = OPERATION_COUNTRY_COVERAGE[operation]
    assert "EU" in coverage
    assert len(coverage - {"EU"}) == 27 + 9, sorted(coverage)
    assert {"DE", "FR", "IT", "PL", "NL", "GR", "TR", "UA"} <= coverage
    assert not {"JP", "US", "GB", "CH", "NO", "RU"} & coverage


@pytest.mark.parametrize("query,first", [
    ("EU consumer confidence", "eurostat_consumer_confidence"),
    ("euro area consumer confidence", "eurostat_consumer_confidence"),
    ("eurozone economic sentiment", "eurostat_economic_sentiment"),
])
def test_a_question_that_names_the_euro_area_keeps_the_eu_survey_first(
        catalog, query: str, first: str) -> None:
    """The euro area is one of its places: the clamp that steps it below the
    any-country answers for a question of no place leaves it first here."""
    answer_row(catalog, query, first)


def test_the_eu_survey_steps_below_the_any_country_answers_of_a_question_with_no_place(
        catalog) -> None:
    """It answers for the European places alone: "consumer confidence" ranked
    it first, above the OECD indicator, which answers for any area."""
    rows = search_catalog(catalog, "consumer confidence", limit=10)
    row = next(r for r in rows if r["operation_id"] == "eurostat_consumer_confidence")
    assert "clamped-below:any-country-answers" in row["why"], row["why"]


def test_the_eu_survey_answers_no_country_outside_its_places(catalog) -> None:
    rows = search_catalog(catalog, "Japan consumer confidence", limit=20)
    row = next(r for r in rows if r["operation_id"] == "eurostat_consumer_confidence")
    assert "geo-uncovered:JP" in row["why"], row["why"]


@pytest.mark.parametrize("query,own", [
    ("Netherlands consumer confidence", "statistical_agencies_cbs_confidence_"),
    ("Statistics Netherlands consumer confidence", "statistical_agencies_cbs_confidence_"),
    ("Czech Statistical Office consumer confidence", "statistical_agencies_czso_"),
    ("Poland consumer confidence", "gus_"),
    ("Belgium consumer confidence", "central_banks_nbb_"),
])
def test_a_named_countrys_own_survey_ranks_above_the_eu_survey(
        catalog, query: str, own: str) -> None:
    """The European Commission's survey republishes, for each member, the
    survey a national institute runs: beside a named member that member's own
    source of the question ranks first."""
    results = search_catalog(catalog, query, limit=10)
    ids = [row["operation_id"] for row in results]
    row = answer_row(catalog, query, lambda row: row["operation_id"].startswith(own), rows=results)
    if "eurostat_consumer_confidence" in ids:
        assert ids.index(row["operation_id"]) < ids.index("eurostat_consumer_confidence"), (query, ids)


def test_netherlands_consumer_confidence_steps_the_eu_survey_below_its_own_source(
        catalog) -> None:
    """The EU survey matched the question in more fields than Statistics
    Netherlands' own survey and ranked first."""
    rows = search_catalog(catalog, "Netherlands consumer confidence", limit=10)
    row = next(r for r in rows if r["operation_id"] == "eurostat_consumer_confidence")
    assert "clamped-below:own-source" in row["why"], row["why"]


def test_an_own_source_steps_a_fixed_set_operation_down_only_beside_its_country() -> None:
    """The clamp reads the named country's own source of the question: the
    same fixed-set operation keeps its score beside another country."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint

    region = Endpoint(operation_id="eurostat_consumer_confidence", method="GET",
                      path="/a/consumer-confidence", summary="Consumer confidence",
                      description="Consumer confidence of the EU members")
    own = Endpoint(operation_id="gus_widget", method="GET", path="/b",
                   summary="Poland confidence", description="Consumer confidence of Poland")
    tiny = Catalog(source="test", endpoints=[region, own])
    rows = search_catalog(tiny, "Poland consumer confidence", limit=5)
    assert [r["operation_id"] for r in rows] == ["gus_widget", "eurostat_consumer_confidence"], rows
    assert "clamped-below:own-source" in rows[1]["why"], rows[1]["why"]
    rows = search_catalog(tiny, "France consumer confidence", limit=5)
    assert rows[0]["operation_id"] == "eurostat_consumer_confidence", rows
    assert "clamped-below:own-source" not in rows[0]["why"], rows[0]["why"]


def test_an_own_source_of_another_measure_holds_no_fixed_set_operation_below_it(
        catalog) -> None:
    """The own source must answer every measure word of the question: Italy's
    consumer confidence, on the word "economic" its text holds, held the EU's
    economic sentiment below it for "Italy economic sentiment"."""
    rows = search_catalog(catalog, "Italy economic sentiment", limit=40)
    ids = [row["operation_id"] for row in rows]
    assert "eurostat_economic_sentiment" in ids[:5], ids[:10]
    assert ids.index("eurostat_economic_sentiment") < ids.index("istat_consumer_confidence"), ids
    row = rows[ids.index("eurostat_economic_sentiment")]
    assert "clamped-below:own-source" not in row["why"], row["why"]


@pytest.mark.parametrize("query,first", [
    ("Eurostat economic sentiment Italy", "eurostat_economic_sentiment"),
    ("Eurostat consumer confidence Netherlands", "eurostat_consumer_confidence"),
])
def test_a_question_that_names_the_fixed_set_operations_source_keeps_it_first(
        catalog, query: str, first: str) -> None:
    """Naming the source chooses its operation: "Eurostat consumer confidence
    Netherlands" ranked the EU survey below Statistics Netherlands', and
    "Eurostat economic sentiment Italy" fifteenth."""
    row = answer_row(catalog, query, first)
    assert "clamped-below:own-source" not in row["why"], row["why"]


def test_an_own_source_steps_a_fixed_set_operation_down_unless_the_question_names_its_source(
        ) -> None:
    """The source name is read off the operation's own path, so the clamp
    needs no list of names: the same operation is held below the own source
    until the question names the source it is served under."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint

    region = Endpoint(operation_id="eurostat_consumer_confidence", method="GET",
                      path="/api/v1/regional/consumer-confidence", summary="Consumer confidence",
                      description="Consumer confidence of the EU members")
    own = Endpoint(operation_id="gus_widget", method="GET", path="/api/v1/gus/widget",
                   summary="Poland confidence", description="Consumer confidence of Poland")
    tiny = Catalog(source="test", endpoints=[region, own])
    rows = search_catalog(tiny, "Poland consumer confidence", limit=5)
    assert "clamped-below:own-source" in rows[1]["why"], rows
    rows = search_catalog(tiny, "Regional consumer confidence Poland", limit=5)
    row = next(r for r in rows if r["operation_id"] == "eurostat_consumer_confidence")
    assert "clamped-below:own-source" not in row["why"], row["why"]


@pytest.mark.parametrize("operation", ["macro_country_tables_table",
                                       "macro_country_tables_table_history"])
def test_the_country_tables_example_places_score_nothing(catalog, operation: str) -> None:
    """Their `country` parameter names "United States,Euro Area,Japan" as an
    example of the input: "Japan consumer confidence" ranked them first on it."""
    rows = search_catalog(catalog, "Japan consumer confidence", limit=20)
    row = next(r for r in rows if r["operation_id"] == operation)
    assert "params:japan" not in row["why"], row["why"]


def test_the_market_calendar_names_no_inflation_figure(catalog) -> None:
    """It dates the Turkish central bank's Inflation Reports and holds no
    values: "inflation" ranked it among the operations that answer any
    country's inflation."""
    rows = search_catalog(catalog, "inflation", limit=200)
    row = next((r for r in rows if r["operation_id"] == "market_calendar"), None)
    assert row is None or "params:inflation" not in row["why"], row


@pytest.mark.parametrize("query,numerators", [
    ("national debt to GDP", {"debt"}),
    ("domestic debt to GDP", {"debt"}),
    ("government debt to GDP", {"government", "debt"}),
])
def test_a_nation_word_measures_nothing_in_a_ratio(query: str, numerators: set) -> None:
    """"national debt to GDP" measures debt: the word says whose it is, and the
    indicator panel, which names the Swiss National Bank as a compiler, came
    first for it."""
    from sugra_api_mcp.catalog.aliases import with_statistic_words
    from sugra_api_mcp.catalog.search import _ratio_numerators

    found = _ratio_numerators(with_statistic_words(query))
    assert set().union(*found.values()) == numerators, found


def test_an_answer_that_names_more_of_the_measure_takes_the_earlier_slot() -> None:
    """Both take a country and name GDP; one names the government's debt, the
    other only a government's bond yield, and the second outscored it."""
    from sugra_api_mcp.catalog.models import Catalog, Endpoint, EndpointParameter

    country = EndpointParameter(name="country", location="query")
    yields = Endpoint(operation_id="panel_widget", method="GET", path="/panel",
                      summary="Panel GDP government", parameters=[country],
                      description="GDP, GDP growth, government bond yield, GDP per capita")
    debt = Endpoint(operation_id="profile_widget", method="GET", path="/profile",
                    summary="Profile", parameters=[country],
                    description="government debt to GDP")
    tiny = Catalog(source="test", endpoints=[yields, debt])
    rows = search_catalog(tiny, "government debt to GDP", limit=5)
    assert [r["operation_id"] for r in rows] == ["profile_widget", "panel_widget"], rows


@pytest.mark.parametrize("query", ["EU inflation", "eurozone inflation", "euro area inflation"])
def test_the_euro_area_named_alone_lists_no_national_source_among_the_answers(
        catalog, query: str) -> None:
    """The Bank of Russia's household survey, which names inflation, stayed in
    the first ten under the wrong-country penalty alone."""
    from sugra_api_mcp.catalog.search import _source_country

    rows = search_catalog(catalog, query, limit=10)
    national = {row["operation_id"]: _source_country(catalog.get(row["operation_id"]))
                for row in rows}
    assert not {op: c for op, c in national.items() if c is not None}, (query, list(national))
