"""Runtime search over the bundled endpoint catalog."""

from __future__ import annotations

import re
from datetime import UTC, date, datetime
from itertools import pairwise
from typing import Any

from ._countries import COUNTRY_QUERY_TERMS
from .aliases import (
    CB_RATES_OPERATION,
    CB_RATES_OPERATIONS,
    CENTRAL_BANK_PLACES,
    CENTRAL_BANK_POLICY_RATE_KEYS,
    CENTRAL_BANK_POLICY_RATES,
    CENTRAL_BANK_PREFIX_BOOSTS,
    COMPOUND_NAMED_OPERATIONS,
    COUNTRY_STATISTIC_SPELLINGS,
    COUNTRY_STATISTIC_WORDS,
    CURRENCY_NAMES,
    ETF_DEFAULT_OPERATION,
    ETF_TICKERS,
    FX_CONVERT_OPERATION,
    FX_PANEL_OPERATION,
    LISTING_DEFAULT_OPERATION,
    LISTING_HISTORY_OPERATION,
    LISTINGS_DEFAULT_OPERATION,
    MEETING_CALENDAR_OPERATIONS,
    OPERATION_COUNTRY_COVERAGE,
    OPERATION_INPUT_WORDS,
    SOURCE_ALSO_SERVES,
    SOURCE_COUNTRY_PREFIXES,
    country_statistic_words,
    currency_statistic_places,
    detect_central_bank_rate_request,
    detect_currency_pairs,
    detect_every_currency_request,
    detect_fx_request,
    detect_named_operations,
    detect_network_terms,
    detect_policy_rate_request,
    detect_query_countries,
    detect_tickers,
    detect_us_macro_query,
    detect_weather_request,
    matching_aliases,
    matching_central_bank_prefixes,
    query_has_equity_context,
    query_names_united_states,
    query_period_words,
    read_home_prices_as_house_prices,
    spelled_country_statistics,
    topic_default_operations,
    with_statistic_words,
)
from .instruments import detect_instruments
from .macro_keys import (
    euro_area_words,
    match_macro_key_series,
    match_macro_keys,
    match_unplaced_macro_keys,
    query_names_euro_area,
)
from .models import Catalog, Endpoint, MacroKey

TOKEN_RE = re.compile(r"[a-z0-9]+")

_ALL_CB_PREFIXES = frozenset(CENTRAL_BANK_PREFIX_BOOSTS.values())

# Compounds whose constituent tokens must not read as standalone domain words
# (token-normalized, lowercase). Curated and tiny on purpose.
_PROPER_NAME_COMPOUNDS: tuple[str, ...] = (
    "federal funds",   # the federal funds RATE - not the funds toolset
)

# English function words stripped from QUERY terms only (never from endpoint
# tokenization or the raw-query ticker/fx/central-bank/us-macro detectors).
# Natural-language filler ("what is the price for ...") otherwise inflates any
# endpoint whose prose parameter/description text contains those words: the
# ChatGPT App submission prompt "What is the latest price for NVDA and how has
# it moved over the past week?" tied quotes_symbol_logo_png (a 302 image
# redirect with a prose description) with quotes_symbol_price purely on the
# filler tokens "the"/"for"/"has", and the alphabetical operation_id tie-break
# then surfaced the logo PNG.
#
# LENGTH >= 3 ONLY in this set, on purpose: 2-letter tokens collide with ISO
# country codes (in=India, it=Italy, is=Iceland, be=Belgium, at=Austria) and
# short tickers (SO, IT, IP), so stripping them blindly could drop the one
# meaningful token of a query; they go through the case-aware
# _TWO_LETTER_FILLER below instead. The filter also guards on len explicitly,
# so adding a 2-letter word here would be inert.
# 3-letter ticker collisions (HAS=Hasbro, CAN=Canaan) still route correctly
# because detect_tickers runs on the RAW query, independent of this filter.
_QUERY_STOPWORDS: frozenset[str] = frozenset({
    "the", "this", "that", "these", "those",
    "and", "but", "nor", "then", "than",
    "our", "you", "your", "him", "his", "she", "her",
    "its", "they", "them", "their", "who", "whom", "whose", "what", "which",
    "how", "when", "where", "why", "whether",
    "are", "was", "were", "been", "being",
    "does", "did", "has", "have", "had",
    "will", "would", "shall", "should", "can", "could", "might", "must",
    "from", "with", "for", "about", "into", "over", "under", "against",
    # A time window says when, never what: FRED's as_of text ("rebased since
    # then") made "inflation history since 1970" a national question.
    "since",
})

# Two-letter function words go only when the raw query writes them in
# lowercase: "dollar to yen" and "rates going up in the US" ranked operations
# that matched nothing but "to", "up" and "in". In capitals ("IN GDP", "IT
# sector") the word is a country code or a ticker and stays. "us" is never
# filler: in lowercase it names the United States as often as the pronoun.
_TWO_LETTER_FILLER: frozenset[str] = frozenset({
    "to", "in", "is", "so", "of", "on", "at", "by", "an", "or", "as", "be",
    "do", "if", "it", "me", "my", "no", "up", "we", "he", "am", "go",
})
_UPPERCASE_TWO_LETTER_RE = re.compile(r"\b[A-Z]{2}\b")

# Words that ask for a quality any series can have, its step, its state, its
# reach, its latest value or its price, and name no subject of their own.
_GENERIC_WORDS: frozenset[str] = frozenset({"daily", "status", "global", "last", "cost"})

# The kinds of reason that say what of the question a hit matched: a word in
# one of its fields, an alias, a name, a macro key, a pattern or the toolset's
# name. Every other reason is a mark the ranking left on the hit (a clamp, a
# lift, a penalty, the coverage count): a mark is no word the question said.
# The two sets split every kind this module writes. Every reason is written
# by _reason with a literal kind, which refuses a kind named in neither set,
# and a test fails on a reason written any other way.
_MATCH_KINDS: frozenset[str] = frozenset({
    "operation_id", "tag_toolset", "summary", "path", "params", "keyword", "description",
    "alias", "name", "macro-key", "pattern", "toolset-intent",
})
_MARK_KINDS: frozenset[str] = frozenset({
    "coverage", "geo-mismatch", "geo-uncovered", "cb-mismatch",
    "clamped-below", "lifted-above", "first",
})
_REASON_KINDS: frozenset[str] = _MATCH_KINDS | _MARK_KINDS


def _reason(kind: str, value: object) -> str:
    """The reason "<kind>:<value>" a hit carries; the kind must be a match
    kind or a mark kind."""
    if kind not in _REASON_KINDS:
        raise ValueError(f"reason kind {kind!r} is named in neither _MATCH_KINDS nor _MARK_KINDS")
    return f"{kind}:{value}"


def _successor_pointer(replaced_by: str) -> str:
    """The pointer a retired operation carries to the one that replaced it.
    It has no kind, so it is never read as a match."""
    return f"deprecated->{replaced_by}"


def _reason_parts(reason: str) -> tuple[str, str]:
    """The kind and the value of a reason; both empty for one with no kind."""
    kind, colon, value = reason.partition(":")
    return (kind, value) if colon else ("", "")


def _matched_values(why: list[str]) -> list[str]:
    """What of the question a hit matched, read from its reasons."""
    found = []
    for reason in why:
        kind, value = _reason_parts(reason)
        if value and kind in _MATCH_KINDS:
            found.append(value)
    return found


def _generic_only(why: list[str]) -> bool:
    """Whether every match of a hit is a generic word."""
    values = _matched_values(why)
    return bool(values) and all(value in _GENERIC_WORDS for value in values)

# A capitalized name right before the singular "stock" names a company's
# listing ("Tesla stock"). The plural names a sector as often as a company
# ("Airline stocks"), so it is not read. The words below name a kind of stock
# or a group of them, never a company.
_COMPANY_LISTING_RE = re.compile(r"\b([A-Z][A-Za-z]+)\s+(?i:stock)\b")
_NOT_A_COMPANY: frozenset[str] = frozenset({
    "african", "all", "any", "asian", "biotech", "cap", "cheap", "chip", "common", "cyclical",
    "defensive", "do", "domestic", "emerging", "foreign", "global", "hot", "is", "meme", "my",
    "overvalued", "penny", "popular", "preferred", "semiconductor", "some", "tech", "treasury",
    "undervalued",
})

# Boosts (additive on top of token-level score). Tuned empirically against
# tests/test_search_relevance.py - see that file for the target queries.
ALIAS_PHRASE_BOOST = 10
TICKER_MARKETS_TOOLSET_BOOST = 12
TICKER_QUOTES_SYMBOL_BOOST = 25
# Symbol-aware relevance: when the raw query carries a
# ticker-like token (MSFT, AAPL - detect_tickers is conservative on purpose),
# endpoints that actually TAKE a symbol input must outrank market-wide ones.
# Without this, "MSFT earnings" ranked market_calendar_earnings (params
# from/to only, market-wide) above quotes_symbol_earnings_events
# (symbol-routed). Two tiers: a {symbol}/{ticker} path segment marks a
# per-symbol resource (strongest signal); a required parameter named
# symbol/ticker is symbol-scoped too, slightly weaker. Zero effect on queries
# without a ticker-like token ("federal funds rate", "EUR USD exchange rate").
TICKER_SYMBOL_PATH_BOOST = 10
TICKER_SYMBOL_PARAM_BOOST = 6
# A listing question that names a period lifts the price history above the
# listing operations no other word picks: level with a word only a description
# holds (1), where the history wins as the tie default, and below every strong
# field, so a word of the question in a strong field still picks its operation
# ("AAPL dividends since 2020" is the dividends).
LISTING_PERIOD_BOOST = 1
# Beside a period a listing's "price" asks for the prices over it, unless the
# question also asks for the price now ("the latest price and how it moved over
# the past week").
_PRICE_WORDS: frozenset[str] = frozenset({"price", "prices"})
_CURRENT_PRICE_ALIASES: frozenset[str] = frozenset({"stock price", "share price"})
_NOW_WORDS: frozenset[str] = frozenset({"current", "currently", "latest", "now", "today"})
# Beside one company's listing its revenue, sales, profit or margin is a line
# of its income statement, which names them in its description alone, so
# "MSFT revenue" ranked the batch quotes first, on the ticker their description
# names, and "AAPL sales" the fund purchase info, on its "sales loads". The
# lift tops a word one strong field holds (3) and the period boost, and stays
# below a word an operation's id, summary and path all hold: "AAPL revenue
# estimates" is the forward estimates.
LISTING_STATEMENT_BOOST = 4
LISTING_STATEMENT_OPERATION = "quotes_symbol_periodicity_income_statement"
_LISTING_STATEMENT_WORDS: frozenset[str] = frozenset({
    "margin", "margins", "profit", "profits", "revenue", "revenues", "sales"})
# A fund has no income statement, and its "sales loads" are a purchase fee.
_FUND_WORDS: frozenset[str] = frozenset({"etf", "etfs", "fund", "funds", "load", "loads"})
_ETF_WORDS: frozenset[str] = frozenset({"etf", "etfs"})
CURRENCY_PAIR_FOREX_BOOST = 15
CENTRAL_BANK_PREFIX_BOOST = 15
CRYPTO_NAMESPACE_BOOST = 18
# Crypto symbols that make a query a crypto question; "defi" begins "deficit",
# so whole words only.
_CRYPTO_SYMBOL_RE = re.compile(r"\b(btc|eth|sol|ada|xrp|doge|bnb|usdt|usdc|dai|defi)\b")
# A currency's qualified name that holds a crypto symbol names the currency,
# not the token: "peruvian sol to dollar" found the Solana token.
_SYMBOL_CURRENCY_NAMES_RE = re.compile(r"\b(?:" + "|".join(
    r"\s+".join(map(re.escape, name.split()))
    for name in sorted(CURRENCY_NAMES)
    if " " in name and _CRYPTO_SYMBOL_RE.search(name)
) + r")\b")
# Strongest boost on purpose: when query asks for US-specific macro data,
# the generic FRED proxy reaches series that no country-specific endpoint
# in our catalog covers (CPIAUCSL, GDP, UNRATE, etc.). Live ChatGPT MCP
# session 2026-05-20 saw the LLM skip the MCP call entirely for "US CPI
# inflation" because non-US endpoints out-ranked fred_series_series_id.
US_MACRO_FRED_BOOST = 30
US_MACRO_FED_BOOST = 20
# FRED's generic proxy: beside a macro key's hit it keeps the US-macro boost,
# clamped below that hit (see search_catalog).
US_MACRO_PROXY_OPERATION = "fred_series_series_id"
# Several curated series in one call, by their keys ("us/gdp,jp/gdp").
MACRO_MULTI_OPERATION = "macro_multi"
# The operation whose curated keys the multi-series operation takes.
MACRO_KEY_OPERATION = "macro_country_section"
# Ranking mechanisms:
# - COVERAGE: matching MORE DISTINCT query terms must beat one token repeated
#   across prose fields ('address' x4 in a crypto endpoint outranked the
#   geocoding endpoint that matched 'geocode' + 'address').
COVERAGE_BONUS_PER_TERM = 3
# - TOOLSET INTENT: a query word naming a toolset (news, weather, geocoding)
#   is the strongest domain signal a user can give.
TOOLSET_INTENT_BOOST = 10
# - GEOGRAPHY: a national source whose country differs from the one the query
#   names is a silent substitution ('Georgia CPI' returned the UK ons_cpi).
WRONG_COUNTRY_PENALTY = 22
# - CB MISMATCH: the query named a specific central bank (the cb pattern
#   fired); every OTHER bank's namespace is the wrong answer by construction.
CENTRAL_BANK_MISMATCH_PENALTY = 10
# - DEPRECATION: a deprecated route with a live replacement in the catalog
#   must never outrank it; the penalty exceeds every token-luck margin.
DEPRECATED_REPLACED_PENALTY = 25
# x-sugra-keywords carries synonyms a query might use that the operation's
# own path/summary/description never spell out ("coffee" for
# fred_series_series_id). Weighted like tag_toolset (4) - a keyword IS a tag
# the API author chose to attach to the operation, not prose.
KEYWORD_FIELD_WEIGHT = 4
# The query names a country (detect_query_countries) and the endpoint takes a
# `country` parameter - a generic signal that the endpoint can answer for
# that country, independent of the SOURCE_COUNTRY_PREFIXES national-source
# penalty above. Without this, a bare country name query ("Portugal") matched
# nothing: no field in the catalog spells country names out, only the
# parameter NAME "country" appears, and nothing in the query text touched it.
# When the query has a topic besides the country ("Portugal weather"), only
# an endpoint that matches the topic earns it - otherwise every
# country-scoped endpoint would surface for every country query.
COUNTRY_PARAM_BOOST = 6
# - NAMED OPERATION: the query names a benchmark, waterway, port or measure
#   whose operation the catalog text never spells out (Brent, TTF, Suez,
#   Rotterdam, trucking - aliases.detect_named_operations), joins two
#   currencies as a conversion, or asks an everyday weather question
#   (aliases.detect_weather_request). The name is the user's whole intent, so
#   it outweighs any one field match.
NAMED_OPERATION_BOOST = 15
# - MACRO KEY: the query names one of the curated series a country/section
#   operation serves ("US nonfarm payrolls", "Japan GDP growth" -
#   macro_keys.match_macro_keys), whose own text says only "country" and
#   "section". The series is the user's whole intent, and the hit names its key.
MACRO_KEY_BOOST = 50


def _tokens(value: str) -> list[str]:
    return [token for token in TOKEN_RE.findall(value.lower()) if len(token) >= 2]


def _country_terms(query: str, terms: list[str], query_countries: set[str]) -> frozenset[str]:
    """Query terms that only name one of the countries the query names.

    A name counts when the whole name phrase is in the query ('united kingdom'
    for GB), so a word that merely belongs to some long country name stays
    part of the topic. The rest of the query is its topic.
    """
    if not query_countries:
        return frozenset()
    normalized = f" {' '.join(_tokens(query))} "
    naming = {code.lower() for code in query_countries}
    for phrase, code in COUNTRY_QUERY_TERMS.items():
        phrase_tokens = _tokens(phrase)
        if code in query_countries and f" {' '.join(phrase_tokens)} " in normalized:
            naming.update(phrase_tokens)
    return frozenset(term for term in terms if term in naming)


def _endpoint_text(endpoint: Endpoint) -> str:
    parts = [
        endpoint.operation_id,
        endpoint.path,
        endpoint.summary,
        endpoint.description,
        " ".join(endpoint.tags),
        endpoint.toolset,
    ]
    for parameter in endpoint.parameters:
        parts.extend(
            [
                parameter.name,
                parameter.description,
                str(parameter.example or ""),
            ]
        )
    return " ".join(parts).lower()


def _field_has(field: str, term: str) -> bool:
    return term in _tokens(field)


def _phrase_has(field: str, phrase: str) -> bool:
    normalized_field = " ".join(_tokens(field))
    normalized_phrase = " ".join(_tokens(phrase))
    return bool(normalized_phrase) and normalized_phrase in normalized_field


def _alias_matches(endpoint_text: str, expansion: str) -> bool:
    expansion_tokens = _tokens(expansion)
    if len(expansion_tokens) <= 1:
        return expansion_tokens[0] in _tokens(endpoint_text) if expansion_tokens else False
    return _phrase_has(endpoint_text, expansion)


_SYMBOL_PATH_PARAM_RE = re.compile(r"\{(?:symbol|ticker)\}", re.IGNORECASE)
_SYMBOL_PARAM_NAMES = frozenset({"symbol", "ticker"})


def _symbol_input_kind(endpoint: Endpoint) -> str | None:
    """Classify how an endpoint accepts a symbol-like input.

    Returns "path" when the path contains a {symbol}/{ticker} segment (the
    endpoint is a per-symbol resource), "param" when a required parameter is
    named symbol/ticker, and None when the endpoint takes no symbol-like
    input (market-wide endpoints such as calendar feeds).
    """
    if _SYMBOL_PATH_PARAM_RE.search(endpoint.path):
        return "path"
    for parameter in endpoint.parameters:
        if parameter.required and parameter.name.lower() in _SYMBOL_PARAM_NAMES:
            return "param"
    return None


# A word named as the base of a ratio: "credit-to-GDP", "debt to GDP",
# "percent of GDP", "% of GDP", "share of GDP".
_RATIO_BASE_RE = re.compile(
    r"(?:(?<![a-z0-9])to[\s_-]+|(?:(?<![a-z0-9])(?:percent|per\s+cent|share)|%)\s+of\s+)"
    r"([a-z0-9]+)"
)


def _ratio_base_statistics(texts: list[str]) -> frozenset[str]:
    """The country statistics the texts name only as the base of a ratio.

    "Credit-to-GDP gaps" and "debt as percent of GDP" measure credit and
    debt against GDP, so they answer no question about GDP itself. A
    statistic the texts also name on its own ("GDP and debt to GDP") counts
    as named.
    """
    bases: set[str] = set()
    named: set[str] = set()
    for text in texts:
        lowered = text.lower()
        in_ratio = {match.start(1) for match in _RATIO_BASE_RE.finditer(lowered)}
        for match in TOKEN_RE.finditer(lowered):
            word = match.group()
            if word in COUNTRY_STATISTIC_WORDS:
                (bases if match.start() in in_ratio else named).add(word)
    return frozenset(bases - named)


# The words of a question that measure nothing: function words, request
# verbs, the words that say when or how, and the words that name where or
# the data itself ("which country has the highest annual ratio to GDP").
_RATIO_NON_MEASURES = _QUERY_STOPWORDS | _TWO_LETTER_FILLER | frozenset({
    "calculate", "chart", "compare", "compute", "fetch", "find", "get", "give",
    "list", "look", "need", "please", "plot", "see", "show", "tell", "want", "whats",
    "annual", "average", "current", "daily", "historical", "latest", "monthly",
    "quarterly", "recent", "today", "weekly", "year", "yearly",
    "high", "higher", "highest", "low", "lower", "lowest", "much", "rank", "top",
    "countries", "country", "global", "nation", "nations", "world",
    "data", "figure", "figures", "indicator", "indicators", "level", "levels",
    "number", "numbers", "ratio", "ratios", "series", "statistics", "value", "values",
})


def _measures(word: str) -> bool:
    """Whether a word before a ratio can be what the ratio measures.

    A word that says the statistic is a nation's says whose it is, not what
    it is: "national debt to GDP" measures debt, and the Swiss National Bank
    an operation names as a compiler names none.
    """
    return (len(word) > 1 and not word.isdigit() and word not in _RATIO_NON_MEASURES
            and word not in COUNTRY_STATISTIC_WORDS and word not in _NATION_WORDS)


def _ratio_numerators(text: str) -> dict[str, frozenset[str]]:
    """The words a text measures against each country statistic.

    Every word before the ratio, back to the ratio before it or the start of
    the text, that can measure something: "debt" in "debt-to-GDP", "debt as
    a percent of GDP" and "government debt is 80% of GDP" ("government" too),
    "debt" and "deficit" in "debt and budget deficit to GDP". No phrasing is
    parsed, so an operation that names any of those words answers the ratio,
    and a question whose words before the ratio all measure nothing ("what is
    the ratio to GDP", "2024 share of GDP") names no numerator.
    """
    lowered = text.lower()
    numerators: dict[str, set[str]] = {}
    start = 0
    for match in _RATIO_BASE_RE.finditer(lowered):
        window = TOKEN_RE.findall(lowered[start:match.start()])
        start = match.end()
        base = match.group(1)
        if base not in COUNTRY_STATISTIC_WORDS:
            continue
        words = {word for word in window if _measures(word)}
        if words:
            numerators.setdefault(base, set()).update(words)
    return {base: frozenset(words) for base, words in numerators.items()}


def _singulars(word: str) -> frozenset[str]:
    """The word and every singular its plural ending may stand for: "taxes"
    for "tax", "expenses" for "expense", "liabilities" for "liability"."""
    forms = {word}
    if len(word) > 4 and word.endswith("ies"):
        forms.add(f"{word[:-3]}y")
    if len(word) > 3 and word.endswith("es") and word[:-2].endswith(("s", "x", "z", "ch", "sh")):
        forms.add(word[:-2])
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        forms.add(word[:-1])
    return frozenset(forms)


_TITLE_CLAUSE_RE = re.compile(r"[\[(:;,]|\b(?:for|in|of)\b")


def _head_word(title: str) -> str:
    """The noun a series title is named for: the last word before its first
    clause, "claims" in "Initial Claims for Unemployment Insurance"."""
    words = _tokens(_TITLE_CLAUSE_RE.split(title.lower(), maxsplit=1)[0])
    return words[-1] if words else ""


def _names_any(words: frozenset[str], tokens: frozenset[str]) -> bool:
    """Whether the tokens hold one of the words, in the singular or the plural."""
    wanted = frozenset().union(*(_singulars(word) for word in words))
    return any(not wanted.isdisjoint(_singulars(token)) for token in tokens)


class _EndpointProfile:
    """The token sets of one endpoint's searchable fields, built once per endpoint.

    Scoring asks, for every query term and every endpoint, whether the term is a
    token of a field. Re-tokenizing the field text for each question made a
    three-word query cost about 400 ms and let one long query hold the event
    loop for minutes. A set answers the same question:
    ``term in _tokens(field)`` is exactly ``term in set(_tokens(field))``, and
    the normalized text is exactly what ``_phrase_has`` builds.
    """

    __slots__ = (
        "description", "keywords", "measures", "operation_id", "params", "path",
        "ratio_bases", "summary", "tags", "takes_country_param", "text",
        "text_normalized",
    )

    def __init__(self, endpoint: Endpoint) -> None:
        tag_text = " ".join([*endpoint.tags, endpoint.toolset, endpoint.source_family])
        param_text = " ".join(
            f"{parameter.name} {parameter.description}" for parameter in endpoint.parameters
        )
        keyword_text = " ".join(endpoint.keywords)
        text_tokens = _tokens(_endpoint_text(endpoint))
        self.operation_id = frozenset(_tokens(endpoint.operation_id))
        self.tags = frozenset(_tokens(tag_text))
        self.summary = frozenset(_tokens(endpoint.summary))
        self.path = frozenset(_tokens(endpoint.path))
        self.params = frozenset(_tokens(param_text))
        self.description = frozenset(_tokens(endpoint.description))
        self.keywords = frozenset(_tokens(keyword_text))
        self.takes_country_param = any(
            parameter.name.lower() == "country" for parameter in endpoint.parameters
        )
        # Each field and parameter apart, so that no ratio spans two of them.
        self.ratio_bases = _ratio_base_statistics([
            endpoint.operation_id, endpoint.path, endpoint.summary,
            endpoint.description, *endpoint.tags, endpoint.toolset,
            endpoint.source_family, *endpoint.keywords,
            *(text for parameter in endpoint.parameters
              for text in (parameter.name, parameter.description)),
        ])
        self.text = frozenset(text_tokens)
        self.text_normalized = " ".join(text_tokens)
        # The words that can name what the operation measures: its text less
        # the words it names only as an input (OPERATION_INPUT_WORDS). The
        # OECD indicator's "national methodology" names no national debt.
        # Most operations name no input, and their text is shared, not copied.
        inputs = OPERATION_INPUT_WORDS.get(endpoint.operation_id)
        self.measures = self.text - inputs if inputs else self.text


# Keyed by object identity and holding the endpoint itself, so an id is never
# reused while its entry lives. The bundled catalog needs about 1,600 entries;
# the bound only matters to callers that keep building new Endpoint objects.
_PROFILE_CACHE_LIMIT = 8192
_profiles: dict[int, tuple[Endpoint, _EndpointProfile]] = {}


def _profile(endpoint: Endpoint) -> _EndpointProfile:
    cached = _profiles.get(id(endpoint))
    if cached is not None and cached[0] is endpoint:
        return cached[1]
    profile = _EndpointProfile(endpoint)
    if len(_profiles) >= _PROFILE_CACHE_LIMIT:
        _profiles.clear()
    _profiles[id(endpoint)] = (endpoint, profile)
    return profile


def _names_a_company_listing(query: str, catalog: Catalog) -> bool:
    """Whether the query names a company's listing by a capitalized name right
    before "stock": "Tesla stock". A place, a kind of stock, and a word an
    operation names as what it answers ("Bank stock", "Energy stock") name no
    company."""
    names = [match.group(1).lower() for match in _COMPANY_LISTING_RE.finditer(query)]
    names = [name for name in names
             if name not in _NOT_A_COMPANY and name not in _QUERY_STOPWORDS
             and not detect_query_countries(name)]
    if not names:
        return False
    named = _catalog_named_words(catalog)
    return any(name not in named for name in names)


# Keyed by object identity and holding the catalog itself, as _profiles is.
_NAMED_WORDS_CACHE_LIMIT = 64
_named_words: dict[int, tuple[Catalog, frozenset[str]]] = {}


def _catalog_named_words(catalog: Catalog) -> frozenset[str]:
    """The words the catalog's operations name as what they answer: their
    operation ids, summaries, paths, keywords and toolsets."""
    cached = _named_words.get(id(catalog))
    if cached is not None and cached[0] is catalog:
        return cached[1]
    named: set[str] = set()
    for endpoint in catalog.endpoints:
        profile = _profile(endpoint)
        named |= profile.operation_id | profile.summary | profile.path | profile.keywords
        named.update(_tokens(endpoint.toolset))
    if len(_named_words) >= _NAMED_WORDS_CACHE_LIMIT:
        _named_words.clear()
    _named_words[id(catalog)] = (catalog, frozenset(named))
    return _named_words[id(catalog)][1]


def _alias_matches_profile(profile: _EndpointProfile, expansion: str) -> bool:
    """``_alias_matches`` answered from the endpoint's cached profile."""
    expansion_tokens = _tokens(expansion)
    if len(expansion_tokens) <= 1:
        return expansion_tokens[0] in profile.text if expansion_tokens else False
    normalized_phrase = " ".join(expansion_tokens)
    return bool(normalized_phrase) and normalized_phrase in profile.text_normalized


def _subject_words(endpoint: Endpoint) -> frozenset[str]:
    """The words the endpoint names as what it answers: those of its id,
    toolset, summary, path and keywords, the fields scoring reads them from."""
    profile = _profile(endpoint)
    return (profile.operation_id | profile.summary | profile.path | profile.keywords
            | frozenset(_tokens(endpoint.toolset)))


# Words that say a statistic is a nation's, whichever nation the question means.
_NATION_WORDS: frozenset[str] = frozenset({"domestic", "national", "nationwide"})

# Words of a longer alias expansion that score alone nowhere the operation's
# own name holds them, unless the question says them itself (_expansion_terms).
_NAME_HELD_EXPANSION_WORDS: frozenset[str] = frozenset({"product", "national"})

# A word that the prefixes of three or more countries' sources share names a
# family of sources ("statistical", "central"), not one source.
_SHARED_PREFIX_WORDS: frozenset[str] = frozenset(
    word for word in {w for prefix in SOURCE_COUNTRY_PREFIXES for w in _tokens(prefix)}
    if len({country for prefix, country in SOURCE_COUNTRY_PREFIXES.items()
            if word in _tokens(prefix)}) >= 3
)


def _source_name_words(endpoint: Endpoint) -> frozenset[str]:
    """The words of the endpoint's national-source prefix that name that
    source: "cbs" of statistical_agencies_cbs_israel_."""
    for prefix in SOURCE_COUNTRY_PREFIXES:
        if endpoint.operation_id.startswith(prefix):
            return frozenset(_tokens(prefix)) - _SHARED_PREFIX_WORDS
    return frozenset()


def _source_country(endpoint: Endpoint) -> str | None:
    """The country of the national source the endpoint belongs to, if any."""
    for prefix, country in SOURCE_COUNTRY_PREFIXES.items():
        if endpoint.operation_id.startswith(prefix):
            return country
    return None


def _is_foreign_source(endpoint: Endpoint, countries: set[str]) -> bool:
    """Whether the endpoint is a national source of none of the countries.

    A source that also answers for a place the query names is no foreign
    source there: the National Weather Service warns for Puerto Rico.
    """
    country = _source_country(endpoint) if countries else None
    if country is None or country in countries:
        return False
    return not any(
        endpoint.operation_id.startswith(prefix) and not places.isdisjoint(countries)
        for prefix, places in SOURCE_ALSO_SERVES.items()
    )


def _uncovered_countries(endpoint: Endpoint, countries: set[str]) -> list[str]:
    """The countries named, when the endpoint's fixed coverage holds none of
    them: the BIS property prices hold no figures for Nigeria."""
    coverage = OPERATION_COUNTRY_COVERAGE.get(endpoint.operation_id)
    if coverage is None or not coverage.isdisjoint(countries):
        return []
    return sorted(countries)


_VERSION_SEGMENT_RE = re.compile(r"v\d+")


def _source_words(endpoint: Endpoint) -> frozenset[str]:
    """The words of the name the API serves the operation's source under:
    the first segment of its path after the API prefix and the version,
    "eurostat" in /api/v1/eurostat/consumer-confidence."""
    segments = [segment for segment in endpoint.path.lower().split("/") if segment]
    if segments[:1] == ["api"]:
        segments = segments[1:]
    if segments and _VERSION_SEGMENT_RE.fullmatch(segments[0]):
        segments = segments[1:]
    return frozenset(_tokens(segments[0])) if segments else frozenset()


def _answers_every_word(endpoint: Endpoint, words: frozenset[str]) -> bool:
    """Whether the words the operation can measure hold every one of the
    words, in the singular or the plural."""
    measures = _profile(endpoint).measures
    return all(_names_any(frozenset({word}), measures) for word in words)


def _matches_only_place_words(why: list[str], place_words: frozenset[str]) -> bool:
    """Whether every reason an operation scored is a field matching one of
    the place's words, or the coverage those words give it."""
    return bool(why) and all(
        _reason_parts(reason)[1] in place_words or _reason_parts(reason)[0] == "coverage"
        for reason in why
    )


def _is_foreign_euro_area(
    endpoint: Endpoint, countries: set[str], penalized: set[str], central_bank_prefixes: list[str],
) -> bool:
    """Whether the endpoint is the ECB's and the query names countries but
    neither the euro area nor the ECB.

    The ECB answers for the whole euro area, never for one country: its
    yield curve came first for "Germany bond yields" and "France 10 year
    yield", which the country profile answers.
    """
    return (bool(countries) and "EU" not in penalized
            and endpoint.operation_id.startswith("ecb_")
            and "ecb_" not in central_bank_prefixes)


def _expansion_terms(profile: _EndpointProfile, expansion: str,
                     query_terms: list[str]) -> list[str]:
    """The words of an alias expansion that score for the endpoint. "index"
    ending a longer one, in a question that does not say "index" itself,
    scores only beside another of its words: the "index" of "consumer price
    index" alone lifted an index quote into the first answers of "inflation
    in Italy". The endpoint text is a set of whole words, so a word it holds
    only as a plural ("prices") is looked up apart and still counts beside
    the "index". That lookup stays: dropping it moved 3 first answers and 20
    top 3 over 7,510 queries, so re-measure before removing it.

    The "product" of "gross domestic product" and the "national" of
    "national accounts" score alone too, except for an operation whose own
    name holds the word: there it names another thing, and a weekly dairy
    product sales report and a VAT table ranked above the GDP of Venezuela.
    Dropping them for every operation cost the cross-country indicators
    panel, whose description says "national", its first answer for 186 GDP
    questions of 6,484; dropping every lone word cost "UK bond yields" and
    "United Kingdom unemployment" theirs."""
    tokens = _tokens(expansion)
    if len(tokens) <= 1:
        return tokens
    held = [t for t in tokens if t in profile.text or t + "s" in profile.text]
    if held == [tokens[-1]] and tokens[-1] == "index" and "index" not in query_terms:
        return tokens[:-1]
    if (len(held) == 1 and held[0] in _NAME_HELD_EXPANSION_WORDS
            and held[0] not in query_terms
            and (held[0] in profile.operation_id or held[0] + "s" in profile.operation_id)):
        return [t for t in tokens if t != held[0]]
    return tokens


def _score(
    endpoint: Endpoint,
    query_terms: list[str],
    aliases: dict[str, list[str]],
    *,
    boost_quotes_symbol: bool,
    boost_listing_history: bool = False,
    boost_listing_statement: bool = False,
    boost_markets_toolset: bool,
    boost_symbol_input: bool,
    boost_forex: bool,
    boost_etf_symbol: bool = False,
    boost_crypto: bool,
    boost_us_macro: bool,
    central_bank_prefixes: list[str],
    query_countries: set[str],
    coverage_excluded: frozenset[str] = frozenset(),
    country_terms: frozenset[str] = frozenset(),
    penalty_countries: set[str] | None = None,
    named_operations: dict[str, str] | None = None,
    named_words: frozenset[str] = frozenset(),
    own_named_words: frozenset[str] = frozenset(),
    macro_key_operations: dict[str, str] | None = None,
    country_answers: set[str] | None = None,
    any_country_cues: frozenset[str] = frozenset(),
    ratio_cues: frozenset[str] = frozenset(),
    ratio_numerators: dict[str, frozenset[str]] | None = None,
    spelled_statistics: frozenset[str] = frozenset(),
    place_answers: set[str] | None = None,
    term_hits: dict[str, tuple[frozenset[str], frozenset[str], frozenset[str]]] | None = None,
    query_ratio_bases: frozenset[str] = frozenset(),
    place_words: frozenset[str] = frozenset(),
    place_only: set[str] | None = None,
) -> tuple[int, list[str]]:
    """Score one endpoint for the query.

    ``named_words`` are the query words of every name the query holds, and
    ``own_named_words`` those of the names that point to this endpoint.

    ``country_answers``, when given, collects the endpoint's operation_id if
    it answers for the country the query names: the country-parameter boost
    reached it and it is no national source of another country.

    ``any_country_cues`` holds the statistic words of a question that names
    no place, which asks for that statistic for whichever country the user
    means: an operation that takes the country as a parameter, is no national
    source and matches one of those words in any field answers it, so it
    earns the country-parameter boost, and ``place_answers``, when given,
    collects its operation_id. A word the operation names only as the base
    of a ratio answers only a question that names it so as well, the words
    of ``ratio_cues``: the credit-to-GDP gap answers "credit to GDP gap",
    never "GDP". When the question names what its ratio of that word
    measures, the words ``ratio_numerators`` holds for it, the operation must
    name one of them too: the credit-to-GDP gap answers no "government debt
    to GDP". Of those words, ``spelled_statistics`` are the ones the
    question names in other words ("jobless rate"): an operation answers one
    when it names it in its own word or in one of those. ``term_hits``,
    when given, records the query words the endpoint matches in a field other
    than its description, those it matches in any field, and those it matches
    in its keywords. ``query_ratio_bases`` are the statistics the question
    names as the base of a ratio: a word the operation names only so matches
    its topic for a question that names it so too, and for no other, so the
    credit-to-GDP gap earns no country-parameter boost for "Japan GDP".
    ``place_words`` are the words of the question that name a country it
    names, in a question that asks something besides the place: they say
    where, never what. ``place_only``, when given, collects the endpoint's
    operation_id if every word it matched is one of them, whatever its
    source: search drops it from the answers.
    """
    profile = _profile(endpoint)
    alias_tokens = [token for terms in aliases.values() for term in terms
                    for token in _expansion_terms(profile, term, query_terms)]
    # A word scores once, however often the question repeats it.
    all_terms = [*dict.fromkeys(query_terms), *alias_tokens]
    why: list[str] = []
    score = 0
    # Whether the endpoint matched the query's topic - anything the query
    # asks besides the country names it (see COUNTRY_PARAM_BOOST).
    topic_hit = False

    named = (named_operations or {}).get(endpoint.operation_id)
    # A compound-named operation answers one word of the compound only beside
    # the other: "space weather" is solar activity, not the weather in Paris,
    # and "real wages" are no real estate.
    silenced = {
        tail for prefix, (heads, tails) in COMPOUND_NAMED_OPERATIONS.items()
        for tail in tails
        if endpoint.operation_id.startswith(prefix)
        and not any(head in query_terms for head in heads)
    }
    silenced |= OPERATION_INPUT_WORDS.get(endpoint.operation_id, frozenset())
    # The words of a name score for the operations it names alone: in "oil
    # price history" the words "oil" and "price" name the oil price, and
    # scoring them for every operation that says "price" put a prediction
    # market's price history above it. In "oil price and Henry Hub" the gas
    # benchmark scores "henry" and "hub", never "oil" or "price".
    silenced |= named_words - own_named_words

    alias_consumed: set[str] = set()
    # The statistic words the alias that matched stands for: "consumer price
    # index" answers "inflation" as the word itself does.
    alias_statistics: frozenset[str] = frozenset()
    for phrase, expansions in aliases.items():
        if any(
            _alias_matches_profile(profile, expansion)
            for expansion in expansions
            if not set(_tokens(expansion)) <= silenced
        ):
            score += ALIAS_PHRASE_BOOST
            topic_hit = True
            why.append(_reason("alias", phrase))
            # The alias boost IS the phrase's contribution - its tokens must
            # not be re-paid through the coverage bonus (double-paying
            # 'exchange rate' lifted CB converters over the forex namespace).
            alias_consumed.update(_tokens(phrase))
            alias_statistics = any_country_cues & {phrase, *expansions}
            break

    if named is not None:
        score += NAMED_OPERATION_BOOST
        topic_hit = True
        why.append(_reason("name", named))

    macro_key = (macro_key_operations or {}).get(endpoint.operation_id)
    if macro_key is not None:
        score += MACRO_KEY_BOOST
        topic_hit = True
        why.append(_reason("macro-key", macro_key))

    # Pattern-detection boosts: tilt the ranking toward the right domain when the
    # query has a distinctive shape (ticker symbol, currency pair, central bank
    # name). Token-level scoring below still runs, so weak matches don't pass.
    if boost_quotes_symbol and endpoint.operation_id.startswith("quotes_symbol_"):
        score += TICKER_QUOTES_SYMBOL_BOOST
        why.append(_reason("pattern", "ticker->quotes_symbol"))
        if boost_listing_history and endpoint.operation_id == LISTING_HISTORY_OPERATION:
            score += LISTING_PERIOD_BOOST
            why.append(_reason("pattern", "period->history"))
        if boost_listing_statement and endpoint.operation_id == LISTING_STATEMENT_OPERATION:
            score += LISTING_STATEMENT_BOOST
            why.append(_reason("pattern", "statement-word->income-statement"))
    elif boost_markets_toolset and endpoint.toolset == "markets":
        score += TICKER_MARKETS_TOOLSET_BOOST
        why.append(_reason("pattern", "ticker->markets"))

    if boost_symbol_input:
        symbol_kind = _symbol_input_kind(endpoint)
        if symbol_kind == "path":
            score += TICKER_SYMBOL_PATH_BOOST
            why.append(_reason("pattern", "ticker->symbol-path"))
        elif symbol_kind == "param":
            score += TICKER_SYMBOL_PARAM_BOOST
            why.append(_reason("pattern", "ticker->symbol-param"))

    if boost_forex and (
        endpoint.operation_id.startswith("forex_")
        or endpoint.operation_id.startswith("frankfurter_")
        or endpoint.operation_id.startswith("exchangerate_")
    ):
        score += CURRENCY_PAIR_FOREX_BOOST
        why.append(_reason("pattern", "fx->forex"))

    if boost_crypto and (
        endpoint.operation_id.startswith("crypto_")
        or endpoint.operation_id.startswith("mempool_")
        or endpoint.operation_id.startswith("onchain_")
        or endpoint.toolset == "crypto"
    ):
        score += CRYPTO_NAMESPACE_BOOST
        why.append(_reason("pattern", "crypto->namespace"))

    for prefix in central_bank_prefixes:
        if endpoint.operation_id.startswith(prefix):
            score += CENTRAL_BANK_PREFIX_BOOST
            why.append(_reason("pattern", f"cb->{prefix}"))
            break
    else:
        if central_bank_prefixes:
            # The query named a SPECIFIC bank; a different bank's namespace is
            # the wrong answer by construction (SARB outranked the Fed on the
            # word 'reserve' in 'Federal Reserve').
            for other in _ALL_CB_PREFIXES:
                if endpoint.operation_id.startswith(other):
                    score -= CENTRAL_BANK_MISMATCH_PENALTY
                    why.append(_reason("cb-mismatch", other))
                    break

    if boost_us_macro:
        # FRED is the canonical primary source for US macro time series. The
        # generic proxy at fred_series_series_id covers ~800k indicators that
        # no country-specific *_cpi / *_gdp endpoint can substitute for US
        # queries. Strongest single boost in the file by design.
        if endpoint.operation_id.startswith("fred_"):
            score += US_MACRO_FRED_BOOST
            why.append(_reason("pattern", "us-macro->fred"))
        elif endpoint.operation_id.startswith("fed_"):
            # Federal Reserve datasets (rates, SOMA, Z.1) cover the rate-policy
            # side of US macro. Smaller boost since fred_series is the
            # preferred catch-all entry point.
            score += US_MACRO_FED_BOOST
            why.append(_reason("pattern", "us-macro->fed"))

    # In a listing question the ticker scores some fifty listing operations
    # equally, and a strong field or the listing defaults pick between them. A
    # description spells out every field a listing operation returns, so its
    # words score nothing there: "last dividend", "five-year returns", "since
    # the previous report" and "strong buy, buy" ranked the fund and holder
    # operations above the price history, the several-listings prices and the
    # price.
    listing_operation = boost_quotes_symbol and endpoint.operation_id.startswith("quotes_symbol_")
    matched_query_terms: set[str] = set()
    strong_words: set[str] = set()
    keyword_words: set[str] = set()
    matched_words: set[str] = set(alias_statistics)
    for term in all_terms:
        if term in silenced:
            continue
        hit = False
        if term in profile.operation_id:
            score += 5
            hit = True
            why.append(_reason("operation_id", term))
        if term in profile.tags:
            score += 4
            hit = True
            why.append(_reason("tag_toolset", term))
        if term in profile.summary:
            score += 3
            hit = True
            why.append(_reason("summary", term))
        if term in profile.path:
            score += 2
            hit = True
            why.append(_reason("path", term))
        if term in profile.params:
            score += 2
            hit = True
            why.append(_reason("params", term))
        if term in profile.keywords:
            score += KEYWORD_FIELD_WEIGHT
            hit = True
            why.append(_reason("keyword", term))
        # A word the operation names only as the base of a ratio is no topic
        # of it unless the question names it so as well: the credit-to-GDP
        # gap answers "credit to GDP gap for Japan", never "Japan GDP".
        ratio_base_only = term in profile.ratio_bases and term not in query_ratio_bases
        if term in profile.description and not listing_operation:
            score += 1
            why.append(_reason("description", term))
            if term not in country_terms and not ratio_base_only:
                topic_hit = True
        if hit and term not in country_terms and not ratio_base_only:
            topic_hit = True
        # The credit-to-GDP gap ranked first for "GDP", and for "government
        # debt to GDP".
        if (any_country_cues and term in query_terms and len(term) >= 3
                and (term not in profile.ratio_bases
                     or (term in ratio_cues
                         and (not (ratio_numerators or {}).get(term)
                              or _names_any(ratio_numerators[term], profile.text))))):
            if hit:
                strong_words.add(term)
            if term in profile.keywords:
                keyword_words.add(term)
            if hit or term in profile.description:
                matched_words.add(term)
        # Coverage counts STRONG-field hits only (a description-only match
        # is too weak), skips sub-3-letter noise ('is' matched a parameter and
        # re-ranked the NVDA prompt), and skips tokens a pattern detector
        # already consumed (EUR/USD fired the forex boost - counting them
        # again double-paid central-bank converters over the forex namespace).
        if (hit and term in query_terms and len(term) >= 3
                and term not in coverage_excluded
                and term not in alias_consumed):
            matched_query_terms.add(term)
    # "consumer prices" names the CPI as "CPI" does. A spelling of silenced
    # words names nothing, as an alias of them does: the OECD indicator's
    # "gross wage earnings" is no wage it serves.
    for statistic in spelled_statistics:
        if any(_alias_matches_profile(profile, spelling)
               for spelling in COUNTRY_STATISTIC_SPELLINGS[statistic]
               if not set(_tokens(spelling)) <= silenced):
            matched_words.add(statistic)

    # Coverage: breadth of DISTINCT query-term matches beats depth of
    # one term repeated across prose fields.
    if len(matched_query_terms) >= 2:
        score += COVERAGE_BONUS_PER_TERM * len(matched_query_terms)
        why.append(_reason("coverage", len(matched_query_terms)))

    # A whitelisted ETF's ticker reaches the per-ETF operations as it reaches
    # the quotes, but only those whose name, summary, path, parameters or
    # keywords hold a word of the question: the topic word picks between them
    # ("SPY flows" is the ETF's flows, "SPY price" its price), and a ticker
    # alone or a word in a description keeps the quotes first.
    if boost_etf_symbol and endpoint.operation_id.startswith("etf_symbol_") and matched_query_terms:
        score += TICKER_QUOTES_SYMBOL_BOOST
        # First, where the quotes carry theirs: the reasons are cut to six.
        why.insert(0, _reason("pattern", "ticker->etf_symbol"))

    # Toolset intent: a query term that IS the toolset name (or its
    # stem: 'geocode' -> 'geocoding') pins the domain. Except when the term
    # only appears inside a proper-name compound ('federal FUNDS rate' names
    # an interest rate, not the funds toolset).
    # An EMPTY toolset made startswith('') true for every term
    # and handed the intent boost to toolset-less endpoints on any query.
    # A name of several words pins it only when the query says two of them:
    # "central" alone handed the central_banks toolset the boost, and "real"
    # of "real home prices" the real_estate one.
    toolset_lower = endpoint.toolset.lower()
    names = [term for term in query_terms
             if term not in coverage_excluded and term not in silenced]

    def says(word: str) -> str | None:
        return next((term for term in names if term == word or (
            len(term) >= 4 and (word.startswith(term) or term.startswith(word)))), None)

    toolset_words = toolset_lower.split("_") if len(toolset_lower) >= 4 else []
    said = [term for term in map(says, toolset_words) if term]
    if said and len(said) >= min(len(toolset_words), 2):
        score += TOOLSET_INTENT_BOOST
        why.append(_reason("toolset-intent", " ".join(said)))

    # Geography: the query names a country; a NATIONAL source of a
    # different country is a silent substitution, never a top answer. The
    # places a query names without naming a country - a currency's issuer, a
    # benchmark's market, a port's country - count here too.
    penalized = query_countries if penalty_countries is None else penalty_countries
    mismatched = _is_foreign_source(endpoint, penalized)
    if mismatched:
        score -= WRONG_COUNTRY_PENALTY
        why.append(_reason("geo-mismatch", _source_country(endpoint)))
    elif _is_foreign_euro_area(endpoint, query_countries, penalized, central_bank_prefixes):
        mismatched = True
        score -= WRONG_COUNTRY_PENALTY
        why.append(_reason("geo-mismatch", "EU"))
    elif uncovered := _uncovered_countries(endpoint, penalized):
        # A cross-country operation of a fixed set, none of whose countries the
        # query names: it ranks below an operation that covers them, and says
        # which countries it lacks. It is no foreign source, so where nothing
        # covers them it still ranks above the national sources of other
        # countries, which would answer with another country's figures. The
        # reason goes first, where the six reasons a hit shows keep it.
        score -= WRONG_COUNTRY_PENALTY
        why.insert(0, _reason("geo-uncovered", ",".join(uncovered)))

    if query_countries:
        # A generic country-parameterized endpoint can answer for WHATEVER
        # country the query names (it is not fixed to one nation the way a
        # national source is), so it earns a positive boost rather than the
        # mismatch penalty above. A query that is only a country boosts every
        # such endpoint; a query with a topic as well boosts only those that
        # match the topic.
        country_only = not aliases and all(term in country_terms for term in query_terms)
        if profile.takes_country_param and (country_only or topic_hit):
            score += COUNTRY_PARAM_BOOST
            why.append(_reason("pattern", "country->param"))
            if country_answers is not None and not mismatched:
                country_answers.add(endpoint.operation_id)
    elif (any_country_cues & matched_words and profile.takes_country_param
          and _source_country(endpoint) is None):
        score += COUNTRY_PARAM_BOOST
        why.append(_reason("pattern", "any-country->param"))
        if place_answers is not None:
            place_answers.add(endpoint.operation_id)

    if term_hits is not None:
        term_hits[endpoint.operation_id] = (
            frozenset(strong_words), frozenset(matched_words), frozenset(keyword_words))

    # Deprecation: never above the live replacement.
    if endpoint.deprecated and endpoint.replaced_by:
        score -= DEPRECATED_REPLACED_PENALTY
        why.append(_successor_pointer(endpoint.replaced_by))

    # Every word it matched names the place: read in full, before the six
    # reasons a hit shows are cut.
    if place_only is not None and place_words:
        values = _matched_values(why)
        if values and set(values) <= place_words:
            place_only.add(endpoint.operation_id)

    return score, list(dict.fromkeys(why))[:6]


def known_toolsets(catalog: Catalog) -> set[str]:
    """Every toolset value the toolset filter below can match.

    Derived from the catalog itself, so it is exactly the accept-set of the
    filter in search_catalog - a caller can validate against this and be sure a
    passing value cannot silently match zero endpoints for taxonomy reasons.
    """
    return {endpoint.toolset for endpoint in catalog.endpoints}


def known_sources(catalog: Catalog) -> set[str]:
    """Every source value the source filter below can match.

    The filter accepts a value present in an endpoint's `sources` list OR equal
    to its `source_family`, so the accept-set is the union of both - wider than
    the source_family-only list reported by the sources listing. Deriving it
    here, next to the filter, keeps the two from drifting apart.
    """
    values: set[str] = set()
    for endpoint in catalog.endpoints:
        values.update(endpoint.sources or [endpoint.source_family])
        values.add(endpoint.source_family)
    return values


def _in_scope(endpoint: Endpoint, toolset: str | None, source: str | None) -> bool:
    """Whether the endpoint passes the toolset and source filters of search_catalog."""
    if toolset and endpoint.toolset != toolset:
        return False
    endpoint_sources = endpoint.sources or [endpoint.source_family]
    return not source or source in endpoint_sources or endpoint.source_family == source


# The bounds a query must fit before any work is done on it. Agent
# queries name an instrument, series, place or task in a few words; even the
# long NVDA question in the stopword note above is 16 tokens. A query past
# either bound is refused, never truncated, so no result is ever computed from
# words the caller did not know were dropped.
MAX_QUERY_CHARS = 1000
MAX_QUERY_TERMS = 64


def query_limit_error(query: str) -> dict[str, Any] | None:
    """The structured query_too_long error for a query past the bounds, else None.

    Characters are counted before tokenizing, so an oversized string costs one
    len() call and no regex pass. Terms are counted the way scoring counts them:
    every token of two or more characters, repeats included, because every
    repeat is scored again.
    """
    chars = len(query)
    terms = None if chars > MAX_QUERY_CHARS else len(_tokens(query))
    if terms is not None and terms <= MAX_QUERY_TERMS:
        return None
    return {
        "error": "query_too_long",
        "max_chars": MAX_QUERY_CHARS,
        "max_terms": MAX_QUERY_TERMS,
        "chars": chars,
        **({"terms": terms} if terms is not None else {}),
        "elapsed_ms": 0,
        "hint": (
            f"Shorten the query to at most {MAX_QUERY_TERMS} terms (runs of two or more "
            f"ASCII letters or digits, repeats counted) and {MAX_QUERY_CHARS} characters: "
            "name the instrument, series, place or task."
        ),
    }


def _bounded_reading(query: str) -> str:
    """The query as search reads it, never past the bounds it was accepted under.

    "house" is one letter longer than "home": a reading past the bounds leaves
    the accepted query as it is.
    """
    reading = read_home_prices_as_house_prices(query)
    return reading if query_limit_error(reading) is None else query


def _key_fields(operation_id: str, found: list[MacroKey]) -> dict[str, Any]:
    """The found keys of a hit, best first, with the values to call them by:
    each key its own country and section, or, on the multi-series operation,
    which answers them all in one call, that call's one ``series`` value on
    the hit."""
    if operation_id == MACRO_MULTI_OPERATION:
        return {"macro_keys": [key.to_dict() for key in found],
                "params": {"series": ",".join(key.key for key in found)}}
    return {"macro_keys": [{**key.to_dict(), "params": key.params} for key in found]}


def search_catalog(
    catalog: Catalog,
    query: str,
    *,
    toolset: str | None = None,
    source: str | None = None,
    limit: int = 10,
    today: date | None = None,
) -> list[dict[str, Any]]:
    """Search catalog operations by free-text query.

    ``today`` dates the nearest futures contract a trader's code names
    (default: the current UTC date).

    Raises ValueError for a query past the bounds; the tools and the CLI refuse
    such a query with query_limit_error before they call this.
    """
    if query_limit_error(query) is not None:
        raise ValueError("query_too_long: the query is past the search bounds")
    query = _bounded_reading(query)
    terms = _tokens(query)
    if not terms:
        return []
    # Strip English filler (function words of length >= 3) from the query terms.
    # The raw-empty guard above already handled a genuinely token-less query;
    # a query that is ALL stopwords ("what is the") yields an empty term list
    # here and falls through to pattern-only matching, returning no results when
    # no ticker/fx/central-bank/us-macro pattern fires (those detectors read the
    # raw `query`, so "what is AAPL" still routes via the ticker boost). A
    # 2-letter token goes only as lowercase _TWO_LETTER_FILLER, so ISO codes and
    # short tickers written in capitals stay.
    capitalized = {word.lower() for word in _UPPERCASE_TWO_LETTER_RE.findall(query)}
    terms = [
        term for term in terms
        if (len(term) < 3 or term not in _QUERY_STOPWORDS)
        and (term not in _TWO_LETTER_FILLER or term in capitalized)
    ]

    # Pattern detection runs against the raw query (preserves uppercase) so
    # tickers and currency codes can be identified before token-folding.
    tickers = detect_tickers(query)
    currency_pairs = detect_currency_pairs(query)
    central_bank_prefixes = matching_central_bank_prefixes(query)

    lowered = query.lower()
    # Crypto-domain hint: when the query references a known crypto asset or
    # blockchain concept, suppress the equity boost so "BTC market cap" / "Bitcoin
    # price" don't get pulled into quotes_symbol_* endpoints.
    crypto_phrase_terms = (
        "bitcoin", "ethereum", "solana", "cardano", "dogecoin", "ripple", "polkadot",
        "crypto", "coin", "token", "blockchain", "altcoin", "stablecoin",
        "mempool", "onchain",
    )
    has_crypto_context = (
        any(t in lowered for t in crypto_phrase_terms)
        or bool(_CRYPTO_SYMBOL_RE.search(_SYMBOL_CURRENCY_NAMES_RE.sub(" ", lowered)))
    )

    # Network-domain dominance: when two or more distinct networking terms
    # appear (traceroute, IXP, peering, ...), a ticker-shaped token is almost
    # certainly an acronym, not an equity symbol - suppress the ticker boost
    # the same way crypto context does (field test 2026-06-07: IXP routed a
    # Net Atlas query to top-20 quotes_symbol_*). Explicit equity vocabulary
    # ("stock price", "dividend") overrides the suppression, consistent with
    # the ambiguous-ticker gate in detect_tickers.
    network_dominated = (
        len(detect_network_terms(query)) >= 2
        and not query_has_equity_context(query)
    )

    # Symbol-aware gate: a ticker-like token in the RAW query means
    # the user asks about one instrument, so endpoints that take a symbol
    # input get the symbol-input boost. Crypto context and network dominance
    # suppress it exactly like the quotes_symbol boost. The phrase-based
    # extension below ("stock price" without a literal ticker) deliberately
    # does NOT enable it: the gate needs an explicit ticker-like token.
    has_ticker_token = bool(tickers) and not has_crypto_context and not network_dominated
    boost_quotes_symbol = has_ticker_token
    # Also boost markets toolset on common stock-related phrases that don't
    # contain a literal ticker but clearly target equity ("Apple stock price",
    # "Tesla market cap"). Crypto context still suppresses.
    if (
        not boost_quotes_symbol
        and not has_crypto_context
        and any(p in lowered for p in ("stock price", "share price", "stock market cap", "market cap"))
    ):
        boost_quotes_symbol = True
    # A company named before the singular "stock" asks for its listing as
    # "stock price" does: "Tesla stock" is not the treasury-stock filings.
    if not boost_quotes_symbol and not has_crypto_context and _names_a_company_listing(query, catalog):
        boost_quotes_symbol = True
    # In a listing question "stock" right after the name only marks the
    # listing, so it narrows nothing: "Tesla stock" ranked the splits first,
    # on the word their summary holds, above the price.
    if boost_quotes_symbol and any(
            match.group(1).lower() not in _NOT_A_COMPANY
            for match in _COMPANY_LISTING_RE.finditer(query)):
        terms = [term for term in terms if term != "stock"]

    boost_markets_toolset = boost_quotes_symbol
    # A question about one listing that names a period asks for its price
    # history; several listings with a period still ask for their prices.
    period_words = query_period_words(query)
    listing_period = boost_quotes_symbol and len(tickers) <= 1 and bool(period_words)
    # Its period words then ask for the history and narrow nothing else:
    # "Tesla stock last year" ranked futures contracts first, on "last" and
    # "year" in their keywords. "price" beside a period asks for the prices
    # over it, which the history answers as fully as the current price does:
    # "AAPL price since 2020" ranked the current quote first, on the word its
    # operation id holds.
    price_over_period = listing_period and not _NOW_WORDS & set(_tokens(query))
    if listing_period:
        terms = [term for term in terms if term not in period_words
                 and not (price_over_period and term in _PRICE_WORDS)]
    # One company's revenue, sales, profit or margin asks for its income
    # statement; a fund's sales are its sales loads.
    query_words = set(_tokens(query))
    listing_statement = (
        boost_quotes_symbol and len(tickers) <= 1 and ETF_TICKERS.isdisjoint(tickers)
        and bool(_LISTING_STATEMENT_WORDS & query_words) and not _FUND_WORDS & query_words)
    # Everyday names: a currency named in words, and the benchmarks, waterways,
    # ports and measures of detect_named_operations. Crypto context keeps
    # "convert bitcoin to dollars" a crypto price. A pair asks for a
    # conversion unless the query asks for the rate over time. A weather
    # question asked in weather, time and place words alone names the
    # forecast (the National Weather Service's for the United States), or the
    # history when it asks about the past.
    fx = None if has_crypto_context else detect_fx_request(query)
    named = detect_named_operations(query)
    named_operations = dict(named.operations)
    if fx is not None and fx.pair and not fx.over_time:
        named_operations.setdefault(FX_CONVERT_OPERATION, "currency pair")
    # A currency named alone asks what its rate is: the rate panel answers.
    if fx is not None and fx.alone:
        named_operations.setdefault(FX_PANEL_OPERATION, "currency")
    weather = detect_weather_request(query, terms)
    if weather is not None:
        named_operations.setdefault(weather.operation, weather.name)
    # A policy-rate word beside a central bank's name, with nothing else asked,
    # names the operation that holds the bank's policy rate, or the meeting
    # calendar when it asks when. Its words then score for those operations
    # alone, as a name's words do: "Bank Negara Malaysia interest rate" found
    # the bank's interbank rate.
    policy_rate = detect_policy_rate_request(query, terms, central_bank_prefixes)
    # A country's interest rate, with nothing else asked, is its central
    # bank's policy rate: "Canada interest rate" found the Bank of Canada's
    # prime rate first and its policy rate fourth.
    if not central_bank_prefixes:
        places = detect_query_countries(query)
        banks = [prefix for prefix, place in CENTRAL_BANK_PLACES.items()
                 if place in places and (prefix in CENTRAL_BANK_POLICY_RATES
                                         or prefix in CENTRAL_BANK_POLICY_RATE_KEYS)]
        if len(places) == 1 and len(banks) == 1:
            place_words = _country_terms(query, terms, places)
            by_place = detect_policy_rate_request(
                query, [term for term in terms if term not in place_words], banks)
            # The country stands in for the bank's name only beside a rate
            # word: "Canada decision" asks for no rate.
            if (by_place.operations or by_place.keys) and by_place.words & {"rate", "rates"}:
                policy_rate = by_place
        # The euro area is no country, so its interest rate is read here: the
        # ECB's policy rate ("eurozone interest rate" found the prediction
        # markets' open interest, "euro area interest rate" the yield curve).
        elif not places and (place_words := euro_area_words(query)):
            banks = [prefix for prefix, place in CENTRAL_BANK_PLACES.items()
                     if place == "EU" and (prefix in CENTRAL_BANK_POLICY_RATES
                                           or prefix in CENTRAL_BANK_POLICY_RATE_KEYS)]
            by_place = detect_policy_rate_request(
                query, [term for term in terms if term not in place_words], banks)
            if (by_place.operations or by_place.keys) and by_place.words & {"rate", "rates"}:
                policy_rate = by_place
    for operation, words in policy_rate.operations.items():
        named_operations.setdefault(operation, words)
    # Each name's words belong to the operations it points to.
    named_words = named.words | policy_rate.words
    own_named_words = dict(named.operation_words)
    for operation, words in policy_rate.operation_words.items():
        own_named_words[operation] = own_named_words.get(operation, frozenset()) | words
    # A meeting of the bank the query names is the calendar's question: the
    # calendar joins the central-bank prefixes, so the prefix boost the bank's
    # name gives its own operations lifts the calendar too ("when is the next
    # Fed meeting"). Its words were recorded where it was named.
    if central_bank_prefixes and MEETING_CALENDAR_OPERATIONS & named_operations.keys():
        central_bank_prefixes = [*central_bank_prefixes, *sorted(MEETING_CALENDAR_OPERATIONS)]
    boost_forex = bool(currency_pairs) or fx is not None
    boost_crypto = has_crypto_context
    boost_us_macro = detect_us_macro_query(query)
    query_countries = detect_query_countries(query)
    aliases = matching_aliases(query, query_countries)
    # The aliases that read a listing's price as its current quote ask, beside
    # a period, for the prices over it too: "Apple stock price since 2020"
    # ranked the current quote first on the alias alone.
    if price_over_period:
        aliases = {phrase: expansions for phrase, expansions in aliases.items()
                   if phrase not in _CURRENT_PRICE_ALIASES}
    # Geography resolves BEFORE the US-macro heuristic - the
    # word 'American' inside 'American Samoa' read as US context and the +30
    # FRED boost out-muscled the wrong-country penalty. An explicitly named
    # non-US geography suppresses the US-macro boost outright.
    if boost_us_macro and query_countries and "US" not in query_countries:
        boost_us_macro = False
    # Tokens consumed by pattern detectors are excluded from the coverage
    # bonus - the pattern boost IS their contribution.
    consumed: set[str] = {t.lower() for t in tickers}
    for base, quote in currency_pairs:
        consumed.update((base.lower(), quote.lower()))
    # Central-bank phrases that fired the cb pattern are consumed too:
    # 'federal reserve' tokens re-counted as coverage lifted the Z.1 flow-of-
    # funds op over the policy-rate op inside the SAME namespace. Token-
    # bounded: 'fed' the phrase must not consume via the substring 'FEDeral'.
    normalized_query = f" {' '.join(_tokens(query))} "
    if central_bank_prefixes:
        for cb_phrase in CENTRAL_BANK_PREFIX_BOOSTS:
            if f" {' '.join(_tokens(cb_phrase))} " in normalized_query:
                consumed.update(_tokens(cb_phrase))
    # Proper-name compounds: the constituent token names a toolset only by
    # accident ('federal FUNDS rate' is an interest rate, not the funds
    # toolset) - consume it so neither coverage nor toolset intent fires.
    for compound in _PROPER_NAME_COMPOUNDS:
        if f" {compound} " in normalized_query:
            consumed.update(compound.split())
    # Currency and other names are consumed too: their boost IS their
    # contribution, and their places join the geography penalty below.
    consumed.update(named.words)
    consumed.update(policy_rate.words)
    if weather is not None:
        consumed.update(weather.words)
    penalty_countries = set(query_countries) | named.countries
    if fx is not None:
        consumed.update(fx.words)
        penalty_countries |= fx.issuer_countries
    # A named central bank names the place it answers for, and "US" in any
    # spelling names the United States when no other place is named, as the
    # macro keys read it ("show us Japan GDP" asks about Japan): "Fed
    # inflation" and "U.S. inflation" ranked the inflation of Argentina among
    # the first answers.
    penalty_countries.update(
        CENTRAL_BANK_PLACES[prefix] for prefix in central_bank_prefixes
        if prefix in CENTRAL_BANK_PLACES
    )
    if not penalty_countries - {"US"} and query_names_united_states(query):
        penalty_countries.add("US")
    # A currency named right before a statistic every country reports names
    # its issuer's country, as the country's name would, where nothing else
    # names a place or a listing (a named central bank and "U.S." stand in
    # penalty_countries by now): "yen inflation" ranked the composite country
    # profile first, for any country, and not the inflation of Japan.
    currency_words: frozenset[str] = frozenset()
    if not (penalty_countries or has_ticker_token):
        currency_countries, currency_words = currency_statistic_places(query)
        query_countries |= currency_countries
        penalty_countries |= currency_countries
    # An exchange rate asked of no currency, place or bank names the rates of
    # every currency, as a pair names the conversion; its words score for that
    # operation alone, as a name's words do.
    if fx is None and not (penalty_countries or has_ticker_token or has_crypto_context
                           or central_bank_prefixes or named_operations):
        every_currency = detect_every_currency_request(query)
        if every_currency is not None:
            operation, words = every_currency
            named_operations[operation] = "exchange rates"
            named_words |= words
            own_named_words[operation] = own_named_words.get(operation, frozenset()) | words
    if not (penalty_countries or has_ticker_token or has_crypto_context
            or central_bank_prefixes or named_operations):
        # The words score for the BIS rates alone, the rates by country among
        # them, as a benchmark name's words do.
        cb_rate_words = detect_central_bank_rate_request(query)
        if cb_rate_words is not None:
            named_operations[CB_RATES_OPERATION] = "central bank policy rates"
            named_words |= cb_rate_words
            for operation in CB_RATES_OPERATIONS:
                own_named_words[operation] = (
                    own_named_words.get(operation, frozenset()) | cb_rate_words)
    # A statistic named in two words ("current account") scores its words
    # only for the operations that spell it, as a name's words do: "Germany
    # current account" ranked the current air quality first, on the word
    # "current", and the country profile fourth.
    spelling_operations: set[str] = set()
    for statistic, words in spelled_country_statistics(query).items():
        if " " not in statistic:
            continue
        named_words |= words
        for endpoint in catalog.endpoints:
            if any(_alias_matches_profile(_profile(endpoint), spelling)
                   for spelling in COUNTRY_STATISTIC_SPELLINGS[statistic]):
                spelling_operations.add(endpoint.operation_id)
                own_named_words[endpoint.operation_id] = (
                    own_named_words.get(endpoint.operation_id, frozenset()) | words)
    # Country tokens are NOT consumed: consuming them would strip the CORRECT
    # national source of the coverage credit for the country the user typed.
    # The country-param boost reads them separately, to tell a query that is
    # only a country from one with a topic as well.
    coverage_excluded = frozenset(consumed)
    place_terms = _country_terms(query, terms, query_countries)
    country_terms = place_terms | frozenset(
        term for term in terms if term in currency_words
    )
    # A question that is only a place asks for anything about it, so its
    # words score as they always did ("Portugal").
    where_words = frozenset() if set(terms) <= place_terms else place_terms
    # The curated series of a country/section operation, read off their
    # titles. A ticker, a currency, crypto, a named central bank, benchmark or
    # measure, or a weather question already says what the query asks for.
    macro_matches: dict[str, list[MacroKey]] = {}
    if not (has_ticker_token or boost_forex or has_crypto_context
            or central_bank_prefixes or named_operations):
        filler = _QUERY_STOPWORDS | _TWO_LETTER_FILLER | currency_words
        for endpoint in catalog.endpoints:
            if endpoint.macro_keys and _in_scope(endpoint, toolset, source):
                found = match_macro_keys(query, endpoint.macro_keys,
                                         query_countries=query_countries, ignore=filler)
                if found:
                    macro_matches[endpoint.operation_id] = found
    # A question that names no place may still name a series only one place
    # holds: "jobless claims" is the weekly US claims, which no other
    # country's keys hold. Whether its key answers the question is decided
    # after scoring (the unplaced key below). A topic the keys of two places
    # answer ("unemployment rate") names no one series.
    unplaced: dict[str, list[MacroKey]] = {}
    if not (macro_matches or penalty_countries or has_ticker_token or boost_forex
            or has_crypto_context or central_bank_prefixes or named_operations
            or query_names_united_states(query)):
        filler = _QUERY_STOPWORDS | _TWO_LETTER_FILLER
        for endpoint in catalog.endpoints:
            if endpoint.macro_keys and _in_scope(endpoint, toolset, source):
                found = match_unplaced_macro_keys(query, endpoint.macro_keys, ignore=filler,
                                                  limit=len(endpoint.macro_keys))
                if found:
                    unplaced[endpoint.operation_id] = found
        if len({key.key.partition("/")[0] for found in unplaced.values() for key in found}) != 1:
            unplaced = {}
    # The policy rate of a bank with no operation of its own is a curated key.
    if policy_rate.keys:
        for endpoint in catalog.endpoints:
            if endpoint.macro_keys and _in_scope(endpoint, toolset, source):
                found = [key for key in endpoint.macro_keys if key.key in policy_rate.keys]
                if found:
                    macro_matches[endpoint.operation_id] = found
    # A question about several curated series - of two places, or two of one
    # place - is answered in one call by the multi-series operation, which
    # takes the same keys: "US GDP vs Japan GDP" found both keys on the
    # one-series operation, and "US unemployment and inflation" no key.
    elif not (has_ticker_token or boost_forex or has_crypto_context
              or central_bank_prefixes or named_operations):
        filler = _QUERY_STOPWORDS | _TWO_LETTER_FILLER | currency_words
        multi = next((endpoint for endpoint in catalog.endpoints
                      if endpoint.operation_id == MACRO_MULTI_OPERATION), None)
        keyed = next((endpoint for endpoint in catalog.endpoints
                      if endpoint.operation_id == MACRO_KEY_OPERATION), None)
        if multi and keyed and _in_scope(multi, toolset, source):
            found = match_macro_key_series(query, keyed.macro_keys,
                                           query_countries=query_countries, ignore=filler)
            if found:
                macro_matches[MACRO_MULTI_OPERATION] = found
    macro_key_operations = {op: found[0].key for op, found in macro_matches.items()}
    # The key names the series the US-macro boost reaches for through FRED's
    # generic proxy, so the boost stays on the proxy alone, below the key's
    # hit (the clamp after scoring): a call that sends a FRED series id still
    # finds the proxy among the hits it selects from. A US key is US-macro
    # intent of its own ("US nonfarm payrolls" names no word of the boost's).
    proxy_beside_key = bool(macro_matches) and (boost_us_macro or any(
        key.params["country"] == "us" for found in macro_matches.values() for key in found
    ))
    if macro_matches:
        boost_us_macro = False
    # A question that names no place - no country in any spelling, no
    # currency's issuer, no market or port, no central bank, no listing - and
    # asks for a statistic every country reports asks for it for whichever
    # country the user means, in its own word or in other words.
    names_place = bool(
        penalty_countries or central_bank_prefixes or has_ticker_token
        or query_names_united_states(query)
    )
    # The euro area or the EU, as the macro keys read it, is the place of no
    # national source, "EU" as for the ECB, so every national source steps
    # down: "EU inflation" listed the inflation of Argentina and US TIPS among
    # its first answers. It names no place above, since the euro area is no
    # country the operations that take a country boost for.
    names_euro_area = query_names_euro_area(query)
    if names_euro_area:
        penalty_countries.add("EU")
    spelled = {} if names_place else spelled_country_statistics(query)
    any_country_cues = frozenset() if names_place else (
        country_statistic_words(query) | frozenset(spelled)
    )
    query_ratio_bases = _ratio_base_statistics([with_statistic_words(query)])
    ratio_cues = any_country_cues & query_ratio_bases
    ratio_numerators = _ratio_numerators(with_statistic_words(query)) if ratio_cues else {}

    scored: list[tuple[int, Endpoint, list[str]]] = []
    country_answers: set[str] = set()
    place_answers: set[str] = set()
    term_hits: dict[str, tuple[frozenset[str], frozenset[str], frozenset[str]]] = {}
    place_only: set[str] = set()

    def score_endpoint(
        endpoint: Endpoint,
        key_operations: dict[str, str],
        answers: set[str],
        places_found: set[str],
        hits: dict[str, tuple[frozenset[str], frozenset[str], frozenset[str]]] | None,
        place_only: set[str] | None = None,
    ) -> tuple[int, list[str]]:
        return _score(
            endpoint,
            [*terms, *sorted(frozenset(spelled) - set(terms))],
            aliases,
            boost_quotes_symbol=boost_quotes_symbol,
            boost_listing_history=listing_period,
            boost_listing_statement=listing_statement,
            boost_markets_toolset=boost_markets_toolset,
            boost_symbol_input=has_ticker_token,
            boost_etf_symbol=has_ticker_token and not ETF_TICKERS.isdisjoint(tickers),
            boost_forex=boost_forex,
            boost_crypto=boost_crypto,
            boost_us_macro=boost_us_macro or (
                proxy_beside_key and endpoint.operation_id == US_MACRO_PROXY_OPERATION
            ),
            central_bank_prefixes=central_bank_prefixes,
            query_countries=query_countries,
            coverage_excluded=coverage_excluded,
            country_terms=country_terms,
            penalty_countries=penalty_countries,
            named_operations=named_operations,
            named_words=named_words,
            own_named_words=own_named_words.get(endpoint.operation_id, frozenset()),
            macro_key_operations=key_operations,
            country_answers=answers,
            any_country_cues=any_country_cues,
            ratio_cues=ratio_cues,
            ratio_numerators=ratio_numerators,
            spelled_statistics=frozenset(spelled),
            place_answers=places_found,
            term_hits=hits,
            query_ratio_bases=query_ratio_bases,
            place_words=where_words,
            place_only=place_only,
        )

    for endpoint in catalog.endpoints:
        if not _in_scope(endpoint, toolset, source):
            continue
        score, why = score_endpoint(endpoint, macro_key_operations, country_answers,
                                    place_answers, term_hits if any_country_cues else None,
                                    place_only)
        if score > 0:
            scored.append((score, endpoint, why))

    # Structural guarantee: beside a macro key's hit, FRED's generic proxy
    # ranks strictly below it, whatever its own text matches - the key names
    # the series, the proxy answers the series ids the key does not hold.
    key_hits = [(score, endpoint.operation_id) for score, endpoint, _ in scored
                if endpoint.operation_id in macro_key_operations]
    if proxy_beside_key and key_hits:
        key_score, key_operation = max(key_hits)
        for i, (score, endpoint, why) in enumerate(scored):
            if endpoint.operation_id == US_MACRO_PROXY_OPERATION and score >= key_score:
                scored[i] = (key_score - 1, endpoint, [*why, _reason("clamped-below", key_operation)])

    # Structural guarantee: a question about several curated series ranks the
    # one call that answers them all first.
    if MACRO_MULTI_OPERATION in macro_matches and scored:
        top = max(score for score, _, _ in scored)
        for i, (_, endpoint, why) in enumerate(scored):
            if endpoint.operation_id == MACRO_MULTI_OPERATION:
                scored[i] = (top + 1, endpoint, [*why, _reason("first", "several-series")])

    # Structural guarantee: a national source of a country the query does not
    # name ranks below every operation that answers for the country it names,
    # and below every other operation that is no such source too:
    # "Venezuelan GDP" found the GDP of Spain above the World Bank and the
    # composite country profile, which take Venezuela, and "Germany trade
    # balance" the US and UK trade balances right after the one operation
    # that answers it. The euro area, named alone, is the place of no
    # national source, and the operations that take a country answer it for
    # any one: "EU inflation" listed the Bank of Russia's household survey
    # among its first ten, on the inflation it names.
    answers = country_answers or (place_answers if names_euro_area else set())
    answering = [score for score, endpoint, _ in scored
                 if endpoint.operation_id in answers]
    if answering:
        # The floor reads "foreign" as the clamp does, so a foreign euro-area
        # operation never sets the floor the others are clamped to.
        foreign = [_is_foreign_source(endpoint, penalty_countries) or _is_foreign_euro_area(
                       endpoint, query_countries, penalty_countries, central_bank_prefixes)
                   for _, endpoint, _ in scored]
        floor = min(score for (score, endpoint, _), outside in zip(scored, foreign, strict=True)
                    if not outside or endpoint.operation_id in answers)
        for i, (score, endpoint, why) in enumerate(scored):
            if foreign[i] and score >= floor:
                scored[i] = (floor - 1, endpoint, [*why, _reason("clamped-below", "country-answers")])

    # Structural guarantee: beside a country the query names, an operation of
    # a fixed set of places that takes no country ranks below that country's
    # own source of the question: the European Commission's harmonised survey
    # republishes, for each member, the survey a national institute runs, and
    # "Statistics Netherlands consumer confidence" found the EU's indicator
    # above Statistics Netherlands. Two conditions bound it.
    # The own source must answer the same measure the question asks for: its
    # measurable words (_answers_every_word) must hold every measure word of
    # the question, the words left after the place's words, the words naming
    # either side's source (_source_words) and the words that measure nothing
    # (_RATIO_NON_MEASURES). One shared word is not enough: on "economic"
    # alone, Italy's consumer confidence held the EU's economic sentiment
    # below it for "Italy economic sentiment". An own source that matches
    # nothing but the place's words is no source of the question either.
    # And a question that names the fixed-set operation's own source, as the
    # API serves it ("Eurostat"), chose that operation: it is never held
    # below, as "Eurostat consumer confidence Netherlands" was below CBS.
    if query_countries:
        query_words = frozenset(terms)
        fixed = [endpoint for _, endpoint, _ in scored
                 if endpoint.operation_id in OPERATION_COUNTRY_COVERAGE
                 and not _profile(endpoint).takes_country_param]
        fixed_ids = {endpoint.operation_id for endpoint in fixed}
        owners = [endpoint for _, endpoint, _ in scored
                  if _source_country(endpoint) in query_countries]
        source_words = frozenset().union(*(_source_words(endpoint) for endpoint in [*fixed, *owners]))
        measure_words = frozenset(
            term for term in query_words
            if term not in country_terms and term not in source_words
            and term not in _RATIO_NON_MEASURES and not term.isdigit())
        own = [score for score, endpoint, why in scored
               if _source_country(endpoint) in query_countries
               and not _matches_only_place_words(why, country_terms)
               and _answers_every_word(endpoint, measure_words)]
        if own:
            best_own = max(own)
            for i, (score, endpoint, why) in enumerate(scored):
                if (score >= best_own and endpoint.operation_id in fixed_ids
                        and _source_words(endpoint).isdisjoint(query_words)):
                    scored[i] = (best_own - 1, endpoint, [*why, _reason("clamped-below", "own-source")])

    # Structural guarantee: beside a place and a statistic spelled in two
    # words, an operation that matches nothing but the place's words ranks
    # below the best operation that spells the statistic: "US current account"
    # ranked the US weather forecasts first, on the word "us" alone, and the
    # country profile, which answers it for the place by its country
    # parameter, sixth.
    spelled_scores = [score for score, endpoint, _ in scored
                      if endpoint.operation_id in spelling_operations]
    if spelled_scores and country_terms:
        best = max(spelled_scores)
        for i, (score, endpoint, why) in enumerate(scored):
            if (score >= best and endpoint.operation_id not in spelling_operations
                    and _matches_only_place_words(why, country_terms)):
                scored[i] = (best - 1, endpoint, [*why, _reason("clamped-below", "statistic")])

    # Equal scores: the default operation of a topic word the query names
    # comes first ("weather" -> the worldwide forecast), and in a listing
    # question the prices of several listings ("TLT SPY"), the price history
    # ("TLT since 2020") or the price ("TLT"), then operation_id.
    defaults = topic_default_operations(query)
    if boost_quotes_symbol:
        defaults |= {
            LISTINGS_DEFAULT_OPERATION if len(tickers) > 1
            else LISTING_HISTORY_OPERATION if listing_period
            else LISTING_DEFAULT_OPERATION
        }
    # One ETF's ticker beside the word ETF and nothing else ("SPY ETF"): its
    # snapshot before the other per-ETF operations it ties.
    rest = set(terms) - {ticker.lower() for ticker in tickers}
    if (has_ticker_token and len(tickers) == 1 and not ETF_TICKERS.isdisjoint(tickers)
            and rest and rest <= _ETF_WORDS):
        defaults |= {ETF_DEFAULT_OPERATION}

    def tie_break(endpoint: Endpoint) -> tuple[bool, str]:
        return endpoint.operation_id not in defaults, endpoint.operation_id

    # Structural guarantee: a question that names no place and asks for a
    # statistic every country reports ranks a national source that answers it
    # below every operation that answers it for whichever country is meant,
    # for the national source answers for one country the question never
    # named: "how do oil prices affect inflation" found the inflation of
    # Argentina first. A national source keeps its rank when it answers a word
    # of the question that none of those operations answers: in "coffee prices
    # and inflation" FRED holds the coffee price. The two groups trade the
    # slots they hold in the ranking between them, each slot a score and a
    # tie-break, so every other operation keeps its slot and an equal score
    # never ranks a national source first: pushed below the weakest of those
    # operations instead, the national sources fell below operations that
    # answer nothing the question asks ("GDP" found a weather product first).
    # The words that name a statistic in other words are the statistic, which
    # every one of those operations answers: "consumer" and "prices" in
    # "consumer prices". A word named right before the statistic that an
    # operation answering the statistic names in its keywords, and none of
    # those operations answers, is the subject of the question, so that
    # operation takes the first of the slots: "coffee CPI" found the CPI of
    # every country above FRED, which holds the coffee price index. A word
    # only its other fields name is too weak for that ("forecast",
    # "history"), and so is a word elsewhere in the question ("CPI for
    # countries producing coffee" asks for the CPI): either keeps its rank.
    held: dict[str, tuple[bool, str]] = {}
    places = [i for i, (_, endpoint, _) in enumerate(scored)
              if endpoint.operation_id in place_answers]
    if places:
        answered = frozenset().union(
            *(term_hits[scored[i][1].operation_id][1] for i in places), *spelled.values())
        statistic_words = any_country_cues | frozenset().union(*spelled.values())
        # A word that names a national source answers for those operations
        # only in a field besides their description: a country table that
        # says which producer one of its rows comes from is no source the
        # question named, and "CBS consumer confidence" found it above every
        # CBS operation.
        held_by_places = frozenset().union(
            *(term_hits[scored[i][1].operation_id][0] for i in places))
        # Right before means with only a space between: "coffee, CPI" asks
        # for two things. A question that names more than one statistic
        # ("coffee GDP; CPI") has no one statistic its subject belongs to.
        lowered = query.lower()
        named_before = frozenset(
            word.group() for word, after in pairwise(TOKEN_RE.finditer(lowered))
            if len(any_country_cues) == 1
            and word.group() not in statistic_words
            and not lowered[word.end():after.start()].strip()
            and (after.group() in statistic_words
                 or after.group().removesuffix("s") in statistic_words)
        )
        subjects: list[int] = []
        national: list[int] = []
        for i, (_, endpoint, _) in enumerate(scored):
            strong, matched, keywords = term_hits[endpoint.operation_id]
            if endpoint.operation_id in place_answers or not any_country_cues & matched:
                continue
            if (keywords - answered) & named_before:
                subjects.append(i)
            # The ECB answers for the euro area alone, one place the question
            # never named: "bond yield" found the euro area yield curve first.
            # A word that says the statistic is a nation's names no source of
            # one nation: "national debt to GDP" found Spain's quarterly
            # national accounts first, on the word their summary holds. An
            # operation of a fixed set of places answers for those alone, and
            # here it takes no country (one that does is among the answers
            # above): "consumer confidence" found the EU's survey first. One
            # that covers the euro area answers a question that names it.
            elif (_source_country(endpoint) is not None
                  or (not names_euro_area and endpoint.operation_id.startswith("ecb_"))
                  or (endpoint.operation_id in OPERATION_COUNTRY_COVERAGE and not (
                      names_euro_area
                      and "EU" in OPERATION_COUNTRY_COVERAGE[endpoint.operation_id]))
                  ) and not strong - answered - _NATION_WORDS and not (
                      (strong & _source_name_words(endpoint)) - held_by_places - statistic_words):
                national.append(i)

        def slot_of(i: int) -> tuple[int, bool, str]:
            return -scored[i][0], *tie_break(scored[i][1])

        # A question that names what its ratio measures asks for that measure:
        # an operation that names it answers before one that names only the
        # base. "government debt to GDP" found GDP per capita first, an
        # operation that names no debt. One that names more of the words the
        # ratio measures answers before one that names fewer: the indicator
        # panel, which names a "government bond yield", came first for it
        # above the country profile, which names government debt.
        numerators = frozenset().union(*ratio_numerators.values())

        def place_slot(i: int) -> tuple[int, int, bool, str]:
            measures = _profile(scored[i][1]).measures
            named = sum(_names_any(frozenset({word}), measures) for word in numerators)
            return -named, *slot_of(i)

        group = {i: "subject" for i in subjects} | {i: "place" for i in places} | {
            i: "national" for i in national}
        before = {i: slot_of(i) for i in group}
        after = dict(zip(
            [*sorted(subjects, key=slot_of), *sorted(places, key=place_slot),
             *sorted(national, key=slot_of)],
            sorted(before.values()), strict=True))
        for i, slot in after.items():
            if slot == before[i]:
                continue
            # The note names what the row moved past: the rows it overtook,
            # or the rows that overtook it.
            if slot < before[i]:
                passed = {group[j] for j in group if before[j] < before[i] and after[j] > slot}
                note = _reason("lifted-above", "any-country-answers" if "place" in passed
                               else "national-sources")
            else:
                passed = {group[j] for j in group if before[j] > before[i] and after[j] < slot}
                note = _reason("clamped-below", "any-country-answers" if "place" in passed
                               else "subject-answers")
            _, endpoint, why = scored[i]
            scored[i] = (-slot[0], endpoint, [*why, note])
            held[endpoint.operation_id] = slot[1:]

    # The unplaced key: a question that names no place, asks for a statistic
    # every country reports and names a word that no operation answering it
    # for whichever country is meant answers, asks for the series one place
    # alone holds under that word: "jobless claims" asks for the weekly US
    # claims, not for the unemployment rate. A word one of them answers asks
    # for that operation ("youth unemployment"). The key ranks right after
    # the first of those operations, never above it, for it answers for a
    # country the question never named, and its tie-break follows that
    # operation's directly, so it takes the next slot.
    if unplaced and places:
        answered = frozenset().union(
            *(term_hits[scored[i][1].operation_id][1] for i in places), *spelled.values())
        unanswered = {term for term in terms if len(term) >= 3} - answered - _QUERY_STOPWORDS
        named = frozenset(form for term in unanswered for form in _singulars(term))
        # The unanswered word names the series: it is the noun its title is
        # named for, not a word that qualifies it ("initial unemployment").
        unplaced = {
            op: found for op, found in unplaced.items()
            if named & _singulars(_head_word(found[0].title))
        }
        if unplaced:
            def order_of(i: int) -> tuple[int, bool, str]:
                return -scored[i][0], *held.get(scored[i][1].operation_id, tie_break(scored[i][1]))

            first = min(places, key=order_of)
            score, after_default, after_tie = order_of(first)
            after_id = scored[first][1].operation_id
            # An answer for any country, or a row already at or above the
            # first of them by score and tie-break, keeps its place.
            ahead = {scored[i][1].operation_id for i in range(len(scored))
                     if order_of(i) <= (score, after_default, after_tie)}
            for endpoint in catalog.endpoints:
                if endpoint.operation_id not in unplaced:
                    continue
                if endpoint.operation_id in place_answers or endpoint.operation_id in ahead:
                    continue
                macro_matches[endpoint.operation_id] = unplaced[endpoint.operation_id][:3]
                key = unplaced[endpoint.operation_id][0].key
                own, why = score_endpoint(endpoint, {endpoint.operation_id: key}, set(), set(), None)
                scored = [item for item in scored if item[1] is not endpoint]
                if own >= -score:
                    own, why = -score, [*why, _reason("clamped-below", after_id)]
                    held[endpoint.operation_id] = (after_default, f"{after_tie}\x00")
                scored.append((own, endpoint, why))
    # With no answer for any country, the series the US alone holds is the
    # answer when the question names it by a word of its title that no
    # operation names as what it answers: "nonfarm payrolls" and "housing
    # starts" are the US series (owner, 2026-10-10: a term only the US keys
    # hold reads as the US). Its key ranks on its own score. A question whose
    # every word of the title an operation names keeps that operation's
    # answer: "retail sales" and "retail sales numbers" are the national
    # retail sales of whichever country is meant.
    elif unplaced and not names_place:
        words = {term for term in terms if len(term) >= 3} - _QUERY_STOPWORDS
        # Every side in every singular form: "payrolls" is named by an
        # operation that names "payroll".
        named = frozenset(form for endpoint in catalog.endpoints
                          for word in _subject_words(endpoint) for form in _singulars(word))
        unnamed = frozenset(form for term in words if not _singulars(term) & named
                            for form in _singulars(term))
        for endpoint in catalog.endpoints:
            found = unplaced.get(endpoint.operation_id)
            if not found or found[0].key.partition("/")[0] != "us":
                continue
            if not unnamed & frozenset(form for word in _tokens(found[0].title) for form in _singulars(word)):
                continue
            macro_matches[endpoint.operation_id] = found[:3]
            own, why = score_endpoint(endpoint, {endpoint.operation_id: found[0].key}, set(), set(), None)
            scored = [item for item in scored if item[1] is not endpoint]
            scored.append((own, endpoint, why))

    # Structural guarantee: a deprecated route never outranks its live
    # replacement, whatever the token luck (a query built from the legacy
    # summary text otherwise always wins textually). Clamp strictly below.
    by_id = {endpoint.operation_id: score for score, endpoint, _ in scored}
    for i, (score, endpoint, why) in enumerate(scored):
        if endpoint.deprecated and endpoint.replaced_by:
            # A replacement matching NOTHING (absent from scored)
            # must not leave the deprecated route standing on its legacy
            # text - default 0 clamps it out of the results entirely; the
            # why-pointer to the successor still ships on any surviving entry.
            rep_score = by_id.get(endpoint.replaced_by, 0)
            if score >= rep_score:
                scored[i] = (rep_score - 1, endpoint,
                             [*why, _reason("clamped-below", endpoint.replaced_by)])
    # A deprecated route that names no replacement ranks below every live
    # answer: "geocode Berlin" ranked weather_geocode first, on the word its
    # id spells, above geocoding_search. It stays in the results, for it may
    # be the one operation that answers ("crude oil pipelines"): at a floor of
    # 1 it keeps that score and its tie-break sorts it after the live answers.
    live = [score for score, endpoint, _ in scored
            if score > 0 and not endpoint.deprecated]
    if live:
        floor = min(live)
        for i, (score, endpoint, why) in enumerate(scored):
            if endpoint.deprecated and not endpoint.replaced_by and score >= floor:
                scored[i] = (max(floor - 1, 1), endpoint, [*why, _reason("clamped-below", "live")])
                held[endpoint.operation_id] = (True, f"\U0010ffff{endpoint.operation_id}")

    # Structural guarantee: a listed instrument the query names by a trader's
    # code (Si, Cr, USDCNH, a .ME symbol) ranks the operations that serve its
    # symbol first, in the order the query names the instruments, and each of
    # those hits lists the symbols to call it with. No operation's text holds
    # those codes: a query for the Si future against the rouble found the
    # currency conversion and the US futures routes, "USDCNH offshore yuan
    # spot" an ETF quote and weather zones, while SiH7.ME and CNH=X answered
    # on the quote and chart operations (2026-12-24).
    instrument_symbols: dict[str, list[dict[str, str]]] = {}
    instrument_names: dict[str, str] = {}
    for instrument in detect_instruments(query, today or datetime.now(UTC).date()):
        for operation in instrument.operations:
            instrument_symbols.setdefault(operation, []).append(instrument.entry())
            instrument_names.setdefault(operation, instrument.name)
    leading = []
    for operation in instrument_symbols:
        try:
            endpoint = catalog.get(operation)
        except KeyError:
            continue
        if _in_scope(endpoint, toolset, source):
            leading.append(endpoint)
    if leading:
        top = max((score for score, _, _ in scored), default=0)
        position = {endpoint.operation_id: i for i, (_, endpoint, _) in enumerate(scored)}
        for rank, endpoint in enumerate(leading):
            operation = endpoint.operation_id
            marks = [_reason("name", instrument_names[operation]), _reason("first", "instrument")]
            lifted = top + len(leading) - rank
            if operation in position:
                _, _, why = scored[position[operation]]
                scored[position[operation]] = (lifted, endpoint, list(dict.fromkeys([*marks, *why]))[:6])
            else:
                scored.append((lifted, endpoint, marks))
            held.pop(operation, None)
            place_only.discard(operation)
    instrument_symbols = {endpoint.operation_id: instrument_symbols[endpoint.operation_id]
                          for endpoint in leading}

    scored = [item for item in scored if item[0] > 0]
    # A generic word carries no hit on its own once another hit above the
    # score cut matches a word of three letters or more that is not generic:
    # "daily streamflow Potomac" listed every daily table above the one
    # operation that says streamflow. A hit cut for its score is never
    # returned, so the word it matched is no subject the answer holds. A mark
    # on a hit (a clamp, a lift, a penalty) is not a word the question said.
    if any(len(value) >= 3 and value not in _GENERIC_WORDS
           for _, _, why in scored for value in _matched_values(why)):
        scored = [item for item in scored if not _generic_only(item[2])]
    # A word that names the place the question names says where, not what: a
    # hit that matched nothing else answers nothing asked, a national source
    # of that place too. "Russian oil price" listed the Russian watchlists
    # and the languages on the word "Russian" alone, and "Sweden interest
    # rate decision" the Swedish construction statistics. Each hit is judged
    # on its own words, so every other hit stays. It is dropped only here, so
    # the floors the clamps above read stay as they were: a floor read
    # without it rose, and "India trade balance" listed the US trade balance
    # in its first three.
    scored = [item for item in scored if item[1].operation_id not in place_only]
    # A slot the trade above handed over keeps its tie-break.
    scored.sort(key=lambda item: (
        -item[0], *held.get(item[1].operation_id, tie_break(item[1])),
    ))
    return [
        {
            "operation_id": endpoint.operation_id,
            "method": endpoint.method,
            "path": endpoint.path,
            "summary": endpoint.summary,
            "toolset": endpoint.toolset,
            "source_family": endpoint.source_family,
            "sources": endpoint.sources or [endpoint.source_family],
            "tags": endpoint.tags,
            "required_parameters": endpoint.required_parameters,
            **({"required_groups": [list(g) for g in endpoint.required_groups],
                "groups_mutually_exclusive": endpoint.groups_mutually_exclusive}
               if endpoint.required_groups else {}),
            # The series the query names, best first, with the values to call
            # them by.
            **(_key_fields(endpoint.operation_id, macro_matches[endpoint.operation_id])
               if endpoint.operation_id in macro_matches else {}),
            # The listed instruments the query names, with the symbol to call
            # this operation with.
            **({"instruments": instrument_symbols[endpoint.operation_id]}
               if endpoint.operation_id in instrument_symbols else {}),
            "score": score,
            "why": why,
        }
        for score, endpoint, why in scored[: max(0, limit)]
    ]
