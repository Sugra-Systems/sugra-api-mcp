"""Listed instruments a trader names in a search query, read as the symbols
the listing operations take.

A trader asks for "Si", "Cr" or "USDCNH": words no operation's text holds,
because the listing operations take a symbol and leave its form to the
caller. The forms differ by market: a futures contract on the Russian
exchange is its root, month letter and year digit with the .ME suffix
(SiH7.ME), a spot currency pair ends in =X (CNH=X for USD/CNH, EURUSD=X)
and a currency future listed in the US in =F (CNH=F, 6E=F). An agent that
could not build the symbol from the trader's words concluded the data was
not there, while every leg answered. This module reads those names and
gives the symbol each one is called by and the operations that serve it, so
search ranks those operations first and hands the symbol over. Within one
query the instruments come in the order the query names them, the quote
operations first for each. The one exception is a basis question: the
instrument of the exchange's basis operation, which takes the bare root, is
ranked ahead of every other instrument, the quote of the same contract
included, because the question asked for the basis.

Every form below was checked against the live API on 2026-12-25: the
futures contracts, perpetual futures, shares, index and OFZ bond through
the quote operations, the pairs and the =F futures through the chart and
the batch quotes. The quote operations refuse an =X or =F symbol.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from .aliases import _KNOWN_CURRENCIES, _NON_TICKER_WORDS, query_period_words

QUOTE_OPERATION = "quotes_symbol_price"
HISTORY_OPERATION = "quotes_symbol_historical"
CHART_OPERATION = "market_chart_symbol"
BATCH_OPERATION = "market_batch_quotes"
BASIS_OPERATION = "futures_root_me_basis"

# The operations that take each kind of symbol, the current quote first.
# A question that asks for a series takes the history first.
_LISTED_OPERATIONS = (QUOTE_OPERATION, HISTORY_OPERATION)
_LISTED_SERIES_OPERATIONS = (HISTORY_OPERATION, QUOTE_OPERATION)
# A pair or an =F future: the chart serves its bars, current and past, and
# the batch quotes its current quote.
_PAIR_OPERATIONS = (CHART_OPERATION, BATCH_OPERATION)
_BASIS_OPERATIONS = (BASIS_OPERATION,)

# Instruments read from one query, at most; the rest are left out.
MAX_INSTRUMENTS = 8

_MONTH_CODES = "FGHJKMNQUVXZ"
_MONTH_NAMES = (
    "January", "February", "March", "April", "May", "June", "July",
    "August", "September", "October", "November", "December",
)

# Futures roots with quarterly contracts (March, June, September, December),
# each trading to the third Thursday of its month: the root as it is written
# in the symbol, the spellings a query may use, and what it is. "EU" is no
# spelling of Eu: in capitals it names the European Union.
_QUARTERLY_ROOTS: dict[str, tuple[frozenset[str], str]] = {
    "Si": (frozenset({"Si", "SI", "si"}), "USD/RUB futures"),
    "Eu": (frozenset({"Eu"}), "EUR/RUB futures"),
    "CR": (frozenset({"CR", "Cr", "cr"}), "CNY/RUB futures"),
    "RI": (frozenset({"RI"}), "Russia index futures in USD terms"),
    "MX": (frozenset({"MX"}), "Russia index futures in RUB terms"),
}
# Futures roots with a contract for every month; the nearest one listed is
# the next calendar month's (BRZ6 had expired and BRF7 traded on 2026-12-25).
_MONTHLY_ROOTS: dict[str, tuple[frozenset[str], str]] = {
    "BR": (frozenset({"BR"}), "Brent crude futures"),
}
_ROOTS = {**_QUARTERLY_ROOTS, **_MONTHLY_ROOTS}
# The roots the exchange's basis operation takes as its `root` value, written
# as the symbol writes them. The one list of the futures roots a trader names
# in a query: the trader-case spellings below come out of it.
_BASIS_ROOTS: tuple[str, ...] = ("Si", "Eu", "CR")
# A root written as a trader writes it, mixed case (Si, Eu, Cr), names the
# contract whatever else the query says once a second such root or the rouble
# stands beside it ("Si/Cr spread").
_TRADER_CASE_ROOTS: frozenset[str] = frozenset(
    spelling for root in _BASIS_ROOTS for spelling in _ROOTS[root][0] if spelling.istitle()
)

# Perpetual futures: one symbol each, no month.
_PERPETUALS: dict[str, str] = {
    "USDRUBF": "USD/RUB perpetual futures",
    "EURRUBF": "EUR/RUB perpetual futures",
    "CNYRUBF": "CNY/RUB perpetual futures",
}
_INDEX_CODES: dict[str, str] = {"IMOEX": "Russia equity index in RUB"}
_OFZ_EXAMPLE = "SU26238RMFS4.ME"

# The words that place a question on the Russian exchange.
_EXCHANGE_WORDS_RE = re.compile(
    r"\b(?:moex|forts|mosbirzha|moscow\s+exchange|russian\s+(?:exchange|futures|stocks?|shares))\b",
    re.IGNORECASE,
)
# A basis question ("basis points" is a unit of a rate, no basis to a spot) and
# the words that place it in Russia: a root beside both is the root of the
# exchange's basis operation, whether or not the exchange is named.
_BASIS_RE = re.compile(r"\bbasis\b(?!\s+points?\b)", re.IGNORECASE)
_RUSSIA_RE = re.compile(r"\b(?:moscow|russia|russian)\b", re.IGNORECASE)
_ROUBLE_RE = re.compile(r"\b(?:RUB|rubles?|roubles?)\b", re.IGNORECASE)
_LISTED_SUFFIX_RE = re.compile(r"\b([A-Za-z0-9_]{1,20}(?:\.[A-Za-z0-9]{1,10}){0,2})\.ME\b")
_CONTRACT_RE = re.compile(r"\b(Si|SI|si|Eu|CR|Cr|cr|RI|MX|BR)([FGHJKMNQUVXZ])(\d)(\.ME)?\b")
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")
_SHARE_RE = re.compile(r"\b[A-Z]{4,5}\b")

# A pair written as one word, the way a trader writes it (USDCNH, EURUSD,
# eurusd): in capitals or in lower case, never in a mixed case.
_JOINED_PAIR_RE = re.compile(r"\b(?:([A-Z]{3})([A-Z]{3})|([a-z]{3})([a-z]{3}))\b")
# A pair written with a separator (USD/CNH, USD-CNH, USD CNH). A lookahead,
# so that a word before the pair cannot take its first code: "<word> USD/CNH"
# read "<word> USD" and left "CNH" alone.
_SPLIT_PAIR_RE = re.compile(r"\b(?=([A-Z]{3})\s*[/\- ]\s*([A-Z]{3})\b)")
_OFFSHORE_YUAN_RE = re.compile(r"\boffshore\s+(?:yuan|renminbi|rmb)\b", re.IGNORECASE)
_PAIR_CURRENCIES: frozenset[str] = _KNOWN_CURRENCIES | {"CNH"}
# The offshore yuan is no currency the forex operations serve, so a pair
# written with it is read here in any spelling.
_OFFSHORE = "CNH"
_FUTURES_RE = re.compile(r"\bfutures?\b", re.IGNORECASE)
_FUTURES_EXCHANGE_RE = re.compile(r"\bCME\b", re.IGNORECASE)
_SPOT_RE = re.compile(r"\bspot\b", re.IGNORECASE)
# The =F currency future of each currency quoted against the US dollar. Each
# is quoted in US dollars per unit of the currency, the offshore yuan's in
# yuan per US dollar.
_DOLLAR_FUTURES: dict[str, str] = {
    "CNH": "CNH=F", "EUR": "6E=F", "JPY": "6J=F", "GBP": "6B=F", "CAD": "6C=F",
    "AUD": "6A=F", "CHF": "6S=F", "NZD": "6N=F", "MXN": "6M=F", "BRL": "6L=F",
}

# Words that ask for a series rather than the price now.
_SERIES_WORDS: frozenset[str] = frozenset({
    "history", "historical", "chart", "charts", "candles", "candle", "bars", "ohlc",
    "ohlcv", "hourly", "intraday", "series", "timeseries",
})
# Words of four or five capitals that are no share code beside the
# exchange's name.
_NOT_A_SHARE: frozenset[str] = frozenset({
    "MOEX", "FORTS", "IMOEX", "SPOT", "PRICE", "QUOTE", "DAILY", "WHAT", "SHOW",
    "INDEX", "BOND", "BONDS", "OHLC", "OHLCV", "HOUR", "WEEK", "YEAR", "TODAY", "LAST",
    "NEXT", "FRONT", "EURO", "EUROS", "RUBLE", "ROUBLE", "YUAN", "RATE", "RATES", "CHART",
    "BRENT", "CRUDE", "STOCK", "SHARE", "YIELD", "TREND", "MONTH", "PRICES", "VALUE",
    "TOTAL", "SPOTS", "CLOSE", "OPEN", "HIGH", "VWAP", "SHARES", "STOCKS",
})


@dataclass(frozen=True)
class Instrument:
    """One listed instrument a query names."""

    symbol: str                 # the symbol to call the operations with
    instrument: str             # what it is, in plain words
    operations: tuple[str, ...]  # the operations that serve it, best first
    name: str                   # the words of the query that named it
    next_symbol: str | None = None  # the following contract, for a dated future
    position: int = 0           # where the query names it, for the order
    basis: bool = False         # the basis operation's instrument: ranked first

    def entry(self) -> dict[str, str]:
        """The instrument as a search hit lists it."""
        found = {"symbol": self.symbol, "instrument": self.instrument}
        if self.next_symbol:
            found["next"] = self.next_symbol
        return found


def _third_thursday(year: int, month: int) -> date:
    first = date(year, month, 1)
    return first + timedelta(days=(3 - first.weekday()) % 7 + 14)


def _contract(root: str, year: int, month: int) -> str:
    return f"{root}{_MONTH_CODES[month - 1]}{year % 10}.ME"


def _month_after(year: int, month: int, step: int) -> tuple[int, int]:
    index = year * 12 + month - 1 + step
    return index // 12, index % 12 + 1


def front_contracts(root: str, today: date) -> tuple[tuple[int, int], tuple[int, int]]:
    """The (year, month) of the nearest contract of a root still trading on
    ``today``, and of the one after it."""
    if root in _MONTHLY_ROOTS:
        return _month_after(today.year, today.month, 1), _month_after(today.year, today.month, 2)
    year, month = today.year, ((today.month - 1) // 3 + 1) * 3
    if today > _third_thursday(year, month):
        year, month = _month_after(year, month, 3)
    return (year, month), _month_after(year, month, 3)


def _root_instrument(root: str, today: date, name: str, position: int,
                     operations: tuple[str, ...]) -> Instrument:
    (year, month), (next_year, next_month) = front_contracts(root, today)
    what = _ROOTS[root][1]
    return Instrument(
        symbol=_contract(root, year, month),
        instrument=f"{what} ({root}), {_MONTH_NAMES[month - 1]} {year} contract",
        operations=operations,
        name=name,
        next_symbol=_contract(root, next_year, next_month),
        position=position,
    )


def _root_of(spelling: str) -> str | None:
    """The futures root a spelling names, as the symbol writes it."""
    return next((root for root, (spellings, _) in _ROOTS.items() if spelling in spellings), None)


def _basis_root_of(spelling: str) -> str | None:
    """The root the basis operation takes for a spelling, in any letter case.

    It is read only on a question that asks for a basis and is either on the
    Moscow exchange already (its name, a .ME symbol, one of its own codes) or
    names Russia: there "EU" and "SI" name the roots Eu and Si, as they do not
    on the quote operations, and on another exchange (SI, silver on CME) they
    are never read as these roots."""
    return next((root for root in _BASIS_ROOTS if root.upper() == spelling.upper()), None)


def _contract_instrument(match: re.Match[str], operations: tuple[str, ...]) -> Instrument | None:
    """A contract the query writes out (SiH7, CRM7.ME), with its root's case."""
    root = _root_of(match.group(1))
    if root is None:
        return None
    return Instrument(f"{root}{match.group(2)}{match.group(3)}.ME", f"{_ROOTS[root][1]} ({root})",
                      operations, match.group(), position=match.start())


def _pair_symbol(base: str, quote: str) -> str:
    # The offshore yuan is quoted in yuan per US dollar, the way the market
    # quotes it, whichever way the query writes the pair.
    if {base, quote} == {"USD", _OFFSHORE}:
        return f"{_OFFSHORE}=X"
    return f"{quote}=X" if base == "USD" else f"{base}{quote}=X"


def _exchange_context(query: str, words: list[re.Match[str]]) -> bool:
    if _EXCHANGE_WORDS_RE.search(query) or _LISTED_SUFFIX_RE.search(query):
        return True
    if any(word.group().upper() in _PERPETUALS or word.group() in _INDEX_CODES for word in words):
        return True
    trader_case = {word.group() for word in words if word.group() in _TRADER_CASE_ROOTS}
    return bool(trader_case) and (len(trader_case) >= 2 or bool(_ROUBLE_RE.search(query)))


def detect_instruments(query: str, today: date) -> list[Instrument]:
    """The listed instruments the query names, in the order it names them.

    A futures root (Si, Cr, Eu, RI, MX, BR) counts only on the Russian
    exchange: beside the exchange's name, a .ME symbol or a perpetual
    future, or written in trader case beside a second such root or the
    rouble. "SI" alone is the silver future, "BR" Brazil and "MX" Mexico. A dated
    contract is the nearest one still trading on ``today``. A pair written as
    one word (USDCNH), or with the offshore yuan in any spelling, is a spot
    pair, and beside the futures exchange's name, or beside "futures" off
    the Russian exchange, also the =F future of its currency.
    """
    words = list(_WORD_RE.finditer(query))
    on_exchange = _exchange_context(query, words)
    listed_operations = (
        _LISTED_SERIES_OPERATIONS
        if (_SERIES_WORDS & {word.group().lower() for word in words}) or query_period_words(query)
        else _LISTED_OPERATIONS
    )
    found: dict[str, Instrument] = {}

    def add(instrument: Instrument) -> None:
        if instrument.symbol.upper() not in {symbol.upper() for symbol in found}:
            found[instrument.symbol] = instrument

    claimed: set[int] = set()
    for match in _LISTED_SUFFIX_RE.finditer(query):
        claimed.update(range(match.start(), match.end()))
        contract = _CONTRACT_RE.fullmatch(query, match.start(), match.end())
        written = _contract_instrument(contract, listed_operations) if contract else None
        add(written or Instrument(match.group(), "listed instrument", listed_operations,
                                  match.group(), position=match.start()))
    for match in _CONTRACT_RE.finditer(query):
        if match.start() in claimed or not (on_exchange or match.group(1) in _TRADER_CASE_ROOTS):
            continue
        claimed.update(range(match.start(), match.end()))
        if (written := _contract_instrument(match, listed_operations)) is not None:
            add(written)
    for word in words:
        text = word.group()
        if word.start() in claimed:
            continue
        if text.upper() in _PERPETUALS:
            add(Instrument(f"{text.upper()}.ME", _PERPETUALS[text.upper()], listed_operations,
                           text, position=word.start()))
        elif text in _INDEX_CODES:
            add(Instrument(f"{text}.ME", _INDEX_CODES[text], listed_operations,
                           text, position=word.start()))
        elif on_exchange and (root := _root_of(text)) is not None:
            add(_root_instrument(root, today, text, word.start(), listed_operations))
        elif on_exchange and text.upper() == "OFZ":
            add(Instrument(_OFZ_EXAMPLE, "OFZ bond 26238; each issue is SU<issue>RMFS<n>.ME",
                           listed_operations, text, position=word.start()))
    # A basis question that names a root asks for the exchange's basis
    # operation, which takes the bare root as `root` (Si), not a contract. The
    # root is read in any letter case, and from a contract the query writes out
    # (SiH7, SiH7.ME) as well as from the bare word; the contract keeps its own
    # quote instrument beside the basis route.
    if _BASIS_RE.search(query) and (on_exchange or _RUSSIA_RE.search(query)):
        # Each entry is the spelling the root is read from, the words of the
        # query that named it (the whole contract, SiH7, for a written one)
        # and where they stand.
        named = [(word.group(), word.group(), word.start())
                 for word in words if word.start() not in claimed]
        named += [(match.group(1), match.group(), match.start())
                  for match in _CONTRACT_RE.finditer(query)]
        for spelling, text, position in sorted(named, key=lambda item: item[2]):
            root = _basis_root_of(spelling)
            if root is not None:
                add(Instrument(root, f"{_ROOTS[root][1]} basis against spot: pass {root} as root",
                               _BASIS_OPERATIONS, text, position=position, basis=True))
    # A share code only beside the exchange's name: a root or a .ME symbol
    # alone does not make every word in capitals a share.
    if _EXCHANGE_WORDS_RE.search(query):
        for match in _SHARE_RE.finditer(query):
            text = match.group()
            if (match.start() in claimed or text in _NOT_A_SHARE or text in _NON_TICKER_WORDS
                    or text in _PERPETUALS or text in _INDEX_CODES):
                continue
            add(Instrument(f"{text}.ME", "listed share", listed_operations,
                           text, position=match.start()))

    pairs: list[tuple[str, str, int, str]] = []
    for match in _JOINED_PAIR_RE.finditer(query):
        base, quote = match.group().upper()[:3], match.group().upper()[3:]
        if base in _PAIR_CURRENCIES and quote in _PAIR_CURRENCIES and base != quote:
            pairs.append((base, quote, match.start(), match.group()))
    named_exchange = bool(_FUTURES_EXCHANGE_RE.search(query))
    for match in _SPLIT_PAIR_RE.finditer(query.upper()):
        base, quote = match.group(1), match.group(2)
        # Any other pair written so is the forex operations' own; beside the
        # futures exchange's name it is its currency future.
        if ((_OFFSHORE in (base, quote) or named_exchange) and base in _PAIR_CURRENCIES
                and quote in _PAIR_CURRENCIES and base != quote):
            pairs.append((base, quote, match.start(), f"{base}/{quote}"))
    offshore = _OFFSHORE_YUAN_RE.search(query)
    if offshore and not any(_OFFSHORE in (base, quote) for base, quote, _, _ in pairs):
        pairs.append(("USD", _OFFSHORE, offshore.start(), offshore.group()))
    wants_future = named_exchange or (bool(_FUTURES_RE.search(query)) and not on_exchange)
    for base, quote, position, name in sorted(pairs, key=lambda pair: pair[2]):
        future = _DOLLAR_FUTURES.get(quote) if base == "USD" else (
            _DOLLAR_FUTURES.get(base) if quote == "USD" else None)
        if not wants_future or future is None or _SPOT_RE.search(query):
            quoted = "USD/CNH" if {base, quote} == {"USD", _OFFSHORE} else f"{base}/{quote}"
            add(Instrument(_pair_symbol(base, quote), f"{quoted} spot rate", _PAIR_OPERATIONS,
                           name, position=position))
        if wants_future and future is not None:
            currency = quote if base == "USD" else base
            quoted = "USD/CNH" if currency == _OFFSHORE else f"{currency}/USD"
            add(Instrument(future, f"{quoted} futures, front month", _PAIR_OPERATIONS,
                           name, position=position))
    # A basis route leads: the question asked for the basis, so the quote of
    # the same contract comes after it.
    return sorted(found.values(), key=lambda instrument: (
        not instrument.basis, instrument.position))[:MAX_INSTRUMENTS]
