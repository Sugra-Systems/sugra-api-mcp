"""Which parameters of an operation make its answer smaller.

Read from the operation's catalog entry, never from a list kept per route, so
a resync that adds or renames a parameter changes the advice with it. Three
kinds are found:

- counts: the parameters in COUNT_PARAMS by name, and every other optional
  whole-number parameter whose description opens by saying it is a maximum or
  a number of something, such as ``markets_limit`` ("Optional maximum nested
  markets per event ...");
- a window: a start and end pair, or a span such as ``period``;
- filters: optional parameters that filter nothing until they are set and
  whose description says they filter, such as ``sector`` ("Filter by
  sector.").

An operation with none of them gets no advice.
"""

from __future__ import annotations

import re
from typing import Any

# Parameter names a hint may name, read from the operation's catalog entry.
COUNT_PARAMS = ("limit", "page_size", "last_n", "outputsize", "per_page", "max_results")
_WINDOW_PAIRS = (
    ("start_date", "end_date"),
    ("start", "end"),
    ("from", "to"),
    ("from_date", "to_date"),
    ("start_period", "end_period"),
    ("start_year", "end_year"),
    ("period1", "period2"),
)
_WINDOW_SINGLES = ("forecast_days", "days", "range", "period", "recent_years")
_WINDOW_NAMES = frozenset(_WINDOW_SINGLES) | {name for pair in _WINDOW_PAIRS for name in pair}
# The most a hint names of each kind, so the advice stays one short sentence.
MAX_NAMED_COUNTS = 2
MAX_NAMED_FILTERS = 4

# "Maximum year." bounds a date, not how much is returned.
_SAYS_A_COUNT = re.compile(
    r"(?:optional )?(?:max(?:imum)?\b(?! year)|number of\b|top[- ]n\b)", re.IGNORECASE
)
_SAYS_A_SKIP = re.compile(r"\bskip\b", re.IGNORECASE)
_SAYS_A_FILTER = re.compile(r"\bfilter(?:s|ed)?\b", re.IGNORECASE)


def params_of(endpoint: Any) -> dict[str, Any]:
    """The parameters of a catalog entry by name; none without an entry."""
    if endpoint is None:
        return {}
    return {parameter.name: parameter for parameter in endpoint.parameters}


def _types(parameter: Any) -> set[str]:
    """The JSON types a parameter takes, its nullable alternatives included."""
    schema = getattr(parameter, "schema_", None) or {}
    kinds = [schema, *(schema.get("anyOf") or [])]
    return {kind["type"] for kind in kinds if isinstance(kind.get("type"), str)}


def _is_optional_query(parameter: Any) -> bool:
    return getattr(parameter, "location", None) == "query" and not getattr(
        parameter, "required", False
    )


def other_counts(params: dict[str, Any]) -> list[str]:
    """The optional whole-number parameters, outside COUNT_PARAMS, that bound
    how much an answer holds, in the operation's own order."""
    found = []
    for name, parameter in params.items():
        if name in COUNT_PARAMS or name in _WINDOW_NAMES or not _is_optional_query(parameter):
            continue
        text = (getattr(parameter, "description", None) or "").strip()
        if (
            "integer" in _types(parameter)
            and _SAYS_A_COUNT.match(text)
            and not _SAYS_A_SKIP.search(text)
        ):
            found.append(name)
    return found[:MAX_NAMED_COUNTS]


def filters(params: dict[str, Any]) -> list[str]:
    """The optional parameters that filter the answer once they are set, in
    the operation's own order."""
    found = []
    for name, parameter in params.items():
        if name in COUNT_PARAMS or name in _WINDOW_NAMES or not _is_optional_query(parameter):
            continue
        schema = getattr(parameter, "schema_", None) or {}
        if (
            schema.get("default") is None
            and _types(parameter) & {"string", "array", "boolean"}
            and _SAYS_A_FILTER.search(getattr(parameter, "description", None) or "")
        ):
            found.append(name)
    return found[:MAX_NAMED_FILTERS]


def window_lever(params: dict[str, Any]) -> str | None:
    for first, second in _WINDOW_PAIRS:
        if first in params and second in params:
            return f"a narrower params.{first} to params.{second}"
    for name in _WINDOW_SINGLES:
        if name in params:
            return f"a smaller params.{name}"
    return None


def count_lever(params: dict[str, Any]) -> str | None:
    names = other_counts(params)
    if not names:
        return None
    return "a lower " + " or ".join(f"params.{name}" for name in names)


def filter_lever(params: dict[str, Any]) -> str | None:
    names = filters(params)
    if not names:
        return None
    return "a filter in " + " or ".join(f"params.{name}" for name in names)


def smaller_answer_hint(endpoint: Any) -> str:
    """What to pass for a smaller answer, for a refusal; empty when the
    operation has nothing that narrows it."""
    params = params_of(endpoint)
    main = next((name for name in COUNT_PARAMS if name in params), None)
    inner = count_lever(params)
    if main is not None:
        # One record alone can be over the cap, so a lower page size is the
        # second half of the advice where another count bounds the record.
        inner = f"a lower params.{main}" if inner is None else f"{inner} with a lower params.{main}"
    levers = [lever for lever in (inner, window_lever(params), filter_lever(params)) if lever]
    return f" For a smaller answer, pass {', or '.join(levers)}." if levers else ""
