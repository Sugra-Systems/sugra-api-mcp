"""Price bars as compact rows, for a response over the size cap.

A year of daily bars repeats six or seven key names 251 times and writes a
price such as 69.53500366210938, a single-precision number shown with
double-precision digits. ``as_rows`` writes the same bars with the column
names once and a row of values per bar, and ``plain_number`` drops the digits
the source never had. Only the size gate calls this, and only for a response
that does not fit as it came (``size_cut.cut_to_fit``).

What counts as bars: a list whose records are flat objects with the same keys
in the same order, among them a date key and open, high, low and close, each
a number or null. Any other list keeps its records as they are.

What the answer says: the table replaces the list where it stood and carries
its own reading instructions, ``row_format``, then ``columns``, then
``rows``. An adj_close equal to close in every row is left out, and
``row_format`` says so.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Callable
from typing import Any

from .response import _DATE_KEY_CANDIDATES, _each

ROWS_KEY = "rows"
# The significant digits a number keeps when nothing says it had fewer.
MAX_DIGITS = 12
ROW_FORMAT = (
    "Each row is one record, its values in the order of columns. Numbers keep at most "
    f"{MAX_DIGITS} significant digits, fewer where the source stored fewer."
)

_PRICE_KEYS = ("open", "high", "low", "close")
_ADJUSTED_KEY = "adj_close"
# A number already this short is sent as it came: exact ticks such as
# 110.0078125 are single-precision numbers too, and none of their digits is
# noise.
_SHORT_DIGITS = 11
# From here on a double no longer holds every whole number.
_MAX_EXACT_INT = 2**53


def _single(value: float) -> float | None:
    """value in single precision, or None when it is outside its range."""
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return None


def plain_number(value: Any) -> Any:
    """A float without the digits its source never had; anything else as is.

    Precision is counted in significant digits, never in decimals, so an FX
    quote of 0.0062205, a coin at 3.17e-06 and a yield of 5.028 keep theirs.

    - A whole number loses its ".0" alone.
    - A number of _SHORT_DIGITS digits or fewer stays exactly as it came.
    - A number that single precision holds exactly was stored in it: the
      shortest decimal that names that same stored number replaces it, so
      645.5499877929688 is 645.55 and reads back to the very same value.
    - Any other number keeps MAX_DIGITS digits, which removes arithmetic
      noise (1.1654499999999999 is 1.16545) and moves nothing by more than
      five parts in 10**12.
    """
    if type(value) is not float or not math.isfinite(value):
        return value
    if value.is_integer() and abs(value) < _MAX_EXACT_INT:
        return int(value)
    digits = repr(value).lstrip("-").split("e")[0].replace(".", "").strip("0")
    if len(digits) <= _SHORT_DIGITS:
        return value
    if _single(value) == value:
        for count in range(6, 10):
            short = float(f"{value:.{count}g}")
            if _single(short) == value:
                return short
    return float(f"{value:.{MAX_DIGITS}g}")


def _is_price(value: Any) -> bool:
    return value is None or (isinstance(value, (int, float)) and not isinstance(value, bool))


def _is_flat(value: Any) -> bool:
    return value is None or isinstance(value, (str, int, float))


def _bar_columns(records: list[Any], tick: Callable[[], None]) -> list[str] | None:
    """The keys of the bars in records, or None when they are not bars."""
    first = records[0] if records else None
    if not isinstance(first, dict) or not all(key in first for key in _PRICE_KEYS):
        return None
    columns = list(first)
    if _DATE_KEY_CANDIDATES.isdisjoint(columns):
        return None
    for record in _each(records, tick):
        if not isinstance(record, dict) or list(record) != columns:
            return None
        if not all(_is_price(record[key]) for key in _PRICE_KEYS):
            return None
        if not all(_is_flat(value) for value in record.values()):
            return None
    return columns


def as_rows(
    records: list[Any], tick: Callable[[], None]
) -> tuple[dict[str, Any], list[list[Any]]] | None:
    """The table a list of bars becomes, without its rows, and its rows one
    for one with the records; None when the list does not hold bars. The
    clock is read before every record of each pass."""
    columns = _bar_columns(records, tick)
    if columns is None:
        return None
    text = ROW_FORMAT
    if _ADJUSTED_KEY in columns and all(
        record[_ADJUSTED_KEY] == record["close"] for record in _each(records, tick)
    ):
        columns.remove(_ADJUSTED_KEY)
        text += f" {_ADJUSTED_KEY} equals close in every row, so it is left out."
    rows = [[plain_number(record[key]) for key in columns] for record in _each(records, tick)]
    return {"row_format": text, "columns": columns}, rows
