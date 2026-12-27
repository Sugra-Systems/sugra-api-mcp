"""Gateway MCP tools backed by the bundled endpoint catalog."""

from __future__ import annotations

import asyncio
import difflib
import math
import threading
import time
import weakref
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar
from functools import partial
from typing import Annotated, Any

from pydantic import Field

from ..catalog.hints import hints_for
from ..catalog.loader import load_catalog
from ..catalog.place import place_gap
from ..catalog.response import ProjectionTooLargeError, compile_fields, shape_response
from ..catalog.search import known_sources, known_toolsets, query_limit_error, search_catalog
from ..catalog.toolsets import ordered_toolsets
from ..client import _bounded_error, _cut_on_pool, _enforce_size_limit
from ..errors import is_error_payload, projection_too_large_error, server_busy_error
from ..observability import trace_mcp_tool
from ..server import current_caller, get_client, mcp, read_only

# Catalog search is pure CPU work, so it runs on one worker thread
# instead of the event loop that serves every session. Two bounds admit a search
# to that worker: SEARCH_MAX_PENDING searches running or queued in total, and
# SEARCH_MAX_PENDING_PER_CALLER of them for any one caller (server.current_caller:
# one API key, so every session of one account is one caller), so a single
# credential cannot hold the whole queue. A search that finds a bound reached
# waits in line, and each slot given back goes at once to the oldest waiting
# search it admits; a search whose caller is still at its own bound keeps its
# place without holding up other callers. The release submits that search to the
# worker itself, so its slot comes back through the worker even when the waiting
# call or its event loop is gone by then. A search that has waited
# SEARCH_WAIT_SECONDS without a slot answers server_busy. At most
# SEARCH_MAX_WAITING searches wait in total and SEARCH_MAX_WAITING_PER_CALLER for
# one caller, and a search past either answers server_busy at once. A search
# holds one tool-call slot of server.py (MAX_IN_FLIGHT_PER_CALLER 16,
# MAX_IN_FLIGHT_TOOL_CALLS 32) for as long as it is queued, running or waiting,
# so one caller's searches hold at most 8 of its 16 slots and all searches
# together at most 16 of the 32.
#
# The wait has to cover the first search after a quiet spell. In ten days of
# hosted telemetry, a search after an hour or more without one took p50 329 ms,
# p90 4.07 s and at most 10.94 s, against a p90 of at most 175 ms for searches
# under a minute apart; 12 s covers that maximum. Twice one client sent six
# searches at once: the four admitted took 2.2-5.2 s, and the two behind them
# were refused at the former 2 s wait.
SEARCH_MAX_PENDING = 8
SEARCH_MAX_PENDING_PER_CALLER = 4
SEARCH_MAX_WAITING = 8
SEARCH_MAX_WAITING_PER_CALLER = 4
SEARCH_WAIT_SECONDS = 12.0
_search_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="catalog-search")
_search_lock = threading.Lock()
_search_pending = 0
_search_pending_by_caller: dict[str, int] = {}


class _SearchWaiter:
    """A search waiting in line for a slot, woken on its own event loop.

    `state` is "waiting" while it is in the line, "handed" once a release has
    taken a slot for it and submitted `call` to the worker as `future`, and
    "gone" once it has left the line without a slot or stopped waiting after
    one. `state` and `future` are read and written under _search_lock only;
    code outside the lock uses the future it took under the lock. No
    release hands a slot to a search at or past its `deadline` (time.monotonic),
    and `scope` names the bound that kept it out when it joined the line.
    """

    __slots__ = ("call", "caller", "deadline", "future", "loop", "scope", "state", "woken")

    def __init__(
        self, caller: str, call: Callable[[], Any], loop: asyncio.AbstractEventLoop, deadline: float, scope: str
    ) -> None:
        self.caller = caller
        self.call = call
        self.loop = loop
        self.deadline = deadline
        self.scope = scope
        self.woken: asyncio.Future[None] = loop.create_future()
        self.future: Future[Any] | None = None
        self.state = "waiting"


_search_waiters: deque[_SearchWaiter] = deque()
_search_waiting_by_caller: dict[str, int] = {}


def search_pending(caller: str | None = None) -> int:
    """Searches submitted to the worker that have not finished or been dropped.

    Given a caller, only that caller's searches are counted.
    """
    with _search_lock:
        if caller is None:
            return _search_pending
        return _search_pending_by_caller.get(caller, 0)


def search_waiting(caller: str | None = None) -> int:
    """Searches waiting in line for a slot; given a caller, only that caller's."""
    with _search_lock:
        if caller is None:
            return len(_search_waiters)
        return _search_waiting_by_caller.get(caller, 0)


def _full_bound(caller: str) -> str | None:
    """The scope of the bound that keeps caller out, or None. Hold _search_lock."""
    if _search_pending >= SEARCH_MAX_PENDING:
        return "search"
    if _search_pending_by_caller.get(caller, 0) >= SEARCH_MAX_PENDING_PER_CALLER:
        return "caller_search"
    return None


def _take_slot(caller: str) -> None:
    """Count one search in for caller. Hold _search_lock."""
    global _search_pending
    _search_pending += 1
    _search_pending_by_caller[caller] = _search_pending_by_caller.get(caller, 0) + 1


def _drop_slot(caller: str) -> None:
    """Count one search out for caller. Hold _search_lock."""
    global _search_pending
    _search_pending -= 1
    held = _search_pending_by_caller.get(caller, 0) - 1
    if held > 0:
        _search_pending_by_caller[caller] = held
    else:
        _search_pending_by_caller.pop(caller, None)


def _leave_line(waiter: _SearchWaiter) -> None:
    """Take waiter out of the line. Hold _search_lock."""
    _search_waiters.remove(waiter)
    held = _search_waiting_by_caller.get(waiter.caller, 0) - 1
    if held > 0:
        _search_waiting_by_caller[waiter.caller] = held
    else:
        _search_waiting_by_caller.pop(waiter.caller, None)


def _claim_search_slot(caller: str) -> str | None:
    """Claim a slot for caller: None when claimed, else the scope of the bound that is full."""
    with _search_lock:
        full = _full_bound(caller)
        if full is None:
            _take_slot(caller)
        return full


def _hand_off() -> list[tuple[_SearchWaiter, Future[Any]]]:
    """Hand free slots to the oldest waiting searches they admit, submitting each
    one's search to the worker, and return those searches with their futures, to
    be started once the lock is let go. Hold _search_lock.

    The slot is tied to the submitted search from here on, not to the waiting
    call, so it comes back through the worker whatever happens to that call or
    its event loop. A waiting search at or past its deadline, or whose event
    loop has closed, leaves the line here: its wait is over.
    """
    now = time.monotonic()
    granted: list[tuple[_SearchWaiter, Future[Any]]] = []
    for waiter in list(_search_waiters):
        if now >= waiter.deadline or waiter.loop.is_closed():
            _leave_line(waiter)
            waiter.state = "gone"
            continue
        if _full_bound(waiter.caller) is not None:
            continue
        try:
            future = _search_executor.submit(waiter.call)
        except RuntimeError:
            # The worker is shut down (interpreter exit); the waiting searches time out.
            break
        _leave_line(waiter)
        _take_slot(waiter.caller)
        waiter.future = future
        waiter.state = "handed"
        granted.append((waiter, future))
    return granted


def _start_handed(granted: list[tuple[_SearchWaiter, Future[Any]]]) -> None:
    """Tie each handed search's slot to its worker future and wake the search on
    its own event loop. Outside _search_lock: a future already done runs the
    callback, and so the release, at once."""
    for waiter, future in granted:
        future.add_done_callback(lambda _future, caller=waiter.caller: _release_search_slot(caller))
        try:
            waiter.loop.call_soon_threadsafe(_wake, waiter.woken)
        except RuntimeError:
            # Its event loop closed after the hand-off: nobody is left to read the answer.
            future.cancel()


def _release_search_slot(caller: str) -> None:
    """Give caller's slot back and hand it to the oldest waiting search it admits.

    Runs on the search worker thread (the future's done callback) as well as on
    an event loop thread, so the waiting search is woken through its own loop.
    """
    with _search_lock:
        _drop_slot(caller)
        granted = _hand_off()
    _start_handed(granted)


def _wake(woken: asyncio.Future[None]) -> None:
    if not woken.done():
        woken.set_result(None)


def _leave_waiting(waiter: _SearchWaiter) -> None:
    """A waiting search that stops waiting leaves the line, or cancels the search
    a release already submitted for it, as a queued search is cancelled with its
    caller."""
    with _search_lock:
        if waiter.state == "waiting":
            _leave_line(waiter)
        state, future, waiter.state = waiter.state, waiter.future, "gone"
    if state == "handed":
        future.cancel()


def _admit_search(
    caller: str, started: float, call: Callable[[], Any]
) -> _SearchWaiter | dict[str, Any] | None:
    """None when caller's search is admitted, a waiter when it waits in line,
    else the server_busy payload of the full waiting bound.

    The line is served first, so a new search never takes a slot that a search
    already waiting could take, and never counts a place a search whose wait is
    over still held.
    """
    with _search_lock:
        granted = _hand_off()
        admitted: _SearchWaiter | dict[str, Any] | None = None
        full = _full_bound(caller)
        if full is None:
            _take_slot(caller)
        elif len(_search_waiters) >= SEARCH_MAX_WAITING:
            admitted = server_busy_error("search", SEARCH_MAX_WAITING)
        elif _search_waiting_by_caller.get(caller, 0) >= SEARCH_MAX_WAITING_PER_CALLER:
            admitted = server_busy_error("caller_search", SEARCH_MAX_WAITING_PER_CALLER)
        else:
            admitted = _SearchWaiter(caller, call, asyncio.get_running_loop(), started + SEARCH_WAIT_SECONDS, full)
            _search_waiters.append(admitted)
            _search_waiting_by_caller[caller] = _search_waiting_by_caller.get(caller, 0) + 1
    _start_handed(granted)
    return admitted


async def _wait_for_slot(waiter: _SearchWaiter, started: float) -> Future[Any] | dict[str, Any]:
    """Wait until a release hands waiter a slot: the future of the search that
    release submitted, else the server_busy payload once the deadline has passed
    without one."""
    try:
        await asyncio.wait((waiter.woken,), timeout=max(0.0, waiter.deadline - time.monotonic()))
    except BaseException:
        _leave_waiting(waiter)
        raise
    with _search_lock:
        if waiter.state == "handed":
            return waiter.future
        if waiter.state == "waiting":
            _leave_line(waiter)
            waiter.state = "gone"
        full = _full_bound(waiter.caller) or waiter.scope
    limit = SEARCH_MAX_PENDING if full == "search" else SEARCH_MAX_PENDING_PER_CALLER
    return server_busy_error(full, limit, elapsed_ms=int((time.monotonic() - started) * 1000))


async def _search_off_loop(catalog: Any, query: str, **kwargs: Any) -> list[dict[str, Any]] | dict[str, Any]:
    """Run search_catalog on the search worker, or return the server_busy payload.

    The future's done callback releases the slot. A search the worker has already
    started runs to completion and holds its slot until then, even when its
    caller was cancelled meanwhile. A search still queued when its caller is
    cancelled is cancelled with it: it never runs, and its slot is freed at once.
    A search cancelled while it waits in line leaves the line; one cancelled after
    a release handed it a slot is cancelled like a queued search, since that
    release has already submitted it.
    """
    caller = current_caller()
    started = time.monotonic()
    call = partial(search_catalog, catalog, query, **kwargs)
    admitted = _admit_search(caller, started, call)
    if isinstance(admitted, dict):
        return admitted
    if admitted is not None:
        handed = await _wait_for_slot(admitted, started)
        if isinstance(handed, dict):
            return handed
        return await asyncio.wrap_future(handed)
    try:
        future = _search_executor.submit(call)
    except BaseException:
        _release_search_slot(caller)
        raise
    future.add_done_callback(lambda _future: _release_search_slot(caller))
    return await asyncio.wrap_future(future)


# Response shaping (fields, limit and include_raw, then the size gate) is CPU
# work that grows with the response, so it runs on its own pool of
# SHAPING_WORKERS threads, never on the event loop and never on the default
# executor. Admission mirrors the search queue above:
# SHAPING_MAX_PENDING jobs running or queued in total and
# SHAPING_MAX_PENDING_PER_CALLER for one caller. A job that finds a bound
# reached waits in line, each slot given back goes at once to the oldest
# waiting job it admits, and the slot is released by the pool's own done
# callback. A job that has waited SHAPING_WAIT_SECONDS without a slot answers
# server_busy with scope "shaping" or "caller_shaping". The line has no bound
# of its own: every waiting job holds one tool-call slot of server.py, whose
# in-flight caps (MAX_IN_FLIGHT_TOOL_CALLS 32, MAX_IN_FLIGHT_PER_CALLER 16)
# bound it. A job refused here has already made its API request; only the
# response is dropped.
SHAPING_WORKERS = 2
SHAPING_MAX_PENDING = 8
SHAPING_MAX_PENDING_PER_CALLER = 4
SHAPING_WAIT_SECONDS = 2.0
_shaping_executor = ThreadPoolExecutor(max_workers=SHAPING_WORKERS, thread_name_prefix="response-shaping")
_shaping_lock = threading.Lock()
_shaping_pending = 0
_shaping_pending_by_caller: dict[str, int] = {}


class _ShapingWaiter(_SearchWaiter):
    """A shaping job waiting in line for a slot: the same states as a waiting
    search, with `state` and `future` read and written under _shaping_lock only."""

    __slots__ = ()


_shaping_waiters: deque[_ShapingWaiter] = deque()
_shaping_waiting_by_caller: dict[str, int] = {}


def shaping_pending(caller: str | None = None) -> int:
    """Shaping jobs submitted to the pool that have not finished or been dropped.

    Given a caller, only that caller's jobs are counted.
    """
    with _shaping_lock:
        if caller is None:
            return _shaping_pending
        return _shaping_pending_by_caller.get(caller, 0)


def shaping_waiting(caller: str | None = None) -> int:
    """Shaping jobs waiting in line for a slot; given a caller, only that caller's."""
    with _shaping_lock:
        if caller is None:
            return len(_shaping_waiters)
        return _shaping_waiting_by_caller.get(caller, 0)


def _shaping_full_bound(caller: str) -> str | None:
    """The scope of the shaping bound that keeps caller out, or None. Hold _shaping_lock."""
    if _shaping_pending >= SHAPING_MAX_PENDING:
        return "shaping"
    if _shaping_pending_by_caller.get(caller, 0) >= SHAPING_MAX_PENDING_PER_CALLER:
        return "caller_shaping"
    return None


def _take_shaping_slot(caller: str) -> None:
    """Count one shaping job in for caller. Hold _shaping_lock."""
    global _shaping_pending
    _shaping_pending += 1
    _shaping_pending_by_caller[caller] = _shaping_pending_by_caller.get(caller, 0) + 1


def _drop_shaping_slot(caller: str) -> None:
    """Count one shaping job out for caller. Hold _shaping_lock."""
    global _shaping_pending
    _shaping_pending -= 1
    held = _shaping_pending_by_caller.get(caller, 0) - 1
    if held > 0:
        _shaping_pending_by_caller[caller] = held
    else:
        _shaping_pending_by_caller.pop(caller, None)


def _leave_shaping_line(waiter: _ShapingWaiter) -> None:
    """Take waiter out of the shaping line. Hold _shaping_lock."""
    _shaping_waiters.remove(waiter)
    held = _shaping_waiting_by_caller.get(waiter.caller, 0) - 1
    if held > 0:
        _shaping_waiting_by_caller[waiter.caller] = held
    else:
        _shaping_waiting_by_caller.pop(waiter.caller, None)


def _claim_shaping_slot(caller: str) -> str | None:
    """Claim a shaping slot for caller: None when claimed, else the scope of the bound that is full."""
    with _shaping_lock:
        full = _shaping_full_bound(caller)
        if full is None:
            _take_shaping_slot(caller)
        return full


def _hand_off_shaping() -> list[tuple[_ShapingWaiter, Future[Any]]]:
    """Hand free shaping slots to the oldest waiting jobs they admit, as _hand_off
    does for searches, and return those jobs with their futures, to be started
    once the lock is let go. Hold _shaping_lock."""
    now = time.monotonic()
    granted: list[tuple[_ShapingWaiter, Future[Any]]] = []
    for waiter in list(_shaping_waiters):
        if now >= waiter.deadline or waiter.loop.is_closed():
            _leave_shaping_line(waiter)
            waiter.state = "gone"
            continue
        if _shaping_full_bound(waiter.caller) is not None:
            continue
        try:
            future = _shaping_executor.submit(waiter.call)
        except RuntimeError:
            # The pool is shut down (interpreter exit); the waiting jobs time out.
            break
        _leave_shaping_line(waiter)
        _take_shaping_slot(waiter.caller)
        waiter.future = future
        waiter.state = "handed"
        granted.append((waiter, future))
    return granted


def _start_handed_shaping(granted: list[tuple[_ShapingWaiter, Future[Any]]]) -> None:
    """Tie each handed job's slot to its pool future and wake the job on its own
    event loop. Outside _shaping_lock: a future already done runs the callback,
    and so the release, at once."""
    for waiter, future in granted:
        future.add_done_callback(lambda _future, caller=waiter.caller: _release_shaping_slot(caller))
        try:
            waiter.loop.call_soon_threadsafe(_wake, waiter.woken)
        except RuntimeError:
            # Its event loop closed after the hand-off: nobody is left to read the answer.
            future.cancel()


def _release_shaping_slot(caller: str) -> None:
    """Give caller's shaping slot back and hand it to the oldest waiting job it admits.

    Runs on a shaping worker (the future's done callback) as well as on an
    event loop thread, so the waiting job is woken through its own loop.
    """
    with _shaping_lock:
        _drop_shaping_slot(caller)
        granted = _hand_off_shaping()
    _start_handed_shaping(granted)


def _leave_shaping_wait(waiter: _ShapingWaiter) -> None:
    """A waiting shaping job that stops waiting leaves the line, or cancels the
    job a release already submitted for it, as a queued job is cancelled with
    its caller."""
    with _shaping_lock:
        if waiter.state == "waiting":
            _leave_shaping_line(waiter)
        state, future, waiter.state = waiter.state, waiter.future, "gone"
    if state == "handed":
        future.cancel()


def _admit_shaping(caller: str, started: float, call: Callable[[], Any]) -> _ShapingWaiter | None:
    """None when caller's shaping job is admitted, else a waiter in line.

    The line is served first, so a new job never takes a slot that a job
    already waiting could take.
    """
    with _shaping_lock:
        granted = _hand_off_shaping()
        admitted: _ShapingWaiter | None = None
        full = _shaping_full_bound(caller)
        if full is None:
            _take_shaping_slot(caller)
        else:
            admitted = _ShapingWaiter(caller, call, asyncio.get_running_loop(), started + SHAPING_WAIT_SECONDS, full)
            _shaping_waiters.append(admitted)
            _shaping_waiting_by_caller[caller] = _shaping_waiting_by_caller.get(caller, 0) + 1
    _start_handed_shaping(granted)
    return admitted


async def _wait_for_shaping_slot(waiter: _ShapingWaiter, started: float) -> Future[Any] | dict[str, Any]:
    """Wait until a release hands waiter a shaping slot: the future of the job
    that release submitted, else the server_busy payload once the deadline has
    passed without one."""
    try:
        await asyncio.wait((waiter.woken,), timeout=max(0.0, waiter.deadline - time.monotonic()))
    except BaseException:
        _leave_shaping_wait(waiter)
        raise
    with _shaping_lock:
        if waiter.state == "handed":
            return waiter.future
        if waiter.state == "waiting":
            _leave_shaping_line(waiter)
            waiter.state = "gone"
        full = _shaping_full_bound(waiter.caller) or waiter.scope
    limit = SHAPING_MAX_PENDING if full == "shaping" else SHAPING_MAX_PENDING_PER_CALLER
    return server_busy_error(full, limit, elapsed_ms=int((time.monotonic() - started) * 1000))


async def _shape_off_loop(call: Callable[[], Any]) -> Any:
    """Run call on the shaping pool, or return the server_busy payload.

    The future's done callback releases the slot. A job the pool has already
    started runs to completion and holds its slot until then, even when its
    caller was cancelled meanwhile. A job still queued when its caller is
    cancelled is cancelled with it: it never runs, and its slot is freed at
    once. A job cancelled while it waits in line leaves the line; one cancelled
    after a release handed it a slot is cancelled like a queued job, since
    that release has already submitted it.
    """
    caller = current_caller()
    started = time.monotonic()
    admitted = _admit_shaping(caller, started, call)
    if admitted is not None:
        handed = await _wait_for_shaping_slot(admitted, started)
        if isinstance(handed, dict):
            return handed
        return await asyncio.wrap_future(handed)
    try:
        future = _shaping_executor.submit(call)
    except BaseException:
        _release_shaping_slot(caller)
        raise
    future.add_done_callback(lambda _future: _release_shaping_slot(caller))
    return await asyncio.wrap_future(future)


def _shape_and_gate(
    payload: Any, path: str, limit: int | None, fields: list[str] | None, include_raw: bool,
    *, endpoint: Any = None, selection: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The job the shaping pool runs: shape the response, then apply the size gate."""
    shaped = shape_response(payload, limit=limit, fields=fields, include_raw=include_raw)
    if selection is not None and isinstance(shaped, dict):
        # fetch_data's selection is part of the answer, so the gate measures it.
        shaped = _with_fetch_meta(shaped, selection)
    # The unshaped payload lets the gate read the records' order as the
    # API sent them, so it keeps the same end meta.shaped reports; the
    # endpoint lets its hints name the operation's own parameters.
    return _enforce_size_limit(shaped, path, unshaped=payload, endpoint=endpoint)


# The parameters the calling tool takes, when it takes fewer than the
# operation (a typed tool can leave some out); None for call_endpoint. A
# ContextVar like _FETCH_SELECTION, so call_operation keeps call_endpoint's
# parameter list.
ACCEPTED_PARAMS: ContextVar[frozenset[str] | None] = ContextVar("accepted_params", default=None)


def _accepted_only(endpoint: Any) -> Any:
    """The catalog entry with only the parameters the calling tool takes, so
    a hint names none that tool would refuse."""
    accepted = ACCEPTED_PARAMS.get()
    if accepted is None:
        return endpoint
    kept = [parameter for parameter in endpoint.parameters if parameter.name in accepted]
    return endpoint.model_copy(update={"parameters": kept})


def _resolve_path(path: str, params: dict[str, Any]) -> str:
    resolved = path
    for name, value in params.items():
        resolved = resolved.replace(f"{{{name}}}", str(value))
    return resolved


def _group_violation(endpoint, params: dict[str, Any]) -> str | None:
    """Group-contract verdict BEFORE any HTTP call.

    Returns "uncovered" when NO declared group is fully covered, and
    "multiple" when the endpoint declares its groups mutually exclusive
    and the params complete MORE than one - both would be upstream 4xxs,
    so the gateway refuses with the groups spelled out. None = dispatch.
    """
    groups = getattr(endpoint, "required_groups", ()) or ()
    if not groups:
        return None
    covered = sum(1 for group in groups if all(name in params for name in group))
    if covered == 0:
        return "uncovered"
    if getattr(endpoint, "groups_mutually_exclusive", False):
        # Exclusivity judges ACTIVE groups (any member supplied), not just
        # complete ones: a complete group mixed with a stray member of a
        # competing group is still a mixed-mode request the upstream will
        # reject.
        active = sum(1 for group in groups if any(name in params for name in group))
        if active > 1:
            return "multiple"
    return None


# How many keys one params map may hold. The widest operation in the catalog
# declares 14 parameters, and an open-query operation also takes a table's own
# dimension codes, so the bound leaves room for both.
MAX_PARAMS = 64


def _params_limit_error(
    params: dict[str, Any] | None, operation_id: str | None = None
) -> dict[str, Any] | None:
    """The structured too_many_parameters error for a params map with more
    than MAX_PARAMS keys, else None.

    Counted with one len() call, before any key is read, so every per-key
    step after it (the unknown-key check, did_you_mean, fetch_data's
    reselection) handles at most MAX_PARAMS keys. No key is echoed back.
    """
    count = len(params) if params else 0
    if count <= MAX_PARAMS:
        return None
    payload: dict[str, Any] = {
        "error": "too_many_parameters",
        "limit": MAX_PARAMS,
        "actual": count,
    }
    if operation_id is not None:
        payload["operation_id"] = operation_id
        where = "describe_endpoint(operation_id) lists every parameter this operation takes."
    else:
        where = (
            "search_endpoints finds an operation and "
            "describe_endpoint lists the parameters it takes."
        )
    payload["elapsed_ms"] = 0
    payload["hint"] = (
        f"Send at most {MAX_PARAMS} keys in params, keys with a null value included; " + where
    )
    return payload


def _unknown_params_error(
    operation_id: str, endpoint, params: dict[str, Any]
) -> dict[str, Any] | None:
    """Refuse keys the operation does not declare, BEFORE any HTTP call.

    The API drops an undeclared query parameter silently, so a misnamed
    filter (country for countries) returned the endpoint's default data
    with no sign that the filter was never applied. An open-query operation
    (endpoint.open_query, from the spec's x-sugra-open-query marker) reads
    filters from the raw query string beyond the parameters it declares, so
    an undeclared key is a real filter there and not a typo: the StatBank DK
    data endpoint takes the table's own dimension codes (OMRÅDE, KØN, Tid,
    ...) this way. Only a GET operation is opened by the marker: the reader
    is a query-string reader, and a marked POST still refuses an undeclared
    key. The refusal echoes the caller's keys, so it is held by
    _bounded_error.
    """
    if endpoint.open_query and endpoint.method == "GET":
        return None
    accepted = [parameter.name for parameter in endpoint.parameters]
    unknown = [key for key in params if key not in accepted]
    if not unknown:
        return None
    payload: dict[str, Any] = {
        "error": "unknown_parameters",
        "operation_id": operation_id,
        "unknown": unknown,
        "accepted": accepted,
    }
    did_you_mean: dict[str, str] = {}
    for key in unknown:
        match = _closest_declared(key, accepted)
        if match:
            did_you_mean[key] = match
    if did_you_mean:
        payload["did_you_mean"] = did_you_mean
    payload["hint"] = (
        "The API ignores parameters it does not declare, so this call would "
        "have returned unfiltered data. Rename or drop the unknown keys; "
        "describe_endpoint(operation_id) lists every parameter."
    )
    return _bounded_error(payload)


def _closest_declared(key: str, accepted: list[str]) -> str | None:
    """The declared name a key misspells (did_you_mean), or None."""
    by_lower = {name.lower(): name for name in accepted}
    return by_lower.get(key.lower()) or next(
        iter(difflib.get_close_matches(key, accepted, n=1, cutoff=0.6)), None)


# fetch_data selection. The search window is wider than the candidate list the
# payloads carry: "Bitcoin price history" with coin_id and days finds the
# operation that declares both at rank 7, below the derivatives mark price and
# the on-chain metrics that name bitcoin in their asset parameter.
_SELECTION_WINDOW = 8
_CANDIDATE_LIST = 3
# A key at most this many operations declare is evidence of which operation
# the caller means. A common one (limit, symbol, start_date) is not: hundreds
# declare those. Five broke when FRED's vintages made series_id six.
_RARE_KEY_MAX_OPERATIONS = 8
# Another hit runs only when it scores at least this share of the top match.
_RESELECT_SCORE_FLOOR = 0.5
_MAX_ALTERNATIVES = 3

_key_counts: tuple[weakref.ref[Any], dict[str, int]] | None = None


def _operations_per_key(catalog: Any) -> dict[str, int]:
    """How many operations declare each parameter name, cached per catalog.

    The cache holds the catalog by weak reference, so it never keeps a
    replaced catalog alive; a catalog that cannot be weakly referenced is
    counted on every call.
    """
    global _key_counts
    cached = _key_counts
    if cached is not None and cached[0]() is catalog:
        return cached[1]
    counts: dict[str, int] = {}
    for endpoint in getattr(catalog, "endpoints", None) or ():
        for name in {parameter.name for parameter in endpoint.parameters}:
            counts[name] = counts.get(name, 0) + 1
    try:
        _key_counts = (weakref.ref(catalog), counts)
    except TypeError:
        _key_counts = None
    return counts


def _selectable(catalog: Any, operation_id: str, keys: Any) -> Any | None:
    """The endpoint fetch_data may run instead of its top match, or None.

    Only a GET operation that declares every sent key, and never an
    open-query one, whose undeclared keys would pass as filters. The one place
    that decides it, for the reselection and the refusal's alternatives alike.
    """
    try:
        endpoint = catalog.get(operation_id)
    except KeyError:
        return None
    if endpoint.open_query or endpoint.method != "GET":
        return None
    declared = {parameter.name for parameter in endpoint.parameters}
    if not set(keys) <= declared:
        return None
    return endpoint


def _hit_score(hit: Any) -> float | None:
    """A hit's finite numeric score, or None: NaN and infinity never compare.

    An integer too large for a float counts as infinite.
    """
    score = hit.get("score") if isinstance(hit, dict) else None
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    try:
        if not math.isfinite(score):
            return None
    except OverflowError:
        return None
    return score


def _hit_operation_id(hit: Any) -> str | None:
    """A hit's operation_id when it is a string, else None (the hit is skipped)."""
    operation_id = hit.get("operation_id") if isinstance(hit, dict) else None
    return operation_id if isinstance(operation_id, str) else None


def _reselect(
    catalog: Any,
    results: list[dict[str, Any]],
    top: Any,
    params: dict[str, Any],
    body: Any,
) -> tuple[str, Any] | None:
    """Another search hit to run when the params belong to it, or None.

    Only when a sent key is foreign to the top match (undeclared there and not
    a misspelling of one of its names) and rare, and a GET hit within the
    window declares every sent key and scores at least half the top. The
    first such hit in rank order wins; a mismatch on common keys only stays
    with the top match and its unknown_parameters refusal.
    """
    if not params or body is not None or top.method != "GET":
        return None
    top_id = _hit_operation_id(results[0])
    if top_id is None or top.open_query:
        return None
    accepted = [parameter.name for parameter in top.parameters]
    foreign = [
        key for key in params
        if key not in accepted and _closest_declared(key, accepted) is None
    ]
    if not foreign:
        return None
    counts = _operations_per_key(catalog)
    if not any(counts.get(key, 0) <= _RARE_KEY_MAX_OPERATIONS for key in foreign):
        return None
    top_score = _hit_score(results[0])
    if top_score is None or top_score <= 0:
        return None
    for hit in results[1:_SELECTION_WINDOW]:
        operation_id = _hit_operation_id(hit)
        score = _hit_score(hit)
        if operation_id is None or score is None or score < _RESELECT_SCORE_FLOOR * top_score:
            continue
        endpoint = _selectable(catalog, operation_id, params)
        if endpoint is not None:
            return operation_id, endpoint
    return None


def _alternatives(
    catalog: Any,
    results: list[dict[str, Any]],
    refused: str,
    params: dict[str, Any],
    unknown: Any,
) -> list[str]:
    """Up to three other GET hits in the window, never open-query ones, that
    declare every sent key, the refused ones included; [] when no params were
    sent or no key was refused."""
    refused_keys = {key for key in unknown if isinstance(key, str)} if isinstance(
        unknown, list) else set()
    if not params or not refused_keys:
        return []
    keys = set(params) | refused_keys
    found: list[str] = []
    for hit in results[:_SELECTION_WINDOW]:
        operation_id = _hit_operation_id(hit)
        if operation_id is None or operation_id == refused:
            continue
        if _selectable(catalog, operation_id, keys) is not None:
            found.append(operation_id)
        if len(found) == _MAX_ALTERNATIVES:
            break
    return found


# The selection fetch_data made, for the call_endpoint it delegates to: that call
# writes it into meta.fetch_data before the size gate, so the cap counts it and a
# cut keeps it. A context variable rather than a parameter, because the delegate
# is the published tool and its schema must not grow; fetch_data resets it when
# the call returns, so a call_endpoint a client sends never reads one.
_FETCH_SELECTION: ContextVar[dict[str, Any] | None] = ContextVar("fetch_selection", default=None)


def _with_fetch_meta(result: dict[str, Any], selection: dict[str, Any]) -> dict[str, Any]:
    """The result with meta.fetch_data set, on copies; a non-dict meta is left as is."""
    meta = result.get("meta")
    if meta is None:
        meta = {}
    if not isinstance(meta, dict):
        return result
    return {**result, "meta": {**meta, "fetch_data": selection}}


def _missing_required(
    endpoint, params: dict[str, Any], body: dict[str, Any] | list[dict[str, Any]] | None
) -> list[str]:
    missing = [
        parameter.name
        for parameter in endpoint.parameters
        if parameter.required and parameter.name not in params
    ]
    if endpoint.request_body_required and body is None:
        missing.append("body")
    return missing


@mcp.tool(annotations=read_only("Search endpoints"))
@trace_mcp_tool("search_endpoints")
async def search_endpoints(
    query: Annotated[
        str,
        Field(
            description=(
                "Natural-language search over the bundled catalog. Name the "
                "instrument, series, place, or task (examples: 'US CPI', "
                "'AAPL quote', 'North Sea AIS'). Returns ranked operation_id "
                "hits with required_parameters. Then call describe_endpoint "
                "on a hit before call_endpoint."
            ),
        ),
    ],
    toolset: Annotated[
        str | None,
        Field(
            description=(
                "Optional catalog group filter (markets, macro, news, "
                "network, ...). Call list_toolsets for the live names. An "
                "unknown value returns error unknown_toolset with known_toolsets "
                "rather than an empty hit list."
            ),
        ),
    ] = None,
    source: Annotated[
        str | None,
        Field(
            description=(
                "Optional source-family filter as listed by list_sources "
                "(macro, markets, ...). An unknown value returns error "
                "unknown_source with known_sources."
            ),
        ),
    ] = None,
    limit: Annotated[
        int,
        Field(
            description=(
                "Maximum ranked hits to return. Default 10. Does not call "
                "the Sugra API; this only bounds the catalog search list."
            ),
        ),
    ] = 10,
) -> dict[str, Any]:
    """Search the bundled Sugra endpoint catalog by natural-language query.

    Use this to pick an operation_id. It does not fetch data. Typical loop:
    1. search_endpoints(query) -> ranked hits with required_parameters
    2. describe_endpoint(operation_id) -> params, request_body_schema, agent_hints
    3. call_endpoint(operation_id, params=..., body=...) or fetch_data(query, params=...)

    Filter with toolset or source only after list_toolsets / list_sources;
    a misspelled filter is an error, not a silent empty result.

    Examples:
    - search_endpoints("US CPI inflation")
    - search_endpoints("AAPL price", toolset="markets")
    - search_endpoints("container ship AIS", toolset="network")
    """
    refusal = query_limit_error(query)
    if refusal is not None:
        return refusal
    catalog = load_catalog()
    # An unknown filter value used to fall through the per-endpoint comparison and
    # return an empty result list - indistinguishable from "this catalog genuinely
    # has nothing for your query". A misspelling, or a client written against a
    # different catalog vintage (the toolset taxonomy is versioned WITH the
    # bundle), therefore surfaced as a silent zero instead of a diagnosable error.
    # Validate against the accept-set derived from the catalog and say what is
    # valid, so the caller can correct the filter in one step.
    # Activate validation on exactly the predicate the search filter uses
    # (truthiness, not `is not None`): an empty string has always meant "no
    # filter" - clients serialize unset optional strings that way - so validating
    # it would turn a working call into a bogus unknown_* error.
    if toolset:
        valid_toolsets = known_toolsets(catalog)
        if toolset not in valid_toolsets:
            return {
                "error": "unknown_toolset",
                "requested": toolset,
                "known_toolsets": sorted(valid_toolsets),
                "catalog_source": catalog.source,
            }
    if source:
        valid_sources = known_sources(catalog)
        if source not in valid_sources:
            return {
                "error": "unknown_source",
                "requested": source,
                "known_sources": sorted(valid_sources),
                "catalog_source": catalog.source,
            }
    results = await _search_off_loop(catalog, query, toolset=toolset, source=source, limit=limit)
    if isinstance(results, dict):
        return results
    return {"results": results, "total_matched": len(results), "catalog_source": catalog.source}


@mcp.tool(annotations=read_only("Describe endpoint"))
@trace_mcp_tool("describe_endpoint")
async def describe_endpoint(
    operation_id: Annotated[
        str,
        Field(
            description=(
                "Catalog operation_id from search_endpoints (or from "
                "list_toolsets drill-down). Unknown ids return error "
                "unknown_operation_id."
            ),
        ),
    ],
) -> dict[str, Any]:
    """Describe one Sugra API endpoint by operation_id.

    Includes agent_hints (duration_class fast/slow/heavy, max_concurrency,
    bulk billing) so you can budget timeouts and parallelism before calling.
    POST endpoints with a JSON body also carry request_body_schema (the
    resolved JSON schema) - construct the `body` argument from it instead
    of guessing key names. Call this after search_endpoints and before
    call_endpoint when you need the exact parameter names and examples.
    """
    catalog = load_catalog()
    try:
        endpoint = catalog.get(operation_id)
    except KeyError:
        return _bounded_error({"error": "unknown_operation_id", "operation_id": operation_id})
    described = endpoint.to_dict()
    described["agent_hints"] = hints_for(endpoint)
    return described


@mcp.tool(annotations=read_only("Call endpoint"))
@trace_mcp_tool("call_endpoint")
async def call_endpoint(
    operation_id: Annotated[
        str,
        Field(
            description=(
                "Catalog operation_id to call, from search_endpoints (or from "
                "list_toolsets drill-down). Call describe_endpoint on it first "
                "for the parameter names. Unknown ids return error "
                "unknown_operation_id before any request is made."
            ),
        ),
    ],
    params: Annotated[
        dict[str, Any] | None,
        Field(
            description=(
                "Query and path parameters for this operation_id. Keys and types are "
                "operation-specific - call describe_endpoint(operation_id) first to get the "
                "exact parameter names, types, and examples. Omit if the operation takes none. "
                "A key the operation does not declare returns error unknown_parameters "
                "with the accepted names and did_you_mean, before any request is made."
            ),
        ),
    ] = None,
    body: Annotated[
        dict[str, Any] | list[dict[str, Any]] | None,
        Field(
            description=(
                "JSON request body for a POST operation, matching the request_body_schema "
                "returned by describe_endpoint(operation_id): a JSON object for most "
                "operations, or a JSON array when that schema's top-level type is array. "
                "Omit for GET operations."
            ),
        ),
    ] = None,
    limit: Annotated[
        int | None,
        Field(
            description=(
                "Bounds ONLY the records list: the data list, a bare top-level "
                "array, or the list inside an object data when exactly one of "
                "these keys holds a list: data, entries, events, history, items, "
                "observations, points, records, results, rows, series, timeseries "
                "(for example data.items). When data has no such single list but "
                "every one of its values is an object holding exactly one list "
                "named observations, limit bounds each data.<key>.observations "
                "list on its own (records_path data.*.observations); fields there "
                "still names keys of data. Otherwise, no such list, or several, "
                "means the limit does not apply. Keys beside the list such as "
                "total and count are not rewritten, and lists nested inside "
                "records are never truncated. limit keeps the newest N records "
                "when every record carries one date or period key in one format "
                "and the list runs one way by it, else the first N, and "
                "meta.shaped reports limit_applied, records_path and, for a "
                "bounded records list, order (asc, desc or unknown) and kept_end "
                "(newest or first), as maps by name for sibling sub-series."
            ),
        ),
    ] = None,
    fields: Annotated[
        list[str] | None,
        Field(
            description=(
                "Optional projection of keys to keep on each record of the "
                "records list: the data list, a bare top-level array, or the "
                "list inside an object data when exactly one of these keys "
                "holds a list: data, entries, events, history, items, "
                "observations, points, records, results, rows, series, "
                "timeseries (for example data.items). Keys beside that list "
                "such as total and count stay. If a field names a key of data "
                "itself, or of a payload without data, that object is "
                "projected instead; an object data without such a list is "
                "otherwise kept whole. Dotted paths (geo.city) walk nested "
                "objects. If no field matches, nothing is removed. meta.shaped "
                "reports fields_applied, fields_unmatched and records_path. "
                "Omit to keep every key."
            ),
        ),
    ] = None,
    include_raw: Annotated[
        bool,
        Field(
            description=(
                "If true, attach the original unshaped payload under raw "
                "when it fits the size cap; otherwise meta.raw_omitted "
                "explains why. Default false."
            ),
        ),
    ] = False,
) -> dict[str, Any]:
    """Call a Sugra API endpoint by operation_id from the bundled catalog.

    Plan calls with describe_endpoint's agent_hints: duration_class "fast"
    usually responds in under ~2s, "slow" usually 1-5s and occasionally 15s+
    on a cold upstream, "heavy" can exceed the gateway timeout - keep parallel
    calls within max_concurrency and prefer small batches. Bulk endpoints bill
    1 request credit per body item. Failures return structured errors {error,
    reason, status_code, elapsed_ms, retry_hint}; after "upstream_timeout" a
    single retry often succeeds because the aborted attempt warms upstream
    caches.
    """
    return await call_operation(
        operation_id,
        params=params,
        body=body,
        limit=limit,
        fields=fields,
        include_raw=include_raw,
    )


# The quote operations of a listed symbol refuse a currency pair (=X) or a
# currency future (=F) with a 400 that names no route to them, while the
# chart serves their bars and the batch quotes their current quote: an agent
# that met that 400 concluded the pair had no data.
_LISTED_QUOTE_OPERATIONS = frozenset({"quotes_symbol_price", "quotes_symbol_historical"})
_PAIR_SYMBOL_HINT = (
    "A currency pair (=X) or a currency future (=F) is served by "
    "market_chart_symbol (price bars) and market_batch_quotes (current quote), "
    "not by this operation: call one of those with the same symbol."
)


def _pair_symbol_hint(
    operation_id: str, params: dict[str, Any], payload: dict[str, Any]
) -> dict[str, Any]:
    """The error payload, with the route to a pair's or a currency future's
    data when a quote operation refused that symbol."""
    symbol = params.get("symbol")
    if (operation_id in _LISTED_QUOTE_OPERATIONS and payload.get("status_code") == 400
            and isinstance(symbol, str) and symbol.upper().endswith(("=X", "=F"))
            and "retry_hint" not in payload):
        return {**payload, "retry_hint": _PAIR_SYMBOL_HINT}
    return payload


async def call_operation(
    operation_id: str,
    params: dict[str, Any] | None = None,
    body: dict[str, Any] | list[dict[str, Any]] | None = None,
    limit: int | None = None,
    fields: list[str] | None = None,
    include_raw: bool = False,
) -> dict[str, Any]:
    """call_endpoint without its span, for a caller whose own span counts the call."""
    # The whole body sits in one safety net: a raised exception surfaces to
    # MCP clients as "Error executing tool call_endpoint: <message>" where
    # the message can be EMPTY (field-test defect D2). Returning a structured
    # dict keeps the error contract intact for any unexpected failure class,
    # including catalog-load and parameter-resolution failures.
    start = time.perf_counter()
    try:
        catalog = load_catalog()
        try:
            endpoint = catalog.get(operation_id)
        except KeyError:
            return _bounded_error({"error": "unknown_operation_id", "operation_id": operation_id})

        # The count, length and depth of fields need no response: a request
        # past one of them is refused here, before any request is made.
        compile_fields(fields)
        too_many = _params_limit_error(params, operation_id)
        if too_many:
            return too_many
        clean_params = {key: value for key, value in (params or {}).items() if value is not None}
        # Checked before the required ones: a misnamed key is usually the
        # missing parameter itself, and did_you_mean names it.
        unknown = _unknown_params_error(operation_id, endpoint, clean_params)
        if unknown:
            return unknown
        missing = _missing_required(endpoint, clean_params, body)
        if missing:
            payload: dict[str, Any] = {
                "error": "missing_required_parameters",
                "operation_id": operation_id,
                "missing": missing,
            }
            # One diagnostic carries EVERYTHING the next call needs: hiding
            # the group constraint here would force a second failing round
            # trip.
            if endpoint.required_groups:
                payload["required_groups"] = [list(g) for g in endpoint.required_groups]
                payload["groups_hint"] = (
                    "also supply every parameter of "
                    + ("EXACTLY one group" if endpoint.groups_mutually_exclusive
                       else "at least one group"))
            return payload
        violation = _group_violation(endpoint, clean_params)
        if violation:
            return {
                "error": "missing_required_parameter_groups",
                "operation_id": operation_id,
                "groups": [list(group) for group in endpoint.required_groups],
                "hint": ("supply every parameter of EXACTLY one group"
                         if violation == "multiple"
                         else "supply every parameter of at least one group"
                         + (" (groups are mutually exclusive)"
                            if endpoint.groups_mutually_exclusive else "")),
            }

        path_param_names = {
            parameter.name for parameter in endpoint.parameters if parameter.location == "path"
        }
        query_param_names = {
            parameter.name for parameter in endpoint.parameters if parameter.location == "query"
        }
        path = _resolve_path(
            endpoint.path,
            {key: value for key, value in clean_params.items() if key in path_param_names},
        )
        if "{" in path:
            return _bounded_error({
                "error": "unresolved_path_parameters",
                "operation_id": operation_id,
                "path": path,
            })

        query_params = {
            key: value
            for key, value in clean_params.items()
            if key in query_param_names or key not in path_param_names
        }

        client = get_client()
        if endpoint.method == "GET":
            payload = await client.get(path, params=query_params, enforce_size=False)
        elif endpoint.method == "POST":
            payload = await client.request(
                endpoint.method, path, params=query_params, json=body, enforce_size=False
            )
        else:
            return {
                "error": "unsupported_method",
                "operation_id": operation_id,
                "method": endpoint.method,
            }

        # The client above measured nothing (enforce_size=False): here is
        # where the raw body is measured, AFTER any fields/limit projection
        # this call applies, never before it - a request that projects a
        # large envelope down to a small field must not be rejected for the
        # size of the body it never returns. Applied on every return path,
        # including the structured-error one below, for parity with the
        # client's own unconditional enforcement on every other caller.
        # With fields, the body before projection has its own, much higher
        # bound (catalog.response.MAX_PROJECTION_RAW_CHARS).
        if is_error_payload(payload):
            # Structured error contract from SugraClient (transport failure
            # or HTTP 4xx/5xx). Return it untouched apart from the same size
            # cap: shaping an error dict would only decorate it with
            # misleading meta while the agent needs the raw {error, reason,
            # elapsed_ms}. The "no data key" guard mirrors entities._is_error:
            # a success envelope always carries data, so a hypothetical 200
            # partial payload with both keys still gets shaped normally.
            return _enforce_size_limit(_pair_symbol_hint(operation_id, clean_params, payload), path)

        # Shaping and the size gate run on the shaping pool, never on the
        # event loop; a full pool answers server_busy. The wait is bounded
        # by two clocks, the fields projection's and then the cut's, plus a
        # grace; past it the plain size refusal answers (client._cut_on_pool).
        hinted = _accepted_only(endpoint)
        return await _cut_on_pool(
            partial(_shape_and_gate, payload, path, limit, fields, include_raw,
                    endpoint=hinted, selection=_FETCH_SELECTION.get()),
            path,
            clocks=2,
            endpoint=hinted,
        )
    except ProjectionTooLargeError as exc:
        return projection_too_large_error(
            exc.kind, exc.limit, exc.actual, exc.field_index, operation_id,
            int((time.perf_counter() - start) * 1000),
        )
    except Exception as exc:
        # operation_id is the caller's when the catalog itself failed to load.
        return _bounded_error({
            "error": "tool_execution_failed",
            "operation_id": operation_id,
            "exception_type": type(exc).__name__,
            "reason": str(exc)[:300].strip() or type(exc).__name__,
            "elapsed_ms": int((time.perf_counter() - start) * 1000),
        })


def toolsets_payload() -> dict[str, Any]:
    """Toolset groups with endpoint counts from the bundled catalog.

    Shared by the list_toolsets tool and the sugra://catalog/domains
    resource so both surfaces always report identical data.
    """
    catalog = load_catalog()
    counts: dict[str, int] = {}
    for endpoint in catalog.endpoints:
        counts[endpoint.toolset] = counts.get(endpoint.toolset, 0) + 1
    return {"toolsets": ordered_toolsets(counts), "total_endpoints": catalog.endpoint_count}


@mcp.tool(annotations=read_only("List toolsets"))
@trace_mcp_tool("list_toolsets")
async def list_toolsets() -> dict[str, Any]:
    """List catalog groups with endpoint counts and short descriptions.

    Use the group names as the toolset filter on search_endpoints. This
    does not call the Sugra API; it reads the bundled catalog.
    """
    return toolsets_payload()


@mcp.tool(annotations=read_only("Fetch data"))
@trace_mcp_tool("fetch_data")
async def fetch_data(
    query: Annotated[
        str,
        Field(
            description=(
                "Natural-language request for data (examples: 'US CPI', "
                "'Bitcoin price', 'latest news'). The tool picks the top "
                "catalog match and calls it. If required params are missing "
                "it returns needs_params instead of guessing."
            ),
        ),
    ],
    params: Annotated[
        dict[str, Any] | None,
        Field(
            description=(
                "Parameters for the auto-selected endpoint. If omitted and the best-match "
                "endpoint has required parameters, the tool returns that endpoint's "
                "required_parameters and examples so you can retry with them filled in."
            ),
        ),
    ] = None,
    body: Annotated[
        dict[str, Any] | list[dict[str, Any]] | None,
        Field(
            description=(
                "JSON body for an auto-selected POST operation; the tool returns the "
                "request_body_schema to fill when the match needs one. Pass a JSON "
                "object or a JSON array as that schema's top-level type dictates."
            ),
        ),
    ] = None,
    limit: Annotated[
        int | None,
        Field(
            description=(
                "Bounds ONLY the records list: the data list, a bare top-level "
                "array, or the list inside an object data when exactly one of "
                "these keys holds a list: data, entries, events, history, items, "
                "observations, points, records, results, rows, series, timeseries "
                "(for example data.items). When data has no such single list but "
                "every one of its values is an object holding exactly one list "
                "named observations, limit bounds each data.<key>.observations "
                "list on its own (records_path data.*.observations); fields there "
                "still names keys of data. Otherwise, no such list, or several, "
                "means the limit does not apply. Keys beside the list such as "
                "total and count are not rewritten, and lists nested inside "
                "records are never truncated. limit keeps the newest N records "
                "when every record carries one date or period key in one format "
                "and the list runs one way by it, else the first N, and "
                "meta.shaped reports limit_applied, records_path and, for a "
                "bounded records list, order (asc, desc or unknown) and kept_end "
                "(newest or first), as maps by name for sibling sub-series."
            ),
        ),
    ] = None,
    fields: Annotated[
        list[str] | None,
        Field(
            description=(
                "Optional projection of keys to keep on each record of the "
                "records list: the data list, a bare top-level array, or the "
                "list inside an object data when exactly one of these keys "
                "holds a list: data, entries, events, history, items, "
                "observations, points, records, results, rows, series, "
                "timeseries (for example data.items). Keys beside that list "
                "such as total and count stay. If a field names a key of data "
                "itself, or of a payload without data, that object is "
                "projected instead; an object data without such a list is "
                "otherwise kept whole. Dotted paths (geo.city) walk nested "
                "objects. If no field matches, nothing is removed. meta.shaped "
                "reports fields_applied, fields_unmatched and records_path. "
                "Omit to keep every key."
            ),
        ),
    ] = None,
    include_raw: Annotated[
        bool,
        Field(
            description=(
                "If true, attach the original unshaped payload under raw "
                "when it fits the size cap; otherwise meta.raw_omitted "
                "explains why. Default false."
            ),
        ),
    ] = False,
) -> dict[str, Any]:
    """One-step fetch: find the best Sugra endpoint for the query and call it.

    Combines search_endpoints + call_endpoint into a single round trip. Use
    this when you want data without manually picking an operation_id. The
    full search_endpoints + describe_endpoint + call_endpoint dance is still
    available when you need explicit control, but for most natural-language
    queries this tool is enough.

    Behavior:
    1. Search the bundled catalog for the query. Top match wins.
    2. If the matched endpoint has required parameters and they are all
       provided in `params`, call it and return the response.
    3. If required parameters are missing, return the candidate endpoints
       and the missing-params list so the LLM can retry with the correct
       `params` dict on the next call.
    4. If the query names a country and the match takes a `country` or
       `countries` param that `params` leaves unset, return needs_params
       for it with query_countries (ISO2) instead of running the match
       without that filter.

    Examples:
    - `fetch_data("US CPI inflation", params={"series_id": "CPIAUCSL"})`
      runs fred_series_series_id (/api/v1/fred/series/CPIAUCSL) and returns
      observations.
    - `fetch_data("Bitcoin price")`
      runs onchain_bitcoin_price, which takes no params.
    - `fetch_data("Latest financial news")`
      runs news_latest, which has no required params.
    Only the top match runs, and a param it does not declare returns error
    unknown_parameters. For one coin's price, name the operation:
    `call_endpoint("crypto_coin_id_price", params={"coin_id": "bitcoin"})`.
    """
    # Same whole-body safety net as call_endpoint (defect D2): the search and
    # selection path must never raise through FastMCP as an empty message.
    start = time.perf_counter()
    try:
        refusal = query_limit_error(query) or _params_limit_error(params)
        if refusal is not None:
            return refusal
        catalog = load_catalog()
        results = await _search_off_loop(catalog, query, limit=_SELECTION_WINDOW)
        if isinstance(results, dict):
            return results

        if not results:
            return {
                "error": "no_endpoint_found",
                "query": query,
                "hint": "Try a more specific query or use search_endpoints + describe_endpoint to explore the catalog manually.",
            }

        # Every payload below lists the first three hits, as before the
        # selection window grew.
        candidates = results[:_CANDIDATE_LIST]
        top_match = _hit_operation_id(results[0])
        endpoint = None
        if top_match is not None:
            try:
                endpoint = catalog.get(top_match)
            except KeyError:
                endpoint = None
        if top_match is None or endpoint is None:
            # Should never happen — search returned an op_id that load_catalog
            # doesn't recognise, or a top hit with no string operation_id.
            # Surface as a clear error rather than crashing.
            return {
                "error": "stale_search_result",
                "operation_id": top_match,
                "candidate_endpoints": candidates,
            }
        operation_id = top_match

        clean_params = {key: value for key, value in (params or {}).items() if value is not None}
        # Params that belong to another hit run that hit, not the top match:
        # the checks below and the call all use the selected operation.
        reselected = _reselect(catalog, results, endpoint, clean_params, body)
        if reselected is not None:
            operation_id, endpoint = reselected
        selection: dict[str, Any] = {
            "operation_id": operation_id,
            "selected_by": "params" if reselected is not None else "query",
        }
        if reselected is not None:
            selection["top_match"] = top_match

        missing = _missing_required(endpoint, clean_params, body)
        # A query that names a country must not run on the operation's
        # default place: that answered Germany with US figures.
        gap = place_gap(endpoint, query, clean_params)
        if gap and gap.parameter not in missing:
            missing.append(gap.parameter)

        if missing:
            # LLM didn't supply enough — return both the selected endpoint's
            # schema and the alternative candidates so the next call can either
            # fill the gap or pick a different endpoint.
            selected: dict[str, Any] = {
                "operation_id": operation_id,
                "method": endpoint.method,
                "path": endpoint.path,
                "summary": endpoint.summary,
                "agent_hints": hints_for(endpoint),
                **({"required_groups": [list(g) for g in endpoint.required_groups],
                    "groups_mutually_exclusive": endpoint.groups_mutually_exclusive}
                   if endpoint.required_groups else {}),
                "required_parameters": endpoint.required_parameters,
                "parameter_examples": [
                    {
                        "name": p.name,
                        "description": p.description,
                        "example": p.example,
                        "required": p.required,
                    }
                    for p in endpoint.parameters
                    if p.required or p.name in missing
                ],
            }
            if endpoint.request_body_schema:
                # "body" in missing means the agent must construct a JSON
                # body - hand it the exact schema instead of letting it guess.
                selected["request_body_schema"] = endpoint.request_body_schema
            match = "selected" if reselected is not None else "top"
            needs: dict[str, Any] = {
                "needs_params": missing,
                "selected_endpoint": selected,
                "candidate_endpoints": candidates,
                "hint": (
                    f"The {match} match `{operation_id}` requires {missing}. "
                    f"Retry as fetch_data(query, params={{...}}) with those keys filled in, "
                    f"or call describe_endpoint(operation_id) for full schema."
                ),
            }
            if gap:
                needs["query_countries"] = gap.countries
                needs["hint"] += (
                    f" The query names {', '.join(gap.countries)} (ISO2), and without "
                    f"`{gap.parameter}` this operation is not filtered to it: set "
                    f"`{gap.parameter}` in the format its parameter_examples entry shows. "
                    f"If that param is not the place the query means, run the operation "
                    f"with call_endpoint(operation_id, params) instead."
                )
            # The symbols of the instruments the query names, read from the
            # selected operation's search hit (catalog.instruments).
            symbols = next((hit.get("instruments") for hit in results
                            if isinstance(hit, dict) and hit.get("operation_id") == operation_id), None)
            if symbols and ("symbol" in missing or "symbols" in missing):
                needs["query_instruments"] = symbols
                needs["hint"] += (
                    " The query names the instruments in `query_instruments`: pass a "
                    "`symbol` value of theirs as `symbol`, or several comma-separated "
                    "as `symbols`."
                )
            return needs

        violation = _group_violation(endpoint, clean_params)
        if violation:
            return {
                "error": "missing_required_parameter_groups",
                "operation_id": operation_id,
                "groups": [list(group) for group in endpoint.required_groups],
                "hint": ("supply every parameter of EXACTLY one group"
                         if violation == "multiple"
                         else "supply every parameter of at least one group"
                         + (" (groups are mutually exclusive)"
                            if endpoint.groups_mutually_exclusive else "")),
                "candidate_endpoints": candidates,
            }

        # All required params satisfied - delegate to the same call path as
        # call_endpoint so behavior is identical (path resolution, query/body
        # routing, response shaping). operation_id goes by KEYWORD: the
        # delegate is the decorated tool, and its span reads the operation
        # from kwargs only (a positional first argument is a raw query on
        # other tools). Passed positionally, every delegated failure was a
        # call_endpoint span with no operation at all. The delegate writes the
        # selection into meta.fetch_data before its size gate.
        previous = _FETCH_SELECTION.set(selection)
        try:
            result = await call_endpoint(
                operation_id=operation_id,
                params=clean_params,
                body=body,
                limit=limit,
                fields=fields,
                include_raw=include_raw,
            )
        finally:
            _FETCH_SELECTION.reset(previous)
        # A refusal comes from the delegate, so its span keeps the operation;
        # the hits that would take every sent key are named.
        if (isinstance(result, dict) and is_error_payload(result)
                and result.get("error") == "unknown_parameters"):
            alternatives = _alternatives(
                catalog, results, operation_id, clean_params, result.get("unknown"))
            if alternatives:
                result = _bounded_error({**result, "alternatives": alternatives})
        return result
    except Exception as exc:
        return {
            "error": "tool_execution_failed",
            "exception_type": type(exc).__name__,
            "reason": str(exc)[:300].strip() or type(exc).__name__,
            "elapsed_ms": int((time.perf_counter() - start) * 1000),
        }


def sources_payload() -> dict[str, Any]:
    """Source families with endpoint counts from the bundled catalog.

    Shared by the list_sources tool and the sugra://catalog/sources
    resource so both surfaces always report identical data.
    """
    catalog = load_catalog()
    counts: dict[str, int] = {}
    for endpoint in catalog.endpoints:
        family = endpoint.source_family
        counts[family] = counts.get(family, 0) + 1
    return {
        "source_families": ordered_toolsets(counts),
        "endpoint_count": catalog.endpoint_count,
        "catalog_source": catalog.source,
    }


@mcp.tool(annotations=read_only("List sources"))
@trace_mcp_tool("list_sources")
async def list_sources() -> dict[str, Any]:
    """List source families in the bundled catalog with endpoint counts.

    Use the family names as the source filter on search_endpoints. This
    does not call the Sugra API.
    """
    return sources_payload()
