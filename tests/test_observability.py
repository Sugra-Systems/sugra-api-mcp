"""Tests for the optional Azure App Insights instrumentation layer.

Two invariants under test:

1. When ``APPLICATIONINSIGHTS_CONNECTION_STRING`` is unset (the default
   path for stdio users and local dev), the decorator is a transparent
   pass-through: identical return value, no span overhead, no SDK import.

2. When a tracer IS attached, the decorator records span dimensions per
   the privacy contract documented in observability.py:
     - mcp.tool.name
     - mcp.operation_id (when the wrapped tool received one)
     - mcp.success (true unless return dict has "error" key or exception)
     - mcp.error.code (the error key value, never the message)
     - mcp.duration_ms (integer milliseconds)

Privacy invariant covered too: the wrapped tool's query / params / body
arguments are NEVER set as span attributes, even when the tracer is
active.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import logging
import os
import re
import sys
import threading
import time
import types

import pytest

from sugra_api_mcp import errors, observability


@pytest.fixture(autouse=True)
def reset_observability_module():
    """Each test starts with a fresh module-level _INITIALISED / _TRACER state
    so configuration in one test doesn't leak into the next.
    """
    importlib.reload(observability)
    yield
    importlib.reload(observability)


class _FakeSpan:
    """Capture-everything span: records every set_attribute, end, set_status
    so we can assert on the dimensions actually emitted.
    """

    def __init__(self, name: str, start_time: int | None = None):
        self.name = name
        self.start_time = start_time
        self.attributes: dict[str, object] = {}
        self.ended = False
        self.status = None

    def set_attribute(self, key: str, value: object) -> None:
        # The SDK ignores writes to an ended span, and so does this double: an
        # attribute attached after end() must fail here, not vanish in production.
        if not self.ended:
            self.attributes[key] = value

    def set_status(self, status) -> None:
        self.status = status

    def end(self) -> None:
        self.ended = True


class _FakeTracer:
    def __init__(self):
        self.spans: list[_FakeSpan] = []

    def start_span(self, name: str, start_time: int | None = None) -> _FakeSpan:
        span = _FakeSpan(name, start_time)
        self.spans.append(span)
        return span


def _install_fake_tracer(monkeypatch) -> _FakeTracer:
    tracer = _FakeTracer()
    monkeypatch.setattr(observability, "_TRACER", tracer)
    return tracer


def test_decorator_is_passthrough_when_tracer_not_configured() -> None:
    """No env var set, no tracer attached - decorator must be a no-op."""
    @observability.trace_mcp_tool("search_endpoints")
    async def fake_tool(query: str) -> dict:
        return {"results": [{"operation_id": "x"}], "query": query}

    result = asyncio.run(fake_tool("AAPL"))

    assert result == {"results": [{"operation_id": "x"}], "query": "AAPL"}


def test_decorator_emits_span_with_tool_name_and_success(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_tool(query: str) -> dict:
        return {"results": []}

    asyncio.run(fake_tool("AAPL"))

    assert len(tracer.spans) == 1
    span = tracer.spans[0]
    assert span.name == "mcp.tool.search_endpoints"
    assert span.attributes["mcp.tool.name"] == "search_endpoints"
    assert span.attributes["mcp.success"] is True
    assert isinstance(span.attributes["mcp.duration_ms"], int)
    assert span.attributes["mcp.duration_ms"] >= 0
    assert span.ended is True


def test_decorator_ignores_operation_id_passed_positionally(monkeypatch) -> None:
    """Privacy / correctness: capture operation_id ONLY from kwargs.

    search_endpoints and fetch_data take a query string as the first
    positional arg. Capturing positional[0] as operation_id would label
    raw user queries as operation_ids - both a privacy leak (raw query
    in App Insights) and a metrics-pollution issue (mcp.operation_id
    cardinality explodes). The MCP runtime always passes args as kwargs
    per JSON-RPC params unpacking, so this restriction loses nothing in
    production.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("describe_endpoint")
    async def fake_describe(operation_id: str) -> dict:
        return {"operation_id": operation_id}

    asyncio.run(fake_describe("quotes_symbol_price"))

    # Positional arg did not appear in the span.
    assert "mcp.operation_id" not in tracer.spans[0].attributes


def test_decorator_captures_operation_id_from_kwarg(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call(operation_id: str, params: dict | None = None) -> dict:
        return {"data": {}}

    asyncio.run(fake_call(operation_id="fred_series_series_id", params={"series_id": "CPIAUCSL"}))

    assert tracer.spans[0].attributes["mcp.operation_id"] == "fred_series_series_id"


def test_decorator_marks_success_false_when_dict_has_error_key(monkeypatch) -> None:
    """The catalog-level error path: tool returns {"error": "code"} and the
    decorator must extract the code into mcp.error.code without surfacing
    any free-text body.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call(operation_id: str) -> dict:
        return {"error": "unknown_operation_id", "operation_id": operation_id}

    asyncio.run(fake_call("bogus_op"))

    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == "unknown_operation_id"


def test_decorator_records_exception_without_message(monkeypatch) -> None:
    """When the tool itself raises, the decorator must mark the span ERROR,
    record the exception class name, and re-raise. The exception MESSAGE
    must never be attached - it may contain query content / PII.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        raise ValueError("user query: super secret content")

    with pytest.raises(ValueError, match="super secret content"):
        asyncio.run(fake_call())

    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == "exception"
    assert span.attributes["mcp.exception.type"] == "ValueError"
    # Privacy invariant: the message must not appear in any attribute value.
    for key, value in span.attributes.items():
        if isinstance(value, str):
            assert "super secret content" not in value, (
                f"exception message leaked into attribute {key}={value!r}"
            )
    assert span.ended is True


def test_decorator_does_not_attach_args_as_attributes(monkeypatch) -> None:
    """Privacy invariant: query string, params dict, body must NEVER appear
    in span attributes. Only catalog-derived metadata is allowed.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_tool(query: str, toolset: str | None = None) -> dict:
        return {"results": []}

    sensitive_query = "extremely-private-user-search-XYZQR"
    asyncio.run(fake_tool(sensitive_query, toolset="markets"))

    span = tracer.spans[0]
    for value in span.attributes.values():
        if isinstance(value, str):
            assert sensitive_query not in value, (
                f"query content leaked: {value!r}"
            )


def test_setup_observability_returns_false_when_env_unset(monkeypatch) -> None:
    monkeypatch.delenv("APPLICATIONINSIGHTS_CONNECTION_STRING", raising=False)
    assert observability.setup_observability() is False


def test_setup_observability_is_idempotent(monkeypatch) -> None:
    """Calling setup_observability twice must not re-import SDK or replace
    a working tracer. _INITIALISED guards against double-init.
    """
    monkeypatch.delenv("APPLICATIONINSIGHTS_CONNECTION_STRING", raising=False)
    first = observability.setup_observability()
    second = observability.setup_observability()
    assert first == second


# ---- Privacy-contract guards ----


def test_unknown_operation_id_kwarg_is_not_attached_to_span(monkeypatch) -> None:
    """A client supplying an arbitrary string as operation_id kwarg (PII,
    secret, raw query text) must NOT have that string labeled as
    mcp.operation_id. Only catalog-known operation_ids pass the allowlist.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call(operation_id: str) -> dict:
        return {"data": {}}

    secret_like = "user_email_arman_at_outlook_dot_com_SECRET_XYZQ"
    asyncio.run(fake_call(operation_id=secret_like))

    # The string is not in the catalog -> must not appear in span attributes.
    assert "mcp.operation_id" not in tracer.spans[0].attributes
    for value in tracer.spans[0].attributes.values():
        if isinstance(value, str):
            assert secret_like not in value


def test_known_operation_id_kwarg_is_attached_to_span(monkeypatch) -> None:
    """Positive contract: a real catalog-known operation_id IS recorded as
    mcp.operation_id. Demonstrates the allowlist works both ways - real
    values pass, arbitrary strings are dropped.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call(operation_id: str) -> dict:
        return {"data": {}}

    # quotes_symbol_price exists in the bundled catalog (stable since v0.4.0).
    asyncio.run(fake_call(operation_id="quotes_symbol_price"))

    assert tracer.spans[0].attributes.get("mcp.operation_id") == "quotes_symbol_price"


def test_unknown_error_string_is_mapped_to_unknown_error(monkeypatch) -> None:
    """Any string at result["error"] that is not in the known error-code
    allowlist must be mapped to the constant "unknown_error". Prevents
    free-text upstream error messages from reaching the span.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call(operation_id: str = "test") -> dict:
        return {
            "error": "Upstream API returned: invalid JWT for user@example.com leaked secret_token=abc123",
        }

    asyncio.run(fake_call())

    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == "unknown_error"
    # Privacy invariant: the upstream free-text must not appear anywhere.
    for value in span.attributes.values():
        if isinstance(value, str):
            assert "secret_token" not in value
            assert "user@example.com" not in value


def test_known_error_code_is_passed_through(monkeypatch) -> None:
    """Positive contract: known catalog error codes (unknown_operation_id /
    missing_required_parameters / etc.) ARE preserved on the span - they
    are operational signal, not free-text.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        return {"error": "missing_required_parameters", "missing": ["symbol"]}

    asyncio.run(fake_call())

    span = tracer.spans[0]
    assert span.attributes["mcp.error.code"] == "missing_required_parameters"


@pytest.mark.parametrize(
    "code",
    [
        "upstream_timeout",
        "upstream_connect_error",
        "upstream_transport_error",
        "invalid_request_url",
        "response_too_deep",
        "tool_execution_failed",
        "agent_plane_unavailable",
    ],
)
def test_transport_error_codes_pass_the_allowlist(monkeypatch, code: str) -> None:
    """MCP-Imp-1: the structured transport-error codes returned by
    SugraClient (and the gateway safety net) must reach spans verbatim,
    not collapse into "unknown_error" - otherwise timeout vs connect vs
    disconnect are indistinguishable in App Insights.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        return {"error": code, "reason": "free text stays out of spans", "elapsed_ms": 30000}

    asyncio.run(fake_call())

    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == code
    # Privacy: the free-text reason must not appear in any span attribute.
    for value in span.attributes.values():
        if isinstance(value, str):
            assert "free text stays out of spans" not in value


def test_result_attrs_extractor_emits_extra_dimensions(monkeypatch) -> None:
    """The optional result_attrs extractor enriches SUCCESS spans
    with envelope-metadata dimensions (recipe_version / units / ...). The
    extractor owns the privacy allowlist; the wrapper just applies its output.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool(
        "get_snapshot",
        result_attrs=lambda result: {"mcp.agent.units": result["billing"]["rate_limit_cost"]},
    )
    async def fake_snapshot() -> dict:
        return {"status": "full", "billing": {"rate_limit_cost": 2}}

    asyncio.run(fake_snapshot())

    span = tracer.spans[0]
    assert span.attributes["mcp.agent.units"] == 2
    assert span.attributes["mcp.success"] is True


def test_agent_extractor_emits_all_five_dimensions_no_request_values(monkeypatch) -> None:
    """The REAL agent extractor through the real decorator: all five
    mcp.agent.* dimensions land on the span, and no request/entity value
    (ticker, query text) appears in ANY span attribute (privacy invariant)."""
    from sugra_api_mcp.tools.agent import _agent_result_attrs

    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("get_snapshot", result_attrs=_agent_result_attrs)
    async def fake_snapshot(recipe: str, entity: dict) -> dict:
        return {
            "schema_version": "1",
            "recipe_version": "company_snapshot@1",
            "status": "partial",
            "data": {"price": {"price": 123.4, "symbol": "SECRETTICKER"}},
            "freshness": {"class": "computed_mixed", "stale": True},
            "billing": {"rate_limit_cost": 2, "downstream_calls": 4, "remaining": 998},
        }

    asyncio.run(fake_snapshot("company_snapshot", {"namespace": "equity", "ids": {"symbol": "SECRETTICKER"}}))

    span = tracer.spans[0]
    assert span.attributes["mcp.agent.recipe_version"] == "company_snapshot@1"
    assert span.attributes["mcp.agent.status"] == "partial"
    assert span.attributes["mcp.agent.units"] == 2
    assert span.attributes["mcp.agent.downstream_calls"] == 4
    assert span.attributes["mcp.agent.stale"] is True
    # Privacy: request/entity values never reach span attributes.
    for value in span.attributes.values():
        if isinstance(value, str):
            assert "SECRETTICKER" not in value


def test_result_attrs_extractor_skipped_on_error_result(monkeypatch) -> None:
    """Error results carry no envelope metadata worth extracting - the
    extractor only runs on the success path."""
    tracer = _install_fake_tracer(monkeypatch)
    calls: list[object] = []

    def _extract(result: object) -> dict[str, object]:
        calls.append(result)
        return {"mcp.agent.units": 99}

    @observability.trace_mcp_tool("get_snapshot", result_attrs=_extract)
    async def fake_snapshot() -> dict:
        return {"error": "agent_plane_unavailable", "status_code": 403}

    asyncio.run(fake_snapshot())

    assert calls == []
    assert "mcp.agent.units" not in tracer.spans[0].attributes


def test_result_attrs_extractor_crash_is_swallowed(monkeypatch) -> None:
    """A buggy extractor must neither break the tool result nor the base
    dimensions."""
    tracer = _install_fake_tracer(monkeypatch)

    def _boom(result: object) -> dict[str, object]:
        raise RuntimeError("extractor crash")

    @observability.trace_mcp_tool("get_snapshot", result_attrs=_boom)
    async def fake_snapshot() -> dict:
        return {"status": "full"}

    assert asyncio.run(fake_snapshot()) == {"status": "full"}
    assert tracer.spans[0].attributes["mcp.success"] is True


def test_telemetry_failure_does_not_mask_tool_result(monkeypatch) -> None:
    """If set_attribute crashes (e.g. exporter has rolled out a breaking
    change), the wrapper must still return the tool's real result rather
    than masking the call with a telemetry error.
    """
    class _BrokenSpan:
        def __init__(self, name: str):
            self.ended = False

        def set_attribute(self, key: str, value: object) -> None:
            raise RuntimeError("simulated exporter failure")

        def set_status(self, status) -> None:
            raise RuntimeError("simulated exporter failure")

        def end(self) -> None:
            self.ended = True

    class _BrokenTracer:
        def __init__(self):
            self.last_span: _BrokenSpan | None = None

        def start_span(self, name: str, start_time: int | None = None) -> _BrokenSpan:
            self.last_span = _BrokenSpan(name)
            return self.last_span

    tracer = _BrokenTracer()
    monkeypatch.setattr(observability, "_TRACER", tracer)

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_tool(query: str) -> dict:
        return {"results": [{"operation_id": "x"}]}

    # Real tool result must come through even when every telemetry call
    # throws on us.
    result = asyncio.run(fake_tool("AAPL"))
    assert result == {"results": [{"operation_id": "x"}]}
    # Span end must still have been attempted (via finally clause).
    assert tracer.last_span is not None
    assert tracer.last_span.ended is True


def test_telemetry_failure_does_not_mask_tool_exception(monkeypatch) -> None:
    """When the tool itself raises AND telemetry calls also fail, the
    decorator must re-raise the TOOL's exception, not the telemetry one.
    """
    class _BrokenSpan:
        def __init__(self, name: str):
            self.ended = False

        def set_attribute(self, key: str, value: object) -> None:
            raise RuntimeError("exporter died")

        def set_status(self, status) -> None:
            raise RuntimeError("exporter died")

        def end(self) -> None:
            self.ended = True

    class _BrokenTracer:
        def __init__(self):
            self.last_span: _BrokenSpan | None = None

        def start_span(self, name: str, start_time: int | None = None) -> _BrokenSpan:
            self.last_span = _BrokenSpan(name)
            return self.last_span

    tracer = _BrokenTracer()
    monkeypatch.setattr(observability, "_TRACER", tracer)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        raise ValueError("the tool's real error")

    with pytest.raises(ValueError, match="the tool's real error"):
        asyncio.run(fake_call())

    # span.end still called via finally.
    assert tracer.last_span is not None
    assert tracer.last_span.ended is True


def test_span_creation_failure_falls_back_to_direct_call(monkeypatch) -> None:
    """If start_span itself fails, run the tool without telemetry rather
    than mask the call.
    """
    class _BrokenTracer:
        def start_span(self, name: str, start_time: int | None = None):
            raise RuntimeError("tracer is broken")

    monkeypatch.setattr(observability, "_TRACER", _BrokenTracer())

    @observability.trace_mcp_tool("list_toolsets")
    async def fake_tool() -> dict:
        return {"ok": True}

    result = asyncio.run(fake_tool())
    assert result == {"ok": True}


def test_success_path_sets_status_ok(monkeypatch) -> None:
    """App Insights top-level `success` column is driven by OTel span
    status. Without explicit OK on success, KQL aggregations like
    avg(toint(success)) return NaN. The decorator must set OK on clean
    return.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_tool(query: str) -> dict:
        return {"results": [{"operation_id": "x"}]}

    asyncio.run(fake_tool("anything"))

    span = tracer.spans[0]
    assert span.status is not None, "status was never set on success path"
    # opentelemetry.trace.Status has a status_code attribute or is enum-like
    code = getattr(span.status, "status_code", span.status)
    assert "OK" in repr(code), f"expected OK status, got {span.status!r}"


def test_tool_reported_failure_sets_status_error(monkeypatch) -> None:
    """A tool returning {"error": "<code>"} is a tool-reported failure
    (NOT an exception). The decorator should map it to span status ERROR
    so App Insights success column reflects it.
    """
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_tool(operation_id: str) -> dict:
        return {"error": "unknown_operation_id"}

    asyncio.run(fake_tool(operation_id="nonexistent_op_id"))

    span = tracer.spans[0]
    assert span.status is not None, "status was never set on failure path"
    code = getattr(span.status, "status_code", span.status)
    assert "ERROR" in repr(code), f"expected ERROR status, got {span.status!r}"


def test_exception_path_sets_status_error(monkeypatch) -> None:
    """When the wrapped tool raises, span status must be ERROR."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_tool() -> dict:
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        asyncio.run(fake_tool())

    span = tracer.spans[0]
    assert span.status is not None
    code = getattr(span.status, "status_code", span.status)
    assert "ERROR" in repr(code)


def _unset_recorded(monkeypatch, *names: str) -> None:
    """Unset each variable so that monkeypatch puts back what the process had.

    monkeypatch.delenv records nothing for a variable that is absent, so a value
    setup_observability writes afterwards would outlast the test; setenv first
    records the variable either way.
    """
    for name in names:
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def test_setup_sets_otel_service_name_default(monkeypatch) -> None:
    """The SDK's configure_azure_monitor takes **kwargs and silently drops
    unknown keys (verified empirically against azure-monitor-opentelemetry
    1.8.8: a `resource_attributes` dict left cloud_RoleName at
    `unknown_service`). The canonical OTel override is OTEL_SERVICE_NAME,
    which the SDK honours via the Resource auto-detector. setup must set
    this env var before calling configure_azure_monitor.
    """
    monkeypatch.setenv(
        "APPLICATIONINSIGHTS_CONNECTION_STRING",
        "InstrumentationKey=00000000-0000-0000-0000-000000000000",
    )
    _unset_recorded(
        monkeypatch,
        "OTEL_SERVICE_NAME",
        "OTEL_RESOURCE_ATTRIBUTES",
        *observability._TRACE_OVERRIDE_VARS,
    )

    captured_env: dict[str, str | None] = {}

    def _fake_configure(**kwargs) -> None:
        captured_env["OTEL_SERVICE_NAME"] = os.environ.get("OTEL_SERVICE_NAME")

    fake_module = types.ModuleType("azure.monitor.opentelemetry")
    fake_module.configure_azure_monitor = _fake_configure
    monkeypatch.setitem(sys.modules, "azure.monitor.opentelemetry", fake_module)

    fake_trace_mod = types.ModuleType("opentelemetry")
    fake_trace_mod.trace = types.SimpleNamespace(
        get_tracer=lambda _name: object()
    )
    monkeypatch.setitem(sys.modules, "opentelemetry", fake_trace_mod)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_trace_mod.trace)

    assert observability.setup_observability() is True
    assert captured_env["OTEL_SERVICE_NAME"] == "sugra-mcp"


def test_setup_preserves_operator_otel_service_name_override(monkeypatch) -> None:
    """setdefault respects any operator-supplied OTEL_SERVICE_NAME (e.g. for
    multi-tenant deployments where one runtime hosts two MCP profiles).
    """
    monkeypatch.setenv(
        "APPLICATIONINSIGHTS_CONNECTION_STRING",
        "InstrumentationKey=00000000-0000-0000-0000-000000000000",
    )
    monkeypatch.setenv("OTEL_SERVICE_NAME", "sugra-mcp-staging")
    _unset_recorded(monkeypatch, "OTEL_RESOURCE_ATTRIBUTES", *observability._TRACE_OVERRIDE_VARS)

    captured: dict[str, str | None] = {}

    def _fake_configure(**kwargs) -> None:
        captured["OTEL_SERVICE_NAME"] = os.environ.get("OTEL_SERVICE_NAME")

    fake_module = types.ModuleType("azure.monitor.opentelemetry")
    fake_module.configure_azure_monitor = _fake_configure
    monkeypatch.setitem(sys.modules, "azure.monitor.opentelemetry", fake_module)

    fake_trace_mod = types.ModuleType("opentelemetry")
    fake_trace_mod.trace = types.SimpleNamespace(
        get_tracer=lambda _name: object()
    )
    monkeypatch.setitem(sys.modules, "opentelemetry", fake_trace_mod)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_trace_mod.trace)

    assert observability.setup_observability() is True
    assert captured["OTEL_SERVICE_NAME"] == "sugra-mcp-staging"


# ---- An HTTP failure is named by its STATUS, never by the API's text ----


# Attribute names a span may carry on each path. A privacy assertion that only
# scans STRING values for ONE sentinel let a mutation attach the whole error
# text under a new key as a list, and another attach the url under a key no
# sentinel was seeded in - both survived every test. Pinning the
# name set kills both; the sentinels below then guard the values.
_BASE_ATTRS = frozenset({"mcp.tool.name", "mcp.success", "mcp.duration_ms"})
_FAILURE_ATTRS = _BASE_ATTRS | {"mcp.error.code"}
# Every span the tool wrapper leaves also says where the call ran and how many
# Sugra API requests it made; a call refused at admission (record_refused_call)
# carries neither.
_TOOL_ATTRS = frozenset({"mcp.side", "mcp.api.requests"})

# The one scalar type each attribute may carry. Checked with `type(value) is`
# so a bool never passes as an int and a list never passes as a string: a
# mutation wrapping the tool name in a list on one status survived the name
# set and the sentinel scan alone.
_ATTR_TYPES: dict[str, type] = {
    "mcp.tool.name": str,
    "mcp.success": bool,
    "mcp.duration_ms": int,
    "mcp.error.code": str,
    "mcp.operation_id": str,
    "mcp.exception.type": str,
    "mcp.busy.scope": str,
    "mcp.caller.transport": str,
    "mcp.caller.auth": str,
    "mcp.caller.host": str,
    "mcp.caller.ua_class": str,
    "mcp.caller.origin": str,
    "mcp.caller.client": str,
    "mcp.caller.client_version": str,
    "mcp.caller.session": str,
    "mcp.caller.net": str,
    "mcp.caller.platform": str,
    "enduser.pseudo.id": str,
    "enduser.id": str,
    "mcp.agent.recipe_version": str,
    "mcp.agent.status": str,
    "mcp.agent.units": int,
    "mcp.agent.downstream_calls": int,
    "mcp.agent.stale": bool,
    "mcp.side": str,
    "mcp.api.requests": int,
    "mcp.request.id": str,
}

_API_TEXT = "Unknown ticker NOPE for user@example.com (token=abc123)"
_API_URL = "https://sugra.ai/api/v1/quotes/SECRETSYM-IN-URL/price?apikey=urlsecret"
_API_REQUEST_ID = "req-SECRETREQID"
_API_SENTINELS = ("user@example.com", "abc123", "SECRETSYM-IN-URL", "urlsecret", "SECRETREQID")


def _http_failure(status: object) -> dict:
    """The dict SugraClient._handle builds for a non-2xx answer: the API's own
    text sits at "error" for the caller, the status sits beside it, and every
    other field carries its own sentinel so a leak of ANY of them is caught."""
    return {
        "error": _API_TEXT,
        "status_code": status,
        "url": _API_URL,
        "elapsed_ms": 12,
        "request_id": _API_REQUEST_ID,
    }


def _leaves(value: object):
    """Every scalar inside a possibly nested attribute value."""
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _assert_span_is_clean(span: _FakeSpan, allowed: frozenset[str], *sentinels: str) -> None:
    """The span carries ONLY allowed attribute names, each value is exactly
    the scalar type that name may carry, and no sentinel appears in any value
    however it is nested or typed."""
    extra = set(span.attributes) - allowed
    assert not extra, f"unexpected span attributes: {sorted(extra)}"
    for key, value in span.attributes.items():
        assert type(value) is _ATTR_TYPES[key], f"{key} carries {type(value).__name__}: {value!r}"
        for leaf in _leaves(value):
            text = leaf if isinstance(leaf, str) else repr(leaf)
            for sentinel in sentinels:
                assert sentinel not in text, f"{sentinel!r} leaked into {key}={value!r}"


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, "upstream_http_400"),
        (401, "upstream_http_401"),
        (403, "upstream_http_403"),
        (404, "upstream_http_404"),
        (422, "upstream_http_422"),
        (429, "upstream_http_429"),
        (500, "upstream_http_500"),
        (502, "upstream_http_502"),
        (503, "upstream_http_503"),
        (504, "upstream_http_504"),
        # Statuses the API does not return deliberately fall into their class.
        (307, "upstream_http_3xx"),
        (405, "upstream_http_4xx"),
        (410, "upstream_http_4xx"),
        (599, "upstream_http_5xx"),
    ],
)
def test_http_failure_is_named_by_status_not_by_text(monkeypatch, status: int, expected: str) -> None:
    """66% of failures were `unknown_error` because the client keeps the API's
    free-text `error` for the caller and the allowlist rightly refuses it. The
    status beside it is an int the client set from the response, so the span
    names the failure from a fixed table keyed on that status - a quota 429,
    a bad symbol 404 and an upstream outage 503 become three different codes
    while the text still never reaches the span."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        return _http_failure(status)

    asyncio.run(fake_call())

    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == expected
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS, *_API_SENTINELS)


@pytest.mark.parametrize("status", ["503", True, None, 3.0, 200, 99, 600, -1])
def test_status_that_is_not_an_http_failure_int_stays_unknown_error(monkeypatch, status: object) -> None:
    """Only an int in 300..599 can name a status. A string (a client that
    echoes text), a bool (a subclass of int, but True is 1 and outside the
    range), a float, a 2xx or an out-of-range number all keep the residual
    code - the table is the ONLY path from a value to a span attribute, and
    it is entered by exact type and exact range."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        return _http_failure(status)

    asyncio.run(fake_call())

    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == "unknown_error"
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS, *_API_SENTINELS)


def test_allowlisted_code_wins_over_the_status_beside_it(monkeypatch) -> None:
    """tools/agent.py remaps the plane's 403 to `agent_plane_unavailable` and
    keeps status_code=403 in the dict. The named code is the more specific
    signal and must not be overridden by the generic status mapping."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("get_snapshot")
    async def fake_snapshot() -> dict:
        return {"error": "agent_plane_unavailable", "status_code": 403, "reason": "plane text"}

    asyncio.run(fake_snapshot())

    span = tracer.spans[0]
    assert span.attributes["mcp.error.code"] == "agent_plane_unavailable"
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS, "plane text")


def test_the_client_quota_refusal_has_its_own_span_code(monkeypatch) -> None:
    """A spent daily quota is most of the 429s a user meets. The span names it
    `daily_limit_reached`, so it is no longer counted with a source's limit or
    a protective one, and the refusal text never reaches the span."""
    import httpx

    from sugra_api_mcp.client import SugraClient
    from sugra_api_mcp.config import Config

    tracer = _install_fake_tracer(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            json={"detail": "Daily limit of 50 requests reached. Current plan: free."},
            headers={"Retry-After": "60", "X-RateLimit-Limit": "50", "X-Request-ID": "SECRETREQID"},
            request=request,
        )

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        client = SugraClient(
            Config(api_base="https://api.test", api_key="test-key", timeout=0.25),
            transport=httpx.MockTransport(handler),
        )
        try:
            return await client.get("/api/v1/quotes/SECRETSYM-IN-URL/price")
        finally:
            await client.aclose()

    asyncio.run(fake_call())

    span = tracer.spans[0]
    assert span.attributes["mcp.error.code"] == "daily_limit_reached"
    _assert_span_is_clean(
        span, _FAILURE_ATTRS | _TOOL_ATTRS, "SECRETSYM-IN-URL", "SECRETREQID", "free plan"
    )


def test_an_api_code_that_spells_an_allowlisted_one_is_named_by_its_status(monkeypatch) -> None:
    """The client puts an object detail's own code at "error", so an API 504
    {"detail": {"error": "upstream_timeout", ...}} arrives as error
    "upstream_timeout" beside status_code 504. That is the API's provider
    timing out, not this server's own timeout, and the span says so by the
    status."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        return {
            **_http_failure(504),
            "error": "upstream_timeout",
            "detail": {"error": "upstream_timeout", "source": _API_TEXT, "retry_hint": _API_TEXT},
        }

    asyncio.run(fake_call())

    span = tracer.spans[0]
    assert span.attributes["mcp.error.code"] == "upstream_http_504"
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS, *_API_SENTINELS)


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        ({"error": "upstream_timeout", "status_code": None}, "upstream_timeout"),
        ({"error": "upstream_timeout", "status_code": 504}, "upstream_http_504"),
        ({"error": "auth_failed", "status_code": 401}, "upstream_http_401"),
        ({"error": "unknown_parameters", "status_code": 400}, "upstream_http_400"),
        ({"error": "agent_plane_unavailable", "status_code": 403}, "agent_plane_unavailable"),
        # A status the table does not name leaves the tool's own code standing.
        ({"error": "response_too_large", "status_code": 200}, "response_too_large"),
        ({"error": "upstream_timeout", "status_code": "504"}, "upstream_timeout"),
        # The client's quota refusal has its own code; any other 429 keeps the status.
        ({"error": _API_TEXT, "status_code": 429, "reason": "daily_limit_reached"}, "daily_limit_reached"),
        ({"error": _API_TEXT, "status_code": 429, "reason": "rate_limited"}, "upstream_http_429"),
        ({"error": _API_TEXT, "status_code": 429}, "upstream_http_429"),
        ({"error": _API_TEXT, "status_code": 503, "reason": "daily_limit_reached"}, "upstream_http_503"),
        ({"error": _API_TEXT, "reason": "daily_limit_reached"}, "unknown_error"),
    ],
)
def test_beside_a_failing_status_only_a_tool_set_code_wins(result: dict, expected: str) -> None:
    assert observability._error_code_of(result) == expected


def test_a_str_subclass_error_code_reaches_the_span_as_str(monkeypatch) -> None:
    """An allowlisted str subclass is stored as an exact str."""
    class _Code(str):
        pass

    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_search() -> dict:
        return {"error": _Code("query_too_long")}

    asyncio.run(fake_search())
    span = tracer.spans[0]
    code = span.attributes["mcp.error.code"]
    assert code == "query_too_long"
    assert type(code) is str
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS)



def test_every_status_derived_code_is_allowlisted() -> None:
    """The status table and the allowlist must not drift: a code the mapping
    can produce that the allowlist does not know would be a value no test
    pinned and no dashboard was told about."""
    for status in range(300, 600):
        code = observability._http_status_error_code(status)
        assert code is not None, status
        assert code in observability._KNOWN_ERROR_CODES, code
    for status in (0, 99, 100, 200, 299, 600, 999):
        assert observability._http_status_error_code(status) is None, status


def test_partial_success_envelope_with_data_is_a_success(monkeypatch) -> None:
    """One definition of failure (errors.is_error_payload): an "error" note
    BESIDE "data" is a partial-degradation success - the tool protocol reports
    it as a success and shapes it, so the span must not count it as a failure
    (it counted as `unknown_error` before, inflating the very bucket the named
    error codes exist to drain)."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        return {"data": [{"v": 1}], "error": "partial: one component stale", "meta": {}}

    asyncio.run(fake_call())

    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is True
    _assert_span_is_clean(span, _BASE_ATTRS | _TOOL_ATTRS, "one component stale")


@pytest.mark.parametrize("error_value", ["", None, {"code": "nested"}, 42])
def test_error_key_without_data_is_a_failure_whatever_its_type(monkeypatch, error_value: object) -> None:
    """The same definition from the other side: an "error" key with no "data"
    is a failure whatever the type of its value. An empty string is still a
    string, so that one already counted; None, a dict and a number read as
    SUCCESS under the old string test and are failures now."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        return {"error": error_value}

    asyncio.run(fake_call())

    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == "unknown_error"


@pytest.mark.parametrize("code", ["invalid_anchor", "request_failed", "upstream_response_malformed",
                                  "missing_api_key", "unusable_api_key"])
def test_entity_and_keyless_codes_pass_the_allowlist(monkeypatch, code: str) -> None:
    """Codes the entity tools (invalid_anchor, the _clean_error fallback
    request_failed) and the keyless stdio client (missing_api_key) already
    return, but which the allowlist did not know, the code of the client
    that stands in for a key no header can carry (unusable_api_key), and the
    entity tools' answer to a screening field of the wrong type
    (upstream_response_malformed)."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("sugra_entity_lookup")
    async def fake_lookup() -> dict:
        return {"error": code, "detail": "free text stays out of spans"}

    asyncio.run(fake_lookup())

    span = tracer.spans[0]
    assert span.attributes["mcp.error.code"] == code
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS, "free text stays out of spans")


# ---- A partial envelope now reaches the agent extractor ----


_AGENT_SUCCESS_ATTRS = _BASE_ATTRS | _TOOL_ATTRS | {
    "mcp.agent.recipe_version",
    "mcp.agent.status",
    "mcp.agent.units",
    "mcp.agent.downstream_calls",
    "mcp.agent.stale",
}


@pytest.mark.parametrize(
    "recipe_version",
    [
        "user@example.com token=abc123",  # not the shape at all
        "user_ssn_123456789@1",  # the shape, but not a known recipe
        "token_abc123@1",
    ],
)
def test_agent_extractor_drops_a_recipe_version_that_is_not_a_known_recipe(
    monkeypatch, recipe_version: str
) -> None:
    """A partial envelope (an error note beside data) is a success now, so
    the real agent extractor runs on it. recipe_version is attached only as
    `<recipe>@<n>` for a recipe in the known set; a value that is merely
    SHAPED like one stays off the span, and so does the error note, while the
    bounded dimensions land."""
    from sugra_api_mcp.tools.agent import _agent_result_attrs

    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("get_snapshot", result_attrs=_agent_result_attrs)
    async def fake_snapshot() -> dict:
        return {
            "data": {"price": {"price": 1.0}},
            "error": "partial: quote component stale for SECRETTICKER",
            "recipe_version": recipe_version,
            "status": "partial",
            "freshness": {"class": "computed_mixed", "stale": True},
            "billing": {"rate_limit_cost": 2, "downstream_calls": 3, "remaining": 40},
        }

    asyncio.run(fake_snapshot())

    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is True
    assert "mcp.agent.recipe_version" not in span.attributes
    assert span.attributes["mcp.agent.status"] == "partial"
    assert span.attributes["mcp.agent.units"] == 2
    assert span.attributes["mcp.agent.stale"] is True
    _assert_span_is_clean(
        span,
        _AGENT_SUCCESS_ATTRS,
        "user@example.com",
        "abc123",
        "123456789",
        "SECRETTICKER",
        "quote component",
    )


@pytest.mark.parametrize(
    "value",
    [
        # The six distinct values production spans carried over the 90 days to
        # 2026-09-11 - the first cut of the allowlist rejected the sixth, the
        # majority of the dimension's volume, and every fixture was a snapshot.
        "quote_snapshot@1",
        "company_snapshot@1",
        "earnings_snapshot@1",
        "macro_calendar@1",
        "debt_snapshot@1",
        "timeseries.price@1",
        # The rest of the plane's manifest, and a bumped version.
        "etf_snapshot@1",
        "macro_indicator_snapshot@1",
        "timeseries.macro_series@1",
        "timeseries.etf_flows@1",
        "timeseries.etf_monthly_flows@1",
        "company_snapshot@12",
        "timeseries.price@999",
    ],
)
def test_agent_extractor_keeps_a_known_recipe_at_a_numeric_version(value: str) -> None:
    from sugra_api_mcp.tools.agent import _agent_result_attrs

    assert _agent_result_attrs({"recipe_version": value})["mcp.agent.recipe_version"] == value


@pytest.mark.parametrize(
    "value",
    [
        "",
        "company_snapshot",
        "@1",
        "company_snapshot@",
        "Company_Snapshot@1",
        "company snapshot@1",
        "company_snapshot@1 extra",
        "company_snapshot@1\n",
        "company_snapshot@0",
        "company_snapshot@01",
        "company_snapshot@1000",
        "company_snapshot@1234567",
        "unknown_recipe@1",
        "user_ssn_123456789@1",
        "timeseries.price",
        "timeseries.unknown@1",
        "timeseries@1",
        "price@1",
        "x" * 70 + "@1",
        None,
        3,
    ],
)
def test_agent_extractor_rejects_a_recipe_version_outside_the_known_set(value: object) -> None:
    from sugra_api_mcp.tools.agent import _agent_result_attrs

    assert "mcp.agent.recipe_version" not in _agent_result_attrs({"recipe_version": value})


def test_known_recipes_match_what_the_tools_document() -> None:
    """The set the extractor allowlists and the sets the tools DOCUMENT and
    ACCEPT are the same manifest: the snapshot recipes are the ones the
    get_snapshot docstring lists, and the timeseries family is exactly the
    metrics get_timeseries takes. A recipe added to one without the other is
    either invisible in telemetry or promised but never attributed."""
    import re
    from typing import get_args

    from sugra_api_mcp.tools.agent import _KNOWN_RECIPES, MetricName, get_snapshot

    documented = re.search(r"recipe \(([^)]*)\)", get_snapshot.__doc__ or "", flags=re.S)
    assert documented is not None, "get_snapshot docstring no longer lists the recipes"
    snapshot_names = {name.strip() for name in documented.group(1).replace("\n", " ").split(",")}
    series_names = {f"timeseries.{metric}" for metric in get_args(MetricName)}
    assert len(series_names) == 4
    assert snapshot_names | series_names == set(_KNOWN_RECIPES)


def test_get_timeseries_envelope_keeps_its_recipe_version_on_the_span(monkeypatch) -> None:
    """The plane's real series envelope shape through the real extractor: the
    dimension must land, or every get_timeseries success span silently loses
    it after the deploy - the regression a verification pass caught in the
    first cut of the allowlist."""
    from sugra_api_mcp.tools.agent import _agent_result_attrs

    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("get_timeseries", result_attrs=_agent_result_attrs)
    async def fake_timeseries() -> dict:
        return {
            "schema_version": "1",
            "recipe_version": "timeseries.price@1",
            "status": "full",
            "data": {"points": [{"t": "2026-09-10", "v": 1.0}], "downsampled": False},
            "freshness": {"class": "computed", "stale": False},
            "billing": {"rate_limit_cost": 1, "downstream_calls": 1, "remaining": 40},
        }

    asyncio.run(fake_timeseries())

    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is True
    assert span.attributes["mcp.agent.recipe_version"] == "timeseries.price@1"
    assert span.attributes["mcp.agent.status"] == "full"
    _assert_span_is_clean(span, _AGENT_SUCCESS_ATTRS)


# ---- A cancelled call leaves a verdict on its span ----


async def _dispatch(coro_factory, timeout_s: float | None, sink: list | None = None):
    """Mirror SugraFastMCP.call_tool: the dispatch timeout and the tool run in
    ONE task, and the budget (timeout plus the cancellation count at entry)
    is published for the span while it runs, or nothing is published when
    timeout_s is None. `sink` receives the budget so a test can reach the
    timeout's own deadline."""
    if timeout_s is None:
        return await coro_factory()
    timeout = asyncio.timeout(timeout_s)
    task = asyncio.current_task()
    budget = observability.DispatchBudget(timeout, task.cancelling() if task is not None else 0)
    if sink is not None:
        sink.append(budget)
    token = observability.dispatch_budget.set(budget)
    try:
        async with timeout:
            return await coro_factory()
    finally:
        observability.dispatch_budget.reset(token)


def _assert_cancelled_verdict(span: _FakeSpan, code: str, *extra_attrs: str) -> None:
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == code
    assert isinstance(span.attributes["mcp.duration_ms"], int)
    assert "ERROR" in repr(getattr(span.status, "status_code", span.status))
    assert span.ended is True
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS | set(extra_attrs))


def test_a_call_cancelled_by_the_budget_records_deadline_exceeded(monkeypatch) -> None:
    """server.py bounds dispatch with asyncio.timeout, which CANCELS the task.
    CancelledError is a BaseException, so the wrapper's `except Exception`
    never saw it and the span ended with no mcp.success at all - 66 such spans
    in 90 days, and the allowlisted deadline_exceeded never once on a span.
    call_tool publishes the timeout itself; a cancellation the wrapper sees
    while that timeout reports expired IS the budget."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def slow_call(operation_id: str) -> dict:
        await asyncio.sleep(5)
        return {"data": []}

    with pytest.raises(TimeoutError):
        asyncio.run(_dispatch(lambda: slow_call(operation_id="quotes_symbol_price"), 0.05))

    span = tracer.spans[0]
    _assert_cancelled_verdict(span, "deadline_exceeded", "mcp.operation_id")
    assert span.attributes["mcp.operation_id"] == "quotes_symbol_price"


def test_the_budget_is_recognised_even_when_the_loop_clock_is_coarse(monkeypatch) -> None:
    """The event loop runs a timer up to one clock resolution EARLY (15.6 ms
    on Windows), so the budget can fire while loop.time() still reads before
    the deadline. Attribution therefore asks the timeout whether it fired and
    never compares clocks - a comparison filed this budget cancel as
    `cancelled`."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("get_timeseries")
    async def slow_series() -> dict:
        await asyncio.sleep(5)
        return {"status": "full"}

    async def run() -> None:
        asyncio.get_running_loop()._clock_resolution = 0.05  # the timer fires at once
        await _dispatch(slow_series, 0.03)

    with pytest.raises(TimeoutError):
        asyncio.run(run())

    _assert_cancelled_verdict(tracer.spans[0], "deadline_exceeded")


@pytest.mark.parametrize("timeout_s", [None, 10.0])
def test_a_cancellation_that_is_not_the_budget_records_cancelled(monkeypatch, timeout_s) -> None:
    """A cancellation that arrives with no timeout published, or under a
    timeout that has not fired, is a different fact - the client went away,
    the session shut down - and is filed as `cancelled` with the same
    duration and ERROR status. The exception is re-raised unchanged so
    cancellation semantics stay intact."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("get_snapshot")
    async def slow_snapshot() -> dict:
        await asyncio.sleep(5)
        return {"status": "full"}

    async def run() -> None:
        dispatch = asyncio.create_task(_dispatch(slow_snapshot, timeout_s))
        await asyncio.sleep(0.01)
        dispatch.cancel()
        await dispatch

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run())

    _assert_cancelled_verdict(tracer.spans[0], "cancelled")


def test_an_external_cancel_after_the_deadline_passed_is_still_cancelled(monkeypatch) -> None:
    """The loop is blocked past the published deadline, so the budget's timer
    is due but has NOT run; then an external cancel lands first. The clock
    says the deadline is past, the timeout says it never fired - and the
    timeout is right. A clock comparison filed this on the budget."""
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("resolve_entity")
    async def slow_resolve() -> dict:
        await asyncio.sleep(5)
        return {"status": "resolved"}

    async def run() -> None:
        dispatch = asyncio.create_task(_dispatch(slow_resolve, 0.03))
        await asyncio.sleep(0.01)
        time.sleep(0.06)  # blocks the loop: the deadline passes, the timer cannot run
        dispatch.cancel()
        await dispatch

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run())

    _assert_cancelled_verdict(tracer.spans[0], "cancelled")


async def _compete(dispatch_factory) -> tuple:
    """Arrange the competing case deterministically, with no sleeps to race:
    the dispatch task is inside the tool's sleep after one loop turn; the
    external cancel is queued with call_soon and the budget's timer is
    rescheduled to now, so in the NEXT turn the cancel runs first, then the
    timer, and only then the task resumes - carrying two cancellation
    requests and an expired budget (the earlier
    time.sleep arrangement failed under a 50 ms wakeup delay)."""
    sink: list = []
    dispatch = asyncio.create_task(dispatch_factory(sink))
    await asyncio.sleep(0)
    loop = asyncio.get_running_loop()
    loop.call_soon(dispatch.cancel, "external-owner")
    sink[0].timeout.reschedule(loop.time())
    try:
        await dispatch
    finally:
        assert sink[0].timeout.expired() is True
    return ()


def test_a_competing_external_cancel_in_the_same_loop_turn_is_cancelled(monkeypatch) -> None:
    """Both the budget's timer and an external cancel run before the tool
    resumes: the timeout reports expired, but the task carries TWO
    cancellation requests, and asyncio.Timeout then hands the CancelledError
    to the caller instead of raising TimeoutError. The span follows the same
    ownership rule the timeout applies and says cancelled - expired() alone
    proves the timer fired, not that it owns what propagates."""
    tracer = _install_fake_tracer(monkeypatch)
    seen: list = []

    async def slow_snapshot() -> dict:
        await asyncio.sleep(5)
        return {"status": "full"}

    wrapped = observability.trace_mcp_tool("get_snapshot")(_capturing(seen, slow_snapshot))

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_compete(lambda sink: _dispatch(wrapped, 10.0, sink)))

    assert len(seen) == 1
    assert seen[0].cancelling == 2, "both cancellation requests must reach the task before it resumes"
    _assert_cancelled_verdict(tracer.spans[0], "cancelled")


@pytest.mark.parametrize("code", ["deadline_exceeded", "cancelled"])
def test_cancellation_codes_are_allowlisted(code: str) -> None:
    assert code in observability._KNOWN_ERROR_CODES


# ---- The cancellation that leaves the wrapper is the one that entered it ----


class _Seen:
    """The CancelledError as delivered INSIDE the tool: the object, a SNAPSHOT
    of its args taken at that instant (so a later in-place change of the
    object's args cannot satisfy a comparison against itself),
    and the task's cancellation count at that instant."""

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc
        self.args = tuple(exc.args)
        task = asyncio.current_task()
        self.cancelling = task.cancelling() if task is not None else -1


def _capturing(seen: list, tool):
    """Wrap a coroutine function so the CancelledError delivered INSIDE the
    tool is recorded before it propagates."""

    async def inner(*args, **kwargs):
        try:
            return await tool(*args, **kwargs)
        except asyncio.CancelledError as exc:
            seen.append(_Seen(exc))
            raise

    return inner


def _assert_same_cancellation(outgoing: BaseException, seen: list) -> None:
    assert len(seen) == 1
    assert outgoing is seen[0].exc
    assert outgoing.args == seen[0].args


def test_the_re_raised_cancellation_is_the_same_object_with_its_reason(monkeypatch) -> None:
    """The wrapper promises to re-raise UNCHANGED. A bare `raise` keeps the
    exception object, so the reason handed to Task.cancel() reaches whoever
    awaits the task; `raise asyncio.CancelledError()` in its place passed
    every earlier test while replacing it with an empty one.
    """
    tracer = _install_fake_tracer(monkeypatch)
    seen: list = []

    async def slow_snapshot() -> dict:
        await asyncio.sleep(5)
        return {"status": "full"}

    wrapped = observability.trace_mcp_tool("get_snapshot")(_capturing(seen, slow_snapshot))

    async def run() -> None:
        task = asyncio.create_task(_dispatch(wrapped, 10.0))
        await asyncio.sleep(0)
        task.cancel("external-owner")
        await task

    with pytest.raises(asyncio.CancelledError) as info:
        asyncio.run(run())

    _assert_same_cancellation(info.value, seen)
    assert info.value.args == ("external-owner",)
    _assert_cancelled_verdict(tracer.spans[0], "cancelled")


def test_a_competing_cancellation_leaves_the_wrapper_as_the_object_that_entered(monkeypatch) -> None:
    """The competing case (the budget's timer and an external cancel in the
    same loop turn): whatever CancelledError the task delivers, the one that
    leaves the wrapper is that same object with the args it carried when it
    entered."""
    tracer = _install_fake_tracer(monkeypatch)
    seen: list = []

    async def slow_snapshot() -> dict:
        await asyncio.sleep(5)
        return {"status": "full"}

    wrapped = observability.trace_mcp_tool("get_snapshot")(_capturing(seen, slow_snapshot))

    with pytest.raises(asyncio.CancelledError) as info:
        asyncio.run(_compete(lambda sink: _dispatch(wrapped, 10.0, sink)))

    _assert_same_cancellation(info.value, seen)
    assert seen[0].cancelling == 2
    _assert_cancelled_verdict(tracer.spans[0], "cancelled")


@pytest.mark.parametrize("wrapped", [True, False], ids=["wrapped", "bare"])
def test_an_anyio_cancel_scope_behaves_the_same_through_the_wrapper(monkeypatch, wrapped: bool) -> None:
    """The MCP SDK runs every request inside an anyio CancelScope. Cancelling
    the scope cancels the host task; the CancelledError that leaves the
    wrapper is the object that entered it, with its args; and at exit the
    scope catches its own cancellation and uncancels the task. With the
    wrapper in the middle the scope reports cancelled_caught and the task's
    cancelling() count is back at zero, exactly as with the bare tool."""
    import anyio

    tracer = _install_fake_tracer(monkeypatch)
    seen: list = []
    outgoing: list = []

    async def slow() -> dict:
        await asyncio.sleep(5)
        return {"status": "full"}

    captured = _capturing(seen, slow)
    tool = observability.trace_mcp_tool("get_snapshot")(captured) if wrapped else captured
    scopes: list = []

    async def body() -> tuple[bool, int]:
        with anyio.CancelScope() as scope:
            scopes.append(scope)
            try:
                await tool()
            except asyncio.CancelledError as exc:
                outgoing.append(exc)
                raise
        task = asyncio.current_task()
        return scope.cancelled_caught, task.cancelling() if task is not None else -1

    async def run() -> tuple[bool, int]:
        task = asyncio.create_task(body())
        await asyncio.sleep(0)
        scopes[0].cancel()
        return await task

    caught, cancelling = asyncio.run(run())

    assert caught is True
    assert cancelling == 0
    assert len(outgoing) == 1
    _assert_same_cancellation(outgoing[0], seen)
    if wrapped:
        _assert_cancelled_verdict(tracer.spans[0], "cancelled")
    else:
        assert tracer.spans == []


# ---- The bound that refused a server_busy call reaches the span ----


_SCOPE_NAMES = (
    "tool_calls",
    "caller_tool_calls",
    "search",
    "caller_search",
    "shaping",
    "caller_shaping",
    "key_checks",
    "lane_recognised",
    "lane_other",
)
_BUSY_ATTRS = _FAILURE_ATTRS | {"mcp.busy.scope"}
_BUSY_HINT = "The server is at its concurrency limit. Retry in a few seconds."


class _StrSubclass(str):
    """A str that is not exactly a str: it must not pass as a scope name."""


# Values a payload could carry at "scope" that are not one of the known names:
# near misses, a joined list, free text, other scalar types, containers (a
# membership test on them would raise into the tool result) and a str subclass.
_NOT_A_SCOPE = [
    "everything",
    "Search",
    " search",
    "search ",
    "Shaping",
    " shaping",
    "caller_shaping ",
    "",
    "tool_calls,search",
    "user@example.com",
    3,
    None,
    True,
    b"search",
    ["search"],
    {"scope": "search"},
    _StrSubclass("search"),
]


def _busy_payload(scope: object) -> dict:
    return {"error": "server_busy", "scope": scope, "limit": 8, "elapsed_ms": 2000, "retry_hint": _BUSY_HINT}


@pytest.mark.parametrize("scope", _SCOPE_NAMES)
def test_a_returned_server_busy_keeps_its_scope_on_the_span(monkeypatch, scope: str) -> None:
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_search() -> dict:
        return _busy_payload(scope)

    assert asyncio.run(fake_search()) == _busy_payload(scope)
    span = tracer.spans[0]
    assert span.attributes["mcp.error.code"] == "server_busy"
    assert span.attributes["mcp.busy.scope"] == scope
    _assert_span_is_clean(span, _BUSY_ATTRS | _TOOL_ATTRS, "concurrency limit")


@pytest.mark.parametrize("scope", _NOT_A_SCOPE, ids=repr)
def test_a_returned_scope_outside_the_known_names_never_reaches_the_span(monkeypatch, scope: object) -> None:
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_search() -> dict:
        return _busy_payload(scope)

    assert asyncio.run(fake_search()) == _busy_payload(scope)
    span = tracer.spans[0]
    assert span.attributes["mcp.error.code"] == "server_busy"
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS, "concurrency limit", "everything", "user@example.com")


def test_a_returned_server_busy_without_a_scope_keeps_its_span(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("fetch_data")
    async def fake_fetch() -> dict:
        return {"error": "server_busy", "limit": 8}

    asyncio.run(fake_fetch())
    assert tracer.spans[0].attributes["mcp.error.code"] == "server_busy"
    _assert_span_is_clean(tracer.spans[0], _FAILURE_ATTRS | _TOOL_ATTRS)


@pytest.mark.parametrize(
    "payload",
    [
        {"error": "upstream_timeout", "scope": "search"},
        {"error": "query_too_long", "scope": "caller_search"},
        {"error": "Upstream text", "scope": "tool_calls", "status_code": 503},
        {"error": "server_busy", "data": [], "scope": "search"},
        {"results": [], "scope": "caller_tool_calls"},
    ],
    ids=["other-code", "query-too-long", "http-failure", "partial-envelope", "success"],
)
def test_only_a_server_busy_failure_carries_a_scope(monkeypatch, payload: dict) -> None:
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_tool() -> dict:
        return payload

    asyncio.run(fake_tool())
    assert "mcp.busy.scope" not in tracer.spans[0].attributes
    _assert_span_is_clean(tracer.spans[0], _FAILURE_ATTRS | _TOOL_ATTRS)


class _ScopeLookupRaises(dict):
    """A payload mapping whose "scope" lookup raises while every other key reads normally."""

    def get(self, key, default=None):
        if key == "scope":
            raise RuntimeError("scope lookup exploded")
        return super().get(key, default)


def test_a_payload_whose_scope_lookup_raises_still_reaches_the_caller(monkeypatch) -> None:
    """Reading the scope is telemetry, so it must never turn a returned payload
    into a raised exception."""
    tracer = _install_fake_tracer(monkeypatch)
    payload = _ScopeLookupRaises(error="server_busy", scope="search", limit=8)

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_search() -> dict:
        return payload

    assert asyncio.run(fake_search()) is payload
    span = tracer.spans[0]
    assert span.attributes["mcp.error.code"] == "server_busy"
    assert span.ended is True
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS, "exploded")


@pytest.mark.parametrize("scope", _SCOPE_NAMES)
def test_a_refused_admission_keeps_its_scope_on_the_span(monkeypatch, scope: str) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    observability.record_refused_call("call_endpoint", "server_busy", scope)
    span = tracer.spans[0]
    assert span.attributes == {
        "mcp.tool.name": "call_endpoint",
        "mcp.success": False,
        "mcp.error.code": "server_busy",
        "mcp.busy.scope": scope,
        "mcp.duration_ms": 0,
    }
    assert span.ended is True
    _assert_span_is_clean(span, _BUSY_ATTRS)


@pytest.mark.parametrize("scope", _NOT_A_SCOPE, ids=repr)
def test_a_refused_admission_drops_a_scope_outside_the_known_names(monkeypatch, scope: object) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    observability.record_refused_call("call_endpoint", "server_busy", scope)
    span = tracer.spans[0]
    assert span.attributes["mcp.error.code"] == "server_busy"
    assert span.ended is True
    _assert_span_is_clean(span, _FAILURE_ATTRS, "everything", "user@example.com")


def test_a_refused_admission_carries_a_scope_only_for_server_busy(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    observability.record_refused_call("call_endpoint", "query_too_long", "search")
    observability.record_refused_call("call_endpoint", "server_busy")
    assert [span.attributes.get("mcp.busy.scope") for span in tracer.spans] == [None, None]
    for span in tracer.spans:
        _assert_span_is_clean(span, _FAILURE_ATTRS)


def test_the_scope_allowlist_is_exactly_the_nine_bounds() -> None:
    assert frozenset(_SCOPE_NAMES) == observability._BUSY_SCOPES


def test_the_rate_limit_code_is_allowlisted() -> None:
    assert "rate_limited" in observability._KNOWN_ERROR_CODES
    assert observability._error_code_of(errors.rate_limited_error("key_minute", limit=9)) == "rate_limited"


@pytest.mark.parametrize("scope", ["key_minute", "key_day", "budget", "failed_checks"])
def test_a_returned_rate_limit_reaches_the_span_as_its_code_only(monkeypatch, scope: str) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    payload = errors.rate_limited_error(scope, limit=12345, retry_after=6789)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        return payload

    assert asyncio.run(fake_call()) is payload
    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == "rate_limited"
    # The limit's name and numbers and the hint stay with the caller.
    _assert_span_is_clean(
        span, _FAILURE_ATTRS | _TOOL_ATTRS, scope, "12345", "6789", "Too many requests"
    )


def test_a_rate_limit_scope_is_never_a_busy_scope(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        return {"error": "rate_limited", "scope": "search", "retry_after": 3}

    asyncio.run(fake_call())
    assert "mcp.busy.scope" not in tracer.spans[0].attributes
    observability.record_refused_call("call_endpoint", "rate_limited", "search")
    assert "mcp.busy.scope" not in tracer.spans[1].attributes


def test_the_projection_bound_code_is_allowlisted() -> None:
    assert "projection_too_large" in observability._KNOWN_ERROR_CODES
    assert observability._error_code_of({"error": "projection_too_large"}) == "projection_too_large"


def test_a_projection_refusal_reaches_the_span_without_its_text(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    payload = errors.projection_too_large_error("path_chars", 256, 300, 3, "quotes_symbol_price", 1)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_call() -> dict:
        return payload

    assert asyncio.run(fake_call()) is payload
    span = tracer.spans[0]
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == "projection_too_large"
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS, payload["hint"], "path_chars")


class _RaisingSpan(_FakeSpan):
    """An exporter that fails on every write: telemetry must still never break a result."""

    def set_attribute(self, key: str, value: object) -> None:
        raise RuntimeError("exporter died")

    def set_status(self, status) -> None:
        raise RuntimeError("exporter died")


class _RaisingTracer(_FakeTracer):
    def start_span(self, name: str) -> _FakeSpan:
        span = _RaisingSpan(name)
        self.spans.append(span)
        return span


def test_a_failing_exporter_keeps_a_returned_server_busy_result(monkeypatch) -> None:
    tracer = _RaisingTracer()
    monkeypatch.setattr(observability, "_TRACER", tracer)
    payload = _busy_payload("search")

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_search() -> dict:
        return payload

    assert asyncio.run(fake_search()) is payload
    assert [span.ended for span in tracer.spans] == [True]


def test_a_failing_exporter_never_breaks_a_refused_admission(monkeypatch) -> None:
    tracer = _RaisingTracer()
    monkeypatch.setattr(observability, "_TRACER", tracer)
    assert observability.record_refused_call("call_endpoint", "server_busy", "tool_calls") is None
    assert [span.ended for span in tracer.spans] == [True]


class _NotEqualRaises(str):
    """An error value that passes the allowlist lookup but raises on `!=`."""

    def __ne__(self, other: object) -> bool:
        raise RuntimeError("comparison exploded")


def test_an_error_value_with_its_own_comparison_cannot_raise_into_the_result(monkeypatch) -> None:
    """The interned allowlisted str is what later comparisons see, so
    a subclass that raises on != cannot explode into the tool result or drop
    mcp.busy.scope."""
    tracer = _install_fake_tracer(monkeypatch)
    payload = {"error": _NotEqualRaises("server_busy"), "scope": "search"}

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_search() -> dict:
        return payload

    assert asyncio.run(fake_search()) is payload
    span = tracer.spans[0]
    assert span.attributes["mcp.error.code"] == "server_busy"
    assert type(span.attributes["mcp.error.code"]) is str
    assert span.attributes["mcp.busy.scope"] == "search"
    assert span.ended is True


def test_a_scope_never_carries_over_to_a_later_span(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    payloads = iter([_busy_payload("caller_search"), {"error": "server_busy"}, _busy_payload("everything")])

    @observability.trace_mcp_tool("search_endpoints")
    async def fake_search() -> dict:
        return next(payloads)

    for _ in range(3):
        asyncio.run(fake_search())
    observability.record_refused_call("call_endpoint", "server_busy", "tool_calls")
    observability.record_refused_call("call_endpoint", "server_busy")
    observability.record_refused_call("call_endpoint", "server_busy", "everything")

    assert [span.attributes.get("mcp.busy.scope") for span in tracer.spans] == [
        "caller_search", None, None, "tool_calls", None, None,
    ]


# ---- How the call arrived, as fixed classes only ----


_CALLER_ATTRS = frozenset({
    "mcp.caller.transport",
    "mcp.caller.auth",
    "mcp.caller.host",
    "mcp.caller.ua_class",
    "mcp.caller.origin",
    "mcp.caller.client",
    "mcp.caller.client_version",
    "mcp.caller.session",
    "mcp.caller.net",
    "mcp.caller.platform",
})
_IDENTITY_ATTRS = frozenset({"enduser.pseudo.id", "enduser.id"})
_CALLER_SPAN_ATTRS = _CALLER_ATTRS | _IDENTITY_ATTRS

# The API's inbound-client classes (usage_clients.py).
_CLASS_VOCABULARY = frozenset({
    "chatgpt", "claude", "grok", "cursor", "openbb", "python", "curl", "node", "browser", "mcp", "playground", "other",
})
# The clientInfo name adds gemini, which no User-Agent class names, and the
# leading User-Agent token of an HTTP call no initialize names adds codex.
_CLIENT_VOCABULARY = _CLASS_VOCABULARY | {"gemini", "codex"}

_CALLER_VALUES: dict[str, frozenset[str]] = {
    "mcp.caller.transport": frozenset({"streamable_http", "local"}),
    "mcp.caller.auth": frozenset({"api_key", "oauth", "none", "local"}),
    "mcp.caller.host": frozenset({"app.sugra.ai", "mcp.sugra.ai", "loopback", "other"}),
    "mcp.caller.ua_class": _CLASS_VOCABULARY,
    "mcp.caller.origin": frozenset({"openai", "anthropic", "cursor", "none", "other"}),
    "mcp.caller.platform": frozenset({"openai", "anthropic", "cursor", "google", "xai", "custom"}),
    "mcp.caller.client": _CLIENT_VOCABULARY,
    "mcp.caller.net": frozenset({"loopback", "private"}),
}

_HTTP_SESSION_ID = "sess-test-id"
_HTTP_CALLER = "http:0123456789abcdef"
_HTTP_SESSION = hashlib.sha256(_HTTP_SESSION_ID.encode("utf-8")).hexdigest()[:16]

_EXPECTED_HTTP_ATTRS = {
    "mcp.caller.transport": "streamable_http",
    "mcp.caller.auth": "oauth",
    "mcp.caller.host": "mcp.sugra.ai",
    "mcp.caller.ua_class": "python",
    "mcp.caller.origin": "anthropic",
    "mcp.caller.client": "claude",
    "mcp.caller.client_version": "1.2.3",
    "mcp.caller.session": _HTTP_SESSION,
    "mcp.caller.net": "8.8.8.0/24",
}

_EXPECTED_HTTP_IDENTITY = {
    "enduser.pseudo.id": _HTTP_CALLER,
    "enduser.id": "7",
}


def _http_facts(**overrides: object) -> observability.CallerFacts:
    fields: dict[str, object] = {
        "transport": "streamable_http",
        "auth": "oauth",
        "host": "mcp.sugra.ai",
        "user_agent": "python-httpx/0.27.0",
        "origin": "https://claude.ai",
        "client_name": "claude-ai",
        "client_version": "1.2.3",
        "caller": _HTTP_CALLER,
        "user_id": 7,
        "session_id": _HTTP_SESSION_ID,
        "client_addr": "8.8.8.8",
        "x_real_ip": "8.8.8.8",
    }
    fields.update(overrides)
    return observability.CallerFacts(**fields)


def _caller_of(span: _FakeSpan) -> dict[str, object]:
    return {key: value for key, value in span.attributes.items() if key.startswith("mcp.caller.")}


class _FactsServer:
    """Stands in for sugra_api_mcp.server: returns fixed facts, or raises them."""

    def __init__(self, facts: object) -> None:
        self._facts = facts

    def current_caller_facts(self) -> object:
        if isinstance(self._facts, BaseException):
            raise self._facts
        return self._facts


def _install_facts(monkeypatch, facts: object) -> None:
    monkeypatch.setitem(sys.modules, "sugra_api_mcp.server", _FactsServer(facts))


@pytest.mark.parametrize(
    ("ua", "expected"),
    [
        ("sugra-playground/1", "playground"),
        ("sugra-api-mcp/0.8.0", "mcp"),
        ("Mozilla/5.0 (compatible; Claude-User/1.0)", "claude"),
        ("Mozilla/5.0 (compatible; ChatGPT-User/1.0; +https://openai.com)", "chatgpt"),
        ("Mozilla/5.0 (compatible; grok-agent/1.0; +https://x.ai)", "grok"),
        ("Cursor/0.50", "cursor"),
        ("OpenBB-SDK/4.0", "openbb"),
        ("python-requests/2.32.0", "python"),
        ("python-httpx/0.27.0", "python"),
        ("curl/8.5.0", "curl"),
        ("Wget/1.21", "curl"),
        ("axios/1.7.0", "node"),
        ("node", "node"),
        ("Node", "node"),
        (" node", "node"),
        ("node ", "node"),
        ("node/18.20.0", "node"),
        ("Node.js/18", "other"),
        ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) Chrome/126.0 Safari/537.36", "browser"),
        ("", "other"),
        (None, "other"),
        ("GuzzleHttp/7.8", "other"),
        ("Go-http-client/2.0", "other"),
    ],
)
def test_user_agent_classes_match_the_api_usage_mix(ua: object, expected: str) -> None:
    """The User-Agents the API's usage_clients tests use land in the same classes."""
    assert observability._text_class(ua, observability._UA_PATTERNS) == expected


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("claude-ai", "claude"),
        ("Claude Code", "claude"),
        ("openai-mcp", "chatgpt"),
        ("ChatGPT", "chatgpt"),
        ("cursor-vscode", "cursor"),
        ("grok", "grok"),
        ("connectors-manager", "grok"),
        ("Connectors-Manager", "grok"),
        ("my-connectors-manager", "other"),
        ("connectors-manager-v2", "other"),
        ("gemini-cli-mcp-client", "gemini"),
        ("antigravity-client", "gemini"),
        ("Google Antigravity", "gemini"),
        ("openbb-platform", "openbb"),
        ("sugra-playground", "playground"),
        ("sugra-api-mcp", "mcp"),
        ("mcp-inspector", "other"),
        ("", "other"),
    ],
)
def test_client_names_reduce_to_the_same_classes(name: str, expected: str) -> None:
    assert observability._text_class(name, observability._CLIENT_NAME_PATTERNS) == expected


def test_client_text_is_classified_only_up_to_its_bound() -> None:
    """Only the first _CALLER_TEXT_MAX characters are scanned, so a huge header costs a bounded scan."""
    bound = observability._CALLER_TEXT_MAX
    assert observability._text_class(" " * (bound - 5) + "curl/", observability._UA_PATTERNS) == "curl"
    assert observability._text_class(" " * (bound - 4) + "curl/", observability._UA_PATTERNS) == "other"


def test_host_and_origin_are_read_only_up_to_the_bound() -> None:
    bound = observability._CALLER_TEXT_MAX
    assert observability._host_class(" " * (bound - 12) + "app.sugra.ai") == "app.sugra.ai"
    assert observability._host_class(" " * bound + "app.sugra.ai") is None
    assert observability._origin_class(" " * (bound - 17) + "https://claude.ai") == "anthropic"
    assert observability._origin_class(" " * bound + "https://claude.ai") == "none"


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("app.sugra.ai", "app.sugra.ai"),
        ("MCP.SUGRA.AI", "mcp.sugra.ai"),
        ("mcp.sugra.ai:443", "mcp.sugra.ai"),
        ("127.0.0.1:8002", "loopback"),
        ("localhost", "loopback"),
        ("[::1]:8002", "loopback"),
        ("[::1]", "loopback"),
        ("[::1]:not-a-port", "other"),
        ("[::1]evil", "other"),
        ("[::1]:", "other"),
        ("[::1", "other"),
        ("[::1]:" + chr(0xFF18) * 4, "other"),  # fullwidth digits are not a bracketed port either
        ("evil.example", "other"),
        ("app.sugra.ai.evil.example", "other"),
        ("app.sugra.ai:4a3", "other"),
        ("app.sugra.ai:" + chr(0xFF14) * 2 + chr(0xFF13), "other"),  # fullwidth digits are not a port
        (" app.sugra.ai ", "app.sugra.ai"),
        ("", None),
        (None, None),
    ],
)
def test_the_host_is_one_of_four_classes(host: object, expected: str | None) -> None:
    assert observability._host_class(host) == expected


@pytest.mark.parametrize(
    ("origin", "expected"),
    [
        ("https://chatgpt.com", "openai"),
        ("https://chat.openai.com", "openai"),
        ("https://CLAUDE.ai", "anthropic"),
        (" https://claude.ai ", "anthropic"),
        ("https://app.cursor.sh", "cursor"),
        (None, "none"),
        ("", "none"),
        ("https://chatgpt.com.evil.example", "other"),
        ("http://chatgpt.com", "other"),
        ("null", "other"),
    ],
)
def test_the_origin_is_a_vendor_class(origin: object, expected: str) -> None:
    assert observability._origin_class(origin) == expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("1.2.3", "1.2.3"),
        ("0", "0"),
        ("10.20.30.40", "10.20.30.40"),
        ("1.2.3.4.5", None),
        ("1.2.3\n", None),
        ("1.2.3-beta", None),
        ("1.2.3-sugra_SECRET", None),
        (chr(0xFF19), None),  # a fullwidth digit is not an ASCII digit
        ("123456", None),
        ("1" * 24, None),
        ("", None),
        (None, None),
        (123, None),
    ],
)
def test_only_a_plain_version_is_kept(version: object, expected: str | None) -> None:
    assert observability._version_of(version) == expected


class _StrLookalike(str):
    """A str subclass: its text must not pass as client text."""


@pytest.mark.parametrize(
    "hostile",
    [
        "sugra_zz_SECRETKEY_0123456789",
        "user@example.com",
        "claude\r\nX-Injected: 1",
        "x" * 64_000,
        _StrLookalike("claude-ai"),
        b"claude-ai",
        None,
        12345,
        ["claude"],
    ],
    ids=["key", "email", "crlf", "64kb", "str-subclass", "bytes", "none", "int", "list"],
)
def test_caller_attributes_are_only_fixed_classes(hostile: object) -> None:
    attrs = observability._caller_attrs(
        _http_facts(
            host=hostile,
            user_agent=hostile,
            origin=hostile,
            client_name=hostile,
            client_version=hostile,
            caller=hostile,
            user_id=hostile,
            session_id=hostile,
            client_addr=hostile,
            x_real_ip=hostile,
        )
    )
    span = _FakeSpan("mcp.tool.call_endpoint")
    for key, value in attrs.items():
        span.set_attribute(key, value)
    _assert_span_is_clean(
        span, _CALLER_SPAN_ATTRS, "sugra_zz_SECRETKEY", "user@example.com", "X-Injected", "xxxxxxxx"
    )
    for key, value in attrs.items():
        if key in _CALLER_VALUES:
            assert value in _CALLER_VALUES[key], f"{key}={value!r}"
    assert "mcp.caller.client_version" not in attrs
    assert "enduser.pseudo.id" not in attrs
    if type(hostile) is not int:
        assert "enduser.id" not in attrs
    if isinstance(hostile, str) and hostile:
        assert "mcp.caller.session" not in attrs or attrs["mcp.caller.session"] != hostile
        assert "mcp.caller.net" not in attrs or attrs["mcp.caller.net"] != hostile


def test_transport_and_auth_outside_their_sets_are_dropped() -> None:
    attrs = observability._caller_attrs(_http_facts(transport="carrier-pigeon", auth="password"))
    assert not {"mcp.caller.transport", "mcp.caller.auth", "mcp.caller.host", "mcp.caller.ua_class"} & set(attrs)
    local = observability._caller_attrs(
        observability.CallerFacts(transport="local", auth="local", host="app.sugra.ai", user_agent="curl/8.5.0")
    )
    assert local == {"mcp.caller.transport": "local", "mcp.caller.auth": "local"}


class _SliceRaises(str):
    """Client text whose slicing raises: the other caller attributes must survive it."""

    def __getitem__(self, key: object) -> str:
        raise RuntimeError("slice exploded")


def test_one_hostile_field_never_costs_the_other_caller_attributes() -> None:
    hostile = _SliceRaises("claude-ai")
    attrs = observability._caller_attrs(
        _http_facts(host=hostile, user_agent=hostile, origin=hostile, client_name=hostile)
    )
    assert attrs == {
        "mcp.caller.transport": "streamable_http",
        "mcp.caller.auth": "oauth",
        "mcp.caller.ua_class": "other",
        "mcp.caller.origin": "other",
        "mcp.caller.client": "other",
        "mcp.caller.client_version": "1.2.3",
        "mcp.caller.session": _HTTP_SESSION,
        "mcp.caller.net": "8.8.8.0/24",
        **_EXPECTED_HTTP_IDENTITY,
    }


def test_the_caller_vocabularies_are_exact() -> None:
    from sugra_api_mcp.config import DEFAULT_ALLOWED_ORIGINS

    assert frozenset(label for label, _ in observability._UA_PATTERNS) | {"other"} == _CLASS_VOCABULARY
    assert frozenset(label for label, _ in observability._CLIENT_NAME_PATTERNS) | {"other"} == _CLIENT_VOCABULARY - {
        "python", "curl", "node", "browser", "codex",
    }
    assert frozenset(observability._UA_CLIENT_TOKENS.values()) <= _CLIENT_VOCABULARY - {"other"}
    assert frozenset(observability._ORIGIN_CLASSES) == frozenset(DEFAULT_ALLOWED_ORIGINS)
    assert observability._ORIGIN_CLASSES == {
        "https://chatgpt.com": "openai",
        "https://chat.openai.com": "openai",
        "https://platform.openai.com": "openai",
        "https://claude.ai": "anthropic",
        "https://claude.com": "anthropic",
        "https://cursor.sh": "cursor",
        "https://app.cursor.sh": "cursor",
    }
    assert frozenset(observability._ORIGIN_CLASSES.values()) | {"none", "other"} == _CALLER_VALUES["mcp.caller.origin"]
    assert frozenset({"app.sugra.ai", "mcp.sugra.ai"}) == observability._CALLER_HOSTS
    assert _CALLER_VALUES["mcp.caller.transport"] == observability._CALLER_TRANSPORTS
    assert _CALLER_VALUES["mcp.caller.auth"] == observability._CALLER_AUTH_METHODS


def _pattern_table(patterns: tuple[tuple[str, re.Pattern[str]], ...]) -> list[tuple[str, str, bool]]:
    return [(label, pattern.pattern, bool(pattern.flags & re.IGNORECASE)) for label, pattern in patterns]


def test_the_client_tables_are_pinned_alternative_by_alternative() -> None:
    """One sample per class let an alternative, a case flag or the order change unseen.
    The User-Agent table is the API's usage_clients table: change both together."""
    assert _pattern_table(observability._UA_PATTERNS) == [
        ("playground", r"sugra-playground", True),
        ("mcp", r"sugra-api-mcp", True),
        ("claude", r"claude-user|claude-web|anthropic|claude\.ai", True),
        ("chatgpt", r"chatgpt-user|chatgpt", True),
        ("grok", r"grok-agent|\bxai\b", True),
        ("cursor", r"\bcursor\b", True),
        ("openbb", r"openbb", True),
        ("python", r"python-requests|python-httpx|aiohttp|httpx/", True),
        ("curl", r"\bcurl/|\bwget/|httpie/", True),
        ("node", r"\baxios/|node-fetch|\bundici\b|node/|(?:^|[\s;(])node(?:$|[\s;)])", True),
        ("browser", r"mozilla/|chrome/|safari/|firefox/|\bedg/", True),
    ]
    assert _pattern_table(observability._CLIENT_NAME_PATTERNS) == [
        ("playground", r"sugra-playground", True),
        ("mcp", r"sugra-api-mcp", True),
        ("claude", r"claude|anthropic", True),
        ("chatgpt", r"chatgpt|openai", True),
        ("grok", r"grok|\bxai\b|^connectors-manager$", True),
        ("gemini", r"gemini|antigravity", True),
        ("cursor", r"cursor", True),
        ("openbb", r"openbb", True),
    ]
    assert observability._UA_CLIENT_TOKENS == {
        "openai-mcp": "chatgpt",
        "codex-mcp-client": "codex",
        "claude-user": "claude",
        "claude-code": "claude",
        "grok-connectors-manager": "grok",
        "grok-cli": "grok",
    }


@pytest.mark.parametrize(
    ("ua", "expected"),
    [
        # The User-Agents the initialize record shows for each listed client.
        ("openai-mcp/1.0.0", ("chatgpt", "1.0.0")),
        ("openai-mcp/1.0.0 (Codex)", ("chatgpt", "1.0.0")),
        ("codex-mcp-client/0.50.0", ("codex", "0.50.0")),
        ("Claude-User", ("claude", None)),
        ("claude-code/2.1.3 (sdk-cli)", ("claude", "2.1.3")),
        ("grok-connectors-manager/0.1.0", ("grok", "0.1.0")),
        ("grok-cli/1.0.62", ("grok", "1.0.62")),
        # Case and surrounding space do not matter; the token is still matched whole.
        ("CODEX-MCP-CLIENT/0.50.0", ("codex", "0.50.0")),
        ("  codex-mcp-client/0.50.0  ", ("codex", "0.50.0")),
        # A version that is not plain is dropped, the client kept.
        ("codex-mcp-client/0.50.0-alpha.1", ("codex", None)),
        ("codex-mcp-client/sugra_SECRET", ("codex", None)),
        ("codex-mcp-client/", ("codex", None)),
        # Near misses, a token later in the header, and clients not listed name none.
        ("codex-mcp-client-2/0.50.0", (None, None)),
        ("my-codex-mcp-client/0.50.0", (None, None)),
        ("codex/0.50.0", (None, None)),
        ("Mozilla/5.0 (compatible; codex-mcp-client/0.50.0)", (None, None)),
        ("ChatGPT-User/1.0", (None, None)),
        ("gro" + chr(0x212A) + "-cli/1.0.62", (None, None)),  # a Kelvin sign lower-cases to k: ASCII only
        ("node", (None, None)),
        ("python-httpx/0.27.0", (None, None)),
        ("", (None, None)),
        ("   ", (None, None)),
        (None, (None, None)),
        (b"codex-mcp-client/0.50.0", (None, None)),
        (_StrLookalike("codex-mcp-client/0.50.0"), (None, None)),
    ],
)
def test_a_listed_user_agent_token_names_the_client(ua: object, expected: tuple[str | None, str | None]) -> None:
    assert observability._user_agent_client(ua) == expected


def test_the_user_agent_token_is_read_only_up_to_the_bound() -> None:
    bound = observability._CALLER_TEXT_MAX
    header = "codex-mcp-client/0.50.0"
    assert observability._user_agent_client(" " * (bound - len(header)) + header) == ("codex", "0.50.0")
    assert observability._user_agent_client(" " * (bound - len(header)) + header + " (x)") == ("codex", "0.50.0")
    # A token the bound cuts is not read: not as the name, not as the version.
    assert observability._user_agent_client(" " * (bound - len(header) + 1) + header) == (None, None)
    assert observability._user_agent_client(" " * bound + header) == (None, None)
    unlisted = "codex-mcp-client-2/0.50.0"
    assert observability._user_agent_client(" " * (bound - len("codex-mcp-client")) + unlisted) == (None, None)
    bad_version = "codex-mcp-client/0.50.0x"
    assert observability._user_agent_client(" " * (bound - len(bad_version) + 1) + bad_version) == (None, None)
    assert observability._user_agent_client(" " * (bound - len(bad_version)) + bad_version) == ("codex", None)


def test_an_http_call_no_initialize_names_takes_its_client_from_the_user_agent() -> None:
    by_user_agent = observability._caller_attrs(
        _http_facts(client_name=None, client_version=None, user_agent="codex-mcp-client/0.50.0")
    )
    assert by_user_agent["mcp.caller.client"] == "codex"
    assert by_user_agent["mcp.caller.client_version"] == "0.50.0"
    # The User-Agent class stays the API usage mix's, which names no Codex.
    assert by_user_agent["mcp.caller.ua_class"] == "other"
    # An unlisted User-Agent names no client and no version, whatever else the facts hold.
    unlisted = observability._caller_attrs(
        _http_facts(client_name=None, client_version="9.9.9", user_agent="node")
    )
    assert "mcp.caller.client" not in unlisted
    assert "mcp.caller.client_version" not in unlisted


def test_an_initialize_name_wins_over_the_user_agent() -> None:
    attrs = observability._caller_attrs(_http_facts(user_agent="codex-mcp-client/0.50.0"))
    assert attrs["mcp.caller.client"] == "claude"
    assert attrs["mcp.caller.client_version"] == "1.2.3"


def test_a_local_call_never_reads_a_user_agent_for_its_client() -> None:
    attrs = observability._caller_attrs(
        observability.CallerFacts(transport="local", auth="local", user_agent="codex-mcp-client/0.50.0")
    )
    assert attrs == {"mcp.caller.transport": "local", "mcp.caller.auth": "local"}


def test_a_request_without_a_host_carries_no_host_class() -> None:
    attrs = observability._caller_attrs(_http_facts(host=None))
    assert "mcp.caller.host" not in attrs
    assert attrs["mcp.caller.ua_class"] == "python"


@pytest.mark.parametrize("outcome", ["success", "failure", "exception", "cancelled"])
def test_every_exit_of_a_traced_tool_carries_the_caller(monkeypatch, outcome: str) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts())

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_tool() -> dict:
        if outcome == "exception":
            raise ValueError("boom")
        if outcome == "cancelled":
            raise asyncio.CancelledError()
        return {"data": []} if outcome == "success" else {"error": "upstream_timeout"}

    if outcome in ("exception", "cancelled"):
        with pytest.raises((ValueError, asyncio.CancelledError)):
            asyncio.run(fake_tool())
    else:
        asyncio.run(fake_tool())
    assert _caller_of(tracer.spans[0]) == _EXPECTED_HTTP_ATTRS
    for key, value in _EXPECTED_HTTP_IDENTITY.items():
        assert tracer.spans[0].attributes[key] == value


def test_a_refused_call_carries_the_caller_of_its_request(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts(auth="api_key", host="app.sugra.ai", origin=None))
    observability.record_refused_call("call_endpoint", "server_busy", "caller_tool_calls")
    assert _caller_of(tracer.spans[0]) == {
        **_EXPECTED_HTTP_ATTRS,
        "mcp.caller.auth": "api_key",
        "mcp.caller.host": "app.sugra.ai",
        "mcp.caller.origin": "none",
    }
    assert tracer.spans[0].attributes["enduser.pseudo.id"] == _HTTP_CALLER
    assert "enduser.id" not in tracer.spans[0].attributes
    _assert_span_is_clean(tracer.spans[0], _FAILURE_ATTRS | {"mcp.busy.scope"} | _CALLER_SPAN_ATTRS)


class _FactsWhoseFieldRaises:
    """Facts whose field read raises something getattr with a default does not absorb."""

    @property
    def transport(self) -> str:
        raise RuntimeError("field exploded")


@pytest.mark.parametrize(
    "facts",
    [RuntimeError("provider exploded"), None, object(), _FactsWhoseFieldRaises()],
    ids=["raises", "none", "odd-object", "field-raises"],
)
def test_unreadable_facts_leave_the_result_and_add_no_caller(monkeypatch, facts: object) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, facts)

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_tool() -> dict:
        return {"data": [1]}

    assert asyncio.run(fake_tool()) == {"data": [1]}
    assert _caller_of(tracer.spans[0]) == {}


def test_without_the_server_module_no_caller_is_attached(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    monkeypatch.delitem(sys.modules, "sugra_api_mcp.server", raising=False)
    observability.record_refused_call("call_endpoint", "server_busy", "tool_calls")
    assert _caller_of(tracer.spans[0]) == {}


@pytest.mark.parametrize(
    ("caller", "expected"),
    [
        ("http:0123456789abcdef", "http:0123456789abcdef"),
        ("http:anonymous", "http:anonymous"),
        ("local", "local"),
        ("http:0123456789ABCDEF", None),
        ("http:0123456789abcde", None),
        ("sugra_zz_SECRETKEY_0123456789", None),
        ("http:" + "g" * 16, None),
        (None, None),
        (123, None),
        (_StrLookalike("local"), None),
    ],
)
def test_only_the_admission_name_becomes_user_id(caller: object, expected: str | None) -> None:
    assert observability._pseudo_id_of(caller) == expected


@pytest.mark.parametrize(
    ("auth", "user_id", "expected"),
    [
        ("oauth", 7, "7"),
        ("oauth", 1, "1"),
        ("oauth", 9_999_999_999, "9999999999"),
        ("oauth", 0, None),
        ("oauth", 10_000_000_000, None),
        ("oauth", True, None),
        ("oauth", "7", None),
        ("api_key", 7, None),
        ("local", 7, None),
        ("oauth", None, None),
    ],
)
def test_authenticated_user_id_is_oauth_only_and_decimal(auth: object, user_id: object, expected: str | None) -> None:
    assert observability._authenticated_id_of(auth, user_id) == expected


def test_the_session_id_is_hashed_and_never_copied() -> None:
    raw = "live-session-handle"
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    assert observability._session_digest(raw) == digest
    assert observability._session_digest(raw) != raw
    assert observability._session_digest("") is None
    assert observability._session_digest("x" * 257) is None
    assert observability._session_digest(_StrLookalike(raw)) is None
    assert observability._session_digest(None) is None


@pytest.mark.parametrize(
    ("addr", "real", "expected"),
    [
        ("8.8.8.8", "8.8.8.8", "8.8.8.0/24"),
        ("::ffff:8.8.8.8", "8.8.8.8", "8.8.8.0/24"),
        ("8.8.8.8", "::ffff:8.8.8.8", "8.8.8.0/24"),
        ("8.8.8.8", "8.8.8.9", None),
        ("1.1.1.1", "8.8.8.8", None),
        ("127.0.0.1", None, "loopback"),
        ("127.0.0.1", "127.0.0.1", "loopback"),
        ("::1", None, "loopback"),
        ("10.1.2.3", "10.1.2.3", "private"),
        ("192.168.1.10", "192.168.1.10", "private"),
        ("2606:4700:4700::1111", "2606:4700:4700::1111", "2606:4700:4700::/48"),
        ("not-an-ip", "not-an-ip", None),
        (None, "8.8.8.8", None),
        ("8.8.8.8", None, None),
        ("8.8.8.8", _StrLookalike("8.8.8.8"), None),
    ],
)
def test_the_network_is_coarse_and_checks_x_real_ip(addr: object, real: object, expected: str | None) -> None:
    assert observability._network_of(addr, real) == expected


def test_api_key_auth_never_carries_an_authenticated_user_id() -> None:
    attrs = observability._caller_attrs(_http_facts(auth="api_key", user_id=7))
    assert attrs["enduser.pseudo.id"] == _HTTP_CALLER
    assert "enduser.id" not in attrs


def test_oauth_span_carries_allowlisted_platform() -> None:
    attrs = observability._caller_attrs(_http_facts(platform="openai"))
    assert attrs["mcp.caller.platform"] == "openai"


def test_unknown_or_api_key_platform_is_omitted() -> None:
    assert "mcp.caller.platform" not in observability._caller_attrs(_http_facts(platform="not-a-vendor"))
    assert "mcp.caller.platform" not in observability._caller_attrs(
        _http_facts(auth="api_key", platform="openai")
    )


def test_the_azure_exporter_keeps_caller_attributes_as_custom_dimensions() -> None:
    """mcp.caller.* must reach customDimensions. The exporter drops the standard
    OpenTelemetry names (http.*, client.address, user_agent.original, enduser.*)
    from them, which is why the door attributes are mcp.caller.* and identity
    uses enduser.* so Azure fills user_Id / user_AuthenticatedId."""
    from azure.monitor.opentelemetry.exporter.export.trace._exporter import (
        _convert_span_to_envelope,
    )
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    span = provider.get_tracer("mcp-26.1.3.1").start_span("mcp.tool.call_endpoint")
    for key, value in {**_EXPECTED_HTTP_ATTRS, **_EXPECTED_HTTP_IDENTITY}.items():
        span.set_attribute(key, value)
    span.end()
    envelope = _convert_span_to_envelope(memory.get_finished_spans()[0])
    properties = envelope.data.base_data.properties or {}
    tags = envelope.tags or envelope.data.base_data.tags or {}
    assert {key: value for key, value in properties.items() if key.startswith("mcp.caller.")} == _EXPECTED_HTTP_ATTRS
    assert "enduser.pseudo.id" not in properties
    assert "enduser.id" not in properties
    assert tags.get("ai.user.id") == _HTTP_CALLER
    assert tags.get("ai.user.authUserId") == "7"
    assert envelope.data.base_data.type == "InProc"


# ---- Where a call ran, the request that carried it, its API requests ----


_REQUEST_ID = "0123456789abcdef0123456789abcdef"
# What a call that never reached its tool carries besides the caller: no
# mcp.tool.name when the name is not registered, and never an operation id.
_UNSTARTED_ATTRS = frozenset({"mcp.success", "mcp.error.code", "mcp.duration_ms"}) | _TOOL_ATTRS


def _assert_error_status(span: _FakeSpan) -> None:
    assert "ERROR" in repr(getattr(span.status, "status_code", span.status))


def test_a_name_no_tool_is_registered_under_leaves_an_unknown_span(monkeypatch) -> None:
    monkeypatch.delenv("CONTAINER_APP_REVISION", raising=False)
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts(request_id=_REQUEST_ID))

    observability.record_unstarted_call(None, "unknown_tool", 3)

    [span] = tracer.spans
    assert span.name == "mcp.tool.unknown"
    assert "mcp.tool.name" not in span.attributes
    assert {key: span.attributes[key] for key in _UNSTARTED_ATTRS | {"mcp.request.id"}} == {
        "mcp.success": False,
        "mcp.error.code": "unknown_tool",
        "mcp.duration_ms": 3,
        "mcp.api.requests": 0,
        "mcp.side": "vm",
        "mcp.request.id": _REQUEST_ID,
    }
    assert _caller_of(span) == _EXPECTED_HTTP_ATTRS
    _assert_error_status(span)
    assert span.ended is True
    _assert_span_is_clean(span, _UNSTARTED_ATTRS | {"mcp.request.id"} | _CALLER_SPAN_ATTRS)


def test_arguments_that_failed_validation_keep_the_registered_name(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts())

    observability.record_unstarted_call("call_endpoint", "invalid_arguments", 0)

    [span] = tracer.spans
    assert span.name == "mcp.tool.call_endpoint"
    assert span.attributes["mcp.tool.name"] == "call_endpoint"
    assert span.attributes["mcp.error.code"] == "invalid_arguments"
    assert span.attributes["mcp.api.requests"] == 0
    assert "mcp.request.id" not in span.attributes
    _assert_error_status(span)
    assert span.ended is True
    _assert_span_is_clean(span, _FAILURE_ATTRS | _TOOL_ATTRS | _CALLER_SPAN_ATTRS)


@pytest.mark.parametrize(
    ("tool_name", "code"), [(None, "unknown_tool"), ("call_endpoint", "invalid_arguments")]
)
def test_an_unstarted_key_call_leaves_no_span(monkeypatch, tool_name: str | None, code: str) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts(auth="api_key"))
    observability.record_unstarted_call(tool_name, code, 1)
    assert tracer.spans == []


def test_an_unstarted_call_names_only_an_allowlisted_code(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts())
    observability.record_unstarted_call(None, "Unknown tool: user@example.com", 1)
    assert tracer.spans == []


def test_an_unstarted_call_without_a_tracer_does_nothing(monkeypatch) -> None:
    _install_facts(monkeypatch, _http_facts())
    assert observability._TRACER is None
    assert observability.record_unstarted_call(None, "unknown_tool", 1) is None


def test_an_unstarted_call_without_caller_facts_still_leaves_its_span(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    monkeypatch.delitem(sys.modules, "sugra_api_mcp.server", raising=False)
    observability.record_unstarted_call(None, "unknown_tool", 1)
    [span] = tracer.spans
    assert _caller_of(span) == {}
    _assert_span_is_clean(span, _UNSTARTED_ATTRS)


def test_a_failing_exporter_still_ends_an_unstarted_span(monkeypatch) -> None:
    tracer = _RaisingTracer()
    monkeypatch.setattr(observability, "_TRACER", tracer)
    _install_facts(monkeypatch, _http_facts())
    assert observability.record_unstarted_call(None, "unknown_tool", 1) is None
    assert [span.ended for span in tracer.spans] == [True]


@pytest.mark.parametrize("code", ["unknown_tool", "invalid_arguments"])
def test_the_unstarted_call_codes_are_allowlisted(code: str) -> None:
    assert code in observability._KNOWN_ERROR_CODES


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (_REQUEST_ID, _REQUEST_ID),
        ("f" * 32, "f" * 32),
        (_REQUEST_ID.upper(), None),
        (_REQUEST_ID[:31], None),
        (_REQUEST_ID + "0", None),
        ("g" + _REQUEST_ID[1:], None),
        (" " + _REQUEST_ID, None),
        (_REQUEST_ID + "\n", None),
        ("01234567-89ab-cdef-0123-456789abcdef", None),
        (chr(0x0660) * 32, None),
        ("", None),
        (_StrLookalike(_REQUEST_ID), None),
        (_REQUEST_ID.encode("ascii"), None),
        (None, None),
        (0x0123456789ABCDEF0123456789ABCDEF, None),
    ],
)
def test_only_an_exact_request_id_is_kept(value: object, expected: str | None) -> None:
    assert observability.request_id_of(value) == expected


@pytest.mark.parametrize(
    ("request_id", "expected"),
    [(_REQUEST_ID, _REQUEST_ID), (_REQUEST_ID.upper(), None), ("req-SECRETREQID", None), (None, None)],
)
def test_a_tool_span_carries_the_request_id_only_when_it_is_exact(
    monkeypatch, request_id: object, expected: str | None
) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts(request_id=request_id))

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_tool() -> dict:
        return {"data": []}

    asyncio.run(fake_tool())
    span = tracer.spans[0]
    assert span.attributes.get("mcp.request.id") == expected
    _assert_span_is_clean(
        span, _BASE_ATTRS | _TOOL_ATTRS | {"mcp.request.id"} | _CALLER_SPAN_ATTRS, "SECRETREQID"
    )


@pytest.mark.parametrize(
    ("revision", "expected"),
    [
        (None, "vm"),
        ("", "vm"),
        ("   ", "vm"),
        ("sugra-mcp--r1", "sugra-mcp--r1"),
        (" sugra-mcp--r1 ", "sugra-mcp--r1"),
        ("0abc", "0abc"),
        ("a" * 128, "a" * 128),
        ("a" * 129, "unknown"),
        ("Sugra-MCP--R1", "unknown"),
        ("-sugra-mcp", "unknown"),
        ("sugra mcp", "unknown"),
        ("sugra_mcp", "unknown"),
        ("sugra-mcp\n--r1", "unknown"),
        ("token=abc123", "unknown"),
    ],
)
def test_the_side_is_the_revision_name_or_a_fixed_word(
    monkeypatch, revision: str | None, expected: str
) -> None:
    if revision is None:
        monkeypatch.delenv("CONTAINER_APP_REVISION", raising=False)
    else:
        monkeypatch.setenv("CONTAINER_APP_REVISION", revision)
    assert observability.process_side() == expected


def test_every_span_says_which_deployment_served_it(monkeypatch) -> None:
    monkeypatch.setenv("CONTAINER_APP_REVISION", "sugra-mcp--r7")
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts())

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_tool() -> dict:
        return {"data": []}

    asyncio.run(fake_tool())
    observability.record_unstarted_call(None, "unknown_tool", 0)
    assert [span.attributes["mcp.side"] for span in tracer.spans] == ["sugra-mcp--r7"] * 2


def test_an_oauth_call_that_made_no_api_request_reports_zero(monkeypatch) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts())

    @observability.trace_mcp_tool("list_toolsets")
    async def fake_tool() -> dict:
        return {"toolsets": []}

    asyncio.run(fake_tool())
    assert tracer.spans[0].attributes["mcp.api.requests"] == 0


@pytest.mark.parametrize("outcome", ["success", "failure", "exception", "cancelled"])
def test_a_key_call_that_made_no_api_request_leaves_no_span(monkeypatch, outcome: str) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts(auth="api_key"))

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_tool() -> dict:
        if outcome == "exception":
            raise ValueError("boom")
        if outcome == "cancelled":
            raise asyncio.CancelledError()
        return {"data": []} if outcome == "success" else {"error": "unknown_operation_id"}

    if outcome in ("exception", "cancelled"):
        with pytest.raises((ValueError, asyncio.CancelledError)):
            asyncio.run(fake_tool())
    else:
        asyncio.run(fake_tool())
    assert tracer.spans == []


def test_a_key_call_that_reached_the_api_leaves_one_span_dated_from_its_entry(monkeypatch) -> None:
    monkeypatch.delenv("CONTAINER_APP_REVISION", raising=False)
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts(auth="api_key", request_id=_REQUEST_ID))
    open_spans: list[int] = []

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_tool(operation_id: str) -> dict:
        observability.note_api_request()
        open_spans.append(len(tracer.spans))
        return {"data": []}

    before = time.time_ns()
    asyncio.run(fake_tool(operation_id="quotes_symbol_price"))
    after = time.time_ns()

    # Nothing opens while the call runs: the span is created at its exit.
    assert open_spans == [0]
    [span] = tracer.spans
    assert span.name == "mcp.tool.call_endpoint"
    assert span.start_time is not None and before <= span.start_time <= after
    assert span.attributes["mcp.success"] is True
    assert span.attributes["mcp.operation_id"] == "quotes_symbol_price"
    assert span.attributes["mcp.api.requests"] == 1
    assert span.attributes["mcp.side"] == "vm"
    assert span.attributes["mcp.request.id"] == _REQUEST_ID
    assert _caller_of(span) == {**_EXPECTED_HTTP_ATTRS, "mcp.caller.auth": "api_key"}
    assert span.attributes["enduser.pseudo.id"] == _HTTP_CALLER
    assert "enduser.id" not in span.attributes
    assert span.ended is True
    _assert_span_is_clean(
        span,
        _BASE_ATTRS | _TOOL_ATTRS | {"mcp.operation_id", "mcp.request.id"} | _CALLER_SPAN_ATTRS,
    )


@pytest.mark.parametrize(
    ("outcome", "code"),
    [
        ("http_401", "upstream_http_401"),
        ("http_503", "upstream_http_503"),
        ("timeout", "upstream_timeout"),
        ("exception", "exception"),
        ("cancelled", "cancelled"),
    ],
)
def test_a_key_call_that_failed_after_reaching_the_api_names_its_failure(
    monkeypatch, outcome: str, code: str
) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts(auth="api_key"))

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_tool() -> dict:
        observability.note_api_request()
        if outcome == "exception":
            raise ValueError(_API_TEXT)
        if outcome == "cancelled":
            raise asyncio.CancelledError()
        if outcome == "timeout":
            return {"error": "upstream_timeout", "reason": _API_TEXT, "status_code": None, "url": _API_URL}
        return _http_failure(int(outcome[5:]))

    if outcome in ("exception", "cancelled"):
        with pytest.raises((ValueError, asyncio.CancelledError)):
            asyncio.run(fake_tool())
    else:
        asyncio.run(fake_tool())
    [span] = tracer.spans
    assert span.attributes["mcp.success"] is False
    assert span.attributes["mcp.error.code"] == code
    assert span.attributes["mcp.api.requests"] == 1
    _assert_error_status(span)
    assert span.ended is True
    _assert_span_is_clean(
        span, _FAILURE_ATTRS | _TOOL_ATTRS | _CALLER_SPAN_ATTRS | {"mcp.exception.type"}, *_API_SENTINELS
    )


@pytest.mark.parametrize("auth", ["oauth", "api_key"])
def test_a_nested_tool_call_counts_its_requests_on_both_spans(monkeypatch, auth: str) -> None:
    tracer = _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts(auth=auth))

    @observability.trace_mcp_tool("call_endpoint")
    async def inner() -> dict:
        observability.note_api_request()
        observability.note_api_request()
        return {"data": []}

    @observability.trace_mcp_tool("fetch_data")
    async def outer() -> dict:
        observability.note_api_request()
        return await inner()

    asyncio.run(outer())
    assert {span.name: span.attributes["mcp.api.requests"] for span in tracer.spans} == {
        "mcp.tool.fetch_data": 3,
        "mcp.tool.call_endpoint": 2,
    }
    assert all(span.ended for span in tracer.spans)


@pytest.mark.parametrize("traced", [False, True], ids=["no-tracer", "tracer"])
def test_the_dispatch_learns_that_the_call_entered_and_what_it_sent(monkeypatch, traced: bool) -> None:
    if traced:
        _install_fake_tracer(monkeypatch)
    _install_facts(monkeypatch, _http_facts(auth="api_key"))

    @observability.trace_mcp_tool("call_endpoint")
    async def fake_tool() -> dict:
        observability.note_api_request()
        observability.note_api_request()
        return {"data": []}

    async def dispatch() -> tuple[bool, observability.ToolDispatch]:
        published = observability.ToolDispatch()
        previous = observability.tool_dispatch.set(published)
        try:
            entered_before = published.entered
            await fake_tool()
        finally:
            observability.tool_dispatch.reset(previous)
        return entered_before, published

    entered_before, published = asyncio.run(dispatch())
    assert entered_before is False
    assert published.entered is True
    assert published.api_requests == 2


def test_counting_a_request_outside_any_call_is_harmless() -> None:
    assert observability.tool_dispatch.get() is None
    assert observability._call_frame.get() is None
    assert observability.note_api_request() is None


def _fake_azure_monitor(monkeypatch, captured: dict) -> None:
    # setup_observability edits os.environ directly; these records let
    # monkeypatch put back whatever the process had before the test.
    monkeypatch.setenv("OTEL_SERVICE_NAME", "sugra-mcp")
    _unset_recorded(monkeypatch, "OTEL_RESOURCE_ATTRIBUTES")
    for name in observability._TRACE_OVERRIDE_VARS:
        monkeypatch.delenv(name, raising=False)

    def _fake_configure(**kwargs) -> None:
        captured.update(kwargs)
        captured["environment"] = {name: os.environ.get(name) for name in observability._TRACE_OVERRIDE_VARS}

    fake_module = types.ModuleType("azure.monitor.opentelemetry")
    fake_module.configure_azure_monitor = _fake_configure
    monkeypatch.setitem(sys.modules, "azure.monitor.opentelemetry", fake_module)
    fake_trace_mod = types.ModuleType("opentelemetry")
    fake_trace_mod.trace = types.SimpleNamespace(get_tracer=lambda _name: object())
    monkeypatch.setitem(sys.modules, "opentelemetry", fake_trace_mod)
    monkeypatch.setitem(sys.modules, "opentelemetry.trace", fake_trace_mod.trace)


def test_setup_exports_every_span(monkeypatch) -> None:
    monkeypatch.setenv(
        "APPLICATIONINSIGHTS_CONNECTION_STRING",
        "InstrumentationKey=00000000-0000-0000-0000-000000000000",
    )
    captured: dict = {}
    _fake_azure_monitor(monkeypatch, captured)
    assert observability.setup_observability() is True
    assert captured["sampling_ratio"] == 1.0


def test_setup_removes_trace_overrides_and_names_only_the_variable(monkeypatch, caplog) -> None:
    monkeypatch.setenv(
        "APPLICATIONINSIGHTS_CONNECTION_STRING",
        "InstrumentationKey=00000000-0000-0000-0000-000000000000",
    )
    values = {
        "OTEL_TRACES_EXPORTER": "none-SENTINEL-ONE",
        "OTEL_TRACES_SAMPLER": "traceidratio-SENTINEL-TWO",
        "OTEL_TRACES_SAMPLER_ARG": "0.01-SENTINEL-THREE",
    }
    captured: dict = {}
    _fake_azure_monitor(monkeypatch, captured)
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    with caplog.at_level(logging.WARNING, logger="sugra_mcp.observability"):
        assert observability.setup_observability() is True

    assert captured["environment"] == dict.fromkeys(values)
    assert not set(values) & set(os.environ)
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == "sugra_mcp.observability" and record.levelno == logging.WARNING
    ]
    assert warnings == [f"{name} is set; removed so that every tool span is exported." for name in values]
    assert "SENTINEL" not in caplog.text


class _Provider:
    """A telemetry provider whose flush is recorded, and may fail or hang."""

    def __init__(
        self, name: str, calls: list, *, fail: bool = False, hang: threading.Event | None = None
    ) -> None:
        self.name = name
        self.calls = calls
        self.fail = fail
        self.hang = hang

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        self.calls.append((self.name, timeout_millis))
        if self.fail:
            raise RuntimeError("exporter died")
        if self.hang is not None:
            self.hang.wait(10)
        return True


def _install_providers(monkeypatch, logs: object, spans: object, metrics: object) -> None:
    import opentelemetry._logs
    import opentelemetry.metrics
    import opentelemetry.trace

    monkeypatch.setattr(opentelemetry._logs, "get_logger_provider", lambda: logs)
    monkeypatch.setattr(opentelemetry.trace, "get_tracer_provider", lambda: spans)
    monkeypatch.setattr(opentelemetry.metrics, "get_meter_provider", lambda: metrics)


def _wait_for_flush_thread() -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and any(
        thread.name == "sugra-telemetry-flush" for thread in threading.enumerate()
    ):
        time.sleep(0.01)


def test_flush_telemetry_flushes_logs_then_spans_then_metrics(monkeypatch) -> None:
    calls: list = []
    _install_providers(
        monkeypatch, _Provider("logs", calls), _Provider("spans", calls), _Provider("metrics", calls)
    )
    assert observability.flush_telemetry(5.0) is True
    assert [name for name, _ in calls] == ["logs", "spans", "metrics"]
    assert all(0 < timeout <= 5000 for _, timeout in calls)


def test_flush_telemetry_keeps_going_past_a_provider_that_fails(monkeypatch) -> None:
    calls: list = []
    _install_providers(monkeypatch, _Provider("logs", calls, fail=True), _Provider("spans", calls), object())
    assert observability.flush_telemetry(5.0) is True
    assert [name for name, _ in calls] == ["logs", "spans"]


def test_flush_telemetry_gives_up_on_a_provider_that_hangs(monkeypatch) -> None:
    calls: list = []
    release = threading.Event()
    _install_providers(
        monkeypatch,
        _Provider("logs", calls, hang=release),
        _Provider("spans", calls),
        _Provider("metrics", calls),
    )
    started = time.monotonic()
    try:
        assert observability.flush_telemetry(0.2) is False
        assert time.monotonic() - started < 2.0
    finally:
        release.set()
        _wait_for_flush_thread()
    # Once the time is spent, the providers after the one that hung are skipped.
    assert all(name == "logs" for name, _ in calls)


def test_flush_telemetry_is_a_no_op_without_the_sdk(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "opentelemetry._logs", None)
    assert observability.flush_telemetry(1.0) is True


def test_the_azure_exporter_keeps_placement_attributes_as_custom_dimensions() -> None:
    from azure.monitor.opentelemetry.exporter.export.trace._exporter import (
        _convert_span_to_envelope,
    )
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    memory = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(memory))
    span = provider.get_tracer("sugra_mcp.tools").start_span("mcp.tool.call_endpoint")
    span.set_attribute("mcp.side", "sugra-mcp--r7")
    span.set_attribute("mcp.api.requests", 2)
    span.set_attribute("mcp.request.id", _REQUEST_ID)
    span.end()
    envelope = _convert_span_to_envelope(memory.get_finished_spans()[0])
    properties = envelope.data.base_data.properties or {}
    assert properties["mcp.side"] == "sugra-mcp--r7"
    assert properties["mcp.api.requests"] == "2"
    assert properties["mcp.request.id"] == _REQUEST_ID
