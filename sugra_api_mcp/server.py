"""FastMCP server instance, tool annotation helper, and shared client accessor."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, Icon, TextContent, ToolAnnotations
from mcp.types import Tool as MCPTool

from . import __version__, gate, limits, observability
from .client import SugraClient, close_shared_pools
from .config import (
    MISSING_API_KEY_HINT,
    UNUSABLE_API_KEY_HINT,
    Config,
    caller_address,
    caller_host,
    load_allowed_origins,
    load_config,
)
from .errors import is_error_payload

api_key_ctx: ContextVar[str | None] = ContextVar("sugra_api_key", default=None)

OAUTH_SCOPES = ["sugra:read", "offline_access"]

OAUTH_SECURITY_SCHEMES: list[dict[str, Any]] = [
    {"type": "oauth2", "scopes": OAUTH_SCOPES},
]

WEBSITE_URL = "https://sugra.ai"

# Brand icons for the initialize response, served from our own host so MCP
# clients can fetch them without authentication.
SERVER_ICONS: list[Icon] = [
    Icon(
        src="https://app.sugra.ai/images/brand/sugra-app-icon-192.png",
        mimeType="image/png",
        sizes=["192x192"],
    ),
    Icon(
        src="https://app.sugra.ai/images/brand/sugra-app-icon-512.png",
        mimeType="image/png",
        sizes=["512x512"],
    ),
]

READ_ONLY_TOOL = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=True,
)


# MCP Apps (SEP-1865, extension io.modelcontextprotocol/ui): the one tool
# that may render an interactive widget. Its template declaration is attached
# in SugraFastMCP.list_tools via _meta.ui.resourceUri (spec section "Resource
# Discovery"; the flat "ui/resourceUri" key is deprecated). The
# widget is opt-in, so nothing is attached unless tools/widgets.py registered
# the template on the server and linked it with link_ui_template.
UI_TEMPLATE_TOOL = "call_endpoint"


def _oauth_security_schemes() -> list[dict[str, Any]]:
    return deepcopy(OAUTH_SECURITY_SCHEMES)


def _with_oauth_security(tool: MCPTool) -> MCPTool:
    payload = tool.model_dump(by_alias=True, exclude_none=True)
    payload["securitySchemes"] = _oauth_security_schemes()
    meta = dict(payload.get("_meta") or {})
    meta["securitySchemes"] = _oauth_security_schemes()
    payload["_meta"] = meta
    return MCPTool.model_validate(payload)


def _with_ui_template(tool: MCPTool, resource_uri: str | None) -> MCPTool:
    """Attach the MCP Apps template declaration (SEP-1865 "Resource Discovery").

    Only UI_TEMPLATE_TOOL renders a widget, and only when the server has a
    linked template (resource_uri is not None): _meta.ui.resourceUri then
    points at the ui:// template resource registered on that same server.
    """
    if resource_uri is None or tool.name != UI_TEMPLATE_TOOL:
        return tool
    payload = tool.model_dump(by_alias=True, exclude_none=True)
    meta = dict(payload.get("_meta") or {})
    meta["ui"] = {"resourceUri": resource_uri}
    payload["_meta"] = meta
    return MCPTool.model_validate(payload)


class SugraFastMCP(FastMCP):
    """FastMCP with OAuth tool metadata and the opt-in SEP-1865 UI template meta.

    Also pins serverInfo.version to the package version: FastMCP never
    forwards a version to the lowlevel server, whose initialize response then
    falls back to the MCP SDK version instead of ours.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._mcp_server.version = __version__
        # The ui:// template UI_TEMPLATE_TOOL declares, or None.
        # None until link_ui_template runs, so by default no tool carries
        # _meta.ui.
        self._ui_template_uri: str | None = None

    def link_ui_template(self, resource_uri: str) -> None:
        """Declare resource_uri as the MCP Apps template of UI_TEMPLATE_TOOL.

        The one caller is tools/widgets.py register_ui_widgets,
        right after it registered that resource here. list_tools never reads
        the environment; it attaches only what was linked, so the tool
        declaration and resources/list cannot disagree. A URI that is not a
        resource of this server is refused, so a tool can never point at a
        template the server does not serve.
        """
        listed = {str(resource.uri) for resource in self._resource_manager.list_resources()}
        if resource_uri not in listed:
            raise ValueError(f"cannot link unregistered UI template: {resource_uri}")
        self._ui_template_uri = resource_uri

    async def list_tools(self) -> list[MCPTool]:
        """The tools/list answer of the requesting client's profile.

        The profile is noted on the request's gate record, so the demand line
        of this tools/list carries the digest of the set this answer is.
        """
        profile = client_profile()
        record = gate.current_record()
        if record is not None:
            record.served_profile = profile
        return await self.list_tools_for(profile)

    async def list_tools_for(self, profile: str) -> list[MCPTool]:
        """The tools/list answer of a client profile (client_profile)."""
        template_uri = self._ui_template_uri
        tools = await super().list_tools()
        if profile == CHATGPT_PROFILE:
            from .tools.typed import typed_tool_listing

            tools = [
                *(
                    _with_chatgpt_description(tool)
                    for tool in tools
                    if tool.name not in CHATGPT_UNLISTED_TOOLS
                ),
                *(
                    tool
                    for tool in typed_tool_listing()
                    if tool.name not in CHATGPT_UNLISTED_TYPED_TOOLS
                ),
            ]
        return [_with_ui_template(_with_oauth_security(tool), template_uri) for tool in tools]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
        """Count the call on its request's gate record, then admit and dispatch it.

        Publishes a ToolDispatch for the duration of the call, which the tool's
        span marks as entered and get_client fills with the number of Sugra API
        requests. The call's outcome, duration and that number go to the gate
        record of the request that carried it, when there is one (gate.py).
        """
        record = gate.current_record()
        dispatch = observability.ToolDispatch()
        gate_call = record.call_started(dispatch) if record is not None else None
        previous_dispatch = observability.tool_dispatch.set(dispatch)
        outcome = gate.FAILED
        # With the limits on, the request carries an admission that settles the
        # call's charge and learns from how the call ended, however it ended;
        # off, there is none.
        admission = limits.current_admission()
        # The call's own charge: made here, carried by this frame, settled in the
        # finally below and nowhere else, so concurrent calls never share one.
        held = None
        try:
            limit_refusal = None
            if admission is not None:
                charge = admission.before_call(_dispatching_http_request()[1])
                held, limit_refusal = charge.held, charge.refusal
            result = await self._admitted_call_tool(name, arguments, dispatch, limit_refusal)
            outcome = gate.outcome_of(result)
            return result
        finally:
            observability.tool_dispatch.reset(previous_dispatch)
            if admission is not None:
                admission.after_call(held, outcome, dispatch.api_requests)
            if record is not None and gate_call is not None:
                record.call_finished(gate_call, outcome)

    async def _admitted_call_tool(
        self,
        name: str,
        arguments: dict[str, Any],
        dispatch: observability.ToolDispatch,
        refusal: dict[str, Any] | None = None,
    ) -> Any:
        """Refuse a call past the request limits (refusal, already decided) or the in-flight caps with server_busy.

        Admission and release go through the module-level counters under their
        lock (see MAX_IN_FLIGHT_TOOL_CALLS), so every server instance in the
        process shares them, and one caller holds at most its own share.
        """
        caller = current_caller()
        if refusal is None:
            refusal = _admit_tool_call(caller)
        if refusal is not None:
            # The refused call never reaches its tool, so the tool's span never
            # starts; record one here, for registered and typed names only.
            if self._tool_manager.get_tool(name) is not None or _is_typed_tool(name):
                observability.record_refused_call(name, refusal["error"], refusal.get("scope"))
            return CallToolResult(
                isError=True,
                content=[TextContent(type="text", text=json.dumps(refusal))],
                structuredContent=refusal,
            )
        started = time.perf_counter()
        try:
            return await self._call_tool_in_budget(name, arguments)
        except ToolError:
            if not dispatch.entered:
                # The SDK refused the call before its tool ran: a name no tool
                # is registered under, or arguments that failed validation.
                # The tool's span never starts, so record one here; a name
                # that is not registered is never attached.
                tool = self._tool_manager.get_tool(name)
                observability.record_unstarted_call(
                    tool.name if tool is not None else None,
                    "invalid_arguments" if tool is not None else "unknown_tool",
                    int((time.perf_counter() - started) * 1000),
                )
            raise
        finally:
            _release_tool_call(caller)

    async def _call_tool_in_budget(self, name: str, arguments: dict[str, Any]) -> Any:
        """Report a failed tool call as a protocol-level error.

        Tools return their failures as structured payloads instead of raising,
        which the SDK cannot distinguish from data: anything returned becomes
        `isError=false`, and only a raised exception sets the flag - at the cost
        of discarding the payload and, for an exception with no message, saying
        nothing at all. Agents were left to notice the failure by inspecting the
        body, and clients that branch on the protocol flag never saw one.

        Returning a CallToolResult keeps both halves: the SDK passes it through
        untouched, so the flag is set AND the explanation survives.

        The text block is rebuilt from the same payload so it cannot be empty,
        which is the whole reason failures are returned instead of raised.
        Nothing is lost: every tool declares a dict result, so the block being
        replaced is the JSON rendering of that same dict.
        """
        # ONE end-to-end budget for the whole call.
        # Without it, a wedged upstream held the session past every client's
        # read timeout and the typed envelope never reached the agent; the
        # asyncio scope also CANCELS the outbound request instead of letting
        # it complete server-side after the caller has given up.
        # The budget is the tool's own, and auth is bounded separately.
        #
        # This used to subtract the auth leg, read from a ContextVar stamped by
        # AuthMiddleware. That subtraction was unsound on the streamable-HTTP
        # transport and took the hosted gateway down for three weeks. The SDK
        # starts the per-session server loop with task_group.start() from
        # INSIDE the request that creates the session, so the loop inherits
        # that request's contextvars; every later dispatch on the session read
        # the stamp of the request that OPENED it. Past one budget of session
        # age, every tool call was refused before dispatch, for good.
        #
        # The transport offers no way to route a value from the POST that
        # carries a tools/call to the dispatch that serves it: what is visible
        # here is always the session-creating request's stamp and never this
        # call's. An unattributable clock cannot shorten a budget, so it no
        # longer does. Auth keeps its own bound - AuthMiddleware runs
        # resolve() under min(AUTH_BUDGET_SECONDS, total) - which makes the
        # end-to-end worst case total + AUTH_BUDGET_SECONDS, and only on a
        # cold auth: a warm session resolves against the 60s access cache and
        # the 300s key cache. That bound is stated rather than guessed at.
        total = load_config(require_api_key=False).tool_deadline
        started = time.monotonic()
        deadline = total
        # Publish the timeout that bounds this dispatch, with the
        # task's cancellation count at entry, so the tool's span can ask
        # whether the budget owns a cancellation and name it deadline_exceeded
        # instead of a bare cancelled (the timeout's own state, never a clock
        # comparison - see observability.DispatchBudget for the ways a clock
        # or expired() alone misfile). Set and reset around ONE dispatch on
        # this task: it never inherits across calls the way the ambient stamp
        # did. Reached through the module attribute, not a from-import: the
        # wrapper reads the SAME attribute by name at call time, so the two
        # cannot bind to different objects (a module reload in the test suite
        # did exactly that).
        dispatch = asyncio.timeout(deadline)
        task = asyncio.current_task()
        budget_token = observability.dispatch_budget.set(
            observability.DispatchBudget(dispatch, task.cancelling() if task is not None else 0)
        )
        try:
            async with dispatch:
                if self._tool_manager.get_tool(name) is None and _is_typed_tool(name):
                    from .tools.typed import call_typed_tool

                    result = await call_typed_tool(name, arguments)
                else:
                    result = await super().call_tool(name, arguments)
        except TimeoutError:
            payload = {
                "error": "deadline_exceeded",
                "message": (
                    f"Tool call exceeded its {deadline:.0f}s dispatch budget "
                    "and was cancelled server-side."
                ),
                "tool": name,
                "deadline_s": deadline,
                "elapsed_ms": int((time.monotonic() - started) * 1000),
                "retry_hint": (
                    "Retry once; if it repeats, narrow the request "
                    "(fewer points, tighter filters)."
                ),
            }
            return CallToolResult(
                isError=True,
                content=[TextContent(type="text", text=json.dumps(payload))],
                structuredContent=payload,
            )
        finally:
            observability.dispatch_budget.reset(budget_token)

        # Tools declaring a dict return arrive as (content, structured); the
        # bare forms are accepted so this cannot depend on that detail.
        if isinstance(result, tuple) and len(result) == 2:
            _content, structured = result
        elif isinstance(result, dict):
            structured = result
        else:
            return result

        if not is_error_payload(structured):
            return result

        return CallToolResult(
            isError=True,
            content=[TextContent(type="text", text=json.dumps(structured, indent=2, default=str))],
            structuredContent=structured,
        )


# At most MAX_IN_FLIGHT_TOOL_CALLS tool calls run at once in this
# process, across every server instance, and at most MAX_IN_FLIGHT_PER_CALLER of
# them for any one caller (current_caller), so no one API key can take every slot. Thirty
# days of hosted telemetry (21,840 calls) peaked at 6 concurrent calls, so both
# caps sit above real traffic and only stop a flood from piling up unbounded
# work. The lock keeps admission and release atomic even when calls arrive from
# more than one event loop thread.
MAX_IN_FLIGHT_TOOL_CALLS = 32
MAX_IN_FLIGHT_PER_CALLER = 16
_in_flight_lock = threading.Lock()
_in_flight_tool_calls = 0
_in_flight_by_caller: dict[str, int] = {}


def current_caller() -> str:
    """A stable name for the principal behind the tool call being dispatched.

    On the HTTP transport it is "http:" and a short SHA-256 digest of the API key
    the carrying request resolved to, so the name never contains the key. A
    `sugra_` bearer is its own key; an OAuth token resolves to the account's
    primary API key (auth.py), so every OAuth session of one account is one
    caller and a token refresh keeps the name. A request that carried no
    credential is "http:anonymous". Outside HTTP (stdio and in-process callers)
    every call is "local".
    """
    is_http_request, request_key = _dispatching_http_request()
    if request_key:
        return "http:" + hashlib.sha256(request_key.encode("utf-8")).hexdigest()[:16]
    if is_http_request or http_transport_ctx.get():
        return "http:anonymous"
    return "local"


def in_flight_tool_calls(caller: str | None = None) -> int:
    """Tool calls admitted and not yet finished; given a caller, only that caller's."""
    with _in_flight_lock:
        if caller is None:
            return _in_flight_tool_calls
        return _in_flight_by_caller.get(caller, 0)


def _admit_tool_call(caller: str) -> dict[str, Any] | None:
    """Count one call in for caller: None when admitted, else the server_busy payload."""
    global _in_flight_tool_calls
    from .errors import server_busy_error

    with _in_flight_lock:
        if _in_flight_tool_calls >= MAX_IN_FLIGHT_TOOL_CALLS:
            return server_busy_error("tool_calls", MAX_IN_FLIGHT_TOOL_CALLS)
        held = _in_flight_by_caller.get(caller, 0)
        if held >= MAX_IN_FLIGHT_PER_CALLER:
            return server_busy_error("caller_tool_calls", MAX_IN_FLIGHT_PER_CALLER)
        _in_flight_tool_calls += 1
        _in_flight_by_caller[caller] = held + 1
        return None


def _release_tool_call(caller: str) -> None:
    global _in_flight_tool_calls
    with _in_flight_lock:
        _in_flight_tool_calls -= 1
        held = _in_flight_by_caller.get(caller, 0) - 1
        if held > 0:
            _in_flight_by_caller[caller] = held
        else:
            _in_flight_by_caller.pop(caller, None)


# The client profiles tools/list serves. ChatGPT is listed the typed tools
# (tools/typed.py) in place of the generic catalog tools below; every other
# client gets the registered tools only.
DEFAULT_PROFILE = "default"
CHATGPT_PROFILE = "chatgpt"
# Registered tools a ChatGPT session is not listed: each typed tool runs one
# operation instead. They stay callable by name, as every registered tool is.
CHATGPT_UNLISTED_TOOLS = frozenset(
    {"search_endpoints", "describe_endpoint", "call_endpoint", "fetch_data"}
)
# Typed tools a ChatGPT session is not listed either: the news feed and the two
# news searches. They stay callable by name, and every other client still
# reaches their operations through call_endpoint.
CHATGPT_UNLISTED_TYPED_TOOLS = frozenset(
    {"get_latest_news", "search_news", "search_global_news_articles"}
)
# The sentence a ChatGPT session's listing drops from a registered tool's
# description, because it points at a tool that session is not listed.
CHATGPT_DROPPED_SENTENCES = {
    "list_toolsets": "Use the group names as the toolset filter on search_endpoints.",
    "list_sources": "Use the family names as the source filter on search_endpoints.",
}
# What ChatGPT's connector sends as initialize clientInfo.name, and the
# product token its User-Agent starts with.
CHATGPT_CLIENT_NAME = "openai-mcp"


def _with_chatgpt_description(tool: MCPTool) -> MCPTool:
    sentence = CHATGPT_DROPPED_SENTENCES.get(tool.name)
    if sentence is None or tool.description is None:
        return tool
    # The sentence opens its docstring line, so dropping it with the space that
    # follows leaves the rest of the registered layout as it is.
    description = tool.description.replace(sentence + " ", "", 1)
    return tool.model_copy(update={"description": description})


def client_profile() -> str:
    """The profile of the client the current MCP request came from.

    The session's initialize clientInfo.name decides; a session without one
    (a stateless request) falls back to the request's User-Agent. Outside a
    request, the default profile.
    """
    from mcp.server.lowlevel.server import request_ctx

    try:
        context = request_ctx.get()
    except LookupError:
        return DEFAULT_PROFILE
    session = getattr(context, "session", None)
    client_info = getattr(getattr(session, "client_params", None), "clientInfo", None)
    name = getattr(client_info, "name", None)
    if isinstance(name, str) and name:
        return CHATGPT_PROFILE if name == CHATGPT_CLIENT_NAME else DEFAULT_PROFILE
    headers = getattr(getattr(context, "request", None), "headers", None)
    return user_agent_profile(headers.get("user-agent") if headers is not None else None)


def user_agent_profile(user_agent: str | None) -> str:
    """The client profile a User-Agent alone names."""
    if isinstance(user_agent, str) and user_agent.lower().startswith(CHATGPT_CLIENT_NAME):
        return CHATGPT_PROFILE
    return DEFAULT_PROFILE


def _is_typed_tool(name: str) -> bool:
    from .tools.typed import is_typed_tool

    return is_typed_tool(name)


def read_only(title: str) -> ToolAnnotations:
    """Tool annotations for a read-only Sugra API wrapper with a human-readable title.

    Gateway tools are safe to retry, do not mutate state, and pull from the
    open world through the Sugra API. The optional `title` surfaces in MCP
    client UIs as the display name distinct from the snake_case function name.
    """
    return ToolAnnotations(
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=True,
        title=title,
    )


def _build_transport_security() -> TransportSecuritySettings | None:
    """Build DNS rebinding protection settings from SUGRA_MCP_ALLOWED_HOSTS.

    When deployed behind a reverse proxy (e.g. nginx at app.sugra.ai), the Host
    header won't match the default localhost allowlist. Set the env var to a
    comma-separated list of public hostnames to allow.

    Browser-based MCP clients (ChatGPT Connectors UI) send an Origin header
    that the inner FastMCP middleware also validates against
    ``allowed_origins``. The outer Starlette CORS layer would otherwise let
    the preflight through only to have the actual request rejected with 403
    Invalid Origin from this inner layer, so the two allowlists must stay in
    sync.
    """
    raw = os.environ.get("SUGRA_MCP_ALLOWED_HOSTS", "").strip()
    if not raw:
        return None
    hosts = [h.strip() for h in raw.split(",") if h.strip()]

    cors_origins = load_allowed_origins()
    if cors_origins == ["*"]:
        # SUGRA_MCP_ALLOWED_ORIGINS=* asks both layers to allow any origin.
        # FastMCP's inner middleware does not understand "*" as a glob (only
        # exact match and ":*" port suffix), so we disable inner DNS rebinding
        # protection entirely. Host check is also lost; Bearer auth still
        # gates tool calls and the outer reverse proxy still constrains Host.
        # Intended for self-hosted or dev only.
        logging.getLogger("sugra_mcp.security").warning(
            "SUGRA_MCP_ALLOWED_ORIGINS=*: inner DNS rebinding protection "
            "disabled. Bearer auth still gates tool calls, but the hosted MCP "
            "endpoint becomes browser-reachable from any origin. Use only for "
            "self-hosted or dev environments."
        )
        return TransportSecuritySettings(enable_dns_rebinding_protection=False)

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[*hosts, "127.0.0.1:*", "localhost:*", "[::1]:*"],
        allowed_origins=[
            *[f"https://{h}" for h in hosts],
            *cors_origins,
            "http://127.0.0.1:*",
            "http://localhost:*",
            "http://[::1]:*",
        ],
    )


# Streamable HTTP is stateless: every POST is answered on its own, the server
# holds no session between requests and sends no Mcp-Session-Id, and an
# Mcp-Session-Id a client still sends is ignored. So a request without one
# (ChatGPT sends some) is served, no session can expire or be lost to a
# restart, and no cap on open sessions refuses a client. Without a session
# the client profile comes from the User-Agent (client_profile). GET and
# DELETE get 405 (web.PostOnlyMiddleware): there is no stream to open and no
# session to end. A request body over MAX_REQUEST_BODY_BYTES gets 413; the
# value is the SDK 1.30 default, set here so a new release cannot move it.
STATELESS_HTTP = True
MAX_REQUEST_BODY_BYTES = 4 * 1024 * 1024

# The initialize instructions, one text for every client profile: the SDK
# answers initialize before the client has named itself to any code of ours,
# so the text names only tools every profile is listed (list_toolsets,
# list_sources) and leaves each tool's use to its own description. The second
# paragraph is the shape of a full answer to a cross-market question: without
# it a model answers a spread with each market's own front contract, mixed
# time zones and no carry, so the gap it reports means nothing.
CROSS_MARKET_RECIPE = (
    "A question that compares one underlying in two markets (a spread, a basis, a future "
    "against spot, one exchange against another) is answered in full with six parts:\n"
    "1. Both legs at the same expiry month, not each market's own front contract.\n"
    "2. The spot price of each leg.\n"
    "3. The forward points and the interest rate of each currency, so the gap splits into "
    "the carry those rates imply and the rest.\n"
    "4. One time zone: each exchange stamps its bars in its own local time, so convert both "
    "legs to one zone and compare only the hours when both markets trade.\n"
    "5. Roll days marked: when a futures leg rolls to the next contract, the step between "
    "the two contracts' prices that day is no market move; measure it as the gap between "
    "the two contracts at the same moment, take it out, unless the series is already "
    "roll-adjusted, and keep the rest of that day's change.\n"
    "6. Today's gap against its own history: the mean, the range and how far today sits "
    "from them.\n"
    "Skip a part that does not apply to the legs, such as an expiry or a roll for a spot "
    "leg. When a part that applies cannot be found, say which one is missing."
)
SERVER_INSTRUCTIONS = (
    "Sugra MCP - read-only Sugra Data across markets, macro, entities, news, network "
    "and earth. Each listed tool's description says what it returns, and its input schema "
    "describes each input it takes. list_toolsets and list_sources show the areas of the "
    "catalog behind them.\n\n" + CROSS_MARKET_RECIPE
)

mcp = SugraFastMCP(
    "sugra-api",
    instructions=SERVER_INSTRUCTIONS,
    website_url=WEBSITE_URL,
    icons=SERVER_ICONS,
    transport_security=_build_transport_security(),
    stateless_http=STATELESS_HTTP,
    max_request_body_size=MAX_REQUEST_BODY_BYTES,
)

# Call-time key enforcement (keyless startup): the process must boot and
# answer initialize / tools/list / prompts / resources without SUGRA_API_KEY -
# directory evaluators and several MCP clients launch the server with no env
# configured and only let the user add credentials after introspection
# succeeds. The key requirement therefore lives here, on the first outbound
# API call, not in load_config at process start.
def missing_api_key_error() -> dict[str, Any]:
    """Structured tool error returned when no API key is available at call time.

    Mirrors the error contract used across tools/gateway.py: a dict with an
    ``error`` code plus an actionable hint, never a raised exception (a raise
    surfaces to MCP clients as an opaque "Error executing tool" message).
    """
    return {"error": "missing_api_key", "hint": MISSING_API_KEY_HINT}


def unusable_api_key_error() -> dict[str, Any]:
    """Structured tool error returned when the call's API key cannot be sent.

    httpx encodes a header value as ASCII, so a key holding any other
    character raised UnicodeEncodeError while the client was built, before any
    request, and the tool answered with the opaque ``tool_execution_failed``.
    A key holding a line break or a NUL, or a space at either end, got a
    client, h11 refused the header when the request was sent, and the tool
    answered ``upstream_transport_error`` with a hint to retry.
    """
    return {"error": "unusable_api_key", "hint": UNUSABLE_API_KEY_HINT}


class _KeylessClient:
    """Stand-in for SugraClient when no API key is available.

    Every network method returns the structured ``missing_api_key`` error
    instead of performing a request, so catalog-only tools keep working and
    network-backed tools degrade to an actionable error. Never kept for
    later calls: if the environment gains a key later, the next
    ``get_client()`` call hands out a real client.
    """

    def _error(self) -> dict[str, Any]:
        return missing_api_key_error()

    async def get(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        enforce_size: bool = True,
    ) -> dict[str, Any]:
        return self._error()

    async def post(
        self,
        path: str,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        *,
        enforce_size: bool = True,
    ) -> dict[str, Any]:
        return self._error()

    async def request(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
        json: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        *,
        enforce_size: bool = True,
    ) -> dict[str, Any]:
        return self._error()

    async def aclose(self) -> None:
        return None


class _UnusableKeyClient(_KeylessClient):
    """Stand-in for SugraClient when the call's API key cannot be sent.

    Same shape as the keyless stand-in, with the ``unusable_api_key`` error:
    nothing is sent, so the call makes no Sugra API request. Chosen afresh
    for every call, like the keyless one, so a rotated key is used as soon as
    the call carries it.
    """

    def _error(self) -> dict[str, Any]:
        return unusable_api_key_error()


_keyless_client = _KeylessClient()
_unusable_key_client = _UnusableKeyClient()

# The key travels as a header value. RFC 9110 section 5.5 allows visible ASCII
# there, with spaces or tabs only between visible characters, and keeps bytes
# above 0x7F only as obsolete text, which httpx never sends: it encodes a str
# value as ASCII. h11 refuses a NUL, a line break or whitespace at either end
# when the request is sent; the other control characters, which h11 lets
# through, are no field value either.
_HEADER_VALUE = re.compile(r"[\x21-\x7e]+(?:[ \t]+[\x21-\x7e]+)*")


def _client_for(config: Config) -> SugraClient | _UnusableKeyClient:
    """A real client for this key, or the unusable-key stand-in when this server cannot send it."""
    if _HEADER_VALUE.fullmatch(config.api_key) is None:
        return _unusable_key_client
    return SugraClient(config)


def _build_client(api_key: str) -> SugraClient | _UnusableKeyClient:
    return _client_for(
        Config(
            api_base=os.environ.get("SUGRA_API_BASE", "https://sugra.ai").rstrip("/"),
            api_key=api_key,
            timeout=float(os.environ.get("SUGRA_TIMEOUT", "30")),
        )
    )


# Request-scoped credentials. On the Streamable HTTP transport the per-session
# server task is started inside the request that OPENED the session and keeps
# that request's ContextVars for its whole life, so a ContextVar set by
# AuthMiddleware on a later request never reaches tool dispatch. A session opened
# without a token then ran every tool on the SUGRA_API_KEY fallback, and a
# session opened by one principal kept that principal's key for any later
# caller. The SDK does hand each handler the Starlette Request that delivered
# its JSON-RPC message, so AuthMiddleware stores the resolved key on that
# request's scope state and get_client reads it from there.
REQUEST_API_KEY_STATE = "sugra_api_key"

# How the request that carried a tool call authenticated, stored by
# AuthMiddleware beside the key and read at dispatch the same way, for caller
# attribution on spans. It never holds the token, the token id or the key.
REQUEST_PRINCIPAL_STATE = "sugra_principal"


@dataclass(frozen=True)
class RequestPrincipal:
    method: str | None
    user_id: int | None = None
    platform: str | None = None


def request_principal_method(scope: Any) -> str | None:
    """How the request of this scope authenticated ("oauth", "api_key"), None when it did not."""
    state = scope.get("state") if isinstance(scope, dict) else None
    principal = state.get(REQUEST_PRINCIPAL_STATE) if isinstance(state, dict) else None
    return principal.method if isinstance(principal, RequestPrincipal) else None


# Set by AuthMiddleware for every request it serves. A Streamable HTTP session
# task inherits it from the request that opened the session, so a dispatch that
# belongs to the HTTP transport is known as such even with no attached request,
# and never borrows an inherited key or the SUGRA_API_KEY fallback. stdio never
# sets it, so a process that also serves stdio keeps the env key there.
http_transport_ctx: ContextVar[bool] = ContextVar("sugra_http_transport", default=False)


def _dispatching_http_request() -> tuple[bool, str | None]:
    """Return (True, key or None) while a handler runs for an HTTP request.

    Returns (False, None) outside an MCP request context and on stdio, where the
    SDK carries no HTTP request.
    """
    from mcp.server.lowlevel.server import request_ctx

    try:
        context = request_ctx.get()
    except LookupError:
        return False, None
    scope = getattr(getattr(context, "request", None), "scope", None)
    if not isinstance(scope, dict):
        return False, None
    state = scope.get("state")
    key = state.get(REQUEST_API_KEY_STATE) if isinstance(state, dict) else None
    return True, key if isinstance(key, str) and key else None


def current_caller_facts() -> observability.CallerFacts | None:
    """What the tool call being dispatched says about its caller, or None outside a dispatch.

    Everything comes from the SDK request context set
    for this one message: the Starlette Request that carried it and the session
    it belongs to. Never from a ContextVar a middleware set, which names the
    request that opened the session. A message no HTTP request carried (stdio,
    an in-process client) is local. caller is current_caller(), already a digest.
    The header, peer and clientInfo values are RAW; observability reduces them
    to fixed classes, digests or a coarse prefix before anything reaches a span.
    """
    from mcp.server.lowlevel.server import request_ctx

    try:
        context = request_ctx.get()
    except LookupError:
        return None
    session = getattr(context, "session", None)
    client_info = getattr(getattr(session, "client_params", None), "clientInfo", None)
    client_name = getattr(client_info, "name", None)
    client_version = getattr(client_info, "version", None)
    # Through the module global so a test that patches current_caller, and the
    # admission count, share one name with the span's user_Id.
    caller = current_caller()
    request = getattr(context, "request", None)
    scope = getattr(request, "scope", None)
    if not isinstance(scope, dict):
        # No HTTP request carried this message: a stdio or in-process client. Not
        # the transport marker AuthMiddleware sets either, because a session task
        # inherits that from the request that opened the session.
        return observability.CallerFacts(
            transport="local",
            auth="local",
            caller=caller,
            client_name=client_name,
            client_version=client_version,
        )
    state = scope.get("state")
    principal = state.get(REQUEST_PRINCIPAL_STATE) if isinstance(state, dict) else None
    headers = getattr(request, "headers", None)
    peer = scope.get("client")
    client_addr = peer[0] if type(peer) in (tuple, list) and peer else None
    # With SUGRA_MCP_TRUST_PROXY_HEADERS on, the host and address come from the
    # proxy's headers (config.caller_host, config.caller_address); off, they are
    # the Host header and the peer exactly as before.
    client_addr, x_real_ip = caller_address(
        client_addr, headers.get("x-real-ip") if headers is not None else None
    )
    return observability.CallerFacts(
        transport="streamable_http",
        auth=principal.method if isinstance(principal, RequestPrincipal) else "none",
        host=(
            caller_host(headers.get("host"), headers.get("x-forwarded-host"))
            if headers is not None
            else None
        ),
        user_agent=headers.get("user-agent") if headers is not None else None,
        origin=headers.get("origin") if headers is not None else None,
        client_name=client_name,
        client_version=client_version,
        caller=caller,
        user_id=principal.user_id if isinstance(principal, RequestPrincipal) else None,
        platform=principal.platform if isinstance(principal, RequestPrincipal) else None,
        session_id=headers.get("mcp-session-id") if headers is not None else None,
        client_addr=client_addr,
        x_real_ip=x_real_ip,
        request_id=headers.get("x-request-id") if headers is not None else None,
    )


def get_client() -> SugraClient | _KeylessClient:
    """Return the downstream HTTP client for the current request.

    HTTP transport: the key comes only from the request that carries the tool
    call, stored on its scope state by ``AuthMiddleware``. Without one the call
    gets the keyless stand-in: never the session opener's key and never the
    SUGRA_API_KEY fallback. A dispatch that belongs to the HTTP transport
    (``http_transport_ctx``) but carries no request is refused the same way.

    stdio transport / in-process callers: ``api_key_ctx`` when set, else
    SUGRA_API_KEY from env. When that is empty too, return the keyless stand-in
    whose network methods answer with the structured ``missing_api_key`` error -
    the key requirement is enforced here at call time, never at process startup.

    Any transport: a key this server cannot send as a header value (it holds
    a character outside ASCII, a line break or another control character, or
    starts or ends with a space or a tab) gets the unusable-key stand-in, whose
    network methods answer with the structured ``unusable_api_key`` error:
    httpx sends a header value as ASCII, and h11 refuses the rest when the
    request is sent.

    A real client is built for each call and costs next to nothing: it holds
    the call's key and sends through the connection pool every caller of the
    API base shares on the serving event loop, with the key on each of its own
    requests (client.shared_pool).

    Every real client handed out here is followed by exactly one request, so
    each one counts as a Sugra API request of the call being dispatched
    (observability.note_api_request); the stand-ins send none.
    """
    client = _resolve_client()
    if isinstance(client, SugraClient):
        observability.note_api_request()
    return client


def _resolve_client() -> SugraClient | _KeylessClient:
    """The client get_client hands out, by the rules its docstring states."""
    is_http_request, request_key = _dispatching_http_request()
    if is_http_request:
        return _build_client(request_key) if request_key else _keyless_client
    if http_transport_ctx.get():
        return _keyless_client

    per_request_key = api_key_ctx.get()
    if per_request_key:
        return _build_client(per_request_key)

    config = load_config()
    if not config.api_key:
        return _keyless_client
    return _client_for(config)


async def close_clients() -> None:
    """Close the shared Sugra API connection pools, and forget them.

    Run once the HTTP app has stopped serving: __main__ passes it to
    gate.wrap_lifespan, which runs it after the last gate summary and before
    the telemetry flush, on the event loop that served every request and so
    holds every pool (client.close_shared_pools closes the pools of the loop
    it runs on). Each pool is closed even when another fails to close, and the
    first failure is raised after the rest. A second call finds nothing left
    to close, and a request after it goes out on a new pool.
    """
    await close_shared_pools()
