"""Caller-sized inputs are bounded before any per-item work.

sugra_entity_lookup keeps only the include tokens it knows, in one pass;
call_endpoint and fetch_data refuse a params map with more than
gateway.MAX_PARAMS keys before reading any of them; a typed tool refuses
arguments holding more than typed.MAX_ARGUMENT_VALUES values before its schema
is checked. A call with tens of thousands of include tokens, params keys or
array items is answered at once.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from sugra_api_mcp import observability, tools  # noqa: F401  (registers the tools)
from sugra_api_mcp.catalog.loader import load_catalog
from sugra_api_mcp.server import mcp
from sugra_api_mcp.tools import entities, gateway, typed

pytestmark = pytest.mark.anyio

MANY = 40_000
# Each call below is linear in its input; the bound leaves room for a slow runner.
WELL_UNDER_A_SECOND = 1.0

_LOOKUP = {
    "data": {
        "entity": {"name": "Acme PLC", "country": "GB", "status": "ACTIVE"},
        "screening": {"status": "clear", "matches": []},
        "ownership": {"direct_parent": {"lei": "PARENT123", "name": "Acme Holdings"}},
    },
    "meta": {"disclaimer": "Screening signal, not a compliance determination."},
}


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _structured(result: Any) -> dict[str, Any]:
    if isinstance(result, tuple):
        return result[1]
    if getattr(result, "structuredContent", None) is not None:
        return result.structuredContent
    return json.loads(result.content[0].text)


class _Client:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[tuple[str, Any]] = []

    async def get(self, path: str, params: Any = None, **_kwargs: Any) -> dict[str, Any]:
        self.calls.append((path, params))
        return self.payload

    async def request(self, method: str, path: str, params: Any = None, **_kwargs: Any) -> dict[str, Any]:
        self.calls.append((path, params))
        return self.payload


async def _timed(tool: str, arguments: dict[str, Any]) -> tuple[dict[str, Any], float]:
    load_catalog()  # both built once per process; not part of what is timed
    typed.typed_tools()
    started = time.perf_counter()
    result = await mcp.call_tool(tool, arguments)
    return _structured(result), time.perf_counter() - started


# ---- include ----------------------------------------------------------------


async def test_a_long_include_list_is_answered_at_once(monkeypatch) -> None:
    client = _Client(_LOOKUP)
    monkeypatch.setattr(entities, "get_client", lambda: client)
    include = [f"slice{i}" for i in range(MANY)] + ["ownership"]

    payload, elapsed = await _timed(
        "sugra_entity_lookup", {"anchor": "lei", "value": "5493001KJTIIGC8Y1R12", "include": include})

    assert elapsed < WELL_UNDER_A_SECOND, elapsed
    assert "error" not in payload
    assert payload["ownership"]["direct_parent"]["name"] == "Acme Holdings"
    [(_path, params)] = client.calls
    assert params == {"include": "profile,screening,ownership"}


async def test_unknown_include_tokens_are_dropped(monkeypatch) -> None:
    client = _Client(_LOOKUP)
    monkeypatch.setattr(entities, "get_client", lambda: client)

    await entities.sugra_entity_lookup(
        anchor="lei", value="L1", include=["typo", " adverse_media ", "ownership", "ownership"])

    [(_path, params)] = client.calls
    assert params == {"include": "profile,screening,adverse,ownership"}


def test_resolve_include_keeps_only_known_tokens() -> None:
    assert entities._resolve_include(None) == (set(), [])
    assert entities._resolve_include([]) == (set(), [])
    assert entities._resolve_include(["typo", 7, "  "]) == (set(), ["profile", "screening"])
    mcp_tokens, api_tokens = entities._resolve_include(["screening", "profile", "adverse_media"])
    assert mcp_tokens == {"screening", "profile", "adverse_media"}
    assert api_tokens == ["profile", "screening", "adverse"]


# ---- params -----------------------------------------------------------------


async def test_call_endpoint_refuses_a_params_map_past_the_bound(monkeypatch) -> None:
    client = _Client({"data": []})
    monkeypatch.setattr(gateway, "get_client", lambda: client)
    params = {f"key{i}": i for i in range(MANY)}

    payload, elapsed = await _timed(
        "call_endpoint", {"operation_id": "quotes_symbol_price", "params": params})

    assert elapsed < WELL_UNDER_A_SECOND, elapsed
    assert payload["error"] == "too_many_parameters"
    assert payload["limit"] == gateway.MAX_PARAMS
    assert payload["actual"] == MANY
    assert payload["operation_id"] == "quotes_symbol_price"
    assert "describe_endpoint" in payload["hint"]
    assert "key0" not in json.dumps(payload)
    assert client.calls == []


async def test_fetch_data_refuses_a_params_map_past_the_bound(monkeypatch) -> None:
    def _must_not_search(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("an oversized params map reached the search")

    client = _Client({"data": []})
    monkeypatch.setattr(gateway, "get_client", lambda: client)
    monkeypatch.setattr(gateway, "search_catalog", _must_not_search)
    params = {f"key{i}": i for i in range(MANY)}

    payload, elapsed = await _timed("fetch_data", {"query": "Apple stock price", "params": params})

    assert elapsed < WELL_UNDER_A_SECOND, elapsed
    assert payload["error"] == "too_many_parameters"
    assert payload["limit"] == gateway.MAX_PARAMS
    assert payload["actual"] == MANY
    assert "operation_id" not in payload
    # The caller named no operation, so the hint names none it would need.
    assert "operation_id" not in payload["hint"]
    assert "search_endpoints" in payload["hint"]
    assert "key0" not in json.dumps(payload)
    assert client.calls == []


async def test_a_params_map_at_the_bound_is_checked_as_before(monkeypatch) -> None:
    client = _Client({"data": []})
    monkeypatch.setattr(gateway, "get_client", lambda: client)
    params = {"symbol": "AAPL", **{f"key{i}": i for i in range(gateway.MAX_PARAMS - 1)}}
    assert len(params) == gateway.MAX_PARAMS

    via_call = await gateway.call_endpoint(operation_id="quotes_symbol_price", params=params)
    via_fetch = await gateway.fetch_data(query="Apple stock price", params=params)

    assert via_call["error"] == "unknown_parameters"
    assert len(via_call["unknown"]) == gateway.MAX_PARAMS - 1
    assert via_fetch.get("error") != "too_many_parameters"
    assert client.calls == []


def test_the_widest_operation_fits_the_bound() -> None:
    widest = max(len(endpoint.parameters) for endpoint in load_catalog().endpoints)
    assert widest <= gateway.MAX_PARAMS // 2


# ---- typed tool arguments ---------------------------------------------------

_TABLE = "get_german_statistics_table"
_ITEM = "GP19A2:GP19-05"


async def test_a_typed_call_with_a_long_array_is_refused_at_once(monkeypatch) -> None:
    client = _Client({"data": []})
    monkeypatch.setattr(gateway, "get_client", lambda: client)

    payload, elapsed = await _timed(_TABLE, {"code": "12411-0001", "classifying": [_ITEM] * MANY})

    assert elapsed < WELL_UNDER_A_SECOND, elapsed
    assert payload["error"] == "invalid_arguments"
    assert [item["parameter"] for item in payload["invalid"]] == ["classifying"]
    assert str(typed.MAX_ARGUMENT_VALUES) in payload["invalid"][0]["problem"]
    assert _ITEM not in json.dumps(payload)
    assert client.calls == []


async def test_a_typed_call_with_many_unknown_names_is_refused_at_once(monkeypatch) -> None:
    client = _Client({"data": []})
    monkeypatch.setattr(gateway, "get_client", lambda: client)

    payload, elapsed = await _timed(_TABLE, {f"key{i}": i for i in range(MANY)})

    assert elapsed < WELL_UNDER_A_SECOND, elapsed
    assert payload["error"] == "invalid_arguments"
    assert payload["invalid"][0]["parameter"] is None
    assert "key0" not in json.dumps(payload)
    assert client.calls == []


async def test_a_few_unknown_names_are_still_named(monkeypatch) -> None:
    client = _Client({"data": []})
    monkeypatch.setattr(gateway, "get_client", lambda: client)

    payload = await typed.call_typed_tool(_TABLE, {"code": "12411-0001", "typo": 1})

    assert payload["error"] == "unknown_parameters"
    assert payload["unknown"] == ["typo"]
    assert client.calls == []


_UNDECLARED_ITEMS = 32


def _most_values(schema: dict[str, Any]) -> int:
    """The values in the largest argument a schema takes, counted the way
    typed._past_value_bound counts them: the value itself and every member at
    any depth. An array with no maxItems is given _UNDECLARED_ITEMS items. A
    schema with no type, an array with no items or an open object cannot be
    measured and fails."""
    branches = schema.get("anyOf", []) + schema.get("oneOf", [])
    if branches:
        return max(_most_values(branch) for branch in branches)
    kinds = schema.get("type")
    assert kinds, f"no type to measure: {schema}"
    kinds = kinds if isinstance(kinds, list) else [kinds]
    most = 1
    if "array" in kinds:
        items = schema.get("items")
        assert isinstance(items, dict), f"no items to measure: {schema}"
        most = max(most, 1 + schema.get("maxItems", _UNDECLARED_ITEMS) * _most_values(items))
    if "object" in kinds:
        assert schema.get("additionalProperties") is False, f"open object: {schema}"
        members = schema.get("properties", {}).values()
        most = max(most, 1 + sum(_most_values(member) for member in members))
    return most


@pytest.mark.parametrize(
    ("schema", "most"),
    [
        ({"type": "string"}, 1),
        ({"type": "array", "items": {"type": "string"}, "maxItems": 5}, 6),
        ({"type": "array", "maxItems": 4,
          "items": {"type": "array", "items": {"type": "integer"}, "maxItems": 3}}, 17),
        ({"type": "object", "additionalProperties": False, "properties": {
            "a": {"type": "string"},
            "b": {"type": "array", "items": {"type": "string"}, "maxItems": 2}}}, 5),
        ({"anyOf": [{"type": "string"},
                    {"type": "array", "items": {"type": "integer"}, "maxItems": 7}]}, 8),
        ({"type": ["array", "null"], "items": {"type": "integer"}}, 1 + _UNDECLARED_ITEMS),
    ],
)
def test_the_room_walk_measures_nested_schemas(schema, most) -> None:
    assert _most_values(schema) == most


@pytest.mark.parametrize("schema", [{"type": "object"}, {"type": "array"}, {"$ref": "#/$defs/x"}])
def test_the_room_walk_fails_on_what_it_cannot_measure(schema) -> None:
    with pytest.raises(AssertionError):
        _most_values(schema)


def test_every_typed_tool_has_room_for_its_arguments() -> None:
    for tool in typed.typed_tools().values():
        properties = tool.tool.inputSchema["properties"]
        needed = sum(_most_values(schema) for schema in properties.values())
        assert needed <= typed.MAX_ARGUMENT_VALUES, (tool.name, needed)


@pytest.mark.parametrize(
    ("arguments", "parameter"),
    [
        ({"code": "12411-0001", "classifying": [[_ITEM] * MANY]}, "classifying"),
        ({"code": {f"k{i}": i for i in range(MANY)}}, "code"),
        ({"code": "12411-0001", "start_year": 2020, "classifying": [_ITEM] * 63}, "classifying"),
    ],
)
async def test_nested_and_spread_values_count_toward_the_bound(monkeypatch, arguments, parameter) -> None:
    client = _Client({"data": []})
    monkeypatch.setattr(gateway, "get_client", lambda: client)

    payload = await typed.call_typed_tool(_TABLE, arguments)

    assert payload["error"] == "invalid_arguments"
    assert [item["parameter"] for item in payload["invalid"]] == [parameter]
    assert client.calls == []


def test_the_value_bound_counts_every_value_once() -> None:
    bound = typed.MAX_ARGUMENT_VALUES
    assert typed._past_value_bound({}) is None
    assert typed._past_value_bound({"a": list(range(bound - 1))}) is None
    assert typed._past_value_bound({"a": list(range(bound))}) == "a"
    assert typed._past_value_bound({"a": 1, "b": [list(range(bound - 3))]}) is None
    assert typed._past_value_bound({"a": 1, "b": [list(range(bound - 2))]}) == "b"
    assert typed._past_value_bound({"a": {"x": None, "y": [1, 2]}}) is None


async def test_a_typed_call_within_the_bound_is_checked_as_before(monkeypatch) -> None:
    client = _Client({"data": []})
    monkeypatch.setattr(gateway, "get_client", lambda: client)

    refused = await typed.call_typed_tool(
        _TABLE, {"code": "12411-0001", "classifying": [7] * (typed.MAX_REPORTED_VIOLATIONS + 5)})
    answered = await typed.call_typed_tool(_TABLE, {"code": "12411-0001", "classifying": [_ITEM] * 3})

    assert refused["error"] == "invalid_arguments"
    assert [item["parameter"] for item in refused["invalid"]] == [
        f"classifying.{index}" for index in range(typed.MAX_REPORTED_VIOLATIONS)
    ]
    assert "error" not in answered
    assert len(client.calls) == 1


def test_the_refusal_is_a_known_error_code_and_documented() -> None:
    assert "too_many_parameters" in observability._KNOWN_ERROR_CODES
    reference = Path(__file__).resolve().parents[1] / "docs" / "reference.md"
    text = reference.read_text(encoding="utf-8")
    assert "`too_many_parameters`" in text
    assert f"more than {gateway.MAX_PARAMS} keys" in text
    assert f"more than {typed.MAX_ARGUMENT_VALUES} values in all" in text
