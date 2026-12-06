"""Sugra Entity MCP tools: name screening and composed KYB lookup.

Two read-only tools wrap the Sugra Entity API surface for agents:

- ``sugra_entity_screen`` - screen a name against the sanctions corpus.
- ``sugra_entity_lookup`` - resolve an entity by ``(anchor, value)`` and return
  the composed KYB envelope.

Both shape the heavy raw API envelope down to a COMPACT projection by default so
the agent's context budget is not flooded (Sugra Entity Spec 9.8 MCP-OUT). The
lookup tool opts INTO fuller per-slice detail via ``include``. Every result
carries the Sugra Entity disclaimer: a screening result is a SCREENING SIGNAL,
not a compliance determination, and PEP / adverse-media coverage is
supplementary and non-comprehensive.

These tools call the Sugra API BY PATH (not by catalog operation_id): the
bundled endpoint catalog predates the Sugra Entity endpoints, so they go through
``get_client()`` directly against the stable ``/api/v1/entity/*`` paths. When a
future catalog rebuild adds the entity operation_ids, these tools still work
unchanged - the path call is the contract.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, NamedTuple

from pydantic import Field

from ..client import _bounded_error
from ..errors import is_error_payload
from ..observability import trace_mcp_tool
from ..server import get_client, mcp, read_only

_ENTITY_BASE = "/api/v1/entity"

# Anchors this surface can resolve. lei -> GLEIF identity + ownership; vat -> EU
# VIES validation. Everything else fails closed before any API round-trip.
_SUPPORTED_ANCHORS = ("lei", "vat")

# The composed API exposes the adverse-media slice under the include token
# `adverse`, while the MCP tool (and its compact output key) use the clearer
# `adverse_media`. Map the friendlier MCP token to the API token on the way out.
_INCLUDE_TOKEN_ALIASES = {"adverse_media": "adverse"}

# Slices the `include` opt-in can request in fuller form. Maps the MCP-facing
# token to the key the API places in `data`.
_FULLER_SLICE_KEYS = {
    "ownership": "ownership",
    "adverse_media": "adverse_media",
    "profile": "entity",
    "screening": "screening",
}

# How many screening matches the compact lookup surfaces (scores + top hits).
_TOP_MATCHES = 3

# Fallback disclaimer used only if the API envelope omits meta.disclaimer. The
# agent must never treat a screening result as a determination, so a disclaimer
# is ALWAYS present in the tool output even when the upstream meta is sparse.
_FALLBACK_DISCLAIMER = (
    "Screening signal, not a compliance determination. PEP and adverse-media "
    "coverage is supplementary and non-comprehensive."
)


def _is_error(payload: Any) -> bool:
    """The client returns a flat {error, status_code, url} dict on any non-2xx."""
    return is_error_payload(payload)


def _clean_error(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize a client error payload into a clean {error, detail} dict.

    Never raises and never leaks the entity envelope shape so an agent can branch
    cleanly on `result.get("error")`. str() of an error that is not text can be
    longer than the client's bounded original, and detail can repeat it, so the
    result is held by _bounded_error again.
    """
    error = payload.get("error") or "request_failed"
    detail_bits: list[str] = []
    status = payload.get("status_code")
    if status is not None:
        detail_bits.append(f"HTTP {status}")
    url = payload.get("url")
    if url:
        detail_bits.append(str(url))
    detail = " ".join(detail_bits) if detail_bits else str(error)
    result = {"error": str(error), "detail": detail}
    # MCP-Imp-1: the client's structured transport errors carry retry guidance
    # and timing - pass them through so the entity tools keep contract parity
    # with call_endpoint instead of stripping the actionable fields. "hint"
    # carries the missing_api_key remediation from the keyless stand-in client.
    # status_code and request_id are not decoration: the first is what decides
    # whether a failure is worth retrying, and the second is what ties it to the
    # server's own log line. Folding the status into free-text `detail` and
    # dropping it here left a 429 or 503 from these tools indistinguishable from
    # a permanent one.
    for key in (
        "reason",
        "retry_hint",
        "hint",
        "elapsed_ms",
        "timeout_s",
        "retry_after",
        "status_code",
        "request_id",
    ):
        value = payload.get(key)
        if value is not None:
            result[key] = value
    return _bounded_error(result)


def _object_or_empty(value: Any) -> dict[str, Any]:
    """The value when it is an object, else an empty one.

    Only for the envelope fields that carry no verdict (``meta``,
    ``data.entity``, ``data.entity.anchor``): a list, a string or a number
    there reads as absent and never raises.
    """
    return value if isinstance(value, dict) else {}


_MALFORMED = "upstream_response_malformed"
_MALFORMED_RETRY_HINT = (
    "Retry once. If the answer is still malformed, report that the result "
    "could not be read; do not treat it as clear."
)


def _malformed(path: str, expected: str) -> dict[str, Any]:
    """The error result for an API answer whose ``path`` cannot be read.

    The same shape as this module's other error results ({error, detail}
    plus the ``retry_hint`` that ``_clean_error`` forwards), so an agent
    branches on ``result.get("error")`` as it does for any other failure. A
    broken verdict is never projected as an empty answer: an empty screen
    reads as clear.
    """
    return {
        "error": _MALFORMED,
        "detail": f"{path}: expected {expected}",
        "retry_hint": _MALFORMED_RETRY_HINT,
    }


class _MalformedAnswer(Exception):
    """An API answer field that cannot be read; ``result()`` is the error result.

    Raised, never returned, so no caller can take the error for the parts of
    a readable answer.
    """

    def __init__(self, path: str, expected: str) -> None:
        super().__init__(path, expected)
        self.path = path
        self.expected = expected

    def result(self) -> dict[str, Any]:
        return _malformed(self.path, self.expected)


class _ScreeningParts(NamedTuple):
    """The screening fields of a readable answer.

    ``data`` and ``screening`` are None when the answer left them absent or
    null; each projection decides what that means for its verdict.
    ``matches`` is always a list of objects, empty when absent or null.
    """

    data: dict[str, Any] | None
    screening: dict[str, Any] | None
    matches: list[dict[str, Any]]


def _screening_parts(payload: Any) -> _ScreeningParts:
    """The screening fields of an answer; raises ``_MalformedAnswer`` when unreadable.

    These fields carry the screening verdict, so a value of the wrong type is
    an error, never an empty read: the answer that is not an object, a
    ``data`` or ``data.screening`` that is not an object, a ``matches`` that
    is not a list, or a match in it that is not an object. Only a list counts
    as a list, as in ``_review_reason``. An absent or null ``data`` or
    ``data.screening`` comes back as None, and an absent or null ``matches``
    as an empty list.
    """
    if not isinstance(payload, dict):
        raise _MalformedAnswer("response", "an object")
    data = payload.get("data")
    if data is not None and not isinstance(data, dict):
        raise _MalformedAnswer("data", "an object")
    screening = data.get("screening") if data is not None else None
    if screening is not None and not isinstance(screening, dict):
        raise _MalformedAnswer("data.screening", "an object")
    matches = screening.get("matches") if screening is not None else None
    if matches is None:
        matches = []
    elif not isinstance(matches, list):
        raise _MalformedAnswer("data.screening.matches", "a list")
    for index, match in enumerate(matches):
        if not isinstance(match, dict):
            raise _MalformedAnswer(f"data.screening.matches[{index}]", "an object")
    return _ScreeningParts(data, screening, matches)


def _status_of(screening: dict[str, Any] | None) -> str:
    """The verdict string of a screening; raises ``_MalformedAnswer`` without one."""
    status = screening.get("status") if screening is not None else None
    if not isinstance(status, str):
        raise _MalformedAnswer("data.screening.status", "a string")
    return status


def _disclaimer_of(meta: dict[str, Any]) -> str:
    value = meta.get("disclaimer")
    return value if isinstance(value, str) and value else _FALLBACK_DISCLAIMER


# The two keys a compact match adds when the request sent dob, country or
# nationality. One rule for both: carried when the API returned a value,
# left out when it returned null or did not send the key.
_SECONDARY_MATCH_KEYS = ("name_score", "secondary_fields")


def _compact_match(match: dict[str, Any], secondary: bool = False) -> dict[str, Any]:
    """Project one screening match to {name, score, list, type, name_score?, secondary_fields?}.

    Drops the heavy / rare fields (rationale arrays, source_id, list_published,
    restriction_type, program) that bloat the agent context (Spec 9.8 MCP-OUT).
    ``name_score`` and ``secondary_fields`` are carried only with ``secondary``
    (the request sent dob, country or nationality) and only when the API
    returned a value for them.
    """
    out = {
        "name": match.get("matched_name"),
        "score": match.get("score"),
        "list": match.get("list"),
        "type": match.get("match_type"),
    }
    if secondary:
        for key in _SECONDARY_MATCH_KEYS:
            value = match.get(key)
            if value is not None:
                out[key] = value
    return out


def _review_reason(meta: Any) -> dict[str, Any] | None:
    """Why the API may have turned a screen into ``review``, or None.

    The API downgrades a verdict to ``review`` when a sanctions list is stale
    (``meta.stale_screening``) or when expected lists are not loaded
    (``meta.coverage_degraded``, ``meta.lists_missing``). With none of the
    three set there is no trigger and the caller adds no key. Each field is
    read only when it has the type the API sends; a field that cannot be read
    is left out, never guessed and never raised on.
    ``list_freshness_stale`` names every ``meta.list_freshness`` entry marked
    stale, a supplementary list that cannot move the verdict included: it
    says which lists are stale, not which of them made the verdict
    ``review``. The rows carry no mark of which lists drive the verdict, so
    this module does not guess one.
    The key is ``review_reason``, never ``reason``: an error result already
    carries a string ``reason`` (``_clean_error``).
    """
    if not isinstance(meta, dict):
        return None
    stale = meta.get("stale_screening")
    degraded = meta.get("coverage_degraded")
    missing_raw = meta.get("lists_missing")
    missing = (
        sorted({k for k in missing_raw if isinstance(k, str)})
        if isinstance(missing_raw, list)
        else None
    )
    if not (stale is True or degraded is True or missing):
        return None
    reason: dict[str, Any] = {}
    if isinstance(stale, bool):
        reason["stale_screening"] = stale
    freshness = meta.get("list_freshness")
    if isinstance(freshness, dict):
        reason["list_freshness_stale"] = sorted(
            key
            for key, row in freshness.items()
            if isinstance(key, str) and isinstance(row, dict) and row.get("stale") is True
        )
    if isinstance(degraded, bool):
        reason["coverage_degraded"] = degraded
    if missing is not None:
        reason["lists_missing"] = missing
    return reason


def _project_screen(payload: Any, secondary: bool = False) -> dict[str, Any]:
    """Compact projection for POST /entity/screen.

    {status, matches:[{name, score, list, type, name_score?, secondary_fields?}],
    disclaimer, review_reason?}; the two conditional match keys as
    ``_compact_match`` carries them. ``review_reason`` is added whenever
    ``_review_reason`` finds a trigger, whatever the status: a ``hit`` whose
    meta reports degraded coverage carries it too. No trigger means exactly
    the three keys.

    The result always carries a verdict. An answer whose screening fields
    ``_screening_parts`` cannot read, or whose ``data.screening.status`` is
    absent, null or not a string (an absent or null ``data`` or
    ``data.screening`` included), is the ``upstream_response_malformed``
    error result instead (``_malformed``), never an answer without a verdict
    or with matches dropped. A string status passes through as the API sent
    it. A ``meta`` that is not an object carries no verdict and is read as
    an empty one.
    """
    try:
        parts = _screening_parts(payload)
        status = _status_of(parts.screening)
    except _MalformedAnswer as exc:
        return exc.result()
    meta = _object_or_empty(payload.get("meta"))
    out: dict[str, Any] = {
        "status": status,
        "matches": [_compact_match(m, secondary) for m in parts.matches],
        "disclaimer": _disclaimer_of(meta),
    }
    reason = _review_reason(meta)
    if reason is not None:
        out["review_reason"] = reason
    return out


def _project_lookup(
    payload: Any, anchor: str, value: str, include: set[str]
) -> dict[str, Any]:
    """Compact-by-default projection for GET /entity/{anchor}/{value}.

    Default core: {entity, screening (status + top matches + hit_count), ids,
    disclaimer}. `include` opts into fuller per-slice detail (ownership,
    adverse_media) appended in full form. Always carries the disclaimer; any
    pep / adverse content keeps its non-comprehensive coverage note.

    The screening block is a verdict too, so no answer without one reads as
    a clean lookup. The ``upstream_response_malformed`` error result
    (``_malformed``) stands in for an answer whose screening fields
    ``_screening_parts`` cannot read (the answer, ``data``,
    ``data.screening``, ``matches`` or one match of the wrong type), an
    absent or null ``data``, a present ``data.screening`` whose ``status``
    is absent, null or not a string, and an absent or null
    ``data.screening`` on an answer whose ``meta.partial`` is not ``true``;
    never an empty screening block or a ``hit_count`` with matches dropped.
    The one answer read without a verdict is the one the API sends for an
    entity with no real name: ``data.screening`` absent or null and
    ``meta.partial`` exactly ``true``, which keeps a screening block with a
    null status and no matches, and ``partial: true``. A string status
    passes through as the API sent it. A ``meta``, ``data.entity`` or
    ``data.entity.anchor`` that is not an object carries no verdict and is
    read as an empty one.
    """
    meta = _object_or_empty(payload.get("meta")) if isinstance(payload, dict) else {}
    try:
        parts = _screening_parts(payload)
        if parts.data is None:
            raise _MalformedAnswer("data", "an object")
        if parts.screening is not None:
            status: str | None = _status_of(parts.screening)
        elif meta.get("partial") is True:
            status = None
        else:
            raise _MalformedAnswer("data.screening", "an object")
    except _MalformedAnswer as exc:
        return exc.result()
    data, matches = parts.data, parts.matches
    entity = _object_or_empty(data.get("entity"))

    anchor_block = _object_or_empty(entity.get("anchor"))
    out: dict[str, Any] = {
        "entity": {
            "name": entity.get("name"),
            "anchor": anchor,
            "value": anchor_block.get(anchor, value),
            "status": entity.get("status"),
            "country": entity.get("country"),
        },
        "screening": {
            "status": status,
            "top_matches": [
                {"name": m.get("matched_name"), "score": m.get("score"), "list": m.get("list")}
                for m in matches[:_TOP_MATCHES]
            ],
            "hit_count": len(matches),
        },
        "ids": _ids_block(entity),
        "disclaimer": _disclaimer_of(meta),
    }

    # `include` opts INTO fuller slices. profile/screening are already in the
    # compact core, so only ownership + adverse_media are appended in full form.
    if "ownership" in include and "ownership" in data:
        out["ownership"] = data.get("ownership")
    if "adverse_media" in include and "adverse_media" in data:
        out["adverse_media"] = data.get("adverse_media")

    # Surface envelope-level degradation honestly so a partial compose is not
    # read as a clean result.
    if meta.get("partial"):
        out["partial"] = True
    return out


def _ids_block(entity: dict[str, Any]) -> dict[str, Any]:
    """Collect the entity identifiers into a small ids block.

    Carries the Sugra entity id, the anchor identifiers (lei / vat), and any
    linked identifiers the resolver attached. Absent keys are skipped.
    """
    ids: dict[str, Any] = {}
    if entity.get("id"):
        ids["id"] = entity["id"]
    anchor_block = entity.get("anchor")
    if isinstance(anchor_block, dict):
        ids.update({k: v for k, v in anchor_block.items() if v is not None})
    # Pass through any linked identifiers if present (lei records may carry isin,
    # bic, etc. under `identifiers`); keep it small and skip empties.
    linked = entity.get("identifiers")
    if isinstance(linked, dict):
        ids.update({k: v for k, v in linked.items() if v is not None})
    return ids


def _resolve_include(include: list[str] | None) -> tuple[set[str], list[str]]:
    """Split the requested include tokens into (mcp_tokens, api_tokens).

    `mcp_tokens` drive which fuller slices the projection appends;
    `api_tokens` are the comma-list the API understands (adverse_media ->
    adverse). Unknown tokens are dropped silently rather than erroring so a
    typo never blocks the call. One pass over the list: what is kept is a
    subset of the known slices, however long the list is.
    """
    if not include:
        return set(), []
    mcp_tokens = {
        token for token in (tok.strip() for tok in include if isinstance(tok, str))
        if token in _FULLER_SLICE_KEYS
    }
    api_tokens: list[str] = []
    # Always include the default core slices the API needs to compose the
    # compact view (profile + screening), plus any opted-in fuller slices.
    for tok in ("profile", "screening", *sorted(mcp_tokens)):
        api_tok = _INCLUDE_TOKEN_ALIASES.get(tok, tok)
        if api_tok not in api_tokens:
            api_tokens.append(api_tok)
    return mcp_tokens, api_tokens


# This tool only forwards dob / country / nationality and projects the answer;
# the re-scoring is the API's, so the copy below says no more than that.
@mcp.tool(annotations=read_only("Sugra Entity screen"))
@trace_mcp_tool("sugra_entity_screen")
async def sugra_entity_screen(
    name: Annotated[
        str,
        Field(description="Person or organization name to screen (required)."),
    ],
    country: Annotated[
        str | None,
        Field(
            description=(
                "Optional ISO 3166-1 alpha-2 country code. Forwarded to the "
                "API, which re-scores and re-orders the name candidates."
            ),
        ),
    ] = None,
    dob: Annotated[
        str | None,
        Field(
            description=(
                "Optional date of birth for a person, YYYY-MM-DD. Forwarded "
                "to the API, which re-scores and re-orders the name candidates."
            ),
        ),
    ] = None,
    nationality: Annotated[
        str | None,
        Field(
            description=(
                "Optional nationality, ISO 3166-1 alpha-2 country code. "
                "Forwarded to the API, which re-scores and re-orders the name "
                "candidates."
            ),
        ),
    ] = None,
) -> dict[str, Any]:
    """Screen a person or organization name against the Sugra sanctions corpus.

    Returns a SCREENING SIGNAL, not a compliance determination. Sugra is a
    technology provider, not a sanctions authority or consumer reporting agency.
    PEP and adverse-media coverage is supplementary and non-comprehensive - a
    `clear` result is not proof of absence, and a `hit` is a candidate match to
    review, not a finding.

    Optional `dob`, `country` and `nationality` are forwarded to the Sugra API,
    which re-scores and re-orders the candidates the name screen found; it
    never adds or removes one.

    Output is COMPACT to protect the agent context budget:
    `{status, matches:[{name, score, list, type, name_score?, secondary_fields?}], disclaimer}`.
    The verdict `status` is one of `clear`, `review`, or `hit`. An answer with
    any `status` can also carry `review_reason`, which holds whichever of
    `stale_screening`, `list_freshness_stale`, `coverage_degraded` and
    `lists_missing` the API sent. `list_freshness_stale` names the lists
    marked stale, not the cause of the verdict. A match carries
    `name_score` and `secondary_fields` only when the call sends `dob`,
    `country` or `nationality` and the API returns them. `name_score` is the
    match score from the name alone, before the API re-scores the match with
    those fields. `secondary_fields` gives, for each of those fields the call sent, how the
    list record compares: `match`, `near`, `contradict`, `unknown` or
    `unrecognized`. The heavy raw fields (match rationale, source ids, publish
    dates) are dropped; use the Sugra API directly when the full screening
    envelope is needed.

    Args:
        name: The person or organization name to screen (required).
        country: Optional ISO 3166-1 alpha-2 country code.
        dob: Optional date of birth for a person, YYYY-MM-DD.
        nationality: Optional nationality, ISO 3166-1 alpha-2 country code.
    """
    # The one place the re-scoring fields are named: the request body and the
    # flag that adds the per-match outcome are both built from it.
    secondary = {
        key: val
        for key, val in (("country", country), ("dob", dob), ("nationality", nationality))
        if val is not None
    }
    body: dict[str, Any] = {"name": name, **secondary}

    client = get_client()
    payload = await client.post(f"{_ENTITY_BASE}/screen", json=body)
    if _is_error(payload):
        return _clean_error(payload)
    return _project_screen(payload, bool(secondary))


@mcp.tool(annotations=read_only("Sugra Entity lookup"))
@trace_mcp_tool("sugra_entity_lookup")
async def sugra_entity_lookup(
    anchor: Annotated[
        Literal["lei", "vat"],
        Field(description="Identifier type: lei (GLEIF) or vat (EU VIES)."),
    ],
    value: Annotated[
        str,
        Field(description="The identifier value: 20-character LEI or the VAT number."),
    ],
    include: Annotated[
        list[str] | None,
        Field(
            description=(
                "Optional fuller slices to add, e.g. ownership, adverse_media. "
                "Omit for the compact default. profile and screening are already "
                "in the compact core and are not extra slices."
            ),
        ),
    ] = None,
) -> dict[str, Any]:
    """Resolve an entity by identifier and return its composed KYB envelope.

    `anchor` is `lei` (Legal Entity Identifier, resolved via the GLEIF registry)
    or `vat` (EU VAT number, validated via the EU VIES service). The result
    weaves identity, a sanctions screening signal, and - on request - ownership
    and adverse-media slices.

    The screening verdict is a SCREENING SIGNAL, not a compliance determination,
    and any PEP / adverse-media content is supplementary and non-comprehensive.
    The `disclaimer` field carries this and is always present.

    Output is COMPACT by default to protect the agent context budget:
    `{entity:{name, anchor, value, status, country}, screening:{status,
    top_matches:[...3], hit_count}, ids:{...}, disclaimer}`. Pass `include` to
    opt INTO fuller per-slice detail, e.g.
    `include=["ownership","adverse_media"]` adds those slices in full form.

    On a bad anchor or an API error this returns a clean `{error, detail}` dict
    rather than raising, so the agent can branch on `result.get("error")`.

    Args:
        anchor: Identifier type, one of `lei` or `vat`.
        value: The identifier value (the 20-char LEI code or the VAT number).
        include: Optional list of fuller slices to add, e.g.
            `["ownership", "adverse_media"]`. Omit for the compact default.
    """
    anchor_norm = (anchor or "").strip().lower()
    if anchor_norm not in _SUPPORTED_ANCHORS:
        return {
            "error": "invalid_anchor",
            "detail": (
                f"anchor must be one of {list(_SUPPORTED_ANCHORS)} "
                f"(lei via GLEIF, vat via EU VIES); got {anchor!r}"
            ),
        }

    mcp_tokens, api_tokens = _resolve_include(include)
    params: dict[str, Any] = {}
    if api_tokens:
        params["include"] = ",".join(api_tokens)

    client = get_client()
    payload = await client.get(f"{_ENTITY_BASE}/{anchor_norm}/{value}", params=params or None)
    if _is_error(payload):
        return _clean_error(payload)
    return _project_lookup(payload, anchor_norm, value, mcp_tokens)
