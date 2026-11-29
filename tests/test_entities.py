"""Sugra Entity MCP tool tests.

These tools wrap the Sugra Entity API surface (screening + composed KYB) with
compact output shaping so an agent's context budget is not flooded by the heavy
raw envelope. The tools call the API BY PATH (the bundled endpoint catalog
predates the entity endpoints), so the tests mock the shared client's GET / POST
methods rather than the catalog.
"""

from __future__ import annotations

import json
import re
from typing import Any

from sugra_api_mcp.tools import entities

# ---------------------------------------------------------------------------
# Fakes: capture the path + payload the tool sends and return a realistic,
# heavy raw envelope the compact projection must trim down.
# ---------------------------------------------------------------------------


_SCREEN_RAW = {
    "data": {
        "screening": {
            "status": "hit",
            "matches": [
                {
                    "list": "ofac_sdn",
                    "program": "UKRAINE-EO13662",
                    "restriction_type": "block",
                    "matched_name": "PUTIN, Vladimir Vladimirovich",
                    "score": 1.0,
                    "match_type": "name",
                    # Heavy / rare fields the compact shape must DROP.
                    "rationale": ["token overlap", "phonetic match", "alias hit"],
                    "source_id": "ofac-12345",
                    "list_published": "2026-06-01",
                },
                {
                    "list": "eu_consolidated",
                    "program": None,
                    "restriction_type": "block",
                    "matched_name": "PUTIN Vladimir",
                    "score": 0.93,
                    "match_type": "alias",
                    "rationale": ["alias overlap"],
                    "source_id": "eu-99",
                    "list_published": "2026-05-30",
                },
            ],
        }
    },
    "meta": {
        "product": "Sugra Entity",
        "disclaimer": (
            "Screening signal, not a compliance determination. Sugra is a "
            "technology provider, not a consumer reporting agency or sanctions "
            "authority. PEP and adverse-media coverage is supplementary and "
            "non-comprehensive."
        ),
        "list_freshness": {"ofac_sdn": "2026-06-01"},
        "stale_screening": False,
        "source": "sugra-entity",
        "request_id": "abc-123",
    },
}


_LOOKUP_RAW = {
    "data": {
        "entity": {
            "id": "sugra-ent:lei:5493001KJTIIGC8Y1R12",
            "anchor": {"lei": "5493001KJTIIGC8Y1R12"},
            "name": "Acme PLC",
            "country": "GB",
            "type": "company",
            "status": "ACTIVE",
            "field_provenance": {"name": "gleif", "country": "gleif"},
        },
        "screening": {
            "status": "review",
            "matches": [
                {"list": "ofac_sdn", "matched_name": "ACME PLC", "score": 0.88,
                 "match_type": "name", "rationale": ["x"], "source_id": "s1"},
                {"list": "eu", "matched_name": "Acme", "score": 0.81,
                 "match_type": "alias", "rationale": ["y"], "source_id": "s2"},
                {"list": "uk_ofsi", "matched_name": "ACME", "score": 0.75,
                 "match_type": "alias", "rationale": ["z"], "source_id": "s3"},
                {"list": "un", "matched_name": "Acme Ltd", "score": 0.71,
                 "match_type": "alias", "rationale": ["w"], "source_id": "s4"},
            ],
            "fifty_percent_rule": {
                "triggered": False, "ambiguous": False, "aggregate_pct": None,
                "sanctioned_owners": [], "evidence": "no sanctioned owners",
            },
        },
        "ownership": {
            "direct_parent": {"lei": "PARENT123", "name": "Acme Holdings"},
            "ultimate_parent": {"lei": "ULT999", "name": "Acme Global"},
            "psc": [],
            "truncated": False,
            "cycle_detected": False,
        },
        "adverse_media": {
            "precision": "low",
            "coverage_note": "supplementary, non-comprehensive, keyword-based",
            "articles": [{"title": "Acme probe", "url": "http://x"}],
        },
    },
    "meta": {
        "product": "Sugra Entity",
        "disclaimer": "Screening signal, not a compliance determination. ...",
        "partial": False,
        "stale_screening": False,
        "screening_id": "uuid-1",
        "match_engine_version": "1.0.0",
        "source": "sugra-entity",
    },
}


class FakeClient:
    def __init__(self, get_payload: dict[str, Any] | None = None,
                 post_payload: dict[str, Any] | None = None) -> None:
        self.calls: list[tuple[str, str, dict[str, Any] | None, dict[str, Any] | None]] = []
        self._get_payload = get_payload or {}
        self._post_payload = post_payload or {}

    async def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append(("GET", path, params, None))
        return self._get_payload

    async def post(self, path: str, json: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append(("POST", path, None, json))
        return self._post_payload

    async def request(self, method: str, path: str,
                      params: dict[str, Any] | None = None,
                      json: dict[str, Any] | None = None) -> dict[str, Any]:
        self.calls.append((method, path, params, json))
        return self._post_payload if method.upper() == "POST" else self._get_payload


# ---------------------------------------------------------------------------
# sugra_entity_screen
# ---------------------------------------------------------------------------


async def test_screen_posts_to_entity_screen_path(monkeypatch) -> None:
    fake = FakeClient(post_payload=_SCREEN_RAW)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    await entities.sugra_entity_screen(name="Vladimir Putin", country="RU")

    assert len(fake.calls) == 1
    method, path, _params, body = fake.calls[0]
    assert method == "POST"
    assert path == "/api/v1/entity/screen"
    # Optional fields with None are dropped; provided ones are sent.
    assert body == {"name": "Vladimir Putin", "country": "RU"}


async def test_screen_returns_compact_shape_and_drops_heavy_fields(monkeypatch) -> None:
    fake = FakeClient(post_payload=_SCREEN_RAW)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="Vladimir Putin")

    assert result["status"] == "hit"
    assert result["disclaimer"]  # screening-signal-not-determination carried through
    # Compact matches: ONLY name, score, list, type.
    assert result["matches"] == [
        {"name": "PUTIN, Vladimir Vladimirovich", "score": 1.0, "list": "ofac_sdn", "type": "name"},
        {"name": "PUTIN Vladimir", "score": 0.93, "list": "eu_consolidated", "type": "alias"},
    ]
    # Heavy fields gone everywhere in the projection.
    serialized = repr(result)
    for heavy in ("rationale", "source_id", "list_published", "restriction_type", "program"):
        assert heavy not in serialized


async def test_screen_omits_none_optional_params(monkeypatch) -> None:
    fake = FakeClient(post_payload=_SCREEN_RAW)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    await entities.sugra_entity_screen(
        name="Jane Doe", country=None, dob="1980-01-01", nationality=None
    )

    _method, _path, _params, body = fake.calls[0]
    assert body == {"name": "Jane Doe", "dob": "1980-01-01"}


# The API answer when the request sent dob, country or nationality: `score` is
# the adjusted score, `name_score` the name-only score before the fields moved
# it, and `secondary_fields` the outcome per field sent. With none sent the API
# still returns `name_score` (equal to `score`) and `secondary_fields: null`.
_SCREEN_RAW_SECONDARY = {
    "data": {
        "screening": {
            "status": "hit",
            "matches": [
                {
                    "list": "ofac_sdn",
                    "matched_name": "DOE, Jane",
                    "score": 1.0,
                    "name_score": 0.95,
                    "secondary_fields": {"dob": "match", "country": "match"},
                    "match_type": "name_fuzzy",
                    "rationale": ["dob 1980-01-01 matches the record"],
                    "source_id": "ofac-1",
                },
                {
                    "list": "eu_consolidated",
                    "matched_name": "DOE Janet",
                    "score": 0.8,
                    "name_score": 0.9,
                    "secondary_fields": {"dob": "contradict", "country": "unknown"},
                    "match_type": "name_fuzzy",
                    "rationale": ["dob 1980-01-01 contradicts the record"],
                    "source_id": "eu-2",
                },
            ],
        }
    },
    "meta": {"disclaimer": "Screening signal, not a compliance determination."},
}

_SCREEN_RAW_NAME_ONLY = {
    "data": {
        "screening": {
            "status": "review",
            "matches": [
                {
                    "list": "ofac_sdn",
                    "matched_name": "DOE, Jane",
                    "score": 0.95,
                    "name_score": 0.95,
                    "secondary_fields": None,
                    "match_type": "name_fuzzy",
                },
            ],
        }
    },
    "meta": {"disclaimer": "Screening signal, not a compliance determination."},
}


async def test_screen_with_dob_carries_secondary_outcomes_per_match(monkeypatch) -> None:
    fake = FakeClient(post_payload=_SCREEN_RAW_SECONDARY)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="Jane Doe", dob="1980-01-01")

    assert result["matches"] == [
        {"name": "DOE, Jane", "score": 1.0, "list": "ofac_sdn", "type": "name_fuzzy",
         "name_score": 0.95, "secondary_fields": {"dob": "match", "country": "match"}},
        {"name": "DOE Janet", "score": 0.8, "list": "eu_consolidated", "type": "name_fuzzy",
         "name_score": 0.9,
         "secondary_fields": {"dob": "contradict", "country": "unknown"}},
    ]
    # The heavy fields stay dropped in this mode too.
    assert "rationale" not in repr(result) and "source_id" not in repr(result)


async def test_screen_with_country_or_nationality_alone_carries_outcomes(monkeypatch) -> None:
    for kwargs in ({"country": "US"}, {"nationality": "US"}, {"dob": "1980"}):
        fake = FakeClient(post_payload=_SCREEN_RAW_SECONDARY)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_screen(name="Jane Doe", **kwargs)

        # The field reaches the request body and turns the outcome on: both
        # come from the one place the fields are named.
        assert fake.calls[0][3] == {"name": "Jane Doe", **kwargs}, kwargs
        assert [m["secondary_fields"] for m in result["matches"]] == [
            {"dob": "match", "country": "match"},
            {"dob": "contradict", "country": "unknown"},
        ], kwargs


async def test_screen_sends_all_three_secondary_fields_together(monkeypatch) -> None:
    fake = FakeClient(post_payload=_SCREEN_RAW_SECONDARY)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(
        name="Jane Doe", country="US", dob="1980-01-01", nationality="GB")

    assert fake.calls[0][3] == {"name": "Jane Doe", "country": "US",
                                "dob": "1980-01-01", "nationality": "GB"}
    assert all("secondary_fields" in m for m in result["matches"])


async def test_screen_with_dob_leaves_out_a_null_secondary_fields(monkeypatch) -> None:
    # One rule for both added keys: a key the API sent as null, or did not
    # send, is left out, never passed through as null.
    raw = {
        "data": {"screening": {"status": "review", "matches": [
            {"list": "ofac_sdn", "matched_name": "DOE, Jane", "score": 0.9,
             "match_type": "name_fuzzy", "name_score": 0.9,
             "secondary_fields": None},
            {"list": "ofac_sdn", "matched_name": "DOE, J", "score": 0.8,
             "match_type": "name_fuzzy", "name_score": None,
             "secondary_fields": None},
            {"list": "ofac_sdn", "matched_name": "DOE", "score": 0.75,
             "match_type": "name_fuzzy"},
        ]}},
        "meta": {},
    }
    fake = FakeClient(post_payload=raw)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="Jane Doe", dob="1980-01-01")

    assert result["matches"] == [
        {"name": "DOE, Jane", "score": 0.9, "list": "ofac_sdn", "type": "name_fuzzy",
         "name_score": 0.9},
        {"name": "DOE, J", "score": 0.8, "list": "ofac_sdn", "type": "name_fuzzy"},
        {"name": "DOE", "score": 0.75, "list": "ofac_sdn", "type": "name_fuzzy"},
    ]
    assert None not in [v for m in result["matches"] for v in m.values()]


async def test_screen_without_secondary_fields_keeps_the_four_key_match(monkeypatch) -> None:
    # The API always returns name_score; with no dob, country or nationality
    # sent the compact match stays exactly {name, score, list, type}.
    fake = FakeClient(post_payload=_SCREEN_RAW_NAME_ONLY)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="Jane Doe")

    assert result["matches"] == [
        {"name": "DOE, Jane", "score": 0.95, "list": "ofac_sdn", "type": "name_fuzzy"},
    ]


async def test_screen_with_dob_leaves_out_a_name_score_the_api_did_not_send(monkeypatch) -> None:
    raw = {
        "data": {"screening": {"status": "review", "matches": [
            {"list": "ofac_sdn", "matched_name": "DOE, Jane", "score": 0.9,
             "match_type": "name_fuzzy", "secondary_fields": {"dob": "unknown"}},
            {"list": "ofac_sdn", "matched_name": "DOE, J", "score": 0.8,
             "match_type": "name_fuzzy", "name_score": None,
             "secondary_fields": {"dob": "unrecognized"}},
        ]}},
        "meta": {},
    }
    fake = FakeClient(post_payload=raw)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="Jane Doe", dob="1980-01-01")

    assert result["matches"] == [
        {"name": "DOE, Jane", "score": 0.9, "list": "ofac_sdn", "type": "name_fuzzy",
         "secondary_fields": {"dob": "unknown"}},
        {"name": "DOE, J", "score": 0.8, "list": "ofac_sdn", "type": "name_fuzzy",
         "secondary_fields": {"dob": "unrecognized"}},
    ]


# A screen the API turned into review: no candidate matched, and the verdict is
# review only because a list is stale or not loaded. The meta names are the ones
# the API's screen route writes (stale_screening, coverage_degraded,
# lists_missing, list_freshness with a `stale` flag per list).
def _review_envelope(**meta: Any) -> dict[str, Any]:
    return {
        "data": {"screening": {"status": "review", "matches": []}},
        "meta": {"disclaimer": "Screening signal, not a compliance determination.",
                 **meta},
    }


_FRESH_ROWS = {
    "ofac_sdn": {"age_hours": 3.0, "stale": False, "max_age_hours": 48},
    "eu_consolidated": {"age_hours": 5.0, "stale": False, "max_age_hours": 48},
}


async def test_screen_review_from_a_stale_list_names_the_stale_lists(monkeypatch) -> None:
    raw = _review_envelope(
        stale_screening=True,
        coverage_degraded=False,
        lists_missing=[],
        list_freshness={
            **_FRESH_ROWS,
            "us_csl": {"age_hours": 400.0, "stale": True, "max_age_hours": 48},
            "csl_alt": {"age_hours": 300.0, "stale": True, "max_age_hours": 48},
        },
    )
    fake = FakeClient(post_payload=raw)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="Siemens")

    assert result == {
        "status": "review",
        "matches": [],
        "disclaimer": "Screening signal, not a compliance determination.",
        "review_reason": {
            "stale_screening": True,
            "list_freshness_stale": ["csl_alt", "us_csl"],
            "coverage_degraded": False,
            "lists_missing": [],
        },
    }
    # Error results carry a string `reason` (daily_limit_reached and the
    # transport reasons), so the success key has a name of its own.
    assert "reason" not in result


async def test_screen_review_reason_names_every_stale_list_as_stale_only(monkeypatch) -> None:
    # list_freshness_stale copies every list meta.list_freshness marks stale,
    # a supplementary row such as pep included: it says which lists are stale,
    # not which of them made the verdict review. The name says only that.
    raw = _review_envelope(
        stale_screening=True,
        coverage_degraded=False,
        lists_missing=[],
        list_freshness={
            **_FRESH_ROWS,
            "us_csl": {"age_hours": 400.0, "stale": True, "max_age_hours": 48},
            "pep": {"age_hours": 900.0, "stale": True},
        },
    )
    fake = FakeClient(post_payload=raw)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="Siemens")

    assert result["review_reason"]["list_freshness_stale"] == ["pep", "us_csl"]
    assert "stale_lists" not in result["review_reason"]


async def test_screen_hit_with_degraded_coverage_carries_the_review_reason(monkeypatch) -> None:
    # The key follows the trigger, not the status: a hit whose meta reports
    # degraded coverage carries it too.
    raw = _review_envelope(coverage_degraded=True, lists_missing=["uk_ofsi"])
    raw["data"]["screening"] = {"status": "hit", "matches": [
        {"list": "ofac_sdn", "matched_name": "DOE, Jane", "score": 0.97,
         "match_type": "name_exact"}]}
    fake = FakeClient(post_payload=raw)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="Jane Doe")

    assert result["status"] == "hit"
    assert result["review_reason"] == {"coverage_degraded": True,
                                       "lists_missing": ["uk_ofsi"]}


async def test_screen_with_meta_that_is_not_an_object_keeps_three_keys(monkeypatch) -> None:
    # A meta that is not an object reads as an empty one: the fallback
    # disclaimer, no review_reason, and no raise.
    for meta in (["stale_screening"], "stale", 7):
        raw = {"data": {"screening": {"status": "clear", "matches": []}}, "meta": meta}
        fake = FakeClient(post_payload=raw)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_screen(name="Jane Doe")

        assert result == {
            "status": "clear",
            "matches": [],
            "disclaimer": entities._FALLBACK_DISCLAIMER,
        }, meta


def _malformed_result(path: str, expected: str) -> dict[str, Any]:
    return {
        "error": "upstream_response_malformed",
        "detail": f"{path}: expected {expected}",
        "retry_hint": ("Retry once. If the answer is still malformed, report "
                       "that the result could not be read; do not treat it as "
                       "clear."),
    }


_MATCH = {"matched_name": "DOE, Jane", "score": 0.97, "list": "ofac_sdn",
          "match_type": "name_exact"}

# Each screening field of the wrong type, as (payload, field path, expected).
# A broken verdict is an error result in both projections, never an empty
# answer that reads as clear.
_MALFORMED_SCREENING_CASES = [
    *((payload, "response", "an object") for payload in (["data"], "data", 7)),
    *(({"data": data}, "data", "an object") for data in (["screening"], "screening", 7)),
    *(({"data": {"screening": screening}}, "data.screening", "an object")
      for screening in (["matches"], "hit", 7)),
    *(({"data": {"screening": {"status": "hit", "matches": matches}}},
       "data.screening.matches", "a list")
      for matches in (7, "DOE", {"matched_name": "DOE", "score": 1.0})),
    *(({"data": {"screening": {"status": "hit", "matches": [_MATCH, bad]}}},
       "data.screening.matches[1]", "an object")
      for bad in ("DOE", 7, None, ["x"])),
]


async def test_screen_with_a_screening_field_of_the_wrong_type_is_an_error(
    monkeypatch,
) -> None:
    for payload, path, expected in _MALFORMED_SCREENING_CASES:
        fake = FakeClient(post_payload=payload)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_screen(name="Jane Doe")

        assert result == _malformed_result(path, expected), payload


async def test_screen_without_a_string_status_is_an_error(monkeypatch) -> None:
    # The screen never answers without a verdict: a status that is absent,
    # null or not a string, an absent or null screening or data included, is
    # an error result naming the field.
    for payload in ({"data": {"screening": {"matches": []}}},
                    {"data": {"screening": {"status": None, "matches": []}}},
                    {"data": {"screening": {"status": 1, "matches": []}}},
                    {"data": {"screening": {"status": ["hit"], "matches": []}}},
                    {"data": {}},
                    {"data": None, "meta": {"disclaimer": "Signal only."}},
                    {"data": {"screening": None}},
                    {"meta": {"disclaimer": "Signal only."}}):
        fake = FakeClient(post_payload=payload)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_screen(name="Jane Doe")

        assert result == _malformed_result("data.screening.status", "a string"), payload


async def test_screen_passes_any_string_status_and_reads_absent_matches_as_none(
    monkeypatch,
) -> None:
    # A string status is passed through as the API sent it, not checked
    # against a list; an absent or null matches reads as no matches.
    for screening in ({"status": "pending"}, {"status": "clear", "matches": None}):
        raw = {"data": {"screening": screening}, "meta": {"disclaimer": "Signal only."}}
        fake = FakeClient(post_payload=raw)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_screen(name="Jane Doe")

        assert result == {"status": screening["status"], "matches": [],
                          "disclaimer": "Signal only."}, screening


async def test_screen_with_a_list_of_object_matches_projects_each(monkeypatch) -> None:
    raw = {"data": {"screening": {"status": "hit", "matches": [_MATCH, _MATCH]}},
           "meta": {"disclaimer": "Signal only."}}
    fake = FakeClient(post_payload=raw)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="Jane Doe")

    compact = {"name": "DOE, Jane", "score": 0.97, "list": "ofac_sdn",
               "type": "name_exact"}
    assert result == {"status": "hit", "matches": [compact, compact],
                      "disclaimer": "Signal only."}


async def test_a_malformed_answer_is_a_tool_error_with_its_own_span_code(monkeypatch) -> None:
    # Through the server, the malformed result is a tool error like any other
    # error result: isError on the protocol, the same payload, and its own
    # allowlisted code on the span.
    from mcp.shared.memory import create_connected_server_and_client_session

    from sugra_api_mcp import observability, server
    from tests.test_request_credentials import _CaptureTracer

    monkeypatch.setenv("SUGRA_API_KEY", "dummy")
    tracer = _CaptureTracer()
    monkeypatch.setattr(observability, "_TRACER", tracer)
    fake = FakeClient(post_payload={"data": {"screening": "hit"}})
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    async with create_connected_server_and_client_session(server.mcp) as session:
        result = await session.call_tool("sugra_entity_screen", {"name": "Jane Doe"})

    assert result.isError is True
    payload = (result.structuredContent if result.structuredContent is not None
               else json.loads(result.content[0].text))
    assert payload == _malformed_result("data.screening", "an object")
    [span] = tracer.spans
    assert span.attributes["mcp.error.code"] == "upstream_response_malformed"
    assert span.attributes["mcp.success"] is False


async def test_screen_review_from_missing_lists_names_them(monkeypatch) -> None:
    raw = _review_envelope(
        stale_screening=False,
        coverage_degraded=True,
        lists_missing=["un_consolidated", "uk_ofsi"],
        list_freshness=_FRESH_ROWS,
    )
    fake = FakeClient(post_payload=raw)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="Acme")

    assert result["review_reason"] == {
        "stale_screening": False,
        "list_freshness_stale": [],
        "coverage_degraded": True,
        "lists_missing": ["uk_ofsi", "un_consolidated"],
    }


async def test_screen_with_fresh_full_lists_has_no_reason_key(monkeypatch) -> None:
    # The answer with no trigger is the same dict as before the review_reason
    # key existed: three keys, nothing added. A stale row in
    # list_freshness alone (a supplementary list the API does not let move
    # the verdict) is not a reason either.
    for rows in (_FRESH_ROWS,
                 {**_FRESH_ROWS, "pep": {"age_hours": 900.0, "stale": True}}):
        raw = _review_envelope(stale_screening=False, coverage_degraded=False,
                               lists_missing=[], list_freshness=rows)
        raw["data"]["screening"]["status"] = "clear"
        fake = FakeClient(post_payload=raw)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_screen(name="Jane Doe")

        assert result == {
            "status": "clear",
            "matches": [],
            "disclaimer": "Screening signal, not a compliance determination.",
        }
    # The long-standing hit fixture, whose meta carries no trigger, keeps its
    # three keys too.
    fake = FakeClient(post_payload=_SCREEN_RAW)
    monkeypatch.setattr(entities, "get_client", lambda: fake)
    result = await entities.sugra_entity_screen(name="Vladimir Putin")
    assert set(result) == {"status", "matches", "disclaimer"}


async def test_review_reason_reads_malformed_meta_without_raising(monkeypatch) -> None:
    cases = [
        # meta that is not an object at all: no review_reason, no raise.
        ("not a dict", None),
        (["stale_screening"], None),
        # The flags as strings are not read as true.
        ({"stale_screening": "true", "coverage_degraded": "yes"}, None),
        ({"lists_missing": "csl"}, None),
        # A reason is found, and each field that cannot be read is left out.
        ({"stale_screening": True, "list_freshness": "2026-06-01",
          "coverage_degraded": None, "lists_missing": {"a": 1}},
         {"stale_screening": True}),
        ({"stale_screening": True,
          "list_freshness": {"a": "stale", "b": {"stale": "true"}, 7: {"stale": True},
                             "c": {"stale": True}, "d": None}},
         {"stale_screening": True, "list_freshness_stale": ["c"]}),
        ({"coverage_degraded": 1, "lists_missing": ["x", 3, None, "x", "a"]},
         {"lists_missing": ["a", "x"]}),
    ]
    for meta, expected in cases:
        raw = {"data": {"screening": {"status": "review", "matches": []}}, "meta": meta}
        assert entities._review_reason(meta) == expected, meta
        # Through the tool too, a meta that is not an object included.
        fake = FakeClient(post_payload=raw)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)
        result = await entities.sugra_entity_screen(name="x")
        assert "reason" not in result, meta
        if expected is None:
            assert "review_reason" not in result, meta
        else:
            assert result["review_reason"] == expected, meta


def _screen_tool_schema() -> dict[str, Any]:
    import asyncio

    from sugra_api_mcp import tools  # noqa: F401  (import registers all tools)
    from sugra_api_mcp.server import mcp

    tool = next(t for t in asyncio.run(mcp.list_tools()) if t.name == "sugra_entity_screen")
    return {"description": tool.description, "properties": tool.inputSchema["properties"]}


def _flat(text: str) -> str:
    return " ".join(text.split())


# The screen's former success key, `reason`, in each way a description can
# name it as a key: backticked, quoted, bare right after "carry" or
# "carries", or bare as a key inside a `{...}` shape, listed or followed by
# its value after a colon. The quote class holds the two quote characters
# and nothing else.
_QUOTE = "[" + '"' + "'" + "]"
_OLD_KEY = re.compile(
    r"`reason`"
    + "|" + _QUOTE + "reason" + _QUOTE
    + r"|\bcarr(?:y|ies)\s+reason\b"
    + r"|[{,]\s*reason\??\s*[,}:]"
)


def test_the_old_key_pattern_catches_every_key_spelling() -> None:
    for text in ("An answer can also carry `reason`, with",
                 "An answer can also carry reason, with",
                 "the answer carries reason when",
                 'the "reason" key', "the 'reason' key",
                 "`{status, matches, disclaimer, reason?}`",
                 "{status, reason, disclaimer}",
                 # A bare key with its value after a colon, first or later.
                 "{status: clear, reason: stale_screening}",
                 "{reason: stale_screening, status: review}",
                 "{status: review, reason?: stale_screening}"):
        assert _OLD_KEY.search(text), text
    for text in ("carry `review_reason`, which", "for that reason, the API",
                 "the reason is", "review_reason",
                 "{status: review, review_reason: {stale_screening: true}}",
                 "the reason: a stale list", "\\reason\\"):
        assert _OLD_KEY.search(text) is None, text
    # The quote class is the two quote characters only, with no backslash.
    assert "[" + '"' + "'" + "]reason" in _OLD_KEY.pattern
    assert "[" + "\\" not in _OLD_KEY.pattern


def test_screen_texts_wording_is_pinned(monkeypatch) -> None:
    # Only the wording is pinned here: the tool forwards dob, country and
    # nationality and projects the answer, and the scoring behind it is the
    # API's to test, not this repository's.
    monkeypatch.setenv("SUGRA_API_KEY", "dummy")
    schema = _screen_tool_schema()
    props = schema["properties"]
    description = _flat(schema["description"])

    forwarded = "Forwarded to the API, which re-scores and re-orders the name candidates."
    assert props["country"]["description"] == (
        "Optional ISO 3166-1 alpha-2 country code. " + forwarded)
    assert props["dob"]["description"] == (
        "Optional date of birth for a person, YYYY-MM-DD. " + forwarded)
    assert props["nationality"]["description"] == (
        "Optional nationality, ISO 3166-1 alpha-2 country code. " + forwarded)
    for arg_line in ("country: Optional ISO 3166-1 alpha-2 country code.",
                     "dob: Optional date of birth for a person, YYYY-MM-DD.",
                     "nationality: Optional nationality, ISO 3166-1 alpha-2 "
                     "country code."):
        assert arg_line in description, arg_line
    # Only the one input format each field names: no year-only dob claim.
    assert "or YYYY" not in description
    assert all("or YYYY" not in p["description"] for p in props.values())
    assert ("Optional `dob`, `country` and `nationality` are forwarded to the "
            "Sugra API, which re-scores and re-orders the candidates the name "
            "screen found; it never adds or removes one.") in description
    # The shape is stated once, with the two conditional keys inline.
    assert ("`{status, matches:[{name, score, list, type, name_score?, "
            "secondary_fields?}], disclaimer}`") in description
    assert "{name, score, list, type}]" not in description
    assert ("A match carries `name_score` and `secondary_fields` only when the "
            "call sends `dob`, `country` or `nationality` and the API returns "
            "them.") in description
    # One sentence per key, word for word: the name-only score and the outcome
    # tokens, with nothing on how the API weighs a field. The name_score
    # sentence points at the re-scoring the paragraph above already states;
    # it adds no direction or size of the change.
    assert ("`name_score` is the match score from the name alone, before the "
            "API re-scores the match with those fields.") in description
    assert ("`secondary_fields` gives, for each of those fields the call sent, "
            "how the list record compares: `match`, `near`, `contradict`, "
            "`unknown` or `unrecognized`.") in description
    # The review key, word for word: any status, only the fields the API
    # sent, and the stale-list field names lists, not the cause.
    assert ("An answer with any `status` can also carry `review_reason`, which "
            "holds whichever of `stale_screening`, `list_freshness_stale`, "
            "`coverage_degraded` and `lists_missing` the API sent. "
            "`list_freshness_stale` names the lists marked stale, not the cause "
            "of the verdict.") in description
    # The old key in none of its key spellings: backticked, quoted, bare after
    # "carry", or bare as a key of the shape. The English word stays allowed.
    assert _OLD_KEY.search(description) is None, description
    assert _OLD_KEY.search("for that reason, the API") is None
    assert "stale_lists" not in description

    # Claims about the API's scoring this repository cannot show stay out.
    texts = [description, *(p["description"] for p in props.values())]
    for text in texts:
        for absent in ("two or more years", "within one year", "alpha-3",
                       "English name", "count once", "weighs less",
                       "never demoted", "narrow", "turn `clear`", "adjusted score",
                       "raises", "demot", "weigh", "boost", "penali", "lower the",
                       "higher score"):
            assert absent.lower() not in text.lower(), (absent, text)
        assert chr(0x2014) not in text  # no em dash in public copy


async def test_screen_propagates_api_error_as_clean_dict(monkeypatch) -> None:
    fake = FakeClient(post_payload={"error": "auth_failed", "status_code": 401,
                                    "url": "https://sugra.ai/api/v1/entity/screen"})
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_screen(name="x")

    assert result["error"] == "auth_failed"
    assert "detail" in result


# ---------------------------------------------------------------------------
# sugra_entity_lookup
# ---------------------------------------------------------------------------


async def test_lookup_gets_composed_path(monkeypatch) -> None:
    fake = FakeClient(get_payload=_LOOKUP_RAW)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    await entities.sugra_entity_lookup(anchor="lei", value="5493001KJTIIGC8Y1R12")

    assert len(fake.calls) == 1
    method, path, _params, _body = fake.calls[0]
    assert method == "GET"
    assert path == "/api/v1/entity/lei/5493001KJTIIGC8Y1R12"


async def test_lookup_with_meta_that_is_not_an_object_reads_it_as_empty(monkeypatch) -> None:
    # A meta that is not an object reads as an empty one: the fallback
    # disclaimer, no partial flag, the compact core intact, and no raise.
    for meta in (["partial"], "partial", 7):
        raw = {**_LOOKUP_RAW, "meta": meta}
        fake = FakeClient(get_payload=raw)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_lookup(anchor="lei",
                                                    value="5493001KJTIIGC8Y1R12")

        assert "error" not in result, meta
        assert result["disclaimer"] == entities._FALLBACK_DISCLAIMER, meta
        assert "partial" not in result, meta
        assert result["entity"]["name"] == "Acme PLC", meta
        assert result["screening"]["hit_count"] == 4, meta


async def test_lookup_with_a_screening_field_of_the_wrong_type_is_an_error(
    monkeypatch,
) -> None:
    # The lookup's screening block is a verdict too: the same cases as the
    # screen are the same error result, never an empty block or a hit_count
    # with matches dropped.
    for payload, path, expected in _MALFORMED_SCREENING_CASES:
        fake = FakeClient(get_payload=payload)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_lookup(
            anchor="lei", value="5493001KJTIIGC8Y1R12", include=["ownership"])

        assert result == _malformed_result(path, expected), payload


_LOOKUP_DATA_WITHOUT_SCREENING = {k: v for k, v in _LOOKUP_RAW["data"].items()
                                  if k != "screening"}


async def test_lookup_without_a_screening_verdict_is_an_error_but_null_matches_are_none(
    monkeypatch,
) -> None:
    # An answer with no screening verdict never reads as a clean lookup: an
    # absent or null data, or an absent or null screening on an answer the
    # API did not mark partial, is the error result naming the field. A
    # screening with a string status and absent or null matches still reads
    # as no matches.
    for raw, path in (
        ({"meta": {"disclaimer": "Signal only."}}, "data"),
        ({"data": None, "meta": {"disclaimer": "Signal only."}}, "data"),
        ({**_LOOKUP_RAW, "data": _LOOKUP_DATA_WITHOUT_SCREENING}, "data.screening"),
        ({**_LOOKUP_RAW, "data": {**_LOOKUP_RAW["data"], "screening": None}},
         "data.screening"),
    ):
        fake = FakeClient(get_payload=raw)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_lookup(anchor="lei", value="REQUESTED")

        assert result == _malformed_result(path, "an object"), raw
    for matches in ({"matches": None}, {}):
        data = {**_LOOKUP_RAW["data"], "screening": {"status": "clear", **matches}}
        fake = FakeClient(get_payload={**_LOOKUP_RAW, "data": data})
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_lookup(anchor="lei",
                                                    value="5493001KJTIIGC8Y1R12")

        assert result["screening"] == {"status": "clear", "top_matches": [],
                                       "hit_count": 0}, matches
        assert result["entity"]["name"] == "Acme PLC", matches


async def test_lookup_without_a_data_envelope_is_an_error(monkeypatch) -> None:
    # The API always sends data on a lookup answer; an absent or null one is
    # malformed, whatever meta says, a partial answer included.
    for meta in ({"disclaimer": "Signal only."}, {"partial": True}, None):
        for raw in ({"meta": meta}, {"data": None, "meta": meta}):
            fake = FakeClient(get_payload=raw)
            monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

            result = await entities.sugra_entity_lookup(
                anchor="lei", value="5493001KJTIIGC8Y1R12", include=["ownership"])

            assert result == _malformed_result("data", "an object"), raw


async def test_lookup_with_a_screening_without_a_string_status_is_an_error(
    monkeypatch,
) -> None:
    # A present screening object carries the verdict in status: absent, null,
    # a number or a list is the error result, as in the screen, partial or
    # not.
    for status in ({}, {"status": None}, {"status": 1}, {"status": ["hit"]}):
        for partial in (False, True):
            screening = {**_LOOKUP_RAW["data"]["screening"]}
            del screening["status"]
            raw = {"data": {**_LOOKUP_RAW["data"], "screening": {**screening, **status}},
                   "meta": {**_LOOKUP_RAW["meta"], "partial": partial}}
            fake = FakeClient(get_payload=raw)
            monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

            result = await entities.sugra_entity_lookup(anchor="lei",
                                                        value="5493001KJTIIGC8Y1R12")

            assert result == _malformed_result("data.screening.status", "a string"), raw


async def test_lookup_with_no_screening_on_a_partial_answer_reads_as_partial(
    monkeypatch,
) -> None:
    # The API leaves data.screening null only for an entity with no real
    # name (it never screens an empty name), and then marks the answer
    # partial. That answer stays a partial one: no status, no matches, and
    # partial true, so it is never read as clean.
    for data in (_LOOKUP_DATA_WITHOUT_SCREENING,
                 {**_LOOKUP_RAW["data"], "screening": None}):
        raw = {"data": data, "meta": {**_LOOKUP_RAW["meta"], "partial": True}}
        fake = FakeClient(get_payload=raw)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_lookup(anchor="lei",
                                                    value="5493001KJTIIGC8Y1R12")

        assert result["screening"] == {"status": None, "top_matches": [],
                                       "hit_count": 0}, data
        assert result["partial"] is True, data
        assert result["entity"]["name"] == "Acme PLC", data
        assert result["disclaimer"] == _LOOKUP_RAW["meta"]["disclaimer"], data


async def test_lookup_partial_answer_without_screening_projects_ids_and_requested_slices(
    monkeypatch,
) -> None:
    # The partial no-name answer is read in full: only screening is empty.
    # With ownership and adverse_media requested, the ids, the entity, the
    # disclaimer and both slices come out exactly as on a full answer.
    include = ["ownership", "adverse_media"]
    fake = FakeClient(get_payload=_LOOKUP_RAW)
    monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)
    full = await entities.sugra_entity_lookup(
        anchor="lei", value="5493001KJTIIGC8Y1R12", include=include)
    # The reference slices are non-empty, so an emptied fixture cannot turn
    # the reference into an empty value an empty projection would match.
    assert full["ownership"] and full["adverse_media"]
    # The disclaimer is compared with the fixture's own text: the projection
    # falls back to a non-empty text when the fixture carries none, so a
    # truthy check would pass on an emptied fixture. The fixture's text is
    # asserted non-empty and different from the fallback first, so the
    # equality cannot be met by the fallback.
    fixture_disclaimer = _LOOKUP_RAW["meta"]["disclaimer"]
    assert fixture_disclaimer
    assert fixture_disclaimer != entities._FALLBACK_DISCLAIMER
    assert full["disclaimer"] == fixture_disclaimer
    # The key-set comparison below holds only while the full answer is not
    # marked partial, and the keys of the full answer are pinned outright.
    assert "partial" not in full
    assert set(full) == {"entity", "screening", "ids", "disclaimer",
                         "ownership", "adverse_media"}
    assert full["ownership"] == _LOOKUP_RAW["data"]["ownership"]
    assert full["adverse_media"] == _LOOKUP_RAW["data"]["adverse_media"]
    assert full["ids"] == {"id": "sugra-ent:lei:5493001KJTIIGC8Y1R12",
                           "lei": "5493001KJTIIGC8Y1R12"}

    for data in (_LOOKUP_DATA_WITHOUT_SCREENING,
                 {**_LOOKUP_RAW["data"], "screening": None}):
        raw = {"data": data, "meta": {**_LOOKUP_RAW["meta"], "partial": True}}
        fake = FakeClient(get_payload=raw)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_lookup(
            anchor="lei", value="5493001KJTIIGC8Y1R12", include=include)

        assert result["partial"] is True, data
        assert result["screening"] == {"status": None, "top_matches": [],
                                       "hit_count": 0}, data
        assert result["entity"] == full["entity"], data
        assert result["ids"] == full["ids"], data
        assert result["disclaimer"] == full["disclaimer"], data
        assert result["ownership"] == full["ownership"], data
        assert result["adverse_media"] == full["adverse_media"], data
        assert set(result) == set(full) | {"partial"}, data
        assert set(result) == {"entity", "screening", "ids", "disclaimer",
                               "ownership", "adverse_media", "partial"}, data


async def test_lookup_with_no_screening_and_no_partial_mark_is_an_error(
    monkeypatch,
) -> None:
    # Fail closed: without meta.partial set to true, an absent or null
    # screening is the error result. A partial that is false, absent, a
    # truthy value that is not true, or a meta that is not an object does
    # not open the partial read.
    for meta in ({**_LOOKUP_RAW["meta"], "partial": False},
                 {"disclaimer": "Signal only."},
                 {"partial": "true"}, {"partial": 1}, ["partial"], None):
        for data in (_LOOKUP_DATA_WITHOUT_SCREENING,
                     {**_LOOKUP_RAW["data"], "screening": None}):
            fake = FakeClient(get_payload={"data": data, "meta": meta})
            monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

            result = await entities.sugra_entity_lookup(anchor="lei",
                                                        value="5493001KJTIIGC8Y1R12")

            assert result == _malformed_result("data.screening", "an object"), (meta, data)


def test_screening_parts_raises_on_an_error_and_never_returns_one() -> None:
    # The error never comes back as a value a caller could unpack as the
    # three parts: it is raised, and the success is a named result.
    try:
        entities._screening_parts({"data": {"screening": "hit"}})
    except entities._MalformedAnswer as exc:
        assert exc.result() == _malformed_result("data.screening", "an object")
    else:
        raise AssertionError("a malformed screening must raise")
    parts = entities._screening_parts({"data": {"screening": {"status": "hit"}}})
    assert isinstance(parts, entities._ScreeningParts)
    assert parts.screening == {"status": "hit"}
    assert parts.matches == []


async def test_lookup_with_entity_that_is_not_an_object_reads_it_as_empty(monkeypatch) -> None:
    # A truthy data.entity that is not an object reads as an empty one; the
    # screening block is still read.
    for entity in (["Acme PLC"], "Acme PLC"):
        raw = {**_LOOKUP_RAW, "data": {**_LOOKUP_RAW["data"], "entity": entity}}
        fake = FakeClient(get_payload=raw)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_lookup(anchor="lei",
                                                    value="5493001KJTIIGC8Y1R12")

        assert result["entity"] == {"name": None, "anchor": "lei",
                                    "value": "5493001KJTIIGC8Y1R12",
                                    "status": None, "country": None}, entity
        assert result["ids"] == {}, entity
        assert result["screening"]["hit_count"] == 4, entity


async def test_lookup_with_anchor_that_is_not_an_object_reads_it_as_empty(monkeypatch) -> None:
    # A truthy data.entity.anchor that is not an object reads as an empty
    # one: the requested value stands in, no anchor ids, and no raise.
    for anchor_block in (["5493001KJTIIGC8Y1R12"], "5493001KJTIIGC8Y1R12"):
        entity = {**_LOOKUP_RAW["data"]["entity"], "anchor": anchor_block}
        raw = {**_LOOKUP_RAW, "data": {**_LOOKUP_RAW["data"], "entity": entity}}
        fake = FakeClient(get_payload=raw)
        monkeypatch.setattr(entities, "get_client", lambda fake=fake: fake)

        result = await entities.sugra_entity_lookup(anchor="lei", value="REQUESTED")

        assert result["entity"]["value"] == "REQUESTED", anchor_block
        assert result["entity"]["name"] == "Acme PLC", anchor_block
        assert "lei" not in result["ids"], anchor_block
        assert result["ids"]["id"] == "sugra-ent:lei:5493001KJTIIGC8Y1R12", anchor_block


async def test_lookup_compact_default_shape(monkeypatch) -> None:
    fake = FakeClient(get_payload=_LOOKUP_RAW)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_lookup(anchor="lei", value="5493001KJTIIGC8Y1R12")

    # entity: name, anchor, value, status, country
    assert result["entity"] == {
        "name": "Acme PLC",
        "anchor": "lei",
        "value": "5493001KJTIIGC8Y1R12",
        "status": "ACTIVE",
        "country": "GB",
    }
    # screening: status, top 3 matches (name+score+list), hit_count
    assert result["screening"]["status"] == "review"
    assert result["screening"]["hit_count"] == 4
    assert len(result["screening"]["top_matches"]) == 3
    assert result["screening"]["top_matches"][0] == {
        "name": "ACME PLC", "score": 0.88, "list": "ofac_sdn"
    }
    # ids block present
    assert result["ids"]["id"] == "sugra-ent:lei:5493001KJTIIGC8Y1R12"
    assert result["ids"]["lei"] == "5493001KJTIIGC8Y1R12"
    # disclaimer always present
    assert result["disclaimer"]
    # Default mode does NOT carry full ownership / adverse slices.
    assert "ownership" not in result
    assert "adverse_media" not in result


async def test_lookup_include_opts_into_fuller_slices(monkeypatch) -> None:
    fake = FakeClient(get_payload=_LOOKUP_RAW)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_lookup(
        anchor="lei", value="5493001KJTIIGC8Y1R12",
        include=["ownership", "adverse_media"],
    )

    # Compact core is still there.
    assert result["entity"]["name"] == "Acme PLC"
    # Opted-in slices appear in fuller form.
    assert result["ownership"]["direct_parent"]["name"] == "Acme Holdings"
    assert result["ownership"]["ultimate_parent"]["lei"] == "ULT999"
    assert result["adverse_media"]["precision"] == "low"
    # Adverse content carries the non-comprehensive coverage note.
    assert result["adverse_media"]["coverage_note"]


async def test_lookup_include_passes_through_to_api_query(monkeypatch) -> None:
    fake = FakeClient(get_payload=_LOOKUP_RAW)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    await entities.sugra_entity_lookup(
        anchor="lei", value="L1", include=["ownership", "adverse_media"]
    )

    _method, _path, params, _body = fake.calls[0]
    # The API uses `adverse` (not `adverse_media`) as the include token.
    assert params is not None
    assert "include" in params
    assert "ownership" in params["include"]
    assert "adverse" in params["include"]


async def test_lookup_rejects_bad_anchor_without_calling_api(monkeypatch) -> None:
    fake = FakeClient(get_payload=_LOOKUP_RAW)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_lookup(anchor="ssn", value="123")

    assert result["error"] == "invalid_anchor"
    assert "lei" in result["detail"] and "vat" in result["detail"]
    assert fake.calls == []


async def test_lookup_propagates_api_error_as_clean_dict(monkeypatch) -> None:
    fake = FakeClient(get_payload={"error": "entity not found for lei:L1",
                                   "status_code": 404,
                                   "url": "https://sugra.ai/api/v1/entity/lei/L1"})
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_lookup(anchor="lei", value="L1")

    assert result["error"]
    assert "detail" in result
    # Must NOT raise and must NOT pretend the entity exists.
    assert "entity" not in result


async def test_lookup_vat_anchor_uses_vat_path(monkeypatch) -> None:
    vat_raw = {
        "data": {
            "entity": {
                "id": "sugra-ent:vat:DE123456789",
                "anchor": {"vat": "DE123456789"},
                "name": "Beispiel GmbH",
                "country": "DE",
                "type": "company",
                "status": "valid",
            },
            "screening": {"status": "clear", "matches": [], "fifty_percent_rule": {}},
        },
        "meta": {"disclaimer": "Screening signal, not a compliance determination."},
    }
    fake = FakeClient(get_payload=vat_raw)
    monkeypatch.setattr(entities, "get_client", lambda: fake)

    result = await entities.sugra_entity_lookup(anchor="vat", value="DE123456789")

    _method, path, _params, _body = fake.calls[0]
    assert path == "/api/v1/entity/vat/DE123456789"
    assert result["entity"]["anchor"] == "vat"
    assert result["screening"]["hit_count"] == 0


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def test_entity_tools_are_registered(monkeypatch) -> None:
    monkeypatch.setenv("SUGRA_API_KEY", "dummy")
    import asyncio

    from sugra_api_mcp import tools  # noqa: F401  (import registers all tools)
    from sugra_api_mcp.server import mcp

    names = {t.name for t in asyncio.run(mcp.list_tools())}
    assert "sugra_entity_screen" in names
    assert "sugra_entity_lookup" in names


# ---------------------------------------------------------------------------
# Error contract parity with call_endpoint (MCP-Imp-1)
# ---------------------------------------------------------------------------


def test_clean_error_passes_through_transport_fields() -> None:
    """The client's structured transport errors carry retry guidance and
    timing; _clean_error must forward them, not strip them, so the entity
    tools keep contract parity with call_endpoint."""
    cleaned = entities._clean_error(
        {
            "error": "upstream_timeout",
            "reason": "ReadTimeout",
            "status_code": None,
            "elapsed_ms": 30012,
            "url": "https://sugra.ai/api/v1/entity/lei/X/screen",
            "retry_hint": "Retry once.",
            "timeout_s": 30.0,
        }
    )

    assert cleaned["error"] == "upstream_timeout"
    assert cleaned["reason"] == "ReadTimeout"
    assert cleaned["retry_hint"] == "Retry once."
    assert cleaned["elapsed_ms"] == 30012
    assert cleaned["timeout_s"] == 30.0


def test_clean_error_stays_compact_for_plain_http_errors() -> None:
    """Plain HTTP errors (no transport fields) keep the original compact
    {error, detail} shape plus retry_after when the API sent one."""
    cleaned = entities._clean_error(
        {
            "error": "Rate limit exceeded",
            "status_code": 429,
            "url": "https://sugra.ai/api/v1/entity/lei/X/screen",
            "elapsed_ms": 120,
            "retry_after": 12,
        }
    )

    assert cleaned["error"] == "Rate limit exceeded"
    assert "HTTP 429" in cleaned["detail"]
    assert cleaned["retry_after"] == 12
    assert "reason" not in cleaned
