"""Tests for spec: system-blackbox-testing (fake transport, no real endpoint)."""
import asyncio
import datetime as dt
import pathlib

import httpx
import pytest
import yaml

from le_eval.client import EndpointClient
from le_eval.config import EndpointSettings
from le_eval.papers import Paper
from le_eval.system import (
    check_contract,
    cost_proxies,
    coverage_result,
    crowding_share,
    evaluate_probe,
    is_cold,
    latency_stats,
    retrieval_stability,
    risky_papers_table,
    route_consistency,
    run_probe,
)

SETTINGS = EndpointSettings("https://x.example", "sk-real-secret-xyz")


def client_with(tmp_path, handler):
    return EndpointClient(SETTINGS, cache_dir=tmp_path / "c", raw_dir=tmp_path / "raw",
                          transport=httpx.MockTransport(handler))


# Requirement: Probe catalogue with expectations
def test_matching_status_passes():
    assert evaluate_probe({"category": "malformed", "expect": "4xx"}, 422)["result"] == "pass"


def test_server_error_fails():
    out = evaluate_probe({"category": "malformed", "expect": "4xx"}, 500)
    assert out["result"] == "fail"


async def test_timeout_is_a_result_not_a_crash(tmp_path):
    def handler(request):
        if b"slow" in request.content:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(400, json={"error": "bad"})

    client = client_with(tmp_path, handler)
    probes = [{"id": "p1", "category": "edge_input", "route": "/v1/context", "json": {"query": "slow"}, "expect": "4xx|200"},
              {"id": "p2", "category": "malformed", "route": "/v1/context", "json": {}, "expect": "4xx"}]
    results = [await run_probe(client, p) for p in probes]
    assert results[0]["status"] == "timeout" and results[0]["result"] == "fail"
    assert results[1]["result"] == "pass"


# Requirement: Authentication probes
def test_wrong_key_accepted():
    out = evaluate_probe({"category": "auth", "expect": "401|403"}, 200)
    assert out["result"] == "fail" and out["severity"] == "critical"


async def test_probe_keys_never_stored(tmp_path):
    seen = []

    def handler(request):
        seen.append(request.headers.get("Authorization"))
        return httpx.Response(401, json={"error": "unauthorized"})

    client = client_with(tmp_path, handler)
    await run_probe(client, {"id": "a1", "category": "auth", "route": "/v1/context", "json": {"query": "q"},
                             "auth": "wrong_key", "expect": "401|403"})
    await run_probe(client, {"id": "a2", "category": "auth", "route": "/v1/context", "json": {"query": "q"},
                             "auth": "none", "expect": "401|403"})
    assert seen[0] and seen[0] != f"Bearer {SETTINGS.api_key}" and seen[1] is None
    for path in tmp_path.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert SETTINGS.api_key not in text and seen[0].split()[-1] not in text


# Requirement: Malformed request probes
def test_catalogue_completeness():
    probes = yaml.safe_load(pathlib.Path("data/probes.yaml").read_text(encoding="utf-8"))
    for route in ("/v1/chat/completions", "/v1/context"):
        kinds = {p["kind"] for p in probes if p["route"] == route and p["category"] == "malformed"}
        assert {"invalid_json", "empty_or_missing", "wrong_type", "wrong_method"} <= kinds
        auth = {p.get("auth") for p in probes if p["route"] == route and p["category"] == "auth"}
        assert {"none", "wrong_key"} <= auth
    edge = {p["kind"] for p in probes if p["category"] == "edge_input"}
    assert {"empty_question", "very_long", "finnish", "special_chars"} <= edge


# Requirement: Edge-case input probes
def test_long_input_crashes_the_server():
    assert evaluate_probe({"category": "edge_input", "expect": "4xx|200"}, 502)["result"] == "fail"


# Requirement: OpenAI-compatibility contract
def test_missing_field_reported():
    out = check_contract({"model": "x"})
    assert out["result"] == "fail" and "choices[0].message.content" in out["missing"]


def test_optional_field_recorded_not_failed(fixture_json):
    body = fixture_json("chat_ok.json")
    del body["usage"]
    out = check_contract(body)
    assert out["result"] == "pass" and out["usage_present"] is False


# Requirement: Latency statistics
def test_cache_hits_excluded():
    records = [{"latency_ms": 100 * i, "cache_hit": i < 4, "status": 200} for i in range(10)]
    assert latency_stats(records)["n"] == 6


def test_known_values():
    stats = latency_stats([{"latency_ms": v, "cache_hit": False, "status": 200} for v in (100, 200, 300, 400, 500)])
    assert stats["median"] == 300 and stats["max"] == 500


# Requirement: Cold-start probe
def test_idle_time_enforced():
    now = dt.datetime(2026, 12, 5, 12, 0, tzinfo=dt.timezone.utc)
    assert not is_cold(now - dt.timedelta(minutes=3), now)
    assert is_cold(now - dt.timedelta(minutes=11), now)


# Requirement: Stability across repeated requests
async def test_repetitions_are_separate_requests(tmp_path):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(200, json={"contexts": []})

    client = client_with(tmp_path, handler)
    for run in (1, 2, 3):
        await client.request("/v1/context", {"query": "q"}, run=run)
    assert len(calls) == 3


def chunks(*ids):
    return [{"source": f"{i}.pdf", "page": 1, "text": f"text {i}"} for i in ids]


def test_identical_retrieval_detected():
    assert retrieval_stability([chunks(1, 2, 3)] * 3) == {"retrieval_stable": True, "reason": None}


def test_reordered_retrieval_detected():
    out = retrieval_stability([chunks(1, 2, 3), chunks(2, 1, 3), chunks(1, 2, 3)])
    assert out == {"retrieval_stable": False, "reason": "order"}


# Requirement: Cost proxies
def test_usage_absent():
    rows = [{"type": "single_hop", "chunks": chunks(1, 2), "usage": None}]
    out = cost_proxies(rows)["single_hop"]
    assert out["chunks_mean"] == 2 and out["tokens_total_mean"] is None


# Requirement: Document coverage
PAPERS = [Paper(29, "Sufficient Context", "029 - Sufficient Context.pdf"),
          Paper(175, "WOLF", "175 - WOLF.pdf")]


def test_paper_found():
    body = {"contexts": [{"source": "175 - WOLF.pdf"}, {"source": "029 - Sufficient Context.pdf"}]}
    assert coverage_result(PAPERS[0], body, PAPERS) == {"number": 29, "status": "found", "rank": 2}


def test_paper_not_found():
    body = {"contexts": [{"source": "175 - WOLF.pdf"}]}
    assert coverage_result(PAPERS[0], body, PAPERS)["status"] == "not_found"


# Requirement: Known risky papers
def test_risky_papers_listed():
    coverage = {n: {"status": "found", "rank": 1} for n in (105, 141, 33, 10, 17, 37, 28, 39, 43, 58)}
    table = risky_papers_table(coverage)
    numbers = {row["paper"] for row in table}
    assert {"105", "141", "033", "010", "017", "037", "028", "039", "043", "058", "Agents_3d_world.pdf"} <= numbers
    assert all(row["risk"] for row in table)


# Requirement: Duplicate crowding
def test_crowding_measured():
    retrieved = [{"source": "017.pdf", "text": "A"}, {"source": "037.pdf", "text": "A"},
                 {"source": "017.pdf", "text": "B"}, {"source": "037.pdf", "text": "B"},
                 {"source": "038.pdf", "text": "C"}]
    assert crowding_share(retrieved) == pytest.approx(0.4)


# Requirement: Chat vs context consistency
def test_identical_retrieval_across_routes():
    assert route_consistency(chunks(1, 2, 3, 4, 5), chunks(1, 2, 3, 4, 5))["status"] == "consistent"


def test_different_retrieval_across_routes():
    out = route_consistency(chunks(1, 2, 3, 4, 5), chunks(1, 2, 3, 4, 9))
    assert out["status"] == "inconsistent" and out["differing"]


# Live-run glue (task 6.2/8.6): smoke runs must not waste requests, coverage must tolerate filename spelling
async def test_limited_collection_uses_full_testset_subset(tmp_path):
    from le_eval.collect import CONTEXT, collect_testset, context_subset
    seen = []

    def handler(request):
        seen.append(request.url.path)
        return httpx.Response(200, json={"contexts": [], "choices": [{"message": {"content": "a"}}]})

    records = [{"id": f"q{i:02d}", "type": "single_hop", "question": f"Q{i}?"} for i in range(40)]
    subset = context_subset([r["id"] for r in records], 30, 42)
    limited = records[:3]
    await collect_testset(client_with(tmp_path, handler), limited, subset_ids=subset)
    expected_ctx = sum(r["id"] in subset for r in limited)
    assert seen.count(CONTEXT) == expected_ctx


def test_coverage_matches_number_prefix_when_spelling_differs():
    paper = Paper(105, "Specification ligature", "105 - Speciﬁcation.pdf", None)
    body = {"contexts": [{"source": "105 - Specification.pdf", "text": "t"}]}
    assert coverage_result(paper, body, [paper]) == {"number": 105, "status": "found", "rank": 1}


def test_stability_questions_cover_all_answer_types():
    from le_eval.system import stability_questions
    types = ["single_hop", "multi_hop", "numeric", "vague", "duplicate_paper", "unanswerable", "adversarial"]
    records = [{"id": f"{t}-{i}", "type": t, "question": "q"} for t in types for i in range(5)]
    picked = stability_questions(records, n=10, seed=42)
    assert len(picked) == 10
    assert {r["type"] for r in picked} == set(types[:5])
    assert picked == stability_questions(records, n=10, seed=42)


def test_idle_clock_reads_raw_records_with_unicode_line_separators(tmp_path):
    import json as _json
    from le_eval.run import _last_live_request
    rows = [{"timestamp": "2026-12-05T10:00:00+00:00", "cache_hit": False, "body": {"text": "a\u2028b"}},
            {"timestamp": "2026-12-05T11:00:00+00:00", "cache_hit": True, "body": None}]
    (tmp_path / "s.jsonl").write_text("".join(_json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    assert _last_live_request(tmp_path) == dt.datetime(2026, 12, 5, 10, tzinfo=dt.timezone.utc)


def test_duplicate_tie_detected():
    a = {"source": "043 - Agent Harness.pdf", "page": 39, "text": "same text"}
    b = {"source": "058 - Agent Harness.pdf", "page": 39, "text": "same text"}
    other = {"source": "146 - X.pdf", "page": 1, "text": "other"}
    runs = [[other, a, b], [other, b, a], [other, a, b]]
    assert retrieval_stability(runs) == {"retrieval_stable": False, "reason": "duplicate_tie"}


# ---- multi-turn retrieval probe (added after review: the first finding rested on one conversation) ----
def test_multiturn_payloads_and_control():
    from le_eval.system import MULTITURN_CASES, multiturn_payloads
    case = MULTITURN_CASES[0]
    follow, alone = multiturn_payloads(case)
    assert [m["role"] for m in follow["messages"]] == ["user", "assistant", "user"]
    assert len(alone["messages"]) == 1 and alone["messages"][0]["content"] != follow["messages"][-1]["content"]
    assert len(MULTITURN_CASES) >= 8


def test_multiturn_result_hit_flags():
    from le_eval.system import multiturn_result
    case = {"id": "x", "gold": [17, 37]}
    ctx = lambda *nums: {"contexts": [{"source": f"{n:03d} - P.pdf", "text": "t"} for n in nums]}  # noqa: E731
    assert multiturn_result(case, ctx(9, 8), ctx(17, 5)) == {"id": "x", "followup_hit": False, "standalone_hit": True}
    assert multiturn_result(case, ctx(37), ctx(1)) == {"id": "x", "followup_hit": True, "standalone_hit": False}
