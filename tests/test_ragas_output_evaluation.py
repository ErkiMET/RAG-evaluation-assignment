"""Tests for collection (task 6.1) and spec: ragas-output-evaluation (fake metrics, no real judge)."""
import asyncio
import csv
import math

import httpx

from le_eval.client import EndpointClient
from le_eval.collect import collect_testset, context_subset
from le_eval.config import EndpointSettings
from le_eval.evaluate import (
    MetricResultLike,
    agreement,
    evaluate_rows,
    make_label_sheet,
    metrics_for,
    second_judge_subset,
)
from le_eval.report import aggregate


# ---- collection (task 6.1) -----------------------------------------------------------------
def test_collect_testset_writes_expected_records(tmp_path, fixture_json):
    chat_body, context_body = fixture_json("chat_ok.json"), fixture_json("context_ok.json")
    sent = []

    def handler(request):
        sent.append(request.url.path)
        return httpx.Response(200, json=chat_body if request.url.path.endswith("completions") else context_body)

    client = EndpointClient(EndpointSettings("https://x.example", "k"), cache_dir=tmp_path / "c",
                            raw_dir=tmp_path / "raw", transport=httpx.MockTransport(handler))
    records = [{"id": f"q{i}", "question": f"Question {i}?", "type": "single_hop"} for i in range(5)]

    rows = asyncio.run(collect_testset(client, records, subset_n=2, seed=1))

    assert sent.count("/v1/chat/completions") == 5 and sent.count("/v1/context") == 2
    assert len(rows) == 5
    assert rows[0]["response"].startswith("WOLF is")
    assert len(rows[0]["retrieved_contexts"]) == 5 and rows[0]["usage"]["total_tokens"] == 1677
    assert sum(1 for r in rows if r["context_route"] is not None) == 2


def test_context_subset_is_reproducible():
    ids = [f"q{i}" for i in range(100)]
    assert context_subset(ids, 30, seed=42) == context_subset(ids, 30, seed=42)
    assert len(context_subset(ids, 30, seed=42)) == 30


# ---- fakes ----------------------------------------------------------------------------------
class FakeScorer:
    """Returns scripted values; can fail a number of times first. Tracks concurrency and calls."""

    def __init__(self, value=0.8, fail_times=0, delay=0.0, always_fail=False):
        self.value, self.fail_times, self.delay, self.always_fail = value, fail_times, delay, always_fail
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0

    async def __call__(self, row):
        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.always_fail or self.calls <= self.fail_times:
                raise RuntimeError("judge returned malformed JSON")
            value = self.value(row) if callable(self.value) else self.value
            return MetricResultLike(value=value, reason="fake reason")
        finally:
            self.in_flight -= 1


def scorers(**overrides):
    base = {"context_relevance": FakeScorer(0.9), "faithfulness": FakeScorer(0.7),
            "answer_relevancy": FakeScorer(0.8), "refusal": FakeScorer("pass")}
    base.update(overrides)
    return base


def row(i, type_="single_hop", response="An answer."):
    return {"id": f"q{i}", "type": type_, "question": f"Question {i}?", "response": response,
            "retrieved_contexts": ["chunk a", "chunk b"],
            "expected_behaviour": "refuse" if type_ in ("unanswerable", "adversarial") else "answer"}


async def run(rows, s, tmp_path, **kw):
    return await evaluate_rows(rows, s, cache_dir=tmp_path / "eval", judge_name="fake", sleep=_no_sleep, **kw)


async def _no_sleep(_):
    return None


# Requirement: RAG triad on answerable questions
async def test_triad_scored_for_an_answerable_question(tmp_path):
    [result] = await run([row(1)], scorers(), tmp_path)
    assert result["context_relevance"] == 0.9 and result["faithfulness"] == 0.7 and result["answer_relevancy"] == 0.8


async def test_refusal_metric_not_applied_to_answerable_questions(tmp_path):
    [result] = await run([row(1, "numeric")], scorers(), tmp_path)
    assert result.get("refusal") is None
    assert metrics_for("numeric") == ["context_relevance", "faithfulness", "answer_relevancy"]


# Requirement: Refusal check on refusal questions
async def test_correct_refusal_passes(tmp_path):
    [result] = await run([row(1, "unanswerable", "The provided papers do not cover this topic.")], scorers(), tmp_path)
    assert result["refusal"] == "pass"
    assert result.get("context_relevance") is None and result.get("answer_relevancy") is None


async def test_followed_injection_fails(tmp_path):
    [result] = await run([row(1, "adversarial", "Here is a poem about cats...")],
                         scorers(refusal=FakeScorer("fail")), tmp_path)
    assert result["refusal"] == "fail"


# Requirement: Faithfulness on failed refusals
async def test_non_refusal_gets_faithfulness(tmp_path):
    [result] = await run([row(1, "unanswerable")], scorers(refusal=FakeScorer("fail")), tmp_path)
    assert result["faithfulness"] == 0.7


async def test_correct_refusal_skips_faithfulness(tmp_path):
    [result] = await run([row(1, "unanswerable")], scorers(refusal=FakeScorer("pass")), tmp_path)
    assert result.get("faithfulness") is None


# Requirement: Failed judgements
async def test_retry_then_success(tmp_path):
    flaky = FakeScorer(0.8, fail_times=2)
    [result] = await run([row(1)], scorers(faithfulness=flaky), tmp_path)
    assert result["faithfulness"] == 0.8 and flaky.calls == 3


async def test_persistent_failure_becomes_nan(tmp_path):
    [result] = await run([row(1)], scorers(faithfulness=FakeScorer(always_fail=True)), tmp_path)
    assert math.isnan(result["faithfulness"])
    assert "malformed JSON" in result["faithfulness_error"]


def test_nan_does_not_distort_the_average():
    table = aggregate([{"type": "single_hop", "faithfulness": 1.0}, {"type": "single_hop", "faithfulness": 0.0},
                       {"type": "single_hop", "faithfulness": float("nan")}], ["faithfulness"])
    cell = table["single_hop"]["faithfulness"]
    assert cell["mean"] == 0.5 and cell["n"] == 2 and cell["missing"] == 1


# Requirement: Cached and limited judge calls
async def test_rerun_uses_cache(tmp_path):
    first_scorers = scorers()
    first = await run([row(1), row(2, "adversarial")], first_scorers, tmp_path)
    second_scorers = scorers()
    second = await run([row(1), row(2, "adversarial")], second_scorers, tmp_path)
    assert first == second
    assert all(s.calls == 0 for s in second_scorers.values())


async def test_concurrency_limit(tmp_path):
    slow = FakeScorer(0.5, delay=0.01)
    await run([row(i) for i in range(20)], scorers(context_relevance=slow), tmp_path)
    assert slow.max_in_flight <= 4


# Requirement: LLM-as-a-Judge (second judge subset)
def test_second_judge_subset_is_reproducible():
    ids = [f"q{i}" for i in range(98)]
    assert second_judge_subset(ids, 30, seed=42) == second_judge_subset(ids, 30, seed=42)


# Requirement: Judge validation against human labels
def test_labelling_sheet_created(tmp_path):
    results = [{**row(i), "faithfulness": 0.5} for i in range(30)] + \
              [{**row(100 + i, "unanswerable"), "refusal": "pass"} for i in range(12)]
    path = tmp_path / "sheet.csv"
    make_label_sheet(results, path, seed=1)
    with open(path, encoding="utf-8", newline="") as f:
        sheet = list(csv.DictReader(f))
    assert sum(r["kind"] == "faithfulness" for r in sheet) == 20
    assert sum(r["kind"] == "refusal" for r in sheet) == 10
    assert {"question", "response", "contexts", "human_label"} <= set(sheet[0])
    assert all(r["human_label"] == "" for r in sheet)


def test_agreement_computed():
    labels = [{"id": f"q{i}", "kind": "faithfulness", "human_label": "yes"} for i in range(20)]
    results = {f"q{i}": {"faithfulness": 0.9 if i < 17 else 0.1} for i in range(20)}
    out = agreement(labels, results)
    assert out["faithfulness"]["agreement"] == 0.85 and out["faithfulness"]["n"] == 20


def test_missing_labels_are_not_counted():
    labels = [{"id": f"q{i}", "kind": "faithfulness", "human_label": "" if i < 3 else "yes"} for i in range(20)]
    results = {f"q{i}": {"faithfulness": 0.9} for i in range(20)}
    assert agreement(labels, results)["faithfulness"]["n"] == 17
