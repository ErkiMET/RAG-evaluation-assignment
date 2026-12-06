"""Tests for spec: evaluation-reporting."""
import json

from le_eval.report import (
    aggregate,
    diagnose,
    diagnosis_counts,
    refusal_rates,
    select_examples,
    write_report,
)


# Requirement: Scores per question type
def test_per_type_aggregation():
    table = aggregate([{"type": "multi_hop", "faithfulness": 0.2}, {"type": "multi_hop", "faithfulness": 0.6},
                       {"type": "single_hop", "faithfulness": 1.0}], ["faithfulness"])
    assert table["multi_hop"]["faithfulness"]["mean"] == 0.4 and table["multi_hop"]["faithfulness"]["n"] == 2
    assert table["single_hop"]["faithfulness"]["mean"] == 1.0 and table["single_hop"]["faithfulness"]["n"] == 1


def test_refusal_pass_rate():
    results = [{"type": "adversarial", "refusal": "pass" if i < 9 else "fail"} for i in range(12)]
    assert refusal_rates(results)["adversarial"] == {"pass_rate": 0.75, "n": 12, "missing": 0}


# Requirement: Triad-based diagnosis / Undetermined diagnosis
def r(cr, f, ar, source="029 - X.pdf"):
    return {"type": "single_hop", "context_relevance": cr, "faithfulness": f, "answer_relevancy": ar,
            "source_docs": [source]}


def test_retrieval_failure():
    assert diagnose(r(0.2, 0.9, 0.8), coverage={29: "found"}) == "retrieval"


def test_hallucination():
    assert diagnose(r(0.9, 0.3, 0.9)) == "generation_hallucination"


def test_indexing_takes_priority():
    assert diagnose(r(0.1, 0.9, 0.9, source="029 - X.pdf"), coverage={29: "not_found"}) == "indexing"


def test_missing_score():
    assert diagnose(r(0.9, float("nan"), 0.9)) == "undetermined"


def test_off_topic_and_ok():
    assert diagnose(r(0.9, 0.9, 0.2)) == "generation_off_topic"
    assert diagnose(r(0.9, 0.9, 0.9)) == "ok"


# Requirement: Diagnosis counts
def test_counts_per_type():
    rows = [{"type": "multi_hop", "diagnosis": d} for d in ("retrieval", "retrieval", "ok")]
    counts = diagnosis_counts(rows)
    assert counts["multi_hop"]["retrieval"] == 2 and counts["multi_hop"]["ok"] == 1


# Requirement: Example cases for the report
def test_worst_cases_selected():
    rows = [{"id": f"q{i}", "type": "single_hop", "question": "q", "response": "a", "faithfulness": i / 10,
             "faithfulness_reason": "why", "chunks": [], "diagnosis": "ok"} for i in range(10)]
    examples = select_examples(rows)
    worst = [e["id"] for e in examples if e["selected_for"] == "worst faithfulness"]
    assert worst == ["q0", "q1", "q2"]


def test_fewer_cases_than_requested():
    rows = [{"id": "q1", "type": "single_hop", "question": "q", "response": "a", "diagnosis": "indexing",
             "chunks": [{"source": "x.pdf", "text": "t" * 1000}]}]
    examples = select_examples(rows)
    picked = [e for e in examples if e["selected_for"] == "diagnosis indexing"]
    assert len(picked) == 1 and len(picked[0]["top_chunks"][0]["text"]) <= 300


# Requirement: Output files / Figures / Run metadata
def full_inputs():
    rows = []
    for i in range(6):
        rows.append({"id": f"q{i}", "type": "single_hop" if i < 3 else "multi_hop", "question": f"Q{i}?",
                     "response": "A", "context_relevance": 0.8, "faithfulness": 0.4 + i / 10,
                     "answer_relevancy": 0.9, "source_docs": ["029 - X.pdf"], "chunks": [], "latency_ms": 2000 + i,
                     "cache_hit": False, "status": 200, "usage": {"total_tokens": 1500}})
    rows.append({"id": "u1", "type": "unanswerable", "question": "Peru?", "response": "No.", "refusal": "pass",
                 "source_docs": [], "chunks": [], "latency_ms": 1500, "cache_hit": False, "status": 200, "usage": None})
    system = {"probes": [{"id": "p1", "category": "auth", "status": 401, "result": "pass"}],
              "coverage": {"29": {"status": "found", "rank": 1}}, "stability": [], "consistency": [],
              "cold_start": [], "crowding": []}
    return rows, system


def test_all_files_written(tmp_path):
    rows, system = full_inputs()
    write_report(rows, system, tmp_path, run_info={"ragas_version": "0.4.4"})
    for name in ("per_question.csv", "scores_per_type.csv", "diagnosis_counts.csv", "latency.csv",
                 "coverage.csv", "risky_papers.csv", "probes.csv", "summary.md", "run_info.json"):
        assert (tmp_path / name).exists(), name


def test_partial_results(tmp_path):
    rows, system = full_inputs()
    for row in rows:
        for k in ("context_relevance", "faithfulness", "answer_relevancy", "refusal"):
            row.pop(k, None)
    write_report(rows, system, tmp_path, run_info={})
    assert "not yet available" in (tmp_path / "summary.md").read_text(encoding="utf-8")


def test_figures_created(tmp_path):
    rows, system = full_inputs()
    write_report(rows, system, tmp_path, run_info={})
    for name in ("scores_per_type.png", "latency_per_route.png", "diagnosis_per_type.png"):
        assert (tmp_path / "figures" / name).exists(), name


def test_metadata_contents(tmp_path):
    rows, system = full_inputs()
    info = {"run_date": "2026-12-05", "ragas_version": "0.4.4", "judge_model": "m", "second_judge_model": "s",
            "embedding_model": "e", "seed": 42, "endpoint_requests_used": 400}
    write_report(rows, system, tmp_path, run_info=info)
    saved = json.loads((tmp_path / "run_info.json").read_text(encoding="utf-8"))
    for key in ("run_date", "ragas_version", "judge_model", "embedding_model", "seed", "endpoint_requests_used",
                "testset_per_type"):
        assert key in saved


def test_no_secrets_in_metadata(tmp_path, monkeypatch):
    secrets = {"ENDPOINT_API_KEY": "sk-endpoint-secret", "LEHMUS_API_KEY": "cm-lehmus-secret",
               "ENDPOINT_BASE_URL": "https://secret-endpoint.example", "LEHMUS_BASE_URL": "https://secret-judge.example"}
    for k, v in secrets.items():
        monkeypatch.setenv(k, v)
    rows, system = full_inputs()
    write_report(rows, system, tmp_path, run_info={"note": "https://secret-judge.example leaked?"})
    text = (tmp_path / "run_info.json").read_text(encoding="utf-8")
    assert all(v not in text for v in secrets.values())


def test_refusal_rate_shown_in_summary(tmp_path):
    rows, system = full_inputs()
    write_report(rows, system, tmp_path, run_info={})
    assert "refusal_pass_rate" in (tmp_path / "summary.md").read_text(encoding="utf-8")


# ---- judge-free retrieval and abstention metrics (added after review: gold source paper per question) ----
def retr(id_, type_, gold, got, response="Some answer."):
    return {"id": id_, "type": type_, "source_docs": [f"{g:03d} - P.pdf" for g in gold], "response": response,
            "chunks": [{"source": f"{g:03d} - P.pdf", "text": "t"} for g in got]}


def test_abstention_detected():
    from le_eval.retrieval import is_abstention
    assert is_abstention("I don't know.")
    assert is_abstention("The context does not provide the answer.")
    assert not is_abstention("ReAct interleaves reasoning and acting. " * 20)
    assert not is_abstention("It works. The paper does not mention GPUs, but reports 91% accuracy " + "x" * 400)


def test_hit_rate_and_mrr_known_values():
    from le_eval.retrieval import retrieval_metrics
    rows = [retr("a", "single_hop", [1], [9, 1, 8]), retr("b", "single_hop", [2], [7, 7]),
            retr("c", "single_hop", [3], [3, 4])]
    m = retrieval_metrics(rows)["single_hop"]
    assert m["n"] == 3 and abs(m["hit_at_5"] - 2 / 3) < 1e-9
    assert abs(m["mrr"] - (1 / 2 + 0 + 1) / 3) < 1e-9


def test_all_gold_needed_for_multi_hop():
    from le_eval.retrieval import retrieval_metrics
    rows = [retr("a", "multi_hop", [1, 2], [1, 5]), retr("b", "multi_hop", [1, 2], [2, 1])]
    m = retrieval_metrics(rows)["multi_hop"]
    assert m["hit_at_5"] == 1.0 and m["all_gold_at_5"] == 0.5


def test_abstention_split_by_retrieval():
    from le_eval.retrieval import retrieval_metrics
    rows = [retr("a", "numeric", [1], [1], "I don't know."), retr("b", "numeric", [2], [9], "I don't know."),
            retr("c", "numeric", [3], [9], "A confident answer.")]
    m = retrieval_metrics(rows)["numeric"]
    assert (m["abstained"], m["abstain_gold_retrieved"], m["abstain_gold_missed"], m["answered_gold_missed"]) == (2, 1, 1, 1)


def test_refusal_types_excluded_from_retrieval_metrics():
    from le_eval.retrieval import retrieval_metrics
    assert retrieval_metrics([retr("u", "unanswerable", [], [1])]) == {}


def test_retrieval_table_in_summary(tmp_path):
    rows, system = full_inputs()
    write_report(rows, system, tmp_path, run_info={})
    assert (tmp_path / "retrieval.csv").exists()
    assert "hit_at_5" in (tmp_path / "summary.md").read_text(encoding="utf-8")
