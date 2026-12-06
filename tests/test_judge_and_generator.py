"""Judge wiring (spec: ragas-output-evaluation) and generator mapping (spec: testset-construction, task 5.3)."""
import pytest

from le_eval.config import ConfigError, judge_settings
from le_eval.generate import classify_generated, select_chunks, to_records
from le_eval.judge import build_judge

JUDGE_ENV = {
    "LEHMUS_BASE_URL": "https://fake-judge.example/v1",
    "LEHMUS_API_KEY": "cm-fake-judge-secret",
    "JUDGE_LARGE_MODEL": "large-model-id",
    "JUDGE_SMALL_MODEL": "small-model-id",
    "JUDGE_EMBED_MODEL": "embed-model-id",
}


def test_judge_settings_missing_variable():
    env = {k: v for k, v in JUDGE_ENV.items() if k != "JUDGE_LARGE_MODEL"}
    with pytest.raises(ConfigError) as exc:
        judge_settings(env)
    assert "JUDGE_LARGE_MODEL" in str(exc.value)
    assert "cm-fake-judge-secret" not in str(exc.value)


# Requirement: LLM-as-a-Judge with Lehmus AI
def test_main_judge_used_by_default(tmp_path):
    created = []

    def fake_llm_factory(model, **kwargs):
        created.append((model, kwargs))
        return f"llm:{model}"

    judge = build_judge(judge_settings(JUDGE_ENV), cache_dir=tmp_path,
                        llm_factory=fake_llm_factory, embeddings_cls=lambda **kw: f"emb:{kw['model']}")

    assert judge.model == "large-model-id"
    assert judge.llm == "llm:large-model-id"
    assert judge.embeddings == "emb:embed-model-id"
    assert created[0][1]["temperature"] == 0


def test_small_judge_on_request(tmp_path):
    judge = build_judge(judge_settings(JUDGE_ENV), which="small", cache_dir=tmp_path,
                        llm_factory=lambda model, **kw: model, embeddings_cls=lambda **kw: None)
    assert judge.model == "small-model-id"


# Task 5.3: generator output -> our record schema
CHUNKS = {
    "001 - A.pdf": ["Alpha passage about transformers and attention.", "Results: accuracy of 91.2% on WMT."],
    "002 - B.pdf": ["Beta passage about multi-agent voting and ensembles."],
}


def test_classify_generated_types():
    assert classify_generated("single_hop_specific_query_synthesizer", "What does A propose?",
                              "A proposes attention.") == "single_hop"
    assert classify_generated("single_hop_specific_query_synthesizer", "What accuracy did A report on WMT?",
                              "91.2%.") == "numeric"
    assert classify_generated("multi_hop_specific_query_synthesizer", "How do A and B relate?", "...") == "multi_hop"
    assert classify_generated("multi_hop_abstract_query_synthesizer", "Compare ...", "...") == "multi_hop"


def test_to_records_maps_columns_and_sources():
    rows = [
        {"user_input": "What accuracy did A report on WMT?", "reference": "91.2%.",
         "reference_contexts": ["Results: accuracy of 91.2% on WMT."],
         "synthesizer_name": "single_hop_specific_query_synthesizer"},
        {"user_input": "How do A and B relate?", "reference": "Both ...",
         "reference_contexts": ["Alpha passage about transformers and attention.",
                                "Beta passage about multi-agent voting and ensembles."],
         "synthesizer_name": "multi_hop_abstract_query_synthesizer"},
    ]
    records = to_records(rows, CHUNKS)

    assert records[0]["type"] == "numeric" and records[0]["source_docs"] == ["001 - A.pdf"]
    assert records[1]["type"] == "multi_hop" and records[1]["source_docs"] == ["001 - A.pdf", "002 - B.pdf"]
    assert all(r["origin"] == "generated" and r["expected_behaviour"] == "answer" for r in records)
    assert records[0]["id"] == "gen-001"


def test_select_chunks_is_reproducible_and_includes_numbers():
    text = " ".join(f"Sentence {i} about the method." for i in range(400)) + " We reach 87.5% accuracy and 12.3% error."
    a = select_chunks(text, per_paper=3, seed=7)
    b = select_chunks(text, per_paper=3, seed=7)
    assert a == b and len(a) == 3
    assert any("87.5%" in c for c in a)


# Generation driven stage by stage (TestsetGenerator.generate() returned an empty testset with Lehmus; design D6)
def test_numeric_chunk_is_most_number_dense():
    from le_eval.generate import numeric_chunk
    chunks = ["Abstract with no numbers.", "Accuracy rose to 71.2% from 54.0% (+17.2%).", "We used 3 tasks."]
    assert numeric_chunk(chunks) == chunks[1]


def test_restrict_styles_replaces_noisy_styles():
    from types import SimpleNamespace
    from ragas.testset.synthesizers.base import QueryStyle
    from le_eval.generate import restrict_styles
    scenarios = [SimpleNamespace(style=s) for s in QueryStyle]
    kept = {s.style for s in restrict_styles(scenarios)}
    assert kept <= {QueryStyle.PERFECT_GRAMMAR, QueryStyle.WEB_SEARCH_LIKE}


def test_numeric_synthesizer_asks_for_numbers():
    from le_eval.generate import NUMERIC_INSTRUCTION, numeric_synthesizer
    synth = numeric_synthesizer(llm=None)
    assert synth.name == "single_hop_numeric"
    assert NUMERIC_INSTRUCTION in synth.generate_query_reference_prompt.instruction


def test_uncached_llm_for_discrete_metrics(tmp_path):
    # DiskCacheBackend cannot pickle DiscreteMetric's dynamically created response model, so pass/fail metrics
    # use an LLM without the disk cache (their scores are cached by evaluate_rows instead).
    created = []
    judge = build_judge(judge_settings(JUDGE_ENV), cache_dir=tmp_path,
                        llm_factory=lambda model, **kw: created.append(kw) or f"llm{len(created)}",
                        embeddings_cls=lambda **kw: None)
    assert judge.llm_uncached != judge.llm
    assert created[0]["cache"] is not None and created[1].get("cache") is None
    assert created[1]["temperature"] == 0
    # GPT OSS 120B is a reasoning model: hidden reasoning counts against max_tokens (Ragas default 1024 truncates)
    assert all(kw["max_tokens"] >= 4096 for kw in created)


def test_numeric_synthesizer_output_is_numeric():
    assert classify_generated("single_hop_numeric", "What is the reported HumanEval accuracy for Ours?",
                              "It reaches 71.2%.") == "numeric"
    assert classify_generated("single_hop_numeric", "Which method is best?", "The planner.") == "single_hop"
