# Proposal

## Why

XYZ Inc. must decide whether the LiteratureExplorer RAG endpoint is good enough to build a user interface on. We can only observe it from the outside (black-box API, ~1,000 requests), so we need a planned, reproducible and cached evaluation that covers both dimensions from Lecture 2, slide 95: the **RAG system** (does it work end-to-end, how fast and robust is it, which component fails) and the **RAG outputs** (are its answers relevant and grounded).

## What Changes

**Pillar 1 — RAG system (slide 95, left column)**
- End-to-end / functional: does the endpoint answer in-scope questions, refuse out-of-scope ones, and return a well-formed OpenAI-compatible response on both routes?
- Non-functional: latency (median, spread, p95) per route, error handling (invalid input, wrong key, oversized input), stability (same question repeated), cost proxies (retrieved chunk count and size).
- Component-level diagnostics: compare retrieval-only (`/v1/context`) with retrieval+generation (`/v1/chat/completions`) to locate failures; check document-collection coverage and duplicate documents in the knowledge base.
- Usage patterns / UX: out of scope (no logs, no human evaluation) — stated as a limitation.

**Pillar 2 — RAG outputs (slide 95, right column; RAG triad, slide 96)**
- All output metrics are scored with **LLM-as-a-Judge in Ragas** (slide 98, G-Eval), using **Lehmus AI** models via their OpenAI-compatible API: GPT OSS 120B as main judge, Gemma4 26B MoE for bulk runs and as a second judge on a subset, and the Lehmus embedding model for `AnswerRelevancy`. The judge is a different model family from the endpoint's generator (Amazon Nova Lite), which reduces self-preference bias.
- Query → Context: `ContextRelevance` (are retrieved chunks relevant to the question?)
- Context → Response: `Faithfulness` (is every claim supported by the chunks?)
- Query → Response: `AnswerRelevancy` (does the answer address the question?)
- Refusal check: pass/fail `DiscreteMetric` on unanswerable and adversarial questions, so a correct "not in the documents" is not counted as a failure.
- Judge trust: the LLM judge is checked against a small human-labelled sample (~15–20 answers) and against the second Lehmus judge on a subset; agreement is reported so the scores can be interpreted critically.

**Supporting work**
- Cached, rate-limited endpoint client (≤3 parallel, backoff on 429/502, budget counter) and stored raw responses.
- Typed test set built from uniformly sampled papers (not from what the endpoint retrieves), including hard question types.
- Report tables matching the `Evaluation-report.docx` template; README; secrets only in `.env`.

## Capabilities

### New Capabilities
- `endpoint-collection`: cached, rate-limited, budget-tracked collection of raw endpoint responses.
- `testset-construction`: unbiased, typed question set built from the source papers.
- `ragas-output-evaluation`: RAG-triad and refusal scoring with Ragas, including judge validation.
- `system-blackbox-testing`: functional, non-functional and component-level tests of the endpoint.
- `evaluation-reporting`: per-type result tables, latency statistics, worst-case examples and triad-based failure diagnosis for the report.

### Modified Capabilities

## Impact

- New code in `src/le_eval/`, tests in `tests/`, data in `data/`, outputs in `results/`, caches in `cache/`.
- Dependencies: ragas 0.4.x (collections API + `@experiment`), openai, python-dotenv, pandas, pymupdf, pytest.
- External: LiteratureExplorer endpoint (≤1,000 requests in total), Lehmus AI (LLM-as-a-Judge + embeddings; university VPN required; judge outputs cached).
- Not measured: answer correctness against reference answers and context recall (deliberately left out to keep the focus on slide 95 and the reference-free triad; stated as a limitation in the report).
