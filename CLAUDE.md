# AI Engineering – Assignment 2: LiteratureExplorer RAG evaluation

Individual assignment (15 pts). Black-box test and evaluate a RAG endpoint with **Ragas**; deliver a 2–3 page report (`Evaluation-report.docx` template), code + README, test set, and raw responses. Brief: `assignment-2(1).md`. Lecture: `AI Engineering 2026 - Lecture 2 - ...pdf` (evaluate the RAG *system* and the RAG *outputs*).

## Models
- Default: **Sonnet 5.5** (`claude-sonnet-5-5`), set in `.claude/settings.json`.
- Switch to **Opus 5.5** (`claude-opus-5-5`, `/model`) for complex work: metric/test-set design decisions, debugging Ragas/judge issues, interpreting results, drafting report findings.
- This is separate from the *judge* models (Lehmus), see below.

## Workflow: spec-driven (SDD) + test-driven (TDD)
- **Specs are the source of truth.** Active change: `openspec/changes/rag-eval-pipeline` — read `proposal.md` (why), `specs/*/spec.md` (what: 43 requirements, 83 scenarios), `design.md` (how: decisions D1–D10), `tasks.md` (order). Implement via `/openspec-apply-change`; tick tasks.md boxes as you go.
- **One scenario = one test**: `tests/test_<capability>.py::test_<scenario_in_snake_case>`.
- **RED → GREEN → REFACTOR** for every task: write the scenario tests first, run them and confirm they fail for the right reason, then write the minimum code to pass, then tidy up while green. Never write implementation before its failing test.
- **If code and spec disagree, stop and ask** — update the spec deliberately (and re-run `openspec validate rag-eval-pipeline --strict`) rather than silently coding around it.
- **Checkpoint after each task group**: show the red→green pytest output and a short explanation, then wait for the user's "continue".
- `[YOU]` tasks are the user's (e.g. writing the budget RED tests in 2.4, human labels in 10.1); `[REVIEW]` tasks: Claude drafts, user approves.
- Tests are offline: fake HTTP transport (`httpx.MockTransport`) with fixtures in `tests/fixtures/`, fake judge/metrics, injected `sleep`. Live tests are marked `@pytest.mark.live` and deselected by default.
- Run tests: `.venv/Scripts/python -m pytest` (add `-m live` only deliberately).
- Python venv at `.venv` (`.venv/Scripts/python`). Code in `src/le_eval/`, data in `data/`, outputs in `results/`, cache in `cache/`.


## Hard rules
- **Secrets**: keys/URLs live only in `.env` (git-ignored). Never hard-code, print, log, or commit them. `.env.example` has names only.
- **Endpoint budget**: total < ~1,000 requests incl. dev/testing (client cap 950); max 3 parallel; on 429/502 wait (2/4/8 s), no tight retry loops; no stress testing. ALWAYS cache and reuse responses; run `--dry-run` and check the request counter before every LIVE task. Plan: ~420 requests (design.md D9).
- **Judge (Lehmus, LLM-as-a-Judge)**: OpenAI-compatible, needs university network/VPN. GPT OSS 120B (`JUDGE_LARGE_MODEL`) is the main judge for everything; Gemma4 (`JUDGE_SMALL_MODEL`) re-scores a 30-question subset; `JUDGE_EMBED_MODEL` for AnswerRelevancy. Temperature 0, `DiskCacheBackend`, ≤4 concurrent judge calls (`asyncio.Semaphore`). Don't rerun finished evals.
- Product evaluation with humans, log analysis and load tests are out of scope (the user's own judge-calibration labels are allowed).

## Evaluation design (decided — see specs)
- Structure follows Lecture 2 slide 95: **RAG system** (functional probes, latency/cold start/stability/cost, coverage of all 183 papers, duplicates, route consistency) and **RAG outputs** (RAG triad).
- Output metrics: `ContextRelevance`, `Faithfulness`, `AnswerRelevancy` on the 5 answer types; pass/fail refusal `DiscreteMetric` on `unanswerable`/`adversarial` (+ Faithfulness only when the refusal fails). No reference-based metrics (stated as a limitation).
- Test set: ~100 questions, 7 types × ≥12; stratified random paper sampling (seed 42, 6 clusters); generated (single/multi-hop/numeric) + hand-written (vague/duplicate/unanswerable/adversarial); quality gate with logged drops.
- Interpret critically: per-type results with n and NaN counts, 0.5 threshold is a choice, judge agreement with human labels and second judge.
- Endpoint facts (spike, `data/raw/spike/`): both routes return top-5 chunks `{text, score, source, page}`; chat also returns `usage`, `contexts`, `sources`, no inline citations. Titan Text Embeddings v2 + Amazon Nova Lite v1:0.

## Ragas reference
- **Use only the local docs in `docs/` as the Ragas reference** (metrics: `docs/concepts/metrics/available_metrics/`; experiments: `docs/concepts/experimentation.md`). Installed: ragas 0.4.4.
- Use the collections API (`ragas.metrics.collections`, `llm_factory`, `ascore`). Do NOT use `evaluate()` / `SingleTurnSample` / `LangchainLLMWrapper` (deprecated; `evaluate()` rejects collections metrics). AspectCritic is gone → `DiscreteMetric`. Rows are run by our own `evaluate_rows` (not `@experiment`, design D1).

## Pipeline commands (full table with costs in README.md)
`python -m le_eval build-testset | collect [--dry-run|--limit N] | evaluate [--judge small] | label-sheet | system {probes,coverage,stability,contract,cold-start} | report`; report draft: `python scripts/make_report_draft.py`. Stage results land in `results/` and `results/system/`; all stages are cached, so reruns are free — but probes with 502 responses are not cached (don't rerun `system probes`).

## Ragas / Lehmus pitfalls (learned the hard way)
- `TestsetGenerator.generate*()` returns an EMPTY testset with Lehmus (nested event loop); drive the stages yourself (`generate.py`, design D6). Use fixed personas.
- GPT OSS 120B is a reasoning model: `max_tokens` must be large (we use 8192), else `IncompleteOutputException`.
- `DiscreteMetric` + `DiskCacheBackend` fails (its response model cannot be pickled) → use `judge.llm_uncached` for DiscreteMetrics.
- Faithfulness/AnswerRelevancy score an honest "I don't know" as 0 — interpret with the non-answer rate.
- Replaying `collect` from cache marks rows as cache hits, and latency stats exclude cache hits: `keep_original_measurements` preserves the original flags. Don't re-execute `system coverage` (overwrites `coverage.json` incl. the confirmation queries) or `system stability` (re-calls the uncached judge) just to replay; `system probes` re-sends the uncached 502 probes.
- Never `str.splitlines()` on JSONL (splits on U+2028 inside paper text); use `load_jsonl`.

## Prompt Instructions
- concise summaries over raw dumps of code. Only show crucial implementations in the terminal and tests.