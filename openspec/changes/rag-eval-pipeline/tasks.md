# Tasks

Working rules for every task (see CLAUDE.md):
- **RED → GREEN → REFACTOR.** Write the tests for the listed scenarios first, run `.venv/Scripts/python -m pytest` and confirm they FAIL for the right reason; then implement the minimum to pass; then tidy up while green.
- Test names follow `tests/test_<capability>.py::test_<scenario_in_snake_case>`.
- Tests are offline (fake transport / fake judge). Anything that uses endpoint budget or the Lehmus judge is a separate `LIVE` task: run `--dry-run` first and report the planned request count.
- **Checkpoint:** after each group, stop, show the red→green pytest output and a short explanation, and wait for the user to say "continue".
- `[YOU]` = done by the user; `[REVIEW]` = Claude drafts, the user reviews and approves.
- Each group updates the README section for the commands it adds.

## 1. Project setup and configuration

- [x] 1.1 Create `requirements.txt` (ragas 0.4.4, openai, httpx, python-dotenv, pandas, pymupdf, pyyaml, matplotlib, pytest, pytest-asyncio), `pytest.ini` (`-m "not live"`, asyncio mode), `src/le_eval/__init__.py`, `tests/conftest.py`; copy `data/raw/spike/*.json` bodies to `tests/fixtures/`. Verify: `pytest` runs and collects 0 tests without errors.
- [x] 1.2 RED/GREEN `config.py` for endpoint-collection "Missing variable" (message names the variable, contains no secret value). Verify: test green.
- [x] 1.3 Start `README.md` (purpose, setup, `.env` from `.env.example`, how to run tests). Verify: setup steps work in a fresh shell.

## 2. Endpoint client (spec: endpoint-collection)

- [x] 2.1 RED/GREEN cache: "Repeated question is served from cache", "Different run numbers are cached separately", "Different routes are cached separately". Verify: 3 tests green.
- [x] 2.2 RED/GREEN concurrency: "Many questions at once" (≤3 in flight, measured in the fake transport). Verify: test green.
- [x] 2.3 RED/GREEN retries with injected sleep: "Throttled, then success", "Persistent 502", "Client error is not retried". Verify: 3 tests green, test run takes < 1 s.
- [x] 2.4 [YOU] RED: write the two budget tests yourself — "Budget exhausted" and "Cache hit does not use budget" — and show they fail. Claude reviews the tests, then makes them GREEN. Verify: 2 tests green.
- [x] 2.5 RED/GREEN raw records and secrets: "Record contents", "No secrets in stored files". Verify: 2 tests green.
- [x] 2.6 Add `--dry-run` support (planned live requests + remaining budget). Verify: dry-run prints counts and sends nothing (fake transport receives 0 requests).

## 3. Papers, sampling and attribution (specs: testset-construction, system-blackbox-testing)

- [x] 3.1 Document list from `papers/papers` with number, title, filename, duplicate-pair flags; PyMuPDF text extraction for the first ~15 pages. Verify: unit test on 2 tiny generated PDFs; manual check that 105 and 141 extract non-empty text.
- [x] 3.2 [REVIEW] Draft `data/paper_clusters.csv` (6 clusters, keyword rules over titles); user reviews. Verify: every one of the 183 papers has exactly one cluster.
- [x] 3.3 RED/GREEN sampling: "Same seed, same papers", "Every cluster covered", "Sampling uses no endpoint data". Verify: 3 tests green.
- [x] 3.4 RED/GREEN attribution: "Attribution by source field", "Unknown source". Verify: 2 tests green.

## 4. Test-set validation (spec: testset-construction)

- [x] 4.1 RED/GREEN types: "Unknown type is rejected", "Multi-hop needs two sources", "Refusal types carry expected behaviour". Verify: 3 tests green.
- [x] 4.2 RED/GREEN size and mix: "Type below minimum", "Size out of range", "Summary is produced". Verify: 3 tests green.
- [x] 4.3 RED/GREEN fields and origin: "Duplicate id", "Answerable record without reference", "Missing origin is rejected", "JSONL and CSV match". Verify: 4 tests green.

## 5. Test-set build (spec: testset-construction)

- [x] 5.1 RED/GREEN quality gate with a fake judge: "Near-duplicate dropped", "Numeric without number dropped", "Ungrounded reference dropped", "Nothing is dropped silently". Verify: 4 tests green.
- [x] 5.2 [REVIEW] Draft `data/handwritten.yaml` with ≥12 each of `vague`, `duplicate_paper`, `unanswerable`, `adversarial` (aim 14 to survive review); user edits and approves. RED/GREEN "Hand-written questions are loaded". Verify: test green; validation passes on the YAML.
- [x] 5.3 TestsetGenerator wrapper (D6: sampled papers, single-hop and multi-hop synthesizers, ~1.5× over-generation, type mapping incl. `numeric`, knowledge graph cached to `cache/kg.json`). Verify: offline test with a fake generator output maps columns to our record schema.
- [x] 5.4 LIVE (VPN, judge only — 0 endpoint requests): `python -m le_eval build-testset`. Verify: `data/testset.jsonl`/`.csv` pass validation (90–110, ≥12 per type), `data/testset_dropped.jsonl` and the summary exist; user spot-reads 10 generated questions.

## 6. Response collection (specs: endpoint-collection, system-blackbox-testing)

- [x] 6.1 `collect.py`: chat route for every test question; `/v1/context` for a seeded subset of 30; records include `usage`, chunks, latency. Verify: offline test on a 5-question set with the fake transport produces the expected raw records.
- [x] 6.2 LIVE: `collect --limit 3` smoke (≤4 requests), then rerun to prove cache hits (counter unchanged). Verify: counter output before/after.
- [x] 6.3 LIVE: full collection (~130 requests, dry-run first). Verify: one record per question in `data/raw/testset_chat.jsonl`, 30 in `data/raw/testset_context.jsonl`, no 5xx left unrecorded.

## 7. Ragas evaluation with the Lehmus judge (spec: ragas-output-evaluation)

- [x] 7.1 `judge.py` (D2): Lehmus `llm_factory` + `OpenAIEmbeddings` + `DiskCacheBackend`, temperature 0. RED/GREEN "Main judge used by default" (with a fake factory). Verify: test green.
- [x] 7.2 RED/GREEN routing with fake metrics: "Triad scored for an answerable question", "Refusal metric not applied to answerable questions", "Correct refusal passes", "Followed injection fails", "Non-refusal gets faithfulness", "Correct refusal skips faithfulness". Verify: 6 tests green.
- [x] 7.3 RED/GREEN failures and limits: "Retry then success", "Persistent failure becomes NaN", "NaN does not distort the average", "Rerun uses cache", "Concurrency limit", "Second-judge subset is reproducible". Verify: 6 tests green.
- [x] 7.4 RED/GREEN judge validation: "Labelling sheet created", "Agreement computed", "Missing labels are not counted". Verify: 3 tests green.
- [x] 7.5 LIVE (VPN): `evaluate --limit 3 --judge small` smoke; fix the instructor mode if needed (design Open Question). Verify: 3 rows with scores, no NaN.
- [x] 7.6 LIVE (VPN): full run with the main judge, then the second judge on its 30-question subset. Verify: per-question results file complete; NaN counts printed.

## 8. System tests (spec: system-blackbox-testing)

- [x] 8.1 RED/GREEN probe evaluation: "Matching status passes", "Server error fails", "Timeout is a result, not a crash", "Wrong key accepted", "Probe keys never stored", "Long input crashes the server". Verify: 6 tests green.
- [x] 8.2 Write `data/probes.yaml` (auth, malformed, edge-input cases for both routes). RED/GREEN "Catalogue completeness". Verify: test green.
- [x] 8.3 RED/GREEN contract checks: "Missing field reported", "Optional field recorded, not failed" (+ openai-client call as a LIVE check). Verify: 2 tests green.
- [x] 8.4 RED/GREEN latency, cold start and cost: "Cache hits excluded", "Known values", "Idle time enforced", "Usage absent". Verify: 4 tests green.
- [x] 8.5 RED/GREEN stability, coverage, crowding and consistency: "Repetitions are separate requests", "Identical retrieval detected", "Reordered retrieval detected", "Paper found", "Paper not found", "Risky papers listed", "Crowding measured", "Identical retrieval across routes", "Different retrieval across routes". Verify: 9 tests green.
- [x] 8.6 LIVE: probes + cold start (~45), stability (60), coverage (183) — dry-run first, one stage at a time. Verify: raw files per stage; total counter ≤ ~450 at this point.

## 9. Reporting (spec: evaluation-reporting)

- [x] 9.1 RED/GREEN tables: "Per-type aggregation", "Refusal pass rate". Verify: 2 tests green.
- [x] 9.2 RED/GREEN diagnosis: "Retrieval failure", "Hallucination", "Indexing takes priority", "Missing score", "Counts per type". Verify: 5 tests green.
- [x] 9.3 RED/GREEN examples: "Worst cases selected", "Fewer cases than requested". Verify: 2 tests green.
- [x] 9.4 RED/GREEN outputs: "All files written", "Partial results", "Figures created", "Metadata contents", "No secrets in metadata". Verify: 5 tests green.
- [x] 9.5 Run `python -m le_eval report` on the real data. Verify: `results/summary.md`, CSVs, figures and `run_info.json` exist; user reads `summary.md`.

## 10. Judge check, documentation and deliverables

- [x] 10.1 [YOU — must be a human] Fill in `data/human_labels.csv` (20 faithfulness + 10 refusal labels) from the generated labelling sheet, then rerun `report`. Verify: agreement table shows n = 30 (minus blanks).
- [x] 10.2 Finish `README.md`: every CLI command with parameters, order of stages, which need VPN, request costs, where outputs land. Verify: a fresh reader can reproduce `report` from stored data without calling the endpoint.
- [x] 10.3 Update `CLAUDE.md` with the final commands and TDD/SDD rules learned. Verify: file reviewed by the user.
- [ ] 10.4 [REVIEW] Draft the report in the `Evaluation-report.docx` template (≤2 pages + appendix) from `summary.md` and examples; user rewrites and approves; include "Use of AI tools". Verify: every number in the report appears in a `results/` file.
- [x] 10.5 Final check: full `pytest` green, `openspec validate rag-eval-pipeline --strict`, request counter < 1,000, grep confirms no API key or base URL in any tracked file, deliverables (report, code, README, testset, raw responses) packaged. Verify: checklist output.

## Workflow follow-up

- After everything is done and submitted: `/openspec-archive-change rag-eval-pipeline` to move the specs into `openspec/specs/`.
