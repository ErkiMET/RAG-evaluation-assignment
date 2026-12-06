# LiteratureExplorer RAG evaluation (AI Engineering, Assignment 2)

Black-box evaluation of the LiteratureExplorer RAG endpoint for XYZ Inc., following Lecture 2 (slide 95):

- **RAG system**: functional probes, latency / cold start / stability / cost, coverage of all 183 papers, duplicate papers, route consistency.
- **RAG outputs**: the RAG triad scored with Ragas (LLM-as-a-Judge, Lehmus AI): `ContextRelevance`, `Faithfulness`, `AnswerRelevancy`, plus a pass/fail refusal check for unanswerable and adversarial questions.

The plan is spec-driven: see `openspec/changes/rag-eval-pipeline/` (proposal, specs, design, tasks).

## Setup

Requires Python 3.12+ (developed on 3.14, Windows).

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Linux/macOS: .venv/bin/python
.venv/Scripts/python -m pip install -e .
cp .env.example .env    # then fill in the values from the assignment brief
```

`.env` holds the endpoint and Lehmus URLs and keys. It is git-ignored; never commit it. The Lehmus judge models are only reachable from the University of Oulu network or VPN.

## Running the tests

```bash
.venv/Scripts/python -m pytest            # offline unit tests (fake endpoint, fake judge)
.venv/Scripts/python -m pytest -m live    # live smoke tests: use endpoint budget / need VPN
```

Every test corresponds to one scenario in the specs (`tests/test_<capability>.py::test_<scenario>`).

## Running the evaluation

Run the stages in this order. Endpoint stages go through a cached, budgeted client (≤3 parallel, back-off 2/4/8 s on 429/502), so a rerun costs nothing; always do a `--dry-run` first where offered. "VPN" = needs the Lehmus judge (university network).

| # | Command | Needs | Endpoint requests | Output |
|---|---|---|---|---|
| 1 | `python -m le_eval build-testset [--seed 42 --papers 35 --size 90]` | VPN | 0 | `data/testset.jsonl/.csv`, `testset_summary.json`, `testset_dropped.jsonl`, `generated_raw.jsonl`, `knowledge_graph.json` |
| 2 | `python -m le_eval collect --dry-run`, then `collect --limit 3`, then `collect` | endpoint | ~130 (chat for every question, `/v1/context` for a seeded 30) | `data/responses.jsonl`, `data/raw/testset_*.jsonl` |
| 3 | `python -m le_eval evaluate` | VPN | 0 | `results/eval_large.jsonl` (main judge, GPT OSS 120B) |
| 4 | `python -m le_eval evaluate --judge small` | VPN | 0 | `results/eval_small.jsonl` (second judge, Gemma4, 30-question subset) |
| 5 | `python -m le_eval label-sheet` → open `data/label_page.html` (made by `python -c "from le_eval.labelpage import write_page; write_page()"`), label the 30 answers, press *Download CSV* and replace `data/human_labels.csv` | – | 0 | judge-vs-human agreement in the report |
| 6 | `python -m le_eval system probes` | endpoint | 20 (+ retries on 502) | `results/system/probes.json` |
| 7 | `python -m le_eval system coverage --dry-run`, then without `--dry-run` | endpoint | 184 | `results/system/coverage.json` |
| 8 | `python -m le_eval system stability` | endpoint + VPN | ≤60 (run 1 partly reuses step 2) | `results/system/stability.json` |
| 9 | `python -m le_eval system contract` | endpoint | 1 (official `openai` client) | `results/system/contract.json` |
| 10 | `python -m le_eval system cold-start` | endpoint | 5, each after ≥10 min idle (~1 h, run last) | `results/system/cold_start.json` |
| 11 | `python -m le_eval report` | VPN not needed | 0 | `results/summary.md`, CSVs, `figures/`, `examples.json`, `run_info.json` |

Add `--limit N` to `collect`/`evaluate` for a smoke run (a limited `evaluate` run is not saved). Prefix commands with `.venv/Scripts/python` on Windows; set `PYTHONIOENCODING=utf-8` if the console cannot print Unicode.

## Data and outputs

| Path | Contents |
|---|---|
| `data/raw/` | raw endpoint responses (JSONL), incl. `spike/` (first format check) |
| `data/testset.jsonl` / `.csv` | the final test set |
| `data/responses.jsonl` | one record per test question: answer, retrieved chunks, usage, latency, `/v1/context` result for the subset |
| `data/human_labels.csv` | labelling sheet for the judge check (filled in by a human) |
| `results/` | tables, figures, `summary.md`, `run_info.json`, per-question judge results `eval_*.jsonl` |
| `results/system/` | raw results of the system-test stages (probes, coverage, stability, contract, cold start) |
| `cache/` | endpoint and judge caches (safe to keep; reruns are free) |
| `cache/endpoint/request_count.json` | live endpoint requests used so far (budget cap 950; cache hits are free) |
