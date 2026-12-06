# LiteratureExplorer RAG evaluation

Black-box evaluation of the LiteratureExplorer RAG endpoint with [Ragas](https://docs.ragas.io).

It checks two things:

- **The system**: functional probes, latency, stability, cost, coverage of all 183 papers, duplicates, route consistency.
- **The answers**: relevance of the retrieved context, faithfulness, answer relevancy, and whether the system correctly refuses unanswerable and adversarial questions. An LLM judge scores everything.

## Setup

Requires Python 3.12+.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # Linux/macOS: .venv/bin/python
.venv/Scripts/python -m pip install -e .
cp .env.example .env
```

Fill in `.env` with the endpoint and judge URLs and keys. It is git-ignored, never commit it. The judge models are only reachable from the university network or VPN.

## Run the evaluation

```bash
.venv/Scripts/python -m le_eval run-all
```

This runs every stage in order and writes the report to `results/summary.md`:

1. build the test set
2. collect the endpoint's answers
3. score them with the main judge and the second judge
4. run the system tests (probes, coverage, stability, contract)
5. write the report

Stages that already have results are skipped, so you can rerun after a failure or interruption and it picks up where it stopped. Endpoint responses and judge calls are cached, so reruns cost nothing.

| Option | Effect |
|---|---|
| `--force` | redo stages that already have results |
| `--cold-start` | also run the cold-start test (takes about 1 hour) |

The run uses about 420 endpoint requests in total (client limit 950, max 3 in parallel).

### Single stages

```bash
python -m le_eval build-testset
python -m le_eval collect [--dry-run | --limit N]
python -m le_eval evaluate [--judge small]
python -m le_eval system {probes,coverage,stability,contract,cold-start}
python -m le_eval label-sheet     # optional: human labels to check the judge
python -m le_eval report
```

Use `collect --dry-run` to see how many requests a stage will send before it runs.

## Results

| Path | Contents |
|---|---|
| `results/summary.md` | the report: tables and findings |
| `results/` | CSVs, figures, per-question judge scores (`eval_*.jsonl`) |
| `results/system/` | raw system test results |
| `data/testset.csv`, `data/testset.jsonl` | the final, filtered test set (question, type, reference answer where applicable, source paper) |
| `data/testset_dropped.jsonl`, `data/review_drops.yaml` | questions removed by the quality gate, with reasons |
| `data/responses.jsonl` | the endpoint's answers, retrieved chunks, latency |
| `data/raw/testset_chat.jsonl`, `data/raw/testset_context.jsonl` | raw endpoint responses for the test set (chat and context routes) |
| `data/raw/` | all other raw endpoint responses (probes, coverage, stability, cold start, spike) |
| `cache/` | endpoint and judge caches (keep them) |

## Tests

```bash
.venv/Scripts/python -m pytest            # offline tests
.venv/Scripts/python -m pytest -m live    # live tests: need VPN and use endpoint requests
```
