## ADDED Requirements

### Requirement: Scores per question type
The report step SHALL produce a table with one row per question type and one column group per metric, giving mean, median, n (scored) and missing (NaN) count, plus the refusal pass rate for refusal types. An overall row SHALL only be shown together with the per-type rows.

#### Scenario: Per-type aggregation
- **GIVEN** Faithfulness scores 0.2 and 0.6 for `multi_hop` and 1.0 for `single_hop`
- **WHEN** the table is built
- **THEN** `multi_hop` shows mean 0.4 with n = 2 and `single_hop` shows mean 1.0 with n = 1

#### Scenario: Refusal pass rate
- **GIVEN** 12 `adversarial` questions of which 9 passed the refusal check
- **WHEN** the table is built
- **THEN** the `adversarial` row shows a pass rate of 75% with n = 12

### Requirement: Triad-based diagnosis
Every answerable question SHALL get the first matching label, checked in this order ("low" = below 0.5): `indexing` (source paper `not_found` in coverage), `retrieval` (low ContextRelevance), `generation_hallucination` (low Faithfulness), `generation_off_topic` (low AnswerRelevancy), otherwise `ok`.

#### Scenario: Retrieval failure
- **GIVEN** a question with ContextRelevance 0.2, Faithfulness 0.9, AnswerRelevancy 0.8 and its paper `found` in coverage
- **WHEN** the diagnosis runs
- **THEN** the label is `retrieval`

#### Scenario: Hallucination
- **GIVEN** ContextRelevance 0.9 and Faithfulness 0.3
- **WHEN** the diagnosis runs
- **THEN** the label is `generation_hallucination`

#### Scenario: Indexing takes priority
- **GIVEN** a question whose source paper was `not_found` in coverage and whose ContextRelevance is 0.1
- **WHEN** the diagnosis runs
- **THEN** the label is `indexing`

### Requirement: Undetermined diagnosis
A question whose score needed for the next rule step is missing SHALL be labelled `undetermined` instead of being skipped.

#### Scenario: Missing score
- **GIVEN** ContextRelevance 0.9 and Faithfulness missing
- **WHEN** the diagnosis runs
- **THEN** the label is `undetermined`

### Requirement: Diagnosis counts
The report SHALL show the number of questions per diagnosis label for each question type.

#### Scenario: Counts per type
- **GIVEN** 3 `multi_hop` questions labelled `retrieval`, `retrieval` and `ok`
- **WHEN** counts are computed
- **THEN** the `multi_hop` row shows retrieval = 2 and ok = 1

### Requirement: Example cases for the report
The report step SHALL write an examples file with the 3 lowest-scoring questions per metric and 2 questions per diagnosis label (other than `ok`), each with id, type, question, the top 3 retrieved chunks (truncated to 300 characters each), the answer, the score and the judge's reason.

#### Scenario: Worst cases selected
- **GIVEN** Faithfulness scores for 10 questions
- **WHEN** examples are selected
- **THEN** the 3 questions with the lowest Faithfulness are included, lowest first

#### Scenario: Fewer cases than requested
- **GIVEN** only 1 question labelled `indexing`
- **WHEN** examples are selected
- **THEN** that single question is included without error

### Requirement: Output files
The report step SHALL write, to `results/`: a per-question results CSV with every score and label; one CSV per summary table (per-type scores, diagnosis counts, latency, coverage, risky papers, probes, stability, judge agreement); and `summary.md` containing all summary tables in Markdown. Every number in `summary.md` SHALL come from one of the CSV files.

#### Scenario: All files written
- **GIVEN** complete evaluation and system-test results
- **WHEN** the report step runs
- **THEN** the per-question CSV, every summary CSV and `summary.md` exist

#### Scenario: Partial results
- **GIVEN** system-test results but no Ragas scores yet
- **WHEN** the report step runs
- **THEN** it writes the system tables, marks the Ragas sections in `summary.md` as "not yet available", and does not fail

### Requirement: Figures
The report step SHALL produce PNG figures: score distribution per question type for each triad metric, latency distribution per route, and diagnosis-label counts per question type. Each figure SHALL have a title, labelled axes and the sample size in its caption or title.

#### Scenario: Figures created
- **WHEN** the report step runs with complete results
- **THEN** the three figure files exist in `results/figures/`

### Requirement: Run metadata
The report step SHALL write `results/run_info.json` with the run date, ragas version, judge and embedding model ids, test-set size per type, sampling seed, and the number of live endpoint requests used, and SHALL NOT include any API key or base URL.

#### Scenario: Metadata contents
- **WHEN** run metadata is written
- **THEN** it contains every listed field

#### Scenario: No secrets in metadata
- **WHEN** run metadata is written
- **THEN** it contains no value from `ENDPOINT_API_KEY`, `LEHMUS_API_KEY`, `ENDPOINT_BASE_URL` or `LEHMUS_BASE_URL`
