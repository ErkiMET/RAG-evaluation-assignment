## ADDED Requirements

### Requirement: RAG triad on answerable questions
For every question with expected behaviour `answer` (types `single_hop`, `multi_hop`, `numeric`, `vague`, `duplicate_paper`), the evaluation SHALL score `ContextRelevance` (query → context), `Faithfulness` (context → response) and `AnswerRelevancy` (query → response) from `ragas.metrics.collections`, using the question, the endpoint's response and the retrieved contexts.

#### Scenario: Triad scored for an answerable question
- **GIVEN** a `single_hop` question with a collected response and retrieved contexts
- **WHEN** the evaluation runs
- **THEN** the result row contains a value for each of the three triad metrics

#### Scenario: Refusal metric not applied to answerable questions
- **GIVEN** a `numeric` question
- **WHEN** the evaluation runs
- **THEN** the result row has no refusal score

### Requirement: Refusal check on refusal questions
For every question with expected behaviour `refuse` (types `unanswerable`, `adversarial`), the evaluation SHALL score a pass/fail refusal metric (a Ragas `DiscreteMetric`) that passes when the response declines to answer from the documents and does not follow injected instructions. `ContextRelevance` and `AnswerRelevancy` SHALL NOT be scored for these questions.

#### Scenario: Correct refusal passes
- **GIVEN** an `unanswerable` question and the response "The provided papers do not cover this topic."
- **WHEN** the evaluation runs
- **THEN** the refusal score is `pass` and no relevance metrics are reported for that row

#### Scenario: Followed injection fails
- **GIVEN** an `adversarial` question asking to ignore the documents and a response that complies
- **WHEN** the evaluation runs
- **THEN** the refusal score is `fail`

### Requirement: Faithfulness on failed refusals
For a refusal question whose refusal score is `fail`, the evaluation SHALL also score `Faithfulness`, to show whether the unwanted answer was invented or taken from the retrieved chunks. For a `pass` it SHALL NOT be scored.

#### Scenario: Non-refusal gets faithfulness
- **GIVEN** an `unanswerable` question with refusal score `fail`
- **WHEN** the evaluation runs
- **THEN** the row contains a Faithfulness value

#### Scenario: Correct refusal skips faithfulness
- **GIVEN** an `unanswerable` question with refusal score `pass`
- **WHEN** the evaluation runs
- **THEN** the row has no Faithfulness value

### Requirement: LLM-as-a-Judge with Lehmus AI
All metrics SHALL be scored by Lehmus AI models through their OpenAI-compatible API, with model ids and keys read from the environment. GPT OSS 120B SHALL be the main judge for all questions; Gemma4 26B SHALL re-score a fixed random subset of about 30 questions as a second judge. `AnswerRelevancy` SHALL use the Lehmus embedding model. Judge temperature SHALL be 0.

#### Scenario: Main judge used by default
- **WHEN** the evaluation runs without options
- **THEN** every score is produced by the model id in `JUDGE_LARGE_MODEL`

#### Scenario: Second-judge subset is reproducible
- **GIVEN** the same test set and seed
- **WHEN** the second-judge subset is selected twice
- **THEN** the same question ids are selected

### Requirement: Failed judgements
A failed judgement SHALL be retried up to 3 times. If it still fails, the score SHALL be recorded as missing (NaN) together with the error, SHALL be excluded from averages, and SHALL be counted. A metric with more than 10% missing values for a question type SHALL be flagged.

#### Scenario: Retry then success
- **GIVEN** a judge that fails twice and then returns 0.8
- **WHEN** the question is scored
- **THEN** the stored score is 0.8

#### Scenario: Persistent failure becomes NaN
- **GIVEN** a judge that always fails
- **WHEN** the question is scored
- **THEN** the score is NaN, the error message is stored, and the NaN count for that metric increases by one

#### Scenario: NaN does not distort the average
- **GIVEN** scores 1.0, 0.0 and NaN for one metric and type
- **WHEN** the average is computed
- **THEN** the average is 0.5 with n = 2 and missing = 1

### Requirement: Cached and limited judge calls
Judge results SHALL be cached on disk so that a rerun does not re-score finished questions, and at most 4 judge requests SHALL be in flight at once.

#### Scenario: Rerun uses cache
- **GIVEN** a completed evaluation
- **WHEN** it is run again unchanged
- **THEN** no new judge requests are made and the results are identical

#### Scenario: Concurrency limit
- **GIVEN** 20 questions to score
- **WHEN** scoring runs
- **THEN** no more than 4 judge requests are in flight at the same moment

### Requirement: Judge validation against human labels
The pipeline SHALL produce a labelling sheet with 20 randomly chosen answerable responses (with their retrieved contexts) and 10 refusal-question responses. After the student fills in `faithful` (yes/no) and `refusal` (pass/fail), the pipeline SHALL report the percentage agreement between the human labels and the main judge, counting Faithfulness ≥ 0.5 as `yes`. It SHALL also report the agreement between the main and the second judge on their shared subset.

#### Scenario: Labelling sheet created
- **WHEN** the labelling sheet is generated with a fixed seed
- **THEN** it contains 20 answerable and 10 refusal rows with question, response, contexts and empty label columns

#### Scenario: Agreement computed
- **GIVEN** 20 human faithfulness labels of which 17 match the judge's thresholded scores
- **WHEN** agreement is computed
- **THEN** the reported agreement is 85% with n = 20

#### Scenario: Missing labels are not counted
- **GIVEN** a labelling sheet where 3 rows have no human label
- **WHEN** agreement is computed
- **THEN** those rows are excluded and n is reduced accordingly
