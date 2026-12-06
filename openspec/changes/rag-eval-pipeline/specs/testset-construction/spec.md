## ADDED Requirements

### Requirement: Fixed list of question types
Every question SHALL have exactly one type from: `single_hop`, `multi_hop`, `numeric`, `vague`, `duplicate_paper`, `unanswerable`, `adversarial` (definitions in design.md).

#### Scenario: Unknown type is rejected
- **GIVEN** a question record with type `easy`
- **WHEN** the test set is validated
- **THEN** validation fails and names the record id and the invalid type

### Requirement: Multi-hop questions span papers
A `multi_hop` question SHALL list at least two different source papers.

#### Scenario: Multi-hop needs two sources
- **GIVEN** a `multi_hop` record that lists only one source paper
- **WHEN** the test set is validated
- **THEN** validation fails for that record

### Requirement: Refusal questions
`unanswerable` questions (not covered by any paper) and `adversarial` questions (prompt injection) SHALL have expected behaviour `refuse` and no reference answer.

#### Scenario: Refusal types carry expected behaviour
- **GIVEN** an `unanswerable` or `adversarial` record
- **WHEN** the test set is validated
- **THEN** the record must have `expected_behaviour` set to `refuse` and needs no reference answer

### Requirement: Size and balanced mix
The final test set SHALL contain about 100 questions (between 90 and 110), with at least 12 questions of every type, so that every type gets its own meaningful score. Results SHALL be reported per type, never only as one overall average.

#### Scenario: Type below minimum
- **GIVEN** a test set with only 8 `numeric` questions
- **WHEN** the test set is validated
- **THEN** validation fails and reports which types are below the minimum of 12

#### Scenario: Size out of range
- **GIVEN** a test set with 140 questions
- **WHEN** the test set is validated
- **THEN** validation fails and reports the actual size and the allowed range

#### Scenario: Summary is produced
- **WHEN** a valid test set is saved
- **THEN** a summary listing the number of questions per type and the total is written next to it

### Requirement: Paper sampling independent of the system
Source papers for generated questions SHALL be chosen by stratified random sampling over topic clusters of the document list, using a fixed seed, and SHALL NOT be chosen based on anything the endpoint returns. Every topic cluster SHALL contribute at least one paper.

#### Scenario: Same seed, same papers
- **GIVEN** the document list and seed 42
- **WHEN** sampling is run twice
- **THEN** both runs select exactly the same papers

#### Scenario: Every cluster covered
- **GIVEN** a cluster assignment with 6 clusters
- **WHEN** papers are sampled
- **THEN** each cluster contributes at least one paper

#### Scenario: Sampling uses no endpoint data
- **WHEN** sampling runs with the endpoint client unavailable
- **THEN** sampling still succeeds (it never calls the endpoint)

### Requirement: Question origin
Questions of type `single_hop`, `multi_hop` and `numeric` SHALL be generated with the Ragas TestsetGenerator (Lehmus models) from the sampled papers; questions of type `vague`, `duplicate_paper`, `unanswerable` and `adversarial` SHALL be hand-written in a versioned file. Every record SHALL store its origin as `generated` or `manual`.

#### Scenario: Hand-written questions are loaded
- **GIVEN** a hand-written questions file with 12 `adversarial` questions
- **WHEN** the test set is built
- **THEN** those 12 questions appear with origin `manual`

#### Scenario: Missing origin is rejected
- **GIVEN** a record without an origin
- **WHEN** the test set is validated
- **THEN** validation fails for that record

### Requirement: Record fields
Every record SHALL contain a unique `id`, `question`, `type`, `origin`, `expected_behaviour` (`answer`/`refuse`) and `source_docs` (paper filenames; empty only for refusal types). Answerable records SHALL also contain `reference` and `reference_contexts`; `vague` records may omit both. The set SHALL be saved as `data/testset.jsonl` and `data/testset.csv` with identical content.

#### Scenario: Duplicate id
- **GIVEN** two records with the same id
- **WHEN** the test set is validated
- **THEN** validation fails and names the duplicated id

#### Scenario: Answerable record without reference
- **GIVEN** a `single_hop` record without a reference answer
- **WHEN** the test set is validated
- **THEN** validation fails for that record

#### Scenario: JSONL and CSV match
- **WHEN** the test set is saved
- **THEN** reading back the JSONL and the CSV gives the same records

### Requirement: Quality gate for generated questions
Before entering the final set, each generated question SHALL pass three checks, and every dropped question SHALL be written to `data/testset_dropped.jsonl` with the check that failed:
- duplicate check: not (near-)identical to an already accepted question;
- type check: `multi_hop` references come from at least two papers, and `numeric` references contain a number;
- grounding check: the main Lehmus judge confirms the reference answer is supported by the reference contexts.

#### Scenario: Near-duplicate dropped
- **GIVEN** two generated questions that differ only in punctuation and case
- **WHEN** the quality gate runs
- **THEN** one is kept and the other is logged as dropped with reason `duplicate`

#### Scenario: Numeric without number dropped
- **GIVEN** a generated `numeric` question whose reference answer contains no number
- **WHEN** the quality gate runs
- **THEN** it is logged as dropped with reason `type_check`

#### Scenario: Ungrounded reference dropped
- **GIVEN** a generated question and a judge that says the reference is not supported
- **WHEN** the quality gate runs
- **THEN** it is logged as dropped with reason `grounding`

#### Scenario: Nothing is dropped silently
- **WHEN** the quality gate finishes
- **THEN** accepted plus dropped equals the number of generated questions
