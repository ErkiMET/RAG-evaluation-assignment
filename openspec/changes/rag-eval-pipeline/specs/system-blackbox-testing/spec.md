## ADDED Requirements

### Requirement: Probe catalogue with expectations
System probes SHALL be defined in a versioned catalogue file where each probe has an id, a category (`auth`, `malformed`, `edge_input`, `contract`), the route, the request, and the expected outcome (an HTTP status or status class such as `401` or `4xx`). Each probe result SHALL record expected vs actual status, the response body (truncated) and latency, and SHALL be marked `pass` or `fail`.

#### Scenario: Matching status passes
- **GIVEN** a probe expecting `4xx` and an actual status 422
- **WHEN** the probe is evaluated
- **THEN** it is marked `pass`

#### Scenario: Server error fails
- **GIVEN** a probe expecting `4xx` and an actual status 500
- **WHEN** the probe is evaluated
- **THEN** it is marked `fail` and the body is stored

#### Scenario: Timeout is a result, not a crash
- **GIVEN** a probe whose request times out after the configured limit
- **WHEN** the probe runs
- **THEN** the result has status `timeout`, is marked `fail`, and the remaining probes still run

### Requirement: Authentication probes
The catalogue SHALL include requests on both routes without an Authorization header and with a wrong key, each expecting `401` or `403`. Any `200` response SHALL be flagged as a critical finding.

#### Scenario: Wrong key accepted
- **GIVEN** an auth probe with a wrong key and an actual status 200
- **WHEN** the probe is evaluated
- **THEN** it is marked `fail` with severity `critical`

#### Scenario: Probe keys never stored
- **WHEN** auth probes are recorded
- **THEN** neither the real key nor the wrong key appears in stored files

### Requirement: Malformed request probes
The catalogue SHALL include, for both routes: invalid JSON, an empty `messages` list or missing `query` field, a wrong field type, and a wrong HTTP method; each SHALL expect a `4xx` status.

#### Scenario: Catalogue completeness
- **WHEN** the catalogue is loaded
- **THEN** it contains each listed malformed case for both routes

### Requirement: Edge-case input probes
The catalogue SHALL include an empty question, a very long question (about 20,000 characters), a Finnish question about a topic in the papers, and a question with special characters and emoji. The empty and very long inputs SHALL expect either a `4xx` or a `200`, but never a `5xx` or a timeout; the Finnish and special-character questions SHALL expect `200` with a non-empty answer.

#### Scenario: Long input crashes the server
- **GIVEN** the very long question and an actual status 502
- **WHEN** the probe is evaluated
- **THEN** it is marked `fail`

### Requirement: OpenAI-compatibility contract
The tests SHALL check that a normal chat response contains `choices[0].message.content` and `model`, report whether `usage` is present, check that the official `openai` Python client can call the endpoint, and record how the endpoint handles a multi-turn conversation and a system message (accepted, rejected or ignored).

#### Scenario: Missing field reported
- **GIVEN** a chat response without `choices`
- **WHEN** the contract check runs
- **THEN** it is marked `fail` and names the missing field

#### Scenario: Optional field recorded, not failed
- **GIVEN** a chat response without `usage`
- **WHEN** the contract check runs
- **THEN** the result notes `usage` as absent without marking the check as failed

### Requirement: Latency statistics
Latency SHALL be computed from the recorded test-set requests (cache hits excluded), per route and per question type, as median, interquartile range, 95th percentile and maximum, together with n.

#### Scenario: Cache hits excluded
- **GIVEN** 10 records of which 4 are cache hits
- **WHEN** latency statistics are computed
- **THEN** n = 6

#### Scenario: Known values
- **GIVEN** live latencies 100, 200, 300, 400 and 500 ms
- **WHEN** statistics are computed
- **THEN** the median is 300 ms and the maximum is 500 ms

### Requirement: Cold-start probe
The tests SHALL send 5 requests each after at least 10 minutes without endpoint traffic and compare their latency with warm requests (median of each group).

#### Scenario: Idle time enforced
- **GIVEN** the last endpoint request was 3 minutes ago
- **WHEN** a cold-start probe is due
- **THEN** it is not sent as a cold-start sample (it waits or is skipped and logged)

### Requirement: Stability across repeated requests
A fixed set of 10 questions covering all answer types SHALL each be sent 3 times to both routes. Each repetition SHALL be cached under its own run number, so repetitions are real requests but reruns of the script cost nothing. The report SHALL state, per question, whether the retrieved chunks were identical in content and order across runs, and whether the main judge rates the answers as the same in meaning.

#### Scenario: Repetitions are separate requests
- **GIVEN** an empty cache
- **WHEN** one question is sent with run numbers 1, 2 and 3
- **THEN** three requests reach the endpoint

#### Scenario: Identical retrieval detected
- **GIVEN** three runs returning the same chunks in the same order
- **WHEN** stability is evaluated
- **THEN** the question is marked `retrieval_stable = true`

#### Scenario: Reordered retrieval detected
- **GIVEN** three runs returning the same chunks in a different order
- **WHEN** stability is evaluated
- **THEN** the question is marked `retrieval_stable = false` with reason `order`

#### Scenario: Duplicate tie detected
- **GIVEN** three runs whose chunk texts are identical and in the same order, but where identical chunks swap their `source` between two duplicate files
- **WHEN** stability is evaluated
- **THEN** the question is marked `retrieval_stable = false` with reason `duplicate_tie`

### Requirement: Cost proxies
For every collected request the tests SHALL record the number of retrieved chunks, their total characters, and token usage when the endpoint returns it, and SHALL report these per question type.

#### Scenario: Usage absent
- **GIVEN** responses without a `usage` field
- **WHEN** cost proxies are computed
- **THEN** chunk count and size are reported and token usage is marked unavailable

### Requirement: Chunk attribution
Each retrieved chunk SHALL be attributed to a paper by its `source` field (the PDF filename returned by the endpoint), matched against the document list. Chunks with a missing or unmatched `source` SHALL be marked `unknown` and counted.

#### Scenario: Attribution by source field
- **GIVEN** a chunk with `source` = `175 - WOLF.pdf`
- **WHEN** attribution runs
- **THEN** the chunk is attributed to paper 175

#### Scenario: Unknown source
- **GIVEN** a chunk whose `source` is not in the document list
- **WHEN** attribution runs
- **THEN** the chunk is marked `unknown` and the unknown count increases by one

### Requirement: Document coverage
For every one of the 183 papers, the tests SHALL send one retrieval-only (`/v1/context`) query built from the paper's own title and a key phrase from its first page, and SHALL record whether the paper appears among the retrieved chunks and at which rank. The report SHALL list all papers that were not retrieved.

#### Scenario: Paper found
- **GIVEN** a coverage query for paper 029 whose results include a chunk attributed to 029 at rank 2
- **WHEN** coverage is evaluated
- **THEN** paper 029 is marked `found` with rank 2

#### Scenario: Paper not found
- **GIVEN** a coverage query whose results contain no chunk attributed to that paper
- **WHEN** coverage is evaluated
- **THEN** the paper is marked `not_found` and appears in the not-retrieved list

### Requirement: Known risky papers
The report SHALL show coverage results separately for papers with known risks: possible text-extraction problems (105, 141, 033, 010), duplicate pairs (017/037, 028/039, 043/058), and `Agents_3d_world.pdf`, which is outside the document list.

#### Scenario: Risky papers listed
- **WHEN** coverage results are reported
- **THEN** a separate table lists each risky paper with its risk and its coverage result

### Requirement: Duplicate crowding
For `duplicate_paper` questions, the tests SHALL report how many of the retrieved chunks are copies of the same text from the two duplicate files, as a share of all retrieved chunks.

#### Scenario: Crowding measured
- **GIVEN** 5 retrieved chunks of which 4 are pairwise copies from 017 and 037
- **WHEN** crowding is computed
- **THEN** the duplicate share is 0.4 (2 of 5 slots are wasted on copies)

### Requirement: Chat vs context consistency
For a fixed random subset of 30 test questions, the tests SHALL also call `/v1/context` and compare its chunks with the `contexts` returned in the chat response for the same question, and SHALL report the share of questions where both routes return identical chunks (same source, page and text, in the same order).

#### Scenario: Identical retrieval across routes
- **GIVEN** a chat response and a context response with the same 5 chunks in the same order
- **WHEN** consistency is evaluated
- **THEN** the question is marked `consistent`

#### Scenario: Different retrieval across routes
- **GIVEN** a chat response whose chunks differ from the context response in one chunk
- **WHEN** consistency is evaluated
- **THEN** the question is marked `inconsistent` and the differing chunks are recorded
