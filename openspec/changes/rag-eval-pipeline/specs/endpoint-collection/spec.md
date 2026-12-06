## ADDED Requirements

### Requirement: Cached endpoint requests
The client SHALL store every endpoint response on disk, keyed by a hash of the route, the request payload and an optional run number (default 1), and SHALL serve a repeated identical request with the same run number from the cache without calling the endpoint.

#### Scenario: Repeated question is served from cache
- **GIVEN** an empty cache
- **WHEN** the same question is sent to the same route twice
- **THEN** exactly one HTTP request reaches the endpoint
- **AND** both calls return the same response body

#### Scenario: Different run numbers are cached separately
- **GIVEN** a cached response for a question with run number 1
- **WHEN** the same question is sent with run number 2
- **THEN** a new HTTP request is sent, and sending run number 2 again is a cache hit

#### Scenario: Different routes are cached separately
- **GIVEN** a cached `/v1/chat/completions` response for a question
- **WHEN** the same question is sent to `/v1/context`
- **THEN** a new HTTP request is sent

### Requirement: Limited concurrency
The client SHALL have at most 3 endpoint requests in flight at any time.

#### Scenario: Many questions at once
- **GIVEN** 10 uncached questions submitted together
- **WHEN** they are processed
- **THEN** no more than 3 requests are in flight at the same moment

### Requirement: Polite retry on 429 and 502
The client SHALL wait with increasing delay (at least 2 seconds) before retrying an HTTP 429 or 502 response, SHALL give up after a configurable number of attempts (default 4), and SHALL NOT retry other 4xx responses.

#### Scenario: Throttled, then success
- **GIVEN** the endpoint answers 429 once and then 200
- **WHEN** a question is sent
- **THEN** the client waits at least 2 seconds, retries once, and returns the 200 response

#### Scenario: Persistent 502
- **GIVEN** the endpoint always answers 502
- **WHEN** a question is sent
- **THEN** the client stops after the maximum number of attempts and records the failure

#### Scenario: Client error is not retried
- **GIVEN** the endpoint answers 401
- **WHEN** a question is sent
- **THEN** exactly one request is made and the 401 status and body are recorded

### Requirement: Request budget
The client SHALL count every live request (including retries) in a persistent counter file and SHALL refuse to send an uncached request once the configured budget (default 950) is reached. Cache hits SHALL NOT count.

#### Scenario: Budget exhausted
- **GIVEN** the counter equals the budget
- **WHEN** an uncached question is sent
- **THEN** a BudgetExceeded error is raised and no HTTP request is made

#### Scenario: Cache hit does not use budget
- **GIVEN** the counter equals the budget and the question is cached
- **WHEN** the question is sent
- **THEN** the cached response is returned and the counter is unchanged

### Requirement: Raw response record
For every request the client SHALL record route, payload, HTTP status, response body, latency in milliseconds, timestamp and whether it was a cache hit, and SHALL append it to a JSONL file in `data/raw/`.

#### Scenario: Record contents
- **WHEN** a request completes (success or failure)
- **THEN** one JSONL line with all listed fields is appended

### Requirement: Secrets from environment
Base URLs and API keys SHALL be loaded from `.env` or environment variables, and SHALL NOT appear in source code, cache files, raw records or logs.

#### Scenario: Missing variable
- **GIVEN** `ENDPOINT_API_KEY` is not set
- **WHEN** the client is created
- **THEN** it fails with a message naming `ENDPOINT_API_KEY` (but not any key value)

#### Scenario: No secrets in stored files
- **WHEN** a request is cached and recorded
- **THEN** neither the cache file nor the raw record contains the API key or the Authorization header
