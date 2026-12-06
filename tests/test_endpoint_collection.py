"""Tests for spec: endpoint-collection (one test per scenario).

The endpoint is faked with httpx.MockTransport; sleep is injected so retry tests do not wait.
"""
import asyncio
import json

import httpx
import pytest

from le_eval.client import BudgetExceeded, EndpointClient
from le_eval.config import ConfigError, EndpointSettings, endpoint_settings

FAKE_ENV = {
    "ENDPOINT_BASE_URL": "https://fake-endpoint.example",
    "ENDPOINT_API_KEY": "sk-fake-endpoint-secret-123",
}
SETTINGS = EndpointSettings(base_url=FAKE_ENV["ENDPOINT_BASE_URL"], api_key=FAKE_ENV["ENDPOINT_API_KEY"])
CHAT = "/v1/chat/completions"
CONTEXT = "/v1/context"


def chat_payload(q):
    return {"messages": [{"role": "user", "content": q}]}


class FakeEndpoint:
    """Scripted fake: returns statuses from `script` in order (last one repeats), counts requests."""

    def __init__(self, script=(200,), body=None, delay=0.0):
        self.script = list(script)
        self.body = body or {"ok": True}
        self.delay = delay
        self.calls = []
        self.in_flight = 0
        self.max_in_flight = 0

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            self.calls.append(request)
            status = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
            return httpx.Response(status, json=self.body if status == 200 else {"error": f"status {status}"})
        finally:
            self.in_flight -= 1

    @property
    def transport(self):
        return httpx.MockTransport(self.handler)


class FakeSleep:
    def __init__(self):
        self.delays = []

    async def __call__(self, seconds):
        self.delays.append(seconds)


def make_client(tmp_path, fake, budget=950, sleep=None, max_attempts=4):
    return EndpointClient(
        SETTINGS,
        cache_dir=tmp_path / "cache",
        raw_dir=tmp_path / "raw",
        budget=budget,
        transport=fake.transport,
        sleep=sleep or FakeSleep(),
        max_attempts=max_attempts,
    )


# Requirement: Cached endpoint requests
async def test_repeated_question_is_served_from_cache(tmp_path):
    fake = FakeEndpoint()
    client = make_client(tmp_path, fake)

    first = await client.request(CHAT, chat_payload("What is WOLF?"))
    second = await client.request(CHAT, chat_payload("What is WOLF?"))

    assert len(fake.calls) == 1
    assert first["body"] == second["body"]
    assert second["cache_hit"] is True


async def test_different_run_numbers_are_cached_separately(tmp_path):
    fake = FakeEndpoint()
    client = make_client(tmp_path, fake)

    await client.request(CHAT, chat_payload("q"), run=1)
    await client.request(CHAT, chat_payload("q"), run=2)
    again = await client.request(CHAT, chat_payload("q"), run=2)

    assert len(fake.calls) == 2
    assert again["cache_hit"] is True


async def test_different_routes_are_cached_separately(tmp_path):
    fake = FakeEndpoint()
    client = make_client(tmp_path, fake)

    await client.request(CHAT, chat_payload("What is WOLF?"))
    await client.request(CONTEXT, {"query": "What is WOLF?"})

    assert len(fake.calls) == 2


# Requirement: Limited concurrency
async def test_many_questions_at_once(tmp_path):
    fake = FakeEndpoint(delay=0.02)
    client = make_client(tmp_path, fake)

    await asyncio.gather(*(client.request(CHAT, chat_payload(f"q{i}")) for i in range(10)))

    assert len(fake.calls) == 10
    assert fake.max_in_flight <= 3


# Requirement: Polite retry on 429 and 502
async def test_throttled_then_success(tmp_path):
    fake = FakeEndpoint(script=(429, 200))
    sleep = FakeSleep()
    client = make_client(tmp_path, fake, sleep=sleep)

    record = await client.request(CHAT, chat_payload("q"))

    assert record["status"] == 200
    assert len(fake.calls) == 2
    assert sleep.delays and sleep.delays[0] >= 2


async def test_persistent_502(tmp_path):
    fake = FakeEndpoint(script=(502,))
    sleep = FakeSleep()
    client = make_client(tmp_path, fake, sleep=sleep, max_attempts=4)

    record = await client.request(CHAT, chat_payload("q"))

    assert len(fake.calls) == 4
    assert record["status"] == 502
    assert record["error"]
    assert sleep.delays == sorted(sleep.delays)  # increasing delays


async def test_client_error_is_not_retried(tmp_path):
    fake = FakeEndpoint(script=(401,))
    client = make_client(tmp_path, fake)

    record = await client.request(CHAT, chat_payload("q"))

    assert len(fake.calls) == 1
    assert record["status"] == 401
    assert record["body"] == {"error": "status 401"}


# Requirement: Request budget
async def test_budget_exhausted(tmp_path):
    # GIVEN the counter equals the budget
    fake = FakeEndpoint()
    client = make_client(tmp_path, fake, budget=2)
    await client.request(CHAT, chat_payload("q1"))
    await client.request(CHAT, chat_payload("q2"))
    assert client.requests_used == 2

    # WHEN an uncached question is sent / THEN BudgetExceeded and no HTTP request
    with pytest.raises(BudgetExceeded):
        await client.request(CHAT, chat_payload("q3"))
    assert len(fake.calls) == 2


async def test_cache_hit_does_not_use_budget(tmp_path):
    # GIVEN the counter equals the budget and the question is cached
    fake = FakeEndpoint()
    client = make_client(tmp_path, fake, budget=1)
    await client.request(CHAT, chat_payload("q1"))
    assert client.requests_used == 1

    # WHEN it is sent again / THEN served from cache, counter unchanged
    record = await client.request(CHAT, chat_payload("q1"))
    assert record["cache_hit"] is True
    assert client.requests_used == 1


async def test_budget_counter_persists_between_clients(tmp_path):
    fake = FakeEndpoint()
    await make_client(tmp_path, fake).request(CHAT, chat_payload("q1"))

    assert make_client(tmp_path, fake).requests_used == 1


# Requirement: Raw response record
async def test_record_contents(tmp_path):
    fake = FakeEndpoint(script=(200,))
    client = make_client(tmp_path, fake)

    await client.request(CHAT, chat_payload("q"), stage="testset")
    await client.request(CHAT, chat_payload("q"), stage="testset")  # cache hit is recorded too

    lines = (tmp_path / "raw" / "testset.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    for line in lines:
        record = json.loads(line)
        for key in ("route", "payload", "run", "status", "body", "latency_ms", "timestamp", "cache_hit"):
            assert key in record
    assert [json.loads(l)["cache_hit"] for l in lines] == [False, True]


# Requirement: Secrets from environment
def test_missing_variable():
    env = {k: v for k, v in FAKE_ENV.items() if k != "ENDPOINT_API_KEY"}

    with pytest.raises(ConfigError) as exc:
        endpoint_settings(env)

    message = str(exc.value)
    assert "ENDPOINT_API_KEY" in message
    for secret in FAKE_ENV.values():
        assert secret not in message


async def test_no_secrets_in_stored_files(tmp_path):
    fake = FakeEndpoint()
    client = make_client(tmp_path, fake)

    await client.request(CHAT, chat_payload("q"), stage="testset")

    assert fake.calls[0].headers["Authorization"] == f"Bearer {SETTINGS.api_key}"  # key is sent...
    for path in tmp_path.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8")
            assert SETTINGS.api_key not in text  # ...but never stored
            assert "Authorization" not in text


# Task 2.6: dry run
async def test_dry_run_sends_nothing(tmp_path):
    fake = FakeEndpoint()
    client = make_client(tmp_path, fake, budget=10)
    await client.request(CHAT, chat_payload("cached"))

    plan = client.plan([(CHAT, chat_payload("cached"), 1), (CHAT, chat_payload("new"), 1)])

    assert plan == {"total": 2, "cached": 1, "live": 1, "requests_used": 1, "budget": 10, "remaining_after": 8}
    assert len(fake.calls) == 1  # only the setup request


# A replay from cache must not erase the original live measurements (latency stats exclude cache hits)
def test_replay_keeps_original_measurements():
    from le_eval.collect import keep_original_measurements
    old = [{"id": "q1", "question": "Q?", "cache_hit": False, "latency_ms": 1300,
            "context_route": {"cache_hit": False, "latency_ms": 900, "contexts": []}},
           {"id": "q2", "question": "R?", "cache_hit": True, "latency_ms": 5, "context_route": None}]
    new = [{"id": "q1", "question": "Q?", "cache_hit": True, "latency_ms": 1300,
            "context_route": {"cache_hit": True, "latency_ms": 900, "contexts": []}},
           {"id": "q2", "question": "R?", "cache_hit": True, "latency_ms": 5, "context_route": None},
           {"id": "q3", "question": "S?", "cache_hit": True, "latency_ms": 7, "context_route": None}]
    merged = keep_original_measurements(new, old)
    assert merged[0]["cache_hit"] is False and merged[0]["context_route"]["cache_hit"] is False
    assert merged[1]["cache_hit"] is True          # was a hit originally too
    assert merged[2]["cache_hit"] is True          # new question: nothing to preserve


def test_replay_does_not_keep_measurements_of_a_changed_question():
    from le_eval.collect import keep_original_measurements
    old = [{"id": "q1", "question": "Old?", "cache_hit": False, "latency_ms": 1, "context_route": None}]
    new = [{"id": "q1", "question": "New?", "cache_hit": True, "latency_ms": 2, "context_route": None}]
    assert keep_original_measurements(new, old)[0]["cache_hit"] is True
