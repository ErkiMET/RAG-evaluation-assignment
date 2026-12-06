"""Cached, rate-limited, budget-tracked client for the LiteratureExplorer endpoint (spec: endpoint-collection).

- Cache: one JSON file per sha256(route + canonical payload + run) in cache_dir; headers are never stored.
- Concurrency: at most `max_concurrency` requests in flight (default 3).
- Retries: only HTTP 429/502, with increasing delays (2, 4, 8 s); other statuses are returned as-is.
- Budget: every live HTTP attempt (incl. retries) is counted in a persistent counter file.
- Raw records: every call (live or cached) is appended to raw_dir/<stage>.jsonl.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import pathlib
import time
from collections.abc import Awaitable, Callable, Iterable
from datetime import datetime, timezone

import httpx

from le_eval.config import EndpointSettings

RETRY_STATUSES = {429, 502}
DEFAULT_BUDGET = 950


class BudgetExceeded(RuntimeError):
    """Sending another live request would exceed the configured request budget."""


WRONG_KEY = "invalid-key-for-black-box-testing"


def cache_key(route: str, payload, run: int = 1, method: str = "POST", auth: str = "normal",
              raw: bool = False) -> str:
    spec = {"route": route, "payload": payload, "run": run}
    if method != "POST" or auth != "normal" or raw:  # keeps keys of normal requests unchanged
        spec.update(method=method, auth=auth, raw=raw)
    canonical = json.dumps(spec, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _cacheable(status: int | str) -> bool:
    # Transient failures (429, 5xx, timeouts) are not cached, so a later rerun can retry them.
    return isinstance(status, int) and status < 500 and status != 429


class EndpointClient:
    def __init__(
        self,
        settings: EndpointSettings,
        cache_dir: str | pathlib.Path = "cache/endpoint",
        raw_dir: str | pathlib.Path = "data/raw",
        budget: int = DEFAULT_BUDGET,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        max_concurrency: int = 3,
        max_attempts: int = 4,
        timeout: float = 120.0,
    ):
        self._settings = settings
        self.cache_dir = pathlib.Path(cache_dir)
        self.raw_dir = pathlib.Path(raw_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.budget = budget
        self._counter_path = self.cache_dir / "request_count.json"
        self._transport = transport
        self._sleep = sleep
        self._semaphore = asyncio.Semaphore(max_concurrency)
        self.max_attempts = max_attempts
        self.timeout = timeout

    # ---- budget -------------------------------------------------------------------------
    @property
    def requests_used(self) -> int:
        if not self._counter_path.exists():
            return 0
        return json.loads(self._counter_path.read_text(encoding="utf-8"))["requests_used"]

    def _count_request(self) -> None:
        used = self.requests_used
        if used >= self.budget:
            raise BudgetExceeded(f"Request budget reached ({used}/{self.budget}); no request sent.")
        self._counter_path.write_text(json.dumps({"requests_used": used + 1}), encoding="utf-8")

    # ---- cache --------------------------------------------------------------------------
    def _cache_path(self, route: str, payload, run: int, **kw) -> pathlib.Path:
        return self.cache_dir / f"{cache_key(route, payload, run, **kw)}.json"

    def is_cached(self, route: str, payload: dict, run: int = 1) -> bool:
        return self._cache_path(route, payload, run).exists()

    def plan(self, requests: Iterable[tuple[str, dict, int]]) -> dict:
        """Dry run: how many of these requests are cached vs. would be sent live. Sends nothing."""
        items = list(requests)
        cached = sum(self.is_cached(route, payload, run) for route, payload, run in items)
        live = len(items) - cached
        used = self.requests_used
        return {"total": len(items), "cached": cached, "live": live, "requests_used": used,
                "budget": self.budget, "remaining_after": self.budget - used - live}

    # ---- requests -----------------------------------------------------------------------
    async def request(self, route: str, payload: dict, run: int = 1, stage: str = "default") -> dict:
        return await self.request_raw(route, payload, run=run, stage=stage)

    async def request_raw(self, route: str, payload=None, run: int = 1, stage: str = "default",
                          method: str = "POST", auth: str = "normal", raw: bool = False) -> dict:
        """Like request(), but also for probes: other HTTP methods, a raw (possibly invalid) string body,
        and auth = "normal" | "none" | "wrong_key". Only the auth *mode* is ever stored."""
        kw = dict(method=method, auth=auth, raw=raw)
        path = self._cache_path(route, payload, run, **kw)
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            record["cache_hit"] = True
        else:
            async with self._semaphore:
                record = await self._send_with_retries(route, payload, run, **kw)
            if _cacheable(record["status"]):
                path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        self._append_raw(stage, record)
        return record

    async def _send_with_retries(self, route: str, payload, run: int, method: str = "POST",
                                 auth: str = "normal", raw: bool = False) -> dict:
        headers = {"Content-Type": "application/json"}
        if auth == "normal":
            headers["Authorization"] = f"Bearer {self._settings.api_key}"
        elif auth == "wrong_key":
            headers["Authorization"] = f"Bearer {WRONG_KEY}"
        status: int | str = "error"
        body: object = None
        error = None
        latency_ms = None
        attempts = 0
        async with httpx.AsyncClient(base_url=self._settings.base_url, transport=self._transport,
                                     timeout=self.timeout) as http:
            for attempt in range(1, self.max_attempts + 1):
                self._count_request()  # raises BudgetExceeded before sending
                attempts = attempt
                started = time.perf_counter()
                try:
                    if raw:
                        response = await http.request(method, route, content=payload, headers=headers)
                    elif method == "POST":
                        response = await http.post(route, json=payload, headers=headers)
                    else:
                        response = await http.request(method, route, headers=headers)
                    latency_ms = round((time.perf_counter() - started) * 1000)
                    status = response.status_code
                    try:
                        body = response.json()
                    except ValueError:
                        body = response.text
                    error = None if status < 400 else f"HTTP {status}"
                except httpx.TimeoutException:
                    latency_ms = round((time.perf_counter() - started) * 1000)
                    status, body, error = "timeout", None, f"timeout after {self.timeout}s"
                    break
                except httpx.HTTPError as exc:
                    latency_ms = round((time.perf_counter() - started) * 1000)
                    status, body, error = "error", None, type(exc).__name__
                    break
                if status in RETRY_STATUSES and attempt < self.max_attempts:
                    await self._sleep(2 ** attempt)  # 2, 4, 8 s
                    continue
                break
        return {
            "route": route,
            "method": method,
            "auth": auth,
            "payload": payload,
            "run": run,
            "status": status,
            "body": body,
            "error": error,
            "latency_ms": latency_ms,
            "attempts": attempts,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cache_hit": False,
        }

    def _append_raw(self, stage: str, record: dict) -> None:
        with (self.raw_dir / f"{stage}.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
