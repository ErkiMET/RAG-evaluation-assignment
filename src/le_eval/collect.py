"""Run the test set through the endpoint (design D3): chat route for all, /v1/context for a seeded subset."""
from __future__ import annotations

import asyncio
import json
import pathlib
import random

from le_eval.client import EndpointClient

CHAT = "/v1/chat/completions"
CONTEXT = "/v1/context"


def chat_payload(question: str) -> dict:
    return {"messages": [{"role": "user", "content": question}]}


def context_payload(question: str) -> dict:
    return {"query": question}


def context_subset(ids: list[str], n: int = 30, seed: int = 42) -> list[str]:
    return sorted(random.Random(seed).sample(sorted(ids), min(n, len(ids))))


def planned_requests(records: list[dict], subset_n: int = 30, seed: int = 42,
                     subset_ids: list[str] | None = None) -> list[tuple[str, dict, int]]:
    subset = set(subset_ids if subset_ids is not None else context_subset([r["id"] for r in records], subset_n, seed))
    plan = [(CHAT, chat_payload(r["question"]), 1) for r in records]
    plan += [(CONTEXT, context_payload(r["question"]), 1) for r in records if r["id"] in subset]
    return plan


def _answer(body) -> str | None:
    try:
        return body["choices"][0]["message"]["content"]
    except (TypeError, KeyError, IndexError):
        return None


async def collect_testset(client: EndpointClient, records: list[dict], subset_n: int = 30, seed: int = 42,
                          subset_ids: list[str] | None = None) -> list[dict]:
    """subset_ids: the /v1/context subset computed over the FULL test set, so a --limit smoke run sends exactly
    the requests the full run would (and the full run then reuses them from the cache)."""
    subset = set(subset_ids if subset_ids is not None else context_subset([r["id"] for r in records], subset_n, seed))

    async def one(r: dict) -> dict:
        chat = await client.request(CHAT, chat_payload(r["question"]), stage="testset_chat")
        body = chat["body"] if isinstance(chat["body"], dict) else {}
        context = None
        if r["id"] in subset:
            ctx = await client.request(CONTEXT, context_payload(r["question"]), stage="testset_context")
            context = {"status": ctx["status"], "latency_ms": ctx["latency_ms"], "cache_hit": ctx["cache_hit"],
                       "contexts": (ctx["body"] or {}).get("contexts") if isinstance(ctx["body"], dict) else None}
        return {
            **r,
            "status": chat["status"],
            "latency_ms": chat["latency_ms"],
            "cache_hit": chat["cache_hit"],
            "response": _answer(body),
            "chunks": body.get("contexts") or [],
            "retrieved_contexts": [c.get("text", "") for c in body.get("contexts") or []],
            "sources": body.get("sources") or [],
            "usage": body.get("usage"),
            "context_route": context,
        }

    return list(await asyncio.gather(*(one(r) for r in records)))


def keep_original_measurements(new_rows: list[dict], old_rows: list[dict]) -> list[dict]:
    """A replay from cache marks every row as a cache hit; latency statistics exclude cache hits, so a replay
    would erase the original measurements. Keep the earlier cache_hit flags for unchanged questions."""
    old = {r["id"]: r for r in old_rows}
    for row in new_rows:
        prev = old.get(row["id"])
        if not prev or prev.get("question") != row.get("question"):
            continue
        row["cache_hit"] = prev["cache_hit"]
        if isinstance(row.get("context_route"), dict) and isinstance(prev.get("context_route"), dict):
            row["context_route"]["cache_hit"] = prev["context_route"]["cache_hit"]
    return new_rows


def save_responses(rows: list[dict], path: str | pathlib.Path = "data/responses.jsonl") -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
