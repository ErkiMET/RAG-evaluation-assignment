"""Judge-free retrieval and abstention metrics from the gold source paper(s) of each answerable question.

Retrieval is a hit when a retrieved chunk's `source` carries the gold paper's number (chunk attribution by source,
design D5). These need no LLM, so they complement and cross-check the Ragas triad.
"""
from __future__ import annotations

import re

ANSWERABLE = ("single_hop", "multi_hop", "numeric", "vague", "duplicate_paper")
ABSTAIN = re.compile(r"i don.t know|not (?:mentioned|covered|available|provided)|no (?:information|mention)|"
                     r"does not (?:contain|provide|mention)|cannot (?:find|answer)", re.IGNORECASE)


def is_abstention(response: str | None) -> bool:
    """A short answer that declines. Long answers that merely mention a gap are not abstentions."""
    text = response or ""
    return len(text) < 300 and bool(ABSTAIN.search(text))


def _number(source: str | None) -> str | None:
    m = re.match(r"(\d{3}) - ", source or "")
    return m.group(1) if m else None


def gold_numbers(row: dict) -> set[str]:
    return {n for n in (_number(s) for s in row.get("source_docs") or []) if n}


def retrieved_numbers(row: dict) -> list[str | None]:
    return [_number(c.get("source")) for c in row.get("chunks") or []]


def gold_rank(row: dict) -> int | None:
    gold = gold_numbers(row)
    for rank, n in enumerate(retrieved_numbers(row), start=1):
        if n in gold:
            return rank
    return None


def retrieval_metrics(rows: list[dict]) -> dict:
    out = {}
    for type_ in ANSWERABLE:
        group = [r for r in rows if r["type"] == type_ and gold_numbers(r)]
        if not group:
            continue
        ranks = [gold_rank(r) for r in group]
        hits = [rk is not None for rk in ranks]
        abst = [is_abstention(r.get("response")) for r in group]
        out[type_] = {
            "n": len(group),
            "hit_at_5": sum(hits) / len(group),
            "all_gold_at_5": sum(gold_numbers(r) <= set(retrieved_numbers(r)) for r in group) / len(group),
            "mrr": sum(1 / rk for rk in ranks if rk) / len(group),
            "abstained": sum(abst),
            "abstain_gold_retrieved": sum(a and h for a, h in zip(abst, hits)),
            "abstain_gold_missed": sum(a and not h for a, h in zip(abst, hits)),
            "answered_gold_missed": sum((not a) and (not h) for a, h in zip(abst, hits)),
        }
    return out
