"""Black-box system tests (spec: system-blackbox-testing): probes, contract, latency, cold start,
stability, cost, coverage, risky papers, duplicate crowding and route consistency."""
from __future__ import annotations

import datetime as dt
import re
import statistics

from le_eval.client import EndpointClient
from le_eval.papers import Paper

# ---- probes ---------------------------------------------------------------------------------


def _matches(expect: str, status) -> bool:
    if not isinstance(status, int):
        return False
    for option in str(expect).split("|"):
        option = option.strip()
        if option.endswith("xx") and str(status)[0] == option[0]:
            return True
        if option.isdigit() and int(option) == status:
            return True
    return False


def evaluate_probe(probe: dict, status) -> dict:
    ok = _matches(probe["expect"], status)
    severity = None
    if not ok:
        severity = "critical" if probe.get("category") == "auth" and status == 200 else "major"
    return {"result": "pass" if ok else "fail", "severity": severity}


LONG_QUESTION = ("Please summarise everything the papers say about retrieval-augmented generation. "
                 + "This sentence is padding to make the request very long. " * 360)[:20000]


async def run_probe(client: EndpointClient, probe: dict, stage: str = "probes") -> dict:
    if probe.get("long_question"):
        probe = {**probe, "json": {"messages": [{"role": "user", "content": LONG_QUESTION}]}
                 if probe["route"].endswith("completions") else {"query": LONG_QUESTION}}
    record = await client.request_raw(
        probe["route"], probe.get("raw") if "raw" in probe else probe.get("json"),
        stage=stage, method=probe.get("method", "POST"), auth=probe.get("auth", "normal"), raw="raw" in probe)
    body = record["body"]
    verdict = evaluate_probe(probe, record["status"])
    extra = {}
    if probe.get("expect_answer") and verdict["result"] == "pass":
        answer = check_contract(body).get("answer") if isinstance(body, dict) else None
        if not answer:
            verdict = {"result": "fail", "severity": "major"}
            extra["note"] = "expected a non-empty answer"
    return {"id": probe["id"], "category": probe["category"], "kind": probe.get("kind"), "route": probe["route"],
            "expect": probe["expect"], "status": record["status"], **verdict, **extra,
            "latency_ms": record["latency_ms"], "body": str(body)[:300]}


# ---- OpenAI contract ------------------------------------------------------------------------
def check_contract(body: dict) -> dict:
    missing = []
    answer = None
    try:
        answer = body["choices"][0]["message"]["content"]
    except (TypeError, KeyError, IndexError):
        missing.append("choices[0].message.content")
    if not isinstance(body, dict) or "model" not in body:
        missing.append("model")
    usage_present = isinstance(body, dict) and isinstance(body.get("usage"), dict)
    return {"result": "fail" if missing else "pass", "missing": missing, "usage_present": usage_present,
            "answer": answer}


# ---- latency / cold start / cost ------------------------------------------------------------
def _quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    pos = (len(values) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def latency_stats(records: list[dict]) -> dict:
    values = [r["latency_ms"] for r in records if not r.get("cache_hit") and isinstance(r.get("latency_ms"), (int, float))]
    if not values:
        return {"n": 0, "median": None, "q1": None, "q3": None, "iqr": None, "p95": None, "max": None}
    q1, q3 = _quantile(values, 0.25), _quantile(values, 0.75)
    return {"n": len(values), "median": statistics.median(values), "q1": round(q1), "q3": round(q3),
            "iqr": round(q3 - q1), "p95": round(_quantile(values, 0.95)), "max": max(values)}


def is_cold(last_request: dt.datetime, now: dt.datetime, idle_minutes: int = 10) -> bool:
    return (now - last_request) >= dt.timedelta(minutes=idle_minutes)


def cost_proxies(rows: list[dict]) -> dict:
    out = {}
    for type_ in sorted({r["type"] for r in rows}):
        group = [r for r in rows if r["type"] == type_]
        n_chunks = [len(r.get("chunks") or []) for r in group]
        chars = [sum(len(c.get("text", "")) for c in r.get("chunks") or []) for r in group]
        tokens = [r["usage"]["total_tokens"] for r in group if isinstance(r.get("usage"), dict)]
        out[type_] = {"n": len(group), "chunks_mean": statistics.fmean(n_chunks) if n_chunks else None,
                      "chunk_chars_mean": round(statistics.fmean(chars)) if chars else None,
                      "tokens_total_mean": round(statistics.fmean(tokens)) if tokens else None}
    return out


# ---- stability / consistency ----------------------------------------------------------------
STABILITY_TYPES = ("single_hop", "multi_hop", "numeric", "vague", "duplicate_paper")


def stability_questions(records: list[dict], n: int = 10, seed: int = 42) -> list[dict]:
    """A fixed, seeded set of n questions spread evenly over the answer types."""
    import random

    rng = random.Random(seed)
    per_type = n // len(STABILITY_TYPES)
    picked = []
    for type_ in STABILITY_TYPES:
        pool = sorted((r for r in records if r["type"] == type_), key=lambda r: r["id"])
        picked += rng.sample(pool, min(per_type, len(pool)))
    return picked
def _key(chunk: dict) -> tuple:
    return chunk.get("source"), chunk.get("page"), chunk.get("text")


def retrieval_stability(runs: list[list[dict]]) -> dict:
    keys = [[_key(c) for c in run] for run in runs]
    if all(k == keys[0] for k in keys):
        return {"retrieval_stable": True, "reason": None}
    texts = [[" ".join((c.get("text") or "").split()) for c in run] for run in runs]
    if all(t == texts[0] for t in texts):  # same texts in the same order; only duplicate files' labels swap
        return {"retrieval_stable": False, "reason": "duplicate_tie"}
    if all(sorted(k, key=str) == sorted(keys[0], key=str) for k in keys):
        return {"retrieval_stable": False, "reason": "order"}
    return {"retrieval_stable": False, "reason": "content"}


def route_consistency(chat_chunks: list[dict], context_chunks: list[dict]) -> dict:
    a, b = [_key(c) for c in chat_chunks], [_key(c) for c in context_chunks]
    if a == b:
        return {"status": "consistent", "differing": []}
    differing = [{"source": k[0], "page": k[1]} for k in set(a) ^ set(b)]
    return {"status": "inconsistent", "differing": differing or [{"note": "same chunks, different order"}]}


# ---- multi-turn retrieval ---------------------------------------------------------------------
# (id, topic, gold paper numbers, first question, canned first answer, follow-up with a pronoun, standalone control)
_MT = [
    ("react", "ReAct", [17, 37], "What is ReAct?", "ReAct interleaves reasoning traces and actions in language models.",
     "Which benchmarks was it evaluated on?", "Which benchmarks was ReAct evaluated on?"),
    ("reflexion", "Reflexion", [38], "What is Reflexion?", "Reflexion lets agents learn from verbal feedback.",
     "How does it store that feedback?", "How does Reflexion store verbal feedback?"),
    ("hyde", "HyDE", [28, 39], "What is HyDE?", "HyDE generates hypothetical documents to improve dense retrieval.",
     "What are its limitations?", "What are the limitations of HyDE?"),
    ("generative", "Generative Agents", [68], "What are Generative Agents?",
     "They are agents that simulate believable human behaviour.", "What components make up their architecture?",
     "What components make up the Generative Agents architecture?"),
    ("autogen", "AutoGen", [64], "What is AutoGen?", "AutoGen is a framework for multi-agent conversations.",
     "How do the agents talk to each other?", "How do AutoGen agents talk to each other?"),
    ("chatdev", "ChatDev", [73], "What is ChatDev?", "ChatDev is a software company run by communicating agents.",
     "Which roles do the agents take?", "Which roles do the agents in ChatDev take?"),
    ("voyager", "Voyager", [128], "What is Voyager?", "Voyager is an LLM-powered lifelong learning agent in Minecraft.",
     "What is its skill library used for?", "What is the Voyager skill library used for?"),
    ("webarena", "WebArena", [156], "What is WebArena?", "WebArena is a realistic web environment for agents.",
     "What kinds of tasks does it contain?", "What kinds of tasks does WebArena contain?"),
]
MULTITURN_CASES = [{"id": i, "topic": t, "gold": g, "first": q1, "assistant": a, "followup": f, "standalone": sa}
                   for i, t, g, q1, a, f, sa in _MT]


def multiturn_payloads(case: dict) -> tuple[dict, dict]:
    """(follow-up conversation, standalone control question), both for the chat route."""
    follow = {"messages": [{"role": "user", "content": case["first"]},
                           {"role": "assistant", "content": case["assistant"]},
                           {"role": "user", "content": case["followup"]}]}
    return follow, {"messages": [{"role": "user", "content": case["standalone"]}]}


def multiturn_result(case: dict, follow_body, alone_body) -> dict:
    def hit(body) -> bool:
        contexts = (body or {}).get("contexts") if isinstance(body, dict) else None
        found = {str(c.get("source") or "")[:3] for c in contexts or []}
        return any(f"{n:03d}" in found for n in case["gold"])

    return {"id": case["id"], "followup_hit": hit(follow_body), "standalone_hit": hit(alone_body)}


# ---- coverage / risky papers / crowding -----------------------------------------------------
def coverage_query(paper: Paper, first_page_text: str, words: int = 25) -> str:
    text = " ".join(first_page_text.split())
    match = re.search(r"abstract[\s:.\-—]*", text, re.IGNORECASE)
    phrase = " ".join(text[match.end():].split()[:words]) if match else " ".join(text.split()[:words])
    return f"{paper.title}. {phrase}"


def coverage_result(paper: Paper, body, papers: list[Paper]) -> dict:
    by_file = {p.filename: p.number for p in papers}
    contexts = body.get("contexts") if isinstance(body, dict) else None
    for rank, chunk in enumerate(contexts or [], start=1):
        source = chunk.get("source") or ""
        number = by_file.get(source)
        if number is None and re.match(r"^\d{3} - ", source):  # same file, different spelling (ligatures, τ)
            number = int(source[:3])
        if number == paper.number:
            return {"number": paper.number, "status": "found", "rank": rank}
    return {"number": paper.number, "status": "not_found", "rank": None}


RISKY = [
    ("105", "non-ASCII filename (ﬁ ligature); pdftotext could not open it"),
    ("141", "non-ASCII filename (τ); pdftotext could not open it"),
    ("033", "image-heavy first pages (practitioner guide)"),
    ("010", "image-heavy first pages"),
    ("017", "duplicate of 037 (ReAct)"), ("037", "duplicate of 017 (ReAct)"),
    ("028", "duplicate of 039 (HyDE)"), ("039", "duplicate of 028 (HyDE)"),
    ("043", "duplicate of 058 (Agent Harness)"), ("058", "duplicate of 043 (Agent Harness)"),
    ("Agents_3d_world.pdf", "outside the document list; same paper as 054 (Lumine)"),
]


def risky_papers_table(coverage: dict[int, dict], extra: dict | None = None) -> list[dict]:
    rows = []
    for paper, risk in RISKY:
        result = coverage.get(int(paper)) if paper.isdigit() else (extra or {}).get(paper)
        rows.append({"paper": paper, "risk": risk,
                     "coverage": (result or {}).get("status", "not tested"), "rank": (result or {}).get("rank")})
    return rows


def crowding_share(retrieved: list[dict]) -> float:
    """Share of retrieved slots wasted on copies of a chunk already retrieved (identical text)."""
    if not retrieved:
        return 0.0
    seen, wasted = set(), 0
    for chunk in retrieved:
        text = " ".join((chunk.get("text") or "").split())
        if text in seen:
            wasted += 1
        seen.add(text)
    return wasted / len(retrieved)
