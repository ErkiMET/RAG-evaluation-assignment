"""LIVE stage runners used by the CLI. Each stage glues tested functions together, goes through the cached,
budgeted EndpointClient and writes its result to results/ so that reruns are free (design D3, D9)."""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import math
import pathlib
import statistics

import yaml

from le_eval.client import EndpointClient
from le_eval.collect import CHAT, CONTEXT, chat_payload, collect_testset, context_payload, context_subset, \
    planned_requests, save_responses
from le_eval.config import endpoint_settings, judge_settings
from le_eval.testset import load_jsonl

TESTSET = pathlib.Path("data/testset.jsonl")
RESPONSES = pathlib.Path("data/responses.jsonl")
RESULTS = pathlib.Path("results")
SYSTEM = RESULTS / "system"
SEED = 42


def client() -> EndpointClient:
    return EndpointClient(endpoint_settings())


def _write(path: pathlib.Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _read(path: pathlib.Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


# ---- collection -----------------------------------------------------------------------------
def collect(limit: int | None = None, dry_run: bool = False) -> dict:
    records = load_jsonl(TESTSET)
    subset = context_subset([r["id"] for r in records], 30, SEED)
    chosen = records[:limit] if limit else records
    c = client()
    plan = c.plan(planned_requests(chosen, subset_ids=subset))
    if dry_run:
        return {"dry_run": plan}
    rows = asyncio.run(collect_testset(c, chosen, subset_ids=subset))
    if not limit:
        if RESPONSES.exists():  # a replay must not turn the original live measurements into "cache hits"
            from le_eval.collect import keep_original_measurements
            rows = keep_original_measurements(rows, load_jsonl(RESPONSES))
        save_responses(rows, RESPONSES)
    statuses = {}
    for r in rows:
        statuses[str(r["status"])] = statuses.get(str(r["status"]), 0) + 1
    return {"plan": plan, "rows": len(rows), "statuses": statuses, "requests_used": c.requests_used}


# ---- Ragas evaluation -----------------------------------------------------------------------
def evaluate(judge: str = "large", limit: int | None = None) -> dict:
    from le_eval.evaluate import evaluate_rows, ragas_scorers, second_judge_subset
    from le_eval.judge import build_judge

    rows = load_jsonl(RESPONSES)
    if judge == "small":
        keep = set(second_judge_subset([r["id"] for r in rows], 30, SEED))
        rows = [r for r in rows if r["id"] in keep]
    if limit:
        rows = rows[:limit]

    async def main():
        j = build_judge(judge_settings(), judge)  # async client created inside this loop
        return await evaluate_rows(rows, ragas_scorers(j), judge_name=judge)

    results = asyncio.run(main())
    out = RESULTS / f"eval_{judge}.jsonl"
    if not limit:
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    nan = {m: sum(1 for r in results if isinstance(r.get(m), float) and math.isnan(r[m]))
           for m in ("context_relevance", "faithfulness", "answer_relevancy", "refusal")}
    return {"judge": judge, "rows": len(results), "nan": nan,
            "sample": [{k: v for k, v in r.items() if not k.endswith("_reason")} for r in results[:3]]}


def label_sheet() -> dict:
    from le_eval.evaluate import make_label_sheet

    results = load_jsonl(RESULTS / "eval_large.jsonl")
    rows_by_id = {r["id"]: r for r in load_jsonl(RESPONSES)}
    path = pathlib.Path("data/human_labels.csv")
    if path.exists():
        return {"skipped": f"{path} exists (may hold your labels); delete it to regenerate"}
    make_label_sheet(results, path, rows_by_id, seed=SEED)
    return {"written": str(path)}


# ---- system tests ---------------------------------------------------------------------------
def probes() -> list[dict]:
    from le_eval.system import run_probe

    catalogue = yaml.safe_load(pathlib.Path("data/probes.yaml").read_text(encoding="utf-8"))
    c = client()

    async def main():
        return [await run_probe(c, p) for p in catalogue]  # sequential: probes are few and some are odd

    results = asyncio.run(main())
    _write(SYSTEM / "probes.json", results)
    return results


def contract() -> list[dict]:
    """Contract fields on a collected answer (no request), the official openai client (1 request, counted,
    stored), and how multi-turn / system messages were handled (from the probe results)."""
    from le_eval.system import check_contract

    path = SYSTEM / "contract.json"
    if path.exists():
        return _read(path)
    rows = []
    first = next(r for r in load_jsonl(pathlib.Path("data/raw/testset_chat.jsonl")) if r["status"] == 200)
    fields = check_contract(first["body"])
    rows.append({"check": "response fields", "result": fields["result"], "missing": ",".join(fields["missing"]),
                 "note": f"usage present: {fields['usage_present']}"})
    c = client()
    c._count_request()  # the openai client bypasses EndpointClient, so count it against the budget by hand
    try:
        from openai import OpenAI

        s = endpoint_settings()
        oc = OpenAI(base_url=s.base_url.rstrip("/") + "/v1", api_key=s.api_key, timeout=120, max_retries=0)
        resp = oc.chat.completions.create(model="literature-explorer",
                                          messages=[{"role": "user", "content": "What is ReAct?"}])
        ok = bool(resp.choices and resp.choices[0].message.content)
        rows.append({"check": "official openai client", "result": "pass" if ok else "fail", "missing": "",
                     "note": f"model={resp.model!r}"})
    except Exception as exc:  # recorded, never raised
        rows.append({"check": "official openai client", "result": "fail", "missing": "",
                     "note": f"{type(exc).__name__}: {str(exc)[:150]}"})
    for p in _read(SYSTEM / "probes.json", []):
        if p["category"] == "contract":
            handled = "rejected" if p["status"] != 200 else "accepted"
            rows.append({"check": p["kind"], "result": handled, "missing": "", "note": p["body"][:160]})
    _write(path, rows)
    return rows


SAME_MEANING_PROMPT = (
    "Question:\n{question}\n\nThree answers to the same question, produced by the same system:\n"
    "A:\n{a}\n\nB:\n{b}\n\nC:\n{c}\n\n"
    "Answer 'same' if all three answers state the same facts and conclusions (wording may differ), "
    "otherwise 'different'."
)


def stability() -> list[dict]:
    from le_eval.system import retrieval_stability, stability_questions

    records = load_jsonl(TESTSET)
    questions = stability_questions(records, 10, SEED)
    c = client()

    async def main():
        from ragas.metrics import DiscreteMetric

        from le_eval.judge import build_judge

        llm = build_judge(judge_settings(), "large").llm_uncached  # DiscreteMetric: no disk cache
        same = DiscreteMetric(name="same_meaning", allowed_values=["same", "different"], prompt=SAME_MEANING_PROMPT)
        out = []
        for q in questions:
            chats = [await c.request(CHAT, chat_payload(q["question"]), run=n, stage="stability")
                     for n in (1, 2, 3)]
            ctxs = [await c.request(CONTEXT, context_payload(q["question"]), run=n, stage="stability")
                    for n in (1, 2, 3)]
            chat_chunks = [(r["body"] or {}).get("contexts") or [] if isinstance(r["body"], dict) else [] for r in chats]
            ctx_chunks = [(r["body"] or {}).get("contexts") or [] if isinstance(r["body"], dict) else [] for r in ctxs]
            answers = []
            for r in chats:
                try:
                    answers.append(r["body"]["choices"][0]["message"]["content"])
                except (TypeError, KeyError, IndexError):
                    answers.append("")
            verdict = await same.ascore(llm=llm, question=q["question"], a=answers[0], b=answers[1], c=answers[2])
            chat_s, ctx_s = retrieval_stability(chat_chunks), retrieval_stability(ctx_chunks)
            out.append({"id": q["id"], "type": q["type"],
                        "chat_retrieval_stable": chat_s["retrieval_stable"], "chat_reason": chat_s["reason"],
                        "context_retrieval_stable": ctx_s["retrieval_stable"], "context_reason": ctx_s["reason"],
                        "answers_same_meaning": verdict.value, "judge_reason": (verdict.reason or "")[:200]})
        return out

    results = asyncio.run(main())
    _write(SYSTEM / "stability.json", results)
    return results


def coverage(dry_run: bool = False) -> dict:
    from le_eval.papers import PAPER_DIR, Paper, extract_text, list_papers
    from le_eval.system import coverage_query, coverage_result

    papers = list_papers()
    queries = [(p, context_payload(coverage_query(p, extract_text(PAPER_DIR / p.filename, max_pages=1))))
               for p in papers]
    extra_pdf = pathlib.Path("papers/Agents_3d_world.pdf")
    extra_query = context_payload(coverage_query(Paper(0, "Agents in a 3D world", extra_pdf.name, None),
                                                 extract_text(extra_pdf, max_pages=1)))
    c = client()
    plan = c.plan([(CONTEXT, q, 1) for _, q in queries] + [(CONTEXT, extra_query, 1)])
    if dry_run:
        return {"dry_run": plan}

    async def main():
        results = await asyncio.gather(*(c.request(CONTEXT, q, stage="coverage") for _, q in queries))
        extra = await c.request(CONTEXT, extra_query, stage="coverage")
        return results, extra

    results, extra = asyncio.run(main())
    cov = {}
    for (p, _), rec in zip(queries, results):
        res = coverage_result(p, rec["body"], papers) if rec["status"] == 200 else \
            {"number": p.number, "status": f"error {rec['status']}", "rank": None}
        cov[str(p.number)] = {"status": res["status"], "rank": res["rank"], "title": p.title[:60]}
    sources = [ch.get("source") for ch in ((extra["body"] or {}).get("contexts") or [])] \
        if isinstance(extra["body"], dict) else []
    rank = next((i for i, s in enumerate(sources, 1) if s == extra_pdf.name), None)
    cov_extra = {extra_pdf.name: {"status": "found" if rank else "not_found", "rank": rank,
                                  "returned_sources": ", ".join(dict.fromkeys(s for s in sources if s))}}
    _write(SYSTEM / "coverage.json", {"coverage": cov, "coverage_extra": cov_extra})
    found = sum(v["status"] == "found" for v in cov.values())
    return {"found": found, "total": len(cov), "extra": cov_extra, "requests_used": c.requests_used}


def multiturn(dry_run: bool = False) -> dict:
    """8 follow-up conversations + 8 standalone controls on the chat route (16 requests): is the paper the
    follow-up refers to retrieved, compared with asking the same thing as a standalone question?"""
    from le_eval.system import MULTITURN_CASES, multiturn_payloads, multiturn_result

    c = client()
    pairs = [(case, *multiturn_payloads(case)) for case in MULTITURN_CASES]
    plan = c.plan([(CHAT, payload, 1) for _, f, a in pairs for payload in (f, a)])
    if dry_run:
        return {"dry_run": plan}

    async def main():
        out = []
        for case, follow, alone in pairs:
            rf = await c.request(CHAT, follow, stage="multiturn")
            ra = await c.request(CHAT, alone, stage="multiturn")
            res = multiturn_result(case, rf["body"], ra["body"])

            def answer(r):
                try:
                    return r["body"]["choices"][0]["message"]["content"][:160]
                except (TypeError, KeyError, IndexError):
                    return ""
            out.append({**res, "topic": case["topic"], "followup": case["followup"],
                        "followup_answer": answer(rf), "standalone_answer": answer(ra)})
        return out

    results = asyncio.run(main())
    _write(SYSTEM / "multiturn.json", results)
    return {"followup_hits": sum(r["followup_hit"] for r in results),
            "standalone_hits": sum(r["standalone_hit"] for r in results), "n": len(results),
            "requests_used": c.requests_used}


def _last_live_request(raw_dir: str | pathlib.Path = "data/raw") -> dt.datetime | None:
    latest = None
    for f in pathlib.Path(raw_dir).glob("*.jsonl"):
        for r in load_jsonl(f):  # not str.splitlines(): it also splits on U+2028 inside paper text
            if not r.get("cache_hit") and r.get("timestamp"):
                t = dt.datetime.fromisoformat(r["timestamp"])
                latest = t if latest is None or t > latest else latest
    return latest


COLD_QUESTIONS = [
    "What problem does the Reflexion paper address?",
    "How does HyDE create hypothetical documents for retrieval?",
    "What is the main idea of the ReAct prompting method?",
    "Which benchmarks are used to evaluate LLM agents in the papers?",
    "What risks of LLM agents do the safety papers discuss?",
]


def cold_start(idle_minutes: int = 10) -> list[dict]:
    """5 requests, each sent only after >= idle_minutes without endpoint traffic (spec: Idle time enforced).
    Blocks for about an hour; run it last, in the background."""
    import time

    from le_eval.system import is_cold

    path = SYSTEM / "cold_start.json"
    done = _read(path, [])
    c = client()
    for i, question in enumerate(COLD_QUESTIONS[len(done):], start=len(done) + 1):
        while True:
            last = _last_live_request()
            now = dt.datetime.now(last.tzinfo if last else None)
            if last is None or is_cold(last, now, idle_minutes):
                break
            wait = (last + dt.timedelta(minutes=idle_minutes) - now).total_seconds() + 5
            print(f"cold sample {i}: waiting {wait:.0f} s for {idle_minutes} min idle", flush=True)
            time.sleep(max(5.0, wait))
        idle = (now - last).total_seconds() / 60 if last else None
        rec = asyncio.run(c.request(CHAT, chat_payload(question), stage="cold_start"))
        done.append({"sample": i, "question": question, "status": rec["status"], "latency_ms": rec["latency_ms"],
                     "idle_minutes": round(idle, 1) if idle else None, "cache_hit": rec["cache_hit"]})
        _write(path, done)
        print(f"cold sample {i}: {rec['status']} {rec['latency_ms']} ms", flush=True)
    return done


# ---- report ---------------------------------------------------------------------------------
def report() -> dict:
    import ragas

    from le_eval.evaluate import agreement
    from le_eval.report import write_report
    from le_eval.system import crowding_share, route_consistency
    from le_eval.testset import load_csv

    rows = load_jsonl(RESPONSES)
    large = {r["id"]: r for r in load_jsonl(RESULTS / "eval_large.jsonl")} if (RESULTS / "eval_large.jsonl").exists() else {}
    small = {r["id"]: r for r in load_jsonl(RESULTS / "eval_small.jsonl")} if (RESULTS / "eval_small.jsonl").exists() else {}
    for r in rows:
        r.update({k: v for k, v in large.get(r["id"], {}).items() if k not in ("id", "type")})

    cov = _read(SYSTEM / "coverage.json", {})
    consistency = []
    for r in rows:
        if isinstance(r.get("context_route"), dict) and r["context_route"].get("contexts") is not None:
            res = route_consistency(r["chunks"], r["context_route"]["contexts"])
            consistency.append({"id": r["id"], "type": r["type"], "status": res["status"],
                                "differing": len(res["differing"])})
    crowding = [{"id": r["id"], "duplicate_share": round(crowding_share(r["chunks"]), 2),
                 "sources": ", ".join(dict.fromkeys(c.get("source", "") for c in r["chunks"]))}
                for r in rows if r["type"] == "duplicate_paper"]
    cold = _read(SYSTEM / "cold_start.json", [])
    warm = [r["latency_ms"] for r in rows if not r.get("cache_hit") and isinstance(r.get("latency_ms"), (int, float))]
    cold_rows = list(cold)
    if cold:
        cold_rows.append({"sample": "median cold vs warm",
                          "latency_ms": statistics.median(x["latency_ms"] for x in cold),
                          "question": f"warm median {statistics.median(warm) if warm else None} ms (n={len(warm)})"})

    agree = []
    if small:
        agree.append(_judge_vs_judge(large, small))
    labels_path = pathlib.Path("data/human_labels.csv")
    if labels_path.exists():
        labels = load_csv(labels_path)
        for kind, res in agreement(labels, large).items():
            agree.append({"comparison": f"human vs main judge ({kind})", **res})

    system = {"probes": _read(SYSTEM / "probes.json", []), "coverage": cov.get("coverage", {}),
              "coverage_extra": cov.get("coverage_extra"), "stability": _read(SYSTEM / "stability.json", []),
              "consistency": consistency, "cold_start": cold_rows, "crowding": crowding,
              "contract": _read(SYSTEM / "contract.json", []), "multiturn": _read(SYSTEM / "multiturn.json", []),
              "agreement": agree}
    s = judge_settings()
    run_info = {"run_date": dt.date.today().isoformat(), "ragas_version": ragas.__version__,
                "judge_model": s.large_model, "second_judge_model": s.small_model, "embedding_model": s.embed_model,
                "seed": SEED, "endpoint_requests_used": client().requests_used,
                "consistency_identical_share": round(sum(c["status"] == "consistent" for c in consistency)
                                                     / len(consistency), 3) if consistency else None}
    write_report(rows, system, RESULTS, run_info)
    return {"rows": len(rows), "scored": len(large), "written": str(RESULTS / "summary.md")}


def _judge_vs_judge(large: dict, small: dict, threshold: float = 0.5) -> dict:
    """Agreement between the two Lehmus judges on the 30-question subset (pass/fail at the threshold)."""
    same, n, diffs = 0, 0, []
    for rid, s in small.items():
        l = large.get(rid, {})
        for m in ("context_relevance", "faithfulness", "answer_relevancy", "refusal"):
            a, b = l.get(m), s.get(m)
            if a is None or b is None or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
                continue
            if m != "refusal":
                diffs.append(abs(a - b))
                a, b = a >= threshold, b >= threshold
            n += 1
            same += a == b
    return {"comparison": "main judge vs second judge (all metrics, pass/fail at 0.5)",
            "agreement": round(same / n, 4) if n else None, "n": n,
            "mean_abs_score_diff": round(statistics.fmean(diffs), 3) if diffs else None}
