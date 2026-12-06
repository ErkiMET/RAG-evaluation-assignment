"""Report tables, diagnosis, examples, figures and run metadata (spec: evaluation-reporting)."""
from __future__ import annotations

import csv
import json
import math
import os
import pathlib
import re
import statistics

TRIAD = ["context_relevance", "faithfulness", "answer_relevancy"]
ANSWER_TYPES = ["single_hop", "multi_hop", "numeric", "vague", "duplicate_paper"]
REFUSE_TYPES = ["unanswerable", "adversarial"]
LABELS = ["indexing", "retrieval", "generation_hallucination", "generation_off_topic", "ok", "undetermined"]
LOW = 0.5
SECRET_VARS = ("ENDPOINT_API_KEY", "LEHMUS_API_KEY", "ENDPOINT_BASE_URL", "LEHMUS_BASE_URL")


def _num(v) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    return None if math.isnan(v) else float(v)


# ---- tables ---------------------------------------------------------------------------------
def aggregate(results: list[dict], metrics: list[str]) -> dict:
    """{type: {metric: {mean, median, n, missing}}}; NaN values are excluded and counted as missing."""
    table: dict = {}
    for type_ in sorted({r["type"] for r in results}):
        rows = [r for r in results if r["type"] == type_]
        table[type_] = {}
        for metric in metrics:
            present = [r for r in rows if metric in r]
            values = [v for v in (_num(r[metric]) for r in present) if v is not None]
            table[type_][metric] = {
                "mean": round(statistics.fmean(values), 4) if values else None,
                "median": round(statistics.median(values), 4) if values else None,
                "n": len(values),
                "missing": len(present) - len(values),
            }
    return table


def refusal_rates(results: list[dict]) -> dict:
    out = {}
    for type_ in sorted({r["type"] for r in results if r["type"] in REFUSE_TYPES}):
        rows = [r for r in results if r["type"] == type_]
        judged = [r["refusal"] for r in rows if r.get("refusal") in ("pass", "fail")]
        out[type_] = {"pass_rate": round(judged.count("pass") / len(judged), 4) if judged else None,
                      "n": len(judged), "missing": len(rows) - len(judged)}
    return out


# ---- diagnosis ------------------------------------------------------------------------------
def _paper_number(filename: str) -> int | None:
    m = re.match(r"(\d{3}) - ", filename or "")
    return int(m.group(1)) if m else None


def diagnose(row: dict, coverage: dict | None = None, low: float = LOW) -> str:
    """First matching label: indexing > retrieval > generation_hallucination > generation_off_topic > ok."""
    coverage = coverage or {}
    for doc in row.get("source_docs") or []:
        status = coverage.get(_paper_number(doc))
        if status == "not_found":
            return "indexing"
    for metric, label in (("context_relevance", "retrieval"), ("faithfulness", "generation_hallucination"),
                          ("answer_relevancy", "generation_off_topic")):
        value = _num(row.get(metric))
        if value is None:
            return "undetermined"
        if value < low:
            return label
    return "ok"


def diagnosis_counts(rows: list[dict]) -> dict:
    out = {}
    for type_ in [t for t in ANSWER_TYPES if any(r["type"] == t for r in rows)]:
        group = [r.get("diagnosis") for r in rows if r["type"] == type_]
        out[type_] = {label: group.count(label) for label in LABELS}
    return out


# ---- examples -------------------------------------------------------------------------------
def _example(row: dict, selected_for: str, metric: str | None = None) -> dict:
    return {
        "selected_for": selected_for, "id": row["id"], "type": row["type"], "question": row["question"],
        "top_chunks": [{"source": c.get("source"), "page": c.get("page"), "text": (c.get("text") or "")[:300]}
                       for c in (row.get("chunks") or [])[:3]],
        "answer": row.get("response"),
        "score": row.get(metric) if metric else None,
        "judge_reason": row.get(f"{metric}_reason") if metric else None,
        "diagnosis": row.get("diagnosis"),
    }


def select_examples(rows: list[dict], worst_k: int = 3, per_label: int = 2) -> list[dict]:
    examples = []
    for metric in TRIAD:
        scored = [r for r in rows if _num(r.get(metric)) is not None]
        for row in sorted(scored, key=lambda r: (r[metric], r["id"]))[:worst_k]:
            examples.append(_example(row, f"worst {metric}", metric))
    failed_refusals = [r for r in rows if r.get("refusal") == "fail"]
    for row in sorted(failed_refusals, key=lambda r: r["id"])[:worst_k]:
        examples.append(_example(row, "failed refusal", "refusal"))
    for label in LABELS:
        if label == "ok":
            continue
        for row in sorted([r for r in rows if r.get("diagnosis") == label], key=lambda r: r["id"])[:per_label]:
            examples.append(_example(row, f"diagnosis {label}"))
    return examples


# ---- output ---------------------------------------------------------------------------------
def _latency(values: list[float]) -> dict:
    from le_eval.system import latency_stats

    return latency_stats([{"latency_ms": v, "cache_hit": False} for v in values])


def _write_csv(path: pathlib.Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or ["empty"])
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def _md_table(rows: list[dict]) -> str:
    if not rows:
        return "_none_\n"
    keys = []
    for row in rows:  # union of keys: later rows may have extra columns (e.g. refusal rates)
        keys += [k for k in row if k not in keys]
    fmt = lambda v: "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(fmt(r.get(k)) for k in keys) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def _redact(obj):
    secrets = [os.environ[v] for v in SECRET_VARS if os.environ.get(v)]
    text = json.dumps(obj, ensure_ascii=False, indent=2, default=str)
    for s in secrets:
        text = text.replace(s, "[redacted]")
    return text


def write_report(rows: list[dict], system: dict, out_dir="results", run_info: dict | None = None) -> None:
    out = pathlib.Path(out_dir)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    coverage = {int(k): v.get("status") for k, v in (system.get("coverage") or {}).items()}
    for row in rows:
        if row["type"] in ANSWER_TYPES:
            row["diagnosis"] = diagnose(row, coverage)
    has_scores = any(_num(r.get(m)) is not None for r in rows for m in TRIAD) or any(r.get("refusal") for r in rows)

    from le_eval.retrieval import gold_rank, is_abstention, retrieval_metrics

    for row in rows:
        if row["type"] in ANSWER_TYPES:
            row["abstained"] = is_abstention(row.get("response"))
            row["gold_rank"] = gold_rank(row)

    per_question = [{k: v for k, v in r.items() if k not in ("chunks", "retrieved_contexts", "reference_contexts")}
                    for r in rows]
    _write_csv(out / "per_question.csv", per_question)

    scores = aggregate(rows, TRIAD)
    refusals = refusal_rates(rows)
    score_rows = []
    for type_ in ANSWER_TYPES + REFUSE_TYPES:
        if type_ not in scores:
            continue
        row = {"type": type_}
        for m in TRIAD:
            cell = scores[type_][m]
            row.update({f"{m}_mean": cell["mean"], f"{m}_median": cell["median"], f"{m}_n": cell["n"],
                        f"{m}_missing": cell["missing"]})
        if type_ in refusals:
            row.update({"refusal_pass_rate": refusals[type_]["pass_rate"], "refusal_n": refusals[type_]["n"]})
        score_rows.append(row)
    _write_csv(out / "scores_per_type.csv", score_rows)

    retrieval = [{"type": t, **m} for t, m in retrieval_metrics(rows).items()]
    _write_csv(out / "retrieval.csv", retrieval)

    diag = diagnosis_counts(rows)
    diag_rows = [{"type": t, **c} for t, c in diag.items()]
    _write_csv(out / "diagnosis_counts.csv", diag_rows)

    chat_lat = [r["latency_ms"] for r in rows if not r.get("cache_hit") and isinstance(r.get("latency_ms"), (int, float))]
    ctx_lat = [r["context_route"]["latency_ms"] for r in rows if isinstance(r.get("context_route"), dict)
               and not r["context_route"].get("cache_hit") and isinstance(r["context_route"].get("latency_ms"), (int, float))]
    lat_rows = [{"route": "/v1/chat/completions", "type": "all", **_latency(chat_lat)},
                {"route": "/v1/context", "type": "all", **_latency(ctx_lat)}]
    for type_ in ANSWER_TYPES + REFUSE_TYPES:
        values = [r["latency_ms"] for r in rows if r["type"] == type_ and not r.get("cache_hit")
                  and isinstance(r.get("latency_ms"), (int, float))]
        if values:
            lat_rows.append({"route": "/v1/chat/completions", "type": type_, **_latency(values)})
    _write_csv(out / "latency.csv", lat_rows)

    cov_rows = [{"paper": k, **v} for k, v in sorted((system.get("coverage") or {}).items(), key=lambda kv: int(kv[0]))]
    _write_csv(out / "coverage.csv", cov_rows)
    from le_eval.system import cost_proxies, risky_papers_table
    risky = risky_papers_table({int(k): v for k, v in (system.get("coverage") or {}).items()}, system.get("coverage_extra"))
    _write_csv(out / "risky_papers.csv", risky)
    _write_csv(out / "probes.csv", system.get("probes") or [])
    for name in ("stability", "consistency", "cold_start", "crowding", "contract", "multiturn"):
        _write_csv(out / f"{name}.csv", system.get(name) or [])
    cost = [{"type": t, **v} for t, v in cost_proxies(rows).items()]
    _write_csv(out / "cost.csv", cost)
    if system.get("agreement"):
        _write_csv(out / "judge_agreement.csv", system["agreement"])

    examples = select_examples(rows) if has_scores else []
    (out / "examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")

    _figures(rows, score_rows, diag, chat_lat, ctx_lat, out / "figures", has_scores)

    # summary.md: every table above, from the same data
    md = ["# Evaluation summary (generated by `python -m le_eval report`)\n"]
    md.append("## Ragas scores per question type (RAG triad + refusal)\n")
    md.append(_md_table(score_rows) if has_scores else "_Ragas scores not yet available._\n")
    md.append("\n## Judge-free retrieval and abstention (gold source paper among the 5 retrieved chunks)\n")
    md.append(_md_table(retrieval))
    md.append("\n## Diagnosis per question type (rule: indexing > retrieval > hallucination > off-topic; low < 0.5)\n")
    md.append(_md_table(diag_rows) if has_scores else "_Diagnosis not yet available (needs Ragas scores)._\n")
    found = sum(1 for v in (system.get("coverage") or {}).values() if v.get("status") == "found")
    total = len(system.get("coverage") or {})
    md.append(f"\n## Coverage\n\n{found}/{total} papers retrieved by their own title/abstract query.\n\n")
    not_found = [r for r in cov_rows if r.get("status") != "found"]
    md.append("Not retrieved:\n\n" + _md_table(not_found))
    md.append("\n## Risky papers\n\n" + _md_table(risky))
    md.append("\n## Latency (ms, live requests only)\n\n" + _md_table(lat_rows))
    md.append("\n## Cost proxies per type\n\n" + _md_table(cost))
    md.append("\n## System probes\n\n" + _md_table([{k: p.get(k) for k in ("id", "category", "expect", "status",
                                                                          "result", "severity")} for p in system.get("probes") or []]))
    for name, title in (("contract", "OpenAI contract"), ("cold_start", "Cold start"), ("stability", "Stability"),
                        ("consistency", "Chat vs context consistency"), ("crowding", "Duplicate crowding"),
                        ("multiturn", "Multi-turn follow-ups vs standalone control (gold paper retrieved)")):
        md.append(f"\n## {title}\n\n" + _md_table(system.get(name) or []))
    if system.get("agreement"):
        md.append("\n## Judge agreement\n\n" + _md_table(system["agreement"]))
    (out / "summary.md").write_text("\n".join(md), encoding="utf-8")

    info = dict(run_info or {})
    info["testset_per_type"] = {t: sum(1 for r in rows if r["type"] == t) for t in ANSWER_TYPES + REFUSE_TYPES}
    (out / "run_info.json").write_text(_redact(info), encoding="utf-8")


def _figures(rows, score_rows, diag, chat_lat, ctx_lat, fig_dir: pathlib.Path, has_scores: bool) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#4C72B0", "#55A868", "#C44E52"]
    # 1) triad means per answer type
    fig, ax = plt.subplots(figsize=(8, 4))
    types = [r["type"] for r in score_rows if r["type"] in ANSWER_TYPES]
    width = 0.25
    for i, m in enumerate(TRIAD):
        vals = [next(r for r in score_rows if r["type"] == t).get(f"{m}_mean") or 0 for t in types]
        ax.bar([x + (i - 1) * width for x in range(len(types))], vals, width, label=m, color=colors[i])
    ns = {t: next(r for r in score_rows if r["type"] == t).get("faithfulness_n", 0) for t in types}
    ax.set_xticks(range(len(types)), [f"{t}\n(n={ns[t]})" for t in types], fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("mean score (0-1)")
    ax.set_title("RAG triad per question type" + ("" if has_scores else " (no scores yet)"))
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "scores_per_type.png", dpi=150)
    plt.close(fig)
    # 2) latency per route
    fig, ax = plt.subplots(figsize=(6, 4))
    data = [v for v in (chat_lat, ctx_lat)]
    ax.boxplot([d or [0] for d in data], tick_labels=[f"chat (n={len(chat_lat)})", f"context (n={len(ctx_lat)})"])
    ax.set_ylabel("latency (ms)")
    ax.set_title("Latency per route (live requests)")
    fig.tight_layout()
    fig.savefig(fig_dir / "latency_per_route.png", dpi=150)
    plt.close(fig)
    # 3) diagnosis per type
    fig, ax = plt.subplots(figsize=(8, 4))
    bottom = [0] * len(diag)
    palette = ["#8172B2", "#C44E52", "#DD8452", "#CCB974", "#55A868", "#BBBBBB"]
    for label, color in zip(LABELS, palette):
        vals = [diag[t][label] for t in diag]
        ax.bar(list(diag), vals, bottom=bottom, label=label, color=color)
        bottom = [b + v for b, v in zip(bottom, vals)]
    ax.set_ylabel("questions")
    ax.set_title(f"Likely failing stage per question type (n={sum(bottom)})")
    ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))  # outside: bars reach the top
    ax.tick_params(axis="x", labelsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "diagnosis_per_type.png", dpi=150)
    plt.close(fig)
