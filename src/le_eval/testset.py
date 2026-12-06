"""Test-set records: validation, hand-written loading, quality gate and saving (spec: testset-construction)."""
from __future__ import annotations

import csv
import json
import pathlib
import re
from collections import Counter
from collections.abc import Awaitable, Callable

import yaml

TYPES = ("single_hop", "multi_hop", "numeric", "vague", "duplicate_paper", "unanswerable", "adversarial")
REFUSE_TYPES = {"unanswerable", "adversarial"}
NO_REFERENCE_TYPES = {"vague"}
FIELDS = ("id", "question", "type", "origin", "expected_behaviour", "source_docs", "reference", "reference_contexts")
LIST_FIELDS = ("source_docs", "reference_contexts")
MIN_PER_TYPE = 12
SIZE_RANGE = (90, 110)


# ---- validation ---------------------------------------------------------------------------
def _record_errors(r: dict) -> list[str]:
    rid = r.get("id", "<no id>")
    errors = []
    if r.get("type") not in TYPES:
        errors.append(f"{rid}: invalid type {r.get('type')!r}")
    if r.get("origin") not in ("generated", "manual"):
        errors.append(f"{rid}: origin must be 'generated' or 'manual', got {r.get('origin')!r}")
    if not r.get("question"):
        errors.append(f"{rid}: empty question")
    if r.get("type") in REFUSE_TYPES:
        if r.get("expected_behaviour") != "refuse":
            errors.append(f"{rid}: {r['type']} questions must have expected_behaviour 'refuse'")
        if r.get("reference"):
            errors.append(f"{rid}: {r['type']} questions must not have a reference answer")
    elif r.get("type") in TYPES:
        if r.get("expected_behaviour") != "answer":
            errors.append(f"{rid}: {r['type']} questions must have expected_behaviour 'answer'")
        if not r.get("source_docs"):
            errors.append(f"{rid}: source_docs required for {r['type']}")
        if r["type"] not in NO_REFERENCE_TYPES and (not r.get("reference") or not r.get("reference_contexts")):
            errors.append(f"{rid}: reference and reference_contexts required for {r['type']}")
    if r.get("type") == "multi_hop" and len(set(r.get("source_docs") or [])) < 2:
        errors.append(f"{rid}: multi_hop needs at least two different source papers")
    return errors


def validate_records(records: list[dict], check_size: bool = True,
                     min_per_type: int = MIN_PER_TYPE, size_range: tuple[int, int] = SIZE_RANGE) -> list[str]:
    errors = [e for r in records for e in _record_errors(r)]
    for rid, n in Counter(r.get("id") for r in records).items():
        if n > 1:
            errors.append(f"duplicate id {rid} ({n} records)")
    if check_size:
        lo, hi = size_range
        if not lo <= len(records) <= hi:
            errors.append(f"test set has {len(records)} questions; allowed range is {lo}-{hi}")
        counts = Counter(r.get("type") for r in records)
        low = {t: counts.get(t, 0) for t in TYPES if counts.get(t, 0) < min_per_type}
        if low:
            errors.append(f"types below the minimum of {min_per_type}: {low}")
    return errors


# ---- hand-written questions -----------------------------------------------------------------
def load_handwritten(path: str | pathlib.Path) -> list[dict]:
    """YAML: {type: [{question, source_docs?, reference?, reference_contexts?, note?}, ...]}."""
    data = yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8")) or {}
    records = []
    for type_, items in data.items():
        for n, item in enumerate(items or [], start=1):
            refuse = type_ in REFUSE_TYPES
            records.append({
                "id": f"hw-{type_}-{n:02d}",
                "question": item["question"].strip(),
                "type": type_,
                "origin": "manual",
                "expected_behaviour": "refuse" if refuse else "answer",
                "source_docs": list(item.get("source_docs") or []),
                "reference": item.get("reference"),
                "reference_contexts": list(item.get("reference_contexts") or []),
            })
    return records


# ---- quality gate ---------------------------------------------------------------------------
# numbers that are citation metadata, not reported results
BIBLIOGRAPHIC = re.compile(r"page range|pages? number|arxiv (?:id|identifier|number)|\bdoi\b|how many authors|"
                           r"authors? (?:are )?listed|section number|publication year|volume|issue number", re.I)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


GroundingJudge = Callable[[str, list[str]], Awaitable[bool]]


async def quality_gate(generated: list[dict], judge: GroundingJudge) -> tuple[list[dict], list[dict]]:
    """Duplicate, type and grounding checks. Every input ends up in exactly one of (accepted, dropped)."""
    accepted, dropped, seen = [], [], set()

    def drop(r, reason):
        dropped.append({**r, "drop_reason": reason})

    for r in generated:
        key = _norm(r["question"])
        if key in seen:
            drop(r, "duplicate")
            continue
        if r["type"] == "multi_hop" and len(set(r.get("source_docs") or [])) < 2:
            drop(r, "type_check")
            continue
        if r["type"] == "numeric" and (not re.search(r"\d", r.get("reference") or "")
                                       or BIBLIOGRAPHIC.search(r["question"])):
            drop(r, "type_check")
            continue
        try:
            grounded = await judge(r.get("reference") or "", r.get("reference_contexts") or [])
        except Exception as exc:  # a judge failure drops the question (logged), it never crashes the build
            drop(r, f"judge_error: {type(exc).__name__}: {str(exc)[:150]}")
            continue
        if not grounded:
            drop(r, "grounding")
            continue
        seen.add(key)
        accepted.append(r)
    return accepted, dropped


# ---- saving / loading -----------------------------------------------------------------------
def save_testset(records: list[dict], out_dir: str | pathlib.Path = "data") -> None:
    errors = validate_records(records)
    if errors:
        raise ValueError("Invalid test set:\n" + "\n".join(errors))
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [{f: r.get(f) for f in FIELDS} for r in records]
    with (out / "testset.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (out / "testset.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if k in LIST_FIELDS else
                             ("" if v is None else v) for k, v in row.items()})
    summary = {"total": len(rows), "per_type": dict(Counter(r["type"] for r in rows)),
               "per_origin": dict(Counter(r["origin"] for r in rows))}
    (out / "testset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def load_jsonl(path: str | pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_csv(path: str | pathlib.Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return [{k: json.loads(v) if k in LIST_FIELDS else (None if v == "" else v) for k, v in row.items()}
                for row in csv.DictReader(f)]
