"""`python -m le_eval run-all`: the whole evaluation in one command.

Stages run in order. A stage whose result file already exists is skipped, so a rerun resumes where the last
one stopped and never re-spends endpoint requests or overwrites finished results (use --force to redo)."""
from __future__ import annotations

import pathlib
from dataclasses import dataclass
from typing import Callable

from le_eval import run

RESULTS = pathlib.Path("results")
SYSTEM = RESULTS / "system"


@dataclass
class Step:
    name: str
    output: pathlib.Path
    run: Callable[[], object]
    optional: bool = False   # only with cold_start=True
    always: bool = False     # cheap and offline: rerun every time


def default_steps() -> list[Step]:
    from le_eval.generate import build_testset
    return [
        Step("build-testset", run.TESTSET, build_testset),
        Step("collect", run.RESPONSES, run.collect),
        Step("evaluate", RESULTS / "eval_large.jsonl", run.evaluate),
        Step("evaluate-small", RESULTS / "eval_small.jsonl", lambda: run.evaluate(judge="small")),
        Step("probes", SYSTEM / "probes.json", run.probes),
        Step("coverage", SYSTEM / "coverage.json", run.coverage),
        Step("stability", SYSTEM / "stability.json", run.stability),
        Step("contract", SYSTEM / "contract.json", run.contract),
        Step("cold-start", SYSTEM / "cold_start.json", run.cold_start, optional=True),
        Step("report", RESULTS / "summary.md", run.report, always=True),
    ]


def run_all(steps: list[Step] | None = None, force: bool = False, cold_start: bool = False, log=print) -> None:
    steps = default_steps() if steps is None else steps
    for step in steps:
        if step.optional and not cold_start:
            log(f"[skip] {step.name} (add --cold-start, takes about 1 hour)")
        elif step.output.exists() and not force and not step.always:
            log(f"[skip] {step.name} (already done)")
        else:
            log(f"[run ] {step.name}")
            step.run()
    log("Done. See results/summary.md")
