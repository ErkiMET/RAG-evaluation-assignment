"""CLI: python -m le_eval <command> [options]. See README.md for the order of stages."""
from __future__ import annotations

import argparse
import asyncio
import json
import warnings


def main(argv=None):
    parser = argparse.ArgumentParser(prog="le_eval", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-testset", help="LIVE judge (VPN): generate + gate + merge -> data/testset.*")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--papers", type=int, default=35)
    p.add_argument("--size", type=int, default=90, help="questions to generate before filtering")

    p = sub.add_parser("collect", help="LIVE endpoint: chat for all questions, /v1/context for 30 (~130 requests)")
    p.add_argument("--limit", type=int, help="only the first N questions (smoke test)")
    p.add_argument("--dry-run", action="store_true", help="show cached/live request counts, send nothing")

    p = sub.add_parser("evaluate", help="LIVE judge (VPN): Ragas triad + refusal -> results/eval_<judge>.jsonl")
    p.add_argument("--judge", choices=["large", "small"], default="large",
                   help="small = second judge on its 30-question subset")
    p.add_argument("--limit", type=int)

    sub.add_parser("label-sheet", help="write data/human_labels.csv (20 faithfulness + 10 refusal) to fill in")

    p = sub.add_parser("system", help="LIVE endpoint: black-box system tests, one stage at a time")
    p.add_argument("stage", choices=["probes", "contract", "stability", "coverage", "multiturn", "cold-start"])
    p.add_argument("--dry-run", action="store_true", help="coverage/multiturn only: show request counts")

    sub.add_parser("report", help="offline: tables, figures and summary.md in results/")

    p = sub.add_parser("run-all", help="run the whole evaluation; finished stages are skipped")
    p.add_argument("--force", action="store_true", help="redo stages that already have results")
    p.add_argument("--cold-start", action="store_true", help="also run the cold-start test (~1 hour)")

    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    if args.command == "run-all":
        from le_eval.pipeline import run_all
        run_all(force=args.force, cold_start=args.cold_start)
        return

    if args.command == "build-testset":
        from le_eval.generate import build_testset
        result = build_testset(seed=args.seed, n_papers=args.papers, testset_size=args.size)
        print(json.dumps(result, indent=2))
        return
    from le_eval import run
    if args.command == "collect":
        result = run.collect(limit=args.limit, dry_run=args.dry_run)
    elif args.command == "evaluate":
        result = run.evaluate(judge=args.judge, limit=args.limit)
    elif args.command == "label-sheet":
        result = run.label_sheet()
    elif args.command == "system":
        result = {"probes": run.probes, "contract": run.contract, "stability": run.stability,
                  "cold-start": run.cold_start,
                  "multiturn": lambda: run.multiturn(dry_run=args.dry_run)}.get(
            args.stage, lambda: run.coverage(dry_run=args.dry_run))()
    else:
        result = run.report()
    print(json.dumps(result, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
