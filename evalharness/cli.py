"""Command line entry point.

    python -m evalharness run --dataset D --prompt P --model fixture --fixtures F --out runs/head.json
    python -m evalharness compare runs/base.json runs/head.json --max-drop 0.02 --critical-tag safety

Exit codes: 0 ok, 1 gate failed, 2 bad input or configuration.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .compare import compare_runs, gate, render_markdown, render_text
from .dataset import DatasetError, load_dataset
from .models import ClaudeJudge, ClaudeModel, FixtureModel, KeywordJudge, ModelError
from .runner import RunResult, load_run, run_eval


def _print_summary(run: RunResult) -> None:
    print(f"run {run.name}: model={run.model} judge={run.judge}")
    print(f"{'case':<10} {'grader':<7} {'result':<6} reason")
    for c in run.cases:
        mark = "PASS" if c.passed else ("ERROR" if c.error else "FAIL")
        print(f"{c.id:<10} {c.grader:<7} {mark:<6} {c.error or c.reason}")
    print("-" * 60)
    for tag, (p, n) in run.by_tag().items():
        print(f"  {tag:<14} {p}/{n}")
    print(f"accuracy: {run.passed}/{run.total} = {run.accuracy:.1%}  (errors: {run.errors})")


def cmd_run(args: argparse.Namespace) -> int:
    cases = load_dataset(args.dataset)
    system = Path(args.prompt).read_text(encoding="utf-8") if args.prompt else ""
    if args.model == "fixture":
        if not args.fixtures:
            raise ModelError("--model fixture requires --fixtures PATH")
        model = FixtureModel(args.fixtures)
    else:
        model = ClaudeModel(effort=args.effort)
    judge_kind = args.judge if args.judge != "auto" else ("claude" if args.model == "claude" else "keyword")
    judge = ClaudeJudge() if judge_kind == "claude" else KeywordJudge()

    name = args.name or Path(args.out).stem
    run = run_eval(cases, model, judge, system=system, name=name, dataset=str(args.dataset), workers=args.workers)
    run.save(args.out)
    _print_summary(run)
    print(f"saved {args.out}")
    if args.min_accuracy is not None and run.accuracy < args.min_accuracy:
        print(f"FAIL: accuracy {run.accuracy:.1%} below --min-accuracy {args.min_accuracy:.1%}")
        return 1
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    cmp = compare_runs(load_run(args.base), load_run(args.head))
    reasons = gate(cmp, max_drop=args.max_drop, critical_tags=tuple(args.critical_tag))
    print(render_text(cmp, reasons))
    if args.summary_md:
        with open(args.summary_md, "a", encoding="utf-8") as fh:
            fh.write(render_markdown(cmp, reasons))
    return 1 if reasons else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="evalharness", description="Evaluate LLM features and gate regressions.")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="run a dataset and save per-case results")
    r.add_argument("--dataset", required=True, help="JSONL dataset")
    r.add_argument("--prompt", help="system prompt file for the feature under test")
    r.add_argument("--model", choices=["fixture", "claude"], default="fixture")
    r.add_argument("--fixtures", help="JSONL of recorded outputs (for --model fixture)")
    r.add_argument("--judge", choices=["auto", "keyword", "claude"], default="auto")
    r.add_argument("--effort", default="low", help="Claude effort for the feature under test")
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--name", help="run name (defaults to output file stem)")
    r.add_argument("--out", required=True, help="where to write the run JSON")
    r.add_argument("--min-accuracy", type=float, help="exit 1 if accuracy is below this (0-1)")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="diff two runs and apply the regression gate")
    c.add_argument("base")
    c.add_argument("head")
    c.add_argument("--max-drop", type=float, default=0.0, help="allowed accuracy drop, as a fraction (0.02 = 2 pts)")
    c.add_argument("--critical-tag", action="append", default=[], help="any regression in this tag fails the gate")
    c.add_argument("--summary-md", help="append a markdown report here (e.g. $GITHUB_STEP_SUMMARY)")
    c.set_defaults(func=cmd_compare)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (DatasetError, ModelError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
