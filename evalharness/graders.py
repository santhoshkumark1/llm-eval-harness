"""Graders: turn (case, output) into a GradeResult.

Graders are pure functions of their inputs (the rubric grader delegates the
judgement call to a Judge backend), so the same recorded outputs can be
re-graded at any time without re-running the model.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .dataset import Case
from .models import Judge


@dataclass
class GradeResult:
    passed: bool
    score: float  # 0.0 - 1.0
    reason: str
    details: list[dict[str, Any]] = field(default_factory=list)


def normalize(text: str) -> str:
    """Lowercase, trim, collapse whitespace, strip surrounding quotes and a trailing period."""
    text = " ".join(text.strip().lower().split())
    text = text.strip("\"'`")
    return text.rstrip(".").strip()


def grade_exact(output: str, spec: dict[str, Any]) -> GradeResult:
    expected = spec["expected"]
    if spec.get("normalize", True):
        ok = normalize(output) == normalize(expected)
    else:
        ok = output == expected
    reason = "match" if ok else f"expected {expected!r}, got {output[:80]!r}"
    return GradeResult(ok, 1.0 if ok else 0.0, reason)


def grade_regex(output: str, spec: dict[str, Any]) -> GradeResult:
    flags = re.IGNORECASE if spec.get("ignore_case", False) else 0
    try:
        match = re.search(spec["pattern"], output, flags)
    except re.error as exc:
        return GradeResult(False, 0.0, f"invalid regex: {exc}")
    ok = bool(match) != bool(spec.get("negate", False))
    if spec.get("negate"):
        reason = "pattern absent" if ok else f"forbidden pattern matched {match.group(0)!r}"
    else:
        reason = f"matched {match.group(0)!r}" if ok else f"no match for /{spec['pattern']}/"
    return GradeResult(ok, 1.0 if ok else 0.0, reason)


def grade_rubric(output: str, case: Case, judge: Judge) -> GradeResult:
    criteria = case.grader["criteria"]
    threshold = float(case.grader.get("pass_threshold", 1.0))
    verdicts = judge.judge(output, case.input, criteria)
    met = sum(v.met for v in verdicts)
    score = met / len(criteria)
    details = [{"criterion": v.criterion, "met": v.met, "reason": v.reason} for v in verdicts]
    failed = [v.criterion for v in verdicts if not v.met]
    reason = f"{met}/{len(criteria)} criteria met" + (f"; missed: {failed[0]}" if failed else "")
    return GradeResult(score >= threshold, round(score, 4), reason, details)


def grade(case: Case, output: str, judge: Judge) -> GradeResult:
    gtype = case.grader["type"]
    if gtype == "exact":
        return grade_exact(output, case.grader)
    if gtype == "regex":
        return grade_regex(output, case.grader)
    if gtype == "rubric":
        return grade_rubric(output, case, judge)
    raise ValueError(f"unknown grader type {gtype!r}")
