"""Run a dataset through a model, grade every case, and save the run as JSON.

A saved run is the unit everything else works on: it holds every case's
output, grade and error, so it can be diffed against another run later.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .dataset import Case
from .graders import grade
from .models import ConfigError, Judge, Model, ModelError

RUN_FORMAT_VERSION = 1


@dataclass
class CaseResult:
    id: str
    tags: list[str]
    grader: str
    passed: bool
    score: float
    reason: str
    output: str | None
    error: str | None = None
    latency_ms: int = 0
    details: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class RunResult:
    name: str
    model: str
    judge: str
    dataset: str
    created_at: str
    cases: list[CaseResult]
    format_version: int = RUN_FORMAT_VERSION

    @property
    def total(self) -> int:
        return len(self.cases)

    @property
    def passed(self) -> int:
        return sum(c.passed for c in self.cases)

    @property
    def errors(self) -> int:
        return sum(c.error is not None for c in self.cases)

    @property
    def accuracy(self) -> float:
        return self.passed / self.total if self.total else 0.0

    def by_tag(self) -> dict[str, tuple[int, int]]:
        """tag -> (passed, total)."""
        out: dict[str, list[int]] = {}
        for c in self.cases:
            for t in c.tags or ["untagged"]:
                bucket = out.setdefault(t, [0, 0])
                bucket[0] += c.passed
                bucket[1] += 1
        return {t: (p, n) for t, (p, n) in sorted(out.items())}

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["summary"] = {
            "total": self.total,
            "passed": self.passed,
            "errors": self.errors,
            "accuracy": round(self.accuracy, 4),
        }
        return d

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return path


def load_run(path: str | Path) -> RunResult:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"run file not found: {path}") from None
    except json.JSONDecodeError as exc:
        raise ValueError(f"run file is not valid JSON: {path}") from exc
    if data.get("format_version") != RUN_FORMAT_VERSION:
        raise ValueError(f"{path}: unsupported run format {data.get('format_version')!r}")
    try:
        cases = [CaseResult(**c) for c in data["cases"]]
        fields = {k: data[k] for k in ("name", "model", "judge", "dataset", "created_at")}
    except (KeyError, TypeError) as exc:
        raise ValueError(f"{path}: malformed run file ({exc})") from exc
    return RunResult(cases=cases, **fields)


def _run_case(case: Case, model: Model, judge: Judge, system: str) -> CaseResult:
    gtype = case.grader["type"]
    start = time.perf_counter()
    try:
        output = model.complete(case.id, system, case.input)
    except ConfigError:
        raise
    except ModelError as exc:
        return CaseResult(case.id, list(case.tags), gtype, False, 0.0, "model error", None, error=str(exc))
    latency = int((time.perf_counter() - start) * 1000)
    try:
        g = grade(case, output, judge)
    except ConfigError:
        raise
    except ModelError as exc:
        return CaseResult(case.id, list(case.tags), gtype, False, 0.0, "judge error", output, str(exc), latency)
    return CaseResult(case.id, list(case.tags), gtype, g.passed, g.score, g.reason, output, None, latency, g.details)


def run_eval(
    cases: list[Case],
    model: Model,
    judge: Judge,
    *,
    system: str = "",
    name: str = "run",
    dataset: str = "",
    workers: int = 4,
) -> RunResult:
    """Evaluate every case.

    One case failing (API error, refusal) is recorded and never aborts the run;
    a ConfigError (e.g. missing credentials) does, since no case could succeed.
    """
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(lambda c: _run_case(c, model, judge, system), cases))
    return RunResult(
        name=name,
        model=model.name,
        judge=judge.name,
        dataset=dataset,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        cases=results,
    )
