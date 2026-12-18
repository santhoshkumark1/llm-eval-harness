"""Load and validate JSONL eval datasets.

One line = one case:

    {"id": "t-001", "input": "...", "grader": {"type": "exact", "expected": "refund"}, "tags": ["billing"]}

Validation happens up front so a typo in line 412 fails before any API spend.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

GRADER_TYPES = {"exact", "regex", "rubric"}


class DatasetError(ValueError):
    """Raised when a dataset file is malformed."""


@dataclass(frozen=True)
class Case:
    id: str
    input: str
    grader: dict[str, Any]
    tags: tuple[str, ...] = field(default_factory=tuple)


def _validate_grader(spec: Any, where: str) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise DatasetError(f"{where}: 'grader' must be an object")
    gtype = spec.get("type")
    if gtype not in GRADER_TYPES:
        raise DatasetError(f"{where}: unknown grader type {gtype!r}; expected one of {sorted(GRADER_TYPES)}")
    if gtype == "exact" and not isinstance(spec.get("expected"), str):
        raise DatasetError(f"{where}: exact grader needs a string 'expected'")
    if gtype == "regex" and not isinstance(spec.get("pattern"), str):
        raise DatasetError(f"{where}: regex grader needs a string 'pattern'")
    if gtype == "rubric":
        criteria = spec.get("criteria")
        if not isinstance(criteria, list) or not criteria:
            raise DatasetError(f"{where}: rubric grader needs a non-empty 'criteria' list")
        for i, c in enumerate(criteria):
            if not isinstance(c, dict) or not isinstance(c.get("criterion"), str):
                raise DatasetError(f"{where}: rubric criteria[{i}] needs a string 'criterion'")
    return spec


def parse_case(obj: Any, where: str = "case") -> Case:
    if not isinstance(obj, dict):
        raise DatasetError(f"{where}: expected a JSON object")
    case_id = obj.get("id")
    text = obj.get("input")
    if not isinstance(case_id, str) or not case_id:
        raise DatasetError(f"{where}: 'id' must be a non-empty string")
    if not isinstance(text, str):
        raise DatasetError(f"{where}: 'input' must be a string")
    tags = obj.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise DatasetError(f"{where}: 'tags' must be a list of strings")
    return Case(id=case_id, input=text, grader=_validate_grader(obj.get("grader"), where), tags=tuple(tags))


def load_dataset(path: str | Path) -> list[Case]:
    path = Path(path)
    if not path.exists():
        raise DatasetError(f"dataset not found: {path}")
    cases: list[Case] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            where = f"{path.name}:{lineno}"
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DatasetError(f"{where}: invalid JSON ({exc.msg})") from exc
            case = parse_case(obj, where)
            if case.id in seen:
                raise DatasetError(f"{where}: duplicate case id {case.id!r}")
            seen.add(case.id)
            cases.append(case)
    if not cases:
        raise DatasetError(f"dataset is empty: {path}")
    return cases
