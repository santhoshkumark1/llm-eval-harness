import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evalharness.dataset import Case  # noqa: E402
from evalharness.runner import CaseResult, RunResult  # noqa: E402

EXAMPLE = ROOT / "examples" / "support_triage"


@pytest.fixture
def write_jsonl(tmp_path):
    def _write(name, rows):
        path = tmp_path / name
        path.write_text("\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + "\n")
        return path

    return _write


def make_case(cid="c1", grader=None, tags=(), text="input"):
    return Case(id=cid, input=text, grader=grader or {"type": "exact", "expected": "yes"}, tags=tuple(tags))


def make_run(name, results, model="m"):
    """results: list of (id, passed) or (id, passed, tags)."""
    cases = []
    for r in results:
        cid, passed, *rest = r
        tags = rest[0] if rest else []
        cases.append(CaseResult(cid, list(tags), "exact", passed, float(passed), "ok" if passed else "bad", "out"))
    return RunResult(name=name, model=model, judge="j", dataset="d", created_at="t", cases=cases)
