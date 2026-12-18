import pytest

from evalharness.dataset import DatasetError, load_dataset
from conftest import EXAMPLE

GOOD = {"id": "a", "input": "hi", "grader": {"type": "exact", "expected": "x"}}


def test_example_dataset_loads():
    cases = load_dataset(EXAMPLE / "dataset.jsonl")
    assert len(cases) == 13
    assert {c.grader["type"] for c in cases} == {"exact", "regex", "rubric"}


def test_blank_lines_are_skipped(write_jsonl):
    path = write_jsonl("d.jsonl", [GOOD, "", {**GOOD, "id": "b", "tags": ["t"]}])
    cases = load_dataset(path)
    assert [c.id for c in cases] == ["a", "b"]
    assert cases[1].tags == ("t",)


@pytest.mark.parametrize(
    "row, message",
    [
        ("{not json", "invalid JSON"),
        ({**GOOD, "id": ""}, "'id'"),
        ({**GOOD, "input": 3}, "'input'"),
        ({**GOOD, "grader": {"type": "fuzzy"}}, "unknown grader type"),
        ({**GOOD, "grader": {"type": "exact"}}, "expected"),
        ({**GOOD, "grader": {"type": "regex"}}, "pattern"),
        ({**GOOD, "grader": {"type": "rubric", "criteria": []}}, "criteria"),
        ({**GOOD, "grader": {"type": "rubric", "criteria": [{"keywords": ["x"]}]}}, "criterion"),
        ({**GOOD, "tags": "billing"}, "tags"),
    ],
)
def test_invalid_rows_report_file_and_line(write_jsonl, row, message):
    path = write_jsonl("bad.jsonl", [GOOD | {"id": "first"}, row])
    with pytest.raises(DatasetError) as exc:
        load_dataset(path)
    assert "bad.jsonl:2" in str(exc.value)
    assert message in str(exc.value)


def test_duplicate_ids_rejected(write_jsonl):
    with pytest.raises(DatasetError, match="duplicate"):
        load_dataset(write_jsonl("d.jsonl", [GOOD, GOOD]))


def test_missing_and_empty_files(tmp_path, write_jsonl):
    with pytest.raises(DatasetError, match="not found"):
        load_dataset(tmp_path / "nope.jsonl")
    with pytest.raises(DatasetError, match="empty"):
        load_dataset(write_jsonl("e.jsonl", [""]))
