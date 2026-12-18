import json

import pytest

from evalharness.models import FixtureModel, KeywordJudge, ModelError
from evalharness.runner import load_run, run_eval
from conftest import make_case


class DictModel:
    name = "dict"

    def __init__(self, outputs, fail=()):
        self.outputs, self.fail, self.calls = outputs, set(fail), []

    def complete(self, case_id, system, user):
        self.calls.append((case_id, system))
        if case_id in self.fail:
            raise ModelError("boom")
        return self.outputs[case_id]


class BrokenJudge:
    name = "broken"

    def judge(self, output, case_input, criteria):
        raise ModelError("judge down")


def test_run_grades_every_case_and_passes_system_prompt():
    cases = [make_case("a"), make_case("b")]
    model = DictModel({"a": "yes", "b": "no"})
    run = run_eval(cases, model, KeywordJudge(), system="SYS", name="r1", workers=2)
    assert [c.id for c in run.cases] == ["a", "b"]  # order preserved under concurrency
    assert run.passed == 1 and run.accuracy == 0.5
    assert all(sys == "SYS" for _, sys in model.calls)


def test_model_error_is_recorded_not_raised():
    run = run_eval([make_case("a"), make_case("b")], DictModel({"b": "yes"}, fail={"a"}), KeywordJudge())
    a = run.cases[0]
    assert not a.passed and a.error == "boom" and a.output is None
    assert run.errors == 1 and run.passed == 1


def test_judge_error_keeps_output():
    case = make_case("a", grader={"type": "rubric", "criteria": [{"criterion": "x"}]})
    r = run_eval([case], DictModel({"a": "text"}), BrokenJudge()).cases[0]
    assert r.error == "judge down" and r.output == "text" and not r.passed


def test_by_tag_counts():
    cases = [make_case("a", tags=["x"]), make_case("b", tags=["x", "y"]), make_case("c")]
    run = run_eval(cases, DictModel({"a": "yes", "b": "no", "c": "yes"}), KeywordJudge())
    assert run.by_tag() == {"untagged": (1, 1), "x": (1, 2), "y": (0, 1)}


def test_save_and_load_roundtrip(tmp_path):
    run = run_eval([make_case("a")], DictModel({"a": "yes"}), KeywordJudge(), name="rt")
    path = run.save(tmp_path / "sub" / "run.json")
    data = json.loads(path.read_text())
    assert data["summary"] == {"total": 1, "passed": 1, "errors": 0, "accuracy": 1.0}
    loaded = load_run(path)
    assert loaded.name == "rt" and loaded.cases == run.cases


def test_load_run_failures(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        load_run(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{oops")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_run(bad)
    bad.write_text(json.dumps({"format_version": 99}))
    with pytest.raises(ValueError, match="unsupported run format"):
        load_run(bad)
    bad.write_text(json.dumps({"format_version": 1, "cases": [{"id": "a"}]}))
    with pytest.raises(ValueError, match="malformed"):
        load_run(bad)


def test_fixture_model(write_jsonl):
    m = FixtureModel(write_jsonl("f.jsonl", [{"id": "a", "output": "hi"}]))
    assert m.complete("a", "", "") == "hi"
    with pytest.raises(ModelError, match="no fixture output"):
        m.complete("zzz", "", "")


def test_fixture_model_bad_files(tmp_path, write_jsonl):
    with pytest.raises(ModelError, match="not found"):
        FixtureModel(tmp_path / "nope.jsonl")
    with pytest.raises(ModelError, match="bad fixture row"):
        FixtureModel(write_jsonl("f.jsonl", [{"id": "a"}]))
