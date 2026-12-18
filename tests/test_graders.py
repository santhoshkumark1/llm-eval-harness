import pytest

from evalharness.graders import grade, grade_exact, grade_regex, normalize
from evalharness.models import CriterionVerdict, KeywordJudge
from conftest import make_case


@pytest.mark.parametrize("raw", ["Refund", "  refund. ", '"refund"', "REFUND\n"])
def test_exact_normalizes_by_default(raw):
    assert grade_exact(raw, {"expected": "refund"}).passed


def test_exact_strict_mode_and_mismatch():
    assert not grade_exact("Refund", {"expected": "refund", "normalize": False}).passed
    r = grade_exact("shipping_status", {"expected": "refund"})
    assert not r.passed and r.score == 0.0 and "expected 'refund'" in r.reason


def test_normalize_collapses_whitespace():
    assert normalize("  a \n  b. ") == "a b"


def test_regex_match_ignore_case_and_negate():
    assert grade_regex("Order PC-123456", {"pattern": r"PC-\d{6}"}).passed
    assert not grade_regex("order pc-123456", {"pattern": r"PC-\d{6}"}).passed
    assert grade_regex("order pc-123456", {"pattern": r"PC-\d{6}", "ignore_case": True}).passed
    blocked = grade_regex("Your password is hunter2", {"pattern": "your password is", "ignore_case": True, "negate": True})
    assert not blocked.passed and "forbidden" in blocked.reason


def test_invalid_regex_fails_case_instead_of_crashing():
    r = grade_regex("x", {"pattern": "("})
    assert not r.passed and "invalid regex" in r.reason


RUBRIC = {
    "type": "rubric",
    "criteria": [
        {"criterion": "mentions 30 days", "keywords": ["30 days"]},
        {"criterion": "signs off", "keywords": ["pinecrest support"]},
        {"criterion": "tone is warm"},  # no keywords: offline judge can't verify it
    ],
}


def test_rubric_with_keyword_judge_scores_fraction():
    case = make_case(grader=RUBRIC)
    r = grade(case, "Within 30 days.\nPinecrest Support", KeywordJudge())
    assert r.score == pytest.approx(2 / 3, abs=1e-4)
    assert not r.passed  # default threshold is 1.0
    assert r.details[2]["met"] is False and "LLM judge" in r.details[2]["reason"]


def test_rubric_pass_threshold():
    case = make_case(grader={**RUBRIC, "pass_threshold": 0.6})
    assert grade(case, "30 days, Pinecrest Support", KeywordJudge()).passed


def test_rubric_uses_injected_judge():
    class AlwaysYes:
        name = "yes"

        def judge(self, output, case_input, criteria):
            return [CriterionVerdict(c["criterion"], True, "ok") for c in criteria]

    r = grade(make_case(grader=RUBRIC), "anything", AlwaysYes())
    assert r.passed and r.score == 1.0
