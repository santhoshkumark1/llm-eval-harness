"""Claude backends, tested against a fake client: no network, no API key."""

import json
from types import SimpleNamespace

import anthropic
import httpx2 as httpx
import pytest

from evalharness.models import MODEL_ID, ClaudeJudge, ClaudeModel, ConfigError, KeywordJudge, ModelError


def response(text="", stop_reason="end_turn", stop_details=None):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=stop_details,
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
    )


class FakeClient:
    def __init__(self, result):
        self.result, self.kwargs = result, None
        self.messages = self

    def create(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def test_claude_model_request_shape_and_text():
    client = FakeClient(response("  refund \n"))
    out = ClaudeModel(effort="low", client=client).complete("c1", "SYS", "ticket")
    assert out == "refund"
    kw = client.kwargs
    assert kw["model"] == MODEL_ID == "claude-opus-5-5"
    assert kw["system"] == "SYS"
    assert kw["messages"] == [{"role": "user", "content": "ticket"}]
    assert kw["output_config"] == {"effort": "low"}
    assert "thinking" not in kw and "temperature" not in kw  # rejected on this model


def test_empty_system_prompt_is_omitted():
    client = FakeClient(response("ok"))
    ClaudeModel(client=client).complete("c1", "  ", "ticket")
    assert "system" not in client.kwargs


def test_refusal_and_truncation_become_model_errors():
    refusal = response(stop_reason="refusal", stop_details=SimpleNamespace(category="cyber"))
    with pytest.raises(ModelError, match="refused.*cyber"):
        ClaudeModel(client=FakeClient(refusal)).complete("c", "", "x")
    with pytest.raises(ModelError, match="truncated"):
        ClaudeModel(client=FakeClient(response("partial", stop_reason="max_tokens"))).complete("c", "", "x")


REQ = httpx.Request("POST", "https://api.anthropic.com/v1/messages")


def status_error(cls, code):
    return cls("err", response=httpx.Response(code, request=REQ), body=None)


@pytest.mark.parametrize(
    "exc, err_type, message",
    [
        (anthropic.APIConnectionError(request=REQ), ModelError, "could not reach"),
        (status_error(anthropic.RateLimitError, 429), ModelError, "rate limited"),
        (status_error(anthropic.InternalServerError, 500), ModelError, "API error 500"),
        (status_error(anthropic.AuthenticationError, 401), ConfigError, "rejected the credentials"),
        (TypeError("Could not resolve authentication method."), ConfigError, "ant auth login"),
    ],
)
def test_api_errors_are_mapped(exc, err_type, message):
    with pytest.raises(err_type, match=message):
        ClaudeModel(client=FakeClient(exc)).complete("c", "", "x")


def test_unrelated_type_error_is_not_swallowed():
    with pytest.raises(TypeError, match="something else"):
        ClaudeModel(client=FakeClient(TypeError("something else"))).complete("c", "", "x")


CRITERIA = [{"criterion": "polite"}, {"criterion": "mentions 30 days"}]


def test_claude_judge_uses_json_schema_and_maps_verdicts():
    body = {"verdicts": [{"index": 0, "met": True, "reason": "says please"}]}  # index 1 missing
    client = FakeClient(response(json.dumps(body)))
    verdicts = ClaudeJudge(client=client).judge("Please...", "ticket", CRITERIA)
    assert [(v.criterion, v.met) for v in verdicts] == [("polite", True), ("mentions 30 days", False)]
    assert verdicts[1].reason == "judge gave no verdict"
    fmt = client.kwargs["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["required"] == ["verdicts"]
    assert "1. mentions 30 days" in client.kwargs["messages"][0]["content"]


def test_claude_judge_bad_json():
    with pytest.raises(ModelError, match="unparseable"):
        ClaudeJudge(client=FakeClient(response("not json"))).judge("x", "y", CRITERIA)


def test_keyword_judge_is_case_insensitive():
    v = KeywordJudge().judge("Within THIRTY DAYS", "", [{"criterion": "c", "keywords": ["thirty days"]}])
    assert v[0].met and "thirty days" in v[0].reason
