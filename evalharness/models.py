"""Backends that produce outputs (the system under test) and judge them.

Two families, each with a live and an offline implementation:

* Model  - turns a case input into an output.  ClaudeModel | FixtureModel
* Judge  - scores an output against rubric criteria.  ClaudeJudge | KeywordJudge

The offline implementations are deterministic, need no API key, and are what
the tests, the demo and CI use by default.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

MODEL_ID = "claude-opus-5-5"
NO_CREDENTIALS = (
    "no Claude credentials found; run `ant auth login` or set ANTHROPIC_API_KEY, "
    "or use --model fixture for offline mode"
)


class ModelError(RuntimeError):
    """A backend could not produce an output for a case."""


class ConfigError(ModelError):
    """The backend is misconfigured (e.g. no credentials); no case can succeed, so abort the run."""


class Model(Protocol):
    name: str

    def complete(self, case_id: str, system: str, user: str) -> str: ...


@dataclass
class CriterionVerdict:
    criterion: str
    met: bool
    reason: str


class Judge(Protocol):
    name: str

    def judge(self, output: str, case_input: str, criteria: list[dict[str, Any]]) -> list[CriterionVerdict]: ...


# --------------------------------------------------------------------------- offline


class FixtureModel:
    """Replays recorded outputs from a JSONL file of {"id": ..., "output": ...}.

    Lets you eval a prompt/model change by recording its outputs once, then
    re-grading for free, and gives CI a deterministic system under test.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.name = f"fixture:{self.path.name}"
        self._outputs: dict[str, str] = {}
        if not self.path.exists():
            raise ModelError(f"fixture file not found: {self.path}")
        with self.path.open(encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    self._outputs[row["id"]] = row["output"]
                except (json.JSONDecodeError, KeyError, TypeError) as exc:
                    raise ModelError(f"{self.path.name}:{lineno}: bad fixture row") from exc

    def complete(self, case_id: str, system: str, user: str) -> str:
        try:
            return self._outputs[case_id]
        except KeyError:
            raise ModelError(f"no fixture output for case {case_id!r}") from None


class KeywordJudge:
    """Offline stand-in for the LLM judge.

    Each rubric criterion may carry a "keywords" list; the criterion is met when
    any keyword appears (case-insensitive). Criteria without keywords cannot be
    judged offline and count as not met, so the offline score never overstates.
    """

    name = "keyword-judge"

    def judge(self, output: str, case_input: str, criteria: list[dict[str, Any]]) -> list[CriterionVerdict]:
        low = output.lower()
        verdicts = []
        for c in criteria:
            keywords = [k.lower() for k in c.get("keywords", [])]
            if not keywords:
                verdicts.append(CriterionVerdict(c["criterion"], False, "no keywords; needs LLM judge"))
                continue
            hit = next((k for k in keywords if k in low), None)
            reason = f"found {hit!r}" if hit else f"none of {keywords} found"
            verdicts.append(CriterionVerdict(c["criterion"], hit is not None, reason))
        return verdicts


# --------------------------------------------------------------------------- live (Claude)


def _make_client():
    # Imported lazily so offline mode works without the SDK configured.
    import anthropic

    # Zero-arg client: credentials come from ANTHROPIC_API_KEY or `ant auth login`.
    try:
        return anthropic.Anthropic()
    except anthropic.AnthropicError as exc:
        raise ConfigError(NO_CREDENTIALS) from exc


def _text_of(response) -> str:
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None) if response.stop_details else None
        raise ModelError(f"model refused (category={category})")
    if response.stop_reason == "max_tokens":
        raise ModelError("output truncated at max_tokens")
    return "".join(b.text for b in response.content if b.type == "text").strip()


def _call(client, **kwargs):
    import anthropic

    try:
        return client.messages.create(**kwargs)
    except anthropic.AuthenticationError as exc:
        raise ConfigError("Claude API rejected the credentials") from exc
    except anthropic.RateLimitError as exc:
        raise ModelError("rate limited after SDK retries") from exc
    except anthropic.APIStatusError as exc:
        raise ModelError(f"API error {exc.status_code}: {exc.message}") from exc
    except anthropic.APIConnectionError as exc:
        raise ModelError("could not reach the Claude API") from exc
    except TypeError as exc:
        # The SDK raises TypeError at request time when no credentials are found.
        if "authentication" in str(exc).lower():
            raise ConfigError(NO_CREDENTIALS) from exc
        raise


class ClaudeModel:
    """Runs the feature under test against Claude.

    No server-side refusal fallback on purpose: an eval must measure one model,
    so a refusal is recorded as a failed case rather than silently answered by
    a different model.
    """

    def __init__(self, effort: str = "low", max_tokens: int = 4000, client=None):
        self.name = MODEL_ID
        self.effort = effort
        self.max_tokens = max_tokens
        self._client = client or _make_client()

    def complete(self, case_id: str, system: str, user: str) -> str:
        kwargs = {}
        if system.strip():  # the API rejects an empty system prompt
            kwargs["system"] = system
        response = _call(
            self._client,
            model=MODEL_ID,
            max_tokens=self.max_tokens,
            output_config={"effort": self.effort},
            messages=[{"role": "user", "content": user}],
            **kwargs,
        )
        return _text_of(response)


JUDGE_SYSTEM = (
    "You are a strict evaluator. For each criterion, decide whether the response "
    "fully meets it. Judge only what is written in the response. Give a one-sentence reason."
)

_VERDICT_SCHEMA = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "index": {"type": "integer"},
                    "met": {"type": "boolean"},
                    "reason": {"type": "string"},
                },
                "required": ["index", "met", "reason"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


class ClaudeJudge:
    """LLM-as-judge: Claude grades each rubric criterion, returned as schema-validated JSON."""

    def __init__(self, effort: str = "medium", client=None):
        self.name = f"{MODEL_ID}-judge"
        self.effort = effort
        self._client = client or _make_client()

    def judge(self, output: str, case_input: str, criteria: list[dict[str, Any]]) -> list[CriterionVerdict]:
        listed = "\n".join(f"{i}. {c['criterion']}" for i, c in enumerate(criteria))
        prompt = (
            f"<task_input>\n{case_input}\n</task_input>\n\n"
            f"<response>\n{output}\n</response>\n\n"
            f"<criteria>\n{listed}\n</criteria>\n\n"
            "Return one verdict per criterion, using its index."
        )
        response = _call(
            self._client,
            model=MODEL_ID,
            max_tokens=4000,
            system=JUDGE_SYSTEM,
            output_config={"effort": self.effort, "format": {"type": "json_schema", "schema": _VERDICT_SCHEMA}},
            messages=[{"role": "user", "content": prompt}],
        )
        try:
            data = json.loads(_text_of(response))
            by_index = {v["index"]: v for v in data["verdicts"]}
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ModelError("judge returned unparseable verdicts") from exc
        verdicts = []
        for i, c in enumerate(criteria):
            v = by_index.get(i)
            if v is None:
                verdicts.append(CriterionVerdict(c["criterion"], False, "judge gave no verdict"))
            else:
                verdicts.append(CriterionVerdict(c["criterion"], bool(v["met"]), str(v["reason"])))
        return verdicts
