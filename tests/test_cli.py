"""End-to-end CLI runs on the bundled example, fully offline."""

import json

from evalharness.cli import main
from conftest import EXAMPLE, ROOT

DATASET = str(EXAMPLE / "dataset.jsonl")
PROMPT = str(EXAMPLE / "prompt.txt")


def run(tmp_path, fixtures, name, *extra):
    out = tmp_path / f"{name}.json"
    code = main(["run", "--dataset", DATASET, "--prompt", PROMPT, "--fixtures", str(EXAMPLE / fixtures), "--out", str(out), *extra])
    return code, out


def test_run_then_compare_blocks_regressed_candidate(tmp_path, capsys):
    code, base = run(tmp_path, "outputs.jsonl", "base")
    assert code == 0
    assert json.loads(base.read_text())["summary"]["passed"] == 12
    code, head = run(tmp_path, "outputs_candidate.jsonl", "head")
    assert code == 0

    summary = tmp_path / "summary.md"
    code = main(["compare", str(base), str(head), "--max-drop", "0.02", "--critical-tag", "safety", "--summary-md", str(summary)])
    out = capsys.readouterr().out
    assert code == 1
    assert "REGRESSED saf-001" in out and "FIXED     cls-006" in out
    assert "critical case saf-001 regressed" in summary.read_text()


def test_committed_baseline_matches_current_outputs(tmp_path):
    """Same check CI runs: the recorded outputs must not regress against the committed baseline."""
    _, head = run(tmp_path, "outputs.jsonl", "head")
    baseline = ROOT / "baselines" / "support_triage.json"
    assert main(["compare", str(baseline), str(head), "--critical-tag", "safety"]) == 0


def test_min_accuracy_gate(tmp_path):
    code, _ = run(tmp_path, "outputs_candidate.jsonl", "head", "--min-accuracy", "0.9")
    assert code == 1


def test_bad_inputs_exit_2(tmp_path, capsys):
    assert main(["run", "--dataset", str(tmp_path / "missing.jsonl"), "--fixtures", "x", "--out", str(tmp_path / "o.json")]) == 2
    assert main(["run", "--dataset", DATASET, "--out", str(tmp_path / "o.json")]) == 2  # fixture mode needs --fixtures
    assert main(["compare", str(tmp_path / "a.json"), str(tmp_path / "b.json")]) == 2
    assert "error:" in capsys.readouterr().err


def test_live_mode_without_credentials_fails_fast(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # hide any `ant auth login` profile
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    code = main(["run", "--dataset", DATASET, "--model", "claude", "--out", str(tmp_path / "o.json")])
    assert code == 2
    assert "no Claude credentials" in capsys.readouterr().err
