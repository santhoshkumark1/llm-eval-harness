from evalharness.compare import compare_runs, gate, render_markdown, render_text
from conftest import make_run


def test_detects_regressions_fixes_added_removed():
    base = make_run("base", [("a", True), ("b", False), ("c", True), ("gone", True)])
    head = make_run("head", [("a", False), ("b", True), ("c", True), ("new", False)])
    cmp = compare_runs(base, head)
    assert [h.id for _, h in cmp.regressions] == ["a"]
    assert [h.id for _, h in cmp.fixes] == ["b"]
    assert cmp.added == ["new"] and cmp.removed == ["gone"]
    assert cmp.common_ids == ["a", "b", "c"]


def test_delta_uses_shared_cases_only():
    # Head adds two easy passing cases; on the shared case it got worse.
    base = make_run("base", [("a", True)])
    head = make_run("head", [("a", False), ("x", True), ("y", True)])
    cmp = compare_runs(base, head)
    assert cmp.head.accuracy > 0.6  # raw accuracy would hide the drop
    assert cmp.delta == -1.0
    assert gate(cmp, max_drop=0.5)


def test_gate_passes_within_tolerance():
    base = make_run("b", [(str(i), True) for i in range(50)])
    head = make_run("h", [(str(i), i != 0) for i in range(50)])  # 2 pt drop
    cmp = compare_runs(base, head)
    assert gate(cmp, max_drop=0.02) == []
    assert gate(cmp, max_drop=0.0)


def test_churn_with_flat_accuracy_passes_unless_critical():
    base = make_run("b", [("a", True, ["safety"]), ("b", False, [])])
    head = make_run("h", [("a", False, ["safety"]), ("b", True, [])])
    cmp = compare_runs(base, head)
    assert cmp.delta == 0
    assert gate(cmp) == []
    reasons = gate(cmp, critical_tags=("safety",))
    assert reasons == ["critical case a regressed (tags: safety)"]


def test_no_shared_cases_blocks():
    cmp = compare_runs(make_run("b", [("a", True)]), make_run("h", [("z", True)]))
    assert "no case ids" in gate(cmp)[0]


def test_renderers():
    base = make_run("base", [("a", True, ["safety"])])
    head = make_run("head", [("a", False, ["safety"])])
    cmp = compare_runs(base, head)
    reasons = gate(cmp, critical_tags=("safety",))
    text = render_text(cmp, reasons)
    assert "REGRESSED a" in text and "GATE: FAIL" in text
    md = render_markdown(cmp, reasons)
    assert md.startswith("## Eval gate: ❌ FAIL") and "| `a` | safety |" in md
    assert "✅ PASS" in render_markdown(compare_runs(base, base), [])
