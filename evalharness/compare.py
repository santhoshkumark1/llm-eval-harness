"""Compare two saved runs case by case and decide whether the change is safe to merge.

Aggregate accuracy alone hides churn: a change can fix three cases and break
three others and still show "no change". So the comparison is per case
(pass->fail regressions, fail->pass fixes) and the gate can fail on either an
accuracy drop or any regression in a critical tag.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .runner import CaseResult, RunResult


@dataclass
class Comparison:
    base: RunResult
    head: RunResult
    regressions: list[tuple[CaseResult, CaseResult]] = field(default_factory=list)
    fixes: list[tuple[CaseResult, CaseResult]] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)

    @property
    def common_ids(self) -> list[str]:
        head_ids = {c.id for c in self.head.cases}
        return [c.id for c in self.base.cases if c.id in head_ids]

    def _accuracy_on(self, run: RunResult, ids: set[str]) -> float:
        rows = [c for c in run.cases if c.id in ids]
        return sum(c.passed for c in rows) / len(rows) if rows else 0.0

    @property
    def base_accuracy(self) -> float:
        return self._accuracy_on(self.base, set(self.common_ids))

    @property
    def head_accuracy(self) -> float:
        return self._accuracy_on(self.head, set(self.common_ids))

    @property
    def delta(self) -> float:
        """Accuracy change measured on the cases both runs share, so adding cases can't mask a drop."""
        return self.head_accuracy - self.base_accuracy


def compare_runs(base: RunResult, head: RunResult) -> Comparison:
    base_by_id = {c.id: c for c in base.cases}
    head_by_id = {c.id: c for c in head.cases}
    cmp = Comparison(base=base, head=head)
    for cid, b in base_by_id.items():
        h = head_by_id.get(cid)
        if h is None:
            cmp.removed.append(cid)
        elif b.passed and not h.passed:
            cmp.regressions.append((b, h))
        elif not b.passed and h.passed:
            cmp.fixes.append((b, h))
    cmp.added = [cid for cid in head_by_id if cid not in base_by_id]
    return cmp


def gate(cmp: Comparison, max_drop: float = 0.0, critical_tags: tuple[str, ...] = ()) -> list[str]:
    """Return the reasons the change should be blocked (empty list = pass)."""
    if not cmp.common_ids:
        return ["runs share no case ids; nothing to compare"]
    reasons = []
    if -cmp.delta > max_drop + 1e-9:
        reasons.append(
            f"accuracy dropped {(-cmp.delta) * 100:.1f} pts "
            f"({cmp.base_accuracy:.1%} -> {cmp.head_accuracy:.1%}), allowed {max_drop * 100:.1f}"
        )
    for b, h in cmp.regressions:
        hit = sorted(set(h.tags) & set(critical_tags))
        if hit:
            reasons.append(f"critical case {h.id} regressed (tags: {', '.join(hit)})")
    return reasons


def render_text(cmp: Comparison, reasons: list[str]) -> str:
    lines = [
        f"base: {cmp.base.name}  ({cmp.base.model})",
        f"head: {cmp.head.name}  ({cmp.head.model})",
        f"accuracy on {len(cmp.common_ids)} shared cases: "
        f"{cmp.base_accuracy:.1%} -> {cmp.head_accuracy:.1%}  ({cmp.delta * 100:+.1f} pts)",
        f"regressions: {len(cmp.regressions)}   fixes: {len(cmp.fixes)}   "
        f"added: {len(cmp.added)}   removed: {len(cmp.removed)}",
    ]
    for _, h in cmp.regressions:
        lines.append(f"  REGRESSED {h.id:<10} {h.reason}")
    for _, h in cmp.fixes:
        lines.append(f"  FIXED     {h.id:<10} {h.reason}")
    lines.append("GATE: " + ("FAIL" if reasons else "PASS"))
    lines.extend(f"  - {r}" for r in reasons)
    return "\n".join(lines)


def render_markdown(cmp: Comparison, reasons: list[str]) -> str:
    status = "❌ FAIL" if reasons else "✅ PASS"
    out = [
        f"## Eval gate: {status}",
        "",
        "| | base | head |",
        "|---|---|---|",
        f"| run | `{cmp.base.name}` | `{cmp.head.name}` |",
        f"| accuracy (shared cases) | {cmp.base_accuracy:.1%} | {cmp.head_accuracy:.1%} |",
        "",
        f"**Δ {cmp.delta * 100:+.1f} pts** · {len(cmp.regressions)} regressions · {len(cmp.fixes)} fixes",
    ]
    if reasons:
        out += ["", "**Blocking reasons**", *[f"- {r}" for r in reasons]]
    if cmp.regressions:
        out += ["", "| regressed case | tags | reason |", "|---|---|---|"]
        out += [f"| `{h.id}` | {', '.join(h.tags)} | {h.reason.replace('|', '/')} |" for _, h in cmp.regressions]
    return "\n".join(out) + "\n"
