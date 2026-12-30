"""Find questions that used to pass and fail now, across a history of runs.

A mean can rise while individual questions break: a change that fixes ten queries
and breaks six looks like a gain of four. :mod:`ragbench.gate` compares means, so it
can't see the six. This module checks each question on its own.

Give it runs in the order the system changed, oldest first. A question *passes* in a
run when its score is at or above ``pass_at``. It is a *regression* in the latest run
when it passed in at least one earlier run and fails now. Comparing against every
earlier run, not only the previous one, also catches a question that broke a few
changes ago and has stayed broken.

Questions can be added over time: a question counts from the first run that scored
it, so a growing evaluation set is fine. What must not change is how an existing
question is judged (its relevance judgements, or the faithfulness judge), because a
question that fails under a new rule hasn't regressed.

Runs are retrieval result files (``ragbench run``), scored on ``metric``, or
faithfulness result files (``ragbench faithfulness``), scored on each answer's
faithfulness.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ragbench.gate import MUST_MATCH

SCHEMA = "ragbench.regress/1"
FAITHFULNESS = "faithfulness"


@dataclass(frozen=True)
class Scores:
    """One run's per-question scores, and what has to match for runs to be comparable."""

    name: str
    kind: str  # "retrieval" or "faithfulness"
    scores: dict[str, float]
    rule: dict  # dataset and settings (retrieval) or judge and params (faithfulness)
    source: dict  # where the run came from: file, version, commit, workflow run

    @classmethod
    def load(cls, path: str | Path, metric: str = "ndcg@10") -> Scores:
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        meta = data.get("meta", {})
        source = {
            "file": path.as_posix(),
            "ragbench": meta.get("ragbench"),
            "git_sha": meta.get("git_sha"),
            "ci_run": meta.get("ci_run"),
        }
        if str(data.get("schema", "")).startswith("ragbench.faithfulness/"):
            scores = {
                a["id"]: float(a["faithfulness"])
                for a in data["answers"]
                if a.get("faithfulness") is not None
            }
            rule = {"judge": data.get("judge"), "params": data.get("params", {})}
            return cls(data["name"], FAITHFULNESS, scores, rule, source)
        if data.get("schema") != 1:
            raise ValueError(f"{path}: not a ragbench retrieval or faithfulness result")
        per_query = data["per_query"]
        if metric not in per_query:
            raise KeyError(f"{path} has no {metric!r}; it has {sorted(per_query)}")
        settings = data["settings"]
        rule = {
            "dataset": data["dataset"].get("name"),
            "split": data["dataset"].get("split"),
            **{k: settings.get(k) for k in MUST_MATCH},
        }
        return cls(data["name"], "retrieval", dict(per_query[metric]), rule, source)


@dataclass(frozen=True)
class Step:
    """One change: the run before, the run after, and what moved between them."""

    before: str
    after: str
    queries: int  # scored by both runs
    passed_before: int
    passed_after: int
    broke: int  # passed before, fail after
    fixed: int  # failed before, pass after
    mean_before: float
    mean_after: float

    def as_dict(self) -> dict:
        return {
            "before": self.before,
            "after": self.after,
            "queries": self.queries,
            "passed_before": self.passed_before,
            "passed_after": self.passed_after,
            "broke": self.broke,
            "fixed": self.fixed,
            "mean_before": round(self.mean_before, 4),
            "mean_after": round(self.mean_after, 4),
            "mean_change": round(self.mean_after - self.mean_before, 4),
        }


@dataclass(frozen=True)
class Regression:
    """A question that passed in an earlier run and fails in the latest one."""

    id: str
    last_passed_in: str
    history: dict[str, float]  # run name -> score, for the runs that scored it

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "last_passed_in": self.last_passed_in,
            "history": {k: round(v, 4) for k, v in self.history.items()},
        }


@dataclass(frozen=True)
class RegressResult:
    kind: str
    metric: str
    pass_at: float
    runs: list[str]
    steps: list[Step]
    latest_queries: int
    latest_passed: int
    new_queries: int  # first scored in the latest run
    regressions: list[Regression]
    sources: list[dict]

    @property
    def latest(self) -> str:
        return self.runs[-1]

    @property
    def broke_last_step(self) -> list[Regression]:
        """Regressions that passed in the run just before the latest one."""
        previous = self.runs[-2]
        return [r for r in self.regressions if r.last_passed_in == previous]

    @property
    def still_broken(self) -> list[Regression]:
        """Regressions that broke in an earlier change and haven't come back."""
        previous = self.runs[-2]
        return [r for r in self.regressions if r.last_passed_in != previous]

    def as_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "kind": self.kind,
            "metric": self.metric,
            "pass_at": self.pass_at,
            "runs": self.runs,
            "steps": [s.as_dict() for s in self.steps],
            "latest": {
                "run": self.latest,
                "queries": self.latest_queries,
                "passed": self.latest_passed,
                "new_queries": self.new_queries,
                "regressions": len(self.regressions),
                "broke_last_step": len(self.broke_last_step),
                "still_broken": len(self.still_broken),
            },
            "regressions": [r.as_dict() for r in self.regressions],
            "sources": self.sources,
        }

    def save(self, path: str | Path, meta: dict | None = None) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.as_dict() | {"meta": meta or {}}
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return path

    def lines(self, show: int = 10) -> list[str]:
        """Plain-text report: one line per change, then the latest run's regressions."""
        what = f"{self.metric} >= {self.pass_at:g}"
        out = [f"pass means {what}"]
        for s in self.steps:
            change = s.mean_after - s.mean_before
            out.append(
                f"{s.before} -> {s.after}: {s.passed_before} -> {s.passed_after} of "
                f"{s.queries} pass, {s.broke} broke, {s.fixed} fixed "
                f"(mean {self.metric} {change:+.4f})"
            )
        n = len(self.regressions)
        out.append(
            f"{self.latest}: {self.latest_passed} of {self.latest_queries} pass; "
            f"{n} passed in an earlier run and fail now "
            f"({len(self.broke_last_step)} broke in the last change, "
            f"{len(self.still_broken)} broke earlier and are still broken)"
        )
        if self.new_queries:
            out.append(f"{self.new_queries} questions are new in {self.latest}")
        for r in self.regressions[: max(show, 0)]:
            hist = ", ".join(f"{k} {v:.3f}" for k, v in r.history.items())
            out.append(f"  {r.id}: last passed in {r.last_passed_in}; {hist}")
        if n > show and show > 0:
            out.append(f"  ... and {n - show} more")
        return out

    def markdown(self) -> str:
        head = "none" if not self.regressions else str(len(self.regressions))
        rows = [
            f"### ragbench regress: {head} regressions in {self.latest}",
            "",
            f"A question passes when {self.metric} >= {self.pass_at:g}.",
            "",
            "| change | passing before | passing after | broke | fixed |",
            "|---|---|---|---|---|",
        ]
        for s in self.steps:
            rows.append(
                f"| {s.before} -> {s.after} | {s.passed_before} of {s.queries} | "
                f"{s.passed_after} of {s.queries} | {s.broke} | {s.fixed} |"
            )
        if self.regressions:
            rows += ["", "| question | last passed in | latest score |", "|---|---|---|"]
            for r in self.regressions[:20]:
                rows.append(f"| {r.id} | {r.last_passed_in} | {r.history[self.latest]:.4f} |")
            if len(self.regressions) > 20:
                rows.append(f"| ... {len(self.regressions) - 20} more | | |")
        return "\n".join(rows) + "\n"


def _check_rules(runs: Sequence[Scores]) -> None:
    kinds = {r.kind for r in runs}
    if len(kinds) > 1:
        raise ValueError("runs mix retrieval and faithfulness results")
    first = runs[0]
    for run in runs[1:]:
        for key, value in first.rule.items():
            if run.rule.get(key) != value:
                raise ValueError(
                    f"{run.name} differs from {first.name} on {key} "
                    f"({run.rule.get(key)!r} vs {value!r}), so a question that fails "
                    "may be judged by a different rule rather than have regressed"
                )


def regressions(
    runs: Sequence[Scores],
    pass_at: float,
    metric: str = "ndcg@10",
) -> RegressResult:
    """Check every question in the latest run against all the runs before it."""
    if len(runs) < 2:
        raise ValueError("regress needs at least two runs, oldest first")
    names = [r.name for r in runs]
    if len(set(names)) != len(names):
        raise ValueError(f"run names must be unique to tell the history apart: {names}")
    _check_rules(runs)

    steps = []
    for before, after in zip(runs, runs[1:], strict=False):
        shared = sorted(set(before.scores) & set(after.scores))
        if not shared:
            raise ValueError(f"{before.name} and {after.name} share no questions")
        a = [before.scores[q] >= pass_at for q in shared]
        b = [after.scores[q] >= pass_at for q in shared]
        steps.append(
            Step(
                before=before.name,
                after=after.name,
                queries=len(shared),
                passed_before=sum(a),
                passed_after=sum(b),
                broke=sum(x and not y for x, y in zip(a, b, strict=True)),
                fixed=sum(y and not x for x, y in zip(a, b, strict=True)),
                mean_before=sum(before.scores[q] for q in shared) / len(shared),
                mean_after=sum(after.scores[q] for q in shared) / len(shared),
            )
        )

    latest, earlier = runs[-1], runs[:-1]
    found = []
    new_queries = 0
    for qid in sorted(latest.scores):
        history = {r.name: r.scores[qid] for r in runs if qid in r.scores}
        if len(history) == 1:
            new_queries += 1
            continue
        if latest.scores[qid] >= pass_at:
            continue
        passed = [r.name for r in earlier if qid in r.scores and r.scores[qid] >= pass_at]
        if passed:
            found.append(Regression(qid, passed[-1], history))
    # Most recent breakage first, then by id, so the newest damage leads the report.
    order = {name: i for i, name in enumerate(names)}
    found.sort(key=lambda r: (-order[r.last_passed_in], r.id))

    return RegressResult(
        kind=latest.kind,
        metric=FAITHFULNESS if latest.kind == FAITHFULNESS else metric,
        pass_at=pass_at,
        runs=names,
        steps=steps,
        latest_queries=len(latest.scores),
        latest_passed=sum(v >= pass_at for v in latest.scores.values()),
        new_queries=new_queries,
        regressions=found,
        sources=[r.source | {"run": r.name} for r in runs],
    )
