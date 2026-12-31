"""Answer faithfulness: is every claim in a generated answer backed by the retrieved text?

Retrieval metrics say whether the right passages were found. They say nothing
about what the generator did with them. Faithfulness scores the answer: it is
split into claims (sentences), a *judge* rates how well the retrieved contexts
support each claim, and the answer's score is the share of claims the judge
calls supported. The run's score is the mean over answers, with a bootstrap
confidence interval, like every other RAGBench metric.

A judge is any object with ``support(claim, contexts, question) -> float`` that
returns a support score in [0, 1]. It may also have ``support_batch(items)``,
which takes a list of ``(claim, contexts, question)`` and returns a list of
scores. See :mod:`ragbench.judges` for the built-in judges.

Answer files are JSON Lines, one answer per line::

    {"id": "q1", "question": "...", "contexts": ["...", "..."], "answer": "..."}

A line may also carry ``"label": 1`` (faithful) or ``0`` (not faithful) from a
human. With labels, the run also reports how well the judge's scores agree
with the humans (ROC AUC, and accuracy at the threshold), which is how a judge
is checked before its scores are trusted. :func:`calibration` goes further:
Cohen's kappa and Spearman's rank correlation with the labels, and how often the
judge passes an answer the humans failed (the false-pass rate) or fails one they
passed, each with a Wilson 95% interval.
"""

from __future__ import annotations

import inspect
import json
import re
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragbench.retriever import _import_target
from ragbench.runner import environment
from ragbench.stats import bootstrap_ci

SCHEMA = "ragbench.faithfulness/1"

# Words that end in a period without ending a sentence.
_ABBREVIATIONS = {
    "e.g", "i.e", "etc", "vs", "cf", "al", "fig", "no", "nos", "sec", "secs", "art",
    "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "inc", "ltd", "co", "corp",
    "u.s", "u.k", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept",
    "oct", "nov", "dec", "approx", "p", "pp", "vol", "ch",
}  # fmt: skip
_BOUNDARY = re.compile(r"(?<=[.!?])([\"')\]]*)\s+(?=[\"'(\[]?[A-Z0-9])")
_MIN_CLAIM_CHARS = 3


def split_claims(answer: str) -> list[str]:
    """Split an answer into sentence-level claims.

    Lines are split first (bullets and numbered lists are one claim per line),
    then sentences, without breaking after common abbreviations or inside
    numbers such as 3.5.
    """
    claims: list[str] = []
    for line in answer.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", line).strip()
        if not line:
            continue
        start = 0
        for m in _BOUNDARY.finditer(line):
            before = line[start : m.start()]
            last_word = before.rsplit(None, 1)[-1].lower().rstrip(".!?") if before else ""
            if last_word in _ABBREVIATIONS or re.fullmatch(r"[a-z]", last_word):
                continue
            # Keep a closing quote or bracket with the sentence it closes.
            claims.append(line[start : m.start() + len(m.group(1))].strip())
            start = m.end()
        claims.append(line[start:].strip())
    return [c for c in claims if len(c) >= _MIN_CLAIM_CHARS]


@dataclass(frozen=True)
class AnswerRecord:
    id: str
    question: str
    contexts: list[str]
    answer: str
    label: int | None = None


def load_answers(path: str | Path) -> list[AnswerRecord]:
    records: list[AnswerRecord] = []
    seen: set[str] = set()
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            missing = [k for k in ("id", "answer", "contexts") if k not in row]
            if missing:
                raise ValueError(f"{path}:{n}: missing {', '.join(missing)}")
            if not isinstance(row["contexts"], list):
                raise ValueError(f"{path}:{n}: contexts must be a list of strings")
            rid = str(row["id"])
            if rid in seen:
                raise ValueError(f"{path}:{n}: duplicate id {rid!r}")
            seen.add(rid)
            label = row.get("label")
            if label is not None and label not in (0, 1, True, False):
                raise ValueError(f"{path}:{n}: label must be 0 or 1, got {label!r}")
            records.append(
                AnswerRecord(
                    id=rid,
                    question=str(row.get("question", "")),
                    contexts=[str(c) for c in row["contexts"]],
                    answer=str(row["answer"]),
                    label=None if label is None else int(label),
                )
            )
    if not records:
        raise ValueError(f"{path}: no answers")
    return records


def load_judge(spec: str, params: Mapping[str, Any] | None = None) -> Any:
    """Build a judge from ``module:Name`` or ``path/to/file.py:Name``."""
    target = _import_target(spec)
    params = dict(params or {})
    if inspect.isclass(target) or inspect.isfunction(target):
        judge = target(**params)
    elif params:
        raise ValueError(f"{spec} is an instance, so it cannot take --param values")
    else:
        judge = target
    if not callable(getattr(judge, "support", None)) and not callable(
        getattr(judge, "support_batch", None)
    ):
        raise TypeError(
            f"{spec} built a {type(judge).__name__} with no support(claim, contexts, question)"
        )
    return judge


def _score_claims(judge: Any, items: list[tuple[str, list[str], str]]) -> list[float]:
    batch = getattr(judge, "support_batch", None)
    scores = list(batch(items)) if callable(batch) else [judge.support(*it) for it in items]
    if len(scores) != len(items):
        raise ValueError(f"judge returned {len(scores)} scores for {len(items)} claims")
    out = []
    for s in scores:
        s = float(s)
        if not 0.0 <= s <= 1.0:
            raise ValueError(f"judge support scores must be in [0, 1], got {s}")
        out.append(s)
    return out


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Area under the ROC curve: the chance a random faithful answer outscores an unfaithful one.

    Ties count half. Equivalent to the Mann-Whitney U statistic over n_pos * n_neg.
    """
    pos = [s for s, y in zip(scores, labels, strict=True) if y == 1]
    neg = [s for s, y in zip(scores, labels, strict=True) if y == 0]
    if not pos or not neg:
        raise ValueError("roc_auc needs at least one faithful and one unfaithful label")
    ranked = sorted((s, i) for i, s in enumerate(list(pos) + list(neg)))
    ranks = [0.0] * len(ranked)
    i = 0
    while i < len(ranked):
        j = i
        while j + 1 < len(ranked) and ranked[j + 1][0] == ranked[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[ranked[k][1]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(ranks[: len(pos)])
    u = rank_sum - len(pos) * (len(pos) + 1) / 2
    return u / (len(pos) * len(neg))


def _average_ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks with ties sharing their average rank."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Spearman's rank correlation (Pearson's r on average ranks); None if either is constant."""
    if len(x) != len(y):
        raise ValueError(f"spearman needs equal lengths ({len(x)} != {len(y)})")
    if len(x) < 2:
        return None
    rx, ry = _average_ranks(x), _average_ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry, strict=True))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    if vx == 0 or vy == 0:
        return None
    return cov / (vx * vy) ** 0.5


def cohen_kappa(a: Sequence[int], b: Sequence[int]) -> float | None:
    """Cohen's kappa for two binary raters; None when chance agreement is already total."""
    if len(a) != len(b):
        raise ValueError(f"cohen_kappa needs equal lengths ({len(a)} != {len(b)})")
    if not a:
        raise ValueError("cohen_kappa needs at least one pair")
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    if expected == 1:
        return None
    return (observed - expected) / (1 - expected)


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Wilson score interval for a proportion k/n (95% by default)."""
    if n <= 0:
        raise ValueError("wilson_interval needs n > 0")
    if not 0 <= k <= n:
        raise ValueError(f"k must be in [0, n], got {k} of {n}")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def _rate(k: int, n: int) -> dict:
    low, high = wilson_interval(k, n)
    return {"rate": round(k / n, 4), "count": k, "of": n, "ci": [round(low, 4), round(high, 4)]}


def calibration(per_answer: Sequence[Mapping[str, Any]], threshold: float | None = None) -> dict:
    """How well a judge's verdicts match human labels, from per-answer result rows.

    The judge passes an answer when every claim's support is at or above
    ``threshold``. With ``threshold=None`` the rows' own ``faithfulness`` is used,
    so the verdict is the one the run made; with a number, the verdict is
    recomputed from each claim's stored support, so a saved result can be
    checked at another threshold without running the judge again.

    Returns Cohen's kappa between the judge's pass/fail and the labels,
    Spearman's correlation between the answer's faithfulness score and the
    labels, the false-pass rate (unfaithful answers the judge passed, over all
    unfaithful answers) and the false-fail rate (faithful answers it failed, over
    all faithful answers), each rate with a Wilson 95% interval.
    """
    if threshold is not None and not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    rows = [r for r in per_answer if r.get("label") is not None and r.get("claims")]
    labels = [int(r["label"]) for r in rows]
    if set(labels) != {0, 1}:
        raise ValueError("calibration needs at least one faithful and one unfaithful label")
    if threshold is None:
        scores = [float(r["faithfulness"]) for r in rows]
    else:
        scores = [
            sum(c["support"] >= threshold for c in r["claims"]) / len(r["claims"]) for r in rows
        ]
    passed = [int(s == 1.0) for s in scores]
    unfaithful = [p for p, y in zip(passed, labels, strict=True) if y == 0]
    faithful = [p for p, y in zip(passed, labels, strict=True) if y == 1]
    kappa = cohen_kappa(passed, labels)
    rho = spearman(scores, labels)
    return {
        "labelled": len(rows),
        "faithful": len(faithful),
        "kappa": None if kappa is None else round(kappa, 4),
        "spearman": None if rho is None else round(rho, 4),
        "false_pass": _rate(sum(unfaithful), len(unfaithful)),
        "false_fail": _rate(len(faithful) - sum(faithful), len(faithful)),
    }


@dataclass
class FaithfulnessResult:
    name: str
    judge: str
    params: dict
    threshold: float
    answers: list[dict]
    summary: dict
    agreement: dict | None = None
    meta: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "schema": SCHEMA,
            "name": self.name,
            "judge": self.judge,
            "params": self.params,
            "threshold": self.threshold,
            "summary": self.summary,
            "agreement": self.agreement,
            "meta": self.meta,
            "answers": self.answers,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2) + "\n", encoding="utf-8")


def summarize(
    per_answer: Sequence[Mapping[str, Any]], *, rounds: int = 2000, seed: int = 0
) -> tuple[dict, dict | None]:
    """Summary and human-label agreement for per-answer rows, as :func:`score_answers` makes."""
    scored = [r for r in per_answer if r["faithfulness"] is not None]
    if not scored:
        raise ValueError("no answer had a claim to score")
    values = [r["faithfulness"] for r in scored]
    summary = {
        "answers": len(per_answer),
        "scored": len(scored),
        "no_claims": len(per_answer) - len(scored),
        "claims": sum(len(r["claims"]) for r in scored),
        "faithfulness": bootstrap_ci(values, rounds=rounds, seed=seed).as_dict(),
        "mean_support": round(statistics.fmean(r["mean_support"] for r in scored), 4),
    }

    agreement = None
    labelled = [r for r in scored if "label" in r]
    if labelled and {r["label"] for r in labelled} == {0, 1}:
        labels = [r["label"] for r in labelled]
        agreement = {
            "labelled": len(labelled),
            "faithful": sum(labels),
            "auc_faithfulness": round(roc_auc([r["faithfulness"] for r in labelled], labels), 4),
            "auc_mean_support": round(roc_auc([r["mean_support"] for r in labelled], labels), 4),
            # An answer is called faithful when every claim is supported.
            "accuracy_all_supported": round(
                statistics.fmean(
                    (r["faithfulness"] == 1.0) == bool(y)
                    for r, y in zip(labelled, labels, strict=True)
                ),
                4,
            ),
        }
        cal = calibration(labelled)
        agreement |= {k: cal[k] for k in ("kappa", "spearman", "false_pass", "false_fail")}

    return summary, agreement


def score_answers(
    judge: Any,
    records: Iterable[AnswerRecord],
    *,
    judge_spec: str = "",
    params: Mapping[str, Any] | None = None,
    name: str = "",
    threshold: float = 0.5,
    rounds: int = 2000,
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
    meta: Mapping[str, Any] | None = None,
) -> FaithfulnessResult:
    """Score every answer with ``judge``; return per-answer and summary results."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    records = list(records)
    per_answer: list[dict] = []
    for n, rec in enumerate(records, 1):
        claims = split_claims(rec.answer)
        support = _score_claims(judge, [(c, rec.contexts, rec.question) for c in claims])
        supported = sum(s >= threshold for s in support)
        row: dict[str, Any] = {
            "id": rec.id,
            "faithfulness": round(supported / len(claims), 6) if claims else None,
            "mean_support": round(statistics.fmean(support), 6) if claims else None,
            "claims": [
                {"text": c, "support": round(s, 6)} for c, s in zip(claims, support, strict=True)
            ],
        }
        if rec.label is not None:
            row["label"] = rec.label
        per_answer.append(row)
        if progress:
            progress(n, len(records))

    summary, agreement = summarize(per_answer, rounds=rounds, seed=seed)

    return FaithfulnessResult(
        name=name or judge_spec.rpartition(":")[2] or type(judge).__name__,
        judge=judge_spec,
        params=dict(params or {}),
        threshold=threshold,
        answers=per_answer,
        summary=summary,
        agreement=agreement,
        meta=environment() | dict(meta or {}),
    )


def shard(records: Sequence[AnswerRecord], spec: str) -> list[AnswerRecord]:
    """The ``K/N`` shard of ``records``: the K-th of N contiguous, near-equal slices (K from 0)."""
    m = re.fullmatch(r"(\d+)/(\d+)", spec.strip())
    if not m or int(m[2]) < 1 or int(m[1]) >= int(m[2]):
        raise ValueError(f"shard must be K/N with 0 <= K < N, got {spec!r}")
    k, n = int(m[1]), int(m[2])
    return list(records[k * len(records) // n : (k + 1) * len(records) // n])


def merge_results(
    shards: Sequence[FaithfulnessResult | Mapping[str, Any]],
    *,
    rounds: int = 2000,
    seed: int = 0,
    meta: Mapping[str, Any] | None = None,
) -> FaithfulnessResult:
    """Join the shards of one run back into the result an unsharded run would give.

    Every shard must come from the same judge, params and threshold, and carry its
    ``K/N`` in ``meta["shard"]``; together they must cover 0..N-1 exactly once.
    """
    rows = [s.as_dict() if isinstance(s, FaithfulnessResult) else dict(s) for s in shards]
    if not rows:
        raise ValueError("no shards to merge")
    first = rows[0]
    for r in rows:
        for key in ("schema", "name", "judge", "params", "threshold"):
            if r.get(key) != first.get(key):
                raise ValueError(f"shards disagree on {key}: {first.get(key)!r} vs {r.get(key)!r}")
    specs = [str((r.get("meta") or {}).get("shard", "")) for r in rows]
    parsed = [re.fullmatch(r"(\d+)/(\d+)", sp) for sp in specs]
    if not all(parsed):
        raise ValueError(f"every shard needs meta.shard as K/N, got {specs}")
    totals = {int(m[2]) for m in parsed}
    if len(totals) != 1:
        raise ValueError(f"shards come from different splits: {specs}")
    n = totals.pop()
    ks = sorted(int(m[1]) for m in parsed)
    if ks != list(range(n)):
        raise ValueError(f"shards must cover 0..{n - 1} once each, got {sorted(specs)}")
    ordered = sorted(zip(parsed, rows, strict=True), key=lambda pr: int(pr[0][1]))
    answers = [a for _, r in ordered for a in r["answers"]]
    ids = [a["id"] for a in answers]
    if len(set(ids)) != len(ids):
        raise ValueError("an answer id appears in more than one shard")
    summary, agreement = summarize(answers, rounds=rounds, seed=seed)
    shard_meta = [r.get("meta") or {} for _, r in ordered]
    return FaithfulnessResult(
        name=first["name"],
        judge=first["judge"],
        params=dict(first["params"]),
        threshold=first["threshold"],
        answers=answers,
        summary=summary,
        agreement=agreement,
        meta=environment()
        | {
            "merged_shards": n,
            "shard_runs": sorted({m.get("ci_run") for m in shard_meta if m.get("ci_run")}),
            "shard_commands": [m.get("command") for m in shard_meta],
        }
        | dict(meta or {}),
    )
