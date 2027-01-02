"""Audit a test set for grading flaws, following Verifier² (arXiv 2612.50941).

Verifier² ("Verifying the Verifiers: A Calibrated Audit of 15 Agent Benchmarks",
Song et al., 2026) asks of every task whether its grade can be trusted: can a
correct answer be marked wrong, or a wrong one marked right? Its auditor is an
LLM agent and its instructions are not released yet, so this module applies the
paper's flaw classes and its fixed severity rules through checks that need no
model. A check only *flags* an item. A person then reads each flagged item and
records a verdict in ``results/audit/reviews.json``; only upheld flaws count.

Flaw classes used here (the paper's codes):

* B1b statement contradicts itself: the same query text has different relevant documents
  (compared by text, so identical copies count as the same document), or the same answer
  to the same question has different labels.
* B1d task cannot be completed: a relevant document is missing from the corpus, or the
  query or relevant document is empty.
* B3b only one form of a correct answer is accepted: a relevant document has an identical
  copy under another id that is not judged relevant.
* B3d the expected answer is wrong: a judged document is the query itself (and so always
  dropped from the ranking), an answer labelled faithful states a number the passages do
  not give, or every span annotators marked as unsupported appears word for word in the
  passages.
* B4c the answer is readable: the query's own text is a judged-relevant corpus document.
* B6 the pipeline runs a different check than intended: the query's own text sits in the
  corpus under another id, so dropping identical ids (as BEIR does) does not remove it.

Severity follows the paper's rules: Critical when no correct solution can pass or credit
comes without the work (B1d, B4c, B3d that causes false fails), High for B1b, B3b, B6 and
B3d that causes only false passes, Medium otherwise. A *serious* flaw is upheld on review,
rated Critical or High, and able to change a grade.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from ragbench.datasets import Dataset

SCHEMA_VERSION = 1
SEVERITY = {
    "B1a": "medium",
    "B1b": "high",
    "B1d": "critical",
    "B3b": "high",
    "B3d": "critical",
    "B4c": "critical",
    "B6": "high",
}
SERIOUS = {"critical", "high"}


@dataclass
class Finding:
    """One flagged item. ``id`` is stable across runs so a review can refer to it."""

    dataset: str
    item: str
    check: str
    flaw: str
    detail: str
    evidence: dict = field(default_factory=dict)
    id: str = ""
    severity: str = ""

    def __post_init__(self) -> None:
        if not self.severity:
            self.severity = SEVERITY[self.flaw]
        if not self.id:
            key = json.dumps([self.dataset, self.item, self.check, self.evidence], sort_keys=True)
            self.id = f"{self.check}:{self.item}:{hashlib.sha1(key.encode()).hexdigest()[:8]}"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


# ---------------------------------------------------------------- retrieval test sets


def audit_beir(dataset: Dataset, ignore_identical_ids: bool = True) -> list[Finding]:
    """Flag queries whose relevance judgements cannot grade a retriever fairly."""
    name = dataset.name
    findings: list[Finding] = []
    by_text: dict[str, list[str]] = defaultdict(list)
    for doc_id, doc in dataset.corpus.items():
        if doc.text.strip():
            by_text[_norm(doc.text)].append(doc_id)
            if doc.title and doc.body.strip():
                # A query may repeat only the body of a document.
                by_text[_norm(doc.body)].append(doc_id)
    twins: dict[str, set[str]] = defaultdict(set)
    for ids in by_text.values():
        for d in ids:
            twins[d] |= set(ids) - {d}
    # One name per group of identical documents: the smallest id among it and its copies.
    canonical = {d: min({d} | copies) for d, copies in twins.items()}

    for qid, judged in dataset.qrels.items():
        query = dataset.queries.get(qid, "")
        if not query.strip():
            findings.append(Finding(name, qid, "empty-query", "B1d", "The query text is empty."))
        missing = sorted(d for d in judged if d not in dataset.corpus)
        if missing:
            findings.append(
                Finding(
                    name,
                    qid,
                    "missing-relevant-doc",
                    "B1d",
                    f"{len(missing)} judged-relevant document(s) are not in the corpus, "
                    "so no retriever can return them.",
                    {"missing": missing},
                )
            )
        empty = sorted(
            d for d in judged if d in dataset.corpus and not dataset.corpus[d].text.strip()
        )
        if empty:
            findings.append(
                Finding(
                    name,
                    qid,
                    "empty-relevant-doc",
                    "B1d",
                    "A judged-relevant document has no text.",
                    {"empty": empty},
                )
            )
        if ignore_identical_ids and qid in judged:
            findings.append(
                Finding(
                    name,
                    qid,
                    "self-judged",
                    "B3d",
                    "The query id is judged relevant to itself, but identical ids are dropped "
                    "from every ranking, so that judgement can never be met.",
                    {"doc": qid},
                )
            )
        unjudged = {
            d: sorted(t for t in twins.get(d, ()) if t not in judged and t != qid)
            for d in sorted(judged)
            if d in dataset.corpus
        }
        unjudged = {d: t for d, t in unjudged.items() if t}
        if unjudged:
            findings.append(
                Finding(
                    name,
                    qid,
                    "unjudged-copy",
                    "B3b",
                    "A judged-relevant document has an identical copy under another id that "
                    "is not judged relevant, so returning the copy counts as a miss.",
                    {"copies": unjudged},
                )
            )
        copies = sorted(d for d in by_text.get(_norm(query), []) if d != qid)
        if query.strip() and copies:
            relevant = [d for d in copies if d in judged]
            findings.append(
                Finding(
                    name,
                    qid,
                    "query-in-corpus",
                    "B4c" if relevant else "B6",
                    "The query's own text is a corpus document under another id"
                    + (
                        " that is judged relevant, so copying the query scores a hit."
                        if relevant
                        else ", which dropping identical ids does not remove."
                    ),
                    {"copies": copies, "judged_relevant": relevant},
                )
            )

    by_query: dict[str, list[str]] = defaultdict(list)
    for qid in dataset.qrels:
        text = dataset.queries.get(qid, "")
        if text.strip():
            by_query[_norm(text)].append(qid)
    for qids in by_query.values():
        if len(qids) < 2:
            continue
        # Compare what the judged documents say, not their ids: two ids whose relevant
        # documents are identical copies ask for the same thing (unjudged-copy covers that).
        judged_sets = {frozenset(canonical.get(d, d) for d in dataset.qrels[q]) for q in qids}
        if len(judged_sets) > 1:
            for qid in sorted(qids):
                findings.append(
                    Finding(
                        name,
                        qid,
                        "duplicate-query",
                        "B1b",
                        "The same query text appears under other ids with different relevant "
                        "documents, so one ranking cannot satisfy all of them.",
                        {"same_text": sorted(set(qids) - {qid})},
                    )
                )
    return findings


# ---------------------------------------------------------------- faithfulness labels

_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?![\d])")
_LIST_MARKER = re.compile(r"(?m)^\s*\d+[.)](?=\s|$)")
_CITATION = re.compile(r"\b(?:passage|source|document)s?\s+\d+(?:\s*(?:,|&|and)\s*\d+)*", re.I)
_UNITS = r"\s*°?\s*(?:degrees?\s*)?"
_F_TO_C = re.compile(
    rf"(-?\d+(?:\.\d+)?){_UNITS}(?:F|Fahrenheit)\b\s*\(\s*(-?\d+(?:\.\d+)?){_UNITS}(?:C|Celsius)\b",
    re.I,
)
_C_TO_F = re.compile(
    rf"(-?\d+(?:\.\d+)?){_UNITS}(?:C|Celsius)\b\s*\(\s*(-?\d+(?:\.\d+)?){_UNITS}(?:F|Fahrenheit)\b",
    re.I,
)
_WORDS = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ]
    )
} | {"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}


def _value(token: str) -> str:
    text = token.replace(",", "")
    return text.rstrip("0").rstrip(".") if "." in text else text


def numbers(text: str) -> set[str]:
    """Numbers written in ``text``, as digits ("four" and "4" both give "4")."""
    found = {_value(m.group()) for m in _NUMBER.finditer(text)}
    for word in re.findall(r"[a-z]+", text.lower()):
        if word in _WORDS:
            found.add(str(_WORDS[word]))
    return found


def _rounded_conversion(given: float, exact: float) -> bool:
    """Accept a conversion within one unit, or rounded to the nearest 5 (350 F = 175 C)."""
    return abs(given - exact) < 1 or given == 5 * round(exact / 5)


def unsupported_numbers(answer: str, sources: Iterable[str]) -> list[str]:
    """Numbers of two or more digits in ``answer`` that no source states.

    Single digits, list markers ("10.") and passage citations ("passage 2") are ignored.
    A temperature converted in brackets ("58 degrees Fahrenheit (15 degrees Celsius)")
    counts as stated when the first number is stated and the conversion is right; a
    wrong conversion of a stated number is returned even when it is one digit.
    """
    known: set[str] = set()
    for source in sources:
        known |= numbers(source)
    text = _CITATION.sub(" ", _LIST_MARKER.sub(" ", answer))
    converted: set[str] = set()
    wrong: set[str] = set()  # conversions that are off, flagged whatever their length
    conversions = ((_F_TO_C, lambda f: (f - 32) * 5 / 9), (_C_TO_F, lambda c: c * 9 / 5 + 32))
    for pattern, to_other in conversions:
        for m in pattern.finditer(text):
            first, second = float(m.group(1)), float(m.group(2))
            if _value(m.group(1)) not in known:
                continue
            if _rounded_conversion(second, to_other(first)):
                converted.add(_value(m.group(2)))
            elif _value(m.group(2)) not in known:
                wrong.add(_value(m.group(2)))
    missing = set(wrong)
    for m in _NUMBER.finditer(text):
        value = _value(m.group())
        digits = value.lstrip("-").replace(".", "")
        if len(digits) < 2 or value in known or value in converted:
            continue
        missing.add(value)
    return sorted(missing, key=lambda v: (len(v), v))


def audit_answers(
    rows: Sequence[Mapping[str, Any]],
    name: str,
    spans: Mapping[str, Sequence[str]] | None = None,
) -> list[Finding]:
    """Flag labelled answers whose faithfulness label looks wrong or contradicts another.

    ``rows`` are answer rows (``id``, ``question``, ``contexts``, ``answer``, ``label``).
    ``spans`` maps an answer id to the text of each span annotators marked unsupported.
    """
    findings: list[Finding] = []
    seen: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        rid, label = str(row["id"]), row.get("label")
        contexts = [str(c) for c in row.get("contexts", [])]
        question = str(row.get("question", ""))
        if not str(row.get("answer", "")).strip() or not any(c.strip() for c in contexts):
            findings.append(
                Finding(name, rid, "empty-answer-or-context", "B1d", "Answer or passages empty.")
            )
            continue
        seen[(_norm(question), _norm(" ".join(contexts)), _norm(str(row["answer"])))].append(row)
        if label == 1:
            missing = unsupported_numbers(str(row["answer"]), [*contexts, question])
            if missing:
                findings.append(
                    Finding(
                        name,
                        rid,
                        "faithful-label-unstated-number",
                        "B3d",
                        "Labelled faithful, but the answer states numbers that neither the "
                        "passages nor the question give.",
                        {"numbers": missing},
                    )
                )
        if label == 0 and spans and spans.get(rid):
            passages = _norm(re.sub(r"[^\w\s]", " ", " ".join(contexts)))
            # A citation such as "(passage 3)" is not a claim about the passages' content.
            marked = [_norm(re.sub(r"[^\w\s]", " ", _CITATION.sub(" ", s))) for s in spans[rid]]
            if all(len(s.split()) >= 3 and s in passages for s in marked):
                findings.append(
                    Finding(
                        name,
                        rid,
                        "unfaithful-label-verbatim-span",
                        "B3d",
                        "Labelled unfaithful, but every span marked unsupported appears word "
                        "for word in the passages.",
                        {"spans": list(spans[rid])},
                    )
                )
    for group in seen.values():
        if len({r.get("label") for r in group}) > 1:
            for row in group:
                findings.append(
                    Finding(
                        name,
                        str(row["id"]),
                        "duplicate-answer-label",
                        "B1b",
                        "The same answer to the same question and passages has a different "
                        "label elsewhere in the set.",
                        {"same_answer": sorted(str(r["id"]) for r in group if r is not row)},
                    )
                )
    return findings


def ragtruth_spans(response_path: str | Path) -> dict[str, list[str]]:
    """Span texts annotators marked in RAGTruth's response.jsonl, keyed like ragtruth-qa."""
    spans: dict[str, list[str]] = {}
    with open(response_path, encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            if row.get("labels"):
                spans[f"ragtruth-{row['id']}"] = [lab["text"] for lab in row["labels"]]
    return spans


def read_answer_rows(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------- reviews and report


def load_reviews(path: str | Path | None) -> dict[str, dict]:
    """``{finding id: {"verdict": "upheld" | "rejected", "note": ..., "flaw": optional}}``."""
    if path is None or not Path(path).exists():
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for fid, review in data.items():
        if review.get("verdict") not in ("upheld", "rejected"):
            raise ValueError(f"{path}: {fid}: verdict must be upheld or rejected")
        if "flaw" in review and review["flaw"] not in SEVERITY:
            raise ValueError(f"{path}: {fid}: unknown flaw class {review['flaw']!r}")
    return data


def summarize(findings: Sequence[Finding], items: int, reviews: Mapping[str, dict]) -> dict:
    """Counts by check and verdict; ``serious`` follows the paper's definition."""
    rows = []
    for f in findings:
        review = reviews.get(f.id)
        flaw = review.get("flaw", f.flaw) if review else f.flaw
        severity = SEVERITY[flaw]
        verdict = review["verdict"] if review else "unreviewed"
        rows.append((f, flaw, severity, verdict))
    flagged_items = {f.item for f, *_ in rows}
    upheld_items = {f.item for f, _, _, v in rows if v == "upheld"}
    serious_items = {f.item for f, _, s, v in rows if v == "upheld" and s in SERIOUS}
    by_check: dict[str, dict[str, int]] = {}
    for f, _, _, verdict in rows:
        counts = by_check.setdefault(f.check, {"flagged": 0, "upheld": 0, "rejected": 0})
        counts["flagged"] += 1
        if verdict in ("upheld", "rejected"):
            counts[verdict] += 1
    return {
        "items": items,
        "flagged_items": len(flagged_items),
        "upheld_items": len(upheld_items),
        "serious_items": len(serious_items),
        "unreviewed": sum(1 for *_, v in rows if v == "unreviewed"),
        "by_check": dict(sorted(by_check.items())),
    }


def report(
    dataset: str,
    findings: Sequence[Finding],
    items: int,
    reviews: Mapping[str, dict],
    meta: Mapping[str, Any] | None = None,
) -> dict:
    out = []
    for f in findings:
        row = asdict(f)
        if f.id in reviews:
            row["review"] = reviews[f.id]
        out.append(row)
    return {
        "schema": SCHEMA_VERSION,
        "dataset": dataset,
        "method": "Verifier² flaw classes and severity rules (arXiv 2612.50941), rule-based checks",
        "summary": summarize(findings, items, reviews),
        "findings": out,
        "meta": dict(meta or {}),
    }


def relabel(rows: Sequence[Mapping[str, Any]], corrections: Mapping[str, Mapping]) -> list[dict]:
    """Copy result or answer rows with each corrected answer's label replaced."""
    out = []
    for row in rows:
        row = dict(row)
        fix = corrections.get(str(row.get("id")))
        if fix is not None:
            if row.get("label") != fix["from"]:
                raise ValueError(
                    f"correction for {row['id']} expects label {fix['from']}, "
                    f"found {row.get('label')}"
                )
            row["label"] = fix["to"]
        out.append(row)
    unknown = set(corrections) - {str(r.get("id")) for r in rows}
    if unknown:
        raise ValueError(f"corrections name answers not in the rows: {sorted(unknown)[:5]}")
    return out


def load_corrections(path: str | Path) -> dict[str, dict]:
    """``{answer id: {"from": 1, "to": 0, "finding": id, "reason": text}}``."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for rid, fix in data.items():
        if fix.get("from") not in (0, 1) or fix.get("to") not in (0, 1) or fix["from"] == fix["to"]:
            raise ValueError(f"{path}: {rid}: from and to must be different labels, 0 or 1")
        if not fix.get("reason"):
            raise ValueError(f"{path}: {rid}: every correction needs a reason")
    return data
