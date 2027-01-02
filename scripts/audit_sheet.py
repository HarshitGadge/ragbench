"""Print a review sheet for an audit: each finding with the texts a reviewer needs.

    python scripts/audit_sheet.py results/audit/scifact/audit.json --data data/scifact
    python scripts/audit_sheet.py results/audit/ragtruth-qa/audit.json \
        --answers data/ragtruth-qa/answers.jsonl

Reviewers read the sheet and record a verdict for each finding id in audit/reviews.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ragbench.audit import read_answer_rows
from ragbench.datasets import load_beir


def _cut(text: str, n: int = 500) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n] + " ..."


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("audit", type=Path)
    parser.add_argument("--data", type=Path, default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--answers", type=Path, default=None)
    args = parser.parse_args(argv)
    result = json.loads(args.audit.read_text(encoding="utf-8"))
    dataset = load_beir(args.data, args.split) if args.data else None
    answers = {str(r["id"]): r for r in read_answer_rows(args.answers)} if args.answers else {}

    print(f"# Review sheet: {result['dataset']}\n")
    for f in result["findings"]:
        verdict = f.get("review", {}).get("verdict", "unreviewed")
        print(f"## {f['id']} ({f['flaw']}, {f['severity']}, {verdict})\n\n{f['detail']}\n")
        print(f"Evidence: `{json.dumps(f['evidence'], ensure_ascii=False)}`\n")
        if dataset is not None:
            print(f"- Query {f['item']}: {_cut(dataset.queries.get(f['item'], ''))}")
            for doc_id, grade in sorted(dataset.qrels.get(f["item"], {}).items()):
                doc = dataset.corpus.get(doc_id)
                print(f"- Judged {doc_id} (grade {grade}): {_cut(doc.text) if doc else 'MISSING'}")
            ids = set()
            for value in f["evidence"].values():
                if isinstance(value, dict):
                    for v in value.values():
                        ids.update(v)
                elif isinstance(value, list):
                    ids.update(value)
            for doc_id in sorted(ids - set(dataset.qrels.get(f["item"], {}))):
                doc = dataset.corpus.get(doc_id)
                if doc is not None:
                    print(f"- Other {doc_id}: {_cut(doc.text)}")
        row = answers.get(f["item"])
        if row is not None:
            print(f"- Label: {row.get('label')}\n- Question: {row.get('question')}")
            print(f"- Answer: {_cut(row['answer'], 2000)}")
            for i, c in enumerate(row["contexts"], 1):
                print(f"- Passage {i}: {_cut(c, 2000)}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
