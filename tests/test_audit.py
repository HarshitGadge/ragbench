import json

import pytest

from ragbench import audit
from ragbench.cli import main
from ragbench.datasets import Dataset, Document


def _dataset(corpus, queries, qrels):
    return Dataset(
        "toy",
        {d: Document(d, "", text) for d, text in corpus.items()},
        queries,
        qrels,
    )


def _checks(findings):
    return sorted((f.item, f.check, f.flaw) for f in findings)


def test_clean_dataset_has_no_findings():
    ds = _dataset(
        {"d1": "cats purr", "d2": "dogs bark"}, {"q1": "why cats purr"}, {"q1": {"d1": 1}}
    )
    assert audit.audit_beir(ds) == []


def test_missing_and_self_judged_documents_are_critical():
    ds = _dataset(
        {"q1": "the query doc", "d1": "a"}, {"q1": "question"}, {"q1": {"gone": 1, "q1": 1}}
    )
    found = {f.check: f for f in audit.audit_beir(ds)}
    assert found["missing-relevant-doc"].evidence == {"missing": ["gone"]}
    assert found["missing-relevant-doc"].severity == "critical"
    assert found["self-judged"].flaw == "B3d"
    # Scoring identical ids makes the self judgement reachable again.
    assert "self-judged" not in {f.check for f in audit.audit_beir(ds, ignore_identical_ids=False)}


def test_unjudged_copy_of_relevant_document():
    ds = _dataset(
        {"d1": "Vitamin D  and bones", "d2": "vitamin d and bones", "d3": "other"},
        {"q1": "vitamin d"},
        {"q1": {"d1": 1}},
    )
    (f,) = audit.audit_beir(ds)
    assert (f.check, f.flaw, f.severity) == ("unjudged-copy", "B3b", "high")
    assert f.evidence == {"copies": {"d1": ["d2"]}}


def test_copy_judged_relevant_too_is_not_flagged():
    ds = _dataset({"d1": "same", "d2": "same"}, {"q1": "x"}, {"q1": {"d1": 1, "d2": 1}})
    assert audit.audit_beir(ds) == []


def test_query_copied_into_corpus_under_another_id():
    corpus = {"q1": "my argument text", "q1-dup": "My argument  text", "d1": "counter"}
    ds = _dataset(corpus, {"q1": "my argument text"}, {"q1": {"d1": 1}})
    (f,) = audit.audit_beir(ds)
    assert (f.check, f.flaw) == ("query-in-corpus", "B6")
    assert f.evidence == {"copies": ["q1-dup"], "judged_relevant": []}

    ds = _dataset(corpus, {"q1": "my argument text"}, {"q1": {"q1-dup": 1}})
    found = {f.check: f for f in audit.audit_beir(ds)}
    assert found["query-in-corpus"].flaw == "B4c"


def test_query_matching_only_a_documents_body_counts_as_a_copy():
    ds = Dataset(
        "toy",
        {"d9": Document("d9", "A title", "the claim"), "d1": Document("d1", "", "x")},
        {"q1": "The claim"},
        {"q1": {"d1": 1}},
    )
    assert _checks(audit.audit_beir(ds)) == [("q1", "query-in-corpus", "B6")]


def test_duplicate_queries_with_different_judgements():
    ds = _dataset(
        {"d1": "a", "d2": "b"},
        {"q1": "Same text", "q2": "same  text", "q3": "other"},
        {"q1": {"d1": 1}, "q2": {"d2": 1}, "q3": {"d1": 1}},
    )
    assert _checks(audit.audit_beir(ds)) == [
        ("q1", "duplicate-query", "B1b"),
        ("q2", "duplicate-query", "B1b"),
    ]
    same = _dataset({"d1": "a"}, {"q1": "t", "q2": "t"}, {"q1": {"d1": 1}, "q2": {"d1": 1}})
    assert audit.audit_beir(same) == []


def test_empty_query_and_empty_relevant_document():
    ds = _dataset({"d1": "  "}, {"q1": " "}, {"q1": {"d1": 1}})
    assert {f.check for f in audit.audit_beir(ds)} == {"empty-query", "empty-relevant-doc"}


@pytest.mark.parametrize(
    "answer, sources, expected",
    [
        ("Bake for 30 minutes.", ["Bake for thirty minutes."], []),
        ("Bake for 30 minutes.", ["Bake for 20 minutes."], ["30"]),
        ("It costs $1,200.50 now.", ["price: 1200.5"], []),
        ("Steps:\n10. Rinse\n11. Dry", ["rinse and dry"], []),
        ("As passage 12 says, rinse.", ["rinse"], []),
        ("Use 3 cups.", ["use cups"], []),  # single digits are ignored
        ("Done at 160F.", ["cook to 160F"], []),
        ("It was 79 degrees Fahrenheit (26 degrees Celsius).", ["79 degrees"], []),
        ("Heat to 350°F (175°C).", ["350 F"], []),
        ("January is 43 degrees Fahrenheit (4 degrees Celsius).", ["low is 43"], ["4"]),
        ("It can drop to minus 20 °C (4 °F).", ["minus 20 °C (4 °F)"], []),  # as the source says
        ("The 2006 model.", [], ["2006"]),
    ],
)
def test_unsupported_numbers(answer, sources, expected):
    assert audit.unsupported_numbers(answer, sources) == expected


def _rows():
    return [
        {
            "id": "a1",
            "question": "q",
            "contexts": ["It takes 15 minutes."],
            "answer": "It takes 30 minutes.",
            "label": 1,
        },
        {
            "id": "a2",
            "question": "q",
            "contexts": ["It takes 15 minutes."],
            "answer": "It takes 15 minutes.",
            "label": 1,
        },
        {
            "id": "a3",
            "question": "q",
            "contexts": ["It takes 15 minutes."],
            "answer": "It takes 15 minutes.",
            "label": 0,
        },
        {
            "id": "a4",
            "question": "q",
            "contexts": ["Red wine can stain glasses overnight."],
            "answer": "Red wine can stain glasses overnight (passage 3).",
            "label": 0,
        },
        {"id": "a5", "question": "q", "contexts": ["x"], "answer": "", "label": 1},
    ]


def test_audit_answers():
    spans = {"a3": ["It takes"], "a4": ["Red wine can stain glasses overnight (passage 3)."]}
    assert _checks(audit.audit_answers(_rows(), "toy", spans)) == [
        ("a1", "faithful-label-unstated-number", "B3d"),
        ("a2", "duplicate-answer-label", "B1b"),
        ("a3", "duplicate-answer-label", "B1b"),
        ("a4", "unfaithful-label-verbatim-span", "B3d"),
        ("a5", "empty-answer-or-context", "B1d"),
    ]


def test_finding_ids_are_stable():
    a = audit.Finding("d", "q1", "self-judged", "B3d", "x", {"doc": "q1"})
    b = audit.Finding("d", "q1", "self-judged", "B3d", "other words", {"doc": "q1"})
    assert a.id == b.id and a.id.startswith("self-judged:q1:")


def test_summary_counts_only_upheld_serious_flaws():
    findings = audit.audit_answers(_rows(), "toy", {"a4": ["Red wine can stain glasses overnight"]})
    by_item = {f.item: f.id for f in findings}
    reviews = {
        by_item["a1"]: {"verdict": "upheld", "note": "n"},
        by_item["a4"]: {"verdict": "upheld", "flaw": "B1a", "note": "citation only"},
        by_item["a5"]: {"verdict": "rejected", "note": "n"},
    }
    s = audit.summarize(findings, 5, reviews)
    assert (s["flagged_items"], s["upheld_items"], s["serious_items"]) == (5, 2, 1)
    assert s["unreviewed"] == 2
    assert s["by_check"]["empty-answer-or-context"] == {"flagged": 1, "upheld": 0, "rejected": 1}


def test_load_reviews_rejects_bad_verdicts(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"x": {"verdict": "maybe"}}))
    with pytest.raises(ValueError, match="verdict"):
        audit.load_reviews(path)
    path.write_text(json.dumps({"x": {"verdict": "upheld", "flaw": "Z9"}}))
    with pytest.raises(ValueError, match="flaw"):
        audit.load_reviews(path)
    assert audit.load_reviews(tmp_path / "none.json") == {}


def test_relabel_checks_the_old_label(tmp_path):
    rows = [{"id": "a", "label": 1}, {"id": "b", "label": 0}]
    fixes = {"a": {"from": 1, "to": 0, "reason": "r"}}
    assert audit.relabel(rows, fixes) == [{"id": "a", "label": 0}, {"id": "b", "label": 0}]
    assert rows[0]["label"] == 1  # input untouched
    with pytest.raises(ValueError, match="expects label 0"):
        audit.relabel(rows, {"a": {"from": 0, "to": 1, "reason": "r"}})
    with pytest.raises(ValueError, match="not in the rows"):
        audit.relabel(rows, {"zz": {"from": 1, "to": 0, "reason": "r"}})
    path = tmp_path / "c.json"
    path.write_text(json.dumps({"a": {"from": 1, "to": 1, "reason": "r"}}))
    with pytest.raises(ValueError, match="different labels"):
        audit.load_corrections(path)
    path.write_text(json.dumps({"a": {"from": 1, "to": 0}}))
    with pytest.raises(ValueError, match="reason"):
        audit.load_corrections(path)


def test_ragtruth_spans(tmp_path):
    path = tmp_path / "response.jsonl"
    rows = [
        {"id": "7", "labels": [{"text": "span one"}, {"text": "two"}]},
        {"id": "8", "labels": []},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    assert audit.ragtruth_spans(path) == {"ragtruth-7": ["span one", "two"]}


def test_cli_audit_beir(tmp_path, capsys):
    out = tmp_path / "a.json"
    assert main(["audit", "--data", "tests/fixtures/tiny", "--out", str(out)]) == 0
    result = json.loads(out.read_text())
    assert result["dataset"] == "tiny"
    assert result["summary"]["items"] == 3
    assert result["meta"]["command"].startswith("ragbench audit")
    assert "tiny: 3 items, 0 flagged" in capsys.readouterr().out


def test_cli_audit_answers_with_reviews(tmp_path, capsys):
    answers = tmp_path / "answers.jsonl"
    answers.write_text("\n".join(json.dumps(r) for r in _rows()) + "\n")
    first = tmp_path / "first.json"
    assert main(["audit", "--answers", str(answers), "--name", "toy", "--out", str(first)]) == 0
    ids = [f["id"] for f in json.loads(first.read_text())["findings"]]
    reviews = tmp_path / "reviews.json"
    reviews.write_text(json.dumps({ids[0]: {"verdict": "upheld", "note": "n"}}))
    out = tmp_path / "a.json"
    assert (
        main(
            [
                "audit",
                "--answers",
                str(answers),
                "--name",
                "toy",
                "--reviews",
                str(reviews),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    result = json.loads(out.read_text())
    assert result["findings"][0]["review"]["verdict"] == "upheld"
    assert result["summary"]["upheld_items"] == 1
    assert "[B3d critical, upheld]" in capsys.readouterr().out


def test_cli_audit_needs_one_source(capsys):
    assert main(["audit"]) != 0
    assert "either --data" in capsys.readouterr().err


def test_cli_calibrate_with_corrections(tmp_path, capsys):
    result = {
        "name": "j",
        "threshold": 0.5,
        "answers": [
            {
                "id": "a",
                "label": 1,
                "faithfulness": 0.5,
                "claims": [{"support": 0.2}, {"support": 0.9}],
            },
            {"id": "b", "label": 1, "faithfulness": 1.0, "claims": [{"support": 0.9}]},
            {"id": "c", "label": 0, "faithfulness": 0.0, "claims": [{"support": 0.1}]},
        ],
    }
    path = tmp_path / "r.json"
    path.write_text(json.dumps(result))
    fixes = tmp_path / "c.json"
    fixes.write_text(json.dumps({"a": {"from": 1, "to": 0, "reason": "unsupported"}}))
    out = tmp_path / "cal.json"
    assert main(["calibrate", str(path), "--corrections", str(fixes), "--out", str(out)]) == 0
    (row,) = json.loads(out.read_text())
    assert row["faithful"] == 1 and row["false_fail"]["count"] == 0
    assert "labels corrected by" in capsys.readouterr().out


def test_duplicate_queries_whose_relevant_documents_are_copies_are_not_contradictions():
    ds = _dataset(
        {"d1": "the counter", "d2": "the counter", "d3": "other"},
        {"q1": "claim", "q2": "claim"},
        {"q1": {"d1": 1}, "q2": {"d2": 1}},
    )
    assert _checks(audit.audit_beir(ds)) == [
        ("q1", "unjudged-copy", "B3b"),
        ("q2", "unjudged-copy", "B3b"),
    ]
