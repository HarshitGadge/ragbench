import json
from pathlib import Path

import pytest

from ragbench.cli import main
from ragbench.regress import Scores, regressions
from ragbench.retrievers import BM25
from ragbench.runner import evaluate

ROOT = Path(__file__).resolve().parent.parent


def _scores(name, scores, kind="retrieval", rule=None):
    return Scores(name, kind, scores, rule or {"dataset": "d"}, {"file": f"{name}.json"})


def test_a_question_fixed_and_another_broken_is_one_regression():
    a = _scores("v1", {"q1": 1.0, "q2": 0.0, "q3": 1.0})
    b = _scores("v2", {"q1": 1.0, "q2": 1.0, "q3": 0.0})
    r = regressions([a, b], pass_at=0.5)
    (step,) = r.steps
    assert (step.passed_before, step.passed_after, step.broke, step.fixed) == (2, 2, 1, 1)
    assert step.mean_after == pytest.approx(step.mean_before)  # the mean can't see it
    assert [x.id for x in r.regressions] == ["q3"]
    assert r.regressions[0].last_passed_in == "v1"
    assert r.regressions[0].history == {"v1": 1.0, "v2": 0.0}


def test_a_question_broken_two_changes_ago_is_still_listed():
    v1 = _scores("v1", {"q1": 1.0, "q2": 1.0})
    v2 = _scores("v2", {"q1": 0.0, "q2": 1.0})
    v3 = _scores("v3", {"q1": 0.0, "q2": 0.0})
    r = regressions([v1, v2, v3], pass_at=0.5)
    # Newest breakage first: q2 broke in the last change, q1 a change earlier.
    assert [(x.id, x.last_passed_in) for x in r.regressions] == [("q2", "v2"), ("q1", "v1")]
    assert [x.id for x in r.broke_last_step] == ["q2"]
    assert [x.id for x in r.still_broken] == ["q1"]
    assert r.as_dict()["latest"] == {
        "run": "v3",
        "queries": 2,
        "passed": 0,
        "new_queries": 0,
        "regressions": 2,
        "broke_last_step": 1,
        "still_broken": 1,
    }


def test_a_question_that_recovers_is_not_a_regression():
    v1 = _scores("v1", {"q1": 1.0})
    v2 = _scores("v2", {"q1": 0.0})
    v3 = _scores("v3", {"q1": 1.0})
    r = regressions([v1, v2, v3], pass_at=0.5)
    assert r.regressions == []
    assert [(s.broke, s.fixed) for s in r.steps] == [(1, 0), (0, 1)]


def test_questions_that_never_passed_are_not_regressions():
    r = regressions([_scores("a", {"q": 0.2}), _scores("b", {"q": 0.1})], pass_at=0.5)
    assert r.regressions == []


def test_pass_at_is_inclusive():
    r = regressions([_scores("a", {"q": 0.5}), _scores("b", {"q": 0.49})], pass_at=0.5)
    assert [x.id for x in r.regressions] == ["q"]


def test_questions_can_be_added_over_time():
    v1 = _scores("v1", {"q1": 1.0})
    v2 = _scores("v2", {"q1": 1.0, "q2": 1.0})
    v3 = _scores("v3", {"q1": 1.0, "q2": 0.0, "q3": 0.0})
    r = regressions([v1, v2, v3], pass_at=0.5)
    # q2 joined in v2 and broke in v3; q3 is new in v3, so it has no history to break.
    assert [x.id for x in r.regressions] == ["q2"]
    assert r.regressions[0].history == {"v2": 1.0, "v3": 0.0}
    assert r.new_queries == 1
    assert [s.queries for s in r.steps] == [1, 2]


def test_needs_two_runs_with_unique_names():
    with pytest.raises(ValueError, match="at least two"):
        regressions([_scores("a", {"q": 1.0})], pass_at=0.5)
    with pytest.raises(ValueError, match="unique"):
        regressions([_scores("a", {"q": 1.0}), _scores("a", {"q": 0.0})], pass_at=0.5)


def test_runs_judged_by_another_rule_are_refused():
    a = _scores("a", {"q": 1.0}, rule={"dataset": "d", "depth": 100})
    b = _scores("b", {"q": 0.0}, rule={"dataset": "d", "depth": 10})
    with pytest.raises(ValueError, match="depth"):
        regressions([a, b], pass_at=0.5)
    c = _scores("c", {"q": 0.0}, kind="faithfulness", rule={"dataset": "d", "depth": 100})
    with pytest.raises(ValueError, match="mix"):
        regressions([a, c], pass_at=0.5)


def test_runs_sharing_no_questions_are_refused():
    with pytest.raises(ValueError, match="share no questions"):
        regressions([_scores("a", {"q1": 1.0}), _scores("b", {"q2": 1.0})], pass_at=0.5)


@pytest.fixture
def run_files(tiny, tmp_path):
    good = evaluate(BM25(), tiny, name="bm25", bootstrap_rounds=50)
    worse = evaluate(BM25(k1=0.0, b=0.0), tiny, name="bm25-flat", bootstrap_rounds=50)
    # A third run where every question that passed in bm25 fails: a guaranteed regression.
    broken = evaluate(BM25(), tiny, name="broken", bootstrap_rounds=50)
    broken.per_query = {m: dict.fromkeys(s, 0.0) for m, s in broken.per_query.items()}
    paths = []
    for run in (good, worse, broken):
        paths.append(str(run.save(tmp_path / f"{run.name}.json")))
    return paths, good


def test_loads_retrieval_results(run_files):
    paths, good = run_files
    s = Scores.load(paths[0], "mrr@10")
    assert s.kind == "retrieval"
    assert s.scores == good.per_query["mrr@10"]
    assert s.rule["dataset"] == "tiny" and s.rule["depth"] == 100
    with pytest.raises(KeyError, match="recall@5"):
        Scores.load(paths[0], "recall@5")


def test_cli_reports_and_gates(run_files, tmp_path, capsys):
    paths, good = run_files
    passing = sum(v >= 0.1 for v in good.per_query["mrr@10"].values())
    assert passing > 0
    out, summary = tmp_path / "regress.json", tmp_path / "summary.md"
    args = ["regress", *paths, "--metric", "mrr@10", "--pass-at", "0.1", "--summary", str(summary)]

    assert main([*args, "--out", str(out)]) == 0  # report only, without --max-regressions
    text = capsys.readouterr().out
    assert f"{passing} passed in an earlier run and fail now" in text

    data = json.loads(out.read_text())
    assert data["schema"] == "ragbench.regress/1"
    assert data["runs"] == ["bm25", "bm25-flat", "broken"]
    assert data["latest"]["regressions"] == passing
    assert data["meta"]["command"].startswith("ragbench ")
    assert [s["run"] for s in data["sources"]] == data["runs"]
    assert "regressions in broken" in summary.read_text()

    assert main([*args, "--max-regressions", str(passing)]) == 0
    assert main([*args, "--max-regressions", str(passing - 1)]) == 1
    assert "FAIL" in capsys.readouterr().out
    assert main([*args, "--max-regressions", "-1"]) == 2


def test_cli_refuses_a_single_run(run_files, capsys):
    paths, _ = run_files
    assert main(["regress", paths[0], "--pass-at", "0.5"]) == 2
    assert "at least two runs" in capsys.readouterr().err


def _faithfulness_file(path, judge, scores):
    answers = [{"id": k, "faithfulness": v, "claims": []} for k, v in scores.items()]
    data = {
        "schema": "ragbench.faithfulness/1",
        "name": path.stem,
        "judge": judge,
        "params": {},
        "threshold": 0.5,
        "summary": {},
        "agreement": None,
        "meta": {"ragbench": "test"},
        "answers": answers,
    }
    path.write_text(json.dumps(data))
    return str(path)


def test_faithfulness_results_compare_answers_by_id(tmp_path):
    judge = "ragbench.judges:TokenOverlap"
    v1 = _faithfulness_file(tmp_path / "v1.json", judge, {"a": 1.0, "b": 1.0, "c": None})
    v2 = _faithfulness_file(tmp_path / "v2.json", judge, {"a": 1.0, "b": 0.5, "c": 1.0})
    r = regressions([Scores.load(v1), Scores.load(v2)], pass_at=1.0)
    assert r.kind == "faithfulness" and r.metric == "faithfulness"
    assert [x.id for x in r.regressions] == ["b"]
    assert r.new_queries == 1  # c had no claim to score in v1


def test_faithfulness_results_need_the_same_judge(tmp_path):
    v1 = _faithfulness_file(tmp_path / "v1.json", "ragbench.judges:TokenOverlap", {"a": 1.0})
    v2 = _faithfulness_file(tmp_path / "v2.json", "ragbench.judges:NLI", {"a": 0.0})
    with pytest.raises(ValueError, match="judge"):
        regressions([Scores.load(v1), Scores.load(v2)], pass_at=1.0)


def test_other_files_are_refused(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"schema": 99}))
    with pytest.raises(ValueError, match="not a ragbench"):
        Scores.load(path)


def test_committed_regression_results_match_the_benchmark_results(monkeypatch):
    """results/regressions/ must agree with the result files it was computed from."""
    monkeypatch.chdir(ROOT)  # the files record paths relative to the repository
    files = sorted((ROOT / "results" / "regressions").glob("*/*.json"))
    assert files
    for path in files:
        data = json.loads(path.read_text())
        runs = [Scores.load(s["file"], data["metric"]) for s in data["sources"]]
        fresh = regressions(runs, pass_at=data["pass_at"], metric=data["metric"]).as_dict()
        assert {k: v for k, v in data.items() if k != "meta"} == fresh, path
