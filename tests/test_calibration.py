import json

import pytest

from ragbench.cli import main
from ragbench.faithfulness import (
    calibration,
    cohen_kappa,
    load_answers,
    score_answers,
    spearman,
    wilson_interval,
)
from ragbench.judges import TokenOverlap

FIXTURE = "tests/fixtures/faithfulness/answers.jsonl"


def test_cohen_kappa_known_values():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    # 2x2 table a=20 b=5 c=10 d=15: po=0.7, pe=0.5, kappa=0.4.
    a = [1] * 20 + [1] * 5 + [0] * 10 + [0] * 15
    b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    # Both raters say the same single class: chance agreement is total, kappa undefined.
    assert cohen_kappa([1, 1, 1], [1, 1, 1]) is None
    with pytest.raises(ValueError):
        cohen_kappa([1], [1, 0])


def test_spearman_matches_scipy_with_ties():
    x = [0.1, 0.4, 0.4, 0.9, 1.0, 1.0, 0.0, 0.3]
    y = [0, 1, 0, 1, 1, 1, 0, 0]
    # scipy.stats.spearmanr(x, y).statistic
    assert spearman(x, y) == pytest.approx(0.8282364455613491)
    assert spearman([1, 1, 1], [0, 1, 0]) is None


def test_wilson_interval_known_values():
    low, high = wilson_interval(0, 10)
    assert low == 0.0 and high == pytest.approx(0.2775, abs=1e-4)
    low, high = wilson_interval(5, 10)
    assert (low, high) == pytest.approx((0.2366, 0.7634), abs=1e-4)
    with pytest.raises(ValueError):
        wilson_interval(3, 2)


def _row(label, supports):
    return {
        "label": label,
        "faithfulness": sum(s >= 0.5 for s in supports) / len(supports),
        "claims": [{"text": "c", "support": s} for s in supports],
    }


def test_calibration_rates_and_threshold():
    rows = [
        _row(1, [0.9, 0.8]),  # faithful, passed
        _row(1, [0.9, 0.4]),  # faithful, failed at 0.5, passed at 0.3
        _row(0, [0.6, 0.7]),  # unfaithful, passed: a false pass
        _row(0, [0.1, 0.9]),  # unfaithful, failed
        {"label": 1, "faithfulness": None, "claims": []},  # no claims: left out
    ]
    c = calibration(rows)
    assert c["labelled"] == 4 and c["faithful"] == 2
    assert c["false_pass"]["count"] == 1 and c["false_pass"]["of"] == 2
    assert c["false_pass"]["rate"] == 0.5
    assert c["false_fail"]["count"] == 1 and c["false_fail"]["rate"] == 0.5
    assert c["kappa"] == 0.0
    lo, hi = wilson_interval(1, 2)
    assert c["false_pass"]["ci"] == [round(lo, 4), round(hi, 4)]

    looser = calibration(rows, threshold=0.3)
    assert looser["false_fail"]["count"] == 0
    stricter = calibration(rows, threshold=0.65)
    assert stricter["false_pass"]["count"] == 0
    with pytest.raises(ValueError):
        calibration(rows, threshold=2)
    with pytest.raises(ValueError, match="faithful and one unfaithful"):
        calibration([r for r in rows if r["label"] == 1])


def test_runs_report_calibration_in_agreement():
    result = score_answers(TokenOverlap(), load_answers(FIXTURE), rounds=50)
    a = result.agreement
    assert {"kappa", "spearman", "false_pass", "false_fail"} <= set(a)
    assert a == a | calibration(result.answers)


def test_cli_calibrate(tmp_path, capsys):
    out = tmp_path / "r.json"
    assert main(["faithfulness", "--answers", FIXTURE, "--out", str(out), "--quiet"]) == 0
    assert "calibration: kappa" in capsys.readouterr().out
    cal = tmp_path / "cal.json"
    assert main(["calibrate", str(out), "--threshold", "0.9", "--out", str(cal)]) == 0
    printed = capsys.readouterr().out
    assert "claim threshold 0.9" in printed and "false-pass rate" in printed
    (row,) = json.loads(cal.read_text())
    assert row["threshold"] == 0.9
    assert (
        row["false_pass"] == calibration(json.loads(out.read_text())["answers"], 0.9)["false_pass"]
    )


def test_cli_calibrate_rejects_other_files(tmp_path, capsys):
    other = tmp_path / "about.json"
    other.write_text("{}")
    assert main(["calibrate", str(other)]) != 0
    assert "not a `ragbench faithfulness` result file" in capsys.readouterr().err
