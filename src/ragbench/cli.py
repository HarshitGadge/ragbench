"""``ragbench`` command line: run, compare, gate, regress, report, faithfulness, calibrate,
audit."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from pathlib import Path

from ragbench import __version__, audit, ragtruth
from ragbench.compare import compare_runs
from ragbench.datasets import load_beir
from ragbench.download import KNOWN, download
from ragbench.faithfulness import (
    FaithfulnessResult,
    calibration,
    load_answers,
    load_judge,
    merge_results,
    score_answers,
    shard,
)
from ragbench.gate import MODES, gate
from ragbench.regress import Scores, regressions
from ragbench.report import DEFAULT_METRICS, markdown_table
from ragbench.retriever import load_retriever, parse_params
from ragbench.runner import RunResult, environment, evaluate


def _cmd_download(args: argparse.Namespace) -> int:
    if args.name == ragtruth.NAME:
        out = ragtruth.build(args.dest)
        print((out.parent / "about.json").read_text(encoding="utf-8").strip())
        return 0
    folder = download(args.name, args.dest, url=args.url, source=args.source, split=args.split)
    print(json.dumps(load_beir(folder, args.split).summary()))
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    if args.data is None:
        for name, about in KNOWN.items():
            print(f"{name:<12} {about}")
        print(f"{ragtruth.NAME:<12} {ragtruth.ABOUT}")
        return 0
    print(json.dumps(load_beir(args.data, args.split).summary(), indent=2))
    return 0


def _recall_ks(values: list[str] | None) -> tuple[int, ...]:
    """``--recall-k 5 --recall-k 10`` or ``--recall-k 5,10``; default 10 and 100."""
    if not values:
        return (10, 100)
    ks: set[int] = set()
    for value in values:
        for part in value.split(","):
            part = part.strip()
            if not part:
                continue
            try:
                k = int(part)
            except ValueError:
                raise ValueError(f"--recall-k takes whole numbers, not {part!r}") from None
            if k < 1:
                raise ValueError(f"--recall-k must be at least 1, not {k}")
            ks.add(k)
    if not ks:
        raise ValueError("--recall-k needs at least one cutoff")
    return tuple(sorted(ks))


def _cmd_run(args: argparse.Namespace) -> int:
    recall_ks = _recall_ks(args.recall_k)
    dataset = load_beir(args.data, args.split)
    params = parse_params(args.param)
    retriever = load_retriever(args.retriever, params)
    name = args.name or args.retriever.rpartition(":")[2]

    def progress(i: int, n: int) -> None:
        if not args.quiet and (i == n or i % 100 == 0):
            print(f"  {i}/{n} queries", file=sys.stderr, flush=True)

    result = evaluate(
        retriever,
        dataset,
        name=name,
        depth=args.depth,
        recall_ks=recall_ks,
        limit=args.limit,
        bootstrap_rounds=args.rounds,
        seed=args.seed,
        progress=progress,
        ignore_identical_ids=not args.keep_identical_ids,
        meta={
            "retriever": args.retriever,
            "params": params,
            "command": "ragbench " + shlex.join(args.argv),
        },
    )
    out = Path(args.out) if args.out else Path("results") / f"{dataset.name}__{name}.json"
    result.save(out)
    print(markdown_table([result]), end="")
    print(f"wrote {out}", file=sys.stderr)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    base, cand = RunResult.load(args.baseline), RunResult.load(args.candidate)
    metrics = args.metric or ["ndcg@10"]
    rows = [compare_runs(base, cand, m, rounds=args.rounds, seed=args.seed) for m in metrics]
    if args.json:
        print(json.dumps([r.as_dict() for r in rows], indent=2))
        return 0
    for r in rows:
        flag = "significant" if r.significant else "not significant"
        print(
            f"{r.metric}: {r.baseline} {r.baseline_mean:.4f} -> "
            f"{r.candidate} {r.candidate_mean:.4f}, "
            f"diff {r.diff.mean:+.4f} (95% CI {r.diff.low:+.4f} to {r.diff.high:+.4f}, "
            f"{r.queries} queries, {flag})"
        )
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    base, cand = RunResult.load(args.baseline), RunResult.load(args.candidate)
    result = gate(
        base,
        cand,
        metrics=args.metric or ["ndcg@10"],
        max_drop=args.max_drop,
        mode=args.mode,
        rounds=args.rounds,
        seed=args.seed,
    )
    for check in result.checks:
        print(check.line())
    summary = args.summary or os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(result.markdown())
    return 0 if result.passed else 1


def _cmd_regress(args: argparse.Namespace) -> int:
    if args.max_regressions is not None and args.max_regressions < 0:
        raise ValueError("--max-regressions can't be negative")
    runs = [Scores.load(p, args.metric) for p in args.runs]
    result = regressions(runs, pass_at=args.pass_at, metric=args.metric)
    for line in result.lines(show=args.show):
        print(line)
    if args.out:
        result.save(
            args.out,
            meta={"ragbench": __version__, "command": "ragbench " + shlex.join(args.argv)},
        )
        print(f"wrote {args.out}", file=sys.stderr)
    summary = args.summary or os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(result.markdown())
    if args.max_regressions is not None and len(result.regressions) > args.max_regressions:
        print(
            f"FAIL: {len(result.regressions)} regressions, more than the "
            f"{args.max_regressions} allowed"
        )
        return 1
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    runs = [RunResult.load(p) for p in args.results]
    runs.sort(key=lambda r: (r.dataset.get("name", ""), r.name))
    print(markdown_table(runs, args.metric or DEFAULT_METRICS), end="")
    return 0


def _cmd_faithfulness(args: argparse.Namespace) -> int:
    records = load_answers(args.answers)
    meta: dict = {"answers_file": str(args.answers), "command": "ragbench " + shlex.join(args.argv)}
    if args.shard:
        total = len(records)
        records = shard(records, args.shard)
        meta |= {"shard": args.shard.strip(), "answers_total": total}
        if not args.quiet:
            print(f"shard {args.shard}: {len(records)} of {total} answers", file=sys.stderr)
    params = parse_params(args.param)
    judge = load_judge(args.judge, params)

    started = time.monotonic()

    def progress(i: int, n: int) -> None:
        if not args.quiet and (i == n or i % 25 == 0):
            elapsed = time.monotonic() - started
            print(f"  {i}/{n} answers, {elapsed:.0f}s", file=sys.stderr, flush=True)

    result = score_answers(
        judge,
        records,
        judge_spec=args.judge,
        params=params,
        name=args.name or "",
        threshold=args.threshold,
        rounds=args.rounds,
        seed=args.seed,
        progress=progress,
        meta=meta,
    )
    _print_faithfulness(result)
    if args.out:
        result.save(args.out)
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


def _cmd_faithfulness_merge(args: argparse.Namespace) -> int:
    shards = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.shards]
    result = merge_results(
        shards,
        rounds=args.rounds,
        seed=args.seed,
        meta={"command": "ragbench " + shlex.join(args.argv)},
    )
    _print_faithfulness(result)
    result.save(args.out)
    print(f"wrote {args.out}", file=sys.stderr)
    return 0


def _print_faithfulness(result: FaithfulnessResult) -> None:
    s = result.summary
    f = s["faithfulness"]
    print(
        f"faithfulness {f['mean']:.4f} (95% CI {f['ci'][0]:.4f} to {f['ci'][1]:.4f}), "
        f"{s['scored']} answers, {s['claims']} claims, judge {result.name}, "
        f"threshold {result.threshold}"
    )
    if s["no_claims"]:
        print(f"{s['no_claims']} answers had no claim to score and were left out")
    if result.agreement:
        a = result.agreement
        print(
            f"agreement with {a['labelled']} human labels: ROC AUC {a['auc_faithfulness']:.4f} "
            f"(mean support {a['auc_mean_support']:.4f}), "
            f"accuracy {a['accuracy_all_supported']:.4f} calling an answer faithful when every "
            "claim is supported"
        )
        if "kappa" in a:
            _print_calibration(a)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _print_calibration(c: dict) -> None:
    fp, ff = c["false_pass"], c["false_fail"]
    print(
        f"calibration: kappa {_fmt(c['kappa'])}, Spearman {_fmt(c['spearman'])}, "
        f"false-pass rate {fp['rate']:.4f} ({fp['count']} of {fp['of']} unfaithful answers "
        f"passed, 95% CI {fp['ci'][0]:.4f} to {fp['ci'][1]:.4f}), "
        f"false-fail rate {ff['rate']:.4f} ({ff['count']} of {ff['of']} faithful answers "
        f"failed, 95% CI {ff['ci'][0]:.4f} to {ff['ci'][1]:.4f})"
    )


def _cmd_calibrate(args: argparse.Namespace) -> int:
    rows = []
    for path in args.results:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("answers"), list):
            raise ValueError(f"{path} is not a `ragbench faithfulness` result file")
        threshold = data.get("threshold") if args.threshold is None else args.threshold
        answers = data["answers"]
        if args.corrections:
            answers = audit.relabel(answers, audit.load_corrections(args.corrections))
        c = calibration(answers, threshold=args.threshold)
        note = f", labels corrected by {args.corrections}" if args.corrections else ""
        print(f"{path}: judge {data.get('name')}, claim threshold {threshold}{note}")
        _print_calibration(c)
        rows.append({"file": str(path), "name": data.get("name"), "threshold": threshold} | c)
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    if (args.data is None) == (args.answers is None):
        raise ValueError("give either --data (a BEIR folder) or --answers (an answers file)")
    reviews = audit.load_reviews(args.reviews)
    if args.data is not None:
        dataset = load_beir(args.data, args.split)
        name = args.name or dataset.name
        dataset.name = name
        findings = audit.audit_beir(dataset, ignore_identical_ids=not args.keep_identical_ids)
        items = len(dataset.qrels)
    else:
        rows = audit.read_answer_rows(args.answers)
        name = args.name or args.answers.parent.name
        spans = audit.ragtruth_spans(args.spans) if args.spans else None
        findings = audit.audit_answers(rows, name, spans)
        items = len(rows)
    meta = environment() | {"command": "ragbench " + shlex.join(args.argv)}
    result = audit.report(name, findings, items, reviews, meta)
    s = result["summary"]
    print(
        f"{name}: {items} items, {s['flagged_items']} flagged, {s['upheld_items']} upheld on "
        f"review, {s['serious_items']} with a serious flaw, {s['unreviewed']} findings unreviewed"
    )
    for check, counts in s["by_check"].items():
        print(
            f"  {check}: {counts['flagged']} flagged, {counts['upheld']} upheld, "
            f"{counts['rejected']} rejected"
        )
    for f in result["findings"][: args.show]:
        verdict = f.get("review", {}).get("verdict", "unreviewed")
        print(f"  [{f['flaw']} {f['severity']}, {verdict}] {f['id']}: {f['detail']}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.out}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ragbench", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"ragbench {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("download", help="download a BEIR dataset, or ragtruth-qa")
    p.add_argument(
        "name", help="BEIR dataset name, e.g. scifact, or ragtruth-qa (see `ragbench info`)"
    )
    p.add_argument("--dest", default="data")
    p.add_argument("--split", default="test")
    p.add_argument("--url", default=None, help="override the archive URL")
    p.add_argument("--source", choices=["auto", "ukp", "hf"], default="auto")
    p.set_defaults(func=_cmd_download)

    p = sub.add_parser("info", help="list known datasets, or summarise one folder")
    p.add_argument("data", nargs="?", type=Path)
    p.add_argument("--split", default="test")
    p.set_defaults(func=_cmd_info)

    p = sub.add_parser("run", help="evaluate a retriever on a dataset")
    p.add_argument("--data", required=True, type=Path, help="BEIR-format dataset folder")
    p.add_argument("--retriever", required=True, help="module:Name or path/file.py:Name")
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--name", default=None, help="label for this run (default: Name)")
    p.add_argument("--split", default="test")
    p.add_argument("--depth", type=int, default=100, help="results requested per query")
    p.add_argument(
        "--recall-k",
        action="append",
        default=None,
        metavar="K",
        help="report recall@K; repeat or comma-separate, e.g. --recall-k 5,10,100 "
        "(default: 10 and 100)",
    )
    p.add_argument("--limit", type=int, default=None, help="only the first N queries")
    p.add_argument("--rounds", type=int, default=2000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="result JSON path")
    p.add_argument(
        "--keep-identical-ids",
        action="store_true",
        help="score a retrieved document whose id equals the query id (BEIR drops these)",
    )
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=_cmd_run)

    p = sub.add_parser("compare", help="paired bootstrap between two result files")
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--metric", action="append", default=None)
    p.add_argument("--rounds", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_compare)

    p = sub.add_parser(
        "gate",
        help="exit 1 when a candidate run drops below a baseline (for CI)",
        description="Compare a candidate run with a baseline run on the same queries and "
        "exit 1 if any metric dropped by more than --max-drop.",
    )
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--metric", action="append", default=None, help="repeatable; ndcg@10")
    p.add_argument("--max-drop", type=float, default=0.01, help="allowed drop in the metric (0.01)")
    p.add_argument(
        "--mode",
        choices=list(MODES),
        default="mean",
        help="mean: fail on the mean change; ci: fail only if the whole 95%% CI is below",
    )
    p.add_argument("--rounds", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--summary",
        default=None,
        help="append a Markdown summary here (default: $GITHUB_STEP_SUMMARY if set)",
    )
    p.set_defaults(func=_cmd_gate)

    p = sub.add_parser(
        "regress",
        help="list questions that passed in an earlier run and fail in the latest",
        description="Check each question in the latest run against every earlier run, "
        "oldest first. A question passes when its score is at least --pass-at; it is a "
        "regression when it passed in an earlier run and fails now, even if the mean rose. "
        "Takes retrieval results (scored on --metric) or faithfulness results (scored on "
        "each answer's faithfulness).",
    )
    p.add_argument("runs", nargs="+", type=Path, help="result files, oldest first (two or more)")
    p.add_argument(
        "--pass-at",
        type=float,
        required=True,
        help="score a question needs to pass, e.g. 0.1 with mrr@10 for a relevant "
        "document in the top 10, or 1.0 with faithfulness for every claim supported",
    )
    p.add_argument(
        "--metric", default="ndcg@10", help="retrieval metric to score (default ndcg@10)"
    )
    p.add_argument(
        "--max-regressions",
        type=int,
        default=None,
        help="exit 1 when there are more regressions than this (default: only report)",
    )
    p.add_argument("--show", type=int, default=10, help="regressions to list (10)")
    p.add_argument("--out", default=None, help="write the full result to this JSON file")
    p.add_argument(
        "--summary",
        default=None,
        help="append a Markdown summary here (default: $GITHUB_STEP_SUMMARY if set)",
    )
    p.set_defaults(func=_cmd_regress)

    p = sub.add_parser(
        "faithfulness",
        help="score whether generated answers are supported by their retrieved contexts",
        description="Split each answer into claims, ask a judge whether the contexts support "
        "each claim, and report the share of supported claims with a bootstrap CI. With "
        "human labels in the answers file, also report how well the judge agrees with them.",
    )
    p.add_argument(
        "--answers", required=True, type=Path, help="JSONL: id, question, contexts, answer"
    )
    p.add_argument(
        "--judge",
        default="ragbench.judges:TokenOverlap",
        help="module:Name or path/file.py:Name (default: the lexical TokenOverlap baseline)",
    )
    p.add_argument("--param", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--name", default=None, help="label for this run (default: judge Name)")
    p.add_argument("--threshold", type=float, default=0.5, help="support needed to count a claim")
    p.add_argument("--rounds", type=int, default=2000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None, help="write per-answer results to this JSON file")
    p.add_argument(
        "--shard",
        default=None,
        metavar="K/N",
        help="score only the K-th of N contiguous slices of the answers (K from 0); "
        "join the shards with `ragbench faithfulness-merge`",
    )
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=_cmd_faithfulness)

    p = sub.add_parser(
        "faithfulness-merge",
        help="join sharded faithfulness results into one",
        description="Join the result files of a sharded `ragbench faithfulness` run into the "
        "file an unsharded run would have written, with the summary and agreement recomputed "
        "over every answer.",
    )
    p.add_argument("shards", nargs="+", type=Path, help="result files written with --shard")
    p.add_argument("--out", required=True, help="write the joined result here")
    p.add_argument("--rounds", type=int, default=2000, help="bootstrap resamples")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_faithfulness_merge)

    p = sub.add_parser(
        "calibrate",
        help="check a faithfulness judge's verdicts against human labels",
        description="From saved faithfulness results with human labels, report Cohen's kappa "
        "and Spearman's correlation with the labels, and the false-pass and false-fail rates "
        "with Wilson 95%% intervals. --threshold recomputes the verdicts from each claim's "
        "stored support, so no judge is run again.",
    )
    p.add_argument("results", nargs="+", type=Path, help="files written by `faithfulness`")
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="claim support needed to pass (default: the threshold each run used)",
    )
    p.add_argument(
        "--corrections",
        default=None,
        help="JSON of label corrections from `ragbench audit` reviews; relabels those answers",
    )
    p.add_argument("--out", default=None, help="write the numbers to this JSON file")
    p.set_defaults(func=_cmd_calibrate)

    p = sub.add_parser(
        "audit",
        help="flag test items whose grade can't be trusted (Verifier² flaw classes)",
        description="Check a BEIR test set (--data) or a labelled answers file (--answers) for "
        "grading flaws, using the flaw classes and severity rules of Verifier² "
        "(arXiv 2612.50941). Checks only flag items; verdicts come from --reviews.",
    )
    p.add_argument("--data", type=Path, default=None, help="BEIR-format dataset folder")
    p.add_argument("--split", default="test")
    p.add_argument("--answers", type=Path, default=None, help="answers.jsonl with labels")
    p.add_argument(
        "--spans", type=Path, default=None, help="RAGTruth response.jsonl, for span checks"
    )
    p.add_argument("--name", default=None, help="dataset name (default: folder name)")
    p.add_argument("--reviews", type=Path, default=None, help="JSON of verdicts by finding id")
    p.add_argument(
        "--keep-identical-ids",
        action="store_true",
        help="audit as if a document whose id equals the query id is scored",
    )
    p.add_argument("--show", type=int, default=20, help="print this many findings")
    p.add_argument("--out", default=None, help="write the audit JSON here")
    p.set_defaults(func=_cmd_audit)

    p = sub.add_parser("report", help="Markdown table of result files")
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--metric", action="append", default=None)
    p.set_defaults(func=_cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv)
    args.argv = argv
    try:
        return args.func(args)
    except (
        FileNotFoundError,
        ValueError,
        KeyError,
        TypeError,
        ImportError,
        AttributeError,
    ) as exc:
        print(f"ragbench: error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
