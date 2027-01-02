# Changelog

## Unreleased

- `ragbench audit`: flags test items whose grade can't be trusted, using the flaw
  classes and severity rules of Verifier² (arXiv 2612.50941), whose code is not released.
  It checks BEIR test sets (missing, empty or self-judged relevant documents, judged
  documents with unjudged copies, queries that are also corpus documents, duplicate
  queries) and labelled answers (faithful labels on answers with unsupported numbers,
  unfaithful labels whose span is copied from the passages, duplicates). Verdicts come
  from a reviews file; the Audit workflow runs it over scifact, nfcorpus, arguana and
  ragtruth-qa, and the README shows the counts.
- `ragbench calibrate --corrections`: relabels the answers listed in a corrections file
  before scoring. Four ragtruth-qa answers labelled faithful are corrected to unfaithful
  in `audit/corrections/ragtruth-qa.json`, each with its finding and reason.
- `ragbench.judges:MiniCheck`: MiniCheck-Flan-T5-Large as a faithfulness judge, with
  the `nli` extra. The contexts are joined and chunked as in the authors' code, so a
  claim can draw on more than one passage. The human-label workflow scores it on
  ragtruth-qa in 32 shards. On ragtruth-qa it agrees with the labels better than
  both other judges (AUC 0.764, kappa 0.218, 8 of 160 unfaithful answers passed).
  The committed results for all three judges now come from that one workflow run;
  the NLI judge's numbers moved slightly on re-running (AUC 0.695 to 0.690).
- Judge calibration against human labels: faithfulness runs with labels now report
  Cohen's kappa between the judge's pass/fail and the labels, Spearman's rank
  correlation, and the false-pass and false-fail rates with Wilson 95% intervals.
  `ragbench calibrate` recomputes them from saved result files, and `--threshold`
  re-judges each claim from its stored support without running the judge again. The
  README and `leaderboard.json` show both judges' calibration on ragtruth-qa.
- `ragbench regress`: given runs oldest first, lists every question that passed in an
  earlier run and fails in the latest, with the last run it passed in and its score in
  each run, and counts what each change broke and fixed. Reads retrieval and
  faithfulness results; `--max-regressions` makes it a CI check. Questions added between
  runs count from the run that first scored them.
- Results: `results/regressions/` runs it over the committed benchmark results, in the
  order the retrievers were added, and the README shows the table.

- Results: both faithfulness judges scored against RAGTruth's 875 human-labelled QA
  answers, committed under `results/faithfulness/ragtruth-qa/` and rendered in the README.
- `ragbench faithfulness --shard K/N` scores one slice of the answers, and
  `ragbench faithfulness-merge` joins the slices into the file an unsharded run writes.
  The human-label workflow now scores NLI in 16 shards.
- `ragbench run --recall-k`: report recall at any cutoffs (repeat or comma-separate,
  e.g. `--recall-k 5,10,100`); the default stays 10 and 100. The GitHub Action takes the
  same cutoffs as `recall-k`.
- `leaderboard.json`: every committed result's means, intervals, comparisons and
  provenance, without per-query scores, for web pages to read. CI checks it is current.
- `ragbench faithfulness`: splits generated answers into claims, asks a judge whether
  the retrieved contexts support each one, and reports the share of supported claims
  with a bootstrap 95% interval. With human labels in the answers file it also reports
  the judge's agreement with them (ROC AUC and accuracy).
- `ragbench.judges:TokenOverlap`: a dependency-free lexical baseline judge.
- `ragbench.judges:NLI`: a natural-language-inference model judge, with the `nli` extra.
  It batches pairs of similar length, so little of each batch is padding.
- `ragbench faithfulness` reports progress every 25 answers, with the time so far.
- `ragbench download ragtruth-qa`: 875 human-labelled RAGTruth answers, pinned and
  checksummed, for checking a judge. A "Faithfulness" workflow scores them with each judge.
- Faithfulness results record the ragbench version, the CI run and the commit, like
  retrieval results.
- The command line reports a misspelled `module:Name` as an error instead of a traceback.
- `Hybrid` retriever: reciprocal rank fusion of BM25 and Dense (`rrf_k=60`).
- `Rerank` retriever: a fastembed cross-encoder over the top hits of a BM25, Dense or
  Hybrid first stage.
- `cache=<dir>` for Dense, Hybrid and Rerank: the corpus embedding is saved once per
  model and corpus and reused.
- The benchmark runs Hybrid and Rerank too, one job per dataset, and the README shows
  one paired comparison per pair of runs.

## 1.1.1 (unreleased)

- The distribution is renamed `ragbench-eval`, because PyPI refuses `ragbench` as too
  close to the existing `rag-bench` project. The import name and the `ragbench` command
  are unchanged.

## 1.1.0 (2026-11-27)

- `ragbench gate`: compares a candidate run with a baseline on the same queries and
  exits 1 when a metric drops by more than `--max-drop`, judged on the mean change or,
  with `--mode ci`, on the whole 95% interval. Runs that differ in split, depth, nDCG
  cutoff or identical-id handling are refused. Writes a Markdown summary to
  `$GITHUB_STEP_SUMMARY` when set.
- `action.yml`: a GitHub Action that runs the candidate retriever and the gate, so a
  pull request fails when retrieval quality drops below a committed baseline.

## 1.0.0 (2026-11-27)

First stable release.

- BEIR loader (`corpus.jsonl`, `queries.jsonl`, `qrels/<split>.tsv`) and `ragbench download`,
  with a Hugging Face fallback when the UKP mirror is unreachable.
- Metrics: nDCG@10 (linear gains, matching trec_eval `ndcg_cut.10`), Recall@10, Recall@100,
  MRR@10, cross-checked against pytrec_eval in the tests.
- Seeded percentile bootstrap intervals for every mean, and a paired bootstrap for
  comparing two runs on the same queries.
- Retriever protocol: any object with `search(query, k)`, loaded from `module:Name` or
  `file.py:Name`, with optional `index()` and `search_batch()`.
- Built-in retrievers: Lucene-style BM25 (optional Snowball stemming) and a dense
  retriever over fastembed embeddings.
- CLI: `download`, `info`, `run`, `compare`, `report`.
- Benchmark results on SciFact, NFCorpus and ArguAna, generated by
  `scripts/benchmark.sh` and committed unedited under `results/`.
