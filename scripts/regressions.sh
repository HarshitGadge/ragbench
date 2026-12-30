#!/usr/bin/env bash
# Rerun every benchmark question across the README's retrievers, in the order they
# were added (BM25, stemmed BM25, Dense, Hybrid, Rerank), and list the questions that
# an earlier retriever answered and a later one lost.
#
#   bash scripts/regressions.sh          # writes results/regressions/<dataset>/hit-at-10.json
#   python scripts/update_readme.py      # regenerates the README's Regressions section
#
# A question passes when a relevant document is in the top 10 (mrr@10 >= 0.1).
# It reads only the committed result files, so it needs no download and no model.
# Rerun it after a new benchmark run: a test fails while results/regressions/ disagrees
# with the result files it was computed from.
set -euo pipefail

DATASETS="${DATASETS:-scifact nfcorpus arguana}"
CHAIN="bm25 bm25-stem dense-bge-small hybrid rerank-minilm"

for d in $DATASETS; do
  files=()
  for run in $CHAIN; do
    files+=("results/$d/$run.json")
  done
  ragbench regress "${files[@]}" --metric mrr@10 --pass-at 0.1 \
    --out "results/regressions/$d/hit-at-10.json" --summary /dev/null > /dev/null
done
