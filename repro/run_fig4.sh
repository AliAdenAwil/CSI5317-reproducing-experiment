#!/bin/bash
# Runs the authors' code (runKGEval.py) over the full Figure 4 grid:
#   4 datasets x {SRS, TWCS m=3} x alpha in {0.10, 0.05, 0.01} x {Wilson, aHPD}
#
# runKGEval.py does not put the confidence level in its output path, so runs at
# different alphas overwrite each other. This script copies each TSV and log to
#   repro/results_authors/alpha=<a>/<DATASET>_<METHOD>_<ci>.{tsv,log}
#
# Usage: bash repro/run_fig4.sh [DATASET ...]     (from the project root)

set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
REPO="$ROOT/credible-intervals4kg-estimation"
OUT="$ROOT/repro/results_authors"

DATASETS=("$@")
[ ${#DATASETS[@]} -eq 0 ] && DATASETS=(YAGO NELL DBPEDIA FACTBENCH-MQ)

for ds in "${DATASETS[@]}"; do
  # each dataset gets its own copy of the repo's working dir so parallel
  # invocations of this script never race on ./results
  work="$ROOT/repro/.work/$ds"
  mkdir -p "$work"
  ln -sfn "$REPO/dataset" "$work/dataset"
  ln -sfn "$REPO/framework" "$work/framework"
  cp "$REPO/runKGEval.py" "$work/runKGEval.py"
  cd "$work"

  for alpha in 0.10 0.05 0.01; do
    dest="$OUT/alpha=$alpha"
    mkdir -p "$dest"
    for method in SRS TWCS; do
      # "ciMethod prior": prior -1 selects the adaptive strategy (aHPD)
      for cfg in "wilson 1" "bayesHPD -1"; do
        set -- $cfg; ci=$1; prior=$2
        tag="${ds}_${method}_${ci}"
        rm -rf ./results
        start=$SECONDS
        "$PY" runKGEval.py --dataset "$ds" --method "$method" --minSample 30 \
          --stageTwoSize 3 --ciMethod "$ci" --alphaPrior "$prior" --betaPrior "$prior" \
          --confLevel "$alpha" --thrMoE 0.05 --c1 45 --c2 25 --iterations 1000 --seed 42 \
          2>&1 | tr '\r' '\n' | grep -v 'it/s\|s/it' > "$dest/$tag.log"
        echo "runtime_seconds: $((SECONDS - start))" >> "$dest/$tag.log"
        tsv=$(find ./results -name '*.tsv' | head -1)
        if [ -n "$tsv" ]; then
          cp "$tsv" "$dest/$tag.tsv"
          echo "done  alpha=$alpha $tag ($((SECONDS - start))s)"
        else
          echo "FAIL  alpha=$alpha $tag (see $dest/$tag.log)"
        fi
      done
    done
  done
done
