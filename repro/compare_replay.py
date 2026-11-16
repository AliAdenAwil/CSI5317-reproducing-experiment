"""Row-by-row comparison of the replay variant against the authors' code.

Both runs use the same random draws (Python `random`, seed 42), so repetition
i of a cell should stop on the same sample in both. For every cell present in
both result folders this reports how many of the repetitions agree on the
number of annotated triples, the largest differences in estimate, cost and
interval bounds, and the two mean costs.

Usage: .venv/bin/python repro/compare_replay.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
A, B = HERE / "results_authors", HERE / "results_reimpl_replay"

rows = []
for alpha in ("0.10", "0.05", "0.01"):
    for sampling in ("SRS", "TWCS"):
        for ds in ("YAGO", "NELL", "DBPEDIA", "FACTBENCH-MQ"):
            for ci in ("wilson", "bayesHPD"):
                name = f"alpha={alpha}/{ds}_{sampling}_{ci}.tsv"
                if not (A / name).exists() or not (B / name).exists():
                    rows.append({"alpha": alpha, "sampling": sampling, "dataset": ds, "interval": ci,
                                 "status": "authors' run pending" if (B / name).exists() else "missing"})
                    continue
                a, b = pd.read_csv(A / name, sep="\t"), pd.read_csv(B / name, sep="\t")
                same = (a["annotTriples"].to_numpy() == b["annotTriples"].to_numpy())
                both = same & (len(a) == len(b))
                rows.append({
                    "alpha": alpha, "sampling": sampling, "dataset": ds, "interval": ci,
                    "status": "identical" if both.all() else "differs",
                    "reps_same": int(both.sum()), "reps": len(a),
                    "max_d_acc": np.abs(a["estimatedAcc"] - b["estimatedAcc"])[both].max(),
                    "max_d_cost": np.abs(a["annotCost"] - b["annotCost"])[both].max(),
                    "max_d_bound": max(np.abs(a["lowerBound"] - b["lowerBound"])[both].max(),
                                       np.abs(a["upperBound"] - b["upperBound"])[both].max()),
                    "cost_authors": a["annotCost"].mean(), "cost_replay": b["annotCost"].mean(),
                })

out = pd.DataFrame(rows)
out.to_csv(B / "comparison_vs_authors.csv", index=False)
pd.set_option("display.width", 220)
print(out.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
done = out[out["status"].isin(["identical", "differs"])]
print(f"\ncells compared: {len(done)}/48   identical: {(done['status'] == 'identical').sum()}"
      f"   repetitions agreeing: {int(done['reps_same'].sum())}/{int(done['reps'].sum())}")
