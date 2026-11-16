"""How far each variant of the re-implementation is from the authors' results.

For every variant and sampling strategy, over the 12 configurations
(4 datasets x 3 confidence levels):
  - mean and max absolute error of the mean annotation cost, in percent,
    pooled over Wilson and aHPD;
  - mean and max absolute error of the aHPD-over-Wilson cost reduction,
    in percentage points.

The "only_C*" folders come from `kgacc.py --only C1` etc. (one undocumented
detail switched on alone). The companion variant differs from the authors'
run only in its random stream, so its row is the noise floor.

Usage: .venv/bin/python repro/ablation.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
VARIANTS = {
    "paper only": "results_reimpl_paper",
    "+ C1 modified Wilson": "results_reimpl_only_C1",
    "+ C2 SRS with replacement": "results_reimpl_only_C2",
    "+ C3 ICC design effect": "results_reimpl_only_C3",
    "+ C4 cost per cluster draw": "results_reimpl_only_C4",
    "companion (C1-C4)": "results_reimpl_companion",
    "replay": "results_reimpl_replay",
}
DATASETS = ["YAGO", "NELL", "DBPEDIA", "FACTBENCH-MQ"]
ALPHAS = ["0.10", "0.05", "0.01"]


def grid(folder, sampling):
    rows = []
    for ds in DATASETS:
        for alpha in ALPHAS:
            cost = {ci: pd.read_csv(HERE / folder / f"alpha={alpha}" / f"{ds}_{sampling}_{ci}.tsv",
                                    sep="\t")["annotCost"].mean() for ci in ("wilson", "bayesHPD")}
            rows.append((cost["wilson"], cost["bayesHPD"], 100 * (cost["bayesHPD"] / cost["wilson"] - 1)))
    return np.array(rows)


out = []
for sampling in ("SRS", "TWCS"):
    ref = grid("results_authors", sampling)
    for name, folder in VARIANTS.items():
        if not (HERE / folder).exists():
            continue
        got = grid(folder, sampling)
        cost_err = 100 * np.abs(got[:, :2] / ref[:, :2] - 1)
        red_err = np.abs(got[:, 2] - ref[:, 2])
        out.append({"sampling": sampling, "variant": name,
                    "mean_cost_err_pct": cost_err.mean(), "max_cost_err_pct": cost_err.max(),
                    "mean_reduction_err_pts": red_err.mean(), "max_reduction_err_pts": red_err.max()})

table = pd.DataFrame(out)
table.to_csv(HERE / "ablation_summary.csv", index=False)
print(table.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
