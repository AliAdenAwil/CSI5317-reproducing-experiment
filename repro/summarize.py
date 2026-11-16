"""Tabulate the Figure 4 grid from repro/results_authors.

For every (alpha, sampling, dataset) cell prints mean +/- std of annotated
triples and annotation cost (hours) for Wilson and aHPD, plus aHPD's cost
reduction ratio over Wilson. Also writes repro/results_authors/summary.csv.

Usage: .venv/bin/python repro/summarize.py
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent / "results_authors"
DATASETS = ["YAGO", "NELL", "DBPEDIA", "FACTBENCH-MQ"]
ALPHAS = ["0.10", "0.05", "0.01"]
METHODS = ["SRS", "TWCS"]

rows = []
for alpha in ALPHAS:
    for method in METHODS:
        for ds in DATASETS:
            cell = {"alpha": alpha, "sampling": method, "dataset": ds}
            for ci, name in [("wilson", "wilson"), ("bayesHPD", "ahpd")]:
                path = OUT / f"alpha={alpha}" / f"{ds}_{method}_{ci}.tsv"
                if not path.exists():
                    continue
                df = pd.read_csv(path, sep="\t")
                cell[f"{name}_runs"] = len(df)
                cell[f"{name}_triples"] = df["annotTriples"].mean()
                cell[f"{name}_triples_sd"] = df["annotTriples"].std()
                cell[f"{name}_cost"] = df["annotCost"].mean()
                cell[f"{name}_cost_sd"] = df["annotCost"].std()
            if "wilson_cost" in cell and "ahpd_cost" in cell:
                cell["reduction_pct"] = 100 * (cell["ahpd_cost"] / cell["wilson_cost"] - 1)
            rows.append(cell)

summary = pd.DataFrame(rows)
summary.to_csv(OUT / "summary.csv", index=False)

pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda v: f"{v:.2f}")
print(summary.drop(columns=[c for c in summary.columns if c.endswith("_runs")]).to_string(index=False))
missing = summary[summary.get("reduction_pct").isna()] if "reduction_pct" in summary else summary
print(f"\ncells complete: {len(summary) - len(missing)}/{len(summary)}")
