"""How much the Figure 4 reductions move when only the random seed changes.

The replay variant of kgacc.py reproduces the authors' code draw for draw
(48,000 of 48,000 repetitions at seed 42), so running it with other seeds
shows the run-to-run spread of the authors' own experiment. This script
reads results_reimpl_replay (seed 42) and results_reimpl_replay_seed<N>
for every other seed present, and reports per configuration the seed-42
reduction, the range over all seeds, and how far the companion variant
(own random stream) and the paper-only variant sit from seed 42
compared with that range.

Usage: .venv/bin/python repro/seed_spread.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATASETS = ["YAGO", "NELL", "DBPEDIA", "FACTBENCH-MQ"]
ALPHAS = ["0.10", "0.05", "0.01"]


def reduction(folder, alpha, ds, sampling):
    cost = {ci: pd.read_csv(HERE / folder / f"alpha={alpha}" / f"{ds}_{sampling}_{ci}.tsv",
                            sep="\t")["annotCost"].mean() for ci in ("wilson", "bayesHPD")}
    return 100 * (cost["bayesHPD"] / cost["wilson"] - 1)


folders = {42: "results_reimpl_replay"}
for p in sorted(HERE.glob("results_reimpl_replay_seed*")):
    folders[int(p.name.rsplit("seed", 1)[1])] = p.name
seeds = sorted(folders)

rows = []
for sampling in ("SRS", "TWCS"):
    for ds in DATASETS:
        for alpha in ALPHAS:
            r = np.array([reduction(folders[s], alpha, ds, sampling) for s in seeds])
            r42 = r[seeds.index(42)]
            comp = reduction("results_reimpl_companion", alpha, ds, sampling)
            paper = reduction("results_reimpl_paper", alpha, ds, sampling)
            rows.append({"sampling": sampling, "dataset": ds, "level": f"{1 - float(alpha):.2f}",
                         "seed42": r42, "min": r.min(), "max": r.max(), "sd": r.std(ddof=1),
                         "max_shift_from_42": np.abs(r - r42).max(),
                         "rounded_labels": "/".join(sorted({f"{round(v):.0f}" for v in r}, key=float)),
                         "companion_shift_from_42": abs(comp - r42),
                         "paper_only_shift_from_42": abs(paper - r42)})

out = pd.DataFrame(rows)
out.to_csv(HERE / "seed_spread.csv", index=False)
pd.set_option("display.width", 200)
print(out.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
print(f"\nseeds: {seeds}")
print(f"largest shift of a reduction from seed 42: {out['max_shift_from_42'].max():.2f} points")
print(f"configurations whose rounded label changes with the seed: "
      f"{(out['rounded_labels'].str.count('/') > 0).sum()} of {len(out)}")
inside = (out["companion_shift_from_42"] <= out["max_shift_from_42"]).sum()
print(f"companion within the seed range: {inside} of {len(out)}; "
      f"largest companion shift {out['companion_shift_from_42'].max():.2f} points")
inside = (out["paper_only_shift_from_42"] <= out["max_shift_from_42"]).sum()
print(f"paper-only within the seed range: {inside} of {len(out)}; "
      f"largest paper-only shift {out['paper_only_shift_from_42'].max():.2f} points")
