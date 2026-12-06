# CSI5317: reproducing an experiment

Reproduction of **Figure 4** of

> S. Marchesin and G. Silvello, "Credible Intervals for Knowledge Graph Accuracy Estimation",
> Proc. ACM Manag. Data 3(3) (SIGMOD), Art. 142, 2025. https://doi.org/10.1145/3725279

Figure 4 compares the annotation cost of the paper's adaptive HPD interval (aHPD) with the
Wilson interval at confidence levels 0.90, 0.95 and 0.99, under simple random sampling (SRS)
and two-stage weighted cluster sampling (TWCS), on YAGO, NELL, DBPEDIA and FACTBENCH.

## Result

| Level of reproduction | Outcome |
| --- | --- |
| Authors' code, authors' data | All 24 cost-reduction percentages of Figure 4 reproduced at the paper's whole-percent precision |
| My code + details from the authors' code, same random draws (`replay`) | 48,000 of 48,000 repetitions stop after the same number of triples as the authors' code, with the same estimate and cost |
| My code + details from the authors' code, own random draws (`companion`) | Every reduction within 2 percentage points of the paper |
| My code from the SIGMOD paper alone (`paper`) | All qualitative claims hold; reductions off by up to 4 points |

![Figure 4 reproduced with the authors' code](repro/figures/fig4_authors_code.png)

## Contents

| Path | Content |
| --- | --- |
| `repro/run_fig4.sh` | Runs the authors' code over the 48 configurations of Figure 4 |
| `repro/plot_fig4.py` | Rebuilds Figure 4 from any results folder |
| `repro/summarize.py` | Tabulates triples, cost and reduction per configuration |
| `repro/reimpl/kgacc.py` | Independent implementation: variants `paper`, `companion`, `replay`, and `--only` ablation switches |
| `repro/reimpl/tests/check_hpd.py` | Checks the HPD solver against SLSQP and the HPD conditions |
| `repro/compare_replay.py` | Repetition-by-repetition comparison with the authors' output |
| `repro/ablation.py` | Error of each variant against the authors' results |
| `repro/seed_spread.py` | How much each reduction moves when only the seed changes (replay variant, seeds 1–10) |
| `repro/results_authors/` | Output and logs of the authors' code |
| `repro/results_reimpl_*/` | Output of each variant of the independent implementation |
| `repro/figures/` | Reproduced figures (PNG and PDF) |

The assumptions made where the paper is silent, and the details found only in the companion
paper or the released code, are documented at the top of `repro/reimpl/kgacc.py`.

## Code and data of the original paper

The authors' code and the four datasets are not copied here. They are public at
https://github.com/KGAccuracyEval/credible-intervals4kg-estimation and this reproduction
used commit `05f85e810c8339dd999a9a99e33da0724a635150` (20 October 2026).

## Re-running

Python 3.11 or later is required (the authors' README says 3.10, but their
`requirements.txt` cannot be installed on it). From the repository root:

```bash
git clone https://github.com/KGAccuracyEval/credible-intervals4kg-estimation.git
git -C credible-intervals4kg-estimation checkout 05f85e810c8339dd999a9a99e33da0724a635150
python3.12 -m venv .venv
.venv/bin/pip install -r credible-intervals4kg-estimation/requirements.txt matplotlib

bash repro/run_fig4.sh                                   # authors' code, about 2 hours
.venv/bin/python repro/summarize.py
.venv/bin/python repro/plot_fig4.py                      # Figure 4 from the authors' code

.venv/bin/python repro/reimpl/tests/check_hpd.py         # solver checks
.venv/bin/python repro/reimpl/kgacc.py --variant paper
.venv/bin/python repro/reimpl/kgacc.py --variant companion
.venv/bin/python repro/reimpl/kgacc.py --variant replay  # about 4 minutes
.venv/bin/python repro/compare_replay.py                 # row-by-row check
for c in C1 C2 C3 C4; do .venv/bin/python repro/reimpl/kgacc.py --only $c; done
.venv/bin/python repro/ablation.py
for s in 1 2 3 4 5 6 7 8 9 10; do .venv/bin/python repro/reimpl/kgacc.py --variant replay --seed $s; done
.venv/bin/python repro/seed_spread.py

.venv/bin/python repro/plot_fig4.py --results repro/results_reimpl_paper --out fig4_reimpl_paper \
    --title "Figure 4, independent re-implementation from the SIGMOD paper alone"
```

Software used: Python 3.12.8, numpy 2.5.5, scipy 1.18.1, pandas 3.1.1, networkx 3.7,
matplotlib 3.11.2, on an Apple M2 (8 cores, 8 GB), CPU only.
