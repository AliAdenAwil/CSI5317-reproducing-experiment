"""Independent re-implementation of the Figure 4 experiment of

    S. Marchesin and G. Silvello, "Credible Intervals for Knowledge Graph
    Accuracy Estimation", SIGMOD 2025 (PACMMOD 3(3), Art. 142).

No code from the authors' framework is reused; only their dataset files are
read. Two variants are implemented:

  --variant paper      what a reader can build from the SIGMOD paper alone
                       (Sections 2-5, Algorithm 1), with the assumptions below.
  --variant companion  the same, plus five details that are NOT in the SIGMOD
                       paper and were only found in the companion PVLDB 2024
                       paper or by reading the released code (C1-C4 below).

  --variant replay     a verification device, not an independent experiment:
                       the companion method driven by the same random draws
                       as the released code (Python's `random`, seed 42, same
                       call order). If the method is re-implemented correctly,
                       every repetition must end on the same sample as the
                       authors' run, so results can be compared row by row
                       (repro/compare_replay.py) instead of only on average.

Assumptions of the "paper" variant, i.e. everything the paper leaves open:

  A1  Minimum sample: 30 triples before the first stopping check. Paper [1]
      never states it; it is taken from the companion paper (PVLDB 2024, 6.5).
  A2  Batch size after the minimum: one sampling unit per iteration, i.e. one
      triple under SRS and one cluster under TWCS. Not stated in the paper.
  A3  SRS draws triples without replacement (Section 2.4). TWCS draws clusters
      with replacement, with probability proportional to cluster size, then
      min(M_i, m) triples without replacement inside the cluster.
  A4  Cost (Eq. 12): |E_S| is the number of distinct subject entities in the
      sample, |T_S| the number of triples drawn. Reported in hours.
  A5  Design effect under TWCS ("adjustments from [31]", no formula given):
      Kish's deff = V(mu_TWCS) / V_SRS(mu, n), n_eff = n / deff. Wilson uses
      (mu_TWCS, n_eff); the posterior uses tau_eff = mu_TWCS * n_eff.
      When either variance is zero (e.g. every sampled triple is correct)
      deff is undefined and is set to 1.
  A6  HPD limiting cases: the paper switches on tau == n and tau == 0. With a
      fractional tau_eff the posterior can be J-shaped without hitting those
      exactly, so the switch here is on the posterior shape (b_post <= 1 gives
      the one-sided interval [qBeta(alpha), 1]; a_post <= 1 the mirror case).
  A7  HPD solver: the paper uses SLSQP. By Theorems 1-2 the HPD interval is
      unique and has equal density at both ends, so the default solver here
      finds that point by root finding (faster, and cacheable under SRS).
      --hpd slsqp runs the paper's formulation instead; tests/check_hpd.py
      verifies both give the same intervals.
  A8  FACTBENCH subset: the paper says incorrect facts are "a mix" of negative
      generation strategies, giving 2,800 facts (mu = 0.54). The released file
      has 1,500 correct facts and six "wrong_mix_*" sets of 260 each, so one
      set must be dropped to reach 2,800; the paper does not say which. The
      released code drops "wrong_mix_date", and both variants follow it,
      because otherwise the dataset itself would differ.
  A9  Seed 42 for every cell (the paper reports no seed).

Differences switched on by the "companion" variant:

  C1  Wilson is the modified Wilson interval of Brown, Cai and DasGupta with a
      one-sided Poisson correction when the number of correct (or incorrect)
      triples is 1-2 (n <= 50) or 1-3 (n >= 51). Stated in the PVLDB paper,
      absent from Eq. (7) of the SIGMOD paper. Bounds are clipped to [0, 1].
  C2  SRS draws triples with replacement (replaces A3 for SRS).
  C3  The design effect is deff = 1 + (m_bar - 1) * ICC, with the intra-cluster
      correlation estimated from the sample, instead of the variance ratio of
      A5. If deff is not positive the actual counts are used.
  C4  The TWCS cost counts every cluster draw as an entity identification,
      even when the same cluster is drawn twice (replaces A4 for TWCS).

The "replay" variant additionally switches the HPD limiting cases on tau == n
and tau == 0 exactly, as Algorithm 1 does, instead of the shape test of A6.

--only C1 C3 ... turns on a chosen subset of C1-C4 on top of the paper variant
(an ablation); results then go to repro/results_reimpl_only_<names>/.

Usage (from the project root):
    .venv/bin/python repro/reimpl/kgacc.py --variant paper       # full Figure 4 grid
    .venv/bin/python repro/reimpl/kgacc.py --variant companion --datasets YAGO --alphas 0.05

Results go to repro/results_reimpl_<variant>/alpha=<a>/<DATASET>_<SAMPLING>_<ci>.tsv
"""
import argparse
import json
import random
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import betainc, betaincinv, betaln, chdtri
from scipy.stats import beta as beta_dist, norm

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "credible-intervals4kg-estimation" / "dataset"

PRIORS = [(1 / 3, 1 / 3), (1 / 2, 1 / 2), (1.0, 1.0)]  # Kerman, Jeffreys, Uniform
C1, C2 = 45, 25      # seconds: entity identification, fact verification
EPS = 0.05           # upper bound on the margin of error
MIN_TRIPLES = 30     # assumption A1
M_STAGE2 = 3         # TWCS second-stage size for the four real datasets


# ----------------------------------------------------------------- datasets

def load_kg(name):
    """Return (subjects, labels): one subject id and one 0/1 label per triple."""
    folder = "FACTBENCH" if name == "FACTBENCH-MQ" else name
    kg = json.loads((DATA / folder / "data" / "kg.json").read_text())
    gt = json.loads((DATA / folder / "data" / "gt.json").read_text())
    if name == "FACTBENCH-MQ":  # assumption A8
        kg = {k: v[0] for k, v in kg.items()
              if k.startswith("correct_")
              or (k.startswith("wrong_mix_") and not k.startswith("wrong_mix_date"))}
    ids = list(kg)
    subj_index = {}
    subjects = np.array([subj_index.setdefault(kg[i][0], len(subj_index)) for i in ids])
    labels = np.array([gt[i] for i in ids], dtype=float)
    return subjects, labels


# ---------------------------------------------------------------- intervals

def wilson(mu, n, alpha):
    """Wilson interval, Eq. (7)."""
    z = norm.ppf(1 - alpha / 2)
    denom = 1 + z * z / n
    centre = (mu + z * z / (2 * n)) / denom
    half = z / denom * np.sqrt(mu * (1 - mu) / n + z * z / (4 * n * n))
    return centre - half, centre + half


def wilson_modified(mu, n, x, alpha):
    """Wilson with the one-sided Poisson correction near 0 and 1 (C1)."""
    l, u = wilson(mu, n, alpha)
    l, u = max(0.0, l), min(1.0, u)
    near = (1, 2) if n <= 50 else (1, 2, 3)
    if x in near:
        l = 0.5 * chdtri(2 * x, 1 - alpha) / n
    if n - x in near:
        u = 1 - 0.5 * chdtri(2 * (n - x), 1 - alpha) / n
    return l, u


def _logpdf(x, a, b):
    return (a - 1) * np.log(x) + (b - 1) * np.log1p(-x) - betaln(a, b)


def hpd_root(a, b, alpha):
    """1-alpha HPD interval of Beta(a, b): equal density at both end points."""
    if b <= 1:                       # increasing density: mass piles up at 1
        return betaincinv(a, b, alpha), 1.0
    if a <= 1:                       # decreasing density: mass piles up at 0
        return 0.0, betaincinv(a, b, 1 - alpha)
    l_max = betaincinv(a, b, alpha)  # beyond this no interval holds 1-alpha

    def upper(l):
        return betaincinv(a, b, min(betainc(a, b, l) + 1 - alpha, 1.0))

    def gap(l):
        u = upper(l)
        if u >= 1.0:
            return np.inf
        return _logpdf(l, a, b) - _logpdf(u, a, b)

    lo, hi = l_max * 1e-12, l_max * (1 - 1e-12)
    if not gap(lo) < 0 < gap(hi):    # numerically degenerate: fall back to ET
        return betaincinv(a, b, alpha / 2), betaincinv(a, b, 1 - alpha / 2)
    l = brentq(gap, lo, hi, xtol=1e-14, rtol=1e-13)
    return l, upper(l)


def hpd_slsqp(a, b, alpha):
    """Same interval via the paper's formulation (Algorithm 1, lines 1-3, 20-21)."""
    if b <= 1:
        return betaincinv(a, b, alpha), 1.0
    if a <= 1:
        return 0.0, betaincinv(a, b, 1 - alpha)
    guess = [betaincinv(a, b, alpha / 2), betaincinv(a, b, 1 - alpha / 2)]
    res = minimize(lambda p: p[1] - p[0], guess, method="SLSQP", bounds=[(0, 1), (0, 1)],
                   constraints={"type": "eq", "fun": lambda p: betainc(a, b, p[1])
                                - betainc(a, b, p[0]) - (1 - alpha)})
    return res.x[0], res.x[1]


def ahpd(tau, n, alpha, solver):
    """Smallest 1-alpha HPD interval across the priors (Algorithm 1, lines 14-23)."""
    best = None
    for a, b in PRIORS:
        l, u = solver(a + tau, b + n - tau, alpha)
        if best is None or u - l < best[1] - best[0]:
            best = (l, u)
    return best


# ---------------------------------------------- replay of the authors' draws

def wilson_replay(mu, n, x, alpha):
    """Modified Wilson with the centre computed from the success count x."""
    z = norm.isf(alpha / 2)
    n_adj = n + z ** 2
    centre = (x + z ** 2 / 2) / n_adj
    half = (z * n ** 0.5 / n_adj) * (mu * (1 - mu) + z ** 2 / (4 * n)) ** 0.5
    near = (1, 2) if n <= 50 else (1, 2, 3) if n >= 51 else ()
    l = 0.5 * chdtri(2 * x, 1 - alpha) / n if x in near else max(0.0, centre - half)
    u = 1 - 0.5 * chdtri(2 * (n - x), 1 - alpha) / n if n - x in near else min(1.0, centre + half)
    return l, u


def _slsqp_plain(a, b, alpha):
    """SLSQP exactly as Algorithm 1 states it, with no shape guard."""
    post = beta_dist(a, b)
    guess = post.ppf([alpha / 2, 1 - alpha / 2])
    res = minimize(lambda p: p[1] - p[0], guess, bounds=[(0, 1), (0, 1)],
                   constraints={"type": "eq", "fun": lambda p: post.cdf(p[1]) - post.cdf(p[0]) - (1 - alpha)})
    if not res.success:
        raise RuntimeError("SLSQP failed")
    return res.x[0], res.x[1]


def ahpd_replay(x, n, alpha):
    """aHPD with Algorithm 1's limiting cases (C5).

    Root finding gives the HPD interval to about 1e-13, SLSQP to about 1e-5.
    When the margin of error lands within 2e-4 of the threshold that gap could
    flip the stopping decision, so those cases are recomputed with SLSQP.
    """
    def intervals(solver):
        best = (0.0, 1.0)
        for a0, b0 in PRIORS:
            a, b = a0 + x, b0 + n - x
            if x == 0:
                l, u = 0.0, betaincinv(a, b, 1 - alpha)
            elif x == n:
                l, u = betaincinv(a, b, alpha), 1.0
            else:
                l, u = solver(a, b, alpha)
            if u - l < best[1] - best[0]:
                best = (l, u)
        return best

    l, u = intervals(lambda a, b, al: hpd_root(a, b, al) if a > 1 and b > 1 else _slsqp_plain(a, b, al))
    if abs((u - l) / 2 - EPS) < 2e-4:
        l, u = intervals(_slsqp_plain)
    return l, u


def replay_cell(dataset, sampling, interval, alpha, iterations, seed, draws=1000):
    folder = "FACTBENCH" if dataset == "FACTBENCH-MQ" else dataset
    kg = json.loads((DATA / folder / "data" / "kg.json").read_text())
    gt = json.loads((DATA / folder / "data" / "gt.json").read_text())
    if dataset == "FACTBENCH-MQ":
        kg = [(k, v[0]) for k, v in kg.items() if k.startswith("correct_")
              or (k.startswith("wrong_mix_") and not k.startswith("wrong_mix_date"))]
    else:
        kg = list(kg.items())
    random.seed(seed)
    rows = []

    if sampling == "SRS":
        plan = [random.choices(population=kg, k=draws) for _ in range(iterations)]
        cache = {}
        for sample in plan:
            heads, x, l, u = set(), 0, 0.0, 1.0
            for n, (tid, triple) in enumerate(sample, start=1):
                heads.add(triple[0])
                x += gt[tid]
                if n >= MIN_TRIPLES:
                    if interval == "wilson":
                        l, u = wilson_replay(x / n, n, x, alpha)
                    else:
                        if (x, n) not in cache:
                            cache[(x, n)] = ahpd_replay(x, n, alpha)
                        l, u = cache[(x, n)]
                    if (u - l) / 2 <= EPS:
                        break
            else:
                raise RuntimeError("ran out of pre-drawn triples")
            rows.append((n, x / n, (len(heads) * C1 + n * C2) / 3600, l, u))
        return rows

    clusters = {}
    for tid, triple in kg:
        clusters.setdefault(triple[0], []).append(tid)
    heads = list(clusters)
    sizes = [len(clusters[h]) for h in heads]
    weights = [size / sum(sizes) for size in sizes]
    first = [random.choices(population=heads, weights=weights, k=draws) for _ in range(iterations)]
    plan = [[random.sample(clusters[h], min(M_STAGE2, len(clusters[h]))) for h in hs] for hs in first]
    for stage_two in plan:
        means, mean_sum, x, n, l, u = [], 0.0, 0, 0, 0.0, 1.0
        for nc, members in enumerate(stage_two, start=1):
            labels = [gt[t] for t in members]
            means.append(sum(labels) / len(labels))
            mean_sum += means[-1]
            x += sum(labels)
            n += len(labels)
            if n < MIN_TRIPLES:
                continue
            mu = mean_sum / nc
            pooled = x / n
            s2 = (x * (1 - pooled) ** 2 + (n - x) * pooled ** 2) / (n - 1)
            m_bar = n / nc
            deff = 0.0
            if s2 > 0 and m_bar > 1:
                between = float(np.sum((np.array(means) - pooled) ** 2))
                icc = m_bar / (m_bar - 1) * (1 / (s2 * nc)) * between - 1 / (m_bar - 1)
                deff = 1 + (m_bar - 1) * icc
            n_eff = n / deff if deff >= 1e-6 else n
            x_eff = x if n_eff == n else n_eff * mu
            if interval == "wilson":
                l, u = wilson_replay(mu, n_eff, x_eff, alpha)
            else:
                l, u = ahpd_replay(x_eff, n_eff, alpha)
            if (u - l) / 2 <= EPS:
                break
        else:
            raise RuntimeError("ran out of pre-drawn clusters")
        rows.append((n, mu, (nc * C1 + n * C2) / 3600, l, u))
    return rows


# ------------------------------------------------------------ one repetition

def run_srs(subjects, labels, alpha, interval, rng, cache, solver, opts):
    if "C2" in opts:                                 # C2: with replacement
        order = rng.integers(len(labels), size=len(labels))
    else:                                         # A3: without replacement
        order = rng.permutation(len(labels))
    correct = np.cumsum(labels[order])
    seen, n_entities = set(), 0
    for n in range(1, len(order) + 1):
        s = subjects[order[n - 1]]
        if s not in seen:
            seen.add(s)
            n_entities += 1
        if n < MIN_TRIPLES:
            continue
        tau = correct[n - 1]
        mu = tau / n
        if interval == "wilson":
            l, u = wilson_modified(mu, n, tau, alpha) if "C1" in opts else wilson(mu, n, alpha)
        else:
            key = (int(tau), n)
            if key not in cache:
                cache[key] = ahpd(tau, n, alpha, solver)
            l, u = cache[key]
        if (u - l) / 2 <= EPS:
            break
    return n, mu, (n_entities * C1 + n * C2) / 3600, l, u


def run_twcs(clusters, sizes, labels, alpha, interval, rng, solver, opts):
    probs = sizes / sizes.sum()                   # pi_i = M_i / M
    cluster_means, seen, n = [], set(), 0
    total = total_sq = correct = 0.0
    while True:
        c = rng.choice(len(clusters), p=probs)
        members = clusters[c]
        if len(members) > M_STAGE2:
            members = rng.choice(members, size=M_STAGE2, replace=False)
        m = labels[members].mean()
        correct += labels[members].sum()
        cluster_means.append(m)
        total += m
        total_sq += m * m
        seen.add(c)
        n += len(members)
        if n < MIN_TRIPLES:
            continue
        nc = len(cluster_means)
        mu = total / nc                           # Eq. (3)
        if "C3" in opts:                         # C3: ICC-based design effect
            pooled = correct / n                  # triple-level sample mean
            s2 = n * pooled * (1 - pooled) / (n - 1)
            m_bar = n / nc
            deff = 0.0
            if s2 > 0 and m_bar > 1:
                between = total_sq - 2 * pooled * total + nc * pooled * pooled
                icc = m_bar / (m_bar - 1) * between / (s2 * nc) - 1 / (m_bar - 1)
                deff = 1 + (m_bar - 1) * icc
            if deff > 1e-6:
                n_eff, tau_eff = n / deff, mu * n / deff
            else:                                 # no usable design effect
                n_eff, tau_eff = float(n), correct
        else:                                     # A5: variance-ratio design effect
            var_twcs = max(total_sq - nc * mu * mu, 0.0) / (nc * (nc - 1))
            var_srs = mu * (1 - mu) / n
            deff = var_twcs / var_srs if var_twcs > 0 and var_srs > 0 else 1.0
            n_eff, tau_eff = n / deff, mu * n / deff
        if interval == "wilson":
            if "C1" in opts:
                l, u = wilson_modified(mu, n_eff, tau_eff, alpha)
            else:
                l, u = wilson(mu, n_eff, alpha)
        else:
            l, u = ahpd(tau_eff, n_eff, alpha, solver)
        if (u - l) / 2 <= EPS:
            break
    entities = nc if "C4" in opts else len(seen)  # C4 vs A4
    return n, mu, (entities * C1 + n * C2) / 3600, l, u


# -------------------------------------------------------------------- driver

def run_cell(job):
    dataset, sampling, interval, alpha, iterations, seed, solver_name, variant, only = job
    opts = frozenset(only) if only else frozenset(
        ("C1", "C2", "C3", "C4") if variant == "companion" else ())
    if only:
        variant = "only_" + "_".join(sorted(only))
    solver = hpd_slsqp if solver_name == "slsqp" else hpd_root
    subjects, labels = load_kg(dataset)
    rng = np.random.default_rng(seed)
    start = time.time()
    rows = []
    if variant == "replay":
        rows = replay_cell(dataset, sampling, interval, alpha, iterations, seed)
    elif sampling == "SRS":
        cache = {}
        for _ in range(iterations):
            rows.append(run_srs(subjects, labels, alpha, interval, rng, cache, solver, opts))
    else:
        groups = defaultdict(list)
        for idx, s in enumerate(subjects):
            groups[s].append(idx)
        clusters = [np.array(v) for v in groups.values()]
        sizes = np.array([len(c) for c in clusters], dtype=float)
        for _ in range(iterations):
            rows.append(run_twcs(clusters, sizes, labels, alpha, interval, rng, solver, opts))
    rows = np.array(rows)
    # Runs with a seed other than the default go to their own folder, so the
    # seed-42 results compared with the authors' run are never overwritten.
    folder = f"results_reimpl_{variant}" + ("" if seed == 42 else f"_seed{seed}")
    dest = ROOT / "repro" / folder / f"alpha={alpha:.2f}"
    dest.mkdir(parents=True, exist_ok=True)
    tag = "wilson" if interval == "wilson" else "bayesHPD"
    path = dest / f"{dataset}_{sampling}_{tag}.tsv"
    np.savetxt(path, rows, delimiter="\t", comments="", fmt="%.10g",
               header="annotTriples\testimatedAcc\tannotCost\tlowerBound\tupperBound")
    return (f"alpha={alpha:.2f} {dataset:<13}{sampling:<5}{interval:<7} "
            f"triples={rows[:, 0].mean():6.1f}±{rows[:, 0].std(ddof=1):5.1f}  "
            f"cost={rows[:, 2].mean():5.2f}±{rows[:, 2].std(ddof=1):4.2f}h  "
            f"acc={rows[:, 1].mean():.3f}  ({time.time() - start:.0f}s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", nargs="+", default=["YAGO", "NELL", "DBPEDIA", "FACTBENCH-MQ"])
    ap.add_argument("--alphas", nargs="+", type=float, default=[0.10, 0.05, 0.01])
    ap.add_argument("--samplings", nargs="+", default=["SRS", "TWCS"])
    ap.add_argument("--intervals", nargs="+", default=["wilson", "ahpd"])
    ap.add_argument("--iterations", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--variant", choices=["paper", "companion", "replay"], default="paper")
    ap.add_argument("--only", nargs="+", choices=["C1", "C2", "C3", "C4"],
                    help="ablation: paper variant plus only these details")
    ap.add_argument("--hpd", choices=["root", "slsqp"], default="root")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    jobs = [(d, s, i, a, args.iterations, args.seed, args.hpd, args.variant, tuple(args.only or ()))
            for a in args.alphas for d in args.datasets
            for s in args.samplings for i in args.intervals]
    with ProcessPoolExecutor(args.workers) as pool:
        for line in pool.map(run_cell, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
