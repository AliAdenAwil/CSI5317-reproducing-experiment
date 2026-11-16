"""Checks for the re-implemented intervals.

1. The root-finding HPD solver and the paper's SLSQP formulation give the same
   interval (assumption A7).
2. Each HPD interval holds 1-alpha posterior mass, has equal density at both
   ends, and is never wider than the equal-tailed interval (Theorem 1).
3. The Wilson interval matches a hand-computed value.

Usage: .venv/bin/python repro/reimpl/tests/check_hpd.py
"""
import sys
from pathlib import Path

import numpy as np
from scipy.special import betainc, betaincinv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kgacc import PRIORS, _logpdf, hpd_root, hpd_slsqp, wilson  # noqa: E402

worst_solver = worst_mass = worst_density = 0.0
cases = 0
for alpha in (0.10, 0.05, 0.01):
    for n in (30, 45, 100, 250, 600):
        for frac in (0.03, 0.15, 0.5, 0.54, 0.85, 0.91, 0.97):
            tau = round(frac * n)
            if not 0 < tau < n:
                continue
            for a0, b0 in PRIORS:
                a, b = a0 + tau, b0 + n - tau
                l, u = hpd_root(a, b, alpha)
                ls, us = hpd_slsqp(a, b, alpha)
                et = betaincinv(a, b, 1 - alpha / 2) - betaincinv(a, b, alpha / 2)
                assert u - l <= et + 1e-12, (a, b, alpha)
                worst_solver = max(worst_solver, abs(l - ls), abs(u - us))
                worst_mass = max(worst_mass, abs(betainc(a, b, u) - betainc(a, b, l) - (1 - alpha)))
                worst_density = max(worst_density, abs(_logpdf(l, a, b) - _logpdf(u, a, b)))
                cases += 1

print(f"{cases} posteriors checked")
print(f"max |root - SLSQP| end-point difference : {worst_solver:.2e}")
print(f"max |mass - (1-alpha)| (root solver)     : {worst_mass:.2e}")
print(f"max |log f(l) - log f(u)| (root solver)  : {worst_density:.2e}")

# Wilson, n = 30, all correct, alpha = 0.05: z = 1.959964, interval = [n/(n+z^2), 1]
l, u = wilson(1.0, 30, 0.05)
assert np.isclose(l, 30 / (30 + 1.959964 ** 2), atol=1e-6) and np.isclose(u, 1.0), (l, u)
print(f"Wilson(30/30, alpha=0.05) = [{l:.4f}, {u:.4f}]  ok")

assert worst_mass < 1e-9 and worst_density < 1e-6
assert worst_solver < 1e-3, "root and SLSQP solvers disagree"
print("all checks passed")
