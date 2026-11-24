# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Kaczmarz from x = 0 for the moving sums: cyclic and randomised sweeps.

Both converge to A^+ s. For the randomised method (rows drawn uniformly, since all rows have
norm^2 = 10) Strohmer and Vershynin bound the expected squared error after k projections by
(1 - sigma_min^2 / |A|_F^2)^k times the initial one; the script prints that bound alongside.

Usage: uv run kaczmarz.py [sweeps]   (default 1000; one sweep = n projections)
"""
import sys
import numpy as np

n, w = 991, 10
A = np.zeros((n, n + w - 1))
for j in range(n):
    A[j, j:j + w] = 1.0
s = A @ np.random.default_rng(0).standard_normal(n + w - 1)
xd = np.linalg.pinv(A) @ s
rate = 1 - np.linalg.svd(A, compute_uv=False)[-1] ** 2 / np.sum(A**2)

sweeps = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
rng = np.random.default_rng(1)
xc, xr = np.zeros(n + w - 1), np.zeros(n + w - 1)
for sweep in range(1, sweeps + 1):
    for j in range(n):                     # cyclic: windows in order
        xc[j:j + w] += (s[j] - xc[j:j + w].sum()) / w
    for j in rng.integers(0, n, n):        # randomised: windows drawn uniformly
        xr[j:j + w] += (s[j] - xr[j:j + w].sum()) / w
    if sweep in (10, 100, 1000, 10000, 100000) or sweep == sweeps:
        ec, er = (np.linalg.norm(x - xd) / np.linalg.norm(xd) for x in (xc, xr))
        print(f"sweep {sweep:6d}: cyclic {ec:.1e}  randomised {er:.1e}  "
              f"bound sqrt(E err^2) <= {np.sqrt(rate ** (sweep * n)):.2f}")
