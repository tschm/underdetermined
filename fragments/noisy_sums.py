# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Noisy sums s = A x + e, e ~ N(0, tau^2 I): the Kalman smoother against ridge regression.

E[x | s] = A^T (A A^T + lambda I)^{-1} s with lambda = tau^2 / sigma^2, solved with the banded
Cholesky factorisation of A A^T + lambda I. Also reports the root-mean-square error per entry.
"""
import numpy as np
from scipy.linalg import solveh_banded
from mean_by_recursion import moving_sum, conditional_mean
from kalman_smoother import kalman_smoother


def ridge(s, lam, w=10):
    n = len(s)
    ab = np.zeros((w, n))                  # upper banded storage of A A^T + lam I
    for d in range(w):
        ab[w - 1 - d, d:] = w - d
    ab[w - 1] += lam
    return moving_sum(n, w).T @ solveh_banded(ab, s)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    sigma, n = 1.0, 991
    A = moving_sum(n)
    N = A.shape[1]
    x = sigma * rng.standard_normal(N)
    for tau in (0.0, 0.01, 0.1, 1.0):
        s = A @ x + tau * rng.standard_normal(n)
        xk, vk = kalman_smoother(s, sigma, tau)
        xr = ridge(s, tau**2 / sigma**2) if tau else conditional_mean(s)
        Ad = A.toarray()                       # dense check of the variances
        G = Ad @ Ad.T + tau**2 / sigma**2 * np.eye(n)
        v = sigma**2 * (1 - np.einsum("ij,ji->i", Ad.T, np.linalg.solve(G, Ad)))
        print(f"tau={tau:4.2f}: |kalman - ridge| {np.abs(xk - xr).max():.1e}  "
              f"|var - exact| {np.abs(vk - v).max():.1e}  "
              f"rmse {np.sqrt(np.mean((xk - x) ** 2)):.3f}  sqrt(mean var) {np.sqrt(v.mean()):.3f}")
