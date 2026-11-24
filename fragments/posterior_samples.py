# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Exact samples of x | s by Matheron's rule: x~ + A^+ (s - A x~) with x~ ~ N(0, sigma^2 I)."""
import numpy as np
from mean_by_recursion import moving_sum, conditional_mean

rng = np.random.default_rng(5)
A = moving_sum(991)
N = A.shape[1]
s = A @ rng.standard_normal(N)             # the data
xhat = conditional_mean(s)

draws = np.array([xt + conditional_mean(s - A @ xt) for xt in rng.standard_normal((4000, N))])
print("max |A x - s| over samples:", np.abs(draws @ A.T.toarray() - s).max())
print("mean of samples vs xhat:   ", np.abs(draws.mean(0) - xhat).max())
print("average variance:", draws.var(0).mean(), " theory 9/N =", 9 / N)
r = draws[0] - xhat
print("sample minus mean is 10-periodic:", np.allclose(r[10:], r[:-10]))
