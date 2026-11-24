# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""If x is 0/1, the window sums usually determine x exactly."""
import numpy as np
from mean_by_recursion import moving_sum, conditional_mean

w = 10
rng = np.random.default_rng(6)
A = moving_sum(191)
N = A.shape[1]
x = rng.integers(0, 2, N).astype(float)
s = A @ x

e = np.zeros(N)
e[w:] = np.diff(s)
c = np.empty(N)                            # x[i] = p[i % w] + c[i]
for r in range(w):
    c[r::w] = np.cumsum(e[r::w])
lo = np.array([c[r::w].min() for r in range(w)])
hi = np.array([c[r::w].max() for r in range(w)])
p = -lo                                    # forced whenever hi - lo == 1
free = np.flatnonzero(hi == lo)            # constant classes: p in {-lo, 1 - lo}
if len(free) == 1:                         # one free class: fixed by sum(p) = s[0]
    p[free] = s[0] - (p.sum() - p[free])
print("ambiguous classes:", len(free))
print("exact recovery:   ", np.array_equal(p[np.arange(N) % w] + c, x))
print("error of E[x | s] under the Gaussian prior:",
      np.abs(conditional_mean(s) - x).max())
