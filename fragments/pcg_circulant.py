# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy>=1.12"]
# ///
"""CG on A A^T y = s, without and with T. Chan's circulant preconditioner applied by FFT."""
import numpy as np
from scipy.sparse.linalg import LinearOperator, cg
from mean_by_recursion import moving_sum, conditional_mean

n = 991
A = moving_sum(n)
s = A @ np.random.default_rng(4).standard_normal(A.shape[1])
G = (A @ A.T).tocsr()                      # Toeplitz, entries max(0, 10 - |j - k|)

t = G[:, [0]].toarray().ravel()            # first column
k = np.arange(1, n)
c = np.r_[t[0], ((n - k) * t[k] + k * t[n - k]) / n]   # optimal circulant
lam = np.fft.fft(c).real                   # its eigenvalues
M = LinearOperator((n, n), matvec=lambda r: np.fft.ifft(np.fft.fft(r) / lam).real)

xref = conditional_mean(s)
for name, P in [("CG", None), ("PCG (circulant)", M)]:
    its = []
    y, _ = cg(G, s, rtol=1e-12, M=P, maxiter=10 * n, callback=lambda _: its.append(1))
    err = np.linalg.norm(A.T @ y - xref) / np.linalg.norm(xref)
    print(f"{name:>16}: {len(its):5d} iterations, relative error {err:.1e}")
