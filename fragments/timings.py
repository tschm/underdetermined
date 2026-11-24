# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy>=1.12"]
# ///
"""Wall-clock time and accuracy of the methods for N = 10^3 ... 10^6 (reference: O(N) formula).

Methods too slow or too memory-hungry at a given size are skipped and printed as '-'.
"""
import platform
import time
import numpy as np
import scipy
from scipy.linalg import qr, solve_triangular, solveh_banded
from scipy.sparse.linalg import LinearOperator, cg, lsqr
from mean_by_recursion import moving_sum, conditional_mean
from kalman_smoother import kalman_smoother

W = 10
pcg_its = {}


def normal_banded(A, s):
    n = len(s)
    ab = np.zeros((W, n))
    for d in range(W):
        ab[W - 1 - d, d:] = W - d          # A A^T in upper banded storage
    return A.T @ solveh_banded(ab, s)


def pcg_circulant(A, s):
    n = len(s)
    G = (A @ A.T).tocsr()
    t = np.zeros(n)
    t[:W] = W - np.arange(W)
    k = np.arange(1, n)
    lam = np.fft.fft(np.r_[t[0], ((n - k) * t[k] + k * t[n - k]) / n]).real
    M = LinearOperator((n, n), matvec=lambda r: np.fft.ifft(np.fft.fft(r) / lam).real)
    its = []
    y = cg(G, s, rtol=1e-12, M=M, maxiter=n, callback=lambda _: its.append(1))[0]
    pcg_its[n + W - 1] = len(its)
    return A.T @ y


def lsqr0(A, s):
    return lsqr(A, s, atol=1e-14, btol=1e-14, iter_lim=50 * A.shape[1])[0]


def qr_dense(A, s):
    Q, R = qr(A.toarray().T, mode="economic")
    return Q @ solve_triangular(R, s, trans="T")


methods = {
    "O(N) formula": (conditional_mean, 10**7),
    "Kalman smoother": (lambda A, s: kalman_smoother(s)[0], 10**5),
    "banded normal eqs": (normal_banded, 10**7),
    "PCG, circulant": (pcg_circulant, 10**6),
    "LSQR": (lsqr0, 10**4),
    "dense QR": (qr_dense, 10**3),
}
sizes = [10**3, 10**4, 10**5, 10**6]
print(f"{platform.platform()}, {platform.processor() or platform.machine()}, Python {platform.python_version()}, "
      f"NumPy {np.__version__}, SciPy {scipy.__version__}")
print(f"{'method':>18} " + " ".join(f"{'N=1e%d' % np.log10(N):>18}" for N in sizes))
rng = np.random.default_rng(8)
data = {}
for N in sizes:
    A = moving_sum(N - W + 1)
    s = A @ rng.standard_normal(N)
    data[N] = (A, s, conditional_mean(s))
for name, (f, cap) in methods.items():
    row = []
    for N in sizes:
        if N > cap:
            row.append(f"{'-':>18}")
            continue
        A, s, ref = data[N]
        args = (s,) if name == "O(N) formula" else (A, s)
        best = np.inf
        for _ in range(3):
            t0 = time.perf_counter()
            x = f(*args)
            best = min(best, time.perf_counter() - t0)
            if best > 1:
                break
        err = np.linalg.norm(x - ref) / np.linalg.norm(ref)
        row.append(f"{best:9.3g}s ({err:.0e})")
    print(f"{name:>18} " + " ".join(row), flush=True)
print("PCG iterations:", pcg_its)
