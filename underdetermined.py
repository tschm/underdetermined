# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "matplotlib"]
# ///
"""Recovering x from its moving sums.

x_1, ..., x_N are i.i.d. N(0, sigma^2). We observe the n = N - 9 window sums

    s_j = x_j + x_{j+1} + ... + x_{j+9},   j = 1, ..., n,

i.e. s = A x with A the n x N moving-sum matrix. The conditional mean E[x | s] is the
minimum-norm solution A^+ s; the conditional covariance is sigma^2 (I - A^+ A).

1. Check the O(N) residue-class formula for E[x | s] and the conditional variances against pinv.
2. Conditioning of A: sigma_min ~ 5 pi / N, kappa ~ 2N / pi.
3. Accuracy of normal equations, seminormal equations, QR of A^T, SVD and LSQR for the
   minimum-norm solution as kappa(A) grows (random A with prescribed singular values) -> figure.
4. Gradient descent from x0 converges to x0 + A^+ (s - A x0).

Run:  uv run underdetermined.py
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_triangular
from scipy.sparse.linalg import lsqr
import sys
from fractions import Fraction

sys.path.insert(0, "fragments")
from mean_by_recursion import moving_sum as ms_sparse, conditional_mean  # noqa: E402
from kalman_smoother import kalman_smoother  # noqa: E402
from noisy_sums import ridge  # noqa: E402

rng = np.random.default_rng(0)
eps = np.finfo(float).eps
W = 10  # window length


def moving_sum(n, w=W):
    A = np.zeros((n, n + w - 1))
    for j in range(n):
        A[j, j:j + w] = 1.0
    return A


def conditional_mean(s, w=W):
    """E[x | s] in O(N) operations (0-based: residue class of i is i % w)."""
    n = len(s)
    N = n + w - 1
    c = np.zeros(N)  # x_i = p_{i % w} + c_i
    d = np.diff(s)  # x_{i+w} - x_i = s_{i+1} - s_i
    for i in range(w, N):
        c[i] = c[i - w] + d[i - w]
    Nr = np.array([len(range(r, N, w)) for r in range(w)])
    cbar = np.array([c[r::w].mean() for r in range(w)])
    mu = (s[0] + cbar.sum()) / np.sum(1.0 / Nr)  # enforces sum_r p_r = s_1
    p = mu / Nr - cbar
    return p[np.arange(N) % w] + c


def conditional_variance(N, sigma=1.0, w=W):
    Nr = np.array([len(range(r, N, w)) for r in range(w)])
    v = 1.0 / Nr - (1.0 / Nr**2) / np.sum(1.0 / Nr)
    return sigma**2 * v[np.arange(N) % w]


# 1. closed form against the pseudoinverse
print("1. moving sums: O(N) formula vs pinv")
for n in (11, 14, 95, 191, 1000):
    A = moving_sum(n)
    N = A.shape[1]
    x = rng.standard_normal(N)
    s = A @ x
    P = np.linalg.pinv(A)
    xd = P @ s
    e_mean = np.linalg.norm(conditional_mean(s) - xd) / np.linalg.norm(xd)
    e_var = np.abs(conditional_variance(N) - np.diag(np.eye(N) - P @ A)).max()
    r = x - xd
    resid = np.linalg.norm(A @ r)
    print(f"   n={n:5d} N={N:5d}  mean err {e_mean:.1e}  var err {e_var:.1e}  "
          f"|A(x - xhat)| {resid:.1e}  periodic: {np.allclose(r[W:], r[:-W])}")

# 2. conditioning
print("2. conditioning of the moving-sum matrix")
for n in (91, 391, 991, 1991):
    sv = np.linalg.svd(moving_sum(n), compute_uv=False)
    N = n + W - 1
    print(f"   N={N:5d}  sigma_max {sv[0]:.4f}  sigma_min*N {sv[-1] * N:.4f} (5pi = {5 * np.pi:.4f})"
          f"  kappa {sv[0] / sv[-1]:.1f} (2N/pi = {2 * N / np.pi:.1f})")
    lo = np.sin(np.pi / (2 * (-(-n // W) + 1)))               # sin(pi / (2 (ceil(n/10) + 1)))
    up = 5 * np.pi / (n + 1) * np.sqrt(1 + 45.6 / (n + 1))
    smax_lo = np.sqrt((100 * (n - 9) + 570) / n)
    assert lo <= sv[-1] <= up and smax_lo <= sv[0] <= 10
    print(f"           Proposition bounds: {lo * N:.4f}/N <= sigma_min <= {up * N:.4f}/N,"
          f"  {smax_lo:.4f} <= sigma_max <= 10")


# 3. accuracy of the methods on random matrices of prescribed condition
def ne(A, b):
    return A.T @ np.linalg.solve(A @ A.T, b)


def sne(A, b):
    R = np.linalg.qr(A.T, mode="r")
    return A.T @ solve_triangular(R, solve_triangular(R, b, trans="T"))


def qr(A, b):
    Q, R = np.linalg.qr(A.T)
    return Q @ solve_triangular(R, b, trans="T")


def svd(A, b):
    return np.linalg.pinv(A) @ b


def lsqr0(A, b):
    return lsqr(A, b, atol=eps, btol=eps, conlim=1e20, iter_lim=20 * A.shape[1])[0]


methods = {"normal equations": ne, "seminormal equations": sne, "QR of $A^T$": qr,
           "SVD": svd, "LSQR from $x=0$": lsqr0}
m, n = 50, 200
kappas = np.logspace(0, 12, 25)
err = {k: [] for k in methods}
for kappa in kappas:
    e = {k: [] for k in methods}
    for _ in range(5):
        U, _ = np.linalg.qr(rng.standard_normal((m, m)))
        V, _ = np.linalg.qr(rng.standard_normal((n, m)))
        A = (U * np.logspace(0, -np.log10(kappa), m)) @ V.T
        x = rng.standard_normal(n)
        b = A @ x
        xd = V @ (V.T @ x)  # exact projection onto range(A^T)
        for k, f in methods.items():
            e[k].append(np.linalg.norm(f(A, b) - xd) / np.linalg.norm(xd))
    for k in methods:
        err[k].append(np.median(e[k]))

print("3. relative error of the minimum-norm solution, m=50, n=200")
print(f"   {'kappa':>7}  " + "  ".join(f"{k[:10]:>10}" for k in methods))
for i in range(0, len(kappas), 4):
    print(f"   {kappas[i]:7.0e}  " + "  ".join(f"{err[k][i]:10.1e}" for k in methods))

fig, (axL, ax) = plt.subplots(1, 2, figsize=(11, 4.2))
for k, mk in zip(methods, "osd^v"):
    ax.loglog(kappas, np.maximum(err[k], eps / 10), marker=mk, ms=4, lw=1, label=k)
ax.loglog(kappas, eps * kappas, "k--", lw=0.8, label=r"$\varepsilon\,\kappa$")
ax.loglog(kappas, eps * kappas**2, "k:", lw=0.8, label=r"$\varepsilon\,\kappa^2$")
ax.set_ylim(1e-17, 10)
ax.set_xlabel(r"$\kappa(A)$")
ax.set_ylabel(r"$\|\hat x - x^\dagger\| / \|x^\dagger\|$")
ax.set_title(rf"Random ${m}\times{n}$ matrices")
ax.legend(fontsize=8, loc="upper left")
ax.grid(True, which="major", lw=0.3)


# the same comparison on the moving-sum matrix, against A^+ s computed exactly in rationals
def exact_mean(s):
    S = [Fraction(v) for v in s]
    N = len(S) + W - 1
    c = [Fraction(0)] * N
    for i in range(W, N):
        c[i] = c[i - W] + S[i - W + 1] - S[i - W]
    Nr = [len(range(r, N, W)) for r in range(W)]
    cbar = [sum(c[r::W], Fraction(0)) / Nr[r] for r in range(W)]
    mu = (S[0] + sum(cbar)) / sum(Fraction(1, k) for k in Nr)
    return np.array([float(mu / Nr[i % W] - cbar[i % W] + c[i]) for i in range(N)])


def dense_qr(A, b):
    return qr(A.toarray(), b)


def dense_sne(A, b):
    return sne(A.toarray(), b)


example = {"normal equations (banded)": (lambda A, b: ridge(b, 0.0), 10**5),
           "seminormal equations": (dense_sne, 3000), "QR of $A^T$": (dense_qr, 3000),
           "LSQR from $x=0$": (lsqr0, 10**4), "Kalman smoother": (lambda A, b: kalman_smoother(b)[0], 10**5),
           "$O(N)$ formula": (lambda A, b: conditional_mean(b), 10**5)}
Ns_ex = np.array([100, 300, 1000, 3000, 10000, 30000, 100000])
err_ex = {k: [] for k in example}
for N in Ns_ex:
    A = ms_sparse(N - W + 1)
    b = A @ rng.standard_normal(N)
    ref = exact_mean(b)
    for k, (f, cap) in example.items():
        err_ex[k].append(np.linalg.norm(f(A, b) - ref) / np.linalg.norm(ref) if N <= cap else np.nan)
print("3b. moving sums: relative error against exact A^+ s")
print(f"   {'N':>7}  " + "  ".join(f"{k[:10]:>10}" for k in example))
for i, N in enumerate(Ns_ex):
    print(f"   {N:7d}  " + "  ".join(f"{err_ex[k][i]:10.1e}" for k in example))
for k, mk in zip(example, "osdv*x"):
    axL.loglog(Ns_ex, np.maximum(err_ex[k], eps / 10), marker=mk, ms=4, lw=1, label=k)
kap = 2 * Ns_ex / np.pi
axL.loglog(Ns_ex, eps * kap, "k--", lw=0.8, label=r"$\varepsilon\,\kappa$")
axL.loglog(Ns_ex, eps * kap**2, "k:", lw=0.8, label=r"$\varepsilon\,\kappa^2$")
axL.set_ylim(1e-17, 1e-4)
axL.set_xlabel("$N$")
axL.set_ylabel(r"$\|\hat x - x^\dagger\| / \|x^\dagger\|$")
axL.set_title(r"Moving sums, $\kappa(A)\approx 2N/\pi$")
axL.legend(fontsize=7, loc="upper left")
axL.grid(True, which="major", lw=0.3)
fig.tight_layout()
fig.savefig("underdetermined.png", dpi=200)

# 4. gradient descent converges to the solution nearest its starting point
print("4. gradient descent on 0.5 |Ax - s|^2")
A = moving_sum(91)
s = A @ rng.standard_normal(A.shape[1])
Ap = np.linalg.pinv(A)
L = np.linalg.norm(A, 2) ** 2
for x0 in (np.zeros(A.shape[1]), rng.standard_normal(A.shape[1])):
    x = x0.copy()
    for _ in range(200000):
        x -= (A.T @ (A @ x - s)) / L
    print(f"   |x0| = {np.linalg.norm(x0):5.2f}:  |x - (x0 + A^+(s - A x0))| = "
          f"{np.linalg.norm(x - (x0 + Ap @ (s - A @ x0))):.1e}")

# 5. the example itself: posterior mean, bands and samples; error per entry against N
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.6, 1]})
N = 100
A = ms_sparse(N - W + 1)
x = rng.standard_normal(N)
s = A @ x
xhat = conditional_mean(s)
Nr = np.bincount(np.arange(N) % W)
sd = np.sqrt((1 / Nr - (1 / Nr**2) / np.sum(1 / Nr))[np.arange(N) % W])
i = np.arange(1, N + 1)
ax1.fill_between(i, xhat - 2 * sd, xhat + 2 * sd, color="C0", alpha=0.2, lw=0, label=r"$\pm2$ sd")
for k in range(3):
    xt = rng.standard_normal(N)
    ax1.plot(i, xt + conditional_mean(s - A @ xt), color="C1", lw=0.6, alpha=0.7,
             label="posterior samples" if k == 0 else None)
ax1.plot(i, xhat, color="C0", lw=1.2, label=r"$\mathbb{E}[x\mid s]$")
ax1.plot(i, x, "k.", ms=4, label="true $x$")
ax1.set_xlabel("$i$")
ax1.set_title(rf"Ten-term sums, $N={N}$, $\sigma=1$")
ax1.legend(fontsize=7, ncol=4, loc="lower left")
ax1.set_xlim(0, N + 1)
ax1.set_ylim(ax1.get_ylim()[0] - 1.0, ax1.get_ylim()[1])

Ns = np.unique(np.logspace(np.log10(20), np.log10(5000), 12).astype(int))
for tau, col in ((0.0, "C0"), (0.01, "C2"), (0.1, "C3")):
    mse = []
    for N in Ns:
        A = ms_sparse(N - W + 1)
        e = []
        for _ in range(100):
            x = rng.standard_normal(N)
            s = A @ x + tau * rng.standard_normal(N - W + 1)
            xh = conditional_mean(s) if tau == 0 else ridge(s, tau**2)
            e.append(np.mean((xh - x) ** 2))
        mse.append(np.mean(e))
    ax2.loglog(Ns, mse, "o-", color=col, ms=3, lw=1, label=rf"$\tau={tau:g}$")
ax2.loglog(Ns, 9 / Ns, "k--", lw=0.8, label=r"$9\sigma^2/N$")
th = (np.arange(2_000_000) + 0.5) / 2_000_000 * 2 * np.pi - np.pi   # midpoints avoid theta = 0
a2 = (np.sin(5 * th) / np.sin(th / 2)) ** 2
for tau, col in ((0.01, "C2"), (0.1, "C3")):
    floor = np.mean(tau**2 / (a2 + tau**2))                         # stationary limit, sigma = 1
    ax2.axhline(floor, color=col, ls=":", lw=0.9)
    print(f"   noise floor tau={tau}: integral {floor:.5f}, 0.631*tau = {np.cos(np.pi / 20) / np.sin(np.pi / 20) / 10 * tau:.5f}")
ax2.set_xlabel("$N$")
ax2.set_ylabel(r"mean squared error per entry")
ax2.set_title(r"Error of $\mathbb{E}[x\mid s]$, noise $\tau$ on the sums")
ax2.legend(fontsize=7)
ax2.grid(True, which="major", lw=0.3)
fig.tight_layout()
fig.savefig("example.png", dpi=200)
print("5. wrote example.png")
