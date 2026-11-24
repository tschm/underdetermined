# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""E[x | s] for ten-term moving sums in O(N), checked against the pseudoinverse."""
import numpy as np
import scipy.sparse as sp


def moving_sum(n, w=10):
    """The n x (n + w - 1) matrix with w consecutive ones per row."""
    return sp.diags([1.0] * w, list(range(w)), shape=(n, n + w - 1), format="csr")


def conditional_mean(s, w=10):
    N = len(s) + w - 1
    e = np.zeros(N)
    e[w:] = np.diff(s)                     # x[i] - x[i-w] = s[i-w+1] - s[i-w]
    c = np.empty(N)                        # x[i] = p[i % w] + c[i]
    for r in range(w):
        c[r::w] = np.cumsum(e[r::w])
    cls = np.arange(N) % w
    Nr = np.bincount(cls, minlength=w)
    cbar = np.bincount(cls, weights=c, minlength=w) / Nr
    mu = (s[0] + cbar.sum()) / np.sum(1 / Nr)   # enforces sum(p) = s[0]
    return (mu / Nr - cbar)[cls] + c


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    A = moving_sum(991)
    x = rng.standard_normal(A.shape[1])
    s = A @ x
    xhat = conditional_mean(s)
    xref = np.linalg.pinv(A.toarray()) @ s
    print("difference to pinv:", np.linalg.norm(xhat - xref) / np.linalg.norm(xref))
    print("residual |A xhat - s|:", np.linalg.norm(A @ xhat - s))
