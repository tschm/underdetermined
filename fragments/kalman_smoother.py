# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""E[x | s] and Var(x_i | s) by a Kalman filter and Rauch-Tung-Striebel smoother.

State xi_j = (x_j, ..., x_{j+9}); each step drops x_j and draws a new x_{j+10} ~ N(0, sigma^2).
Observation s_j = 1^T xi_j + e_j with e_j ~ N(0, tau^2); tau = 0 gives exact sums.
"""
import numpy as np


def kalman_smoother(s, sigma=1.0, tau=0.0, w=10):
    F = np.eye(w, k=1)                     # shift the window by one
    Qw = np.zeros((w, w))
    Qw[-1, -1] = sigma**2                  # the newly entering value
    h = np.ones(w)
    m, P = np.zeros(w), sigma**2 * np.eye(w)
    filt, pred = [], []
    for j, sj in enumerate(s):
        if j:
            m, P = F @ m, F @ P @ F.T + Qw
        pred.append((m, P))
        k = P @ h / (h @ P @ h + tau**2)   # Kalman gain
        m, P = m + k * (sj - h @ m), P - np.outer(k, h @ P)
        filt.append((m, P))
    smooth = [filt[-1]]
    for j in range(len(s) - 2, -1, -1):
        (mf, Pf), (mp, Pp), (ms, Ps) = filt[j], pred[j + 1], smooth[-1]
        J = np.linalg.solve(Pp, F @ Pf).T  # Pf F^T Pp^{-1}
        smooth.append((mf + J @ (ms - mp), Pf + J @ (Ps - Pp) @ J.T))
    smooth.reverse()
    x = np.r_[[m[0] for m, _ in smooth[:-1]], smooth[-1][0]]
    v = np.r_[[P[0, 0] for _, P in smooth[:-1]], np.diag(smooth[-1][1])]
    return x, v


if __name__ == "__main__":
    from mean_by_recursion import moving_sum, conditional_mean
    rng = np.random.default_rng(3)
    A = moving_sum(995)
    N = A.shape[1]
    s = A @ rng.standard_normal(N)
    x, v = kalman_smoother(s)
    Nr = np.bincount(np.arange(N) % 10)
    v_exact = (1 / Nr - (1 / Nr**2) / np.sum(1 / Nr))[np.arange(N) % 10]
    print("mean vs O(N) formula:", np.abs(x - conditional_mean(s)).max())
    print("variance vs formula: ", np.abs(v - v_exact).max(), " 9/N =", 9 / N)
