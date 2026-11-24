# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""E[x | s] and Var(x_i | s) by a Kalman filter and Rauch-Tung-Striebel smoother.

State xi_j = (x_j, ..., x_{j+9}); each step drops x_j and draws a new x_{j+10} ~ N(0, sigma^2).
Observation s_j = 1^T xi_j + e_j with e_j ~ N(0, tau^2); tau = 0 gives exact sums.
With phi != 0 the prior is AR(1), x_{i+1} = phi x_i + innovation, still with Var(x_i) = sigma^2.
"""
import numpy as np


def kalman_smoother(s, sigma=1.0, tau=0.0, w=10, phi=0.0):
    F = np.eye(w, k=1)                     # shift the window by one
    F[-1, -1] = phi                        # AR(1): new value depends on the last one
    Qw = np.zeros((w, w))
    Qw[-1, -1] = sigma**2 * (1 - phi**2)   # the newly entering value
    h = np.ones(w)
    lag = np.subtract.outer(np.arange(w), np.arange(w))
    m, P = np.zeros(w), sigma**2 * phi ** np.abs(lag)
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

    # AR(1) prior: compare with the dense formula Sigma A^T (A Sigma A^T)^{-1} s
    phi = 0.8
    Ad = A.toarray()
    Sigma = phi ** np.abs(np.subtract.outer(np.arange(N), np.arange(N)))
    L = np.linalg.cholesky(Sigma)
    x_true = L @ rng.standard_normal(N)
    s = Ad @ x_true
    G = Sigma @ Ad.T
    x_dense = G @ np.linalg.solve(Ad @ G, s)
    v_dense = np.diag(Sigma - G @ np.linalg.solve(Ad @ G, G.T))
    x, v = kalman_smoother(s, phi=phi)
    print(f"AR(1) phi={phi}: mean vs dense {np.abs(x - x_dense).max():.1e}, "
          f"variance vs dense {np.abs(v - v_dense).max():.1e}")
    err_ar, err_iid = 0.0, 0.0
    for _ in range(200):
        x_true = L @ rng.standard_normal(N)
        s = Ad @ x_true
        err_ar += np.mean((kalman_smoother(s, phi=phi)[0] - x_true) ** 2) / 200
        err_iid += np.mean((conditional_mean(s) - x_true) ** 2) / 200
    print(f"  error per entry over 200 draws: AR(1) smoother {err_ar:.2e} "
          f"(posterior variance {v.mean():.2e}), i.i.d. formula {err_iid:.2e}")
