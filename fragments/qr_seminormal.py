# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy"]
# ///
"""Minimum-norm solution by QR of A^T and by the seminormal equations."""
import numpy as np
from scipy.linalg import qr, solve_triangular

n, w = 991, 10
A = np.zeros((n, n + w - 1))
for j in range(n):
    A[j, j:j + w] = 1.0
rng = np.random.default_rng(2)
s = A @ rng.standard_normal(n + w - 1)

Q, R = qr(A.T, mode="economic")            # A^T = QR
x_qr = Q @ solve_triangular(R, s, trans="T")

R = qr(A.T, mode="r")[0][:n]               # keep R, discard Q
y = solve_triangular(R, solve_triangular(R, s, trans="T"))
x_sne = A.T @ y                            # R^T R y = s,  x = A^T y

x_ne = A.T @ np.linalg.solve(A @ A.T, s)   # normal equations, for comparison
for name, x in [("QR", x_qr), ("seminormal", x_sne), ("normal", x_ne)]:
    print(f"{name:>10}: |Ax - s| = {np.linalg.norm(A @ x - s):.1e}, |x| = {np.linalg.norm(x):.6f}")
