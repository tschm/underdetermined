# Solving Underdetermined Linear Systems

A technical note by Thomas Schmelzer.

Draw $x_1,\dots,x_N$ i.i.d. from $N(0,\sigma^2)$ and observe only the $n=N-9$ sums of ten
consecutive values. The note asks which of the infinitely many solutions of $Ax=s$ to report
and how to compute it:

- every solution is fixed by ten class levels summing to $s_1$; the null space is the
  ten-periodic zero-sum patterns;
- the Gaussian prior selects the minimum-norm solution $A^+s=\mathbb{E}[x\mid s]$, with
  conditional variance close to $9\sigma^2/N$ per entry, computable in $O(N)$;
- Kalman smoothing, direct and iterative solvers (normal equations, QR, seminormal equations,
  SVD, LSQR, gradient descent, Kaczmarz, circulant-preconditioned CG), timed up to $N=10^6$;
- posterior sampling, binary and sparse priors, and noisy sums, where the error per entry
  stops decaying with $N$.

## Layout

```text
underdetermined.tex     the note (LaTeX)
underdetermined.py      figures and checks: Figures 1-2, Table 1, gradient descent
example.png             Figure 1 (generated)
underdetermined.png     Figure 2 (generated)
fragments/              one self-contained PEP 723 script per method, listed in the appendix
```

## Build

```bash
pdflatex underdetermined.tex && pdflatex underdetermined.tex
```

CI runs every script, builds the PDF on every push, and on pushes to `main` replaces the
orphan branch [`paper`](../../tree/paper) with a single commit that contains only
`underdetermined.pdf`.

## Reproduce

Every script carries PEP 723 inline metadata, so [uv](https://docs.astral.sh/uv/) installs its
dependencies on the fly:

```bash
uv run underdetermined.py                 # regenerates both figures, prints all checks
uv run fragments/mean_by_recursion.py     # O(N) conditional mean vs pseudoinverse
uv run fragments/kalman_smoother.py       # Kalman/RTS smoother vs closed form
uv run fragments/qr_seminormal.py         # QR, seminormal and normal equations
uv run fragments/pcg_circulant.py         # CG with T. Chan's circulant preconditioner
uv run fragments/posterior_samples.py     # Matheron's rule
uv run fragments/binary_recovery.py       # exact recovery of 0/1 values
uv run fragments/noisy_sums.py            # Kalman vs ridge with noisy sums
uv run fragments/kaczmarz.py [sweeps]     # cyclic and randomised Kaczmarz
uv run fragments/timings.py               # Table 3, about four minutes
```

Run the fragments from the repository root or from `fragments/`; the later ones import
`mean_by_recursion.py`.
