# Solving the restoration system

[Positive definiteness](convexity_analysis.md) lets us minimize the quadratic
by solving $Qx=b$. Both methods initialize $x_0=y$ and evaluate $Qv$ without
forming $Q$. At the start of each iteration they record $f(x_k)$ and the
Euclidean gradient norm. The [baseline](../src/run_experiments.py) stops at
$\lVert Qx_k-b\rVert_2\le 10^{-6}$ or after 1,000 updates. Only the first
condition counts as convergence.

## Steepest descent with exact line search

[Steepest descent](../src/steepest_descent.py) moves in the direction of
greatest instantaneous decrease, $-g_k$, where $g_k=Qx_k-b$. Along this line,

$$
f(x_k-\alpha g_k)=f(x_k)-\alpha g_k^\top g_k+
\tfrac12\alpha^2 g_k^\top Qg_k.
$$

Differentiating with respect to $\alpha$ and setting the derivative to zero
gives the step below. For a nonzero gradient the denominator is positive.

```text
x = y
while the gradient tolerance and update limit both remain unmet:
    g = Qx - b
    alpha = (gᵀg) / (gᵀQg)
    x = x - alpha g
```

This method needs only the current gradient to select its direction. Exact
line search makes successive gradients orthogonal. On a long, narrow
quadratic contour, the iterates can repeatedly cross the valley while
making little progress along it.

## Conjugate gradient

[Conjugate gradient](../src/conjugate_gradient.py) starts with residual
$r_0=b-Qx_0$ and direction $p_0=r_0$. Minimizing along $p_k$ gives
$\alpha_k=p_k^\top r_k/(p_k^\top Qp_k)$. In exact arithmetic, $r_k$ is
orthogonal to previous directions, so $p_k^\top r_k=r_k^\top r_k$.

Choose $p_{k+1}=r_{k+1}+\beta_k p_k$ so that $p_{k+1}^\top Qp_k=0$.
Using $Qp_k=(r_k-r_{k+1})/\alpha_k$ and orthogonality of successive
residuals gives

$$
\beta_k=-\frac{r_{k+1}^\top Qp_k}{p_k^\top Qp_k}
       =\frac{r_{k+1}^\top r_{k+1}}{r_k^\top r_k}.
$$

```text
x = y
r = b - Qx
p = r
while the gradient tolerance and update limit both remain unmet:
    q = Qp
    alpha = (rᵀr) / (pᵀq)
    x = x + alpha p
    r_new = r - alpha q
    beta = (r_newᵀr_new) / (rᵀr)
    p = r_new + beta p
    r = r_new
```

The directions are mutually $Q$-conjugate in exact arithmetic. Each new
step preserves the minimization along earlier directions. CG maintains an
extra direction vector and relies on a symmetric positive definite system.
Rounding can erode conjugacy, so the implementation recomputes the true
gradient norm for the stopping test.

## Why the two tasks behave differently

Let $e_k=x_k-x^\star$, $\lVert e\rVert_Q=\sqrt{e^\top Qe}$ and
$\kappa=\lambda_{\max}(Q)/\lambda_{\min}(Q)$. The standard worst-case
bounds for an SPD quadratic in exact arithmetic are

$$
\begin{aligned}
\text{SD:}\quad \lVert e_k\rVert_Q &\le
\left(\frac{\kappa-1}{\kappa+1}\right)^k\lVert e_0\rVert_Q, \\
\text{CG:}\quad \lVert e_k\rVert_Q &\le
2\left(\frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}\right)^k\lVert e_0\rVert_Q.
\end{aligned}
$$

See Nocedal and Wright, *Numerical Optimization*, 2nd ed., Chapters 3 and 5.
These bounds describe energy error. Actual stopping times also depend on
the eigenvalue distribution, initial error and gradient tolerance.

| Baseline task | Computed $\kappa$ | Mean SD updates | Mean CG updates |
| --- | ---: | ---: | ---: |
| Denoising, $\lambda=0.1$ | 1.80 | 11.0 | 8.4 |
| Deblurring, $\lambda=0.001$ | 506.44 | 1,000 (limit) | 127.8 |

For denoising, $A=I$ gives curvature of at least 2 in every direction.
Blur attenuates high spatial frequencies. With the smaller deblurring
weight, some directions have very low curvature while the constant mode
retains curvature 2. The larger condition number helps explain why CG
saves many more iterations in the second problem. Both the operator and
the weight change between these experiments.

In the [five-image results](../results/experiments/tables/summary_results.csv),
SD reached the limit on all five deblurring images. Its mean PSNR was still
within 0.004 dB of CG's. PSNR measures error against the clean image, while
the stopping rule measures stationarity. The recorded 8.7-fold runtime
ratio compares capped SD runs with converged CG runs. It does not measure
time to the same numerical tolerance. For denoising the two runtimes were
both about 2.4 ms, despite CG using fewer steps.

## Reproducing the numerical checks

From the repository root, with NumPy and SciPy installed, run

```bash
python src/verify_optimality.py
```

The script uses a seeded $6 \times 8$ image for each task. It independently
constructs explicit blur and difference matrices and solves

$$
\min_x\left\|
\begin{bmatrix}A\\ \sqrt{\lambda}D\end{bmatrix}x-
\begin{bmatrix}y\\0\end{bmatrix}
\right\|_2^2
$$

with `numpy.linalg.lstsq`. It checks the objective, gradient, Hessian action
and positive definiteness, then compares both solvers with the reference.
A failed check raises an exception. For this correctness test, the gradient
tolerance is $10^{-10}$, the update limit is 20,000 and the required
relative solution error is below $10^{-7}$. These settings allow SD to
finish without changing the Kodak benchmark.

For the $128 \times 128$ condition numbers, the script diagonalizes the
one-dimensional difference Gram matrix and verifies that the same basis
diagonalizes the reflected blur. If $d_i$ and $a_i$ are their respective
eigenvalues, separability gives the two-dimensional Hessian eigenvalues
$2[(a_i a_j)^2+\lambda(d_i+d_j)]$. The script checks this construction
against the full small-grid spectrum before using it on the baseline grid.
No dataset download or benchmark rerun is needed.
