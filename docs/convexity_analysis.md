# Why the restoration problem has a unique solution

For either [observation model](problem_formulation.md), the decision variable
is an unrestricted vector $x \in \mathbb{R}^N$. The feasible set is nonempty
and convex, but unbounded. To show that a minimum exists, we need to examine
the curvature of the objective.

## Gradient and Hessian

Expanding the two squared norms gives

$$
\begin{aligned}
f(x) &= x^\top (A^\top A+\lambda D^\top D)x
        -2y^\top Ax+y^\top y \\
     &= \tfrac12 x^\top Qx-b^\top x+y^\top y, \\
Q &= 2(A^\top A+\lambda D^\top D), \qquad b=2A^\top y.
\end{aligned}
$$

Since $Q$ is symmetric, differentiation gives

$$
\nabla f(x)=2A^\top(Ax-y)+2\lambda D^\top Dx=Qx-b,
\qquad \nabla^2 f(x)=Q.
$$

These factors of two match `gradient`, `apply_Q` and `compute_b` in
[objective.py](../src/objective.py). They matter for the absolute gradient
tolerance. The identity and the symmetric Gaussian filter with the selected
reflected boundary rule both satisfy $A^\top=A$. A different blur kernel or
boundary rule would require checking the adjoint again.

## Positive definiteness

For every vector $v$,

$$
v^\top Qv=2\lVert Av\rVert_2^2+2\lambda\lVert Dv\rVert_2^2.
$$

Both baseline weights are positive. The expression can vanish only when
$Av=0$ and $Dv=0$ simultaneously.

1. $Dv=0$ forces every pair of neighboring pixels to agree. The rectangular
   grid is connected, so $v=c\mathbf{1}$ for some constant $c$.
2. The identity preserves constants. The normalized Gaussian filter also
   preserves them because reflecting a constant image keeps it constant.
   Thus $A(c\mathbf{1})=c\mathbf{1}$ in either experiment.
3. If $Av=0$ as well, then $c=0$. Hence $\ker(A)\cap\ker(D)=\{0\}$.

It follows that $Q$ is positive definite. The smoothness term alone would
leave the mean intensity undetermined. The data term fixes this remaining
degree of freedom. This proof does not require the blur to be invertible.

## Existence, uniqueness and closed form

Positive definiteness makes $Q$ invertible. The stationarity equation
$Qx^\star=b$ has the solution

$$
x^\star=(A^\top A+\lambda D^\top D)^{-1}A^\top y.
$$

For any $x$, substitution of $b=Qx^\star$ gives the exact objective gap

$$
f(x)-f(x^\star)=\tfrac12(x-x^\star)^\top Q(x-x^\star).
$$

This gap is strictly positive for every $x\ne x^\star$, proving existence
and uniqueness of the global minimizer. Both solvers target this same image.
Regularization can make that image differ from the original even if the
numerical error is negligible.

A dense $16{,}384 \times 16{,}384$ Hessian in double precision would occupy
2 GiB before factorization. The [iterative methods](optimization_methods.md)
instead evaluate $Qv$ using filtering and local differences. The
[verification script](../src/verify_optimality.py) uses a dense reference
solve only on a small grid.
