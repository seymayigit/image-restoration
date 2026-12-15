# Image restoration as a least-squares problem

A noisy photograph contains random intensity changes that can hide faint detail.
A blurred photograph spreads information from each pixel over its neighbors.
Can we recover useful detail in both cases with one model? We compare how
steepest descent (SD) and conjugate gradient (CG) solve the same objective
for each observation. Knowing the clean image lets us evaluate the result
without giving that image to either solver.

## What the camera model represents

[Preprocessing](../src/preprocessing.py) converts each Kodak image to grayscale,
takes a square center crop and resizes it to $128 \times 128$. We write the
clean image as $x_{\mathrm{true}}$ and the observed image as

$$
y = A x_{\mathrm{true}} + \varepsilon.
$$

The [baseline experiments](../src/run_experiments.py) use two separate scenarios.

| Task | Forward operator $A$ | Perturbation $\varepsilon$ | Weight $\lambda$ |
| --- | --- | --- | --- |
| Denoising | Identity | Independent, zero-mean Gaussian noise with standard deviation 0.05 | 0.1 |
| Deblurring | Known Gaussian blur with standard deviation 2 pixels and reflected boundaries | Zero | 0.001 |

The deblurring solver knows the same blur kernel that generated the observation.
The baseline therefore tests recovery under a known blur. It leaves the effects
of kernel mismatch and simultaneous noise and blur open.

## What the optimizer chooses

Stack the rows of an $h \times w$ image into a vector with $N=hw$ entries.
The decision variable $x$ contains all $N=16{,}384$ estimated intensities.
The [implemented objective](../src/objective.py) is

$$
\min_{x \in \mathbb{R}^{N}} f(x)
= \lVert Ax-y\rVert_2^2 + \lambda \lVert Dx\rVert_2^2.
$$

- **Data fidelity** measures how well the candidate reproduces the observation.
  In deblurring we compare the *reblurred* candidate with the blurred input.
- **Smoothness** penalizes large differences between neighboring intensities.
  $D$ stacks the horizontal and vertical forward differences. It has
  $h(w-1)+(h-1)w$ rows, one per adjacent pixel pair, with no wraparound.

For example, a row with intensities $[0.2,0.2,0.8]$ contributes
$0^2+0.6^2=0.36$ to the horizontal penalty. The same penalty applies whether
the jump comes from noise or a real edge. Increasing $\lambda$ can suppress
noise but also soften edges. With a small weight, the solver can recover
more detail at the cost of greater sensitivity to weakly observed features.

## Constraints and evaluation

The feasible set is all of $\mathbb{R}^{N}$. The clean images use a nominal
intensity range of $[0,1]$. Preprocessing preserves the floating-point
observations in `.npy` files and clips the noisy PNG previews for display.
Neither solver projects its iterates onto an intensity interval.

The optimizer sees only $y$, the forward model and the regularization weight.
We use the clean image afterward to measure MSE, PSNR and SSIM. A small
gradient tells us how closely the solver has minimized $f$. The quality
metrics tell us how closely its answer resembles the original image.

[Next: convexity and the optimal solution](convexity_analysis.md)
