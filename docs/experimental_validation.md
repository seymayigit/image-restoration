# Experimental validation

How much detail do the solvers restore, and how much computation does each
require? We compare steepest descent (SD) and conjugate gradient (CG) on the
same observations, starting both methods from the observed image.

## Test design

[Preprocessing](../src/preprocessing.py) converts five [Kodak images](https://r0k.us/graphics/kodak/)
(02, 04, 05, 13 and 23) to grayscale, takes a square center crop and resizes
it to 128 by 128 pixels. The processed array is the clean reference. The
[experiment runner](../src/run_experiments.py) uses floating-point arrays
for evaluation so that rounding and clipping for display do not affect scores.

| Task | Observation | Regularization weight |
| --- | --- | ---: |
| Denoising | Add zero-mean Gaussian noise, standard deviation 0.05, seed 42 | 0.1 |
| Deblurring | Apply a known Gaussian filter, standard deviation 2 pixels, reflected boundaries, no added noise | 0.001 |

Each method stops when the gradient norm reaches $10^{-6}$ or after 1,000
updates. The convergence column counts only runs meeting the norm threshold.
Five images, two tasks and two solvers yield 20 baseline cases. The other
56 cases probe [parameter sensitivity](sensitivity_analysis.md) on image 02.
The recorded runtime for each case is the median of three solver calls.
Repeating a call measures timing variation without adding new images.

## Measuring recovery

Let $u$ be the clean image, $v$ the observation or reconstruction, and
$N=16{,}384$. The nominal intensity range is one.

$$
\mathrm{MSE}=\frac{1}{N}\sum_{i=1}^{N}(u_i-v_i)^2,\qquad
\mathrm{PSNR}=10\log_{10}(1/\mathrm{MSE})\ \mathrm{dB}.
$$

Lower MSE and higher PSNR both indicate smaller pixel errors. SSIM also
compares local brightness, contrast and structure. Its local score is

$$
\mathrm{SSIM}(u,v)=
\frac{(2\mu_u\mu_v+C_1)(2\sigma_{uv}+C_2)}
{(\mu_u^2+\mu_v^2+C_1)(\sigma_u^2+\sigma_v^2+C_2)}.
$$

Here $\mu$ denotes a window mean, $\sigma^2$ a variance and $\sigma_{uv}$
the covariance. For unit range, $C_1=0.01^2$ and $C_2=0.03^2$. The reported
score averages local scores, with 1 indicating a perfect match.

## Five-image averages

| Task | Output | MSE | PSNR (dB) | SSIM | Updates | Time (ms) | Converged |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Denoising | Input | 0.002518 | 25.990 | 0.6708 | — | — | — |
| Denoising | SD | 0.001489 | 28.277 | 0.7534 | 11.0 | 2.345 | 5/5 |
| Denoising | CG | 0.001489 | 28.277 | 0.7534 | 8.4 | 2.373 | 5/5 |
| Deblurring | Input | 0.003907 | 25.365 | 0.7145 | — | — | — |
| Deblurring | SD | 0.001621 | 29.432 | 0.8827 | 1,000 | 1,037.912 | 0/5 |
| Deblurring | CG | 0.001620 | 29.436 | 0.8828 | 127.8 | 119.266 | 5/5 |

[Per-image records](../results/experiments/tables/full_dataset_results.csv)
and [summary](../results/experiments/tables/summary_results.csv) give each
image equal weight. Mean percentage MSE reduction averages the five individual
percentages. Taking a percentage from the two mean MSE values would weight
images with larger initial errors more heavily.

Both solvers reduced denoising MSE by 40.83% on average. For deblurring,
the reductions were 60.51% for SD and 60.55% for CG. Compare the outputs
below with the [gradient histories](../results/experiments/graphs/kodim05_deblurring_convergence.png)
to see why visual quality and numerical convergence need separate measures.

![Image 05 denoising comparison](../results/experiments/images/kodim05_denoising.png)
![Image 05 deblurring comparison](../results/experiments/images/kodim05_deblurring.png)

## Reproduction checks

Run `python src/validate_results.py` from the repository root with NumPy and
pandas installed. The [validator](../src/validate_results.py) reconciles
the five case tables with the combined CSV, checks metric identities and
stopping flags, then recomputes the four baseline summaries. It reads only
recorded data. It cannot verify timing or reconstruct SSIM from MSE.

A separate replay ran each of the 76 cases once using the stored arrays,
NumPy 2.3.5 and SciPy 1.17.0. All convergence flags matched. The CG run for
deblurring image 02 at $\lambda=0.0005$ took 159 updates versus 161 recorded.
The other 75 counts matched. The largest absolute PSNR difference across
the replay was below 0.000004 dB. The tables above retain the original runs.
