# Sensitivity to restoration and solver settings

All parameter sweeps use Kodak image 02. Each sweep varies one setting
relative to the [baseline](experimental_validation.md). The results below
describe this image and the sampled settings. The best value in a sweep
may lie at an endpoint.

## Regularization changes the image being sought

Selected rows from the [weight sweep](../results/experiments/tables/lambda_analysis.csv)
show opposite trends in the two tasks. CG met the stopping tolerance in
every row, so the scores reflect the effect of the model weight.

| Task | Weight | CG PSNR (dB) | CG SSIM | CG updates | SD updates |
| --- | ---: | ---: | ---: | ---: | ---: |
| Denoising | 0.001 | 26.027 | 0.4694 | 2 | 2 |
| Denoising | 0.1 | 28.510 | 0.5851 | 8 | 11 |
| Denoising | 1 | 31.923 | 0.8157 | 25 | 60 |
| Deblurring | 0.0001 | 34.748 | 0.9248 | 291 | 1,000* |
| Deblurring | 0.001 | 33.748 | 0.9083 | 122 | 1,000* |
| Deblurring | 0.1 | 31.209 | 0.8490 | 20 | 47 |

An asterisk marks a run that reached the update limit above tolerance.

For denoising, stronger smoothing reduced the effect of pixel noise over
this range. For blur without added noise, weak regularization preserved
more fine detail but required more updates. At the smallest deblurring
weight, SD stopped at 34.363 dB while CG reached 34.748 dB. This gap is
much larger than the baseline gap, so a fixed iteration cap can affect
the apparent ranking of image quality.

## Noise and blur affect different parts of the model

- **[Noise](../results/experiments/tables/noise_analysis.csv).** The experiment
  scales one seeded noise pattern. As the standard deviation rose from 0.01
  to 0.20, CG's restored PSNR fell from 40.74 to 16.56 dB, but its update
  count changed only from 8 to 9. Changing the observation changes the
  right-hand side of the linear system while leaving its Hessian fixed.
- **[Blur](../results/experiments/tables/blur_analysis.csv).** Increasing the
  Gaussian width changes the operator itself. At widths 0.5, 1, 2 and 3
  pixels, CG used 19, 85, 122 and 155 updates. SD used 42 and 765 updates
  at the first two widths and hit the 1,000-step cap at the last two.
  Wider blur attenuates more high-frequency detail.

## What does a tighter stopping test buy?

[Deblurring tolerance sweep](../results/experiments/tables/tolerance_analysis.csv)
at weight 0.001 and blur width 2 pixels.

| Gradient tolerance | SD updates | CG updates | CG PSNR (dB) | CG SSIM |
| --- | ---: | ---: | ---: | ---: |
| 1e-2 | 65 | 22 | 33.40112 | 0.90046 |
| 1e-4 | 657 | 72 | 33.74484 | 0.90822 |
| 1e-6 | 1,000* | 122 | 33.74777 | 0.90827 |
| 1e-8 | 1,000* | 172 | 33.74778 | 0.90828 |

Tightening the threshold from 1e-4 to 1e-8 cost CG 100 extra updates for
less than 0.003 dB of additional PSNR. At 1e-4 both methods converged,
so the comparison of 657 versus 72 updates uses a common accuracy target.
At 1e-6 the SD count is a lower bound on the work it would need to converge.

![Tolerance and deblurring performance](../results/experiments/graphs/deblurring_tolerance_analysis.png)

[Conclusions and next experiments](conclusions.md)
