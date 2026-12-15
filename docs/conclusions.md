# Conclusions and next experiments

## Which solver should we use?

Both methods improved PSNR and SSIM on every [baseline image](../results/experiments/tables/full_dataset_results.csv).
For denoising, the simpler steepest descent (SD) method is a reasonable
choice. Both solvers reached the tolerance in all five cases, and their
mean runtimes differed by less than 0.03 ms. The smaller iteration count
for conjugate gradient (CG) did not yield a measurable practical advantage
in this small comparison.

For the known Gaussian blur, CG reached the target on all five images in
an average of 127.8 updates. SD reached the 1,000-update cap on all five.
The ratio of recorded mean times was 1.038 / 0.1193, or about 8.7. This
compares time spent under the configured limits. How long SD would need
to meet the same tolerance remains unknown for those five runs.

## Why did the images look similar when SD missed the target?

The methods optimize the same quadratic. Blur makes some directions much
flatter than others. SD follows the current gradient and can make slow
progress along a shallow direction. CG constructs conjugate directions
that preserve progress along earlier ones in exact arithmetic.

The gradient norm measures stationarity, whereas PSNR measures error
against the clean reference. In the baseline deblurring runs, SD finished
with gradient norms between 1.84e-5 and 5.73e-5, above the 1e-6 threshold.
Even so, the mean PSNR difference was about 0.004 dB. Reaching the cap
indicates insufficient iterations for the requested precision. It does
not establish infeasibility, divergence or numerical instability.

The [solution differences](../results/experiments/tables/solution_differences.csv)
also quantify this result. For image 05, the largest deblurring difference
between the two estimates had Euclidean norm 0.00858. Dividing by the
square root of 16,384 gives a per-pixel RMS difference of about 0.000067
on the unit intensity scale.

## What to test next

1. **Check generalization.** Select the weight and tolerance on a validation
   group, then evaluate on held-out images and several noise seeds. Report
   paired changes in PSNR, SSIM and runtime. The [current sweeps](sensitivity_analysis.md)
   cover one image and a single noise pattern.
2. **Measure time to a shared target.** Raise the iteration budget, report
   any remaining timeouts and compare both solvers at the same relative
   gradient tolerance. Include a second comparison at a fixed time budget.
3. **Stress the observation model.** Add noise after blurring and perturb
   the assumed kernel width. Compare the quadratic penalty with total
   variation on edge crops to test whether sharper boundaries survive.
   Use a solver suited to the nonsmooth penalty for that experiment.
