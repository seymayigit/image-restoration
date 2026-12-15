"""Audit the recorded restoration tables without modifying or rerunning them."""

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

TABLES = Path(__file__).resolve().parents[1] / "results" / "experiments" / "tables"
EXPERIMENTS = {
    "Full Dataset": ("full_dataset_results", 20),
    "Lambda Analysis": ("lambda_analysis", 24),
    "Noise Analysis": ("noise_analysis", 8),
    "Blur Analysis": ("blur_analysis", 8),
    "Tolerance Analysis": ("tolerance_analysis", 16),
}
METHODS = ["Steepest Descent", "Conjugate Gradient"]
TASKS = ["denoising", "deblurring"]
IMAGES = ["kodim02", "kodim04", "kodim05", "kodim13", "kodim23"]
GROUP = ["Problem", "Method"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_metrics(rows):
    numeric = rows.select_dtypes(include="number")
    require(np.isfinite(numeric).all().all(), "Non-finite measurement")
    require((rows["Runtime"] > 0).all(), "Nonpositive runtime")
    require(rows["Converged"].dtype == bool, "Invalid convergence flag")
    norm = rows["Final Gradient Norm"]
    require((norm >= 0).all(), "Negative gradient norm")
    require((rows["Converged"] == (norm <= rows["Tolerance"])).all(),
            "Convergence flag disagrees with the stopping rule")
    steps = rows["Iterations"]
    require(steps.between(0, rows["Max Iterations"]).all(), "Invalid step count")
    require((rows["Converged"] | (steps == rows["Max Iterations"])).all(),
            "Unconverged run stopped before the iteration limit")

    for stage in ("Before", "After"):
        mse = rows["MSE " + stage]
        require((mse > 0).all(), "Expected finite PSNR and positive MSE")
        assert_allclose(rows["PSNR " + stage], -10 * np.log10(mse), atol=1e-8)
        require(rows["SSIM " + stage].between(-1, 1).all(), "SSIM out of range")
    reduction = 100 * (1 - rows["MSE After"] / rows["MSE Before"])
    assert_allclose(rows["MSE Reduction (%)"], reduction, atol=1e-8)
    for metric in ("PSNR", "SSIM"):
        gain = rows[metric + " After"] - rows[metric + " Before"]
        assert_allclose(rows[metric + " Improvement"], gain, atol=1e-8)


def validate(directory=TABLES):
    frames = []
    for label, (filename, count) in EXPERIMENTS.items():
        frame = pd.read_csv(directory / (filename + ".csv"), float_precision="round_trip")
        require(len(frame) == count, f"{label}: expected {count} rows")
        frames.append(frame.assign(Experiment=label))

    rows = pd.concat(frames, ignore_index=True)
    saved = pd.read_csv(directory / "all_experiments.csv", float_precision="round_trip")
    keys = ["Experiment", "Image", *GROUP, "Lambda", "Noise Sigma", "Blur Sigma", "Tolerance"]
    require(not rows.duplicated(keys).any(), "Duplicate experiment")
    assert_frame_equal(rows.set_index(keys).sort_index(), saved.set_index(keys).sort_index(),
                       check_exact=True)
    check_metrics(rows)

    baseline = frames[0]
    expected = pd.MultiIndex.from_product([TASKS, METHODS, IMAGES], names=GROUP + ["Image"])
    actual = baseline.set_index(GROUP + ["Image"]).index
    require(actual.sort_values().equals(expected.sort_values()), "Incomplete baseline grid")

    # Compute each image's improvement before averaging across the five images.
    values = baseline.assign(
        Average_MSE=baseline["MSE After"],
        Average_PSNR=baseline["PSNR After"],
        Average_SSIM=baseline["SSIM After"],
        Average_Iterations=baseline["Iterations"],
        Average_Runtime=baseline["Runtime"],
        Average_MSE_Reduction=100 * (1 - baseline["MSE After"] / baseline["MSE Before"]),
        Average_PSNR_Improvement=baseline["PSNR After"] - baseline["PSNR Before"],
        Convergence_Rate=100.0 * baseline["Converged"],
    )
    grouped = values.groupby(GROUP)
    fields = [c for c in values if c.startswith("Average_")] + ["Convergence_Rate"]
    summary = grouped[fields].mean()
    summary["Total_Runs"] = grouped.size()
    recorded = pd.read_csv(directory / "summary_results.csv").set_index(GROUP)
    assert_frame_equal(summary.sort_index(), recorded.sort_index(), check_dtype=False,
                       check_exact=False, rtol=1e-9, atol=1e-11)
    print(summary.to_string())
    print(f"PASS: {len(rows)} cases and {len(summary)} baseline summaries verified.")


if __name__ == "__main__":
    validate()
