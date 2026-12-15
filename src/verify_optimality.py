"""Check both restoration solvers against small, explicit least-squares problems."""

import numpy as np
from numpy.testing import assert_allclose
from scipy.ndimage import gaussian_filter1d

from conjugate_gradient import conjugate_gradient
from objective import apply_Q, gradient, objective_function
from steepest_descent import steepest_descent


def axis_operators(size, sigma):
    """Construct a blur matrix and the forward differences along one axis."""
    identity = np.eye(size)
    blur = (identity if sigma == 0 else
            gaussian_filter1d(identity, sigma, axis=0, mode="reflect"))
    return blur, np.diff(identity, axis=0)


def hessian_spectrum(height, width, sigma, lam):
    """Use separability to avoid assembling a full image Hessian."""
    def axis_spectrum(size):
        blur, diff = axis_operators(size, sigma)
        d, basis = np.linalg.eigh(diff.T @ diff)
        # Verify that this basis also diagonalizes the reflected blur.
        transformed = basis.T @ blur @ basis
        a = np.diag(transformed)
        assert_allclose(transformed, np.diag(a), atol=1e-11)
        return a, d

    ay, dy = axis_spectrum(height)
    ax, dx = axis_spectrum(width)
    return 2 * (np.outer(ay, ax)**2 + lam * np.add.outer(dy, dx))


def verify_case(problem, sigma, lam):
    # A rectangular grid exposes transposed axes and indexing mistakes.
    height, width = 6, 8
    ay, dy = axis_operators(height, sigma)
    ax, dx = axis_operators(width, sigma)
    A = np.kron(ay, ax)
    D = np.vstack((np.kron(dy, np.eye(width)), np.kron(np.eye(height), dx)))

    rng = np.random.default_rng(42)
    clean = rng.random(height * width)
    y = A @ clean
    if problem == "denoising":
        y += rng.normal(0, 0.05, y.shape)

    # Solve the stacked least-squares problem without using the project gradient.
    B = np.vstack((A, np.sqrt(lam) * D))
    target = np.concatenate((y, np.zeros(len(D))))
    reference = np.linalg.lstsq(B, target, rcond=None)[0]
    Q = 2 * B.T @ B
    b = 2 * B.T @ target
    spectrum = hessian_spectrum(height, width, sigma, lam)
    assert_allclose(np.sort(spectrum.ravel()), np.linalg.eigvalsh(Q), atol=1e-12)
    np.linalg.cholesky(Q)
    assert_allclose(Q @ reference, b, atol=1e-12, rtol=0)

    observed = y.reshape(height, width)
    probe = rng.random(observed.shape)
    args = (lam, problem, sigma)
    expected = np.linalg.norm(B @ probe.ravel() - target)**2
    assert_allclose(objective_function(probe, observed, *args), expected, rtol=1e-12)
    q_probe = Q @ probe.ravel()
    assert_allclose(apply_Q(probe, *args).ravel(), q_probe, atol=1e-12, rtol=0)
    assert_allclose(gradient(probe, observed, *args).ravel(), q_probe - b,
                    atol=1e-12, rtol=0)

    # Allow SD more steps here than in the timed Kodak comparison.
    tol = 1e-10
    for name, solve in (("SD", steepest_descent), ("CG", conjugate_gradient)):
        result = solve(observed.copy(), *args, max_iter=20000, tol=tol)
        x = result["image"].ravel()
        residual = np.linalg.norm(Q @ x - b)
        error = np.linalg.norm(x - reference) / np.linalg.norm(reference)
        print(f"{problem} {name}: steps={result['iterations']}, "
              f"residual={residual:.3e}, relative error={error:.3e}")
        if not (result["converged"] and residual <= tol + 1e-12 and error < 1e-7):
            raise AssertionError(f"{problem} {name} failed the optimality check")

    eigenvalues = hessian_spectrum(128, 128, sigma, lam)
    condition = eigenvalues.max() / eigenvalues.min()
    print(f"{problem} 128x128 Hessian condition number: {condition:.4f}")


if __name__ == "__main__":
    verify_case("denoising", sigma=0.0, lam=0.1)
    verify_case("deblurring", sigma=2.0, lam=0.001)
