"""
augmentation.py
===============
Realistic augmentation of synthetic HCP XRD patterns to mimic experimental
measurement conditions:

  1. Gaussian white noise           (relative magnitude σ_noise)
  2. Peak-position jitter           (relative shift δ_pos)
  3. Relative intensity perturbation (relative magnitude δ_int)

All operations are vectorised over a batch of patterns.
"""

import numpy as np


def add_gaussian_noise(patterns: np.ndarray,
                       noise_level: float = 0.01,
                       rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Add Gaussian white noise with amplitude proportional to the pattern maximum.

    Parameters
    ----------
    patterns    : (N, M) array of diffractograms
    noise_level : σ of noise relative to the max of each pattern
    rng         : optional numpy random Generator for reproducibility
    """
    if rng is None:
        rng = np.random.default_rng()
    max_vals = patterns.max(axis=1, keepdims=True).clip(min=1e-10)
    noise = rng.normal(0.0, noise_level, size=patterns.shape) * max_vals
    return np.maximum(patterns + noise, 0.0)


def add_peak_jitter(patterns: np.ndarray,
                    kappa_grid: np.ndarray,
                    jitter_frac: float = 0.02,
                    rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Simulate small random shifts of the whole diffractogram along κ
    (instrument-zero error, thermal expansion uncertainty).

    Parameters
    ----------
    jitter_frac : max relative shift of the κ range
    """
    if rng is None:
        rng = np.random.default_rng()
    from scipy.interpolate import interp1d

    max_shift = jitter_frac * (kappa_grid[-1] - kappa_grid[0])
    shifts = rng.uniform(-max_shift, max_shift, size=len(patterns))

    out = np.empty_like(patterns)
    for i, shift in enumerate(shifts):
        interp = interp1d(kappa_grid, patterns[i],
                          kind="linear", bounds_error=False, fill_value=0.0)
        out[i] = np.maximum(interp(kappa_grid - shift), 0.0)
    return out


def perturb_intensities(patterns: np.ndarray,
                         kappas: np.ndarray,
                         kappa_grid: np.ndarray,
                         delta_int: float = 0.02,
                         rng: np.random.Generator | None = None) -> np.ndarray:
    """
    Randomly scale the intensity of each diffraction peak independently.

    Applies a smooth envelope drawn from ~Uniform(1-δ, 1+δ) evaluated
    at each peak position and linearly interpolated across the full grid.

    Parameters
    ----------
    kappas    : positions of the peaks [nm⁻¹]
    delta_int : relative perturbation magnitude
    """
    if rng is None:
        rng = np.random.default_rng()
    from scipy.interpolate import interp1d

    n_peaks = len(kappas)
    out = np.empty_like(patterns)

    # Envelope knots: [0, peak positions, kappa_max]
    knots = np.concatenate([[kappa_grid[0]], kappas, [kappa_grid[-1]]])

    for i in range(len(patterns)):
        scales = rng.uniform(1 - delta_int, 1 + delta_int, size=n_peaks + 2)
        scales[[0, -1]] = 1.0  # fix endpoints
        envelope = interp1d(knots, scales, kind="linear",
                            bounds_error=False, fill_value=1.0)
        out[i] = patterns[i] * envelope(kappa_grid)

    return np.maximum(out, 0.0)


def augment_batch(patterns: np.ndarray,
                  kappa_grid: np.ndarray,
                  kappas: np.ndarray,
                  noise_level: float = 0.01,
                  jitter_frac: float = 0.02,
                  delta_int: float = 0.02,
                  seed: int | None = None) -> np.ndarray:
    """
    Apply the full augmentation pipeline to a batch of patterns.

    Parameters
    ----------
    patterns    : (N, M) synthetic diffractograms
    kappa_grid  : (M,) κ values [nm⁻¹]
    kappas      : (P,) peak positions [nm⁻¹]
    noise_level : Gaussian noise relative amplitude
    jitter_frac : peak-position jitter relative to κ range
    delta_int   : peak-intensity perturbation fraction

    Returns
    -------
    augmented   : (N, M) perturbed diffractograms
    """
    rng = np.random.default_rng(seed)
    out = perturb_intensities(patterns, kappas, kappa_grid, delta_int, rng)
    out = add_peak_jitter(out, kappa_grid, jitter_frac, rng)
    out = add_gaussian_noise(out, noise_level, rng)
    return out
