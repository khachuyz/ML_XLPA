"""
preprocessor.py
===============
Preprocessing pipeline for (experimental or augmented synthetic) XRD patterns:

  1. ARPLS baseline subtraction   (pybaselines)
  2. Clip to non-negative values
  3. Max-normalisation to [0, 1]
  4. Interpolation to a fixed κ-grid of 1024 points

Operates on both individual patterns and batches.
"""

import numpy as np
from scipy.interpolate import interp1d
from pybaselines import Baseline


# -------------------------------------------------------------------
# Low-level helpers
# -------------------------------------------------------------------

def subtract_background(pattern: np.ndarray,
                         lam: float = 1e5,
                         p: float = 0.01) -> np.ndarray:
    """
    Subtract ARPLS (asymmetrically reweighted penalised least squares)
    baseline from a single pattern.

    Parameters
    ----------
    pattern : 1-D intensity array
    lam     : smoothness parameter (larger → smoother baseline)
    p       : asymmetry parameter (smaller → baseline hugs the lower envelope)

    Returns
    -------
    corrected : pattern - baseline  (clipped to ≥ 0)
    """
    fitter = Baseline(check_finite=False)
    baseline, _ = fitter.arpls(pattern, lam=lam, p=p)
    return np.maximum(pattern - baseline, 0.0)


def normalise(pattern: np.ndarray) -> np.ndarray:
    """Max-normalise a pattern to [0, 1]."""
    mx = pattern.max()
    if mx < 1e-30:
        return pattern
    return pattern / mx


def resample(pattern: np.ndarray,
             kappa_in: np.ndarray,
             kappa_out: np.ndarray,
             kind: str = "linear") -> np.ndarray:
    """Interpolate pattern onto a new κ-grid."""
    f = interp1d(kappa_in, pattern, kind=kind,
                 bounds_error=False, fill_value=0.0)
    return np.maximum(f(kappa_out), 0.0)


# -------------------------------------------------------------------
# Main preprocessor
# -------------------------------------------------------------------

class XRDPreprocessor:
    """
    Full preprocessing pipeline for XRD diffractograms.

    Parameters
    ----------
    kappa_in  : original κ-grid [nm⁻¹]
    n_out     : number of points on the output grid (default 1024)
    kappa_min : lower bound of output κ-grid (default: kappa_in[0])
    kappa_max : upper bound of output κ-grid (default: kappa_in[-1])
    lam       : ARPLS smoothness parameter
    p         : ARPLS asymmetry parameter
    do_arpls  : whether to apply ARPLS (skip for clean synthetic data)
    """

    def __init__(self,
                 kappa_in: np.ndarray,
                 n_out: int = 1024,
                 kappa_min: float | None = None,
                 kappa_max: float | None = None,
                 lam: float = 1e5,
                 p: float = 0.01,
                 do_arpls: bool = True):

        self.kappa_in = kappa_in
        self.lam = lam
        self.p = p
        self.do_arpls = do_arpls

        lo = kappa_min if kappa_min is not None else kappa_in[0]
        hi = kappa_max if kappa_max is not None else kappa_in[-1]
        self.kappa_out = np.linspace(lo, hi, n_out)
        self.n_out = n_out

    # ------------------------------------------------------------------
    def process_one(self, pattern: np.ndarray) -> np.ndarray:
        """Process a single diffractogram."""
        if self.do_arpls:
            pattern = subtract_background(pattern, self.lam, self.p)
        pattern = normalise(pattern)
        if not np.array_equal(self.kappa_in, self.kappa_out):
            pattern = resample(pattern, self.kappa_in, self.kappa_out)
        return pattern

    def process_batch(self, patterns: np.ndarray,
                      verbose: bool = False) -> np.ndarray:
        """
        Process a batch of diffractograms.

        Parameters
        ----------
        patterns : (N, M_in) array

        Returns
        -------
        out      : (N, n_out) array of preprocessed patterns
        """
        N = len(patterns)
        out = np.empty((N, self.n_out))
        for i in range(N):
            if verbose and i % 2000 == 0:
                print(f"  Preprocessing {i}/{N}…")
            out[i] = self.process_one(patterns[i])
        return out


# -------------------------------------------------------------------
# Quick stand-alone helper (no ARPLS, for clean synthetic data)
# -------------------------------------------------------------------

def preprocess_clean_batch(patterns: np.ndarray,
                            kappa_in: np.ndarray,
                            n_out: int = 1024,
                            kappa_min: float | None = None,
                            kappa_max: float | None = None) -> np.ndarray:
    """
    Lightweight preprocessing for clean synthetic patterns:
    normalise + resample only (no ARPLS).
    """
    pp = XRDPreprocessor(kappa_in, n_out=n_out,
                          kappa_min=kappa_min, kappa_max=kappa_max,
                          do_arpls=False)
    return pp.process_batch(patterns)
