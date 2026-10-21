"""
hcp_generator_v2.py
===================
Corrected physics forward model: microstructural parameters -> synthetic HCP
X-ray line profiles on a kappa = 1/d grid.

Changes relative to hcp_generator.py (v1)
-----------------------------------------
1. Peak placement   : each profile is built on local kappa offsets around
                      kappa_hkl (v1 interpolated a kappa-domain profile against
                      the L grid in nm, so no peaks appeared at kappa_hkl).
2. Size term A_S    : derived from partial moments of a volume-weighted
                      log-normal distribution of spheres; A_S(0) = 1, monotone,
                      no clipping needed (v1 multiplied by exp(+8.125 s^2), etc.).
3. Wilkens f*(eta)  : full Wilkens (1970) function (v1 used only the
                      integral of arcsin(x)/x, which -> 0 as eta -> 0).
4. Contrast factor  : Dragomir & Ungar (2002) variable x = (2/3)(l/(kappa a))^2
                      (v1 used a cubic-like Gamma, giving (00l) the value C_hk0).
5. Planar faults    : Warren (1969) HCP model, Lorentzian, no peak shift, only
                      h-k != 3N and l != 0, with l-parity dependence; Fourier
                      amplitude exp(-pi FWHM |L|) (v1 had exp(+...), growing).
6. Reflections      : full list in the window, multiplicity x |F|^2 weights
                      (v1 truncated at l_max=4 and used random intensities).

All formulas below should be cross-checked against CMWP / Gubicza (2014)
before production use. Material constants default to Ti-like values and are
placeholders: C_hk0, q1, q2 should come from ANIZC or CMWP for the material.

Parameters
----------
m      : median of the log-normal size distribution [nm]
sigma  : square root of the log-normal variance [-]
rho    : dislocation density [nm^-2]
R_star : effective outer cut-off radius [nm]
alpha  : deformation (stacking) fault probability [-]
beta   : second fault probability (growth fault in Warren's HCP notation) [-]
"""

from __future__ import annotations

import numpy as np
from scipy import integrate
from scipy.special import erfc

# =============================================================================
# Wilkens (1970) function f*(eta)
# =============================================================================

def _wilkens_scalar(e: float) -> float:
    if e <= 1.0:
        int_term = integrate.quad(lambda v: np.arcsin(v) / v if v > 0 else 1.0, 0.0, e)[0]
        return (-np.log(e) + 7 / 4 - np.log(2) + 512 / (90 * np.pi * e)
                + (2 / np.pi) * (1 - 1 / (4 * e**2)) * int_term
                - (1 / np.pi) * (769 / (180 * e) + 41 * e / 90 + 2 * e**3 / 90) * np.sqrt(1 - e**2)
                - (1 / np.pi) * (11 / (12 * e**2) + 7 / 2 + e**2 / 3) * np.arcsin(e)
                + e**2 / 6)
    return 512 / (90 * np.pi * e) - (11 / 24 + 0.25 * np.log(2 * e)) / e**2


_ETA_LO, _ETA_HI = 1e-5, 50.0
_ETA_TAB = np.concatenate([np.logspace(np.log10(_ETA_LO), 0, 600),
                           np.linspace(1.0 + 1e-6, _ETA_HI, 600)])
_F_TAB = np.array([_wilkens_scalar(e) for e in _ETA_TAB])


def wilkens_f(eta: np.ndarray) -> np.ndarray:
    """Wilkens restriction function f*(eta) (vectorised)."""
    eta = np.asarray(eta, dtype=float)
    e = np.clip(eta, _ETA_LO, None)
    out = np.interp(e, _ETA_TAB, _F_TAB)
    big = e > _ETA_HI
    out[big] = 512 / (90 * np.pi * e[big]) - (11 / 24 + 0.25 * np.log(2 * e[big])) / e[big]**2
    return out


# =============================================================================
# Fourier amplitudes
# =============================================================================

def area_weighted_size(m: float, sigma: float) -> float:
    """<x>_area = m exp(2.5 sigma^2) for spheres with log-normal diameters."""
    return m * np.exp(2.5 * sigma**2)


def A_size(L: np.ndarray, m: float, sigma: float) -> np.ndarray:
    """Size Fourier coefficient, volume-weighted log-normal spheres. A(0) = 1."""
    L = np.abs(np.asarray(L, dtype=float)) + 1e-12
    z = np.log(L / m) / (np.sqrt(2) * sigma)
    return (0.5 * erfc(z - 1.5 * np.sqrt(2) * sigma)
            - 0.75 / m * np.exp(-2.5 * sigma**2) * L * erfc(z - np.sqrt(2) * sigma)
            + 0.25 / m**3 * np.exp(-4.5 * sigma**2) * L**3 * erfc(z))


def hcp_contrast_factor(h, k, l, kappa, a, C_hk0, q1, q2=0.0) -> float:
    """Average contrast factor, Dragomir & Ungar (2002): C_hk0 (1 + q1 x + q2 x^2)."""
    x = (2.0 / 3.0) * (l / (kappa * a))**2
    return C_hk0 * (1.0 + q1 * x + q2 * x**2)


def A_dislocation(L, rho, b, kappa, C, R_star) -> np.ndarray:
    """Wilkens dislocation Fourier coefficient (DifFault Eq. 5)."""
    L = np.asarray(L, dtype=float)
    eta = 0.5 * np.exp(-0.25) * np.abs(L) / R_star
    return np.exp(-0.5 * np.pi * rho * b**2 * L**2 * wilkens_f(eta) * kappa**2 * C)


def fault_fwhm(h, k, l, kappa, c, alpha, beta) -> float:
    """Warren (1969) HCP fault broadening, FWHM in kappa units [nm^-1]."""
    if (h - k) % 3 == 0 or l == 0:
        return 0.0
    factor = 3 * alpha + (3 * beta if l % 2 == 0 else beta)
    return abs(l) * factor / (kappa * c**2)


def A_fault(L, h, k, l, kappa, c, alpha, beta) -> np.ndarray:
    """Lorentzian planar-fault Fourier coefficient, no shift (HCP)."""
    w = fault_fwhm(h, k, l, kappa, c, alpha, beta)
    return np.exp(-np.pi * w * np.abs(np.asarray(L, dtype=float)))


# =============================================================================
# Reflections
# =============================================================================

def kappa_hcp(h, k, l, a, c) -> float:
    return float(np.sqrt(4.0 / 3.0 * (h * h + h * k + k * k) / a**2 + l * l / c**2))


def hcp_reflections(a, c, kmin, kmax, hmax=6, lmax=12, debye_b=0.02):
    """
    Distinct HCP reflections in [kmin, kmax] with relative intensities
    multiplicity * |F|^2 * exp(-debye_b kappa^2). Returns list of
    (h, k, l, kappa, intensity), sorted by kappa. Multiplicity counts only
    reflections sharing the same (h,k) family and |l|; coincident kappa
    values from different families are kept as separate entries because
    their contrast and fault factors differ.
    """
    refl = []
    for h in range(0, hmax + 1):
        for k in range(0, h + 1):
            for l in range(0, lmax + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                if (h + 2 * k) % 3 == 0 and l % 2 == 1:
                    continue  # systematic absence
                kap = kappa_hcp(h, k, l, a, c)
                if not (kmin <= kap <= kmax):
                    continue
                if h == 0:                       # (00l)
                    mult = 2
                elif k == 0 or h == k:           # (h0l), (hhl)
                    mult = 6 * (2 if l else 1)
                else:                            # general (hkl)
                    mult = 12 * (2 if l else 1)
                F2 = 4.0 if (h + 2 * k) % 3 == 0 else (3.0 if l % 2 else 1.0)
                refl.append((h, k, l, kap, mult * F2 * np.exp(-debye_b * kap**2)))
    refl.sort(key=lambda r: r[3])
    imax = max(r[4] for r in refl)
    return [(h, k, l, kap, I / imax) for h, k, l, kap, I in refl]


# =============================================================================
# Generator
# =============================================================================

class HCPPatternGeneratorV2:
    """
    Parameters
    ----------
    a, c        : lattice parameters [nm] (Ti default)
    b           : Burgers vector [nm] (default a, <a>-type dislocations)
    C_hk0,q1,q2 : contrast-factor parameters (placeholders; use ANIZC/CMWP)
    kmin, kmax  : kappa window of the output pattern [nm^-1]
    n_out       : number of output points
    half_win    : half-width of the local window used for each peak [nm^-1]
    n_local     : FFT size for each peak; L_max = n_local / (4 half_win)
    """

    def __init__(self, a=0.295, c=0.468, b=None, C_hk0=0.28, q1=-0.35, q2=0.0,
                 kmin=3.6, kmax=9.6, n_out=1024, half_win=1.0, n_local=2048):
        self.a, self.c = a, c
        self.b = a if b is None else b
        self.C_hk0, self.q1, self.q2 = C_hk0, q1, q2
        self.kappa_grid = np.linspace(kmin, kmax, n_out)
        self.reflections = hcp_reflections(a, c, kmin + 0.1, kmax - 0.1)
        self.dk_local = 2 * half_win / n_local
        self.L = np.fft.fftfreq(n_local, d=self.dk_local)
        self.offsets = np.fft.fftshift(np.fft.fftfreq(n_local, d=self.L[1]))

    @property
    def L_max(self) -> float:
        return float(np.abs(self.L).max())

    def fourier_coefficients(self, refl, m, sigma, rho, R_star, alpha, beta):
        h, k, l, kap, _ = refl
        C = hcp_contrast_factor(h, k, l, kap, self.a, self.C_hk0, self.q1, self.q2)
        return (A_size(self.L, m, sigma)
                * A_dislocation(self.L, rho, self.b, kap, C, R_star)
                * A_fault(self.L, h, k, l, kap, self.c, alpha, beta))

    def peak_profile(self, refl, m, sigma, rho, R_star, alpha, beta):
        """Unit-area profile on self.offsets (kappa - kappa_hkl)."""
        A = self.fourier_coefficients(refl, m, sigma, rho, R_star, alpha, beta)
        return np.fft.fftshift(np.real(np.fft.ifft(A))) / self.dk_local

    def generate(self, m, sigma, rho, R_star, alpha, beta,
                 rng: np.random.Generator | None = None,
                 pos_jitter: float = 0.0, int_jitter: float = 0.0) -> np.ndarray:
        """
        Full pattern on self.kappa_grid. If rng is given, each peak position is
        scaled by (1 + U(-pos_jitter, pos_jitter)) and each intensity by
        (1 + U(-int_jitter, int_jitter)).
        """
        out = np.zeros_like(self.kappa_grid)
        for refl in self.reflections:
            kap, I = refl[3], refl[4]
            if rng is not None:
                kap *= 1 + rng.uniform(-pos_jitter, pos_jitter)
                I *= 1 + rng.uniform(-int_jitter, int_jitter)
            prof = self.peak_profile(refl, m, sigma, rho, R_star, alpha, beta)
            out += I * np.interp(self.kappa_grid - kap, self.offsets, prof, left=0.0, right=0.0)
        return out

    def generate_batch(self, params, rng=None, pos_jitter=0.0, int_jitter=0.0):
        params = np.asarray(params, dtype=float)
        out = np.empty((len(params), len(self.kappa_grid)))
        for i, p in enumerate(params):
            out[i] = self.generate(*p, rng=rng, pos_jitter=pos_jitter, int_jitter=int_jitter)
        return out
