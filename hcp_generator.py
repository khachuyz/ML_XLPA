"""
hcp_generator.py
================
Physics-based forward model: microstructural parameters  →  synthetic HCP XRD pattern.

Theory
------
Each diffraction peak I_hkl(κ) is the inverse FFT of the product of three
Fourier amplitude contributions:

    A(L) = A_S(L) · A_d(L) · A_f(L)

  - A_S : crystallite-size broadening  (log-normal spherical distribution)
  - A_d : dislocation broadening       (Wilkens 1970 model, HCP contrast factors)
  - A_f : planar-fault broadening      (Warren 1969 model for HCP)

The full diffractogram is the weighted sum over all allowed HCP reflections.

References
----------
Kaszás et al. (2024) SoftwareX 27, 101860  [DifFault]
Warren B.E. (1969) X-ray Diffraction. Dover.
Ungár et al. (2001) J. Appl. Cryst. 34, 298-310.
Wilkens M. (1970) Phys. Status Solidi (a) 2, 359-370.
Dragomir & Ungár (2002) J. Appl. Cryst. 35, 556-564.
"""

import numpy as np
from scipy.special import erfc
from scipy import integrate, interpolate

# =============================================================================
# Wilkens (1970) restriction function
# =============================================================================

def _build_wilkens_table(n: int = 800, eta_max: float = 5.0):
    """Pre-compute f(η) = ∫₀^min(η,1) arcsin(x)/x dx on a fine grid."""
    eta_vals = np.concatenate([[1e-9], np.linspace(5e-4, eta_max, n - 1)])

    def integrand(x):
        return np.arcsin(min(x, 1.0)) / x if x > 1e-12 else 1.0

    f_vals = []
    for eta in eta_vals:
        upper = min(float(eta), 1.0)
        val, _ = integrate.quad(integrand, 1e-10, upper, limit=200)
        f_vals.append(val)

    f_arr = np.array(f_vals)
    return interpolate.interp1d(
        eta_vals, f_arr, kind="cubic",
        fill_value=(f_arr[0], f_arr[-1]),
        bounds_error=False,
    )


print("Building Wilkens function table…", end=" ", flush=True)
_WILKENS_INTERP = _build_wilkens_table()
print("done.")


def wilkens_f(eta: np.ndarray) -> np.ndarray:
    """Evaluate Wilkens restriction function f(η) for array η."""
    eta = np.asarray(eta, dtype=float)
    return np.maximum(_WILKENS_INTERP(np.clip(eta, 1e-9, None)), 0.0)


# =============================================================================
# HCP crystal geometry
# =============================================================================

def hcp_allowed_reflections(h_max: int, k_max: int, l_max: int):
    """
    Return all allowed (h,k,l) Miller indices for an HCP lattice.

    Systematic absence rule: (h+2k) mod 3 == 0  AND  l is odd → absent.
    Also excludes (0,0,0) and indices where the d-spacing would be trivially 0.
    """
    allowed = []
    for h in range(-h_max, h_max + 1):
        for k in range(-k_max, k_max + 1):
            for l in range(-l_max, l_max + 1):
                if h == 0 and k == 0 and l == 0:
                    continue
                if h**2 + h * k + k**2 == 0 and l == 0:
                    continue
                # HCP systematic absence
                if ((h + 2 * k) % 3 == 0) and (l % 2 != 0):
                    continue
                allowed.append((h, k, l))
    return allowed


def d_spacing_hcp(h, k, l, a, c):
    """
    HCP d-spacing:  1/d² = (4/3)(h²+hk+k²)/a²  +  l²/c²
    Returns κ_hkl = 1/d_hkl  [nm⁻¹].
    """
    inv_d2 = (4.0 / 3.0) * (h**2 + h * k + k**2) / a**2 + l**2 / c**2
    return np.sqrt(inv_d2)


def hcp_contrast_factor(h, k, l, a, c, C_a, q1, q2=0.0):
    """
    Average dislocation contrast factor for HCP (Dragomir & Ungár 2002).

      C_hkl = C_a · (1 + q1·Γ + q2·Γ²)

    where Γ is the orientational parameter:

      Γ = (h²+k²+hk)·l² / [ (h²+k²+hk) + (3a²)/(4c²)·l² ]²

    Parameters
    ----------
    h, k, l : int  – Miller indices
    a, c    : float – lattice parameters [nm]
    C_a     : float – isotropic contrast factor (from ANIZC or fitted)
    q1, q2  : float – anisotropy parameters
    """
    H = h**2 + k**2 + h * k
    L2 = l**2
    denom_factor = H + (3.0 * a**2) / (4.0 * c**2) * L2
    if denom_factor < 1e-12 or H == 0 or L2 == 0:
        gamma = 0.0
    else:
        gamma = H * L2 / denom_factor**2
    return C_a * (1.0 + q1 * gamma + q2 * gamma**2)


# =============================================================================
# Fourier amplitude contributions
# =============================================================================

def A_size(L: np.ndarray, m: float, sigma: float) -> np.ndarray:
    """
    Crystallite-size Fourier amplitude for log-normal size distribution
    (spherical crystallites).  Eq. (4) of DifFault (Kaszás et al. 2024).

    Parameters
    ----------
    L     : Fourier variable [nm] (1-D array)
    m     : median of size distribution [nm]
    sigma : sqrt of log-normal variance (dimensionless)
    """
    absL = np.abs(L) + 1e-30
    s2 = sigma  # σ in the paper

    def erfc_term(offset):
        return erfc(np.log(absL / m) / (np.sqrt(2) * s2) - offset * np.sqrt(2) * s2)

    t1 = 0.5 * erfc_term(1.5)
    t2 = (3.0 / (4.0 * m)) * np.exp(8.125 * s2**2) * absL * erfc_term(1.0)
    t3 = (3.0 / (4.0 * m**3)) * np.exp(10.125 * s2**2) * absL**3 * erfc_term(0.0)
    return np.clip(t1 - t2 + t3, 0.0, 1.0)


def A_dislocation(L: np.ndarray, rho: float, b: float, kappa_hkl: float,
                   C_hkl: float, R_star: float) -> np.ndarray:
    """
    Dislocation Fourier amplitude (Wilkens 1970).  Eq. (5) of DifFault.

    Parameters
    ----------
    L         : Fourier variable [nm]
    rho       : dislocation density [nm⁻²]
    b         : Burgers vector magnitude [nm]
    kappa_hkl : diffraction vector magnitude [nm⁻¹]
    C_hkl     : average contrast factor (dimensionless)
    R_star    : effective outer cut-off radius [nm]
    """
    eta = 0.5 * np.exp(-0.25) * np.abs(L) / (R_star + 1e-30)
    feta = wilkens_f(eta)
    exponent = -(np.pi / 2.0) * rho * b**2 * L**2 * feta * kappa_hkl**2 * C_hkl
    return np.exp(np.clip(exponent, -80, 0))


def A_fault_hcp(L: np.ndarray, h: int, k: int, l: int,
                 a: float, c: float,
                 alpha: float, beta: float) -> np.ndarray:
    """
    Planar-fault Fourier amplitude for HCP (Warren 1969 model).

    Stacking faults cause:
      - peak broadening   : FWHM_hkl  ∝ α
      - peak shift        : Δ_hkl     ∝ α (direction depends on hkl)
    Twin faults produce additional contributions.

    Only peaks with (h+2k) mod 3 ≠ 0 are significantly affected by
    basal stacking faults in HCP (Warren 1969).

    Parameters
    ----------
    alpha : deformation/stacking fault probability  (0–1)
    beta  : twin fault probability                  (0–1)
    """
    kappa_hkl = d_spacing_hcp(h, k, l, a, c)
    H = h**2 + k**2 + h * k
    remainder = (h + 2 * k) % 3

    # --- Broadening and shift factors from Warren (1969) ---
    # Peaks with (h+2k) mod 3 == 0 are unaffected by stacking faults
    if remainder == 0 or H == 0:
        fwhm = 0.0
        delta = 0.0
    else:
        # sign factor (Warren 1969, eq. 13.29-13.31)
        sign = 1.0 if remainder == 1 else -1.0
        # Deformation fault broadening and shift
        fwhm_sf = alpha * kappa_hkl / (np.sqrt(3) * np.pi)
        delta_sf = sign * alpha * kappa_hkl / (3.0 * np.sqrt(3) * np.pi)
        # Twin fault contribution
        fwhm_tw = beta * kappa_hkl / (2.0 * np.sqrt(3) * np.pi)
        delta_tw = sign * beta * kappa_hkl / (6.0 * np.sqrt(3) * np.pi)

        fwhm = fwhm_sf + fwhm_tw
        delta = delta_sf + delta_tw

    exponent = 2.0 * np.pi * (fwhm * np.abs(L) / 2.0 - 1j * L * delta)
    # Fourier amplitude: Af = exp(-FWHM*|L|/2) * exp(-2πi*L*Δ)
    return np.exp(exponent)


# =============================================================================
# Full-pattern generator
# =============================================================================

class HCPPatternGenerator:
    """
    Generates synthetic XRD diffraction patterns for HCP polycrystals.

    Parameters
    ----------
    a       : lattice parameter a [nm]   (Ti default: 0.295)
    c       : lattice parameter c [nm]   (Ti default: 0.468)
    b       : Burgers vector [nm]        (default: a, basal slip)
    kappa_max : upper limit of κ domain [nm⁻¹]
    N_fourier : number of Fourier coefficients
    C_a     : isotropic contrast factor
    q1, q2  : anisotropy parameters for contrast factor
    h_max, k_max, l_max : max reflection indices to consider
    """

    def __init__(self,
                 a: float = 0.295,
                 c: float = 0.468,
                 b: float | None = None,
                 kappa_max: float = 14.0,
                 N_fourier: int = 4096,
                 C_a: float = 0.28,
                 q1: float = -0.35,
                 q2: float = 0.0,
                 h_max: int = 3,
                 k_max: int = 3,
                 l_max: int = 4):

        self.a = a
        self.c = c
        self.b = b if b is not None else a      # basal Burgers vector = a
        self.kappa_max = kappa_max
        self.N_fourier = N_fourier
        self.C_a = C_a
        self.q1 = q1
        self.q2 = q2

        # κ and L grids
        self.kappa_grid = np.linspace(0, kappa_max, N_fourier)
        self.dk = kappa_max / N_fourier
        # Fourier variable L [nm] via FFT convention
        self.L_grid = np.fft.fftfreq(N_fourier, d=self.dk)

        # Pre-select allowed reflections within the κ-domain
        all_ref = hcp_allowed_reflections(h_max, k_max, l_max)
        self.reflections = [
            (h, k, l) for h, k, l in all_ref
            if d_spacing_hcp(h, k, l, a, c) <= kappa_max * 0.95
        ]
        # Keep unique |κ| and canonical (positive) representatives
        self._deduplicate_reflections()

    def _deduplicate_reflections(self):
        """Keep one representative per unique diffraction angle."""
        seen = {}
        for h, k, l in self.reflections:
            kappa = round(d_spacing_hcp(h, k, l, self.a, self.c), 6)
            if kappa not in seen:
                seen[kappa] = (h, k, l)
        # Sort by κ
        self.reflections = [v for _, v in sorted(seen.items())]
        self.kappas = np.array(
            [d_spacing_hcp(h, k, l, self.a, self.c)
             for h, k, l in self.reflections]
        )

    # ------------------------------------------------------------------
    def _single_peak(self, h, k, l, m, sigma, rho, R_star, alpha, beta,
                     kappa_hkl, intensity):
        """Compute a single peak profile centred at kappa_hkl."""
        L = self.L_grid
        C_hkl = hcp_contrast_factor(h, k, l, self.a, self.c,
                                     self.C_a, self.q1, self.q2)

        AS = A_size(L, m, sigma)
        Ad = A_dislocation(L, rho, self.b, kappa_hkl, C_hkl, R_star)
        Af = A_fault_hcp(L, h, k, l, self.a, self.c, alpha, beta)

        A_total = AS * Ad * Af

        # Shift peak to kappa_hkl in reciprocal space
        phase = np.exp(2j * np.pi * L * kappa_hkl)
        profile = np.real(np.fft.ifft(A_total * phase)) * self.dk * self.N_fourier

        # Interpolate onto kappa_grid
        from scipy.interpolate import interp1d
        shift_kappa = self.kappa_grid - kappa_hkl
        # Use FFT result symmetrically around 0
        half = self.N_fourier // 2
        L_sym = np.fft.fftshift(self.L_grid)
        prof_sym = np.fft.fftshift(profile)

        interp = interp1d(L_sym, prof_sym, kind="linear",
                          bounds_error=False, fill_value=0.0)
        return intensity * np.maximum(interp(-shift_kappa), 0.0)

    # ------------------------------------------------------------------
    def generate(self,
                 m: float,
                 sigma: float,
                 rho: float,
                 R_star: float,
                 alpha: float,
                 beta: float,
                 intensities: np.ndarray | None = None) -> np.ndarray:
        """
        Generate a full XRD diffractogram.

        Parameters
        ----------
        m       : crystallite size distribution median [nm]
        sigma   : sqrt of log-normal variance
        rho     : dislocation density [nm⁻²]
        R_star  : effective outer cut-off radius [nm]
        alpha   : stacking fault probability
        beta    : twin fault probability
        intensities : relative peak intensities (len = n_peaks).
                      If None, use theoretical multiplicity-based values.

        Returns
        -------
        pattern : np.ndarray, shape (N_fourier,) — intensity on kappa_grid
        """
        n_peaks = len(self.reflections)
        if intensities is None:
            intensities = np.ones(n_peaks)
        else:
            intensities = np.asarray(intensities, dtype=float)
            if len(intensities) < n_peaks:
                intensities = np.pad(intensities,
                                     (0, n_peaks - len(intensities)),
                                     constant_values=1.0)

        pattern = np.zeros(self.N_fourier)
        for i, (h, k, l) in enumerate(self.reflections):
            kappa_hkl = self.kappas[i]
            pattern += self._single_peak(h, k, l, m, sigma, rho, R_star,
                                          alpha, beta, kappa_hkl,
                                          intensities[i])
        return pattern

    # ------------------------------------------------------------------
    def generate_batch(self,
                       params: np.ndarray,
                       intensities: np.ndarray | None = None,
                       verbose: bool = False) -> np.ndarray:
        """
        Generate a batch of patterns.

        Parameters
        ----------
        params : array of shape (N, 6) with columns
                 [m, sigma, rho, R_star, alpha, beta]

        Returns
        -------
        patterns : array of shape (N, N_fourier)
        """
        N = len(params)
        patterns = np.zeros((N, self.N_fourier))
        for i in range(N):
            if verbose and i % 500 == 0:
                print(f"  Generating pattern {i}/{N}…")
            m, sigma, rho, R_star, alpha, beta = params[i]
            patterns[i] = self.generate(m, sigma, rho, R_star, alpha, beta,
                                         intensities)
        return patterns

    @property
    def n_grid(self):
        return self.N_fourier
