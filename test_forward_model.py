"""
Physics sanity tests for hcp_generator_v2.py.   Run:  pytest -q test_forward_model.py

These are necessary conditions, not a full validation: the decisive check is
still a CMWP round-trip on generated patterns.
"""
import numpy as np
import pytest

import hcp_generator_v2 as G

L = np.linspace(0.0, 400.0, 8001)


# ---------------------------------------------------------------- Fourier terms
@pytest.mark.parametrize("m,s", [(10, 0.05), (25, 0.3), (40, 0.6), (60, 0.8)])
def test_size_term_is_a_valid_fourier_coefficient(m, s):
    A = G.A_size(L, m, s)
    assert abs(A[0] - 1) < 1e-6
    assert np.all(A <= 1 + 1e-9) and np.all(A >= -1e-9)
    assert np.all(np.diff(A) <= 1e-9), "A_S must not increase with |L|"


@pytest.mark.parametrize("m,s", [(10, 0.1), (25, 0.3), (40, 0.6)])
def test_size_initial_slope_matches_area_weighted_size(m, s):
    dL = 1e-3
    slope = (G.A_size(np.array([dL]), m, s)[0] - 1) / dL
    expected = -1.5 / G.area_weighted_size(m, s)
    assert slope == pytest.approx(expected, rel=0.02)


def test_size_monodisperse_limit_is_single_sphere():
    D = 20.0
    x = np.linspace(0, 0.95 * D, 50)
    sphere = 1 - 1.5 * x / D + 0.5 * (x / D) ** 3
    assert np.allclose(G.A_size(x, D, 1e-3), sphere, atol=5e-3)


def test_wilkens_function_continuity_and_asymptotics():
    lo, hi = G.wilkens_f(np.array([1 - 1e-6, 1 + 1e-6]))
    assert lo == pytest.approx(hi, abs=1e-3)
    e = np.array([1e-3])                                  # small eta: -ln(eta) + 7/4 - ln 2
    assert G.wilkens_f(e)[0] == pytest.approx(-np.log(e[0]) + 7 / 4 - np.log(2), rel=0.02)
    e = np.array([200.0])                                 # large eta: ~ 512 / (90 pi eta)
    assert G.wilkens_f(e)[0] == pytest.approx(512 / (90 * np.pi * e[0]), rel=0.05)


def test_dislocation_term_bounded_and_decreasing():
    A = G.A_dislocation(L, rho=0.03, b=0.295, kappa=6.0, C=0.2, R_star=8.0)
    assert A[0] == pytest.approx(1.0) and np.all(np.diff(A) <= 1e-12)


def test_fault_term_bounded_and_selection_rules():
    A = G.A_fault(L, 1, 0, 1, 4.46, 0.468, alpha=0.05, beta=0.03)
    assert A[0] == pytest.approx(1.0) and np.all(np.abs(A) <= 1)
    assert np.allclose(G.A_fault(L, 1, 1, 2, 8.0, 0.468, 0.05, 0.03), 1)   # h-k = 3N
    assert np.allclose(G.A_fault(L, 1, 0, 0, 3.9, 0.468, 0.05, 0.03), 1)   # l = 0
    odd = G.fault_fwhm(1, 0, 1, 4.46, 0.468, 0.0, 0.03)
    even = G.fault_fwhm(1, 0, 2, 5.80, 0.468, 0.0, 0.03)
    assert odd > 0 and even > 0                         # beta enters both parities


# ---------------------------------------------------------------- full pattern
@pytest.fixture(scope="module")
def gen():
    return G.HCPPatternGeneratorV2(kmin=3.0, kmax=9.6, n_out=6000)


def _fwhm(x, y):
    i = int(np.argmax(y))
    half = y[i] / 2
    l, r = i, i
    while l > 0 and y[l] > half:
        l -= 1
    while r < len(y) - 1 and y[r] > half:
        r += 1
    return x[r] - x[l]


def test_peaks_sit_at_kappa_hkl_and_have_unit_area(gen):
    for refl in gen.reflections[:4]:
        prof = gen.peak_profile(refl, 25, 0.2, 0.01, 10, 0.0, 0.0)
        assert abs(gen.offsets[np.argmax(prof)]) < 2 * gen.dk_local
        assert getattr(np, "trapezoid", getattr(np, "trapz", None))(prof, gen.offsets) == pytest.approx(1.0, rel=0.01)


def test_pattern_maxima_match_reflections(gen):
    from scipy.signal import find_peaks
    y = gen.generate(40, 0.1, 0.002, 10, 0, 0)
    idx, _ = find_peaks(y, height=0.05 * y.max())
    found = gen.kappa_grid[idx]
    for refl in gen.reflections:
        if refl[4] > 0.1:
            assert np.min(np.abs(found - refl[3])) < 0.01


def test_size_broadening_independent_of_kappa(gen):
    # Williamson-Hall: pure size broadening gives the same width at every kappa
    w = [_fwhm(gen.offsets, gen.peak_profile(r, 15, 0.2, 1e-9, 10, 0, 0))
         for r in gen.reflections[:6]]
    assert np.ptp(w) / np.mean(w) < 0.05


def test_strain_broadening_grows_with_kappa(gen):
    r1 = next(r for r in gen.reflections if (r[0], r[1], r[2]) == (1, 0, 0))
    r2 = next(r for r in gen.reflections if (r[0], r[1], r[2]) == (2, 0, 0))
    w1 = _fwhm(gen.offsets, gen.peak_profile(r1, 1e4, 0.01, 0.03, 10, 0, 0))
    w2 = _fwhm(gen.offsets, gen.peak_profile(r2, 1e4, 0.01, 0.03, 10, 0, 0))
    assert w2 > 1.5 * w1


def test_faults_do_not_touch_unaffected_peaks(gen):
    r = next(r for r in gen.reflections if (r[0], r[1], r[2]) == (1, 1, 0))
    p0 = gen.peak_profile(r, 25, 0.2, 0.01, 10, 0.0, 0.0)
    p1 = gen.peak_profile(r, 25, 0.2, 0.01, 10, 0.08, 0.05)
    assert np.allclose(p0, p1)


def test_fourier_range_covers_largest_crystallites(gen):
    assert gen.L_max > 3 * G.area_weighted_size(60, 0.5)
