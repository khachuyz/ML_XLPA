"""
diagnose_v1.py
==============
Runs the same physics sanity checks against the ORIGINAL hcp_generator.py
(v1) and prints PASS/FAIL with the measured numbers.

Run from the repository root:   python diagnose_v1.py
"""
import numpy as np

import hcp_generator as V1        # original module
import hcp_generator_v2 as V2     # corrected module (reference values)


def report(name, ok, detail):
    print(f"[{'PASS' if ok else 'FAIL'}] {name:<48s} {detail}")


gen = V1.HCPPatternGenerator()
kg = gen.kappa_grid

# 1. Peak position of a single reflection
h, k, l = gen.reflections[0]
k0 = gen.kappas[0]
prof = gen._single_peak(h, k, l, 25, 0.2, 0.01, 10, 0.0, 0.0, k0, 1.0)
kmax_found = kg[np.argmax(prof)]
report("single peak maximum at kappa_hkl",
       abs(kmax_found - k0) < 0.01, f"expected {k0:.3f}, found {kmax_found:.3f} nm^-1")

# 2. Full pattern: are there local maxima near the reflections?
from scipy.signal import find_peaks
y = gen.generate(40, 0.1, 0.002, 10, 0, 0)
idx, _ = find_peaks(y, prominence=0.02 * y.max())
report("pattern has peaks near reflections",
       len(idx) >= len(gen.reflections) // 2,
       f"{len(idx)} prominent maxima for {len(gen.reflections)} reflections")

# 3. Size term
L = np.linspace(0.0, 140.0, 2801)
for s in (0.1, 0.5, 0.8):
    A = V1.A_size(L, 25, s)
    mono = np.all(np.diff(A) <= 1e-9)
    report(f"A_S monotone, sigma={s}", mono,
           f"A(1)={A[20]:.2f}, A(5)={A[100]:.2f}, A(20)={A[400]:.2f}  "
           f"(reference {V2.A_size(np.array([1, 5, 20.]), 25, s).round(2)})")

# 4. Fault term must satisfy |A_f| <= 1
Af = np.abs(V1.A_fault_hcp(L, 1, 0, 1, gen.a, gen.c, 0.04, 0.02))
report("|A_f(L)| <= 1", Af.max() <= 1 + 1e-9, f"max |A_f| = {Af.max():.3g}")

# 5. Wilkens function at small eta (should diverge logarithmically)
e = np.array([1e-3, 1e-2, 0.1])
report("Wilkens f(eta) large at small eta",
       V1.wilkens_f(e)[0] > 3,
       f"v1 f={V1.wilkens_f(e).round(3)}, reference f={V2.wilkens_f(e).round(3)}")

# 6. Contrast factor anisotropy: (002) should differ from (100)
c100 = V1.hcp_contrast_factor(1, 0, 0, gen.a, gen.c, gen.C_a, gen.q1)
c002 = V1.hcp_contrast_factor(0, 0, 2, gen.a, gen.c, gen.C_a, gen.q1)
report("contrast factor differs for (100) vs (002)",
       abs(c100 - c002) > 1e-3, f"C(100)={c100:.3f}, C(002)={c002:.3f}")

# 7. Fourier range
report("L_max covers large crystallites (3 <x>_area at m=60, s=0.5)",
       np.abs(gen.L_grid).max() > 3 * V2.area_weighted_size(60, 0.5),
       f"L_max = {np.abs(gen.L_grid).max():.0f} nm")
