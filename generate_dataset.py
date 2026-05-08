"""
generate_dataset.py
===================
Generate a large synthetic dataset of HCP XRD diffractograms and
save it to disk as a compressed NPZ file.

Parameter sampling ranges (Ti-like HCP, adjustable via CLI or API)
-------------------------------------------------------------------
  m       ~ Uniform(8,  60)   nm        crystallite size median
  sigma   ~ LogUniform(0.01, 0.8)       log-normal variance sqrt
  rho     ~ Uniform(0.001, 0.06) nm⁻²  dislocation density
  R_star  ~ Uniform(3,  25)    nm       effective outer cut-off radius
  alpha   ~ Uniform(0,  0.08)           stacking fault probability
  beta    ~ Uniform(0,  0.05)           twin fault probability

"""

import argparse
import time
from pathlib import Path

import numpy as np

from hcp_generator import HCPPatternGenerator
from augmentation import augment_batch
from preprocessor import preprocess_clean_batch


# -------------------------------------------------------------------
# Sampling helpers
# -------------------------------------------------------------------

def sample_parameters(n: int, seed: int = 0) -> np.ndarray:
    """
    Draw N parameter vectors uniformly from the physical prior.

    Returns  (N, 6) array with columns [m, sigma, rho, R_star, alpha, beta].
    """
    rng = np.random.default_rng(seed)

    m      = rng.uniform(8.0, 60.0, n)
    sigma  = np.exp(rng.uniform(np.log(0.01), np.log(0.8), n))  # log-uniform
    rho    = rng.uniform(0.001, 0.06, n)
    R_star = rng.uniform(3.0, 25.0, n)
    alpha  = rng.uniform(0.0, 0.08, n)
    beta   = rng.uniform(0.0, 0.05, n)

    return np.column_stack([m, sigma, rho, R_star, alpha, beta])


def _default_intensities(n_peaks: int, rng: np.random.Generator) -> np.ndarray:
    """Random relative intensities for each reflection."""
    ints = rng.uniform(0.05, 1.0, n_peaks)
    ints[-1] = 1.0          # normalise to strongest peak = 1
    return ints / ints.max()


# -------------------------------------------------------------------
# Main generation pipeline
# -------------------------------------------------------------------

def generate_dataset(
        n: int = 10_000,
        out_path: str = "hcp_dataset.npz",
        kappa_max: float = 14.0,
        n_grid_raw: int = 4096,
        n_grid_out: int = 1024,
        a: float = 0.295,
        c: float = 0.468,
        C_a: float = 0.28,
        q1: float = -0.35,
        augment: bool = True,
        noise_level: float = 0.01,
        jitter_frac: float = 0.015,
        delta_int: float = 0.02,
        seed: int = 42,
        chunk: int = 1000,
        verbose: bool = True,
):
    """
    Generate, augment, preprocess and save synthetic HCP XRD patterns.

    Parameters
    ----------
    n           : number of patterns to generate
    out_path    : output .npz file path
    kappa_max   : max κ [nm⁻¹]
    n_grid_raw  : Fourier resolution of the generator
    n_grid_out  : output pattern length after resampling
    a, c        : HCP lattice parameters [nm]
    C_a, q1     : contrast factor parameters
    augment     : whether to apply augmentation
    chunk       : process this many patterns at a time (memory control)
    """
    t0 = time.time()
    if verbose:
        print(f"Initialising HCP generator  (a={a}, c={c}, κ_max={kappa_max})…")

    gen = HCPPatternGenerator(a=a, c=c, kappa_max=kappa_max,
                               N_fourier=n_grid_raw, C_a=C_a, q1=q1)
    kappa_in = gen.kappa_grid

    if verbose:
        print(f"  {len(gen.reflections)} allowed HCP reflections found: "
              f"{[str(r) for r in gen.reflections[:8]]} …")

    params = sample_parameters(n, seed=seed)
    rng    = np.random.default_rng(seed + 1)

    all_patterns = []
    n_chunks = (n + chunk - 1) // chunk

    for ci in range(n_chunks):
        lo, hi = ci * chunk, min((ci + 1) * chunk, n)
        if verbose:
            print(f"\n[Chunk {ci+1}/{n_chunks}]  patterns {lo}–{hi}")

        p_chunk = params[lo:hi]

        # Fixed intensities per chunk (or per pattern — here simplified to fixed)
        intensities = _default_intensities(len(gen.reflections), rng)

        raw = gen.generate_batch(p_chunk, intensities=intensities,
                                  verbose=verbose)

        if augment:
            raw = augment_batch(raw, kappa_in, gen.kappas,
                                 noise_level=noise_level,
                                 jitter_frac=jitter_frac,
                                 delta_int=delta_int,
                                 seed=int(rng.integers(0, 2**31)))

        processed = preprocess_clean_batch(raw, kappa_in,
                                            n_out=n_grid_out,
                                            kappa_min=1.0,
                                            kappa_max=kappa_max)
        all_patterns.append(processed)

    patterns_arr = np.vstack(all_patterns).astype(np.float32)
    labels_arr   = params.astype(np.float32)

    kappa_out = np.linspace(1.0, kappa_max, n_grid_out)

    np.savez_compressed(
        out_path,
        patterns=patterns_arr,
        labels=labels_arr,
        kappa_grid=kappa_out,
        param_names=np.array(["m", "sigma", "rho", "R_star", "alpha", "beta"]),
        reflections=np.array(gen.reflections),
        kappas=gen.kappas,
        meta=np.array([n, n_grid_out, kappa_max, a, c]),
    )

    elapsed = time.time() - t0
    if verbose:
        print(f"\n✓ Saved {n} patterns → {out_path}")
        print(f"  Shapes: patterns {patterns_arr.shape}, labels {labels_arr.shape}")
        print(f"  Elapsed: {elapsed:.1f} s")

    return patterns_arr, labels_arr


# -------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate synthetic HCP XRD dataset for ML-XLPA"
    )
    parser.add_argument("--n",    type=int,   default=10_000)
    parser.add_argument("--out",  type=str,   default="hcp_dataset.npz")
    parser.add_argument("--kmax", type=float, default=14.0)
    parser.add_argument("--seed", type=int,   default=42)
    parser.add_argument("--chunk",type=int,   default=1000)
    parser.add_argument("--no-augment", action="store_true")
    args = parser.parse_args()

    generate_dataset(
        n=args.n,
        out_path=args.out,
        kappa_max=args.kmax,
        seed=args.seed,
        chunk=args.chunk,
        augment=not args.no_augment,
    )
