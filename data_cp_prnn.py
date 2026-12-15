#!/usr/bin/env python3
"""
Training data for prnn_jax_cp.py: stretch paths run through the crystal plasticity RVE.

A path is built like the reference gp_path_seed_000: a GP for each of the 5 deviatoric
log-strain components and a small volumetric part, interpolated linearly in 5 increments
per GP step, F = exp(eps). F is then symmetric, so U = F, R = I, and the computed Cauchy
stress is already the unrotated stress sigma_U the network learns.

Output file, one row per increment:
    U_xx U_yy U_zz U_xy U_xz U_yz  sig_xx sig_yy sig_zz sig_xy sig_xz sig_yz  dt

    python data_cp_prnn.py --seed 1 --output train_path_seed_001.txt
"""

import argparse

import numpy as np
from scipy.linalg import expm

from auxFunctions import _gp_loading
from prnn_jax_cp import VOIGT
from rve_crystal_plasticity import Micromodel
import single_point_gp


def gp_log_strain_path(n_gp_steps=60, increments_per_step=5, variance=8e-4, lengthscale=20,
                       volumetric_limit=0.002, seed=1):
    """Log strain per increment, shape (n, 3, 3), tensor shear, starting from zero."""
    curves = np.array([_gp_loading(n_gp_steps, lengthscale=lengthscale, variance=variance, seed=1000 * seed + a)
                       for a in range(7)])                              # 6 components + volumetric
    eps = np.zeros((n_gp_steps, 3, 3))
    for a, (i, j) in enumerate(VOIGT):
        eps[:, i, j] = eps[:, j, i] = curves[a]
    eps -= np.trace(eps, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3     # deviatoric part
    volumetric = curves[6] - curves[6][0]
    if np.abs(volumetric).max() > 0:
        volumetric *= volumetric_limit / np.abs(volumetric).max()
    eps += volumetric[:, None, None] * np.eye(3) / 3                         # trace(eps) = volumetric
    eps -= eps[0]                                                            # start undeformed

    # linear interpolation between GP steps
    fractions = np.arange(1, increments_per_step + 1) / increments_per_step
    return np.concatenate([eps[k] + fractions[:, None, None] * (eps[k + 1] - eps[k])[None]
                           for k in range(n_gp_steps - 1)])


def run_path(eps, dt, rve, prefix):
    """Runs the RVE through F = exp(eps). Returns U (n, 6), sigma_U (n, 6)."""
    F = np.array([expm(e) for e in eps])
    results = single_point_gp.run(F - np.eye(3), dt, rve=rve, prefix=prefix, plot=None)
    U = np.array([[F_k[i, j] for i, j in VOIGT] for F_k in F])
    sigma = np.array([[s[i, j] for i, j in VOIGT] for _, _, s in results])
    return U, sigma


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--gp-steps", type=int, default=60)
    parser.add_argument("--dt", type=float, default=0.002, help="time increment of every increment [s]")
    parser.add_argument("--msh", default="rve/rve8_box_periodicity.msh")
    parser.add_argument("--tess", default="rve/rve8.tess")
    parser.add_argument("--output", default="train_path_seed_001.txt")
    args = parser.parse_args()

    eps = gp_log_strain_path(n_gp_steps=args.gp_steps, seed=args.seed)
    print(f"path: {len(eps)} increments, peak |log strain| {np.abs(eps).max():.4f}, "
          f"peak |volumetric| {np.abs(np.trace(eps, axis1=1, axis2=2)).max():.4f}", flush=True)
    rve = Micromodel(msh_file=args.msh, tess_file=args.tess)
    U, sigma = run_path(eps, args.dt, rve, prefix=args.output.rsplit(".", 1)[0])
    header = "U_xx U_yy U_zz U_xy U_xz U_yz sig_xx sig_yy sig_zz sig_xy sig_xz sig_yz dt"
    np.savetxt(args.output, np.column_stack([U, sigma, np.full(len(U), args.dt)]), header=header)
    print(f"Saved {args.output}", flush=True)
