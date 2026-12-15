#!/usr/bin/env python3
"""
Runs the 8-grain RVE through the deformation gradients of a reference path file and compares
the homogenized Cauchy stress with the one stored in the file.

    python check_reference_path.py <reference.csv> [--msh ...] [--tess ...] [--out folder]

The file has one row per increment: increment, gp_step, t_s, F (9 components, row by row),
then sigma_xx, sigma_yy, sigma_zz, sigma_xy, sigma_xz, sigma_yz [MPa]. Row 0 is the
undeformed state.
"""
import argparse
import os
import time

import numpy as np

import single_point_gp
from rve_crystal_plasticity import Micromodel

HERE = os.path.dirname(os.path.abspath(__file__))
VOIGT = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]


def main(reference, msh, tess, out):
    data = np.genfromtxt(reference, delimiter=",", names=True)
    rows = np.array(data.tolist())[1:]                                   # skip the undeformed row
    F = rows[:, 3:12].reshape(-1, 3, 3)
    sigma_ref = rows[:, 12:18]
    dt = float(np.diff(np.r_[0.0, rows[:, 2]]).mean())
    os.makedirs(out, exist_ok=True)
    t = time.time()
    results = single_point_gp.run(F - np.eye(3), dt, rve=Micromodel(msh_file=msh, tess_file=tess),
                                  prefix=os.path.join(out, "reference_check"), plot=None)
    sigma = np.array([[s[i, j] for i, j in VOIGT] for _, _, s in results])
    np.savetxt(os.path.join(out, "reference_check_sigma.txt"), np.column_stack([sigma, sigma_ref]),
               header="recomputed sig_xx yy zz xy xz yz | reference sig_xx yy zz xy xz yz [MPa]")
    diff = np.abs(sigma - sigma_ref)
    print(f"{len(F)} increments, dt {dt:g} s, {time.time() - t:.0f} s; |sigma_ref| up to {np.abs(sigma_ref).max():.1f} MPa")
    print(f"largest difference {diff.max():.2e} MPa (increment {np.unravel_index(diff.argmax(), diff.shape)[0] + 1}), "
          f"mean {diff.mean():.2e} MPa")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("reference")
    ap.add_argument("--msh", default=os.path.join(HERE, "rve", "rve8_box_periodicity.msh"))
    ap.add_argument("--tess", default=os.path.join(HERE, "rve", "rve8.tess"))
    ap.add_argument("--out", default="reference_check")
    a = ap.parse_args()
    main(a.reference, a.msh, a.tess, a.out)
