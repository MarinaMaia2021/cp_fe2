#!/usr/bin/env python3
"""
Training and test sets for prnn_jax_cp.py: GP stretch paths run through the crystal
plasticity RVE, one file per path, with the generator of data_cp_prnn.py.

    python generate_paths_cp_prnn.py --set train --seeds 101 102 ... 110
    python generate_paths_cp_prnn.py --set validation --seeds 301 302 303 304 305
    python generate_paths_cp_prnn.py --set test  --seeds 201 202 203 204 205 --dt 0.0002 --dt-in-name

Each file is written to <folder>/<set>/path_seed_XXX.txt (path_seed_XXX_dt<dt>.txt with
--dt-in-name, so one strain path can be stored at several rates), one row per increment:
    U_xx U_yy U_zz U_xy U_xz U_yz  sig_xx sig_yy sig_zz sig_xy sig_xz sig_yz  dt
A path that already exists is skipped, so a stopped run can be continued.
"""

import argparse
import os
import time

import numpy as np

from data_cp_prnn import gp_log_strain_path, run_path
from rve_crystal_plasticity import Micromodel

HEADER = "U_xx U_yy U_zz U_xy U_xz U_yz sig_xx sig_yy sig_zz sig_xy sig_xz sig_yz dt"


def generate(seeds, folder, msh, tess, gp_steps=60, dt=0.002, dt_in_name=False):
    os.makedirs(folder, exist_ok=True)
    rve = Micromodel(msh_file=msh, tess_file=tess)
    for seed in seeds:
        name = f"path_seed_{seed:03d}" + (f"_dt{dt:g}" if dt_in_name else "")
        path = os.path.join(folder, name + ".txt")
        if os.path.exists(path):
            print(f"{path} exists, skipped", flush=True)
            continue
        t = time.time()
        eps = gp_log_strain_path(n_gp_steps=gp_steps, seed=seed)
        U, sigma = run_path(eps, dt, rve, prefix=os.path.join(folder, "rve_" + name[5:]))
        np.savetxt(path, np.column_stack([U, sigma, np.full(len(U), dt)]), header=HEADER)
        print(f"{path}: {len(U)} increments, peak |log strain| {np.abs(eps).max():.4f}, "
              f"max |sigma| {np.abs(sigma).max():.1f} MPa, {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["train", "validation", "test"], required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--folder", default="paths", help="sets go to <folder>/train, <folder>/validation and <folder>/test")
    parser.add_argument("--msh", default="rve/rve8_box_periodicity.msh")
    parser.add_argument("--tess", default="rve/rve8.tess")
    parser.add_argument("--gp-steps", type=int, default=60)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--dt-in-name", action="store_true", help="add the dt to the file name")
    args = parser.parse_args()
    generate(args.seeds, os.path.join(args.folder, args.set), args.msh, args.tess, args.gp_steps, args.dt, args.dt_in_name)