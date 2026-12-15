#!/usr/bin/env python3
"""
Random strain paths and their RVE response: the training, validation and test data of the network.

Loading type "gp" (the default and, for now, the only one): a smooth random history of logarithmic strain,
  * a Gaussian process (RBF kernel, variance `strain_variance`, correlation length `correlation_length`
    GP points) on `gp_points` points for each of the 6 strain components, of which only the deviatoric part
    is kept, plus a 7th GP for a small volumetric part (at most `max_volumetric_strain`);
  * linear interpolation in `increments_per_gp_step` increments between two GP points, each of `time_step` s;
  * deformation gradient F = exp(strain). F is symmetric, so the stretch is U = F and the rotation R = I,
    and the RVE's volume-averaged Cauchy stress is directly the unrotated stress the network learns.
A new loading type is a function like random_log_strain_path, listed in LOADING_FUNCTIONS and in
settings.LOADING_TYPES.

Path file (one row per increment, 13 columns):
    U_xx U_yy U_zz U_xy U_xz U_yz  sig_xx sig_yy sig_zz sig_xy sig_xz sig_yz  dt

Every data set folder holds data_settings.pro, the record of how its paths are made. One path through the
RVE (this is what generate_data.py starts, one process per path):
    python strain_paths.py --data-folder ../rve8/paths/gp/standard --set train --seed 101
"""
import argparse
import os
import tempfile
import time

import numpy as np
from scipy.linalg import expm

from auxFunctions import _gp_loading
from pro_file import read_pro_file, write_pro_file
from settings import (COMPONENT_INDICES, DATA_SETTINGS_FILE, FIRST_SEED, LOADING_TYPES, PathShape, mesh_path,
                      orientation_path)

FILE_HEADER = "U_xx U_yy U_zz U_xy U_xz U_yz sig_xx sig_yy sig_zz sig_xy sig_xz sig_yz dt"
INCREMENTS_PER_GP_STEP = 5


def random_log_strain_path(n_gp_points=60, increments_per_gp_step=INCREMENTS_PER_GP_STEP, variance=8e-4,
                           lengthscale=20, volumetric_limit=0.002, seed=1):
    """Logarithmic strain of every increment, shape (increments_per_gp_step * (n_gp_points - 1), 3, 3)."""
    gp_curves = np.array([_gp_loading(n_gp_points, lengthscale=lengthscale, variance=variance, seed=1000 * seed + curve)
                          for curve in range(7)])                        # 6 components + volumetric part
    strain = np.zeros((n_gp_points, 3, 3))
    for curve, (i, j) in enumerate(COMPONENT_INDICES):
        strain[:, i, j] = strain[:, j, i] = gp_curves[curve]
    strain -= np.trace(strain, axis1=1, axis2=2)[:, None, None] * np.eye(3) / 3      # deviatoric part only
    volumetric = gp_curves[6] - gp_curves[6][0]
    if np.abs(volumetric).max() > 0:
        volumetric *= volumetric_limit / np.abs(volumetric).max()
    strain += volumetric[:, None, None] * np.eye(3) / 3                             # trace(strain) = volumetric
    strain -= strain[0]                                                             # start undeformed

    # linear interpolation between two GP points
    fractions = np.arange(1, increments_per_gp_step + 1) / increments_per_gp_step
    return np.concatenate([strain[p] + fractions[:, None, None] * (strain[p + 1] - strain[p])[None]
                           for p in range(n_gp_points - 1)])


def rve_response(log_strains, time_step, rve_model, output_prefix):
    """Runs the RVE through F = exp(strain). Returns stretch U (n, 6) and Cauchy stress (n, 6) [MPa]."""
    import single_point_gp
    deformation_gradients = np.array([expm(strain) for strain in log_strains])
    steps = single_point_gp.run(deformation_gradients - np.eye(3), time_step, rve=rve_model, prefix=output_prefix, plot=None)
    stretch = np.array([[F[i, j] for i, j in COMPONENT_INDICES] for F in deformation_gradients])
    stress = np.array([[sigma[i, j] for i, j in COMPONENT_INDICES] for _, _, sigma in steps])
    return stretch, stress


def write_path(file_name, stretch, stress, time_step):
    os.makedirs(os.path.dirname(os.path.abspath(file_name)), exist_ok=True)
    np.savetxt(file_name, np.column_stack([stretch, stress, np.full(len(stretch), time_step)]), header=FILE_HEADER)


def read_path(file_name):
    """One path file: stretch U (s, 6), Cauchy stress (s, 6), time steps (s,)."""
    data = np.loadtxt(file_name)
    return data[:, :6], data[:, 6:12], data[:, 12]


def read_paths(file_names):
    """Several path files of equal length, stacked: stretch (n, s, 6), stress (n, s, 6), time steps (n, s)."""
    paths = [read_path(f) for f in file_names]
    return tuple(np.stack([p[part] for p in paths]) for part in range(3))


# ------------------------------------------------------------------ loading types
def gp_log_strains(shape, seed):
    return random_log_strain_path(n_gp_points=shape.gp_points, increments_per_gp_step=shape.increments_per_gp_step,
                                  variance=shape.strain_variance, lengthscale=shape.correlation_length,
                                  volumetric_limit=shape.max_volumetric_strain, seed=seed)


LOADING_FUNCTIONS = {"gp": gp_log_strains}
assert set(LOADING_FUNCTIONS) == set(LOADING_TYPES)


# ------------------------------------------------------------------ the record of a data set
SHAPE_TYPES = {"time_step": float, "gp_points": int, "correlation_length": float, "strain_variance": float,
               "max_volumetric_strain": float, "increments_per_gp_step": int}


def data_record(rve, loading, data_name, shape):
    """What makes the paths of a data set (the counts are not part of it: a data set can grow)."""
    return {"rve": rve, "loading": loading, "data_name": data_name,
            **{name: SHAPE_TYPES[name](getattr(shape, name)) for name in SHAPE_TYPES}}


def write_data_record(folder, record):
    write_pro_file(os.path.join(folder, DATA_SETTINGS_FILE), record,
                   header="How the paths of this data set are made (written by generate_data.py; do not edit).\n"
                          f"Seeds: train {FIRST_SEED['train']}..., validation {FIRST_SEED['validation']}..., "
                          f"test {FIRST_SEED['test']}...")


def read_data_record(folder):
    """(rve, loading, data name, PathShape) of a data set folder."""
    record = {name: text for name, (text, _) in read_pro_file(os.path.join(folder, DATA_SETTINGS_FILE)).items()}
    shape = PathShape(**{name: SHAPE_TYPES[name](record[name]) for name in SHAPE_TYPES})
    return record["rve"], record["loading"], record["data_name"], shape


def generate_path(folder, set_name, seed):
    """Makes one path of the data set in `folder` (see its data_settings.pro); skipped if it exists."""
    rve, loading, _, shape = read_data_record(folder)
    output = os.path.join(folder, set_name, f"path_seed_{seed:03d}.txt")
    if os.path.exists(output):
        print(f"{output} exists, skipped", flush=True)
        return
    from rve_crystal_plasticity import Micromodel
    start = time.time()
    rve_model = Micromodel(msh_file=mesh_path(rve), tess_file=orientation_path(rve))
    log_strains = LOADING_FUNCTIONS[loading](shape, seed)
    with tempfile.TemporaryDirectory() as scratch:      # the RVE driver's own per-step output is not kept
        stretch, stress = rve_response(log_strains, shape.time_step, rve_model, os.path.join(scratch, "rve"))
    write_path(output, stretch, stress, shape.time_step)
    print(f"{output}: {len(stretch)} increments, peak |log strain| {np.abs(log_strains).max():.4f}, "
          f"max |sigma| {np.abs(stress).max():.1f} MPa, {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-folder", required=True, help="data set folder holding data_settings.pro")
    parser.add_argument("--set", choices=list(FIRST_SEED), required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    generate_path(args.data_folder, args.set, args.seed)
