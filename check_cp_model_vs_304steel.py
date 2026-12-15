#!/usr/bin/env python3
"""
Checks that cp_model.material_point gives the same stress and history as the constitutive
law of models_304steel.py, for every grain of a .tess file, over a short plastic strain path.

models_304steel.py is imported as it is (not modified). It needs jax_fem only for its base
class, so a stand-in Problem class is registered when jax_fem is not installed; only
CrystalPlasticity.get_maps is used, on an object holding the same data custom_init sets.

    python check_cp_model_vs_304steel.py [--tess rve/rve8.tess] [--steps 12] [--dt 0.002]
"""
import argparse
import os
import sys
import types

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
HERE = os.path.dirname(os.path.abspath(__file__))

if "jax_fem" not in sys.modules:
    try:
        import jax_fem.problem  # noqa: F401
    except ImportError:
        stub = types.ModuleType("jax_fem.problem")
        stub.Problem = object
        sys.modules["jax_fem"] = types.ModuleType("jax_fem")
        sys.modules["jax_fem.problem"] = stub

import models_304steel as ref
import cp_model


def reference_maps(dt, slip_sys_file):
    """tensor_map and update_int_vars_map of models_304steel.CrystalPlasticity, with the data of custom_init."""
    obj = object.__new__(ref.CrystalPlasticity)
    obj.dim, obj.dt = 3, dt
    data = np.loadtxt(slip_sys_file)
    d = data[:, 3:] / np.linalg.norm(data[:, 3:], axis=1)[:, None]
    n = data[:, :3] / np.linalg.norm(data[:, :3], axis=1)[:, None]
    obj.Schmid_tensors = jax.vmap(jnp.outer)(d, n)
    obj.q = np.ones((len(data), len(data)))                         # r = 1, as in custom_init
    obj.C = cp_model.cubic_stiffness()                              # same C11, C12, C44 as custom_init
    obj.gss_initial = cp_model.GSS_INITIAL
    return ref.CrystalPlasticity.get_maps(obj)


def main(tess, steps, dt):
    slip = os.path.join(HERE, "input_slip_sys.txt")
    tensor_map, update_map = (jax.jit(f) for f in reference_maps(dt, slip))
    quats = cp_model.read_tess_quaternions(tess)
    R_all = cp_model.rotation_matrices(quats)
    C_rot, schmid_rot = cp_model.grain_tensors(tess, slip)
    p = cp_model.default_params()
    point = jax.jit(cp_model.material_point)

    # stretch then shear: about 1 % strain, well into the plastic range
    direction = np.array([[0.6, 0.3, -0.2], [0.1, -0.4, 0.5], [-0.3, 0.2, -0.2]]) * 0.01
    worst_P = worst_g = 0.0
    for g, R in enumerate(R_all):
        Fp_inv, res, slip_acc = np.eye(3), np.full(12, 90.0), np.zeros(12)
        hist = cp_model.initial_history((), 12)
        for k in range(1, steps + 1):
            H = direction * k / steps
            P_ref = np.array(tensor_map(H, Fp_inv, res, slip_acc, R))   # same R = get_rot_mat(q)
            Fp_inv, res, slip_acc, _ = (np.array(a) for a in update_map(H, Fp_inv, res, slip_acc, R))
            _, P, hist, ok = point(jnp.eye(3) + H, hist, C_rot[g], schmid_rot[g], dt, p)
            assert bool(ok)
            worst_P = max(worst_P, float(np.abs(np.array(P) - P_ref).max()))
            worst_g = max(worst_g, float(np.abs(np.array(hist.g) - res).max()))
        print(f"grain {g}: |P| {np.abs(P_ref).max():7.1f} MPa, slip resistance {res.min():.2f}-{res.max():.2f} MPa, "
              f"accumulated |slip| {np.abs(slip_acc).sum():.2e}", flush=True)
    print(f"largest difference over {len(R_all)} grains x {steps} steps: P {worst_P:.2e} MPa, "
          f"slip resistance {worst_g:.2e} MPa")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tess", default=os.path.join(HERE, "rve", "rve8.tess"))
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--dt", type=float, default=0.002)
    a = ap.parse_args()
    main(a.tess, a.steps, a.dt)
