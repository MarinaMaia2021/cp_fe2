"""
Crystal plasticity at one integration point, in pure JAX.

The equations and parameters are those of models_304steel.py (Kalidindi-type
hardening, implicit S-based update). Differences, none of which change the physics:

  * dt is a runtime argument, so the step size can vary (needed for sub-stepping).
  * The inner Newton loop has an iteration limit and reports convergence.
  * NaN counts as "worse" in the line search, so it can no longer be accepted.
  * Rotated elastic and Schmid tensors are precomputed per grain.
  * The inner solve starts from a given S instead of always from zero (faster, and it
    converges to the same tolerance).
  * The tangent comes from one differentiable Newton step at the converged S, which
    is the implicit function theorem written without a custom_jvp.

This is the only implementation of the constitutive model: the RVE (rve_crystal_plasticity.py,
used by fe2_cp.py and single_point_gp.py) and the PRNN material layer (prnn_jax_cp.py) all
call material_point() below. It is checked against models_304steel.py itself by
check_cp_model_vs_304steel.py.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

MAX_NEWTON = 60        # inner Newton iterations
MAX_LINE_SEARCH = 8    # step halvings per Newton iteration
INNER_TOL = 1e-8       # |S - C:E| [MPa]


class CPParams(NamedTuple):
    q: jnp.ndarray     # latent hardening matrix
    h: float = 392.9772       # initial hardening [MPa]
    t_sat: float = 7295.1754  # saturation strength [MPa]
    gss_a: float = 8.0        # hardening exponent
    ao: float = 0.001         # reference strain rate
    xm: float = 1.0 / 120.0   # rate sensitivity exponent


GSS_INITIAL = 90.0     # initial slip resistance [MPa]


def rotation_matrices(quats):
    """Rotation matrices from scalar-first quaternions (same formula as get_rot_mat)."""
    q0, q1, q2, q3 = np.asarray(quats).T
    return np.stack([
        q0*q0 + q1*q1 - q2*q2 - q3*q3, 2*q1*q2 - 2*q0*q3, 2*q1*q3 + 2*q0*q2,
        2*q1*q2 + 2*q0*q3, q0*q0 - q1*q1 + q2*q2 - q3*q3, 2*q2*q3 - 2*q0*q1,
        2*q1*q3 - 2*q0*q2, 2*q2*q3 + 2*q0*q1, q0*q0 - q1*q1 - q2*q2 + q3*q3,
    ], axis=1).reshape(-1, 3, 3)


def cubic_stiffness(C11=2.622e5, C12=1.120e5, C44=0.746e5):
    """Cubic elastic tensor C_ijkl [MPa], crystal axes."""
    C = np.zeros((3, 3, 3, 3))
    for i in range(3):
        C[i, i, i, i] = C11
        for j in range(3):
            if i != j:
                C[i, i, j, j] = C12
                C[i, j, i, j] = C[i, j, j, i] = C44
    return C


def schmid_tensors(slip_sys_file):
    """Schmid tensors from a file with one 'normal direction' row per slip system."""
    data = np.loadtxt(slip_sys_file)
    normals = data[:, :3] / np.linalg.norm(data[:, :3], axis=1, keepdims=True)
    directions = data[:, 3:] / np.linalg.norm(data[:, 3:], axis=1, keepdims=True)
    return np.einsum("si,sj->sij", directions, normals)


def rotated_tensors(rot_mats, C, schmid):
    """Elastic and Schmid tensors in the sample frame, one entry per grain."""
    C_rot = np.einsum("gia,gjb,gkc,gld,abcd->gijkl", rot_mats, rot_mats, rot_mats, rot_mats, C, optimize=True)
    schmid_rot = np.einsum("gia,gjb,sab->gsij", rot_mats, rot_mats, schmid, optimize=True)
    return C_rot, schmid_rot


def _plastic_update(F, Fp_inv_old, g_old, slip_old, schmid, S, dt, p):
    """Slip, hardening and Fe for a trial S (`helper` in models_304steel.py)."""
    tau = jnp.sum(S[None, :, :] * schmid, axis=(1, 2))
    gamma_inc = p.ao * dt * jnp.abs(tau / g_old) ** (1.0 / p.xm) * jnp.sign(tau)

    tmp = p.h * jnp.abs(gamma_inc) * jnp.abs(1 - g_old / p.t_sat) ** p.gss_a * jnp.sign(1 - g_old / p.t_sat)
    g_new = g_old + p.q @ tmp
    slip_new = slip_old + gamma_inc

    L_plastic_inc = jnp.sum(gamma_inc[:, None, None] * schmid, axis=0)
    Fp_inv_new = Fp_inv_old @ (jnp.eye(3) - L_plastic_inc)
    return Fp_inv_new, g_new, slip_new, F @ Fp_inv_new


def _residual(y, F, Fp_inv_old, g_old, slip_old, C, schmid, dt, p):
    S = y.reshape(3, 3)
    *_, Fe = _plastic_update(F, Fp_inv_old, g_old, slip_old, schmid, S, dt, p)
    E = 0.5 * (Fe.T @ Fe - jnp.eye(3))
    return (S - jnp.sum(C * E[None, None, :, :], axis=(2, 3))).reshape(-1)


def _solve_S(y0, F, Fp_inv_old, g_old, slip_old, C, schmid, dt, p):
    """Inner Newton with the halving line search of models_304steel.py, from the guess y0."""
    res_fn = lambda y: _residual(y, F, Fp_inv_old, g_old, slip_old, C, schmid, dt, p)
    jac_fn = jax.jacfwd(res_fn)

    def not_done(state):
        step, res, _ = state
        return (step < MAX_NEWTON) & ~(jnp.linalg.norm(res) <= INNER_TOL)

    def newton(state):
        step, res, y = state
        y_inc = jnp.linalg.solve(jac_fn(y), -res)

        def keep_halving(ls):
            _, crt_res, sub = ls
            return ~(jnp.linalg.norm(crt_res) < jnp.linalg.norm(res)) & (sub < MAX_LINE_SEARCH)

        def halve(ls):
            relax, _, sub = ls
            return 0.5 * relax, res_fn(y + relax * y_inc), sub + 1

        relax, new_res, _ = jax.lax.while_loop(keep_halving, halve, (1.0, res, 0))
        return step + 1, new_res, y + 2.0 * relax * y_inc

    _, res, y = jax.lax.while_loop(not_done, newton, (0, res_fn(y0), y0))
    return y, jnp.linalg.norm(res) <= INNER_TOL


class History(NamedTuple):
    """History of a material point (any leading shape)."""
    Fp_inv: jnp.ndarray    # inverse plastic deformation gradient (..., 3, 3)
    g: jnp.ndarray         # slip resistances (..., n_slip)
    slip: jnp.ndarray      # accumulated slip (..., n_slip)
    S: jnp.ndarray         # last second Piola-Kirchhoff stress (..., 3, 3), only a warm start


def initial_history(shape=(), n_slip=12):
    """Undeformed, unloaded state, for points of leading shape `shape`."""
    shape = tuple(shape)
    return History(Fp_inv=jnp.broadcast_to(jnp.eye(3), shape + (3, 3)),
                   g=jnp.full(shape + (n_slip,), GSS_INITIAL),
                   slip=jnp.zeros(shape + (n_slip,)),
                   S=jnp.zeros(shape + (3, 3)))


def material_point(F, history, C, schmid, dt, p):
    """
    THE constitutive update, used by every code (micro RVE of fe2_cp / single_point_gp,
    and the material layer of the PRNN).

    F: deformation gradient (3, 3); history: History of one point; C, schmid: elastic
    and Schmid tensors of the grain in the sample frame; dt: time increment; p: CPParams.
    Returns (sigma, P, new_history, converged): local Cauchy and first Piola-Kirchhoff
    stresses, the updated history and the convergence flag of the inner Newton loop.

    The inner Newton loop is not differentiated. At its converged point one Newton step
    carries the exact derivatives with respect to F and to the history (implicit
    function theorem), so jax.jacfwd (tangents) and jax.grad (training) are exact.
    """
    sg = jax.lax.stop_gradient
    Fp_inv, g, slip, S_guess = history
    y_conv, converged = _solve_S(sg(S_guess).reshape(-1), sg(F), sg(Fp_inv), sg(g), sg(slip),
                                 C, schmid, sg(dt), p)

    residual = lambda y: _residual(y, F, Fp_inv, g, slip, C, schmid, dt, p)
    J = sg(jax.jacfwd(residual)(y_conv))
    y = y_conv - jnp.linalg.solve(J, residual(y_conv))

    S = y.reshape(3, 3)
    Fp_inv_new, g_new, slip_new, Fe = _plastic_update(F, Fp_inv, g, slip, schmid, S, dt, p)
    sigma = Fe @ S @ Fe.T / jnp.linalg.det(Fe)
    P = jnp.linalg.det(F) * sigma @ jnp.linalg.inv(F).T
    return sigma, P, History(Fp_inv_new, g_new, slip_new, S), converged


# ---------------------------------------------------------------------------
# Material data: grain orientations and parameters, shared by every code
# ---------------------------------------------------------------------------

def read_tess_quaternions(tess_file):
    """Grain orientations from the *ori section of a Neper .tess file (scalar-first quaternions)."""
    with open(tess_file) as f:
        lines = f.readlines()
    start = next(i for i, line in enumerate(lines) if line.strip() == "*ori")
    assert "quaternion" in lines[start + 1], "expected quaternion descriptor"
    quats = []
    for line in lines[start + 2:]:
        if line.lstrip().startswith("*"):
            break
        quats.append([float(v) for v in line.split()])
    return np.array(quats)


def default_params(n_slip=12):
    """Parameters of models_304steel.py: latent hardening r = 1 (q = ones)."""
    return CPParams(q=np.ones((n_slip, n_slip)))


def grain_tensors(tess_file, slip_sys_file):
    """Elastic and Schmid tensors of every grain of a .tess file, in the sample frame."""
    schmid = schmid_tensors(slip_sys_file)
    return rotated_tensors(rotation_matrices(read_tess_quaternions(tess_file)), cubic_stiffness(), schmid)


# ---------------------------------------------------------------------------
# Batched update with the tangent, for the RVE
# ---------------------------------------------------------------------------

def _point_stress(H, S_guess, Fp_inv_old, g_old, slip_old, C, schmid, dt, p):
    sigma, P, new, converged = material_point(H + jnp.eye(3), History(Fp_inv_old, g_old, slip_old, S_guess),
                                              C, schmid, dt, p)
    return P, (P, new.Fp_inv, new.g, new.slip, converged, new.S)


# P, dP/dH and the updated history for a batch of points.
# S_guess only speeds up the inner solve: zeros are always a valid guess.
# Returns (A, (P, Fp_inv, g, slip, converged, S)), with A of shape (n, 3, 3, 3, 3).
update_and_tangent_batched = jax.jit(jax.vmap(
    jax.jacfwd(_point_stress, argnums=0, has_aux=True),
    in_axes=(0, 0, 0, 0, 0, 0, 0, None, None),
))
