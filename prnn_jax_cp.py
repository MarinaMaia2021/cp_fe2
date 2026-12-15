"""
Physically recurrent neural network (PRNN) with crystal plasticity in the material layer,
following Maia et al., Mechanics of Materials 198 (2024) 105145.

    input   U        macro stretch, 6 components [xx, yy, zz, xy, xz, yz] (tensor shear)
            dt       time increment of every step (the model is rate dependent)
    output  sigma_U  unrotated macro Cauchy stress, same 6 components

Encoder:         one symmetric positive definite (SPD) matrix W_j = L_j L_j^T per
                 fictitious material point, 6 weights each (softplus on the diagonal
                 of L_j), giving the point's deformation gradient
                     F_j = W_j (U - I) + I
Material layer:  every point runs the crystal plasticity model of cp_model.py (the one
                 used by problem.py, single_point_gp and fe2_cp), with the orientation
                 of one grain of the reference RVE: point j uses grain j mod n_grains,
                 so n_matpts must be a multiple of n_grains. The history of every point
                 (Fp_inv, slip resistance, slip, and S as a warm start) is carried from
                 step to step, which gives the network its memory.
Decoder:         one positive weight per point, shared by its 6 stress components and
                 normalized to sum to one, with no cross-component terms:
                     sigma_U = sum_j w_j sigma_j,   sigma_j = local Cauchy stress
In a macro problem with F = R U, the stress is sigma_F = R sigma_U R^T.

Gradients: the inner Newton loop of the point model is not differentiated. At its
converged point, one Newton step carries the exact derivative with respect to F_j and to
the history (implicit function theorem), so forward mode (tangent dsigma/dU) and reverse
mode (training, backpropagation through time) are both exact.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn

jax.config.update("jax_enable_x64", True)

import cp_model
from cp_model import CPParams

VOIGT = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]   # order of the 6 components
_ROWS, _COLS = np.array(VOIGT).T
_SOFTPLUS_INV_1 = float(np.log(np.e - 1.0))                  # softplus(x) = 1


def to_tensor(v):
    """6 components [xx, yy, zz, xy, xz, yz] -> symmetric 3x3, for any leading shape."""
    T = jnp.zeros(v.shape[:-1] + (3, 3), dtype=v.dtype)
    T = T.at[..., _ROWS, _COLS].set(v)
    return T.at[..., _COLS, _ROWS].set(v)


def to_vector(T):
    """Symmetric 3x3 -> 6 components [xx, yy, zz, xy, xz, yz]."""
    return T[..., _ROWS, _COLS]


class CPMaterial(NamedTuple):
    """Constant data of the material layer: one entry per fictitious material point."""
    C: jnp.ndarray         # (m, 3, 3, 3, 3) elastic tensor in the sample frame
    schmid: jnp.ndarray    # (m, 12, 3, 3) Schmid tensors in the sample frame
    grain: jnp.ndarray     # (m,) grain of the reference RVE used by each point
    params: CPParams       # hardening and flow parameters


CPHistory = cp_model.History        # (Fp_inv, g, slip, S), shape (batch, m, ...)


def init_history(batch, n_matpts, n_slip=12):
    return cp_model.initial_history((batch, n_matpts), n_slip)


def point_update(F, Fp_inv, g, slip, S_guess, C, schmid, dt, p):
    """One fictitious material point: cp_model.material_point, the model every code uses."""
    sigma, _, new_history, converged = cp_model.material_point(
        F, cp_model.History(Fp_inv, g, slip, S_guess), C, schmid, dt, p)
    return sigma, new_history, converged


# over the points of one path (own C, schmid, history), then over the paths (own dt)
_points = jax.vmap(point_update, in_axes=(0, 0, 0, 0, 0, 0, 0, None, None))
_layer = jax.vmap(_points, in_axes=(0, 0, 0, 0, 0, None, None, 0, None))


class SPDEncoder(nn.Module):
    """F_j = L_j L_j^T (U - I) + I, with L_j lower triangular and a positive diagonal."""
    n_matpts: int
    init_spread: float = 0.05     # random spread around W_j = I

    @nn.compact
    def __call__(self, U):
        def init(key, shape, dtype=jnp.float64):
            noise = self.init_spread * jax.random.normal(key, shape, dtype)
            return noise.at[:, :3].add(_SOFTPLUS_INV_1)          # W_j close to I
        # columns: diagonal (00, 11, 22), then off-diagonal (10, 20, 21)
        raw = self.param("L", init, (self.n_matpts, 6))
        L = jnp.zeros((self.n_matpts, 3, 3), dtype=raw.dtype)
        L = L.at[:, [0, 1, 2], [0, 1, 2]].set(jax.nn.softplus(raw[:, :3]))
        L = L.at[:, [1, 2, 2], [0, 0, 1]].set(raw[:, 3:])
        W = L @ jnp.swapaxes(L, -1, -2)                           # (m, 3, 3)

        H = to_tensor(U) - jnp.eye(3)                             # (b, s, 3, 3)
        return jnp.einsum("mij,bsjk->bsmik", W, H) + jnp.eye(3)   # (b, s, m, 3, 3)

    @staticmethod
    def weights(params):
        """W_j of a parameter set, for inspection."""
        raw = jnp.asarray(params["params"]["Encoder"]["L"])
        L = jnp.zeros((raw.shape[0], 3, 3)).at[:, [0, 1, 2], [0, 1, 2]].set(jax.nn.softplus(raw[:, :3]))
        L = L.at[:, [1, 2, 2], [0, 0, 1]].set(raw[:, 3:])
        return L @ jnp.swapaxes(L, -1, -2)


class SparseSharedNormLayer(nn.Module):
    """One positive weight per point, shared by its components, summing to one."""
    n_matpts: int

    @nn.compact
    def __call__(self, sigma_points):                              # (b, s, m, 6)
        raw = self.param("raw_weights", nn.initializers.uniform(dtype=jnp.float64), (self.n_matpts,))
        w = jax.nn.softplus(raw)
        return jnp.einsum("bsmo,m->bso", sigma_points, w / jnp.sum(w))

    @staticmethod
    def weights(params):
        w = jax.nn.softplus(jnp.asarray(params["params"]["Decoder"]["raw_weights"]))
        return w / jnp.sum(w)


class PRNNCP(nn.Module):
    n_matpts: int
    init_spread: float = 0.05

    def setup(self):
        self.encoder = SPDEncoder(self.n_matpts, self.init_spread, name="Encoder")
        self.decoder = SparseSharedNormLayer(self.n_matpts, name="Decoder")

    def __call__(self, U, dt, material, history=None, return_points=False):
        """
        U: (b, s, 6), dt: (b, s). Returns (sigma_U (b, s, 6), final history, converged),
        and also the local stresses of every point (b, s, m, 6) if return_points.
        """
        b = U.shape[0]
        F = self.encoder(U)
        if history is None:
            history = init_history(b, self.n_matpts, material.schmid.shape[1])

        def step(hist, inputs):
            F_t, dt_t = inputs                                     # (b, m, 3, 3), (b,)
            sigma, new_hist, converged = _layer(F_t, hist.Fp_inv, hist.g, hist.slip, hist.S,
                                                material.C, material.schmid, dt_t, material.params)
            return new_hist, (to_vector(sigma), jnp.all(converged))

        history, (sigma_points, converged) = jax.lax.scan(
            step, history, (jnp.swapaxes(F, 0, 1), jnp.swapaxes(dt, 0, 1)))
        sigma_points = jnp.swapaxes(sigma_points, 0, 1)              # (b, s, m, 6)
        out = (self.decoder(sigma_points), history, jnp.all(converged))
        return out + (sigma_points,) if return_points else out


def create_material(n_matpts, tess_file, slip_sys_file):
    """Material layer data: orientations from the .tess file, point j uses grain j mod n_grains."""
    quats = cp_model.read_tess_quaternions(tess_file)
    n_grains = quats.shape[0]
    if n_matpts % n_grains:
        raise ValueError(f"n_matpts = {n_matpts} must be a multiple of the {n_grains} grains of {tess_file}")
    schmid = cp_model.schmid_tensors(slip_sys_file)
    C_rot, schmid_rot = cp_model.rotated_tensors(cp_model.rotation_matrices(quats), cp_model.cubic_stiffness(), schmid)
    grain = np.arange(n_matpts) % n_grains
    return CPMaterial(C=jnp.asarray(C_rot[grain]), schmid=jnp.asarray(schmid_rot[grain]),
                      grain=jnp.asarray(grain), params=cp_model.default_params(schmid.shape[0]))


def create_prnn_cp_model(tess_file, slip_sys_file, n_matpts=8, random_key=jax.random.PRNGKey(0), init_spread=0.05):
    """Returns (model, params, material)."""
    model = PRNNCP(n_matpts=n_matpts, init_spread=init_spread)
    material = create_material(n_matpts, tess_file, slip_sys_file)
    identity = jnp.array([[[1.0, 1.0, 1.0, 0.0, 0.0, 0.0]]])
    params = model.init(random_key, identity, jnp.full((1, 1), 1e-3), material)
    print(f"New PRNN-CP: input (stretch) 6, material layer {n_matpts} crystal plasticity points, output (Cauchy) 6")
    return model, params, material
