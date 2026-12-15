"""
Thermodynamically consistent physically recurrent neural network with crystal-plasticity points
(TC PRNN), after Maia et al. (arXiv 2610.04067), at finite strain with the work-conjugate pair
Green-Lagrange strain E / second Piola-Kirchhoff stress S.

Input and output (same convention as the data files):
    stretch   U        (paths, steps, 6)  components [xx, yy, zz, xy, xz, yz], tensor shear
    time step dt       (paths, steps)     the crystal-plasticity law is rate dependent
    stress    sigma_U  (paths, steps, 6)  unrotated Cauchy stress, same components [MPa]

Layers (everything inside is symmetric 3x3 E / S):
    input wrapper    E_bar = (U U - I) / 2
    encoder          "3x3" (default, the TC 3x3 network):  E_j = W_j E_bar W_j,  W_j = L_j L_j^T symmetric
                     positive definite, L_j lower triangular with a softplus diagonal: 6 parameters per point
                     "6x6": e_j = A_j e_bar on Mandel vectors, A_j a general 6x6 matrix: 36 parameters per point
    material layer   point j: F_j with F_j^T F_j = I + 2 E_j (Cholesky factor), the crystal-plasticity law
                     cp_model.material_point(F_j) with the point's own orientation -> P_j, S_j = F_j^-1 P_j.
                     Each point carries its internal variables from step to step: this is the network's memory.
    decoder          transpose of the encoder, weights w_j = |theta_j| / sum |theta| (positive, summing to one):
                     "3x3": S_hat = sum_j w_j W_j S_j W_j        "6x6": s_hat = sum_j w_j A_j^T s_j
    output wrapper   sigma_U = U S_hat U / det U

Consistency by construction: S_hat : dE_bar = sum_j w_j S_j : dE_j (Hill-Mandel), so the network's free
energy and dissipation are positive-weighted sums of those of the points.

Parameter names (kept stable so that saved networks load): params["params"]["Encoder"]["L"] (3x3) or
["Encoder"]["A"] (6x6), and ["Decoder"]["theta"].
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import flax.linen as nn

jax.config.update("jax_enable_x64", True)

import cp_model
from settings import COMPONENT_INDICES, SLIP_SYSTEMS_FILE

_ROWS, _COLUMNS = np.array(COMPONENT_INDICES).T
_SOFTPLUS_OF_ONE_INVERSE = float(np.log(np.e - 1.0))       # softplus(x) = 1
_SQRT2 = float(np.sqrt(2.0))


# ------------------------------------------------------------------ tensor helpers
def to_tensor(vector):
    """6 components [xx, yy, zz, xy, xz, yz] -> symmetric 3x3, for any leading shape."""
    tensor = jnp.zeros(vector.shape[:-1] + (3, 3), dtype=vector.dtype)
    tensor = tensor.at[..., _ROWS, _COLUMNS].set(vector)
    return tensor.at[..., _COLUMNS, _ROWS].set(vector)


def to_vector(tensor):
    """Symmetric 3x3 -> 6 components [xx, yy, zz, xy, xz, yz]."""
    return tensor[..., _ROWS, _COLUMNS]


def to_mandel(tensor):
    """Symmetric 3x3 -> Mandel 6-vector [xx, yy, zz, sqrt2 yz, sqrt2 xz, sqrt2 xy] (so that S:E = s.e)."""
    return jnp.stack([tensor[..., 0, 0], tensor[..., 1, 1], tensor[..., 2, 2],
                      _SQRT2 * tensor[..., 1, 2], _SQRT2 * tensor[..., 0, 2], _SQRT2 * tensor[..., 0, 1]], axis=-1)


def from_mandel(vector):
    xx, yy, zz = vector[..., 0], vector[..., 1], vector[..., 2]
    yz, xz, xy = vector[..., 3] / _SQRT2, vector[..., 4] / _SQRT2, vector[..., 5] / _SQRT2
    return jnp.stack([jnp.stack([xx, xy, xz], -1), jnp.stack([xy, yy, yz], -1), jnp.stack([xz, yz, zz], -1)], -2)


def spd_from_parameters(raw):
    """(points, 6) parameters -> W_j = L_j L_j^T, L_j lower triangular with a softplus diagonal."""
    L = jnp.zeros((raw.shape[0], 3, 3), dtype=raw.dtype)
    L = L.at[:, [0, 1, 2], [0, 1, 2]].set(jax.nn.softplus(raw[:, :3]))       # diagonal: 00, 11, 22
    L = L.at[:, [1, 2, 2], [0, 0, 1]].set(raw[:, 3:])                        # below it: 10, 20, 21
    return L @ jnp.swapaxes(L, -1, -2)


# ------------------------------------------------------------------ material layer data
class MaterialPoints(NamedTuple):
    """Constant data of the material layer, one entry per point."""
    stiffness: jnp.ndarray        # (points, 3, 3, 3, 3) elastic tensor in the sample frame
    schmid_tensors: jnp.ndarray   # (points, slip systems, 3, 3) in the sample frame
    point_index: jnp.ndarray      # (points,)
    cp_parameters: cp_model.CPParams


def material_points(quaternions, slip_systems_file=SLIP_SYSTEMS_FILE):
    """MaterialPoints for points with the given crystal orientations (quaternions, (points, 4))."""
    schmid = cp_model.schmid_tensors(slip_systems_file)
    stiffness, schmid_rotated = cp_model.rotated_tensors(cp_model.rotation_matrices(quaternions),
                                                         cp_model.cubic_stiffness(), schmid)
    return MaterialPoints(stiffness=jnp.asarray(stiffness), schmid_tensors=jnp.asarray(schmid_rotated),
                          point_index=jnp.arange(len(quaternions)), cp_parameters=cp_model.default_params(schmid.shape[0]))


def initial_internal_variables(n_paths, n_points, n_slip_systems=12):
    return cp_model.initial_history((n_paths, n_points), n_slip_systems)


def point_response(E, Fp_inv, slip_resistance, slip, S_guess, stiffness, schmid, dt, cp_parameters):
    """One point: strain E (3x3) -> stress S (3x3), new internal variables, converged flag."""
    F = jnp.linalg.cholesky(jnp.eye(3) + 2.0 * E).T                 # F^T F = I + 2E
    _, P, new_internal_variables, converged = cp_model.material_point(
        F, cp_model.History(Fp_inv, slip_resistance, slip, S_guess), stiffness, schmid, dt, cp_parameters)
    S = jnp.linalg.solve(F, P)
    return 0.5 * (S + S.T), new_internal_variables, converged & jnp.all(jnp.isfinite(F))


# over the points (own material data), then over the paths (own time step)
_material_layer = jax.vmap(jax.vmap(point_response, in_axes=(0, 0, 0, 0, 0, 0, 0, None, None)),
                           in_axes=(0, 0, 0, 0, 0, None, None, 0, None))


# ------------------------------------------------------------------ encoders and decoder
class SymmetricEncoder(nn.Module):
    """'3x3' encoder: E_j = W_j E_bar W_j with W_j symmetric positive definite."""
    n_points: int
    init_spread: float = 0.05

    @nn.compact
    def __call__(self, E_bar):                                        # (paths, steps, 3, 3)
        def init(key, shape, dtype=jnp.float64):                      # W_j close to the identity (Taylor model)
            noise = self.init_spread * jax.random.normal(key, shape, dtype)
            return noise.at[:, :3].add(_SOFTPLUS_OF_ONE_INVERSE)
        W = spd_from_parameters(self.param("L", init, (self.n_points, 6)))
        return jnp.einsum("mij,bsjk,mkl->bsmil", W, E_bar, W), W


class GeneralEncoder(nn.Module):
    """'6x6' encoder: e_j = A_j e_bar on Mandel vectors, A_j a general 6x6 matrix."""
    n_points: int
    init_spread: float = 0.05

    @nn.compact
    def __call__(self, E_bar):
        def init(key, shape, dtype=jnp.float64):                      # A_j close to the identity
            return jnp.eye(6, dtype=dtype) + self.init_spread * jax.random.normal(key, shape, dtype)
        A = self.param("A", init, (self.n_points, 6, 6))
        return from_mandel(jnp.einsum("mij,bsj->bsmi", A, to_mandel(E_bar))), A


class TransposeDecoder(nn.Module):
    """S_hat = sum_j w_j W_j S_j W_j (or the 6x6 transpose), w_j = |theta_j| / sum |theta|."""
    n_points: int

    @nn.compact
    def __call__(self, S_points, encoder_matrices):                   # (paths, steps, points, 3, 3)
        def init(key, shape, dtype=jnp.float64):                      # near-uniform start
            return 1.0 + 0.01 * jax.random.uniform(key, shape, dtype)
        theta = self.param("theta", init, (self.n_points,))
        w = jnp.abs(theta) / jnp.sum(jnp.abs(theta))
        if encoder_matrices.shape[-1] == 6:                           # transpose of the 6x6 encoder
            return from_mandel(jnp.einsum("m,mji,bsmj->bsi", w, encoder_matrices, to_mandel(S_points)))
        return jnp.einsum("m,mij,bsmjk,mkl->bsil", w, encoder_matrices, S_points, encoder_matrices)


ENCODERS = {"3x3": SymmetricEncoder, "6x6": GeneralEncoder}


class TCPRNN(nn.Module):
    n_points: int
    init_spread: float = 0.05
    encoder_type: str = "3x3"

    def setup(self):
        self.encoder = ENCODERS[self.encoder_type](self.n_points, self.init_spread, name="Encoder")
        self.decoder = TransposeDecoder(self.n_points, name="Decoder")

    def __call__(self, stretch, time_steps, points, internal_variables=None, return_point_stresses=False):
        """
        stretch (paths, steps, 6), time_steps (paths, steps), points: MaterialPoints.
        Returns (stress (paths, steps, 6), final internal variables, all points converged),
        plus the point stresses S_j (paths, steps, points, 6) if return_point_stresses.
        """
        n_paths = stretch.shape[0]
        U = to_tensor(stretch)                                        # (paths, steps, 3, 3)
        E_bar = 0.5 * (U @ U - jnp.eye(3))                            # input wrapper
        E_points, encoder_matrices = self.encoder(E_bar)              # (paths, steps, points, 3, 3)
        if internal_variables is None:
            internal_variables = initial_internal_variables(n_paths, self.n_points, points.schmid_tensors.shape[1])

        def one_step(state, inputs):
            E_step, dt_step = inputs                                  # (paths, points, 3, 3), (paths,)
            S, new_state, converged = _material_layer(E_step, state.Fp_inv, state.g, state.slip, state.S,
                                                      points.stiffness, points.schmid_tensors, dt_step,
                                                      points.cp_parameters)
            return new_state, (S, jnp.all(converged))

        internal_variables, (S_points, converged) = jax.lax.scan(
            one_step, internal_variables, (jnp.swapaxes(E_points, 0, 1), jnp.swapaxes(time_steps, 0, 1)))
        S_points = jnp.swapaxes(S_points, 0, 1)                       # (paths, steps, points, 3, 3)
        S_hat = self.decoder(S_points, encoder_matrices)              # (paths, steps, 3, 3)
        stress = U @ S_hat @ U / jnp.linalg.det(U)[..., None, None]   # output wrapper
        out = (to_vector(stress), internal_variables, jnp.all(converged))
        return out + (to_vector(S_points),) if return_point_stresses else out


def create_network(points, random_key=jax.random.PRNGKey(0), init_spread=0.05, decoder_weights=None, encoder="3x3"):
    """
    (network, parameters) for the given MaterialPoints. decoder_weights: positive weights to set the decoder
    to (e.g. the cluster volume fractions); keeping them fixed is the optimizer's job (see train_network.py).
    Without them the decoder starts near-uniform.
    """
    network = TCPRNN(n_points=points.stiffness.shape[0], init_spread=init_spread, encoder_type=encoder)
    parameters = network.init(random_key, jnp.array([[[1.0, 1, 1, 0, 0, 0]]]), jnp.full((1, 1), 1e-3), points)
    if decoder_weights is not None:
        parameters["params"]["Decoder"]["theta"] = jnp.asarray(decoder_weights, jnp.float64)
    return network, parameters


def decoder_weights(parameters):
    """w_j of a parameter set."""
    theta = jnp.abs(jnp.asarray(parameters["params"]["Decoder"]["theta"]))
    return theta / jnp.sum(theta)


def encoder_matrices(parameters):
    """W_j (points, 3, 3) of a '3x3' network, or A_j (points, 6, 6) of a '6x6' one."""
    encoder = parameters["params"]["Encoder"]
    return spd_from_parameters(jnp.asarray(encoder["L"])) if "L" in encoder else jnp.asarray(encoder["A"])
