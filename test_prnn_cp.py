"""Checks of prnn_jax_cp.py before training (8-grain orientations)."""
import os, sys, time
CORE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'); sys.path.insert(0, CORE)
import numpy as np, jax, jax.numpy as jnp
import prnn_jax_cp as M, cp_model
B = os.path.join(CORE, 'rve', '')
model, params, mat = M.create_prnn_cp_model(B + 'rve8.tess', os.path.join(CORE, 'input_slip_sys.txt'), n_matpts=8)
apply = jax.jit(lambda p, U, dt, h=None: model.apply(p, U, dt, mat, h, return_points=True))
I6 = np.array([1, 1, 1, 0, 0, 0.])
d = np.array([0.004, -0.002, -0.001, 0.0015, -0.001, 0.002])    # stretch increment per step
n = 6; U = jnp.array((I6 + np.arange(1, n + 1)[:, None] * d)[None]); dt = jnp.full((1, n), 0.002)
print('W_j close to I: max|W - I| =', float(jnp.abs(M.SPDEncoder.weights(params) - jnp.eye(3)).max()), ' decoder weights', np.round(np.array(M.SparseSharedNormLayer.weights(params)), 4))

# 1) undeformed: zero stress
s0, _, ok, _ = apply(params, jnp.tile(I6, (1, 3, 1)), jnp.full((1, 3), 0.002))
print('1) U = I: max|sigma| =', float(jnp.abs(s0).max()), 'converged', bool(ok))

# 2) with W_j = I every point sees F = U: compare each point with cp_model directly
pI = jax.tree_util.tree_map(lambda a: a, params)
pI['params']['Encoder']['L'] = jnp.zeros((8, 6)).at[:, :3].set(M._SOFTPLUS_INV_1)
t = time.time(); s, hist, ok, sp = apply(pI, U, dt); print('   forward 6 steps, 8 points:', round(time.time() - t, 2), 's (incl. compile)')
q = cp_model.default_params(); err = 0
for j in range(8):
    Fp, g, sl, S = np.eye(3)[None], np.full((1, 12), 90.), np.zeros((1, 12)), np.zeros((1, 3, 3))
    for k in range(n):
        F = M.to_tensor(U[0, k]); A, (P, Fp, g, sl, c, S) = cp_model.update_and_tangent_batched(
            (F - jnp.eye(3))[None], S, Fp, g, sl, mat.C[j][None], mat.schmid[j][None], 0.002, q)
        sig = np.array(P[0]) @ np.array(F).T / np.linalg.det(F)
        err = max(err, np.abs(M.to_vector(sig) - np.array(sp[0, k, j])).max())
print('2) W = I, each point vs cp_model: max|dsigma| =', err, 'MPa; plastic:', bool(np.abs(np.array(hist.slip)).max() > 1e-6), ' sigma_U last', np.round(np.array(s[0, -1]), 2))

# 3) tangent dsigma_U/dU (forward mode) vs FD at the last step, default (random) W
_, h5, _, _ = apply(params, U[:, :-1], dt[:, :-1])
f = jax.jit(lambda u: model.apply(params, u[None, None], dt[:, :1], mat, h5)[0][0, 0])
Jad = np.array(jax.jacfwd(f)(U[0, -1])); h = 1e-7; Jfd = np.zeros((6, 6))
for c in range(6):
    e = np.zeros(6); e[c] = h; Jfd[:, c] = (np.array(f(U[0, -1] + e)) - np.array(f(U[0, -1] - e))) / (2 * h)
print('3) dsigma_U/dU, autodiff vs FD: rel err', np.linalg.norm(Jad - Jfd) / np.linalg.norm(Jfd))

# 4) gradient of a loss over the whole sequence w.r.t. encoder and decoder weights (reverse mode, BPTT) vs FD
target = jnp.array(np.random.default_rng(0).normal(size=(1, n, 6)) * 50)
loss = jax.jit(lambda p: jnp.mean((model.apply(p, U, dt, mat)[0] - target) ** 2))
t = time.time(); gr = jax.grad(loss)(params); print('   reverse-mode gradient:', round(time.time() - t, 2), 's (incl. compile)')
worst = 0
for name in ['Encoder', 'Decoder']:
    key = 'L' if name == 'Encoder' else 'raw_weights'
    a = np.array(params['params'][name][key]); g_ad = np.array(gr['params'][name][key]).ravel(); g_fd = np.zeros(a.size)
    for i in range(a.size):
        for sgn in (1, -1):
            pp = jax.tree_util.tree_map(lambda x: x, params); b = a.ravel().copy(); b[i] += sgn * 1e-6
            pp['params'][name][key] = jnp.array(b.reshape(a.shape)); g_fd[i] += sgn * float(loss(pp)) / 2e-6
    e = np.linalg.norm(g_ad - g_fd) / np.linalg.norm(g_fd); worst = max(worst, e)
    print(f'4) d loss / d {name} weights, autodiff vs FD: rel err {e:.2e} ({a.size} weights)')
