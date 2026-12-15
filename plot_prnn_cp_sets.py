"""Predictions of the trained PRNN-CP vs the micromodel, for every training and test path, plus the loss curve."""
import sys, glob, os
CORE = '' # os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'core'); sys.path.insert(0, CORE)
import numpy as np, jax.numpy as jnp
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import prnn_jax_cp as M
from trainer_cp import TrainerCP, read_path

B = os.path.join(CORE, 'cp_rve_box_8grain_coarse', '')
checkpoint = sys.argv[1] if len(sys.argv) > 1 else 'prnn_cp_8pts_10paths'
model, _, mat = M.create_prnn_cp_model(B + 'rve8.tess', os.path.join(CORE, 'input_slip_sys.txt'), n_matpts=8)
params, scale = TrainerCP.load(checkpoint)
names = ['xx', 'yy', 'zz', 'xy', 'xz', 'yz']
os.makedirs('figures', exist_ok=True)

sets = [('train', f) for f in sorted(glob.glob('paths/train/path_seed_*.txt'))] + \
       [('test', f) for f in sorted(glob.glob('paths/test/path_seed_*.txt'))]
rows = []
for kind, f in sets:
    U, sigma, dt = read_path(f)
    pred = np.array(model.apply(params, jnp.asarray(U[None]), jnp.asarray(dt[None]), mat)[0][0])
    err = np.abs(pred - sigma)
    nmse = float(np.mean(((pred - sigma) / np.array(scale)) ** 2))
    rel = np.linalg.norm(pred - sigma, axis=1).mean() / np.linalg.norm(sigma, axis=1).mean()
    seed = os.path.basename(f)[10:13]
    rows.append((kind, seed, nmse, err.mean(), err.max(), np.abs(sigma).max(), rel))

    x = np.arange(1, len(U) + 1) / 5
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for k, a in enumerate(axes.ravel()):
        a.plot(x, sigma[:, k], color='black', lw=3.5, alpha=0.3, label='micromodel (rve8, crystal plasticity)')
        a.plot(x, pred[:, k], color='#2a6fbb' if kind == 'train' else '#d1495b', lw=1.6, label='PRNN-CP, 8 points')
        a.set_title(f'$\\sigma_{{U,{names[k]}}}$'); a.grid(alpha=0.3)
    for a in axes[1]: a.set_xlabel('GP step (5 increments each, dt = 0.002 s)')
    for a in axes[:, 0]: a.set_ylabel('Cauchy stress [MPa]')
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(f'{"TRAINING" if kind == "train" else "TEST (never seen in training)"} path, seed {seed}: '
                 f'mean |error| {err.mean():.1f} MPa, max |error| {err.max():.1f} MPa, relative {100 * rel:.1f} %', fontsize=11)
    fig.tight_layout(); fig.savefig(f'figures/{kind}_seed_{seed}.png', dpi=110); plt.close(fig)

c = np.load(checkpoint + '.npy', allow_pickle=True).item()
plt.figure(figsize=(7, 4.2)); plt.semilogy(c['train_losses'], lw=1.2, label='training set (10 paths)')
plt.xlabel('epoch'); plt.ylabel('normalized MSE'); plt.grid(alpha=0.3, which='both'); plt.legend()
plt.title(f'Loss, best {c["best_val"]:.2e} after {c["epoch"] + 1} epochs'); plt.tight_layout(); plt.savefig('figures/loss.png', dpi=130)

print(f'{"set":6s} {"seed":>4s} {"norm. MSE":>10s} {"mean|err|":>10s} {"max|err|":>9s} {"max|sig|":>9s} {"relative":>9s}')
for kind, seed, nmse, mean, mx, smax, rel in rows:
    print(f'{kind:6s} {seed:>4s} {nmse:10.2e} {mean:9.1f}  {mx:8.1f}  {smax:8.1f}  {100 * rel:7.1f} %')
for kind in ('train', 'test'):
    r = [x for x in rows if x[0] == kind]
    print(f'{kind} average: mean|err| {np.mean([x[3] for x in r]):.1f} MPa, relative {100 * np.mean([x[6] for x in r]):.1f} %')
