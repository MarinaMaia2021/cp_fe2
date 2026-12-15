"""Micromodel vs PRNN-CP on the training and test paths, and the loss history."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
names = ['xx', 'yy', 'zz', 'xy', 'xz', 'yz']
for label, f in [('train', 'train_path_seed_001.txt'), ('test', 'test_path_reference_seed_000.txt')]:
    d = np.loadtxt(f); p = np.load(f'prediction_{label}.npy')[0]; x = np.arange(1, len(d) + 1) / 5
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for k, a in enumerate(axes.ravel()):
        a.plot(x, d[:, 6 + k], color='black', lw=3.5, alpha=0.3, label='micromodel (rve8, crystal plasticity)')
        a.plot(x, p[:, k], color='#2a6fbb', lw=1.6, label='PRNN-CP, 8 points')
        a.set_title(f'$\\sigma_{{U,{names[k]}}}$'); a.grid(alpha=0.3)
    for a in axes[1]: a.set_xlabel('GP step (5 increments each, dt = 0.002 s)')
    for a in axes[:, 0]: a.set_ylabel('Cauchy stress [MPa]')
    axes[0, 0].legend(fontsize=9)
    what = 'training path (data_cp_prnn.py, seed 1)' if label == 'train' else 'test path (reference gp_path_seed_000, never seen in training)'
    fig.suptitle(f'PRNN-CP trained on ONE path: {what}', fontsize=11); fig.tight_layout(); fig.savefig(f'prnn_cp_{label}.png', dpi=130); plt.close(fig)
c = np.load('prnn_cp_8pts.npy', allow_pickle=True).item()
plt.figure(figsize=(6, 4)); plt.semilogy(c['train_losses'], lw=1); plt.xlabel('epoch'); plt.ylabel('normalized MSE (training path)'); plt.grid(alpha=0.3)
plt.tight_layout(); plt.savefig('prnn_cp_loss.png', dpi=130)
