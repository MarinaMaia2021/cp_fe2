#!/usr/bin/env python3
"""
Groups the grains of an RVE into clusters of similar orientation and shows them: the
orientations a PRNN-CP would use with one fictitious point per cluster, and its decoder
weights (cluster volume fractions).

Clustering: k-medoids on the misorientation angle (cubic symmetry), weighted by grain
volume; the representative of a cluster is a real grain (the medoid). Exact enumeration
when it is cheap (few grains), otherwise alternating PAM swaps with several restarts.

One row per number of clusters k:
  1) section through the RVE, every element coloured by its grain's cluster
  2) {100} or {111} pole figure: every grain coloured by cluster (marker area ~ volume),
     the k representative orientations as black-edged stars
  3) orientation map: one dot per grain, placed so that distances approximate
     misorientations (classical multidimensional scaling; a 2-D picture of a 3-D space,
     so only approximate - the printed correlation says how faithful it is)
  4) decoder weights = cluster volume fractions, with the number of grains per cluster

    python plot_grain_clusters.py --tess rve/rve8.tess --msh rve/rve8_box_periodicity.msh --clusters 2 4 8
    python plot_grain_clusters.py --tess rve/rve100.tess --msh rve/rve100.msh --clusters 8 16 --out clusters100.png

Also prints, for every k, how far grains are from their representative, and saves the
clusters (representative grains, labels, volume fractions, quaternions) to <out>.npz.
"""
import argparse
import itertools
from math import comb

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cp_model
from rve_crystal_plasticity import read_msh_mesh


def cubic_symmetry():
    """The 24 proper rotations of the cube."""
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            S = np.zeros((3, 3))
            S[range(3), perm] = signs
            if np.linalg.det(S) > 0:
                ops.append(S)
    return np.array(ops)


SYM = cubic_symmetry()


def misorientation(Ra, Rb):
    """Misorientation angles [deg] between rotation sets Ra (n,3,3) and Rb (k,3,3): (n, k)."""
    out = np.empty((len(Ra), len(Rb)))
    for i in range(0, len(Ra), 200):                                   # chunks keep memory small
        M = np.einsum("nji,kjl->nkil", Ra[i:i + 200], Rb)
        tr = np.einsum("nkil,sli->nks", M, SYM).max(axis=2)
        out[i:i + 200] = np.degrees(np.arccos(np.clip((tr - 1) / 2, -1, 1)))
    return out


def kmedoids(D, w, k, restarts=20, seed=0, exact_limit=20000):
    """Volume-weighted k-medoids: minimises sum_i w_i * min_c D[i, medoid_c]."""
    n = len(D)
    cost = lambda m: np.sum(w * D[:, list(m)].min(axis=1))
    if comb(n, k) <= exact_limit:                                      # exact
        medoids = min(itertools.combinations(range(n), k), key=cost)
    else:                                                              # PAM swaps, several restarts
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(restarts):
            m = list(rng.choice(n, k, replace=False, p=w))
            while True:
                current, improved = cost(m), False
                for a in range(k):
                    for cand in range(n):
                        if cand in m:
                            continue
                        trial = m[:a] + [cand] + m[a + 1:]
                        c = cost(trial)
                        if c < current - 1e-12:
                            m, current, improved = trial, c, True
                if not improved:
                    break
            if best is None or current < best[0]:
                best = (current, sorted(m))
        medoids = best[1]
    medoids = np.array(sorted(medoids))
    return medoids, np.argmin(D[:, medoids], axis=1)


def grain_volume_fractions(points, cells, grains, n_grains):
    X = points[cells]
    vol = np.abs(np.linalg.det(X[:, 1:4] - X[:, :1])) / 6               # tetrahedra (first 4 nodes)
    return np.bincount(grains, weights=vol, minlength=n_grains) / vol.sum()


def colours(k):
    if k <= 10:
        return plt.cm.tab10(np.arange(k))
    if k <= 20:
        return plt.cm.tab20(np.arange(k))
    return plt.cm.hsv(np.linspace(0, 1, k, endpoint=False))


def stereo(v):
    v = np.where(v[..., 2:3] < 0, -v, v)                                 # upper hemisphere
    return v[..., 0] / (1 + v[..., 2]), v[..., 1] / (1 + v[..., 2])


def main(tess, msh, ks, out, axis, position, family):
    q = cp_model.read_tess_quaternions(tess)
    R = cp_model.rotation_matrices(q)                                    # crystal -> sample
    n = len(q)
    if max(ks) > n or min(ks) < 1:
        raise SystemExit(f"the number of clusters must be between 1 and the number of grains ({n})")
    points, cells, grains = read_msh_mesh(msh)
    vf = grain_volume_fractions(points, cells, grains, n)
    D = misorientation(R, R)

    # orientation map (classical MDS of the misorientation matrix)
    J = np.eye(n) - 1 / n
    ev, evec = np.linalg.eigh(-0.5 * J @ (D ** 2) @ J)
    XY = evec[:, -2:][:, ::-1] * np.sqrt(np.maximum(ev[-2:][::-1], 0))
    iu = np.triu_indices(n, 1)
    fit = np.corrcoef(np.linalg.norm(XY[:, None] - XY[None], axis=2)[iu], D[iu])[0, 1] if n > 2 else 1.0

    # section
    ax_i = "xyz".index(axis)
    other = [i for i in range(3) if i != ax_i]
    cent = points[cells].mean(axis=1)
    lo, hi = points[:, ax_i].min(), points[:, ax_i].max()
    plane = lo + position * (hi - lo)
    thickness = 0.04 * (hi - lo)
    sec = np.abs(cent[:, ax_i] - plane) < thickness
    marker_size = max(1.0, 20000 / max(sec.sum(), 1))

    if family == "100":
        poles = np.eye(3)
    else:
        poles = np.array([[1, 1, 1], [-1, 1, 1], [1, -1, 1], [1, 1, -1]]) / np.sqrt(3)

    print(f"{n} grains, volume fractions {vf.min():.4f}-{vf.max():.4f}; orientation map fidelity "
          f"(correlation of map distance with misorientation) {fit:.2f}")
    fig, axes = plt.subplots(len(ks), 4, figsize=(23, 5.6 * len(ks)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 1, 1, 1.15]))
    saved = {"grain_vf": vf, "quaternions": q}
    for row, k in enumerate(ks):
        medoids, labels = kmedoids(D, vf, k)
        w = np.array([vf[labels == c].sum() for c in range(k)])
        d = D[np.arange(n), medoids[labels]]
        print(f"k = {k:3d}: representatives {medoids.tolist()}; grain -> representative: volume-weighted mean "
              f"{np.sum(vf * d):.1f} deg, max {d.max():.1f} deg; weights {np.round(w, 4).tolist()}")
        saved.update({f"k{k}_medoids": medoids, f"k{k}_labels": labels, f"k{k}_weights": w, f"k{k}_quaternions": q[medoids]})
        col = colours(k)

        a = axes[row, 0]
        a.scatter(cent[sec, other[0]], cent[sec, other[1]], c=col[labels[grains[sec]]], s=marker_size,
                  marker="s", linewidths=0)
        a.set_aspect("equal"); a.set_xlabel("xyz"[other[0]]); a.set_ylabel("xyz"[other[1]])
        cut = np.unique(grains[sec])
        a.set_title(f"k = {k}: section {axis} = {plane:.2f}, each grain coloured by its cluster\n"
                    f"this plane cuts {len(cut)} of {n} grains and {len(np.unique(labels[cut]))} of {k} clusters",
                    fontsize=10)

        a = axes[row, 1]
        a.add_patch(plt.Circle((0, 0), 1, fill=False, color="gray"))
        size = 3000 / n ** 0.5
        for g in range(n):
            x, y = stereo(poles @ R[g].T)
            a.scatter(x, y, s=size * vf[g] * n, color=col[labels[g]], alpha=0.55, linewidths=0)
        for c, g in enumerate(medoids):
            x, y = stereo(poles @ R[g].T)
            a.scatter(x, y, s=170, marker="*", color=col[c], edgecolors="k", linewidths=1.0, zorder=5)
        a.set_aspect("equal"); a.set_xlim(-1.08, 1.08); a.set_ylim(-1.08, 1.08); a.axis("off")
        a.text(1.02, 0, "x"); a.text(0, 1.03, "y")
        a.set_title(f"k = {k}: {{{family}}} pole figure (z out of page), {len(poles)} dots per grain;\n"
                    f"stars: the {k} representative orientations", fontsize=10)

        a = axes[row, 2]
        a.scatter(*XY.T, s=size * vf * n * 1.5, c=col[labels], alpha=0.6, linewidths=0)
        a.scatter(*XY[medoids].T, s=220, marker="*", c=col, edgecolors="k", linewidths=1.0, zorder=5)
        a.set_aspect("equal"); a.set_xlabel("map coordinate 1 [deg]"); a.set_ylabel("map coordinate 2 [deg]")
        a.grid(alpha=0.3)
        a.set_title(f"k = {k}: orientation map, one dot per grain (area ~ volume);\n"
                    f"close dots = similar orientation (approximate, fidelity {fit:.2f})", fontsize=10)

        a = axes[row, 3]
        order = np.argsort(w)[::-1]
        a.bar(np.arange(k), w[order], color=col[order], edgecolor="k", linewidth=0.5)
        if k <= 40:
            for i, c in enumerate(order):
                a.text(i, w[c] + 0.004 * w.max() / 0.15, f"{np.sum(labels == c)}", ha="center", fontsize=8)
            a.set_xticks(np.arange(k)); a.set_xticklabels([f"g{medoids[c]}" for c in order], rotation=60, fontsize=8)
        a.axhline(1 / k, color="gray", ls="--", lw=1, label=f"uniform 1/{k}")
        a.set_ylabel("decoder weight = cluster volume fraction"); a.legend(fontsize=8); a.grid(alpha=0.3, axis="y")
        a.set_title(f"k = {k}: decoder weights; above bar: grains in cluster,\nlabel: representative grain", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    np.savez(out.rsplit(".", 1)[0] + ".npz", **saved)
    print(f"saved {out} and {out.rsplit('.', 1)[0]}.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tess", required=True, help="Neper .tess file with the grain orientations")
    ap.add_argument("--msh", required=True, help="mesh of the same RVE (for grain volumes and the section)")
    ap.add_argument("--clusters", type=int, nargs="+", required=True, help="numbers of clusters, one row each")
    ap.add_argument("--out", default="grain_clusters.png")
    ap.add_argument("--axis", choices=["x", "y", "z"], default="z", help="normal of the section plane")
    ap.add_argument("--position", type=float, default=0.5, help="section position, 0..1 along that axis")
    ap.add_argument("--poles", choices=["100", "111"], default="100", help="pole figure family")
    a = ap.parse_args()
    main(a.tess, a.msh, a.clusters, a.out, a.axis, a.position, a.poles)
