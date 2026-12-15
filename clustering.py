#!/usr/bin/env python3
"""
Orientations and weights of the network's points, from clustering the grains of an RVE.

Each of the k points of the network gets one crystal orientation (never trained) and, with a fixed
decoder, one weight. They come from grouping the grains by orientation:
  * distance between two grains = misorientation angle under cubic symmetry;
  * volume-weighted k-medoids: choose k grains (the medoids) that minimise
        sum_i  volume_fraction_i * min_c misorientation(grain i, medoid c);
    exact search when there are few combinations (8 grains), otherwise PAM swaps with 20 random restarts;
  * each grain joins the cluster of its nearest medoid; the point of a cluster takes the medoid's
    orientation, and its weight is the cluster volume fraction (sum of its grains' volume fractions).
Special cases: k = number of grains gives one point per grain; k = m x number of grains gives every
grain m times, each copy with 1/m of the grain's volume fraction.

    python clustering.py clustering_rve100.pro          (a settings file, see pro_file.py)
    python clustering.py --rve rve8   --k 4 8 16
    python clustering.py --rve rve100 --k 4 8 16 32

Writes <rve>/clusters.npz with, for every k:
    k<k>_quaternions       (k, 4)  orientations of the points (Neper convention, scalar first)
    k<k>_volume_fractions  (k,)    cluster volume fractions = fixed decoder weights
    k<k>_medoid_grains     (k,)    grain represented by each point
    k<k>_grain_labels      (n,)    cluster of every grain (not for k > number of grains)
and grain_quaternions, grain_volume_fractions. The clusters.npz shipped with the project is the one
the reported networks were trained with; running this script again gives the same medoids and
assignments, with volume fractions equal up to floating-point round-off (about 1e-17).
"""
import argparse
import itertools
from math import comb

import numpy as np

import cp_model
from rve_crystal_plasticity import read_msh_mesh
from pro_file import parse_arguments
from settings import clusters_file, mesh_path, orientation_path, RVES


# ------------------------------------------------------------------ settings file
# The .pro file this script runs when it is started without arguments. Write a path or just the file
# name (found under inputs/). A .pro file named on the command line replaces it; None: command line only.
SETTINGS_FILE = "clustering_rve100.pro"


def cubic_symmetry_rotations():
    """The 24 proper rotations that map a cube onto itself."""
    rotations = []
    for permutation in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            S = np.zeros((3, 3))
            S[range(3), permutation] = signs
            if np.linalg.det(S) > 0:
                rotations.append(S)
    return np.array(rotations)


CUBIC_SYMMETRY = cubic_symmetry_rotations()


def misorientation_angles(rotations_a, rotations_b):
    """Misorientation angles [deg] between rotation sets (n, 3, 3) and (k, 3, 3): array (n, k)."""
    angles = np.empty((len(rotations_a), len(rotations_b)))
    for start in range(0, len(rotations_a), 200):                     # chunks keep the memory small
        relative = np.einsum("nji,kjl->nkil", rotations_a[start:start + 200], rotations_b)
        best_trace = np.einsum("nkil,sli->nks", relative, CUBIC_SYMMETRY).max(axis=2)
        angles[start:start + 200] = np.degrees(np.arccos(np.clip((best_trace - 1) / 2, -1, 1)))
    return angles


def weighted_k_medoids(distances, weights, k, restarts=20, seed=0, exact_limit=20000):
    """Medoids (sorted grain indices) and the cluster label of every grain."""
    n = len(distances)
    cost = lambda medoids: np.sum(weights * distances[:, list(medoids)].min(axis=1))
    if comb(n, k) <= exact_limit:                                      # every combination
        medoids = min(itertools.combinations(range(n), k), key=cost)
    else:                                                              # PAM swaps, several random starts
        rng = np.random.default_rng(seed)
        best = None
        for _ in range(restarts):
            candidate = list(rng.choice(n, k, replace=False, p=weights))
            while True:
                current, improved = cost(candidate), False
                for position in range(k):
                    for grain in range(n):
                        if grain in candidate:
                            continue
                        trial = candidate[:position] + [grain] + candidate[position + 1:]
                        trial_cost = cost(trial)
                        if trial_cost < current - 1e-12:
                            candidate, current, improved = trial, trial_cost, True
                if not improved:
                    break
            if best is None or current < best[0]:
                best = (current, sorted(candidate))
        medoids = best[1]
    medoids = np.array(sorted(medoids))
    return medoids, np.argmin(distances[:, medoids], axis=1)


def grain_volume_fractions(mesh_file, n_grains):
    """Volume fraction of every grain, from the tetrahedra of the mesh."""
    points, cells, grains = read_msh_mesh(mesh_file)
    corners = points[cells]
    volumes = np.abs(np.linalg.det(corners[:, 1:] - corners[:, :1])) / 6
    return np.bincount(grains, weights=volumes, minlength=n_grains) / volumes.sum()


def cluster_points(quaternions, volume_fractions, distances, k):
    """(point quaternions, point weights, medoid grains, grain labels or None) for k points."""
    n_grains = len(quaternions)
    if k > n_grains:
        if k % n_grains:
            raise ValueError(f"k = {k} is larger than the {n_grains} grains but not a multiple of it")
        copies = k // n_grains                                         # every grain `copies` times
        return (np.concatenate([quaternions] * copies), np.concatenate([volume_fractions] * copies) / copies,
                np.tile(np.arange(n_grains), copies), None)
    medoids, labels = weighted_k_medoids(distances, volume_fractions, k)
    weights = np.array([volume_fractions[labels == c].sum() for c in range(k)])
    return quaternions[medoids], weights, medoids, labels


def load_points(rve, k):
    """Point orientations (quaternions, (k, 4)) and cluster volume fractions ((k,)) stored for `rve`."""
    stored = np.load(clusters_file(rve))
    if f"k{k}_quaternions" not in stored:
        raise KeyError(f"no setup with k = {k} in {clusters_file(rve)}; run: python clustering.py --rve {rve} --k {k}")
    return stored[f"k{k}_quaternions"], stored[f"k{k}_volume_fractions"]


def main(rve, ks):
    quaternions = cp_model.read_tess_quaternions(orientation_path(rve))
    rotations = cp_model.rotation_matrices(quaternions)
    volume_fractions = grain_volume_fractions(mesh_path(rve), len(quaternions))
    distances = misorientation_angles(rotations, rotations)
    out = {"grain_quaternions": quaternions, "grain_volume_fractions": volume_fractions}
    for k in ks:
        point_quaternions, weights, medoids, labels = cluster_points(quaternions, volume_fractions, distances, k)
        out.update({f"k{k}_quaternions": point_quaternions, f"k{k}_volume_fractions": weights,
                    f"k{k}_medoid_grains": medoids})
        if labels is not None:
            out[f"k{k}_grain_labels"] = labels
            gap = distances[np.arange(len(quaternions)), medoids[labels]]
            print(f"k = {k:3d}: medoid grains {medoids.tolist()}; grain -> medoid misorientation: volume-weighted "
                  f"mean {np.sum(volume_fractions * gap):.1f} deg, max {gap.max():.1f} deg")
        else:
            print(f"k = {k:3d}: every grain {k // len(quaternions)} times")
    np.savez(clusters_file(rve), **out)
    print(f"saved {clusters_file(rve)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rve", choices=list(RVES), required=True)
    parser.add_argument("--k", type=int, nargs="+", required=True, help="numbers of points")
    args = parse_arguments(parser, settings_file=SETTINGS_FILE)
    main(args.rve, args.k)
