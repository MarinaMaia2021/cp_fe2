#!/usr/bin/env python3
"""
All figures of the project, with LaTeX text (figure_style.py). Saved in <PROJECT_DIR>/figures.

    python make_figures.py                     # every figure whose data exists
    python make_figures.py --figures summary best-curves losses clusters cluster-details
    python make_figures.py figures.pro         # a settings file (see pro_file.py): figures = summary losses

  summary          test_errors_summary.png: relative and largest test error against the number of points k,
                   one row per RVE, one line per study (mean over the keys, bar = range of the keys)
  best-curves      best_network_<rve>_test_seed_XXX.png: the 6 stresses of one test path, RVE against the
                   network with the lowest test error of that RVE; the path shown is the one whose relative
                   error is closest to that network's value on the whole test set
  losses           loss_curves_<rve>_<study>.png: training and validation loss of every network of a study
  clusters         clustering_<rve>.png: a section of the RVE coloured by the orientation that represents each
                   grain (its own, or its cluster's medoid for k points), and the decoder weights
  cluster-details  cluster_details_<rve>.png: per k, the section coloured by cluster, a {100} pole figure
                   and an orientation map (one dot per grain, distance ~ misorientation)
Tests on another data set (<study>_on_..._test_errors.csv) are not drawn.
Inputs: <rve>/results/<study>_test_errors.csv and _test_predictions.npz (test_networks.py), the networks
(train_network.py), <rve>/clusters.npz (clustering.py), and the mesh and orientation files.
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

import cp_model
from clustering import misorientation_angles
from figure_style import (PAGE_WIDTH, POINT_COLOURS, STRESS_LABELS, STUDY_COLOURS, STUDY_MARKERS, save, study_label,
                          use_latex_style)
from pro_file import parse_arguments
from rve_crystal_plasticity import read_msh_mesh
from settings import FIGURES_DIR, RVE_TITLES, RVES, clusters_file, mesh_path, orientation_path, rve_dir
from trainer import load_loss_history


# ------------------------------------------------------------------ reading results
# ------------------------------------------------------------------ settings file
# The .pro file this script runs when it is started without arguments. Write a path or just the file
# name (found under inputs/). A .pro file named on the command line replaces it; None: command line only.
SETTINGS_FILE = "figures.pro"


def read_test_errors(rve):
    """{study: rows of <study>_test_errors.csv}, studies sorted by training paths, then decoder."""
    studies = {}
    for file_name in glob.glob(rve_dir(rve, "results", "*_test_errors.csv")):
        if "_on_" in os.path.basename(file_name):            # tested on another data set
            continue
        rows = list(csv.DictReader(open(file_name)))
        for row in rows:
            for field in ("k", "key", "n_train", "n_val", "epochs"):
                row[field] = int(row[field])
            for field in ("rel", "mean", "max", "best_val", "seconds"):
                row[field] = float(row[field])
        studies[os.path.basename(file_name)[:-len("_test_errors.csv")]] = rows
    order = lambda study: (studies[study][0]["n_train"], studies[study][0]["decoder"] == "trainable", study)
    return {study: studies[study] for study in sorted(studies, key=order)}


def label_of(row):
    return study_label(row["n_train"], row["n_val"], row["decoder"])


# ------------------------------------------------------------------ test errors against k
def figure_summary():
    rves = [rve for rve in RVES if read_test_errors(rve)]
    figure, axes = plt.subplots(len(rves), 2, figsize=(PAGE_WIDTH, 2.3 * len(rves)), sharex=True, squeeze=False)
    all_k = sorted({row["k"] for rve in rves for rows in read_test_errors(rve).values() for row in rows})
    for line, rve in enumerate(rves):
        studies = read_test_errors(rve)
        n_test = len(np.load(rve_dir(rve, "results", f"{next(iter(studies))}_test_predictions.npz"))["seeds"])
        handles = []
        for s, (study, rows) in enumerate(studies.items()):
            offset = (s - (len(studies) - 1) / 2) * 0.08
            trainable = rows[0]["decoder"] == "trainable"
            for axis, field, scale in zip(axes[line], ["rel", "max"], [100, 1]):
                ks = sorted({row["k"] for row in rows})
                values = [np.array([scale * row[field] for row in rows if row["k"] == k]) for k in ks]
                mean = np.array([v.mean() for v in values])
                spread = np.array([[m - v.min() for v, m in zip(values, mean)], [v.max() - m for v, m in zip(values, mean)]])
                handle = axis.errorbar(np.log2(ks) + offset, mean, yerr=spread, color=STUDY_COLOURS[s % 6],
                                       marker=STUDY_MARKERS[s % 6], ms=4, lw=1.0, capsize=2,
                                       mfc="white" if trainable else STUDY_COLOURS[s % 6], label=label_of(rows[0]))
            handles.append(handle)
        axes[line, 0].set_ylabel("relative test error [\\%]")
        axes[line, 1].set_ylabel(r"largest $|$test error$|$ [MPa]")
        axes[line, 0].set_title(f"{RVE_TITLES[rve]}, {n_test} test paths", loc="left")
        for axis in axes[line]:
            axis.set_ylim(bottom=0)
        axes[line, 1].legend(handles=handles, loc="lower left", fontsize=6.5)
    for axis in axes[-1]:
        axis.set_xticks(np.log2(all_k), [str(k) for k in all_k])
        axis.set_xlabel("number of points $k$")
    figure.tight_layout()
    return save(figure, os.path.join(FIGURES_DIR, "test_errors_summary.png"))


# ------------------------------------------------------------------ representative test path of the best network
def figure_best_curve(rve):
    studies = read_test_errors(rve)
    study, best = min(((study, row) for study, rows in studies.items() for row in rows), key=lambda sr: sr[1]["rel"])
    saved = np.load(rve_dir(rve, "results", f"{study}_test_predictions.npz"))
    seeds, true, predicted = saved["seeds"], saved["stress"], saved[f"K{best['k']}_key{best['key']}"]
    path_relative = np.linalg.norm(predicted - true, axis=-1).mean(1) / np.linalg.norm(true, axis=-1).mean(1)
    i = int(np.argmin(np.abs(path_relative - best["rel"])))
    name = f"$k={best['k']}$, {label_of(best)}, key {best['key']}"

    figure, axes = plt.subplots(2, 3, figsize=(PAGE_WIDTH, 3.6), sharex=True)
    increments = np.arange(1, true.shape[1] + 1)
    for c, axis in enumerate(axes.flat):
        axis.plot(increments, true[i, :, c], color="k", lw=1.4, label="RVE")
        axis.plot(increments, predicted[i, :, c], color="#D55E00", lw=1.0, ls="--", label=f"TC PRNN ({name})")
        axis.set_ylabel(f"{STRESS_LABELS[c]} [MPa]")
    for axis in axes[1]:
        axis.set_xlabel("increment")
    figure.tight_layout()
    legend = figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    figure.canvas.draw()
    top = legend.get_window_extent().transformed(figure.transFigure.inverted()).y1
    figure.suptitle(f"{RVE_TITLES[rve]}, test path seed {seeds[i]}: {100 * path_relative[i]:.1f}\\,\\% relative error "
                    f"on this path, {100 * best['rel']:.1f}\\,\\% on the {len(seeds)} test paths",
                    fontsize=8, y=top + 0.01, va="bottom")
    print(f"{rve}: best network {study} k={best['k']} key {best['key']}, test {100 * best['rel']:.2f} %, "
          f"path {seeds[i]} {100 * path_relative[i]:.2f} %")
    return save(figure, os.path.join(FIGURES_DIR, f"best_network_{rve}_test_seed_{seeds[i]}.png"))


# ------------------------------------------------------------------ loss curves
def figure_losses(rve, study):
    summaries = [json.load(open(f)) | {"file": f[:-5]} for f in sorted(glob.glob(rve_dir(rve, "networks", study, "K*_key*.json")))]
    ks = sorted({s["k"] for s in summaries})
    figure, axes = plt.subplots(1, len(ks), figsize=(PAGE_WIDTH, 2.2), sharey=True, squeeze=False)
    for axis, k in zip(axes[0], ks):
        for summary in (s for s in summaries if s["k"] == k):
            training, validation = load_loss_history(summary["file"])
            epochs = np.arange(len(training))
            colour = POINT_COLOURS.get(k, "k")
            axis.plot(epochs, training, color=colour, lw=0.6, alpha=0.5)
            evaluated = np.isfinite(validation)
            axis.plot(epochs[evaluated], validation[evaluated], color=colour, lw=0.9, ls="--")
        axis.set_yscale("log")
        axis.set_xlabel("epoch")
        axis.set_title(f"$k={k}$, {label_of(summaries[0])}")
    axes[0, 0].set_ylabel("loss (normalised MSE)")
    axes[0, -1].legend(handles=[plt.Line2D([], [], color="#444444", lw=0.6, label="training"),
                                plt.Line2D([], [], color="#444444", lw=0.9, ls="--", label="validation")])
    figure.tight_layout()
    return save(figure, os.path.join(FIGURES_DIR, f"loss_curves_{rve}_{study}.png"))


# ------------------------------------------------------------------ clustering
def ipf_colours(rotations, axis):
    """Inverse-pole-figure colour (cubic) of a sample axis, for rotations (n, 3, 3) crystal -> sample."""
    direction = np.einsum("nji,j->ni", rotations, np.eye(3)[axis])      # sample axis in crystal coordinates
    a, b, c = np.sort(np.abs(direction), axis=1).T                      # standard triangle: a <= b <= c
    rgb = np.stack([c - b, b - a, a * np.sqrt(3)], axis=1)              # [001] red, [101] green, [111] blue
    return np.clip(rgb / rgb.max(axis=1, keepdims=True), 0, 1) ** 0.6


def draw_ipf_key(axis, n=160):
    """Colour key: the standard triangle [001]-[101]-[111] in stereographic projection."""
    image = np.ones((n, n, 4))
    image[..., 3] = 0
    X, Y = np.meshgrid(np.linspace(0, 0.42, n), np.linspace(0, 0.38, n))
    r2 = X ** 2 + Y ** 2
    direction = np.stack([2 * X, 2 * Y, 1 - r2], axis=-1) / (1 + r2)[..., None]
    inside = (direction[..., 1] <= direction[..., 0] + 1e-9) & (direction[..., 0] <= direction[..., 2] + 1e-9)
    a, b, c = np.sort(np.abs(direction), axis=-1).transpose(2, 0, 1)
    rgb = np.stack([c - b, b - a, a * np.sqrt(3)], axis=-1)
    rgb = np.clip(rgb / rgb.max(axis=-1, keepdims=True), 0, 1) ** 0.6
    image[inside, :3], image[inside, 3] = rgb[inside], 1
    axis.imshow(image, origin="lower", extent=(0, 0.42, 0, 0.38))
    for label, (x, y), ha in [("001", (0, 0), "right"), ("101", (0.414, 0), "left"), ("111", (0.366, 0.366), "left")]:
        axis.text(x + (0.01 if ha == "left" else -0.01), y, f"[{label}]", ha=ha, va="center", fontsize=6)
    axis.set_xlim(-0.12, 0.55); axis.set_ylim(-0.04, 0.42); axis.set_aspect("equal"); axis.axis("off")


def section_image(rve, axis, position, n=320):
    """Grain index on an n x n grid of a section plane (nearest element centre), its extent and in-plane axes."""
    points, cells, grains = read_msh_mesh(mesh_path(rve))
    centres = points[cells[:, :4]].mean(axis=1)
    low, high = points.min(axis=0), points.max(axis=0)
    in_plane = [i for i in range(3) if i != axis]
    u = np.linspace(low[in_plane[0]], high[in_plane[0]], n)
    v = np.linspace(low[in_plane[1]], high[in_plane[1]], n)
    U, V = np.meshgrid(u, v)
    samples = np.zeros((n * n, 3))
    samples[:, in_plane[0]], samples[:, in_plane[1]] = U.ravel(), V.ravel()
    samples[:, axis] = low[axis] + position * (high[axis] - low[axis])
    _, nearest = cKDTree(centres).query(samples)
    return grains[nearest].reshape(n, n), (u[0], u[-1], v[0], v[-1]), in_plane


def clustered_ks(rve):
    """Numbers of points that are true clusterings (fewer points than grains), largest first."""
    stored = np.load(clusters_file(rve))
    n_grains = len(stored["grain_volume_fractions"])
    ks = (int(key[1:-len("_grain_labels")]) for key in stored if key.endswith("_grain_labels"))
    return sorted((k for k in ks if k < n_grains), reverse=True)


def figure_clusters(rve, ks=None, axis=2, position=0.5):
    stored = np.load(clusters_file(rve))
    ks = ks or clustered_ks(rve)
    quaternions = cp_model.read_tess_quaternions(orientation_path(rve))
    rotations = cp_model.rotation_matrices(quaternions)
    volume_fractions = stored["grain_volume_fractions"]
    grid, extent, _ = section_image(rve, axis, position)
    boundary = (np.diff(grid, axis=0, prepend=grid[:1]) != 0) | (np.diff(grid, axis=1, prepend=grid[:, :1]) != 0)
    colours = ipf_colours(rotations, axis)
    distances = misorientation_angles(rotations, rotations)
    n = len(quaternions)

    figure = plt.figure(figsize=(PAGE_WIDTH, 2.3))
    grid_spec = figure.add_gridspec(2, len(ks) + 2, height_ratios=[1, 0.5], hspace=0.25, wspace=0.12,
                                    width_ratios=[1] * (len(ks) + 1) + [0.9])
    panels = [(f"RVE: {n} grains", np.arange(n), np.arange(n), volume_fractions)]
    panels += [(f"$k={k}$ points", stored[f"k{k}_grain_labels"], stored[f"k{k}_medoid_grains"],
                stored[f"k{k}_volume_fractions"]) for k in ks]
    for column, (title, labels, medoids, weights) in enumerate(panels):
        representative = medoids[labels]                               # grain whose orientation each grain uses
        image = colours[representative][grid]
        image[boundary] = image[boundary] * 0.55 + 0.45
        axis_top = figure.add_subplot(grid_spec[0, column])
        axis_top.imshow(image, origin="lower", extent=extent, interpolation="nearest")
        axis_top.set_xticks([]); axis_top.set_yticks([])
        for spine in axis_top.spines.values():
            spine.set_visible(True); spine.set_linewidth(0.5)
        gap = np.sum(volume_fractions * distances[np.arange(n), representative])
        axis_top.set_title(title + ("\nown orientations" if column == 0 else f"\n$\\bar\\theta = {gap:.1f}^\\circ$"),
                           fontsize=7, pad=3)
        axis_bottom = figure.add_subplot(grid_spec[1, column])
        order = np.argsort(weights)[::-1]
        axis_bottom.bar(np.arange(len(weights)), weights[order], width=0.85 if len(weights) < 50 else 1.0,
                        color=colours[medoids[order]], edgecolor="#333333" if len(weights) < 50 else "none", linewidth=0.3)
        axis_bottom.set_xlim(-0.6, len(weights) - 0.4); axis_bottom.set_ylim(0, 1.05 * max(p[3].max() for p in panels))
        axis_bottom.set_xticks([]); axis_bottom.tick_params(labelsize=6)
        if column == 0:
            axis_bottom.set_ylabel("volume fraction", fontsize=7); axis_bottom.set_xlabel("grains", fontsize=7)
        else:
            axis_bottom.set_yticklabels([]); axis_bottom.set_xlabel(r"decoder weights $w_j$", fontsize=7)
    draw_ipf_key(figure.add_subplot(grid_spec[0, len(ks) + 1]))
    figure.axes[-1].set_title(f"colour: crystal\ndirection along ${'xyz'[axis]}$", fontsize=7, pad=3)
    note = figure.add_subplot(grid_spec[1, len(ks) + 1]); note.axis("off")
    note.text(0, 0.5, "grains grouped by\nk-medoids on\nmisorientation;\neach point uses its\ncluster's medoid;\n"
              r"$\bar\theta$: mean grain--medoid" "\nmisorientation", fontsize=6.3, va="center", ha="left", linespacing=1.25)
    return save(figure, os.path.join(FIGURES_DIR, f"clustering_{rve}.png"))


def stereographic(vectors):
    vectors = np.where(vectors[..., 2:3] < 0, -vectors, vectors)        # upper hemisphere
    return vectors[..., 0] / (1 + vectors[..., 2]), vectors[..., 1] / (1 + vectors[..., 2])


def figure_cluster_details(rve, ks=None):
    stored = np.load(clusters_file(rve))
    ks = ks or clustered_ks(rve)
    quaternions = cp_model.read_tess_quaternions(orientation_path(rve))
    rotations = cp_model.rotation_matrices(quaternions)
    n, volume_fractions = len(quaternions), stored["grain_volume_fractions"]
    distances = misorientation_angles(rotations, rotations)
    centring = np.eye(n) - 1 / n                                        # classical multidimensional scaling
    eigenvalues, eigenvectors = np.linalg.eigh(-0.5 * centring @ (distances ** 2) @ centring)
    orientation_map = eigenvectors[:, -2:][:, ::-1] * np.sqrt(np.maximum(eigenvalues[-2:][::-1], 0))
    grid, extent, in_plane = section_image(rve, 2, 0.5)

    figure, axes = plt.subplots(len(ks), 3, figsize=(PAGE_WIDTH, 2.4 * len(ks)), squeeze=False)
    for row, k in enumerate(ks):
        labels, medoids = stored[f"k{k}_grain_labels"], stored[f"k{k}_medoid_grains"]
        colours = plt.cm.tab10(np.arange(k)) if k <= 10 else plt.cm.tab20(np.arange(k)) if k <= 20 else \
            plt.cm.hsv(np.linspace(0, 1, k, endpoint=False))
        axes[row, 0].imshow(colours[labels[grid]], origin="lower", extent=extent, interpolation="nearest")
        axes[row, 0].set_xlabel(f"${'xyz'[in_plane[0]]}$"); axes[row, 0].set_ylabel(f"${'xyz'[in_plane[1]]}$")
        axes[row, 0].set_title(f"$k={k}$: section $z=0.5$, grains coloured by cluster")
        pole_axis = axes[row, 1]
        pole_axis.add_patch(plt.Circle((0, 0), 1, fill=False, color="gray"))
        for grain in range(n):
            x, y = stereographic(np.eye(3) @ rotations[grain].T)
            pole_axis.scatter(x, y, s=300 * volume_fractions[grain], color=colours[labels[grain]], alpha=0.55, linewidths=0)
        for cluster, grain in enumerate(medoids):
            x, y = stereographic(np.eye(3) @ rotations[grain].T)
            pole_axis.scatter(x, y, s=60, marker="*", color=colours[cluster], edgecolors="k", linewidths=0.6, zorder=5)
        pole_axis.set_aspect("equal"); pole_axis.set_xlim(-1.08, 1.08); pole_axis.set_ylim(-1.08, 1.08); pole_axis.axis("off")
        pole_axis.set_title(r"$\{100\}$ pole figure; stars: medoids")
        map_axis = axes[row, 2]
        map_axis.scatter(*orientation_map.T, s=600 * volume_fractions, c=colours[labels], alpha=0.6, linewidths=0)
        map_axis.scatter(*orientation_map[medoids].T, s=60, marker="*", c=colours, edgecolors="k", linewidths=0.6, zorder=5)
        map_axis.set_aspect("equal"); map_axis.set_xlabel(r"map coordinate 1 [$^\circ$]")
        map_axis.set_ylabel(r"map coordinate 2 [$^\circ$]")
        map_axis.set_title("orientation map (distance $\\approx$ misorientation)")
    figure.tight_layout()
    return save(figure, os.path.join(FIGURES_DIR, f"cluster_details_{rve}.png"))


FIGURES = ["summary", "best-curves", "losses", "clusters", "cluster-details"]


def main(figures):
    use_latex_style()
    os.makedirs(FIGURES_DIR, exist_ok=True)
    with_results = [rve for rve in RVES if read_test_errors(rve)]
    with_clusters = [rve for rve in RVES if os.path.exists(clusters_file(rve)) and clustered_ks(rve)]
    if "summary" in figures and with_results:
        figure_summary()
    for rve in with_results if "best-curves" in figures else []:
        figure_best_curve(rve)
    for rve in RVES if "losses" in figures else []:
        for folder in sorted(glob.glob(rve_dir(rve, "networks", "*"))):
            if glob.glob(os.path.join(folder, "K*_key*.json")):
                figure_losses(rve, os.path.basename(folder))
    for rve in with_clusters if "clusters" in figures else []:
        figure_clusters(rve)
    for rve in with_clusters if "cluster-details" in figures else []:
        figure_cluster_details(rve)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--figures", nargs="+", default=None, help=f"any of {FIGURES} (default: all)")
    chosen = parse_arguments(parser, settings_file=SETTINGS_FILE).figures or FIGURES
    unknown = set(chosen) - set(FIGURES)
    if unknown:
        parser.error(f"unknown figures {sorted(unknown)}; choose from {FIGURES}")
    main(chosen)
