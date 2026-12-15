#!/usr/bin/env python3
"""
Test errors of every trained network of a study, on all test paths of its data set.

From a settings file (by path or just its name, see pro_file.py), or from the command line:
    python test_networks.py test_rve100.pro
    python test_networks.py --rve rve100 --study train40_val10
    python test_networks.py --rve rve8                       # every study of the RVE
Settings: rve; study (one or more folder names in <rve>/networks; default all); test_loading and
test_data_name to test on another data set than the one the networks were trained on (default: their own).

Error measures, over all test paths, increments and components (|.| = norm over the 6 components):
    rel             mean |sigma_pred - sigma| / mean |sigma|          relative error, the main metric
    mean            mean |error| of a component [MPa]
    max             largest |error| of a component [MPa]
    mean_<ij>       mean |error| of component ij [MPa]
    worst_path_rel  relative error of the worst single path
Writes <rve>/results/<study>_test_errors.csv (one row per network, with its training settings) and
<rve>/results/<study>_test_predictions.npz; tested on another data set, the names get _on_<loading>_<data_name> (test seeds, stretch, RVE stress and every network's prediction,
under the key K<k>_key<key>).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np
import jax
import jax.numpy as jnp

from pro_file import parse_arguments
from settings import (COMPONENTS, DEFAULT_DATA_NAME, DEFAULT_LOADING, LOADING_TYPES, RVES, data_dir, path_files,
                      rve_dir, seed_of)
from strain_paths import read_paths
from train_network import build_network
from trainer import load_network_file

# ------------------------------------------------------------------ settings file
# The .pro file this script runs when it is started without arguments. Write a path or just the file
# name (found under inputs/). A .pro file named on the command line replaces it; None: command line only.
SETTINGS_FILE = "test_rve100.pro"


SUMMARY_FIELDS = ["k", "key", "study", "loading", "data_name", "n_train", "n_val", "decoder", "encoder", "interval", "patience",
                  "epochs", "seconds", "stopped", "best_val"]


def stress_errors(predicted, true):
    """Error measures (see the module docstring) and the relative error of every path."""
    distance = np.linalg.norm(predicted - true, axis=-1)
    absolute = np.abs(predicted - true)
    path_relative = distance.mean(axis=1) / np.linalg.norm(true, axis=-1).mean(axis=1)
    return dict(rel=float(distance.mean() / np.linalg.norm(true, axis=-1).mean()), mean=float(absolute.mean()),
                max=float(absolute.max()), **{f"mean_{c}": float(absolute[..., i].mean()) for i, c in enumerate(COMPONENTS)},
                worst_path_rel=float(path_relative.max())), path_relative


def predict(rve, summary, file_stem, stretch, time_steps):
    """Prediction of a saved network on the given paths, and whether every point converged."""
    network, _, points, _ = build_network(rve, summary["k"], summary["key"], summary.get("decoder", "fixed"),
                                          summary.get("encoder", "3x3"))
    parameters, _ = load_network_file(file_stem)
    output = jax.jit(lambda p, u, t: network.apply(p, u, t, points))(parameters, jnp.asarray(stretch), jnp.asarray(time_steps))
    return np.array(output[0]), bool(output[2])


def test_study(rve, study, test_loading=None, test_data_name=None, network_folder=None):
    """Evaluates every network of <rve>/networks/<study> (or of network_folder) on the test set of its data set."""
    folder = network_folder or rve_dir(rve, "networks", study)
    summaries = [(json.load(open(f)), f[:-5]) for f in sorted(glob.glob(os.path.join(folder, "K*_key*.json")))]
    if not summaries:
        raise FileNotFoundError(f"no trained networks in {folder}")
    trained_on = {(s.get("loading", DEFAULT_LOADING), s.get("data_name", DEFAULT_DATA_NAME)) for s, _ in summaries}
    if len(trained_on) > 1:
        raise ValueError(f"the networks of {folder} were trained on different data sets: {sorted(trained_on)}")
    own_loading, own_data_name = trained_on.pop()
    loading, data_name = test_loading or own_loading, test_data_name or own_data_name
    files = path_files(rve, "test", loading=loading, data_name=data_name)
    if not files:
        raise FileNotFoundError(f"no test paths in {data_dir(rve, loading, data_name, 'test')}")
    stretch, stress, time_steps = read_paths(files)
    time_step = float(time_steps[0, 0])
    print(f"{rve} {study}: {len(files)} test paths of {loading}/{data_name}, {stretch.shape[1]} increments of "
          f"{time_step:g} s", flush=True)

    rows, predictions = [], {}
    for summary, stem in summaries:
        predicted, converged = predict(rve, summary, stem, stretch, time_steps)
        errors, _ = stress_errors(predicted, stress)
        rows.append(dict(rve=rve, **{f: summary.get(f, "") for f in SUMMARY_FIELDS}, test_loading=loading,
                         test_data_name=data_name, dt=time_step, converged=converged, **errors))
        predictions[f"K{summary['k']}_key{summary['key']}"] = predicted
        print(f"k={summary['k']:<3d} key {summary['key']}: relative {100 * errors['rel']:.2f} %, mean "
              f"{errors['mean']:.2f} MPa, max {errors['max']:.1f} MPa", flush=True)


    own = (loading, data_name) == (own_loading, own_data_name)
    name = study if own else f"{study}_on_{loading}_{data_name}"
    os.makedirs(rve_dir(rve, "results"), exist_ok=True)
    out_csv = rve_dir(rve, "results", f"{name}_test_errors.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez(rve_dir(rve, "results", f"{name}_test_predictions.npz"), seeds=np.array([seed_of(f) for f in files]),
             stretch=stretch, stress=stress, **predictions)
    print(f"saved {out_csv}")
    return rows


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rve", choices=list(RVES), required=True)
    parser.add_argument("--study", nargs="+", default=None, help="studies (default: every folder in <rve>/networks)")
    parser.add_argument("--test-loading", choices=LOADING_TYPES, default=None)
    parser.add_argument("--test-data-name", default=None)
    return parser


if __name__ == "__main__":
    args = parse_arguments(argument_parser(), settings_file=SETTINGS_FILE)
    studies = args.study or sorted(os.path.basename(d) for d in glob.glob(rve_dir(args.rve, "networks", "*")))
    for study in studies:
        test_study(args.rve, study, args.test_loading, args.test_data_name)
