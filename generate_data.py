#!/usr/bin/env python3
"""
Generates one data set of an RVE: training, validation and test paths (see strain_paths.py).

From a settings file (by path or just its name, see pro_file.py), or from the command line:
    python generate_data.py rve100_gp_standard.pro
    python generate_data.py rve100_gp_standard.pro --parallel-runs 8
    python generate_data.py --rve rve8 --n-train 60 --n-validation 40 --n-test 40

Settings (names in a .pro file; on the command line with "--" and "-" for "_")
  rve                     rve8 or rve100
  loading                 kind of strain history: gp (default)
  data_name               name of the data set (default standard)
  n_train, n_validation, n_test   number of paths of each set
  time_step               [s] per increment
  gp_points               Gaussian-process points per path
  correlation_length      GP correlation length, in GP points (larger: smoother paths)
  strain_variance         variance of the GP of every strain component
  max_volumetric_strain   largest |volumetric log strain|
  increments_per_gp_step  increments between two GP points
  parallel_runs           RVE runs at the same time (one per CPU core)
  max_runs                run only the next N missing paths, then stop
Path settings left out take the RVE's standard values (settings.RVES): 8 grains 60 GP points, correlation
length 20; 100 grains 13 and 4; both time step 0.002 s, variance 8e-4, volumetric strain 0.002, 5 increments.

Output: <rve>/paths/<loading>/<data_name>/{train,validation,test}/path_seed_XXX.txt with seeds train 101...,
validation 301..., test 201..., and data_settings.pro, the record of the path settings. Existing paths are
skipped: the command can be stopped and run again, and more paths can be added later. A data set's path
settings never change: running it again with other settings stops with an error (use another data_name).
Log: logs/data_<rve>_<loading>_<data_name>.log. Times on one core: about 4-5 min per 8-grain path of 295
increments, 50 min per 100-grain path of 60 increments.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from pro_file import parse_arguments
from settings import (CODE_DIR, DATA_SETTINGS_FILE, DEFAULT_DATA_NAME, DEFAULT_LOADING, FIRST_SEED, LOADING_TYPES,
                      LOGS_DIR, RVES, data_dir)
from strain_paths import SHAPE_TYPES, data_record, read_data_record, write_data_record


# ------------------------------------------------------------------ settings file
# The .pro file this script runs when it is started without arguments. Write a path or just the file
# name (found under inputs/). A .pro file named on the command line replaces it; None: command line only.
SETTINGS_FILE = "rve100_gp_standard.pro"


def prepare_data_folder(rve, loading, data_name, shape):
    """Creates the data set folder and its record, or checks that the record matches."""
    folder = data_dir(rve, loading, data_name)
    wanted = data_record(rve, loading, data_name, shape)
    if os.path.exists(os.path.join(folder, DATA_SETTINGS_FILE)):
        old_rve, old_loading, old_name, old_shape = read_data_record(folder)
        stored = data_record(old_rve, old_loading, old_name, old_shape)
        different = {name: (stored[name], wanted[name]) for name in wanted if stored[name] != wanted[name]}
        if different:
            raise SystemExit(f"data set {folder} was made with other settings:\n" + "\n".join(
                f"  {name}: {old} in the data set, {new} asked for" for name, (old, new) in different.items())
                + "\nChoose another data_name for paths with these settings.")
    else:
        os.makedirs(folder, exist_ok=True)
        write_data_record(folder, wanted)
    return folder


def missing_paths(folder, counts):
    """[(set, seed)] of every requested path that does not exist yet."""
    missing = []
    for set_name, count in counts.items():
        if count > 99:
            raise SystemExit(f"at most 99 paths per set ({set_name}: {count})")
        for seed in range(FIRST_SEED[set_name], FIRST_SEED[set_name] + count):
            if not os.path.exists(os.path.join(folder, set_name, f"path_seed_{seed:03d}.txt")):
                missing.append((set_name, seed))
    return missing


def run_one_path(folder, set_name, seed, log_file):
    """One RVE run in its own process (strain_paths.py); returns True if it succeeded."""
    command = [sys.executable, "-u", os.path.join(CODE_DIR, "strain_paths.py"), "--data-folder", folder,
               "--set", set_name, "--seed", str(seed)]
    environment = dict(os.environ, PYTHONPATH=CODE_DIR + os.pathsep + os.environ.get("PYTHONPATH", ""), XLA_FLAGS="")
    result = subprocess.run(command, env=environment, capture_output=True, text=True, cwd=CODE_DIR)
    with open(log_file, "a") as log:
        log.write(result.stdout + result.stderr)
    output = os.path.join(folder, set_name, f"path_seed_{seed:03d}.txt")
    ok = result.returncode == 0 and os.path.exists(output)
    print(result.stdout.strip().splitlines()[-1] if ok else f"FAILED: {set_name} seed {seed} (see {log_file})", flush=True)
    return ok


def generate(args):
    shape = replace(RVES[args.rve].default_path_shape,
                    **{name: getattr(args, name) for name in SHAPE_TYPES if getattr(args, name) is not None})
    folder = prepare_data_folder(args.rve, args.loading, args.data_name, shape)
    todo = missing_paths(folder, {"train": args.n_train, "validation": args.n_validation, "test": args.n_test})
    todo = todo[:args.max_runs]
    os.makedirs(LOGS_DIR, exist_ok=True)
    log_file = os.path.join(LOGS_DIR, f"data_{args.rve}_{args.loading}_{args.data_name}.log")
    print(f"{args.rve} ({RVES[args.rve].description}), data set {args.loading}/{args.data_name}: {len(todo)} paths "
          f"to run, {args.parallel_runs} at a time; log in {log_file}", flush=True)
    with ThreadPoolExecutor(max_workers=max(1, min(args.parallel_runs, len(todo)))) as pool:
        results = list(pool.map(lambda task: run_one_path(folder, task[0], task[1], log_file), todo))
    print(f"done: {sum(results)} of {len(todo)} paths succeeded")
    return all(results)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rve", choices=list(RVES), required=True)
    parser.add_argument("--loading", choices=LOADING_TYPES, default=DEFAULT_LOADING)
    parser.add_argument("--data-name", default=DEFAULT_DATA_NAME)
    parser.add_argument("--n-train", type=int, default=0)
    parser.add_argument("--n-validation", type=int, default=0)
    parser.add_argument("--n-test", type=int, default=0)
    parser.add_argument("--time-step", type=float, default=None, help="[s] per increment")
    parser.add_argument("--gp-points", type=int, default=None)
    parser.add_argument("--correlation-length", type=float, default=None, help="in GP points")
    parser.add_argument("--strain-variance", type=float, default=None)
    parser.add_argument("--max-volumetric-strain", type=float, default=None)
    parser.add_argument("--increments-per-gp-step", type=int, default=None)
    parser.add_argument("--parallel-runs", type=int, default=2)
    parser.add_argument("--max-runs", type=int, default=None)
    return parser


if __name__ == "__main__":
    sys.exit(0 if generate(parse_arguments(argument_parser(), settings_file=SETTINGS_FILE)) else 1)
