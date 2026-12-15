#!/usr/bin/env python3
"""
Generates training, validation and test paths through the 8-grain RVE.

Edit main() below: for each set, how many paths and with which dt(s). The random seeds are
assigned automatically, so the three sets never share a strain path:
    train       seeds 101, 102, ...      validation  seeds 301, 302, ...
    test        seeds 201, 202, ...      (at most 99 paths per set)
A set given several dts repeats the SAME strain paths at every dt (to see the rate effect);
the dt is then added to the file name: path_seed_201_dt0.02.txt.
Files that already exist are skipped, so earlier paths are reused.

    python gen_paths.py
"""
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


HERE = os.path.dirname(os.path.abspath(__file__))     # generate_paths_cp_prnn.py and the core code live here
FIRST_SEED = {"train": 101, "validation": 301, "test": 201}


def tasks_for(sets):
    """One RVE run per (set, seed, dt)."""
    tasks = []
    for name, (n_paths, dts) in sets.items():
        if n_paths == 0:
            continue
        if n_paths > 99:
            raise ValueError(f"at most 99 paths per set ({name}: {n_paths})")
        dts = [dts] if isinstance(dts, (int, float)) else list(dts)
        seeds = range(FIRST_SEED[name], FIRST_SEED[name] + n_paths)
        print(f"{name}: {n_paths} paths (seeds {seeds[0]}-{seeds[-1]}), dt: {dts}")
        for seed in seeds:
            for dt in dts:
                args = ["--set", name, "--seeds", str(seed), "--dt", str(dt)]
                tasks.append(args + (["--dt-in-name"] if len(dts) > 1 else []))
    return tasks


def run(args, folder, log, msh, tess):
    """One RVE run in its own process (the RVE solver is not shared between runs)."""
    cmd = [sys.executable, "-u", os.path.join(HERE, "generate_paths_cp_prnn.py"), *args, "--folder", folder,
           "--msh", msh, "--tess", tess]
    env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get("PYTHONPATH", ""), XLA_FLAGS="")
    result = subprocess.run(cmd, env=env, capture_output=True, text=True)
    with open(log, "a") as f:
        f.write(result.stdout + result.stderr)
    lines = [l for l in result.stdout.splitlines() if "path_seed" in l]
    message = lines[-1] if lines else f"FAILED: {' '.join(args)} (see {log})"
    print(message, flush=True)
    return result.returncode == 0


def generate(sets, jobs=2, folder="paths", msh="rve/rve8_box_periodicity.msh", tess="rve/rve8.tess",
             log="gen_paths.log"):
    """
    sets: {"train": (n_paths, dt or [dts]), "validation": (...), "test": (...)}
    jobs: RVE runs in parallel (one per CPU core you want to use).
    folder, msh, tess, log: relative to this file's folder, or absolute.
    """
    here = lambda p: p if os.path.isabs(p) else os.path.join(HERE, p)
    folder, msh, tess, log = here(folder), here(msh), here(tess), here(log)
    for f in (msh, tess):
        if not os.path.exists(f):
            raise FileNotFoundError(f)
    tasks = tasks_for(sets)
    print(f"{len(tasks)} RVE runs on {jobs} parallel jobs, full output in {log}", flush=True)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        ok = list(pool.map(lambda args: run(args, folder, log, msh, tess), tasks))
    for f in glob.glob(os.path.join(folder, "*", "rve_*_[FRU].txt")):   # per-run RVE output, not needed
        os.remove(f)
    print(f"done: {sum(ok)} of {len(tasks)} runs succeeded")


def main():
    sets = {
     #   "train":      (18, 0.002),            # (number of paths, dt [s])
        "validation": (18, 0.002),
     #   "test":       (18, [0.0002, 0.02]),    # same 5 strain paths at each dt
    }
    generate(sets, jobs=1, folder="paths", msh="cp_rve_box_8grain_coarse/rve8_box_periodicity.msh", tess="cp_rve_box_8grain_coarse/rve8.tess")


if __name__ == "__main__":
    main()