#!/bin/bash
# The whole reported study from its settings files in inputs/:
# data -> training -> testing -> figures -> spreadsheet.
#
#     bash run_all.sh                    (PY=python by default)
#     PY=~/envs/tc-prnn/bin/python bash run_all.sh
#
# Every step skips what already exists (paths, finished networks), so the script can be stopped and run
# again at any point. To run other settings, copy a .pro file in inputs/, edit it and run it on its own:
#     cd code && python train_network.py my_network.pro
set -e
cd "$(dirname "$0")/code"
PY=${PY:-python}
PROJECT=${PRNN_PROJECT_DIR:-$(cd .. && pwd)}
INPUTS="$PROJECT/inputs"

# ------------------------------------------------------------------ 1. point orientations (clustering)
# rve8/clusters.npz and rve100/clusters.npz are shipped: they are the ones the reported networks used.
# Recomputing them gives the same clusters, with volume fractions equal up to round-off:
#   $PY clustering.py clustering_rve8.pro
#   $PY clustering.py clustering_rve100.pro

# ------------------------------------------------------------------ 2. data (RVE simulations)
# parallel RVE runs: set parallel_runs in the .pro file, or add --parallel-runs 8 here
$PY -u generate_data.py rve8_gp_standard.pro
$PY -u generate_data.py rve100_gp_standard.pro
# not used in the reported results: $PY -u generate_data.py rve100_gp_standard_dt0.0002.pro

# ------------------------------------------------------------------ 3. training: one .pro file per network
mkdir -p "$PROJECT/logs/training"
find "$INPUTS/training" -name "*.pro" | sort | while read -r settings; do
    name=$(basename "$settings" .pro)
    log="$PROJECT/logs/training/$name.log"
    if [ -f "$log" ] && grep -q "^RESULT" "$log"; then continue; fi     # already trained
    echo "training $name"
    $PY -u train_network.py "$settings" >> "$log" 2>&1
    tail -1 "$log"
done

# ------------------------------------------------------------------ 4. testing, figures, spreadsheet
$PY test_networks.py test_rve8.pro
$PY test_networks.py test_rve100.pro
$PY make_figures.py figures.pro
$PY make_spreadsheet.py spreadsheet.pro
echo "done"
