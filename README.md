# TC PRNN with crystal-plasticity points

A thermodynamically consistent physically recurrent neural network (TC PRNN) whose material layer holds *k*
crystal-plasticity points. It is trained to reproduce the homogenised stress of a polycrystalline RVE of
304 steel (8 grains or 100 grains). The orientations of the points come from clustering the RVE's grains.
The decoder weights are either fixed at the clusters' volume fractions or trained.

## 1. Folder layout

```
README.md, environment.yml, run_all.sh
inputs/                       settings files (.pro) of every reported run, see section 3
  data/                       rve8_gp_standard.pro, rve100_gp_standard.pro, rve100_gp_standard_dt0.0002.pro
  training/<rve>/<study>/     one file per network, e.g. rve100_train40_val10_K32_key2.pro (65 files)
  clustering/, testing/, figures.pro, spreadsheet.pro
code/
  ── constitutive model and RVE (physics, unchanged) ────────────────────────────────────────────
  cp_model.py                 crystal-plasticity law (identical to models_304steel.py, see check below)
  models_304steel.py          original law, unmodified
  rve_crystal_plasticity.py   periodic RVE solver (PETSc + MUMPS); class Micromodel
  single_point_gp.py          drives the RVE along a deformation-gradient history
  auxFunctions.py             loading histories (GP sampling) and solver helpers
  input_slip_sys.txt          the 12 FCC slip systems
  rve/                        meshes and orientations: rve8_box_periodicity.msh, rve8.tess, rve100.msh, rve100.tess
  ── FE2 and full-field CPFEM drivers (unchanged) ──────────────────────────────────────────────
  fe2_cp.py, quadrature_cp.py, customnewtonproblem.py, macro_loading.py    FE2 with the CP RVE
  problem.py                  JAX-FEM CPFEM of the 100-grain RVE under mixed macroscopic control
  ── network, data and evaluation (refactored) ─────────────────────────────────────────────────
  settings.py                 folders, file names and the settings of the two RVEs
  pro_file.py                 reads the .pro settings files for every script
  upgrade_old_layout.py       moves paths of the earlier package layout into the data-set layout
  strain_paths.py             random strain paths, one RVE run per path, reading and writing path files
  generate_data.py            training / validation / test sets of an RVE (parallel RVE runs)
  clustering.py               k-medoids clustering of grain orientations -> <rve>/clusters.npz
  tc_network.py               the TC PRNN (encoder, crystal-plasticity points, decoder)
  trainer.py                  training loop (Adam, mini-batches, early stopping, resume)
  train_network.py            trains one network
  test_networks.py            test errors of trained networks
  figure_style.py             LaTeX figure style
  make_figures.py             all figures
  make_spreadsheet.py         spreadsheet of all test errors
  check_cp_model_vs_304steel.py, check_reference_path.py   consistency checks
rve8/clusters.npz, rve100/clusters.npz    point orientations and volume fractions used for the reported networks
```
Generated files go next to the clusters files:

```
<rve>/paths/<loading>/<data_name>/        one data set, e.g. rve100/paths/gp/standard/
    train/  validation/  test/            path_seed_XXX.txt
    data_settings.pro                     how these paths were made (written once, then checked)
<rve>/networks/<study>/K<k>_key<key>.npy / .json
<rve>/results/<study>_test_errors.csv / _test_predictions.npz
logs/   figures/   results/ (spreadsheet)
```

**Getting the data.** The code package holds no paths. Either generate them (section 3) or unzip
`TC_PRNN_CP_data_and_results.zip` into the same folder as the code package, so that its `rve8/` and `rve100/`
merge with the ones there. If you have paths from the earlier package (`rve8/paths/train/…`), run
`python upgrade_old_layout.py` once in `code/`: it moves them into `rve8/paths/gp/standard/…` and writes
their `data_settings.pro`. A script that finds too few paths says which of these to do.

To put them elsewhere, set `PRNN_PROJECT_DIR=/some/folder` and copy `inputs/` and the two `clusters.npz`
files there (`<folder>/rve8/clusters.npz`, …).

## 2. Installation

```bash
conda env create -f environment.yml && conda activate tc-prnn
sudo apt install texlive-latex-extra cm-super dvipng     # LaTeX for the figures (Debian/Ubuntu)
```

## 3. Running

### 3.1 Settings files
Every script reads its settings either from a `.pro` file or from the command line, with the same names.
A `.pro` file has one setting per line, and `#` starts a comment:

```
# rve100_train40_val10_K32_key2.pro
rve        = "rve100"
points     = 32
key        = 2
loading    = "gp"
data_name  = "standard"
n_train    = 40
n_val      = 10
decoder    = "fixed"
interval   = 20
patience   = 100
```

* **Inside the script.** Each script has, near its top, a line naming the settings file it runs when started
  without arguments, for example in `train_network.py`:
  ```python
  SETTINGS_FILE = "rve100_train40_val10_K32_key2.pro"
  ```
  Edit that line and run `python train_network.py`, or press Run in your editor; the folder you start it from
  does not matter. The other scripts have the same line: `generate_data.py`, `test_networks.py`,
  `clustering.py`, `make_figures.py` and `make_spreadsheet.py`. `SETTINGS_FILE = None` means command line only.
* **On the command line.** A file named there replaces `SETTINGS_FILE` for that run.
* **How to write the file's address** (in the script or on the command line):
  * an absolute path;
  * a path relative to the current folder, the project folder or `code/`, e.g. `inputs/data/rve8_gp_standard.pro`;
  * just its name, with or without `.pro`, found anywhere under `inputs/` (it must be unique there).
* **What the script prints.** At the start, it prints which settings file it is using.
* **Command line wins.** Options typed on the command line override the file, so one file can serve
  variations:
  ```bash
  cd code
  python generate_data.py rve100_gp_standard                    # a data set
  python generate_data.py rve100_gp_standard --parallel-runs 8  # same, 8 RVE runs at a time
  python train_network.py rve100_train40_val10_K32_key2         # one network
  python train_network.py rve100_train40_val10_K32_key2 --key 7 # the same with another initialization
  python test_networks.py test_rve100
  python make_figures.py figures
  ```
* **Omitted settings** take the script's default. An empty value (`n_val =`) also means the default.
* **Errors are caught early.** A misspelled or unknown name, a repeated name, a wrong type, a value outside the
  allowed choices or a missing required setting stops the script, naming the line.
* **One network per file.** A training file describes exactly one network.
* **Pure command line also works:** `python train_network.py --rve rve8 --points 8 --n-train 60 --n-val 40`.
* **Record of the settings file.** Each trained network's `.json` records the `.pro` file it came from.

### 3.2 The whole study
`bash run_all.sh` runs everything in order from `inputs/`: both data sets, the 65 training files, testing,
figures and spreadsheet. Every step skips what already exists, so you can interrupt it and start it again.
To try other settings, copy a `.pro` file, edit it and run it.

### 3.3 Data sets: loading type and path shape
A data set is defined by its RVE, loading type, name and path settings:

| setting | meaning | 8 grains | 100 grains |
|---|---|---|---|
| `loading` | kind of strain history; `gp` (Gaussian process) is the default and, for now, the only type | gp | gp |
| `data_name` | name of the data set (folder `<rve>/paths/<loading>/<data_name>`) | standard | standard |
| `n_train`, `n_validation`, `n_test` | number of paths of each set | 60, 40, 40 | 40, 20, 20 |
| `time_step` | [s] per increment | 0.002 | 0.002 |
| `gp_points` | Gaussian-process points per path | 60 | 13 |
| `correlation_length` | GP correlation length in GP points (larger: smoother) | 20 | 4 |
| `strain_variance` | variance of the GP of each strain component | 8e-4 | 8e-4 |
| `max_volumetric_strain` | largest \|volumetric log strain\| | 0.002 | 0.002 |
| `increments_per_gp_step` | increments between two GP points | 5 | 5 |
| `parallel_runs`, `max_runs` | RVE runs at a time; stop after N new paths | 2, all | 2, all |

* **Defaults.** Path settings left out take the RVE's standard values in this table.
* **Seeds.** They are fixed per set: train 101…, validation 301…, test 201… (at most 99 per set). Existing paths
  are skipped, so a larger `n_train` later only adds the missing paths.
* **Record.** The first run writes `data_settings.pro` into the data set folder.
* **Settings are locked.** Running the same `data_name` with different path settings stops with an error, so
  two kinds of paths never end up in one data set. Choose a new name, for example `data_name = "smooth"`.
* **Training on a data set.** A training file names its data set with `loading` and `data_name` (default
  `gp`/`standard`). Testing uses that data set's test paths, unless `test_loading` and `test_data_name`
  point to another one (`inputs/testing/test_rve100_dt0.0002.pro` is an example).
* **Study names.** A study trained on a data set other than `standard` gets the data name in its folder,
  e.g. `smooth_train40_val10`.

### 3.4 Other network settings

| change | setting |
|---|---|
| number of points | `points`; k must be in `<rve>/clusters.npz` (add it with `clustering.py`, setting `k = 4 8 16 32 64`) |
| training / validation size | `n_train`, `n_val` (the first N paths of each set, lowest seeds) |
| decoder | `decoder = "fixed"` (cluster volume fractions, default) or `"trainable"` |
| encoder | `encoder = "3x3"` (TC 3×3, default) or `"6x6"` |
| early stopping | `interval` (epochs between validation checks), `patience` (epochs without improvement) |
| optimiser | `lr`, `batch_size`, `epochs` (maximum) |
| job time limits | `pause_after = S`: stops after S seconds; running the same file again resumes exactly |
| output folder | `study` (default from the data, e.g. `train40_val10`, `train60_val40_trainable_decoder`) |

Approximate times on one CPU core: 8-grain path 4–5 min, 100-grain path 50 min; one network 6–70 min.

## 4. How the network works

### 4.1 Data (loading type `gp`)
A path is a random history of logarithmic strain. Each strain component gets one Gaussian process (RBF
kernel), and only the deviatoric part is kept. A small volumetric part is added. The path is interpolated
linearly in `increments_per_gp_step` increments between GP points. `F = exp(strain)` is symmetric, so the
stretch is `U = F`, and the RVE's volume-averaged Cauchy stress is the unrotated stress the network learns.
A new loading type is one function in `strain_paths.py` (see `LOADING_FUNCTIONS`).

Path file: one row per increment, `U_xx U_yy U_zz U_xy U_xz U_yz  sig_xx … sig_yz  dt` (MPa, tensor shear).

### 4.2 The TC architecture (`tc_network.py`)
```
input wrapper   Ē   = ½(UU − I)                                      Green–Lagrange strain
encoder         E_j = W_j Ē W_j,   W_j = L_j L_jᵀ                     trainable, 6 numbers per point
point j         F_j = chol(I + 2E_j)ᵀ → cp_model.material_point → P_j,   S_j = F_j⁻¹ P_j
                (fixed orientation; the point's internal variables are carried from step to step)
decoder         Ŝ   = Σ_j w_j W_j S_j W_j,   w_j > 0, Σ w_j = 1         transpose of the encoder
output wrapper  σ_U = U Ŝ U / det U
```
The decoder is the transpose of the encoder and the weights are positive and sum to one. Therefore
Ŝ : dĒ = Σ_j w_j S_j : dE_j (Hill–Mandel), and the network's free energy and dissipation are positive sums of
those of the points: the network is thermodynamically consistent. `W_j` starts close to the identity (the
Taylor model). `--encoder 6x6` replaces `W_j Ē W_j` by a general 6×6 matrix acting on Mandel vectors (36
parameters per point), with its transpose in the decoder.

### 4.3 Orientations of the points: clustering (`clustering.py`)
Grains are grouped by orientation with volume-weighted k-medoids on the misorientation angle (cubic
symmetry). Each point takes the orientation of its cluster's medoid, a real grain. Its fixed decoder weight is
the cluster's volume fraction. k equal to the number of grains gives one point per grain. A multiple of it
repeats every grain, each copy with its share of the volume (8 grains, k = 16).

### 4.4 Fixed or trainable decoder (`train_network.py`)
* `--decoder fixed`: `create_network(..., decoder_weights=volume_fractions)` sets the decoder to the cluster
  volume fractions. Then `freeze_decoder()` gives the optimiser a zero update for every parameter under
  "Decoder" (`optax.multi_transform` with `set_to_zero`), so they never change.
* `--decoder trainable`: the decoder starts near-uniform (1/k) and is trained with the encoder.

| | from | trained? |
|---|---|---|
| encoder `L_j` | random near identity (`--key`) | yes, 6 per point |
| decoder `w_j` | cluster volume fractions, or 1/k | only with `--decoder trainable` |
| orientations | clustering (medoid grain) | no |
| crystal-plasticity law and parameters | `cp_model` | no |

### 4.5 Training and testing
* **Loss:** mean squared stress error, each component divided by its largest |stress| in the training paths.
* **Batches:** batch 2, Adam with lr 1e-3.
* **Early stopping:** the validation loss is checked every `interval` epochs (every epoch during the first
  `interval` epochs). Training stops after `patience` epochs without improvement, at most `epochs`.
* **Kept parameters:** those with the lowest validation loss.
* **Test measures** (`test_networks.py`): the relative error mean |σ_pred − σ| / mean |σ| (the main metric), the
  mean and largest absolute error [MPa], the per-component errors, and the worst single path.

Reported studies (5 keys each; one `.pro` file per network in `inputs/training/<rve>/<study>/`):

| RVE | study | k | interval / patience |
|---|---|---|---|
| 8 grains | `train20_val20` | 4, 8, 16 | 10 / 40 |
| 8 grains | `train40_val20` | 16 | 10 / 40 |
| 8 grains | `train60_val40` | 8, 16 | 10 / 40 |
| 8 grains | `train60_val40_trainable_decoder` | 8 | 10 / 40 |
| 100 grains | `train20_val5` | 4, 8, 16 | 10 / 40 |
| 100 grains | `train40_val10` | 8, 16, 32 | 20 / 100 |

## 5. Figures (`make_figures.py`)
All text is set by LaTeX in Computer Modern (`figure_style.py`). The figures are:

* `test_errors_summary.png`
* `best_network_<rve>_test_seed_XXX.png`: the representative curve of the best network of each RVE
* `loss_curves_<rve>_<study>.png`
* `clustering_<rve>.png`: the true RVE against the clustered orientations
* `cluster_details_<rve>.png`: section, pole figure and orientation map per k

## 6. FE2 and full-field CPFEM
These files are as they were and use the same `cp_model` and `rve_crystal_plasticity`:

* **`fe2_cp.py`:** FE2 with the full crystal-plasticity RVE at every macro element; tangents come from
  automatic differentiation. Example: `python fe2_cp.py --steps 10 --strain 0.01`.
  * It needs `fenics-dolfinx`, `pyvista`, and **`macromodel_3d.py`**. That file (class `Macromodel3D`) was never
    among the files shared in this project, so it is not included; put your copy in `code/`.
* **`problem.py`:** JAX-FEM CPFEM of the 100-grain RVE with periodic boundary conditions and mixed
  macroscopic control. It uses `models_304steel.py` and `macro_loading.py`. Example:
  `python problem.py --preset uniaxial-stress`. It needs `jax-fem`.
* **Checks:** `python check_cp_model_vs_304steel.py` compares `cp_model` with `models_304steel` grain by grain.
  `python check_reference_path.py <reference.csv>` compares the 8-grain RVE with a reference path.

## 7. Reproducibility
The refactor and the settings files changed names, folders and how settings are given, not the
computations. They were checked against the earlier code and results:

* **Trained networks:** all 65 networks, re-tested from `test_rve8.pro` and `test_rve100.pro`, give
  bit-identical predictions and the same error tables on every test path.
* **Training:** a network trained from its `.pro` file and the same network trained with the earlier code
  have bit-identical parameters and losses, with a fixed and with a trainable decoder.
* **Strain paths:** today's generator reproduces the stretch of all 140 8-grain paths exactly, and of the 60
  100-grain paths made during this project. The 20 100-grain paths made before the project (train 101–110,
  validation 301–305, test 201–205) differ by at most 6e-13 in stretch: they come from an earlier software
  environment, and the earlier code gives the same small difference today.
* **RVE stresses:** they agree to about 1e-11 MPa. Two runs of the earlier code differ by the same amount,
  because the RVE solve is not bit-reproducible from run to run.
* **`clusters.npz`:** holds exactly the orientations and volume fractions used for the reported networks.
