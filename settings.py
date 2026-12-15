"""
Folders, file names and RVE settings shared by every script of the project.

Project layout (PROJECT_DIR is the folder that holds code/):
    code/                                 all Python code; code/rve/ holds the meshes and orientation files
    inputs/                               .pro settings files (see pro_file.py)
    <rve>/clusters.npz                    orientations and volume fractions of the network's points (clustering.py)
    <rve>/paths/<loading>/<data_name>/    one data set (generate_data.py), e.g. rve100/paths/gp/standard/:
        train/  validation/  test/            path_seed_XXX.txt, one file per path
        data_settings.pro                     how the paths were made (written once, checked afterwards)
    <rve>/networks/<study>/               trained networks, K<k>_key<key>.npy and .json (train_network.py)
    <rve>/results/                        test errors and predictions (test_networks.py)
    logs/                                 logs of data generation and training
    figures/                              figures (make_figures.py)
    results/                              spreadsheet (make_spreadsheet.py)
Set the environment variable PRNN_PROJECT_DIR to keep data and results somewhere else.
"""
import glob
import os
from dataclasses import dataclass

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.environ.get("PRNN_PROJECT_DIR", os.path.dirname(CODE_DIR))
GEOMETRY_DIR = os.path.join(CODE_DIR, "rve")
SLIP_SYSTEMS_FILE = os.path.join(CODE_DIR, "input_slip_sys.txt")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")
LOGS_DIR = os.path.join(PROJECT_DIR, "logs")

# Order of the 6 components of every stretch and stress vector: tensor (not engineering) shear.
COMPONENTS = ["xx", "yy", "zz", "xy", "xz", "yz"]
COMPONENT_INDICES = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]

# The three sets of a data set; set paths use seeds FIRST_SEED[set] + 0, 1, 2, ... (at most 99 per set)
DATA_SETS = ["train", "validation", "test"]
FIRST_SEED = {"train": 101, "validation": 301, "test": 201}

# Loading types: the kind of random strain history of a path (strain_paths.py). "gp" is the default.
LOADING_TYPES = ["gp"]
DEFAULT_LOADING = "gp"
DEFAULT_DATA_NAME = "standard"
DATA_SETTINGS_FILE = "data_settings.pro"


@dataclass(frozen=True)
class PathShape:
    """Settings of a Gaussian-process ("gp") strain path."""
    time_step: float = 0.002              # [s] per increment
    gp_points: int = 60                   # Gaussian-process points per path
    correlation_length: float = 20        # correlation length of the GP, in GP points (smoothness)
    strain_variance: float = 8e-4         # variance of the GP of every strain component
    max_volumetric_strain: float = 0.002  # largest |volumetric log strain| along the path
    increments_per_gp_step: int = 5       # increments between two GP points


@dataclass(frozen=True)
class RVESettings:
    mesh_file: str                 # Gmsh mesh with a $Periodicity section, in code/rve
    orientation_file: str          # Neper .tess file with the grain orientations, in code/rve
    default_path_shape: PathShape  # path settings of the "standard" data set of this RVE
    description: str


RVES = {
    "rve8": RVESettings("rve8_box_periodicity.msh", "rve8.tess", PathShape(gp_points=60, correlation_length=20),
                        description="8 grains, 2,132 tetrahedra"),
    "rve100": RVESettings("rve100.msh", "rve100.tess", PathShape(gp_points=13, correlation_length=4),
                          description="100 grains, 53,613 tetrahedra"),
}
RVE_TITLES = {"rve8": "8-grain RVE", "rve100": "100-grain RVE"}


def mesh_path(rve):
    return os.path.join(GEOMETRY_DIR, RVES[rve].mesh_file)


def orientation_path(rve):
    return os.path.join(GEOMETRY_DIR, RVES[rve].orientation_file)


def rve_dir(rve, *parts):
    """<PROJECT_DIR>/<rve>/<parts...>"""
    return os.path.join(PROJECT_DIR, rve, *parts)


def clusters_file(rve):
    return rve_dir(rve, "clusters.npz")


def data_dir(rve, loading=DEFAULT_LOADING, data_name=DEFAULT_DATA_NAME, *parts):
    """<rve>/paths/<loading>/<data_name>/<parts...>"""
    return rve_dir(rve, "paths", loading, data_name, *parts)


def path_file(rve, set_name, seed, loading=DEFAULT_LOADING, data_name=DEFAULT_DATA_NAME):
    """File of one strain path, e.g. rve8/paths/gp/standard/test/path_seed_201.txt."""
    return data_dir(rve, loading, data_name, set_name, f"path_seed_{seed:03d}.txt")


def path_files(rve, set_name, count=None, loading=DEFAULT_LOADING, data_name=DEFAULT_DATA_NAME):
    """The first `count` existing path files of a set (lowest seeds first); all of them if count is None."""
    folder = data_dir(rve, loading, data_name, set_name)
    files = sorted(glob.glob(os.path.join(folder, "path_seed_*.txt")))
    if count is not None:
        if len(files) < count:
            raise FileNotFoundError(missing_paths_message(rve, set_name, count, len(files), folder, loading, data_name))
        files = files[:count]
    return files


def missing_paths_message(rve, set_name, count, found, folder, loading, data_name):
    """Explains why paths are missing and how to get them."""
    message = f"{count} {set_name} paths asked for, {found} found in {folder}."
    older = glob.glob(rve_dir(rve, "paths", set_name, "path_seed_*.txt"))
    if older:
        return (message + f"\n{len(older)} paths were found in the older layout {rve_dir(rve, 'paths', set_name)}. "
                f"Move them into the data-set layout with:\n    python upgrade_old_layout.py\n"
                f"or unzip the latest TC_PRNN_CP_data_and_results.zip into {PROJECT_DIR}.")
    return (message + f"\nGenerate them with a data .pro file that has n_{set_name} = {count} or more, e.g.\n"
            f"    python generate_data.py {rve}_{loading}_{data_name}.pro\n"
            f"or unzip TC_PRNN_CP_data_and_results.zip into {PROJECT_DIR}, so that it fills {rve_dir(rve, 'paths')}.")


def seed_of(path_file_name):
    """Seed of a path file name such as path_seed_201.txt."""
    return int(os.path.basename(path_file_name).split("_")[2].split(".")[0])


def study_name(n_train, n_val, decoder, data_name=DEFAULT_DATA_NAME):
    """Folder name of a study, e.g. train40_val10, train60_val40_trainable_decoder, long_paths_train40_val10."""
    name = f"train{n_train}_val{n_val}" + ("_trainable_decoder" if decoder == "trainable" else "")
    return name if data_name == DEFAULT_DATA_NAME else f"{data_name}_{name}"


def networks_dir(rve, study):
    return rve_dir(rve, "networks", study)


def network_name(k, key):
    """File stem of one trained network: K<k>_key<key> (.npy parameters, .json summary)."""
    return f"K{k}_key{key}"
