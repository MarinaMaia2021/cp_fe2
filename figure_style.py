"""
One figure style for the whole project: text set by LaTeX in Computer Modern, sized for a page width of
7.2 in (183 mm), saved at 400 dpi.

Needs a LaTeX installation with the type1cm, cm-super, amsmath and bm packages and dvipng
(Debian/Ubuntu: apt install texlive-latex-extra cm-super dvipng). Inside LaTeX text, write % as \\%.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STRESS_LABELS = [r"$\sigma_{xx}$", r"$\sigma_{yy}$", r"$\sigma_{zz}$", r"$\sigma_{xy}$", r"$\sigma_{xz}$", r"$\sigma_{yz}$"]
POINT_COLOURS = {4: "#E69F00", 8: "#0072B2", 16: "#009E73", 32: "#CC79A7"}
STUDY_COLOURS = ["#0072B2", "#D55E00", "#009E73", "#7F7F7F", "#CC79A7", "#E69F00"]
STUDY_MARKERS = ["o", "^", "s", "D", "v", "P"]
PAGE_WIDTH = 7.2                                     # inches


def use_latex_style():
    matplotlib.rcParams.update({
        "text.usetex": True,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{bm}",
        "font.family": "serif", "font.serif": ["Computer Modern Roman"],
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 400, "savefig.bbox": "tight",
    })


def save(figure, file_name):
    """Saves and closes a figure; returns the file name."""
    figure.savefig(file_name)
    plt.close(figure)
    print(f"saved {file_name}")
    return file_name


def study_label(n_train, n_val, decoder):
    """Legend text of a study, e.g. '40 train / 10 val. paths, trainable decoder'."""
    return f"{n_train} train / {n_val} val. paths" + (", trainable decoder" if decoder == "trainable" else "")
