#!/usr/bin/env python3
"""
Spreadsheet of all test errors (default <PROJECT_DIR>/results/TC_PRNN_test_errors.xlsx)

    python make_spreadsheet.py
    python make_spreadsheet.py --output my_results.xlsx      (or a settings file with output = ...)

Sheets
  README              data sets, error measures, what is common between runs and what is not
  Model setup         per configuration: what a point is, what comes from clustering, what is fixed and
                      what is trained, parameter counts, training settings
  Summary <RVE>       one row per configuration (study and k): mean, range and best key over the 5 keys;
                      every cell is an Excel formula over the run sheet
  Runs <RVE>          one row per trained network
Within an RVE every network is tested on the same test paths. Validation sets differ between studies, so
recorded validation losses compare only within a study. Needs openpyxl.
"""
import glob
import os

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from figure_style import study_label
from pro_file import parse_arguments
from settings import COMPONENTS, FIRST_SEED, PROJECT_DIR, RVES, path_files, rve_dir, seed_of

# ------------------------------------------------------------------ settings file
# The .pro file this script runs when it is started without arguments. Write a path or just the file
# name (found under inputs/). A .pro file named on the command line replaces it; None: command line only.
SETTINGS_FILE = "spreadsheet.pro"


DEFAULT_OUTPUT = os.path.join(PROJECT_DIR, "results", "TC_PRNN_test_errors.xlsx")
FONT = "Arial"
HEADER_FILL = PatternFill("solid", start_color="DDE4EE")
VALIDATION_FILL = PatternFill("solid", start_color="EAF3E6")
TEST_FILL = PatternFill("solid", start_color="FBEEDD")
SHEET_NAME = {"rve8": "8 grains", "rve100": "100 grains"}


def load_runs(rve):
    frames = [pd.read_csv(f) for f in glob.glob(rve_dir(rve, "results", "*_test_errors.csv"))
              if "_on_" not in os.path.basename(f)]                  # not the tests on another data set
    if not frames:
        return None
    runs = pd.concat(frames, ignore_index=True)
    runs["minutes"] = runs.seconds / 60
    runs["configuration"] = [f"k={r.k}, " + study_label(r.n_train, r.n_val, r.decoder) for r in runs.itertuples()]
    return runs.sort_values(["n_train", "decoder", "k", "key"]).reset_index(drop=True)


def test_set_text(runs):
    """Which test paths the networks of an RVE were tested on."""
    parts = []
    for (loading, data_name), group in runs.groupby(["test_loading", "test_data_name"]):
        seeds = [seed_of(f) for f in path_files(group.rve.iloc[0], "test", loading=loading, data_name=data_name)]
        parts.append(f"{len(group)} networks tested on the same {len(seeds)} test paths of data set {loading}/{data_name} "
                     f"(seeds {min(seeds)}-{max(seeds)}, time step {group.dt.iloc[0]:g} s)")
    return "; ".join(parts)


def style_header(sheet, row, n_columns):
    for column in range(1, n_columns + 1):
        cell = sheet.cell(row=row, column=column)
        cell.font = Font(name=FONT, bold=True)
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        cell.border = Border(bottom=Side(style="thin", color="999999"))


VALIDATION_NOTE = ("Loss recorded during training (normalised MSE) on the study's own validation set, normalised by the "
                   "stress range of its own training paths: comparable only between runs of the same study.")
RUN_COLUMNS = [  # header, column, number format, fill, comment
    ("Configuration", "configuration", None, None, None),
    ("Study", "study", None, None, "Folder in <rve>/networks."),
    ("Training paths", "n_train", "0", None, None),
    ("Points k", "k", "0", None, None),
    ("Decoder", "decoder", None, None, "fixed = cluster volume fractions, not trained; trainable = trained from 1/k."),
    ("Key (initialization)", "key", "0", None, "Random key of the encoder initialization and of the batch order."),
    ("Validation paths", "n_val", "0", VALIDATION_FILL, "Validation paths used for early stopping."),
    ("Validation every [epochs]", "interval", "0", VALIDATION_FILL, None),
    ("Patience [epochs]", "patience", "0", VALIDATION_FILL, None),
    ("Best validation loss (recorded)", "best_val", "0.000E+00", VALIDATION_FILL, VALIDATION_NOTE),
    ("Epochs", "epochs", "0", None, None),
    ("Training time [min]", "minutes", "0.0", None, None),
    ("Stopped by", "stopped", None, None, None),
    ("Test relative error", "rel", "0.00%", TEST_FILL, "Main metric (README)."),
    ("Test mean |error| [MPa]", "mean", "0.00", TEST_FILL, None),
    ("Test max |error| [MPa]", "max", "0.0", TEST_FILL, None),
    ("Test worst-path relative error", "worst_path_rel", "0.00%", TEST_FILL, None),
] + [(f"Test mean |error| {c} [MPa]", f"mean_{c}", "0.00", TEST_FILL, None) for c in COMPONENTS]


def runs_sheet(workbook, rve, runs):
    sheet = workbook.create_sheet(f"Runs {SHEET_NAME[rve]}")
    headers = [c[0] for c in RUN_COLUMNS] + ["Best key of configuration (lowest validation loss)"]
    sheet.append(headers)
    style_header(sheet, 1, len(headers))
    for i, (_, _, _, fill, comment) in enumerate(RUN_COLUMNS, start=1):
        if fill is not None:
            sheet.cell(row=1, column=i).fill = fill
        if comment:
            sheet.cell(row=1, column=i).comment = Comment(comment, "make_spreadsheet.py")
    n = len(runs)
    letter = {c[1]: get_column_letter(i) for i, c in enumerate(RUN_COLUMNS, start=1)}
    config, loss = letter["configuration"], letter["best_val"]
    for r, run in enumerate(runs.itertuples(index=False), start=2):
        for i, (_, column, number_format, _, _) in enumerate(RUN_COLUMNS, start=1):
            value = getattr(run, column)
            cell = sheet.cell(row=r, column=i, value=value.item() if hasattr(value, "item") else value)
            if number_format:
                cell.number_format = number_format
        sheet.cell(row=r, column=len(RUN_COLUMNS) + 1, value=(
            f"=IF({loss}{r}=_xlfn.MINIFS(${loss}$2:${loss}${n + 1},${config}$2:${config}${n + 1},{config}{r}),1,0)"))
    for i in range(1, len(headers) + 1):
        sheet.column_dimensions[get_column_letter(i)].width = 13
    sheet.column_dimensions["A"].width = 40
    sheet.column_dimensions["B"].width = 30
    sheet.row_dimensions[1].height = 62
    sheet.freeze_panes = "B2"
    return sheet.title, n, letter, get_column_letter(len(RUN_COLUMNS) + 1)


def summary_sheet(workbook, rve, runs, runs_title, n, letter, best_flag):
    sheet = workbook.create_sheet(f"Summary {SHEET_NAME[rve]}")
    ref = lambda column: f"'{runs_title}'!${letter[column]}$2:${letter[column]}${n + 1}"
    flag = f"'{runs_title}'!${best_flag}$2:${best_flag}${n + 1}"
    sheet["A1"] = f"{SHEET_NAME[rve]} RVE: " + test_set_text(runs)
    sheet["A1"].font = Font(name=FONT, bold=True, size=12)
    sheet["A2"] = ("Validation sets differ between studies (column 'Validation paths'). Mean, minimum and maximum over the "
                   "keys; best key = lowest recorded validation loss. All cells are formulas over the run sheet.")
    sheet["A2"].font = Font(name=FONT, italic=True)
    columns = [("Configuration", "label", None, None, None), ("Training paths", "average", "n_train", "0", None),
               ("Points k", "average", "k", "0", None), ("Keys", "count", None, "0", None),
               ("Validation paths", "average", "n_val", "0", VALIDATION_FILL),
               ("Best validation loss (recorded), mean", "average", "best_val", "0.000E+00", VALIDATION_FILL),
               ("Test relative error, mean", "average", "rel", "0.00%", TEST_FILL),
               ("Test relative error, min", "min", "rel", "0.00%", TEST_FILL),
               ("Test relative error, max", "max", "rel", "0.00%", TEST_FILL),
               ("Test mean |error| [MPa], mean", "average", "mean", "0.00", TEST_FILL),
               ("Test max |error| [MPa], mean", "average", "max", "0.0", TEST_FILL),
               ("Test max |error| [MPa], largest", "max", "max", "0.0", TEST_FILL),
               ("Best key", "best", "key", "0", None), ("Check: keys flagged best (must be 1)", "flags", None, "0", None),
               ("Best key: test relative error", "best", "rel", "0.00%", TEST_FILL),
               ("Best key: test max |error| [MPa]", "best", "max", "0.0", TEST_FILL),
               ("Epochs, mean", "average", "epochs", "0", None), ("Training time [min], mean", "average", "minutes", "0.0", None),
               ("Training time [min], longest", "max", "minutes", "0.0", None)]
    header_row = 4
    for i, column in enumerate(columns, start=1):
        sheet.cell(row=header_row, column=i, value=column[0])
    style_header(sheet, header_row, len(columns))
    for i, column in enumerate(columns, start=1):
        if column[4] is not None:
            sheet.cell(row=header_row, column=i).fill = column[4]
    configurations = list(dict.fromkeys(runs.configuration))
    for r, configuration in enumerate(configurations, start=header_row + 1):
        same = f"{ref('configuration')},$A{r}"
        for i, (_, kind, column, number_format, _) in enumerate(columns, start=1):
            value = {"label": configuration, "count": f"=COUNTIFS({same})", "flags": f"=SUMIFS({flag},{same})"}.get(kind)
            if kind == "average":
                value = f"=AVERAGEIFS({ref(column)},{same})"
            elif kind == "min":
                value = f"=_xlfn.MINIFS({ref(column)},{same})"
            elif kind == "max":
                value = f"=_xlfn.MAXIFS({ref(column)},{same})"
            elif kind == "best":
                value = f"=SUMIFS({ref(column)},{same},{flag},1)"
            cell = sheet.cell(row=r, column=i, value=value)
            if number_format:
                cell.number_format = number_format
    sheet.column_dimensions["A"].width = 44
    for i in range(2, len(columns) + 1):
        sheet.column_dimensions[get_column_letter(i)].width = 13
    sheet.row_dimensions[header_row].height = 62
    sheet.freeze_panes = f"B{header_row + 1}"


def setup_sheet(workbook, all_runs):
    sheet = workbook.create_sheet("Model setup")
    sheet["A1"] = "What each configuration contains: from clustering / fixed / trained"
    sheet["A1"].font = Font(name=FONT, bold=True, size=12)
    headers = ["RVE", "Configuration", "Study", "Points k", "What a point is", "Point orientations (fixed)",
               "Decoder weights w_j", "Encoder (trained)", "Trainable encoder parameters", "Trainable decoder parameters",
               "Total trainable parameters", "Fixed, never trained", "Training paths (seeds)", "Validation paths (seeds)",
               "Validation every [epochs]", "Patience [epochs]", "Other training settings"]
    header_row = 3
    for i, text in enumerate(headers, start=1):
        sheet.cell(row=header_row, column=i, value=text)
    style_header(sheet, header_row, len(headers))
    r = header_row + 1
    for rve, runs in all_runs.items():
        n_grains = len(np.load(rve_dir(rve, "clusters.npz"))["grain_volume_fractions"])
        for configuration in dict.fromkeys(runs.configuration):
            run = runs[runs.configuration == configuration].iloc[0]
            k = int(run.k)
            if k < n_grains:
                point, orientation = f"one of {k} k-medoids clusters of the {n_grains} grains", "medoid grain of the cluster"
            elif k == n_grains:
                point, orientation = "one grain (no clustering)", "the grain's own orientation"
            else:
                point, orientation = f"one grain, every grain {k // n_grains} times", "the grain's own orientation"
            trainable = run.decoder == "trainable"
            values = [SHEET_NAME[rve], configuration, run.study, k, point, orientation,
                      "TRAINED from a near-uniform start (1/k)" if trainable else "FIXED at the cluster volume fractions",
                      "W_j = L_j L_j^T, 3x3 symmetric positive definite, starts near the identity",
                      f"=6*D{r}", f"=D{r}" if trainable else 0, f"=I{r}+J{r}",
                      "crystal-plasticity law and its parameters; orientations" + ("" if trainable else "; decoder weights"),
                      f"{run.n_train} (seeds {FIRST_SEED['train']}-{FIRST_SEED['train'] + int(run.n_train) - 1})",
                      f"{run.n_val} (seeds {FIRST_SEED['validation']}-{FIRST_SEED['validation'] + int(run.n_val) - 1})",
                      run.interval, run.patience, "Adam, lr 1e-3, batch 2, at most 1000 epochs; best validation parameters kept"]
            for i, value in enumerate(values, start=1):
                value = value.item() if hasattr(value, "item") else value
                sheet.cell(row=r, column=i, value=value).alignment = Alignment(wrap_text=True, vertical="top")
            r += 1
    for i, width in enumerate([11, 40, 30, 8, 34, 26, 32, 32, 12, 12, 12, 32, 18, 18, 11, 10, 36], start=1):
        sheet.column_dimensions[get_column_letter(i)].width = width
    sheet.row_dimensions[header_row].height = 48
    sheet.freeze_panes = "C4"


def readme_sheet(workbook, all_runs):
    sheet = workbook.active
    sheet.title = "README"
    lines = [("TC PRNN with crystal-plasticity points: test errors", "title"), ("", None), ("Test sets", "head")]
    for rve, runs in all_runs.items():
        lines.append((f"{RVES[rve].description}: " + test_set_text(runs) + ".", None))
    lines += [("", None), ("Validation sets (not common)", "head"),
              ("Each study was early-stopped on its own validation paths (column 'Validation paths'). The recorded "
               "validation loss is normalised by the stress range of the study's training paths, so it compares only "
               "within a study.", None), ("", None), ("Test error measures", "head"),
              ("Relative error = mean |sigma_pred - sigma| / mean |sigma| over paths and increments, |.| = norm over the "
               "6 components (main metric). Mean and max |error| [MPa] over paths, increments and components. "
               "Worst-path relative error = the worst single path.", None),
              ("Best key = lowest recorded validation loss within a configuration; the test set is never used to choose.", None),
              ("", None), ("Sources", "head"),
              ("<rve>/results/<study>_test_errors.csv (test_networks.py) and the network summaries K<k>_key<key>.json.", None)]
    for i, (text, kind) in enumerate(lines, start=1):
        cell = sheet.cell(row=i, column=1, value=text)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
        cell.font = Font(name=FONT, bold=kind is not None, size=14 if kind == "title" else 11)
    sheet.column_dimensions["A"].width = 140


def main(output=DEFAULT_OUTPUT):
    all_runs = {rve: runs for rve in RVES if (runs := load_runs(rve)) is not None}
    workbook = Workbook()
    readme_sheet(workbook, all_runs)
    setup_sheet(workbook, all_runs)
    for rve, runs in all_runs.items():
        title, n, letter, best_flag = runs_sheet(workbook, rve, runs)
        summary_sheet(workbook, rve, runs, title, n, letter, best_flag)
    order = ["README", "Model setup"] + [f"{kind} {SHEET_NAME[rve]}" for rve in all_runs for kind in ("Summary", "Runs")]
    workbook._sheets = [workbook[name] for name in order]
    for sheet in workbook.worksheets:
        for row in sheet.iter_rows():
            for cell in row:
                f = cell.font
                cell.font = Font(name=FONT, bold=f.bold, italic=f.italic, size=f.size, color=f.color)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    workbook.save(output)
    print(f"saved {output}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help="spreadsheet file")
    main(parse_arguments(parser, settings_file=SETTINGS_FILE).output)
