#!/usr/bin/env python3
"""
Trains one TC PRNN whose points take the orientations of the grain clusters of an RVE.

From a settings file (by path or just its name, see pro_file.py), or from the command line:
    python train_network.py rve100_train40_val10_K32_key2.pro
    python train_network.py rve100_train40_val10_K32_key2.pro --key 3        (the command line wins)
    python train_network.py --rve rve100 --points 32 --key 0 --n-train 40 --n-val 10 --interval 20 --patience 100

Settings (names in a .pro file; on the command line with "--" and "-" for "_")
  rve           rve8 or rve100
  points        number of points k = clusters (must be in <rve>/clusters.npz, see clustering.py)
  key           random key of the encoder initialization (and of the batch order)
  loading, data_name   data set to train on (default gp / standard: <rve>/paths/gp/standard)
  n_train       training paths: the first N of the data set's train folder (lowest seeds)
  n_val         validation paths: the first N of its validation folder (default: all)
  decoder       fixed: decoder weights = cluster volume fractions of the real RVE, never trained (default)
                trainable: decoder weights trained with the encoder, from a near-uniform start (1/k)
  encoder       3x3: TC 3x3 encoder E_j = W_j E W_j (default); 6x6: general matrix on Mandel vectors
  lr, batch_size, epochs (maximum), interval (epochs between validation checks),
  patience      epochs without improvement before stopping
  study         output folder name (default from the data: [<data_name>_]train<N>_val<N>[_trainable_decoder])
  pause_after   stop the session cleanly after S seconds and keep a resume point; the same command
                continues exactly where it stopped (for job time limits)

Output in <rve>/networks/<study>/: K<k>_key<key>.npy (parameters, losses) and K<k>_key<key>.json
(settings, data set, .pro file, epochs, training time, best validation loss, final decoder weights). The
.json is written when the run is finished; a finished network is never trained again.
"""
import argparse
import json
import os

import numpy as np
import jax
import optax

import tc_network
from clustering import load_points
from pro_file import parse_arguments
from settings import (DEFAULT_DATA_NAME, DEFAULT_LOADING, LOADING_TYPES, RVES, data_dir, network_name, networks_dir,
                      path_files, study_name)
from strain_paths import read_paths
from trainer import Trainer


# ------------------------------------------------------------------ settings file
# The .pro file this script runs when it is started without arguments. Write a path or just the file
# name (found under inputs/). A .pro file named on the command line replaces it; None: command line only.
SETTINGS_FILE = "/home/malvesmaia/ownCloud/NAVIER/fenicsx/TC_PRNN_CP/inputs/training/rve8/train60_val40/rve8_train60_val40_K8_key0.pro"


def freeze_decoder(optimizer, parameters):
    """Wraps an optimizer so that it updates every parameter except the decoder's ("Decoder" in the tree)."""
    labels = jax.tree_util.tree_map_with_path(
        lambda path, _: "frozen" if any(getattr(p, "key", None) == "Decoder" for p in path) else "trained", parameters)
    return optax.multi_transform({"trained": optimizer, "frozen": optax.set_to_zero()}, labels)


def build_network(rve, k, key, decoder="fixed", encoder="3x3"):
    """
    (network, parameters, material points, initial decoder weights) of one configuration.
    decoder "fixed": the decoder starts at the cluster volume fractions (and is frozen by the optimizer);
    "trainable": the network's own near-uniform start, the volume fractions are not used.
    """
    quaternions, volume_fractions = load_points(rve, k)
    assert len(quaternions) == k and abs(volume_fractions.sum() - 1) < 1e-8, (len(quaternions), volume_fractions.sum())
    points = tc_network.material_points(quaternions)
    network, parameters = tc_network.create_network(
        points, random_key=jax.random.PRNGKey(key), encoder=encoder,
        decoder_weights=volume_fractions if decoder == "fixed" else None)
    return network, parameters, points, np.asarray(tc_network.decoder_weights(parameters))


def main(args):
    data = dict(loading=args.loading, data_name=args.data_name)
    n_val = args.n_val if args.n_val is not None else len(path_files(args.rve, "validation", **data))
    study = args.study or study_name(args.n_train, n_val, args.decoder, args.data_name)
    stem = os.path.join(networks_dir(args.rve, study), network_name(args.points, args.key))
    if os.path.exists(stem + ".json"):
        print(f"{stem}.json exists: this network is already trained")
        return

    network, parameters, points, initial_weights = build_network(args.rve, args.points, args.key, args.decoder, args.encoder)
    training_data = read_paths(path_files(args.rve, "train", args.n_train, **data))
    validation_data = read_paths(path_files(args.rve, "validation", n_val, **data))
    print(f"{args.rve} k={args.points} key {args.key} -> {study}: data {data_dir(args.rve, **data)}, "
          f"training {training_data[0].shape}, "
          f"validation {validation_data[0].shape}, {args.decoder} decoder, initial weights "
          f"{np.round(initial_weights, 4).tolist()}", flush=True)

    optimizer = optax.adam(args.lr)
    if args.decoder == "fixed":
        optimizer = freeze_decoder(optimizer, parameters)
    trainer = Trainer(network, parameters, points, optimizer, max_epochs=args.epochs)
    trainer.set_stress_scale(training_data[1])
    resume_file = stem + "_state.npy"                 # exact resume point, removed when the run is finished
    trainer.train(training_data, validation_data, batch_size=args.batch_size, patience=args.patience,
                  interval=args.interval, shuffle_seed=args.key, save_as=stem, save_every=10,
                  resume_file=resume_file, time_limit=args.pause_after)
    if trainer.paused:
        print(f"PAUSED {args.rve} k={args.points} key {args.key} after epoch {trainer.epoch} "
              f"({trainer.elapsed:.0f} s so far); run the same command again to continue", flush=True)
        return
    if os.path.exists(resume_file):
        os.remove(resume_file)
    stopped = "early stopping" if trainer.epoch + 1 < args.epochs else "maximum epochs"
    summary = dict(rve=args.rve, k=args.points, key=args.key, study=study, loading=args.loading,
                   data_name=args.data_name, n_train=args.n_train, n_val=n_val,
                   decoder=args.decoder, encoder=args.encoder, lr=args.lr, batch_size=args.batch_size,
                   interval=args.interval, patience=args.patience, epochs=trainer.epoch + 1,
                   seconds=round(trainer.elapsed, 1), best_val=float(trainer.best_validation_loss), stopped=stopped,
                   final_decoder_weights=np.round(np.asarray(tc_network.decoder_weights(trainer.best_parameters)), 5).tolist(),
                   pro_file=os.path.basename(args.pro_file) if args.pro_file else None)
    with open(stem + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"RESULT {args.rve} k={args.points} key {args.key} ({study}): {trainer.epoch + 1} epochs ({stopped}) in "
          f"{trainer.elapsed:.0f} s, best validation loss {trainer.best_validation_loss:.4e}", flush=True)


def argument_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rve", choices=list(RVES), required=True)
    parser.add_argument("--points", type=int, required=True, help="number of points k")
    parser.add_argument("--key", type=int, default=0, help="random key of the initialization")
    parser.add_argument("--loading", choices=LOADING_TYPES, default=DEFAULT_LOADING)
    parser.add_argument("--data-name", default=DEFAULT_DATA_NAME)
    parser.add_argument("--n-train", type=int, default=20)
    parser.add_argument("--n-val", type=int, default=None)
    parser.add_argument("--decoder", choices=["fixed", "trainable"], default="fixed")
    parser.add_argument("--encoder", choices=["3x3", "6x6"], default="3x3")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=1000, help="maximum number of epochs")
    parser.add_argument("--interval", type=int, default=10, help="epochs between validation checks")
    parser.add_argument("--patience", type=int, default=40, help="epochs without improvement before stopping")
    parser.add_argument("--study", default=None, help="output folder name inside <rve>/networks")
    parser.add_argument("--pause-after", type=float, default=None, help="seconds per session (default: no limit)")
    return parser


if __name__ == "__main__":
    main(parse_arguments(argument_parser(), settings_file=SETTINGS_FILE))
