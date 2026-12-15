"""
Training loop of the TC PRNN: mini-batch Adam with early stopping on a validation set.

Loss: mean squared stress error, each component divided by the largest |stress| of that component in the
training paths (so that zero stays zero and all components weigh alike):
    loss = mean over paths, steps, components of ((sigma_pred - sigma) / stress_scale)^2
An update is skipped if a crystal-plasticity point did not converge.

Early stopping: the validation loss is computed after every epoch during the first `interval` epochs
and then every `interval` epochs; when it has not improved for `patience` epochs, training stops. The
parameters with the lowest validation loss are kept ("best parameters").

Saved network (<name>.npy, a pickled dict): params, best_params, scale (stress_scale), epoch, best_val,
train_losses, val_losses (NaN where not evaluated), elapsed (training time [s]).
"""
import copy
import time
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import optax


def _as_numpy(tree):
    return jax.tree_util.tree_map(np.array, tree) if tree is not None else None


def _as_jax(tree):
    return jax.tree_util.tree_map(jnp.asarray, tree) if tree is not None else None


class Trainer:
    def __init__(self, network, parameters, points, optimizer, max_epochs=1000):
        """network, parameters: from tc_network.create_network; points: MaterialPoints; optimizer: optax."""
        self.network = network
        self.points = points
        self.parameters = parameters
        self.optimizer = optimizer
        self.optimizer_state = optimizer.init(parameters)
        self.max_epochs = max_epochs
        self.training_losses = np.full(max_epochs, np.nan)
        self.validation_losses = np.full(max_epochs, np.nan)
        self.best_parameters, self.best_validation_loss, self.epoch = None, np.inf, 0
        self.stress_scale = None
        self.elapsed = 0.0
        self.paused = False
        print("Total parameter count:", sum(np.prod(p.shape) for p in jax.tree_util.tree_leaves(parameters)))

        def loss(parameters, stretch, stress, time_steps, stress_scale):
            prediction, _, converged = network.apply(parameters, stretch, time_steps, points)
            return jnp.mean(((prediction - stress) / stress_scale) ** 2), converged

        self._loss = jax.jit(loss)
        self._loss_and_gradient = jax.jit(jax.value_and_grad(loss, has_aux=True))

    def set_stress_scale(self, training_stress):
        """Largest |stress| per component over the training paths."""
        self.stress_scale = jnp.asarray(np.abs(training_stress).reshape(-1, 6).max(axis=0))

    def loss(self, stretch, stress, time_steps, parameters=None):
        """Loss of a data set and whether every point converged."""
        value, converged = self._loss(parameters or self.parameters, jnp.asarray(stretch), jnp.asarray(stress),
                                      jnp.asarray(time_steps), self.stress_scale)
        return float(value), bool(converged)

    def train(self, training_data, validation_data, batch_size=2, patience=40, interval=10, shuffle_seed=0,
              save_as=None, save_every=10, time_limit=None, resume_file=None, verbose=True):
        """
        training_data, validation_data: (stretch, stress, time_steps) arrays (see strain_paths.read_paths).
        save_as: file stem; the network is saved every `save_every` epochs and at the end.
        resume_file: the complete training state is saved there every `save_every` epochs and when
        `time_limit` [s] stops the session; if it exists at the start, training continues from it exactly.
        Returns the best parameters; self.paused tells whether `time_limit` stopped an unfinished run.
        """
        session_start = time.time()
        if self.stress_scale is None:
            self.set_stress_scale(training_data[1])
        rng = np.random.default_rng(shuffle_seed)
        n_paths = training_data[0].shape[0]
        epochs_without_improvement, first_epoch, earlier_time = 0, 0, 0.0
        self.paused = False
        if resume_file and Path(resume_file).exists():
            epochs_without_improvement, first_epoch, earlier_time = self._load_state(resume_file, rng)
            if verbose:
                print(f"Resumed after epoch {first_epoch - 1} ({earlier_time:.0f} s of training so far)", flush=True)

        for epoch in range(first_epoch, self.max_epochs):
            self.epoch = epoch
            order = rng.permutation(n_paths)
            loss_sum, n_batches = 0.0, 0
            for start in range(0, n_paths, batch_size):
                batch = order[start:start + batch_size]
                (loss, converged), gradient = self._loss_and_gradient(
                    self.parameters, *(jnp.asarray(array[batch]) for array in training_data), self.stress_scale)
                if not bool(converged) or not np.isfinite(float(loss)):
                    print(f"Epoch {epoch}: skipped an update (material point did not converge)")
                    continue
                updates, self.optimizer_state = self.optimizer.update(gradient, self.optimizer_state, self.parameters)
                self.parameters = optax.apply_updates(self.parameters, updates)
                loss_sum += float(loss)
                n_batches += 1
            self.training_losses[epoch] = loss_sum / max(n_batches, 1)
            self.elapsed = earlier_time + time.time() - session_start

            if epoch < interval or epoch % interval == 0:
                validation_loss, _ = self.loss(*validation_data)
                self.validation_losses[epoch] = validation_loss
                if validation_loss <= self.best_validation_loss:
                    self.best_validation_loss = validation_loss
                    self.best_parameters = copy.deepcopy(self.parameters)
                    epochs_without_improvement = 0
                elif epoch % interval == 0:            # the extra checks of the first epochs do not count
                    epochs_without_improvement += interval
                if verbose:
                    print(f"Epoch {epoch} training loss {self.training_losses[epoch]:.4e} validation loss "
                          f"{validation_loss:.4e} stall {epochs_without_improvement}/{patience}", flush=True)
                if epochs_without_improvement >= patience:
                    if verbose:
                        print("Early stopping criterion reached.")
                    break
            if save_as and epoch % save_every == 0:
                self.save(save_as)
            if resume_file and epoch % save_every == 0:
                self._save_state(resume_file, epoch, epochs_without_improvement, rng)
            if time_limit is not None and time.time() - session_start > time_limit:
                if verbose:
                    print(f"Time limit of {time_limit:.0f} s reached at epoch {epoch}.")
                if resume_file:
                    self._save_state(resume_file, epoch, epochs_without_improvement, rng)
                    self.paused = True
                break
        if save_as:
            self.save(save_as)
        return self.best_parameters

    def _save_state(self, file_name, epoch, epochs_without_improvement, rng):
        np.save(file_name, {"epoch": epoch, "stall": epochs_without_improvement, "rng": rng.bit_generator.state,
                            "elapsed": self.elapsed, "params": _as_numpy(self.parameters),
                            "opt_state": _as_numpy(self.optimizer_state), "best_params": _as_numpy(self.best_parameters),
                            "best_val": float(self.best_validation_loss), "train_losses": self.training_losses,
                            "val_losses": self.validation_losses}, allow_pickle=True)

    def _load_state(self, file_name, rng):
        state = np.load(file_name, allow_pickle=True).item()
        self.parameters, self.optimizer_state = _as_jax(state["params"]), _as_jax(state["opt_state"])
        self.best_parameters, self.best_validation_loss = _as_jax(state["best_params"]), state["best_val"]
        self.training_losses, self.validation_losses = state["train_losses"], state["val_losses"]
        self.epoch, self.elapsed = state["epoch"], state["elapsed"]
        rng.bit_generator.state = state["rng"]
        return state["stall"], state["epoch"] + 1, state["elapsed"]

    def save(self, file_stem):
        Path(file_stem).parent.mkdir(parents=True, exist_ok=True)
        np.save(file_stem, {"epoch": self.epoch, "best_val": float(self.best_validation_loss),
                            "params": _as_numpy(self.parameters), "best_params": _as_numpy(self.best_parameters),
                            "scale": np.array(self.stress_scale),
                            "train_losses": self.training_losses[:self.epoch + 1],
                            "val_losses": self.validation_losses[:self.epoch + 1],
                            "elapsed": self.elapsed}, allow_pickle=True)


def load_network_file(file_stem):
    """(best parameters, or the last ones if there are none; stress scale) of a saved network."""
    file_name = file_stem if str(file_stem).endswith(".npy") else f"{file_stem}.npy"
    saved = np.load(file_name, allow_pickle=True).item()
    parameters = saved["best_params"] if saved["best_params"] is not None else saved["params"]
    return _as_jax(parameters), jnp.asarray(saved["scale"])


def load_loss_history(file_stem):
    """(training losses, validation losses) per epoch of a saved network; NaN where not evaluated."""
    file_name = file_stem if str(file_stem).endswith(".npy") else f"{file_stem}.npy"
    saved = np.load(file_name, allow_pickle=True).item()
    return np.asarray(saved["train_losses"]), np.asarray(saved["val_losses"])
