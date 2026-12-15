"""
Training of prnn_jax_cp.py, based on trainer_jax.py.

Differences from trainer_jax.py:
  * a path carries its time increments dt as well as U and sigma_U;
  * the model is given its material layer data (CPMaterial) and returns its history;
  * stresses are normalized per component with symmetric bounds from the training set
    (eq. 13 of Maia et al. 2024): sigma_norm = sigma / max|sigma|, so zero stays zero;
  * an update is skipped if a crystal plasticity point did not converge;
  * the checkpoint also stores the normalization bounds.

Data: arrays U (paths, steps, 6), sigma (paths, steps, 6), dt (paths, steps).
"""

import copy
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp
import optax


def read_path(filename):
    """A path file of data_cp_prnn.py: returns U (s, 6), sigma (s, 6), dt (s,)."""
    data = np.loadtxt(filename)
    return data[:, :6], data[:, 6:12], data[:, 12]


def stack_paths(filenames):
    paths = [read_path(f) for f in filenames]
    return tuple(np.stack([p[k] for p in paths]) for k in range(3))


class TrainerCP:
    def __init__(self, model, params, material, learning_rate=1e-2, max_epochs=1000):
        self.model = model
        self.material = material
        self.params = params
        self.optimizer = optax.adam(learning_rate)
        self.opt_state = self.optimizer.init(params)
        self.train_losses = np.full(max_epochs, np.nan)
        self.val_losses = np.full(max_epochs, np.nan)
        self.max_epochs = max_epochs
        self.best_params, self.best_val, self.epoch = None, np.inf, 0
        self.scale = None
        print("Total parameter count:", sum(np.prod(p.shape) for p in jax.tree_util.tree_leaves(params)))

        def loss(params, U, sigma, dt, scale):
            prediction, _, converged = model.apply(params, U, dt, material)
            return jnp.mean(((prediction - sigma) / scale) ** 2), converged

        self._loss = jax.jit(loss)
        self._grad = jax.jit(jax.value_and_grad(loss, has_aux=True))

    def set_normalization(self, sigma_train):
        """Symmetric bounds per component, from the training stresses (eq. 13)."""
        self.scale = jnp.asarray(np.abs(sigma_train).reshape(-1, 6).max(axis=0))

    def evaluate(self, U, sigma, dt, params=None):
        """Normalized MSE and the convergence flag."""
        loss, converged = self._loss(params or self.params, jnp.asarray(U), jnp.asarray(sigma), jnp.asarray(dt), self.scale)
        return float(loss), bool(converged)

    def train(self, train, validation, batch_size=1, patience=100, interval=1, seed=0, verbose=True,
              checkpoint=None, checkpoint_every=50, time_limit=None):
        """
        train and validation are (U, sigma, dt) tuples of arrays. With `checkpoint`, the
        state is saved every `checkpoint_every` epochs and at the end. `time_limit` [s]
        stops training cleanly after that time.
        """
        import time
        start_time = time.time()
        if self.scale is None:
            self.set_normalization(train[1])
        rng = np.random.default_rng(seed)
        n_paths = train[0].shape[0]
        stall = 0
        for epoch in range(self.max_epochs):
            self.epoch = epoch
            order = rng.permutation(n_paths)
            running, n_batches = 0.0, 0
            for start in range(0, n_paths, batch_size):
                idx = order[start:start + batch_size]
                (loss, converged), grads = self._grad(self.params, *(jnp.asarray(a[idx]) for a in train), self.scale)
                if not bool(converged) or not np.isfinite(float(loss)):
                    print(f"Epoch {epoch}: skipped an update (material point did not converge)")
                    continue
                updates, self.opt_state = self.optimizer.update(grads, self.opt_state, self.params)
                self.params = optax.apply_updates(self.params, updates)
                running += float(loss)
                n_batches += 1
            self.train_losses[epoch] = running / max(n_batches, 1)

            if epoch < interval or epoch % interval == 0:
                val, _ = self.evaluate(*validation)
                self.val_losses[epoch] = val
                if val <= self.best_val:
                    self.best_val, self.best_params, stall = val, copy.deepcopy(self.params), 0
                else:
                    stall += interval
                if verbose:
                    print(f"Epoch {epoch} training loss {self.train_losses[epoch]:.4e} validation loss {val:.4e} "
                          f"stall {stall}/{patience}", flush=True)
                if stall >= patience:
                    if verbose:
                        print("Early stopping criterion reached.")
                    break
            if checkpoint and epoch % checkpoint_every == 0:
                self.save(checkpoint)
            if time_limit is not None and time.time() - start_time > time_limit:
                if verbose:
                    print(f"Time limit of {time_limit:.0f} s reached at epoch {epoch}.")
                break
        if checkpoint:
            self.save(checkpoint)
        return self.best_params

    def save(self, filename):
        """Same layout as Trainer.save, plus the normalization bounds."""
        to_numpy = lambda tree: jax.tree_util.tree_map(np.array, tree) if tree is not None else None
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        np.save(filename, {"epoch": self.epoch, "best_val": float(self.best_val), "params": to_numpy(self.params),
                           "best_params": to_numpy(self.best_params), "scale": np.array(self.scale),
                           "train_losses": self.train_losses[:self.epoch + 1],
                           "val_losses": self.val_losses[:self.epoch + 1]}, allow_pickle=True)
        print(f"Model saved to {filename}.npy" if not str(filename).endswith(".npy") else f"Model saved to {filename}")

    @staticmethod
    def load(filename):
        """Returns (best parameters, or the last ones if there are none, and the bounds)."""
        if not str(filename).endswith(".npy"):
            filename = f"{filename}.npy"
        checkpoint = np.load(filename, allow_pickle=True).item()
        params = checkpoint["best_params"] if checkpoint["best_params"] is not None else checkpoint["params"]
        return jax.tree_util.tree_map(jnp.asarray, params), jnp.asarray(checkpoint["scale"])
