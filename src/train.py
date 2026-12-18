"""Training loop for the NumPy MLP: mini-batches, epochs, early stopping, checkpoints.

Day 11's loop, with the controls Day 12 exposed as configuration, plus the two knobs
Day 13 needs for transfer learning:

* `init=` start from a pretrained parameter dict instead of a random draw;
* `trainable=` restrict updates to a named subset of parameters, which is how the frozen
  encoder and the partially unfrozen variants are built.

Freezing is implemented by zeroing the gradient of every parameter that is not in
`trainable` before the optimiser step. That keeps one optimiser implementation and one
code path, and it makes "frozen" a thing the tests can assert bit-for-bit rather than a
convention in a comment.

Nothing here looks at validation rows except to score and to decide when to stop.
"""
from __future__ import annotations

import copy
import time

import numpy as np
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from nn import (backward, bce_loss, clone_params, forward, init_params, l2_penalty,
                make_optimizer, n_parameters)

DEFAULT = {
    "hidden": (64, 32),
    "optimizer": "adam",
    "lr": 1e-3,
    "momentum": 0.9,
    "batch_size": 128,
    "epochs": 120,
    "l2": 1e-2,
    "keep_prob": 1.0,
    "shuffle": True,
    "patience": 12,
    "min_delta": 1e-5,
    "early_stopping": True,
    "seed": 42,
}


class MLPClassifier:
    """Small sklearn-ish wrapper so the training loop stays readable."""

    def __init__(self, **config):
        self.config = {**DEFAULT, **config}
        if isinstance(self.config["hidden"], int):
            self.config["hidden"] = (self.config["hidden"],)

    def _validate_config(self) -> None:
        """Reject knobs that would train silently wrong rather than fail loudly.

        A negative learning rate ascends the gradient, a zero one freezes the model, and
        `keep_prob` outside (0, 1] makes dropout either a no-op or a mask that zeroes
        everything. None of those raise on their own; they just produce a bad model.
        """
        lr = self.config["lr"]
        if not np.isfinite(lr) or lr <= 0:
            raise ValueError(f"lr must be a positive finite number, got {lr!r}")
        keep = self.config["keep_prob"]
        if not 0.0 < keep <= 1.0:
            raise ValueError(f"keep_prob must be in (0, 1], got {keep!r}")
        if self.config["batch_size"] < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.config['batch_size']!r}")
        if self.config["epochs"] < 1:
            raise ValueError(f"epochs must be >= 1, got {self.config['epochs']!r}")
        if self.config["l2"] < 0:
            raise ValueError(f"l2 must be >= 0, got {self.config['l2']!r}")

    def fit(self, X, y, X_val=None, y_val=None, verbose: bool = False,
            init: dict | None = None, trainable: list[str] | None = None):
        self._validate_config()
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        self.n_features_in_ = X.shape[1]
        self.n_train_ = int(len(X))
        rng = np.random.default_rng(self.config["seed"])
        if init is None:
            sizes = [self.n_features_in_, *self.config["hidden"], 1]
            self.params_ = init_params(sizes, seed=self.config["seed"])
            self.init_source_ = "random"
        else:
            shapes = [init["W1"].shape[0], *[init[f"W{i}"].shape[1]
                                            for i in range(1, len(init) // 2)], 1]
            if shapes[0] != self.n_features_in_:
                raise ValueError(f"init expects {shapes[0]} features, X has {X.shape[1]}")
            self.params_ = clone_params(init)
            sizes = shapes
            self.init_source_ = "pretrained"
        self.sizes_ = sizes
        self.init_params_ = clone_params(self.params_)
        self.trainable_ = sorted(self.params_ if trainable is None else trainable)
        missing = set(self.trainable_) - set(self.params_)
        if missing:
            raise ValueError(f"trainable keys not in params: {sorted(missing)}")
        self.n_trainable_parameters_ = int(
            sum(self.params_[k].size for k in self.trainable_))
        opt = make_optimizer(self.params_, self.config["optimizer"],
                             self.config["lr"], self.config["momentum"])
        self.optimizer_ = type(opt).__name__

        self.history_ = {"epoch": [], "train_loss": [], "val_loss": [],
                         "train_pr_auc": [], "val_pr_auc": [],
                         "grad_norm": [], "epoch_seconds": [], "seconds_total": [],
                         "updates_total": []}
        best = {"loss": np.inf, "params": None, "epoch": 0}
        stale = 0
        self.stopped_epoch_ = self.config["epochs"]
        updates = 0
        started = time.perf_counter()

        for epoch in range(1, self.config["epochs"] + 1):
            epoch_started = time.perf_counter()
            if self.config["shuffle"]:
                order = rng.permutation(len(X))
            else:
                order = np.arange(len(X))

            for start in range(0, len(X), self.config["batch_size"]):
                idx = order[start:start + self.config["batch_size"]]
                xb, yb = X[idx], y[idx]
                _, cache = forward(self.params_, xb, self.config["keep_prob"], rng)
                grads = backward(self.params_, cache, yb, self.config["l2"])
                if len(self.trainable_) != len(self.params_):
                    for key in self.params_:
                        if key not in self.trainable_:
                            grads[key] = np.zeros_like(grads[key])
                opt.step(self.params_, grads)
                updates += 1

            # Full-batch gradient norm: a cheap, deterministic signal for "is the step
            # still sane", which is what the learning-rate viva question is about.
            _, full_cache = forward(self.params_, X)
            full_grads = backward(self.params_, full_cache, y, self.config["l2"])
            grad_norm = float(np.sqrt(sum(np.sum(g ** 2) for g in full_grads.values())))

            p_train, _ = forward(self.params_, X)
            train_loss = bce_loss(p_train, y) + l2_penalty(self.params_, self.config["l2"])
            if not np.isfinite(train_loss):
                raise FloatingPointError(
                    f"non-finite training loss ({train_loss!r}) at epoch {epoch}; "
                    f"lr={self.config['lr']!r}. Lower the learning rate or check the inputs.")
            if not np.isfinite(grad_norm):
                raise FloatingPointError(
                    f"non-finite gradient norm at epoch {epoch}; lr={self.config['lr']!r}.")
            epoch_row = {"epoch": epoch, "train_loss": train_loss,
                         "train_pr_auc": float(average_precision_score(y, p_train)),
                         "grad_norm": grad_norm,
                         "updates_total": updates,
                         "epoch_seconds": round(time.perf_counter() - epoch_started, 4)}
            if X_val is not None:
                p_val, _ = forward(self.params_, np.asarray(X_val, dtype=float))
                val_loss = bce_loss(p_val, y_val) + l2_penalty(self.params_, self.config["l2"])
                epoch_row["val_loss"] = val_loss
                epoch_row["val_pr_auc"] = float(average_precision_score(y_val, p_val))
            else:
                epoch_row["val_loss"] = train_loss
                epoch_row["val_pr_auc"] = epoch_row["train_pr_auc"]

            for key, value in epoch_row.items():
                self.history_[key].append(value)
            self.history_["seconds_total"].append(
                round(time.perf_counter() - started, 4))
            if verbose:
                print(f"epoch {epoch:3d} train {train_loss:.4f} "
                      f"val {epoch_row['val_loss']:.4f} "
                      f"val_PR {epoch_row['val_pr_auc']:.4f} "
                      f"updates {updates}")

            if not self.config["early_stopping"]:
                continue

            improved = epoch_row["val_loss"] < best["loss"] - self.config["min_delta"]
            if improved:
                best = {"loss": epoch_row["val_loss"],
                        "params": copy.deepcopy(self.params_), "epoch": epoch}
                stale = 0
            else:
                stale += 1
                if stale >= self.config["patience"]:
                    self.stopped_epoch_ = epoch
                    break

        if self.config["early_stopping"] and best["params"] is not None:
            self.params_ = best["params"]
            self.best_epoch_ = best["epoch"]
            self.best_val_loss_ = best["loss"]
        else:
            self.best_epoch_ = len(self.history_["epoch"])
            self.best_val_loss_ = self.history_["val_loss"][-1]
        self.n_updates_ = updates
        self.train_seconds_ = round(time.perf_counter() - started, 3)
        # The best-epoch row is what gets compared across variants; the last row is kept
        # too because "where it ended" is how underfitting shows itself.
        i = self.best_epoch_ - 1
        self.best_train_loss_ = self.history_["train_loss"][i]
        self.best_train_pr_auc_ = self.history_["train_pr_auc"][i]
        self.best_val_pr_auc_ = self.history_["val_pr_auc"][i]
        return self

    def predict_proba(self, X) -> np.ndarray:
        p, _ = forward(self.params_, np.asarray(X, dtype=float))
        return np.column_stack([1 - p, p])

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def summary(self) -> dict:
        changes = {k: float(np.sqrt(np.mean((self.params_[k] - self.init_params_[k]) ** 2)))
                   for k in self.params_}
        return {
            "layers": self.sizes_,
            "parameters": n_parameters(self.params_),
            "trainable_parameters": self.n_trainable_parameters_,
            "trainable_keys": list(self.trainable_),
            "init_source": self.init_source_,
            "weight_change_rms": {k: round(v, 6) for k, v in changes.items()},
            "config": {k: (list(v) if isinstance(v, tuple) else v)
                       for k, v in self.config.items()},
            "optimizer_class": self.optimizer_,
            "best_epoch": self.best_epoch_,
            "stopped_epoch": self.stopped_epoch_,
            "updates": self.n_updates_,
            "train_seconds": self.train_seconds_,
            "best_train_loss": round(float(self.best_train_loss_), 4),
            "best_val_loss": round(float(self.best_val_loss_), 4),
            "best_train_pr_auc": round(float(self.best_train_pr_auc_), 4),
            "best_val_pr_auc": round(float(self.best_val_pr_auc_), 4),
        }


def score(y_true, prob, threshold: float = 0.5) -> dict:
    """Metrics chosen for an imbalanced positive class: PR-AUC first, ROC second."""
    y_true = np.asarray(y_true).ravel()
    prob = np.asarray(prob).ravel()
    pred = (prob >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "pr_auc": round(float(average_precision_score(y_true, prob)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, prob)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(prob, 1e-12, 1 - 1e-12))), 4),
        "brier": round(float(np.mean((prob - y_true) ** 2)), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(float((pred == y_true).mean()), 4),
        "threshold": threshold,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def best_f1_threshold(y_true, prob) -> tuple[float, dict]:
    """Pick the operating threshold on validation only; never on test."""
    candidates = np.unique(np.round(np.asarray(prob), 4))
    best = (0.5, -1.0)
    for t in candidates:
        f1 = score(y_true, prob, float(t))["f1"]
        if f1 > best[1]:
            best = (float(t), f1)
    return best[0], score(y_true, prob, best[0])


# ------------------------------------------------------------------------- bundle
class SavedModel:
    """Minimal scorer rebuilt from a saved bundle; no training code needed."""

    def __init__(self, params: dict, preprocessor, meta: dict):
        self.params_ = params
        self.preprocessor = preprocessor
        self.meta = meta

    def predict_proba(self, frame):
        from nn import forward

        X = self.preprocessor.transform(frame)
        p, _ = forward(self.params_, X)
        return np.column_stack([1 - p, p])

    def predict(self, frame, threshold: float | None = None):
        t = self.meta["threshold"] if threshold is None else threshold
        return (self.predict_proba(frame)[:, 1] >= t).astype(int)


def save_bundle(path, model, preprocessor, threshold: float, extra: dict | None = None):
    """Weights in `.npz`, preprocessing state and config in the same file as JSON."""
    import json

    meta = {
        "sizes": model.sizes_,
        "config": model.summary()["config"],
        "preprocessor": preprocessor.state(),
        "threshold": threshold,
        "trained_on": {"n_rows": int(getattr(model, "n_train_", 0))},
        "best_epoch": model.best_epoch_,
        "updates": model.n_updates_,
        **(extra or {}),
    }
    arrays = {f"param_{k}": v for k, v in model.params_.items()}
    np.savez(path, meta=np.array(json.dumps(meta)), **arrays)
    return meta


def load_bundle(path):
    import json

    from preprocess import TabularPreprocessor

    blob = np.load(path, allow_pickle=False)
    meta = json.loads(str(blob["meta"]))
    params = {k.replace("param_", "", 1): blob[k] for k in blob.files if k != "meta"}
    pre = TabularPreprocessor.from_state(meta["preprocessor"])
    return SavedModel(params, pre, meta)
