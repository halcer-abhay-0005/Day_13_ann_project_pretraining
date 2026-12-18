"""A two-hidden-layer MLP in plain NumPy, plus the masked autoencoder used on Day 13.

The classifier is Day 11's network, carried over through Day 12 unchanged. Day 13 adds
two things without touching the verified forward/backward code:

* `encoder_keys` / `head_keys`, so "freeze the encoder and train a new head" is a
  property of the parameter names rather than a second model class;
* a small masked autoencoder (`ae_forward`, `ae_backward`, `ae_loss`) used for
  self-supervised pretraining on unlabelled source rows. It shares the MLP idea but has
  its own reconstruction head and MSE loss, because a sigmoid output would be wrong for
  continuous, standardised inputs.

Architecture (binary classification):

    X (m, d) -> Z1 = X W1 + b1 -> A1 = relu(Z1)    (m, h1)
             -> Z2 = A1 W2 + b2 -> A2 = relu(Z2)   (m, h2)
             -> Z3 = A2 W3 + b3 -> p = sigmoid(Z3) (m, 1)

Loss is binary cross-entropy computed from probabilities (clipped away from 0 and 1 so
the logarithm stays finite), plus an L2 penalty on the weights (biases are not penalised,
which is the usual convention).
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- init
def init_params(sizes, seed: int = 0) -> dict:
    """He-normal weights for the ReLU layers, Xavier for the sigmoid output.

    He scaling (sqrt(2/fan_in)) keeps the variance of activations roughly constant
    through ReLU layers; the output layer only needs a gentle scale because the
    sigmoid saturates.
    """
    rng = np.random.default_rng(seed)
    params = {}
    n_layers = len(sizes) - 1
    for layer in range(1, n_layers + 1):
        fan_in, fan_out = sizes[layer - 1], sizes[layer]
        gain = 2.0 if layer < n_layers else 1.0
        params[f"W{layer}"] = rng.normal(0.0, np.sqrt(gain / fan_in), (fan_in, fan_out))
        params[f"b{layer}"] = np.zeros((1, fan_out))
    return params


def n_parameters(params: dict) -> int:
    return int(sum(v.size for v in params.values()))


def encoder_keys(params: dict) -> list[str]:
    """Keys that make up the representation (everything except the classifier head)."""
    return [k for k in params if k.startswith(("W1", "b1", "W2", "b2"))]


def head_keys(params: dict) -> list[str]:
    return [k for k in params if k not in encoder_keys(params)]


def clone_params(params: dict) -> dict:
    return {k: np.array(v, copy=True) for k, v in params.items()}


# ------------------------------------------------------------------------ forward
def forward(params: dict, X: np.ndarray, keep_prob: float = 1.0, rng=None):
    """Return (probabilities, cache). `keep_prob < 1` applies inverted dropout."""
    m = X.shape[0]
    cache = {"X": X, "drop": [], "keep_prob": keep_prob}
    A = X
    n_layers = len(params) // 2
    for layer in range(1, n_layers):
        Z = A @ params[f"W{layer}"] + params[f"b{layer}"]
        assert Z.shape == (m, params[f"W{layer}"].shape[1]), f"layer {layer} shape"
        A = np.maximum(Z, 0.0)
        cache[f"Z{layer}"] = Z
        if keep_prob < 1.0:
            if rng is None:
                raise ValueError("dropout needs a rng")
            mask = (rng.random(A.shape) < keep_prob) / keep_prob
            A = A * mask
            cache["drop"].append(mask)
        else:
            cache["drop"].append(None)
        cache[f"A{layer}"] = A

    Z_out = A @ params[f"W{n_layers}"] + params[f"b{n_layers}"]
    assert Z_out.shape == (m, 1), "output layer must produce one logit per row"
    p = 1.0 / (1.0 + np.exp(-Z_out))
    cache[f"A{n_layers}"] = A
    cache["Z_out"] = Z_out
    cache["p"] = p.ravel()
    return p.ravel(), cache


def bce_loss(p: np.ndarray, y: np.ndarray) -> float:
    """Mean binary cross-entropy from probabilities, clipped to stay finite."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def l2_penalty(params: dict, l2: float) -> float:
    if l2 <= 0:
        return 0.0
    n_layers = len(params) // 2
    return float(0.5 * l2 * sum(np.sum(params[f"W{i}"] ** 2) for i in range(1, n_layers + 1)))


def loss_from_params(params: dict, X, y, l2: float = 0.0) -> float:
    """Total loss; used by the gradient check so both branches take identical input."""
    p, _ = forward(params, X)
    return bce_loss(p, y) + l2_penalty(params, l2)


# ----------------------------------------------------------------------- backward
def backward(params: dict, cache: dict, y: np.ndarray, l2: float = 0.0) -> dict:
    """Gradients of the total loss with respect to every parameter."""
    X = cache["X"]
    m = X.shape[0]
    n_layers = len(params) // 2
    grads = {}

    dZ = ((cache["p"] - y) / m).reshape(-1, 1)

    A_prev = cache[f"A{n_layers}"]
    grads[f"W{n_layers}"] = A_prev.T @ dZ + l2 * params[f"W{n_layers}"]
    grads[f"b{n_layers}"] = dZ.sum(axis=0, keepdims=True)
    dA = dZ @ params[f"W{n_layers}"].T

    for layer in range(n_layers - 1, 0, -1):
        mask = cache["drop"][layer - 1]
        if mask is not None:
            dA = dA * mask
        dZ = dA * (cache[f"Z{layer}"] > 0).astype(float)
        A_prev = X if layer == 1 else cache[f"A{layer - 1}"]
        grads[f"W{layer}"] = A_prev.T @ dZ + l2 * params[f"W{layer}"]
        grads[f"b{layer}"] = dZ.sum(axis=0, keepdims=True)
        dA = dZ @ params[f"W{layer}"].T

    return grads


# ----------------------------------------------------------------------- gradient
def gradient_check(params: dict, X, y, l2: float = 0.0, eps: float = 1e-6) -> dict:
    """Central-difference comparison of every analytic gradient entry.

    Returns the worst relative error per parameter plus the global maximum. Values
    around 1e-7 to 1e-9 mean the analytic gradient is right to machine precision.
    """
    _, cache = forward(params, X)
    analytic = backward(params, cache, np.asarray(y, dtype=float), l2)
    report, worst = {}, 0.0
    for key, value in params.items():
        numeric = np.zeros_like(value)
        it = np.nditer(value, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            original = value[idx]
            value[idx] = original + eps
            plus = loss_from_params(params, X, y, l2)
            value[idx] = original - eps
            minus = loss_from_params(params, X, y, l2)
            value[idx] = original
            numeric[idx] = (plus - minus) / (2 * eps)
            it.iternext()
        denom = np.maximum(1e-8, np.abs(numeric) + np.abs(analytic[key]))
        rel = float(np.max(np.abs(numeric - analytic[key]) / denom))
        report[key] = rel
        worst = max(worst, rel)
    report["max_relative_error"] = worst
    return report


# -------------------------------------------------------------------- optimisers
class SGD:
    """Plain gradient descent, and the momentum variant, in one class.

    PyTorch's convention is followed for the buffer so the two implementations agree
    step for step: `buf = momentum*buf + grad`, then either `buf` moves the weights
    (classic momentum) or `grad + momentum*buf` does (Nesterov).

    With `momentum=0` this is exactly `params -= lr * grads`, which is the hand-checked
    reference the tests compare against.
    """

    def __init__(self, params: dict, lr: float = 0.1, momentum: float = 0.0,
                 nesterov: bool = False):
        self.lr = lr
        self.momentum = momentum
        self.nesterov = nesterov
        self.buf = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict, grads: dict, lr: float | None = None):
        lr = self.lr if lr is None else lr
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        for key in params:
            if self.momentum == 0.0:
                update = grads[key]
            else:
                self.buf[key] = self.momentum * self.buf[key] + grads[key]
                update = (grads[key] + self.momentum * self.buf[key]
                          if self.nesterov else self.buf[key])
            params[key] -= lr * update
        return params


class Adam:
    """Adaptive moment estimation; the exponential-moving-average idea of RMSProp
    with a momentum term on top. States live outside the parameter dict."""

    def __init__(self, params: dict, lr: float = 1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict, lr: float | None = None):
        lr = self.lr if lr is None else lr
        self.t += 1
        for key in params:
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grads[key]
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * grads[key] ** 2
            m_hat = self.m[key] / (1 - self.beta1 ** self.t)
            v_hat = self.v[key] / (1 - self.beta2 ** self.t)
            params[key] -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
        return params


# ------------------------------------------------------------------ optimiser factory
def make_optimizer(params: dict, kind: str, lr: float, momentum: float = 0.9):
    """One place where a config string becomes an optimiser.

    Keeping this in the network module (rather than in the training loop) means the
    experiment table and the tests both name optimisers the same way, so a typo fails
    loudly here instead of silently training the default.
    """
    kind = kind.lower()
    if kind == "adam":
        return Adam(params, lr=lr)
    if kind == "sgd":
        return SGD(params, lr=lr, momentum=0.0)
    if kind == "momentum":
        return SGD(params, lr=lr, momentum=momentum)
    raise ValueError(f"unknown optimiser {kind!r}; expected adam, sgd or momentum")


# ------------------------------------------------------- masked autoencoder (Day 13)
def init_autoencoder(sizes, seed: int = 0) -> dict:
    """Encoder `sizes[:-1]`, linear decoder back to `sizes[0]`.

    The decoder is thrown away after pretraining. Its only job is to force the 32-dim
    bottleneck to keep enough information about the input to reconstruct it, which is the
    pressure that makes the representation useful when labels are absent.
    """
    rng = np.random.default_rng(seed)
    d = sizes[0]
    h1, h2 = sizes[1], sizes[2]
    return {
        "e1": rng.normal(0.0, np.sqrt(2.0 / d), (d, h1)),
        "eb1": np.zeros((1, h1)),
        "e2": rng.normal(0.0, np.sqrt(2.0 / h1), (h1, h2)),
        "eb2": np.zeros((1, h2)),
        "dW": rng.normal(0.0, np.sqrt(1.0 / h2), (h2, d)),
        "db": np.zeros((1, d)),
    }


def ae_forward(params: dict, X: np.ndarray):
    Z1 = X @ params["e1"] + params["eb1"]
    A1 = np.maximum(Z1, 0.0)
    Z2 = A1 @ params["e2"] + params["eb2"]
    code = np.maximum(Z2, 0.0)
    rec = code @ params["dW"] + params["db"]
    cache = {"X": X, "Z1": Z1, "A1": A1, "Z2": Z2, "code": code, "rec": rec}
    return rec, code, cache


def ae_target(X: np.ndarray, target: np.ndarray | None) -> np.ndarray:
    """Resolve what the decoder is asked to reproduce.

    For a masked autoencoder the input `X` passed to `ae_forward` has zeros where
    features were hidden, so `X` can only be the target for an *unmasked* autoencoder.
    Every masked call must pass the unmasked rows explicitly; defaulting to `X` there
    silently turns the objective into "copy the visible input", which never asks the
    network to predict a hidden value.
    """
    want = X if target is None else np.asarray(target, dtype=float)
    if want.shape != X.shape:
        raise ValueError(f"reconstruction target shape {want.shape} does not match "
                         f"masked input shape {X.shape}")
    return want


def ae_loss(params: dict, X: np.ndarray, l2: float = 0.0,
            target: np.ndarray | None = None) -> float:
    """Mean squared reconstruction error plus weight decay on the two weight matrices.

    `target` is the row the decoder should reproduce. Pass the unmasked rows when `X`
    is masked; see `ae_target`.
    """
    want = ae_target(X, target)
    rec, _, _ = ae_forward(params, X)
    mse = float(np.mean((rec - want) ** 2))
    penalty = 0.5 * l2 * (float(np.sum(params["e1"] ** 2)) + float(np.sum(params["e2"] ** 2))
                          + float(np.sum(params["dW"] ** 2)))
    return mse + penalty


def ae_hidden_mse(params: dict, X_masked: np.ndarray, target: np.ndarray,
                  mask: np.ndarray) -> float:
    """Reconstruction MSE over the hidden cells only.

    Full-row MSE on a masked input is dominated by copying the visible features, so it
    cannot distinguish a working masked autoencoder from one that has learned the
    identity on the cells it can see. This is the number that measures the objective.
    """
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise ValueError("hidden-cell MSE needs at least one masked cell")
    rec, _, _ = ae_forward(params, X_masked)
    return float(np.mean((rec - np.asarray(target, dtype=float))[mask] ** 2))


def ae_backward(params: dict, cache: dict, l2: float = 0.0,
                target: np.ndarray | None = None) -> dict:
    X = cache["X"]
    want = ae_target(X, target)
    m, d = X.shape
    dRec = 2.0 * (cache["rec"] - want) / (m * d)
    grads = {"dW": cache["code"].T @ dRec + l2 * params["dW"],
             "db": dRec.sum(axis=0, keepdims=True)}
    dCode = dRec @ params["dW"].T
    dZ2 = dCode * (cache["Z2"] > 0).astype(float)
    grads["e2"] = cache["A1"].T @ dZ2 + l2 * params["e2"]
    grads["eb2"] = dZ2.sum(axis=0, keepdims=True)
    dA1 = dZ2 @ params["e2"].T
    dZ1 = dA1 * (cache["Z1"] > 0).astype(float)
    grads["e1"] = X.T @ dZ1 + l2 * params["e1"]
    grads["eb1"] = dZ1.sum(axis=0, keepdims=True)
    return grads


def mask_features(X: np.ndarray, fraction: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Zero a random subset of standardised features (zero is the column mean).

    At least one feature per row is kept: masking every input would ask the model to
    predict the mean from nothing, which adds noise without adding learning signal.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError("mask fraction must be in [0, 1)")
    if fraction == 0.0:
        return X.copy(), np.zeros_like(X, dtype=bool)
    mask = rng.random(X.shape) < fraction
    all_masked = mask.all(axis=1)
    if all_masked.any():
        keep = rng.integers(0, X.shape[1], size=int(all_masked.sum()))
        mask[np.flatnonzero(all_masked), keep] = False
    return np.where(mask, 0.0, X), mask


def ae_gradient_check(params: dict, X, l2: float = 0.0, eps: float = 1e-6,
                      target: np.ndarray | None = None) -> float:
    """Worst relative error across the autoencoder's parameters."""
    _, _, cache = ae_forward(params, X)
    analytic = ae_backward(params, cache, l2, target=target)
    worst = 0.0
    for key, value in params.items():
        numeric = np.zeros_like(value)
        it = np.nditer(value, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            original = value[idx]
            value[idx] = original + eps
            plus = ae_loss(params, X, l2, target=target)
            value[idx] = original - eps
            minus = ae_loss(params, X, l2, target=target)
            value[idx] = original
            numeric[idx] = (plus - minus) / (2 * eps)
            it.iternext()
        denom = np.maximum(1e-8, np.abs(numeric) + np.abs(analytic[key]))
        worst = max(worst, float(np.max(np.abs(numeric - analytic[key]) / denom)))
    return worst

