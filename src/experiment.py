"""The transfer-learning experiment: arms, folds, data-efficiency and domain-shift checks.

Design decisions that the report defends:

* One target split, inherited unchanged from Day 11/12: development = first 4,800 rows,
  test = last 1,200. Three expanding folds over development.
* One frozen preprocessing state per arm. Transfer arms use the source-fitted scaler that
  ships with the pretrained encoder; the scratch baseline uses the same source-fitted
  scaler, so input space is held constant. `S0t_scratch_target_scaler` is the control that
  shows whether that choice is doing the work.
* Three downstream seeds (42/43/44) for every arm, averaged inside each fold before the
  paired comparison. The pretrained artefacts are fixed across those seeds, because in
  deployment there is one checkpoint, not three.
* The decision rule is the one used on Day 11/12, unchanged: a mean paired gain is only
  claimed if it is larger than the spread of the fold deltas and positive in at least two
  of three folds.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, cross_val_score

from data import FEATURES, TARGET, load_tickets, split_time_ordered
from preprocess import TabularPreprocessor
from pretrain import encoder_to_classifier
from train import MLPClassifier, score

SEEDS = (42, 43, 44)
N_SPLITS = 3
DEV_ROWS = 4800

# Shared downstream budget. Batch 64 rather than Day 12's 128 so that the smallest
# training set (120 rows) still gets two updates per epoch instead of one.
BASE_CONFIG = {
    "hidden": (64, 32),
    "optimizer": "adam",
    "batch_size": 64,
    "epochs": 80,
    "l2": 1e-2,
    "keep_prob": 1.0,
    "patience": 12,
    "min_delta": 1e-5,
    "early_stopping": True,
    "shuffle": True,
}

ARMS = [
    {
        "id": "S0_scratch",
        "family": "baseline",
        "init": "random",
        "pre": "source",
        "lr": 1e-3,
        "trainable": "all",
        "change": "random init, same budget as every transfer arm",
    },
    {
        "id": "S0t_scratch_target_scaler",
        "family": "control",
        "init": "random",
        "pre": "target",
        "lr": 1e-3,
        "trainable": "all",
        "change": "scratch, but scaler fitted on target training rows",
    },
    {
        "id": "T1_frozen_encoder",
        "family": "feature extraction",
        "init": "supervised",
        "pre": "source",
        "lr": 3e-3,
        "trainable": "head",
        "change": "encoder frozen, new linear head trained",
    },
    {
        "id": "T2_unfreeze_last_block",
        "family": "partial fine-tune",
        "init": "supervised",
        "pre": "source",
        "lr": 1e-3,
        "trainable": "last_block",
        "change": "first hidden layer frozen, second layer and head trained",
    },
    {
        "id": "T3_finetune_all",
        "family": "full fine-tune",
        "init": "supervised",
        "pre": "source",
        "lr": 3e-4,
        "trainable": "all",
        "change": "all layers, lower learning rate",
    },
    {
        "id": "T4_ssl_finetune_all",
        "family": "self-supervised + fine-tune",
        "init": "masked",
        "pre": "source",
        "lr": 3e-4,
        "trainable": "all",
        "change": "masked-reconstruction encoder, all layers fine-tuned",
    },
    {
        "id": "N1_shifted_finetune_all",
        "family": "wrong-concept stress test",
        "init": "shifted",
        "pre": "source",
        "lr": 3e-4,
        "trainable": "all",
        "change": "encoder from the inverted-risk domain, all layers fine-tuned",
    },
    {
        "id": "N2_shifted_frozen_encoder",
        "family": "wrong-concept stress test (frozen)",
        "init": "shifted",
        "pre": "source",
        "lr": 3e-3,
        "trainable": "head",
        "change": "inverted-risk encoder frozen, new head trained",
    },
]

ARM_BY_ID = {arm["id"]: arm for arm in ARMS}
REFERENCE = "S0_scratch"

RULE = (
    "mean paired PR-AUC gain over the scratch baseline is larger than the std of the "
    "three fold deltas, and the gain is positive in >= 2/3 folds"
)


def folds(dev: pd.DataFrame, n_splits: int = N_SPLITS):
    return list(TimeSeriesSplit(n_splits=n_splits).split(dev))


def development_block() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = load_tickets()
    dev, _, test = split_time_ordered(raw, val_frac=0.0, test_frac=0.2)
    if len(dev) != DEV_ROWS:
        raise AssertionError(f"expected {DEV_ROWS} development rows, found {len(dev)}")
    return dev, test


def trainable_keys(kind: str, params: dict) -> list[str] | None:
    if kind == "all":
        return None
    if kind == "head":
        return ["W3", "b3"]
    if kind == "last_block":
        return ["W2", "b2", "W3", "b3"]
    raise ValueError(f"unknown trainable spec {kind!r}")


def resolve_pre(arm: dict, train_frame: pd.DataFrame, artifacts: dict):
    if arm["pre"] == "target":
        return TabularPreprocessor().fit(train_frame)
    # One shared source-fitted scaler for every arm, including scratch. Holding the input
    # space constant is what makes the comparison about the weights and not the scaling.
    return artifacts["supervised"]["source_preprocessor"]


def resolve_init(arm: dict, artifacts: dict, seed: int, n_features: int):
    if arm["init"] == "random":
        return None
    return encoder_to_classifier(artifacts[arm["init"]]["params"], n_features, seed=seed)


def compact_history(history: dict) -> dict:
    keep = ("epoch", "train_loss", "val_loss", "train_pr_auc", "val_pr_auc",
            "updates_total", "seconds_total")
    return {k: history[k] for k in keep}


def run_one(arm: dict, train_frame: pd.DataFrame, val_frame: pd.DataFrame,
            artifacts: dict, seed: int, lr: float | None = None) -> dict:
    pre = resolve_pre(arm, train_frame, artifacts)
    Xtr, Xva = pre.transform(train_frame), pre.transform(val_frame)
    ytr, yva = train_frame[TARGET].to_numpy(), val_frame[TARGET].to_numpy()
    init = resolve_init(arm, artifacts, seed, Xtr.shape[1])
    cfg = {**BASE_CONFIG, "lr": arm["lr"] if lr is None else lr, "seed": seed}
    trainable = None if init is None else trainable_keys(arm["trainable"], init)
    model = MLPClassifier(**cfg).fit(Xtr, ytr, Xva, yva, init=init, trainable=trainable)
    prob = model.predict_proba(Xva)[:, 1]
    metrics = score(yva, prob)
    summary = model.summary()
    return {
        "arm": arm["id"],
        "seed": seed,
        "lr": cfg["lr"],
        "n_train": int(len(train_frame)),
        "n_val": int(len(val_frame)),
        "metrics": metrics,
        "summary": summary,
        "history": compact_history(model.history_),
        "prob": prob,
        "model": model,
        "preprocessor": pre,
    }


def cross_validate_arm(dev: pd.DataFrame, arm: dict, artifacts: dict,
                       seeds=SEEDS) -> dict:
    rows = []
    for fold, (tr, va) in enumerate(folds(dev)):
        train_frame, val_frame = dev.iloc[tr], dev.iloc[va]
        for seed in seeds:
            out = run_one(arm, train_frame, val_frame, artifacts, seed)
            out["fold"] = fold
            rows.append(out)
    per_fold = []
    for fold, (_, va) in enumerate(folds(dev)):
        fold_rows = [r for r in rows if r["fold"] == fold]
        scores = np.array([r["metrics"]["pr_auc"] for r in fold_rows])
        per_fold.append({
            "fold": fold,
            "n_train": int(len(dev.iloc[folds(dev)[fold][0]])),
            "n_val": int(len(va)),
            "pr_auc_mean": round(float(scores.mean()), 4),
            "pr_auc_seed_sd": round(float(scores.std(ddof=1)), 4),
            "pr_auc_by_seed": [round(float(s), 4) for s in scores],
            "roc_auc_mean": round(float(np.mean([r["metrics"]["roc_auc"] for r in fold_rows])), 4),
            "log_loss_mean": round(float(np.mean([r["metrics"]["log_loss"] for r in fold_rows])), 4),
            "updates_mean": int(round(np.mean([r["summary"]["updates"] for r in fold_rows]))),
            "seconds_mean": round(float(np.mean([r["summary"]["train_seconds"] for r in fold_rows])), 3),
            "best_epoch_mean": round(float(np.mean([r["summary"]["best_epoch"] for r in fold_rows])), 1),
            "trainable_parameters": fold_rows[0]["summary"]["trainable_parameters"],
            "weight_change_rms": fold_rows[0]["summary"]["weight_change_rms"],
        })
    fold_scores = np.array([f["pr_auc_mean"] for f in per_fold])
    return {
        "arm": arm["id"],
        "family": arm["family"],
        "change": arm["change"],
        "init": arm["init"],
        "trainable": arm["trainable"],
        "lr": arm["lr"],
        "seeds": list(seeds),
        "folds": per_fold,
        "pr_auc_mean": round(float(fold_scores.mean()), 4),
        "pr_auc_std": round(float(fold_scores.std(ddof=1)), 4),
        "roc_auc_mean": round(float(np.mean([f["roc_auc_mean"] for f in per_fold])), 4),
        "log_loss_mean": round(float(np.mean([f["log_loss_mean"] for f in per_fold])), 4),
        "updates_mean": int(round(np.mean([f["updates_mean"] for f in per_fold]))),
        "seconds_mean": round(float(np.mean([f["seconds_mean"] for f in per_fold])), 3),
        "seed_sd_mean": round(float(np.mean([f["pr_auc_seed_sd"] for f in per_fold])), 4),
        "runs": [{k: v for k, v in r.items() if k not in ("prob", "model", "preprocessor")}
                 for r in rows],
    }


def paired(delta) -> dict:
    delta = np.asarray(delta, dtype=float)
    return {
        "mean": round(float(delta.mean()), 4),
        "std": round(float(delta.std(ddof=1)) if len(delta) > 1 else 0.0, 4),
        "positive": int((delta > 0).sum()),
        "n": int(len(delta)),
        "per_fold": [round(float(x), 4) for x in delta],
    }


def passes_rule(stats: dict) -> tuple[bool, str]:
    if stats["mean"] > stats["std"] and stats["positive"] >= 2:
        return True, "gain clears the fold spread and wins >= 2/3 folds"
    if stats["mean"] <= stats["std"]:
        return False, "gain smaller than fold-to-fold spread"
    return False, f"negative in {stats['n'] - stats['positive']}/{stats['n']} folds"


def compare_to_reference(table: dict, reference: str = REFERENCE) -> dict:
    ref = table[reference]
    out = {}
    for arm_id, result in table.items():
        if arm_id == reference:
            out[arm_id] = {"vs_reference": None, "passes": None,
                           "reason": "reference"}
            continue
        deltas = [r["pr_auc_mean"] - f["pr_auc_mean"]
                  for r, f in zip(result["folds"], ref["folds"])]
        stats = paired(deltas)
        ok, reason = passes_rule(stats)
        out[arm_id] = {"vs_reference": stats, "passes": ok, "reason": reason}
    return out


def choose(table: dict, decisions: dict) -> dict:
    passing = [name for name, d in decisions.items()
               if d["passes"] and name != REFERENCE]
    ordered = sorted(passing, key=lambda n: table[n]["pr_auc_mean"], reverse=True)
    chosen = ordered[0] if ordered else REFERENCE
    return {
        "chosen": chosen,
        "passing": passing,
        "source": ("highest seed-averaged dev PR-AUC among arms that passed the rule"
                   if ordered else
                   "no transfer arm cleared the rule; scratch baseline retained"),
        "dev_pr_auc": table[chosen]["pr_auc_mean"],
    }


def subsample(frame: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Same rows for every arm at a given (fold, seed, n), so deltas stay paired."""
    if n > len(frame):
        raise ValueError(f"cannot draw {n} rows from {len(frame)}")
    if n == len(frame):
        return frame.reset_index(drop=True)
    return frame.sample(n=n, random_state=seed).sort_index().reset_index(drop=True)


def data_efficiency(dev: pd.DataFrame, artifacts: dict, sizes=(120, 250, 500, 1000, 2000, 3600),
                    arm_ids=("S0_scratch", "T1_frozen_encoder", "T2_unfreeze_last_block",
                             "T3_finetune_all", "T4_ssl_finetune_all",
                             "N1_shifted_finetune_all", "N2_shifted_frozen_encoder"),
                    seeds=SEEDS, fold: int = 2) -> tuple[pd.DataFrame, dict]:
    tr, va = folds(dev)[fold]
    train_frame, val_frame = dev.iloc[tr], dev.iloc[va]
    rows = []
    for n in sizes:
        for arm_id in arm_ids:
            arm = ARM_BY_ID[arm_id]
            for seed in seeds:
                sub = subsample(train_frame, n, seed)
                out = run_one(arm, sub, val_frame, artifacts, seed)
                rows.append({
                    "arm": arm_id, "n_train": n, "seed": seed,
                    "pr_auc": out["metrics"]["pr_auc"],
                    "roc_auc": out["metrics"]["roc_auc"],
                    "log_loss": out["metrics"]["log_loss"],
                    "updates": out["summary"]["updates"],
                    "best_epoch": out["summary"]["best_epoch"],
                    "seconds": out["summary"]["train_seconds"],
                    "n_positive": int(sub[TARGET].sum()),
                })
    frame = pd.DataFrame(rows)
    summary = {}
    for (arm_id, n), part in frame.groupby(["arm", "n_train"], sort=True):
        scores = part.set_index("seed")["pr_auc"]
        ref = frame[(frame.arm == REFERENCE) & (frame.n_train == n)].set_index("seed")["pr_auc"]
        deltas = (scores - ref).dropna()
        summary[f"{arm_id}@{n}"] = {
            "arm": arm_id,
            "n_train": int(n),
            "pr_auc_mean": round(float(scores.mean()), 4),
            "pr_auc_seed_sd": round(float(scores.std(ddof=1)), 4),
            "vs_scratch_mean": round(float(deltas.mean()), 4),
            "vs_scratch_seed_sd": round(float(deltas.std(ddof=1)), 4),
            "seeds_positive": int((deltas > 0).sum()),
            "n_positive_mean": round(float(part["n_positive"].mean()), 1),
            "updates_mean": int(round(part["updates"].mean())),
        }
    return frame, summary


def fold_check_at_size(dev: pd.DataFrame, artifacts: dict, n: int = 500,
                       arm_ids=("S0_scratch", "T1_frozen_encoder", "T2_unfreeze_last_block",
                                "T3_finetune_all", "T4_ssl_finetune_all",
                                "N1_shifted_finetune_all", "N2_shifted_frozen_encoder"),
                       seeds=SEEDS) -> dict:
    """Confirm the small-data direction on all three folds, not just fold 2."""
    results = {}
    for arm_id in arm_ids:
        arm = ARM_BY_ID[arm_id]
        fold_means = []
        for fold, (tr, va) in enumerate(folds(dev)):
            train_frame, val_frame = dev.iloc[tr], dev.iloc[va]
            scores = []
            for seed in seeds:
                sub = subsample(train_frame, n, seed)
                out = run_one(arm, sub, val_frame, artifacts, seed)
                scores.append(out["metrics"]["pr_auc"])
            fold_means.append(float(np.mean(scores)))
        results[arm_id] = [round(x, 4) for x in fold_means]
    deltas = {}
    ref = np.array(results[REFERENCE])
    for arm_id, values in results.items():
        if arm_id == REFERENCE:
            continue
        stats = paired(np.array(values) - ref)
        ok, reason = passes_rule(stats)
        deltas[arm_id] = {"vs_reference": stats, "passes": ok, "reason": reason}
    return {"n_train": n, "fold_means": results, "deltas": deltas}


def compute_curve(artifacts: dict, dev: pd.DataFrame,
                  budgets=(50, 100, 200, 400, 800, 1600),
                  arm_ids=("S0_scratch", "T1_frozen_encoder", "T2_unfreeze_last_block",
                           "T3_finetune_all", "T4_ssl_finetune_all",
                           "N1_shifted_finetune_all", "N2_shifted_frozen_encoder"),
                  seeds=SEEDS) -> pd.DataFrame:
    """Validation PR-AUC reached by a fixed number of parameter updates (fold 2)."""
    tr, va = folds(dev)[2]
    rows = []
    for arm_id in arm_ids:
        arm = ARM_BY_ID[arm_id]
        for seed in seeds:
            out = run_one(arm, dev.iloc[tr], dev.iloc[va], artifacts, seed)
            hist = out["history"]
            updates = np.array(hist["updates_total"])
            scores = np.array(hist["val_pr_auc"])
            for budget in budgets:
                idx = np.flatnonzero(updates >= budget)
                reached = bool(len(idx))
                value = float(scores[idx[0]]) if reached else np.nan
                rows.append({"arm": arm_id, "seed": seed, "budget": budget,
                             "val_pr_auc": value, "reached": reached})
    frame = pd.DataFrame(rows)
    summary = (frame.groupby(["arm", "budget"], as_index=False)
               .agg(pr_auc_mean=("val_pr_auc", "mean"),
                    pr_auc_seed_sd=("val_pr_auc", "std"),
                    reached=("reached", "all")))
    summary["pr_auc_mean"] = summary["pr_auc_mean"].round(4)
    summary["pr_auc_seed_sd"] = summary["pr_auc_seed_sd"].round(4)
    return summary


def lr_sensitivity(dev: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """One fold, two families, two or three learning rates: is the LR choice the story?"""
    tr, va = folds(dev)[2]
    rows = []
    for arm_id, grid in (("T1_frozen_encoder", (1e-3, 3e-3, 1e-2)),
                         ("T3_finetune_all", (1e-4, 3e-4, 1e-3))):
        arm = ARM_BY_ID[arm_id]
        for lr in grid:
            out = run_one(arm, dev.iloc[tr], dev.iloc[va], artifacts, 42, lr=lr)
            rows.append({"arm": arm_id, "lr": lr,
                         "pr_auc": out["metrics"]["pr_auc"],
                         "best_epoch": out["summary"]["best_epoch"],
                         "updates": out["summary"]["updates"],
                         "seconds": out["summary"]["train_seconds"]})
    return pd.DataFrame(rows)


def domain_shift_report(source: pd.DataFrame, shifted: pd.DataFrame, target: pd.DataFrame,
                       artifacts: dict) -> dict:
    """Quantify covariate shift and concept shift separately.

    Covariate shift: can a classifier tell which domain a row came from, using only the
    23 model inputs? AUC 0.5 means indistinguishable, 1.0 means a domain tag is written
    all over the features.

    Concept shift: fit the same logistic model in each domain and compare the direction
    of its coefficient vector. Cosine near 1 means the risk story is the same, near 0 or
    negative means the same inputs point at different labels.
    """
    pre = artifacts["supervised"]["source_preprocessor"]
    rng = np.random.default_rng(0)
    rows = []
    details = {}
    for name, frame in (("source", source), ("shifted", shifted)):
        n = min(len(frame), len(target))
        a = frame.sample(n=n, random_state=0)
        b = target.sample(n=n, random_state=0)
        X = np.vstack([pre.transform(a), pre.transform(b)])
        y = np.r_[np.zeros(n), np.ones(n)]
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        auc = float(np.mean(cross_val_score(
            LogisticRegression(alpha=1.0, max_iter=3000), X, y, cv=cv,
            scoring="roc_auc")))

        # Standardised mean difference per input column, on the shared feature space.
        ma, mb = pre.transform(a), pre.transform(b)
        pooled = np.sqrt((ma.var(axis=0, ddof=1) + mb.var(axis=0, ddof=1)) / 2.0)
        smd = (ma.mean(axis=0) - mb.mean(axis=0)) / np.where(pooled > 0, pooled, 1.0)
        top = np.argsort(-np.abs(smd))[:5]
        names = pre.feature_names()
        top_rows = [{"feature": names[i], "smd": round(float(smd[i]), 3)} for i in top]

        model = LogisticRegression(alpha=1.0, max_iter=3000, random_state=0)
        model.fit(pre.transform(frame), frame[TARGET].to_numpy())
        model_t = LogisticRegression(alpha=1.0, max_iter=3000, random_state=0)
        model_t.fit(pre.transform(target), target[TARGET].to_numpy())
        coef_a = np.asarray(model.coef_).ravel()
        coef_t = np.asarray(model_t.coef_).ravel()
        cosine = float(coef_a @ coef_t / (np.linalg.norm(coef_a) * np.linalg.norm(coef_t)))
        corr = float(np.corrcoef(coef_a, coef_t)[0, 1])
        rows.append({
            "domain": name,
            "rows": int(len(frame)),
            "label_rate": round(float(frame[TARGET].mean()), 4),
            "target_label_rate": round(float(target[TARGET].mean()), 4),
            "domain_classifier_auc": round(auc, 4),
            "coef_cosine_vs_target": round(cosine, 4),
            "coef_correlation_vs_target": round(corr, 4),
            "largest_standardised_mean_differences": top_rows,
        })
        details[name] = {"domain_classifier_auc": round(auc, 4),
                         "top_smd": top_rows,
                         "coef_cosine": round(cosine, 4)}
    return {"rows": rows, "details": details,
            "note": ("AUC measures covariate shift only. The shifted domain is built to "
                     "share the target's input distribution and base rate, so its AUC "
                     "should sit near 0.5 while its coefficient cosine should sit near "
                     "-1. That is why a covariate-shift check alone is not a transfer "
                     "risk assessment.")}


def paired_bootstrap(y_true, prob_ref, prob_new, reps: int = 2000, seed: int = 2026) -> dict:
    """Paired row bootstrap for the test-set AP difference (same method as Day 11)."""
    y_true = np.asarray(y_true).ravel()
    prob_ref = np.asarray(prob_ref).ravel()
    prob_new = np.asarray(prob_new).ravel()
    n = len(y_true)
    rng = np.random.default_rng(seed)
    observed = average_precision_score(y_true, prob_new) - average_precision_score(y_true, prob_ref)
    draws = []
    while len(draws) < reps:
        idx = rng.integers(0, n, size=n)
        if y_true[idx].sum() == 0:
            continue
        draws.append(average_precision_score(y_true[idx], prob_new[idx])
                     - average_precision_score(y_true[idx], prob_ref[idx]))
    draws = np.asarray(draws)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "observed": round(float(observed), 4),
        "ci95_low": round(float(low), 4),
        "ci95_high": round(float(high), 4),
        "share_below_zero": round(float((draws <= 0).mean()), 4),
        "reps": reps,
        "seed": seed,
    }
