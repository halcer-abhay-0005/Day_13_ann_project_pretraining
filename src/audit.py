"""Task A: audit the inherited Day 11/12 experiment before adding anything to it.

The audit is deliberately executable. Each check returns a boolean, a measured value and
the command that reproduces it, so "verified" is a result in `results/audit.json` rather
than a sentence in a README.

What is being verified:

1. the frozen target file is byte-identical to the one Day 12 recorded;
2. the chronological split and the three expanding folds are what the reports say;
3. the two post-outcome columns are excluded from the model input, and including them
   would have inflated the score (the leakage probe);
4. preprocessing statistics are learned from training rows only, and `transform` is pure;
5. the metrics in this repo agree with scikit-learn's definitions;
6. the Day 12 anchor reproduces its recorded fold scores from a fresh process;
7. the same seed twice gives identical weights, and a checkpoint round-trip gives
   identical probabilities.
"""
from __future__ import annotations

import hashlib
import json
import pathlib

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from data import (FEATURES, LEAKY, NUMERIC, TARGET, clean, describe, load_tickets,
                  make_tickets, split_time_ordered)
from experiment import folds
from preprocess import TabularPreprocessor
from train import MLPClassifier, load_bundle, save_bundle, score

EXPECTED_TARGET_SHA256 = "62968dc22201fe2a39032c36013b89dd58e6b93a1712a65cb87ad476033eb74d"
DAY12_ANCHOR = {
    "config": {
        "hidden": (64, 32), "optimizer": "adam", "lr": 1e-3, "batch_size": 128,
        "epochs": 120, "l2": 1e-2, "keep_prob": 1.0, "shuffle": True,
        "patience": 12, "min_delta": 1e-5, "early_stopping": True, "seed": 42,
    },
    "folds": [0.6285, 0.7159, 0.6645],
    "mean": 0.6696,
    "std": 0.0439,
    "source": "Day 12 results/results.json, D0_anchor, seeds 42/43/44 folded into the "
              "seed-42 row of the 11-variant table",
}


def file_sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_target_file(path: pathlib.Path) -> dict:
    digest = file_sha256(path)
    raw = load_tickets(path)
    return {
        "check": "target file matches Day 12",
        "passed": bool(digest == EXPECTED_TARGET_SHA256),
        "sha256": digest,
        "expected_sha256": EXPECTED_TARGET_SHA256,
        "rows": int(len(raw)),
        "describe": describe(raw),
        "note": "byte hash, not a row count: a regenerated file with the same shape "
                "would still fail this check",
    }


def check_generator_reproduces(raw: pd.DataFrame) -> dict:
    """The saved file should contain what the checked-in generator produces today.

    Row order is compared through `created_at` and the full content, not through
    `ticket_id`, because eight rows share a minute and pandas' default unstable sort
    assigns their ids differently on a fresh run. That tie is recorded rather than
    hidden: it is exactly why the project freezes the CSV and records its hash instead of
    regenerating data at the start of every experiment.
    """
    regenerated = clean(make_tickets())
    same_shape = regenerated.shape == raw.shape
    content_columns = [c for c in raw.columns if c != "ticket_id"]
    a = raw[content_columns].sort_values(content_columns, kind="mergesort").reset_index(drop=True)
    b = (regenerated[content_columns].sort_values(content_columns, kind="mergesort")
         .reset_index(drop=True))
    same_content = a.equals(b)
    same_labels = bool(sorted(regenerated[TARGET].tolist()) == sorted(raw[TARGET].tolist()))
    id_diffs = int((regenerated.ticket_id.to_numpy() != raw.ticket_id.to_numpy()).sum())
    return {
        "check": "generator reproduces the frozen file's content",
        "passed": bool(same_shape and same_content and same_labels),
        "same_shape": bool(same_shape),
        "same_content_excluding_ticket_id": bool(same_content),
        "same_labels": same_labels,
        "ticket_id_differences": id_diffs,
        "note": ("frozen CSV + sha256 is the contract; the generator is content-identical "
                 "but not byte-identical because of timestamp ties" if id_diffs else
                 "generator is byte-identical on this machine"),
    }


def check_split(dev: pd.DataFrame, test: pd.DataFrame) -> dict:
    chronological = bool(dev.created_at.max() < test.created_at.min())
    disjoint = bool(set(dev.ticket_id).isdisjoint(test.ticket_id))
    return {
        "check": "chronological development/test split",
        "passed": bool(len(dev) == 4800 and len(test) == 1200 and chronological and disjoint),
        "dev_rows": int(len(dev)),
        "test_rows": int(len(test)),
        "dev_end": str(dev.created_at.max()),
        "test_start": str(test.created_at.min()),
        "chronological": chronological,
        "disjoint_ids": disjoint,
        "test_breach_rate": round(float(test[TARGET].mean()), 4),
        "dev_breach_rate": round(float(dev[TARGET].mean()), 4),
    }


def check_folds(dev: pd.DataFrame) -> dict:
    blocks = []
    ok = True
    for k, (tr, va) in enumerate(folds(dev)):
        if set(tr) & set(va) or tr.max() >= va.min():
            ok = False
        blocks.append({
            "fold": k,
            "n_train": int(len(tr)),
            "n_val": int(len(va)),
            "train_rows": [int(tr.min()), int(tr.max())],
            "val_rows": [int(va.min()), int(va.max())],
            "val_start": str(dev.iloc[va].created_at.min()),
            "val_end": str(dev.iloc[va].created_at.max()),
        })
    sizes = [b["n_train"] for b in blocks]
    expected = [1200, 2400, 3600]
    return {
        "check": "three expanding chronological folds",
        "passed": bool(ok and sizes == expected and len(blocks) == 3),
        "folds": blocks,
        "expected_train_sizes": expected,
    }


def check_leakage_columns() -> dict:
    overlap = sorted(set(FEATURES) & set(LEAKY))
    return {
        "check": "post-outcome columns excluded from the input",
        "passed": len(overlap) == 0,
        "features": FEATURES,
        "leaky": LEAKY,
        "overlap": overlap,
    }


def check_leakage_probe(dev: pd.DataFrame) -> dict:
    """A logistic model with the leaky columns vs without, same folds and scaler."""
    from sklearn.linear_model import LogisticRegression

    honest_scores, leaky_scores = [], []
    for tr, va in folds(dev):
        train, val = dev.iloc[tr], dev.iloc[va]
        for columns, numeric, bucket in (
            (FEATURES, NUMERIC, honest_scores),
            (FEATURES + LEAKY, NUMERIC + LEAKY, leaky_scores),
        ):
            pre = TabularPreprocessor(numeric=numeric).fit(train[columns])
            model = LogisticRegression(alpha=1.0, max_iter=3000, random_state=42)
            model.fit(pre.transform(train[columns]), train[TARGET].to_numpy())
            prob = model.predict_proba(pre.transform(val[columns]))[:, 1]
            bucket.append(float(average_precision_score(val[TARGET], prob)))
    delta = np.array(leaky_scores) - np.array(honest_scores)
    return {
        "check": "leakage probe inflates the score (so the exclusion matters)",
        "passed": bool(delta.mean() > 0.15),
        "honest_pr_auc_mean": round(float(np.mean(honest_scores)), 4),
        "leaky_pr_auc_mean": round(float(np.mean(leaky_scores)), 4),
        "honest_folds": [round(x, 4) for x in honest_scores],
        "leaky_folds": [round(x, 4) for x in leaky_scores],
        "inflation_mean": round(float(delta.mean()), 4),
        "columns_added": LEAKY,
        "note": "the probe is a diagnostic, not a model candidate",
    }


def check_preprocessing(dev: pd.DataFrame) -> dict:
    """Fit on training rows; perturbing later rows must not change a transformed row."""
    tr, va = folds(dev)[1]
    train, val = dev.iloc[tr], dev.iloc[va]
    pre = TabularPreprocessor().fit(train[FEATURES])
    before = pre.transform(val.iloc[[0]][FEATURES])

    perturbed = val.copy()
    for column in NUMERIC:
        perturbed.loc[perturbed.index[1:], column] = (
            perturbed.loc[perturbed.index[1:], column] * 10.0 + 7.0
        )
    after = pre.transform(perturbed.iloc[[0]][FEATURES])

    twice = pre.transform(val.iloc[[0]][FEATURES])
    refit = TabularPreprocessor().fit(pd.concat([train, val])[FEATURES])
    different_stats = not np.allclose(refit.mean_, pre.mean_)

    return {
        "check": "preprocessing is fitted on training rows only and transform is pure",
        "passed": bool(np.array_equal(before, after) and np.array_equal(before, twice)
                       and different_stats),
        "row_unchanged_when_later_rows_perturbed": bool(np.array_equal(before, after)),
        "transform_deterministic": bool(np.array_equal(before, twice)),
        "refit_on_more_rows_changes_statistics": bool(different_stats),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
    }


def check_metrics() -> dict:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400).astype(float)
    prob = rng.uniform(0.01, 0.99, 400)
    out = score(y, prob)
    return {
        "check": "hand-written metrics agree with scikit-learn",
        "passed": bool(
            abs(out["pr_auc"] - average_precision_score(y, prob)) < 1e-4
            and abs(out["roc_auc"] - roc_auc_score(y, prob)) < 1e-4
            and abs(out["log_loss"] - log_loss(y, np.clip(prob, 1e-12, 1 - 1e-12))) < 1e-4
        ),
        "pr_auc": out["pr_auc"],
        "roc_auc": out["roc_auc"],
        "log_loss": out["log_loss"],
    }


def reproduce_day12_anchor(dev: pd.DataFrame) -> dict:
    """Retrain Day 12's selected configuration from scratch on all three folds."""
    scores = []
    histories = []
    for k, (tr, va) in enumerate(folds(dev)):
        train, val = dev.iloc[tr], dev.iloc[va]
        pre = TabularPreprocessor().fit(train[FEATURES])
        model = MLPClassifier(**DAY12_ANCHOR["config"]).fit(
            pre.transform(train[FEATURES]), train[TARGET].to_numpy(),
            pre.transform(val[FEATURES]), val[TARGET].to_numpy(),
        )
        result = score(val[TARGET], model.predict_proba(pre.transform(val[FEATURES]))[:, 1])
        scores.append(result["pr_auc"])
        histories.append({"fold": k, "pr_auc": result["pr_auc"],
                          "best_epoch": model.best_epoch_,
                          "updates": model.n_updates_,
                          "seconds": model.train_seconds_})
    mean = float(np.mean(scores))
    std = float(np.std(scores, ddof=1))
    matches_folds = all(abs(a - b) < 1e-4 for a, b in zip(scores, DAY12_ANCHOR["folds"]))
    return {
        "check": "Day 12 anchor reproduces its recorded fold scores",
        "passed": bool(matches_folds and abs(mean - DAY12_ANCHOR["mean"]) < 1e-4),
        "config": {k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in DAY12_ANCHOR["config"].items()},
        "expected_folds": DAY12_ANCHOR["folds"],
        "observed_folds": [round(x, 4) for x in scores],
        "expected_mean": DAY12_ANCHOR["mean"],
        "observed_mean": round(mean, 4),
        "observed_std": round(std, 4),
        "per_fold": histories,
    }


def check_reproducibility(dev: pd.DataFrame, tmp_dir: pathlib.Path) -> dict:
    """Same seed twice, plus a checkpoint round-trip on the final fold."""
    tr, va = folds(dev)[2]
    train, val = dev.iloc[tr], dev.iloc[va]
    pre = TabularPreprocessor().fit(train[FEATURES])
    Xtr, Xva = pre.transform(train[FEATURES]), pre.transform(val[FEATURES])
    ytr, yva = train[TARGET].to_numpy(), val[TARGET].to_numpy()
    config = {"epochs": 20, "seed": 42}

    first = MLPClassifier(**config).fit(Xtr, ytr, Xva, yva)
    second = MLPClassifier(**config).fit(Xtr, ytr, Xva, yva)
    identical = all(np.array_equal(first.params_[k], second.params_[k]) for k in first.params_)
    max_diff = float(np.max(np.abs(first.predict_proba(Xva) - second.predict_proba(Xva))))

    path = tmp_dir / "audit_checkpoint.npz"
    save_bundle(path, first, pre, threshold=0.5, extra={"purpose": "audit"})
    restored = load_bundle(path)
    roundtrip_diff = float(np.max(np.abs(
        restored.predict_proba(val[FEATURES])[:, 1] - first.predict_proba(Xva)[:, 1])))

    return {
        "check": "same seed is identical and the checkpoint round-trips exactly",
        "passed": bool(identical and max_diff == 0.0 and roundtrip_diff == 0.0),
        "parameters_identical": bool(identical),
        "max_probability_difference": max_diff,
        "checkpoint_roundtrip_difference": roundtrip_diff,
        "best_epochs": [first.best_epoch_, second.best_epoch_],
        "updates": [first.n_updates_, second.n_updates_],
    }


def run_audit(dev: pd.DataFrame, test: pd.DataFrame, raw: pd.DataFrame,
              path: pathlib.Path, tmp_dir: pathlib.Path) -> dict:
    checks = [
        check_target_file(path),
        check_generator_reproduces(raw),
        check_split(dev, test),
        check_folds(dev),
        check_leakage_columns(),
        check_leakage_probe(dev),
        check_preprocessing(dev),
        check_metrics(),
        reproduce_day12_anchor(dev),
        check_reproducibility(dev, tmp_dir),
    ]
    return {
        "passed": all(bool(c["passed"]) for c in checks),
        "n_checks": len(checks),
        "n_passed": int(sum(bool(c["passed"]) for c in checks)),
        "checks": checks,
        "environment_note": "run inside the Day 13 virtualenv; versions in results.json",
        "reference": "Day 12 results/results.json and Day 11 results/results.json",
    }


if __name__ == "__main__":
    import tempfile

    from experiment import development_block

    dev, test = development_block()
    raw = load_tickets()
    results = pathlib.Path(__file__).resolve().parent.parent / "results"
    results.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        report = run_audit(dev, test, raw, pathlib.Path("data/tickets.csv"), pathlib.Path(tmp))
    (results / "audit.json").write_text(json.dumps(report, indent=2))
    for check in report["checks"]:
        print(f"{'PASS' if check['passed'] else 'FAIL'}  {check['check']}")
    print(f"\n{report['n_passed']}/{report['n_checks']} checks passed")
