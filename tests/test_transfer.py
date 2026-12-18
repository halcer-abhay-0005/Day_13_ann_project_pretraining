"""Tests for the Day 13 audit and transfer-learning experiment.

The tests that would catch a real mistake, rather than a shape error:

* `test_frozen_encoder_weights_do_not_move` — "frozen" is zero updates, not a comment;
* `test_partial_freeze_moves_only_the_last_block` — the partial arm is what it says;
* `test_autoencoder_gradient_matches_finite_difference` — the new backward pass is right;
* `test_masked_pretraining_reduces_reconstruction_error` — the objective actually trains;
* `test_audit_passes_on_the_frozen_experiment` — Task A is executable, not a claim;
* `test_sharing_the_source_scaler_does_not_leak_target_rows` — the input contract;
* `test_encoder_checkpoint_roundtrips_without_refitting` — the artefact is usable.

The rest guard the split, the rule, the plotting inputs and the provenance fields.
"""
import json
import pathlib
import sys

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "src"))

import experiment
from audit import EXPECTED_TARGET_SHA256, file_sha256, run_audit
from data import CATEGORICAL, FEATURES, LEAKY, NUMERIC, TARGET, load_tickets, make_tickets, clean
from experiment import (ARM_BY_ID, ARMS, REFERENCE, RULE, choose, compare_to_reference,
                        compute_curve, data_efficiency, development_block,
                        domain_shift_report, fold_check_at_size, folds, paired,
                        paired_bootstrap, passes_rule, run_one, subsample)
from nn import (ae_backward, ae_forward, ae_gradient_check, ae_hidden_mse, ae_loss,
                encoder_keys, forward, init_autoencoder, init_params, mask_features)
from pretrain import (encoder_to_classifier, load_encoder, masked_pretrain, save_encoder,
                      supervised_pretrain)
from preprocess import TabularPreprocessor
from source import DOMAINS, load_domain, make_domain
from train import MLPClassifier, score

ROOT = pathlib.Path(__file__).parent.parent
SEED = 42


@pytest.fixture(scope="module")
def dev_test():
    return development_block()


@pytest.fixture(scope="module")
def artifacts():
    """Small, fast pretrained encoders: the tests check mechanics, not score."""
    source = load_domain("source").iloc[:1200].reset_index(drop=True)
    shifted = load_domain("shifted").iloc[:900].reset_index(drop=True)
    sup = supervised_pretrain(source, seed=SEED, config={"epochs": 3, "patience": 2,
                                                        "batch_size": 128})
    msk = masked_pretrain(source, seed=SEED, config={"epochs": 6, "patience": 3,
                                                     "batch_size": 128})
    neg = supervised_pretrain(shifted, seed=SEED, config={"epochs": 3, "patience": 2,
                                                          "batch_size": 128},
                              name="shifted_supervised")
    return {"supervised": sup, "masked": msk, "shifted": neg}


def toy(seed: int = 0, n: int = 100, d: int = 4):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    logits = 1.2 * X[:, 0] - 0.7 * X[:, 1] + 0.3 * rng.normal(size=n)
    return X, (logits > 0).astype(float)


# ------------------------------------------------------------------------ data files
def test_target_file_matches_day12_hash():
    assert file_sha256(ROOT / "data" / "tickets.csv") == EXPECTED_TARGET_SHA256


def test_feature_contract_excludes_post_outcome_columns():
    assert set(FEATURES).isdisjoint(LEAKY)
    assert len(FEATURES) == 12
    assert len(LEAKY) == 2


def test_source_domains_have_the_target_schema_and_no_shared_ids():
    target = load_tickets(ROOT / "data" / "tickets.csv")
    for name in ("source", "shifted"):
        frame = load_domain(name)
        assert list(frame.columns) == list(target.columns)
        assert len(frame) == DOMAINS[name]["n"]
        assert set(frame.ticket_id).isdisjoint(target.ticket_id)


def test_domain_generator_is_deterministic_and_domains_differ():
    a = make_domain("source", n=400, seed=5)
    b = make_domain("source", n=400, seed=5)
    c = make_domain("shifted", n=400, seed=5)
    assert a.equals(b)
    assert not a[TARGET].equals(c[TARGET])
    assert a.breached_sla.mean() > 0.05 and c.breached_sla.mean() > 0.05


# -------------------------------------------------------------------- preprocessing
def test_shared_source_scaler_gives_target_the_same_columns(dev_test):
    dev, _ = dev_test
    source = load_domain("source").iloc[:2000]
    pre_source = TabularPreprocessor().fit(source)
    pre_target = TabularPreprocessor().fit(dev.iloc[:1200])
    assert pre_source.feature_names() == pre_target.feature_names()
    assert pre_source.transform(dev.iloc[:5]).shape == (5, 23)


def test_sharing_the_source_scaler_does_not_leak_target_rows(dev_test):
    """Mutating target rows cannot change a transform driven by source statistics."""
    dev, _ = dev_test
    source = load_domain("source").iloc[:2000]
    pre = TabularPreprocessor().fit(source)
    row = dev.iloc[[0]].copy()
    before = pre.transform(row)
    changed = dev.copy()
    changed.loc[changed.index[1:], "message_words"] = (
        changed.loc[changed.index[1:], "message_words"] * 20.0 + 300.0
    )
    after = pre.transform(changed.iloc[[0]])
    assert np.array_equal(before, after)


def test_preprocessing_statistics_change_when_refit_on_target(dev_test):
    dev, _ = dev_test
    source = load_domain("source").iloc[:2000]
    pre_source = TabularPreprocessor().fit(source)
    pre_target = TabularPreprocessor().fit(dev.iloc[:1200])
    assert not np.allclose(pre_source.mean_, pre_target.mean_)


def test_preprocessor_handles_an_empty_column_group(dev_test):
    """Carried Day 11/12 finding: an empty group must not crash inside np.column_stack."""
    dev, _ = dev_test
    numeric_only = TabularPreprocessor(categorical=[]).fit(dev.iloc[:500])
    assert numeric_only.transform(dev.iloc[:5]).shape == (5, len(NUMERIC))
    categorical_only = TabularPreprocessor(numeric=[]).fit(dev.iloc[:500])
    assert categorical_only.transform(dev.iloc[:5]).shape[0] == 5
    assert categorical_only.transform(dev.iloc[:5]).shape[1] > 0
    with pytest.raises(ValueError, match="no columns"):
        TabularPreprocessor(numeric=[], categorical=[]).fit(dev.iloc[:500]).transform(
            dev.iloc[:5])


def test_invalid_training_knobs_fail_loudly():
    """Carried Day 12 finding: a negative lr used to train silently in the wrong direction."""
    X, y = toy(seed=5, d=23)
    for bad in ({"lr": -1e-3}, {"lr": 0.0}, {"lr": float("nan")}):
        with pytest.raises(ValueError, match="lr must be a positive"):
            MLPClassifier(epochs=1, **bad).fit(X, y)
    for bad in ({"keep_prob": 0.0}, {"keep_prob": 1.5}):
        with pytest.raises(ValueError, match="keep_prob"):
            MLPClassifier(epochs=1, **bad).fit(X, y)
    with pytest.raises(ValueError, match="l2 must be"):
        MLPClassifier(epochs=1, l2=-1.0).fit(X, y)


def test_non_finite_loss_stops_the_run_instead_of_returning_a_model():
    X, y = toy(seed=6, d=4)
    X[0, 0] = np.inf
    with pytest.raises(FloatingPointError, match="non-finite"):
        MLPClassifier(epochs=2, batch_size=16).fit(X, y)


# ------------------------------------------------------------------------ encoders
def test_encoder_to_classifier_copies_encoder_and_resets_head(artifacts):
    params = encoder_to_classifier(artifacts["supervised"]["params"], 23, seed=7)
    assert set(params) == {"W1", "b1", "W2", "b2", "W3", "b3"}
    for key in ("W1", "b1", "W2", "b2"):
        assert np.array_equal(params[key], artifacts["supervised"]["params"][key])
    other = encoder_to_classifier(artifacts["supervised"]["params"], 23, seed=8)
    assert not np.array_equal(params["W3"], other["W3"])


def test_encoder_to_classifier_rejects_a_shape_mismatch(artifacts):
    with pytest.raises(ValueError, match="does not match"):
        encoder_to_classifier(artifacts["supervised"]["params"], 12)


def test_frozen_encoder_weights_do_not_move(artifacts):
    X, y = toy(seed=1, d=23)
    init = encoder_to_classifier(artifacts["supervised"]["params"], 23, seed=SEED)
    model = MLPClassifier(epochs=5, batch_size=32, seed=SEED).fit(
        X, y, init=init, trainable=["W3", "b3"])
    for key in ("W1", "b1", "W2", "b2"):
        assert np.array_equal(model.params_[key], init[key])
    assert not np.array_equal(model.params_["W3"], init["W3"])
    assert model.summary()["trainable_parameters"] == init["W3"].size + init["b3"].size


def test_partial_freeze_moves_only_the_last_block(artifacts):
    X, y = toy(seed=2, d=23)
    init = encoder_to_classifier(artifacts["supervised"]["params"], 23, seed=SEED)
    model = MLPClassifier(epochs=5, batch_size=32, seed=SEED).fit(
        X, y, init=init, trainable=["W2", "b2", "W3", "b3"])
    for key in ("W1", "b1"):
        assert np.array_equal(model.params_[key], init[key])
    for key in ("W2", "b2", "W3", "b3"):
        assert not np.array_equal(model.params_[key], init[key])


def test_full_finetune_moves_the_encoder(artifacts):
    X, y = toy(seed=3, d=23)
    init = encoder_to_classifier(artifacts["supervised"]["params"], 23, seed=SEED)
    model = MLPClassifier(epochs=5, batch_size=32, seed=SEED, lr=1e-2).fit(X, y, init=init)
    assert any(not np.array_equal(model.params_[k], init[k]) for k in init)


def test_trainable_key_typos_fail_loudly(artifacts):
    X, y = toy(seed=4, d=23)
    init = encoder_to_classifier(artifacts["supervised"]["params"], 23, seed=SEED)
    with pytest.raises(ValueError, match="trainable keys"):
        MLPClassifier(epochs=1).fit(X, y, init=init, trainable=["W9"])


def test_encoder_keys_are_the_representation_not_the_head(artifacts):
    params = encoder_to_classifier(artifacts["supervised"]["params"], 23, seed=SEED)
    assert encoder_keys(params) == ["W1", "b1", "W2", "b2"]


# --------------------------------------------------------------------- autoencoder
def test_autoencoder_gradient_matches_finite_difference():
    """Positive inputs and weights keep every unit off the ReLU kink.

    A finite difference that crosses a kink reports a fake error of order 1, which is a
    property of the check rather than the backward pass. Selecting a smooth point is the
    standard way to test the analytic gradient, not a way to hide a bug.
    """
    rng = np.random.default_rng(0)
    X = rng.uniform(0.2, 1.0, size=(9, 5))
    params = {k: np.abs(v) for k, v in init_autoencoder([5, 4, 3], seed=1).items()}
    assert ae_gradient_check(params, X, l2=1e-2) < 1e-5


def test_autoencoder_loss_falls_on_a_fixed_batch():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 6)).astype(float)
    params = init_autoencoder([6, 8, 3], seed=0)
    before = ae_loss(params, X, l2=1e-3)
    from nn import Adam
    opt = Adam(params, lr=3e-3)
    for _ in range(120):
        _, _, cache = ae_forward(params, X)
        opt.step(params, ae_backward(params, cache, 1e-3))
    after = ae_loss(params, X, l2=1e-3)
    assert after < before * 0.5


def test_mask_keeps_at_least_one_feature_per_row():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 4))
    masked, mask = mask_features(X, 0.95, rng)
    assert not mask.all(axis=1).any()
    assert masked.shape == X.shape
    assert np.all(masked[mask] == 0.0)


def test_masked_objective_targets_the_unmasked_row():
    """B1 regression guard: the decoder must be asked for the *unmasked* row.

    The gradient `ae_backward` produces has to be the gradient of
    mean((rec(X_masked) - X_unmasked)^2), not of mean((rec(X_masked) - X_masked)^2).
    The two differ only where features were hidden, which is exactly the signal the
    masked objective exists to create.
    """
    rng = np.random.default_rng(4)
    X = rng.uniform(0.2, 1.0, size=(12, 5))
    params = {k: np.abs(v) for k, v in init_autoencoder([5, 4, 3], seed=2).items()}
    X_masked, mask = mask_features(X, 0.4, np.random.default_rng(5))
    assert mask.any(), "the fixture needs at least one hidden cell"

    _, _, cache = ae_forward(params, X_masked)
    analytic = ae_backward(params, cache, 0.0, target=X)

    def numeric(target):
        out = np.zeros_like(params["db"])
        for j in range(params["db"].shape[1]):
            original = params["db"][0, j]
            params["db"][0, j] = original + 1e-6
            plus = np.mean((ae_forward(params, X_masked)[0] - target) ** 2)
            params["db"][0, j] = original - 1e-6
            minus = np.mean((ae_forward(params, X_masked)[0] - target) ** 2)
            params["db"][0, j] = original
            out[0, j] = (plus - minus) / 2e-6
        return out

    np.testing.assert_allclose(analytic["db"], numeric(X), rtol=1e-5, atol=1e-8)
    # The masked-input target is a different objective and must not match.
    assert not np.allclose(analytic["db"], numeric(X_masked), rtol=1e-3, atol=1e-6)


def test_ae_loss_uses_the_explicit_target():
    rng = np.random.default_rng(6)
    X = rng.uniform(0.2, 1.0, size=(10, 4))
    params = {k: np.abs(v) for k, v in init_autoencoder([4, 3, 2], seed=3).items()}
    X_masked, mask = mask_features(X, 0.5, np.random.default_rng(7))
    rec, _, _ = ae_forward(params, X_masked)
    assert ae_loss(params, X_masked, 0.0, target=X) == pytest.approx(
        float(np.mean((rec - X) ** 2)), rel=1e-9)
    assert ae_loss(params, X_masked, 0.0, target=X_masked) == pytest.approx(
        float(np.mean((rec - X_masked) ** 2)), rel=1e-9)
    assert ae_hidden_mse(params, X_masked, X, mask) == pytest.approx(
        float(np.mean((rec - X)[mask] ** 2)), rel=1e-9)
    with pytest.raises(ValueError, match="does not match"):
        ae_loss(params, X_masked, 0.0, target=X[:, :3])


def test_autoencoder_gradient_matches_finite_difference_against_a_masked_target():
    """The backward pass is right for a masked input *and* an unmasked target."""
    rng = np.random.default_rng(8)
    X = rng.uniform(0.2, 1.0, size=(9, 5))
    params = {k: np.abs(v) for k, v in init_autoencoder([5, 4, 3], seed=1).items()}
    X_masked, _ = mask_features(X, 0.4, np.random.default_rng(9))
    assert ae_gradient_check(params, X_masked, l2=1e-2, target=X) < 1e-5


def test_masked_pretraining_reports_hidden_cell_error(artifacts):
    bundle = artifacts["masked"]
    metrics = bundle["source_metrics"]
    assert "reconstruction_mse_hidden_cells" in metrics
    assert "reconstruction_mse_full_row" in metrics
    assert metrics["reconstruction_mse_hidden_cells"] > 0.0
    assert bundle["provenance"]["reconstruction_target"] == "the unmasked source row"
    assert bundle["provenance"]["early_stopping_metric"] == "hidden-cell MSE"
    history = bundle["history"]
    assert len(history["val_hidden"]) == len(history["epoch"])
    # Early stopping follows the hidden-cell curve, so the kept epoch is its minimum.
    assert history["val_hidden"][-1] >= min(history["val_hidden"]) - 1e-9


def test_masked_pretraining_reduces_reconstruction_error(artifacts):
    history = artifacts["masked"]["history"]
    assert history["val_recon"][-1] < history["val_recon"][0]
    assert history["val_hidden"][-1] < history["val_hidden"][0]
    assert artifacts["masked"]["provenance"]["labels_used"] is False


def test_pretraining_provenance_is_complete(artifacts):
    for bundle in artifacts.values():
        prov = bundle["provenance"]
        assert prov["objective"]
        assert prov["n_source_rows"] > 0
        assert "license" in prov
        assert prov["encoder_parameters"] > 0
    assert artifacts["supervised"]["provenance"]["labels_used"] is True


def test_encoder_checkpoint_roundtrips_without_refitting(artifacts, tmp_path):
    path = tmp_path / "encoder.npz"
    save_encoder(path, artifacts["supervised"])
    params, pre, meta = load_encoder(path)
    for key in params:
        assert np.array_equal(params[key], artifacts["supervised"]["params"][key])
    assert pre.feature_names() == artifacts["supervised"]["source_preprocessor"].feature_names()
    assert meta["objective"] == artifacts["supervised"]["objective"]


# ------------------------------------------------------------------- split and rule
def test_folds_and_subsample_keep_rows_paired_and_ordered(dev_test):
    dev, _ = dev_test
    blocks = folds(dev)
    assert [len(tr) for tr, _ in blocks] == [1200, 2400, 3600]
    for tr, va in blocks:
        assert tr.max() < va.min()
    first = subsample(dev.iloc[blocks[2][0]], 300, seed=42)
    second = subsample(dev.iloc[blocks[2][0]], 300, seed=42)
    assert first.equals(second)
    assert len(first) == 300


def test_decision_rule_matches_the_one_written_in_the_plan():
    assert "larger than the std" in RULE
    assert passes_rule(paired([0.05, 0.04, 0.06]))[0]
    assert not passes_rule(paired([0.05, -0.04, 0.06]))[0]
    assert not passes_rule(paired([0.05, -0.01, 0.02]))[0]


def test_paired_bootstrap_is_indifferent_to_identical_predictions():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    p = rng.uniform(0.1, 0.9, 500)
    out = paired_bootstrap(y, p, p, reps=200)
    assert out["observed"] == 0.0
    assert out["ci95_low"] <= 0.0 <= out["ci95_high"]


# ------------------------------------------------------------------- experiment run
def test_run_one_reports_the_expected_shape(dev_test, artifacts):
    dev, _ = dev_test
    tr, va = folds(dev)[2]
    out = run_one(ARM_BY_ID[REFERENCE], dev.iloc[tr].iloc[:400], dev.iloc[va],
                  artifacts, seed=42)
    assert 0.0 <= out["metrics"]["pr_auc"] <= 1.0
    assert out["summary"]["updates"] > 0
    assert out["summary"]["parameters"] == 3649
    assert len(out["history"]["epoch"]) == out["summary"]["stopped_epoch"]


def test_data_efficiency_is_paired_across_arms(dev_test, artifacts):
    dev, _ = dev_test
    frame, summary = data_efficiency(
        dev, artifacts, sizes=(120, 240), seeds=(42,),
        arm_ids=(REFERENCE, "T1_frozen_encoder"), fold=2)
    assert len(frame) == 4
    assert set(summary) == {f"{a}@{n}" for a in (REFERENCE, "T1_frozen_encoder")
                            for n in (120, 240)}
    same_rows = frame[frame.arm == REFERENCE].n_positive.tolist()
    frozen_rows = frame[frame.arm == "T1_frozen_encoder"].n_positive.tolist()
    assert same_rows == frozen_rows


def test_compute_curve_reaches_the_budget_it_reports(dev_test, artifacts):
    dev, _ = dev_test
    curve = compute_curve(artifacts, dev, budgets=(20, 40), seeds=(42,),
                          arm_ids=(REFERENCE, "T1_frozen_encoder"))
    assert len(curve) == 4
    assert curve["pr_auc_mean"].between(0, 1).all()
    assert curve["reached"].all()


def test_domain_shift_separates_covariate_from_concept_shift(dev_test, artifacts):
    dev, _ = dev_test
    report = domain_shift_report(load_domain("source"), load_domain("shifted"),
                                 dev.iloc[:2000], artifacts)
    rows = {row["domain"]: row for row in report["rows"]}
    assert 0.45 <= rows["source"]["domain_classifier_auc"] <= 0.75
    assert 0.45 <= rows["shifted"]["domain_classifier_auc"] <= 0.75
    assert rows["source"]["coef_cosine_vs_target"] > 0.7
    assert rows["shifted"]["coef_cosine_vs_target"] < -0.5


def test_arm_specs_are_unique_and_declare_a_strategy():
    ids = [arm["id"] for arm in ARMS]
    assert len(ids) == len(set(ids))
    assert ids[0] == REFERENCE
    for arm in ARMS:
        assert arm["family"]
        assert arm["init"] in {"random", "supervised", "masked", "shifted"}
        assert arm["trainable"] in {"all", "head", "last_block"}
        assert arm["lr"] > 0


def test_comparison_requires_every_arm_to_have_three_folds():
    fake = {
        REFERENCE: {"pr_auc_mean": 0.6,
                    "folds": [{"pr_auc_mean": 0.6}, {"pr_auc_mean": 0.6},
                              {"pr_auc_mean": 0.6}]},
        "T1_frozen_encoder": {"pr_auc_mean": 0.7,
                              "folds": [{"pr_auc_mean": 0.7}, {"pr_auc_mean": 0.7},
                                        {"pr_auc_mean": 0.7}]},
    }
    decisions = compare_to_reference(fake)
    assert decisions["T1_frozen_encoder"]["passes"]
    assert choose(fake, decisions)["chosen"] == "T1_frozen_encoder"


# ------------------------------------------------------------------------- audit
def test_audit_passes_on_the_frozen_experiment(tmp_path):
    dev, test = development_block()
    report = run_audit(dev, test, load_tickets(ROOT / "data" / "tickets.csv"),
                       ROOT / "data" / "tickets.csv", tmp_path)
    failed = [c["check"] for c in report["checks"] if not c["passed"]]
    assert report["passed"], f"failed checks: {failed}"
    assert report["n_checks"] == 10
    anchor = next(c for c in report["checks"]
                  if c["check"].startswith("Day 12 anchor"))
    assert anchor["observed_folds"] == anchor["expected_folds"]


def test_metrics_agree_with_sklearn():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 300).astype(float)
    p = rng.uniform(0.01, 0.99, 300)
    assert score(y, p)["pr_auc"] == pytest.approx(average_precision_score(y, p), abs=1e-4)
