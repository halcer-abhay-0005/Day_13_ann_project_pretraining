# Response to the Day 13 code review (17 December 2026)

Verdict under review: **CODE FAIL — 1 blocker (B1, P1), 7 nonblocking (P2)**.
Every item below is answered against the code at the re-run commit. `results/results.json`
records that commit by script (`git_commit()`), so the numbers in the tables were produced
from the tree described here, not hand-edited afterwards.

## B1 (P1) — masked pretraining reconstructed the masked input

**Status: fixed.**
`src/nn.py`, `src/pretrain.py`.

`ae_backward`, `ae_loss` and `ae_gradient_check` now take an explicit `target`, and `ae_target`
raises on a shape mismatch instead of silently falling back to `cache["X"]`. The default
`target=None` still means "the input is the target", which is only correct for an unmasked
autoencoder; the docstring says so. `masked_pretrain` passes the unmasked batch:

```python
_, _, cache = ae_forward(params, xb_masked)
grads = ae_backward(params, cache, cfg["l2"], target=xb)   # xb, not xb_masked
```

Evaluation now reports two numbers, and early stopping follows the one the objective claims
to improve:

| Metric | Value |
|---|---|
| Hidden-cell MSE (source validation) | **0.654** |
| Full-row MSE (source validation) | **0.143** |
| Early-stopping metric | hidden-cell MSE |

0.654 is the number the review predicted from its independent reimplementation (0.65); the
old 0.035 was the error against a row of zeros in the hidden cells.

The rerun gives T4 = 0.6477 against the reviewer's 0.6488 for the same correction. The
residual 0.0011 is the early-stopping criterion: this implementation stops on hidden-cell
MSE, and the review's reimplementation kept the original full-row criterion. It is well
inside the arm's seed sd (0.0028), so it is not a discrepancy to chase, but it is the
reason the two numbers are not identical.

**Acceptance conditions:**

- Reviewer test `test_masked_objective_targets_the_unmasked_row`: the developer guard is
  `tests/test_transfer.py::test_masked_objective_targets_the_unmasked_row`, which pins the
  decoder-bias gradient to `mean((rec(X_masked) - X)^2)` and asserts the masked-input target
  is a different objective.
- A developer test asserts the target is the unmasked row: same test, plus
  `test_ae_loss_uses_the_explicit_target` and
  `test_autoencoder_gradient_matches_finite_difference_against_a_masked_target`.
- Hidden-cell MSE is reported: `source_metrics.reconstruction_mse_hidden_cells` in
  `results/results.json`, and `test_masked_pretraining_reports_hidden_cell_error` guards the
  field.
- SSL claims match the rerun: README, `docs/study_notes.md`, `docs/model_card.md`,
  `docs/experiment_plan.md` (H4) and `DAILY_REPORT.md` are updated.

**Downstream effect (rerun, 3 folds × 3 seeds):**

| Quantity | Before | After |
|---|---|---|
| T4 dev PR-AUC | 0.6310 | **0.6477** |
| T4 vs scratch | -0.0427 ±0.0077 | **-0.0260 ±0.0078** |
| Folds positive | 0/3 | 0/3 |
| Rule | fail | fail |
| 500-row three-fold check | +0.0058 (2/3, failed) | **+0.0130 (3/3, passed)** |

The direction survives; the size and the explanation change. The arm is now below scratch at
120 and 2,000–3,600 rows and above it at 250–1,000 rows. The headline (supervised partial
fine-tune +0.0428, selected) and the sealed-block result (+0.0160, CI [-0.0057, +0.0378]) are
unchanged, as are all other arms.

## P2 items

| ID | Finding | Response |
|---|---|---|
| I1 | Compute curve counts fine-tuning updates only | The README now states the pretraining cost on the axis's own terms (4,028 updates for the supervised encoder, 6,360 for the masked one) and labels the claim "given an existing checkpoint". |
| I2 | Headline numbers are fold-2 only, unlabelled | The opening paragraph now says "fold 2, three seeds averaged — the three-fold check follows below", and the data-efficiency and compute sections already carry the fold-2 qualifier. |
| I3 | Test look uses one seed per arm | Added to the limitations: the bootstrap resamples rows, not seeds, so the interval is a lower bound on the uncertainty; scratch seed sd 0.008 is half the observed +0.016. |
| I4 | `results.json` hand-edited for the commit hash | Fixed structurally: the code was committed first (`fdd1cf7`), then the pipeline ran from that tree, so `provenance.code.git_commit` is script-generated. |
| I5 | Mixed learning rates across arms | Unchanged and still stated. The LR sweep covers T1 and T3; T2 and scratch are matched at 1e-3, so the headline comparison is LR-matched. Sweeping T2 on the same grid is listed in `docs/experiment_plan.md` as next work. |
| I6 | `nn.py` docstring says BCE is "computed from logits" | Corrected: the docstring now says BCE is computed from clipped probabilities, which is what `bce_loss` does. |
| I7 | Empty column group crashes preprocessing | `TabularPreprocessor._raw` skips empty groups and raises a named `ValueError` only when both groups are empty. Test: `test_preprocessor_handles_an_empty_column_group`. |
| I8 | No lr/`keep_prob` validation, no divergence guard | `MLPClassifier._validate_config` rejects a non-positive or non-finite lr, `keep_prob` outside (0, 1], bad batch/epochs and negative L2; `fit` raises `FloatingPointError` on a non-finite loss or gradient norm. Tests: `test_invalid_training_knobs_fail_loudly`, `test_non_finite_loss_stops_the_run_instead_of_returning_a_model`. |

## Evidence

- `evidence/test_output.txt` — 38 passed.
- `evidence/run_output.txt` — exit 0, audit 10/10, 206.5 s, all five JSON result files
  written by that run.
- `results/results.json` — provenance, hashes, environment, configs and the rerun numbers.

## What I would still change

The P2 findings do not change the conclusion, but two of them bound it more tightly than
before: the SSL arm is a weak version of self-supervision on 23 standardised columns (hidden-
cell MSE 0.654 against a 1.0 mean-predictor baseline), and the test look cannot separate a
real +0.016 from seed noise. Both are now stated as limits rather than absorbed into the
headline.
