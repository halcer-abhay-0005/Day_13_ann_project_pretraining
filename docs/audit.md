# Task A — audit of the inherited ANN experiment

The brief for Task A is to verify the split, the preprocessing, the metrics and the
reproducibility of the existing experiment before adding a transfer-learning arm to it. The
audit is a script, not a paragraph: `src/audit.py` runs ten checks against the frozen files
and writes `results/audit.json`. At the time of writing, **10/10 pass**.

```
.venv/bin/python src/audit.py
```

## What was checked, and what it returned

| # | Check | Result | Evidence |
|---|---|---|---|
| 1 | Target file is byte-identical to Day 12 | pass | sha256 `62968dc22201fe2a39032c36013b89dd58e6b93a1712a65cb87ad476033eb74d` |
| 2 | Checked-in generator reproduces the file's content | pass | 6,000 rows, same labels, same values; 8 ticket ids differ because of timestamp ties |
| 3 | Chronological development/test split | pass | dev 4,800 rows ending 2026-09-27 12:21; test 1,200 rows starting 2026-09-27 13:02; no shared ids |
| 4 | Three expanding chronological folds | pass | train 1,200 / 2,400 / 3,600; validate the next 1,200 each; disjoint and ordered |
| 5 | Post-outcome columns excluded from the input | pass | `FEATURES` ∩ `LEAKY` = ∅ |
| 6 | Leakage probe shows the exclusion matters | pass | logistic PR-AUC 0.6290 honest vs 0.9842 with the two post-outcome columns |
| 7 | Preprocessing fitted on training rows only, `transform` pure | pass | perturbing later rows does not change a transformed row; refitting on more rows changes the statistics |
| 8 | Metrics agree with scikit-learn | pass | PR-AUC, ROC-AUC and log-loss within 1e-4 on a 400-row fixture |
| 9 | Day 12 anchor reproduces its recorded folds | pass | 0.6285 / 0.7159 / 0.6645, mean 0.6696, std 0.0439 — exact to four decimals |
| 10 | Same seed identical; checkpoint round-trip identical | pass | max probability difference 0.0 in both directions |

## The three findings worth reading

### 1. The anchor is reproduced exactly, not approximately

The Day 12 selected configuration (MLP 23-64-32-1, Adam `lr=1e-3`, batch 128, L2 `1e-2`,
patience 12, max 120 epochs, seed 42) retrained from a fresh process on all three folds
returns **0.6285 / 0.7159 / 0.6645**. That is the number printed in Day 12's table, fold for
fold. It matters because it proves the copied data, preprocessing and training loop still
define the same experiment. If the anchor had been "within ±0.01", every delta in the Day 13
table would carry an extra, unmeasured offset.

The per-fold stopping points are 99, 83 and 61 epochs with 1,110, 1,805 and 2,117 updates.
Those are the same update counts Day 12 recorded, which is a stronger check than the score:
the optimisation path is the same, not just its endpoint.

### 2. The leakage probe is still worth the two excluded columns

| Model | Fold 0 | Fold 1 | Fold 2 | Mean |
|---|---|---|---|---|
| Logistic, honest features | 0.5946 | 0.6748 | 0.6176 | 0.6290 |
| Logistic, plus `first_response_minutes`, `resolution_hours` | 0.9839 | 0.9803 | 0.9884 | **0.9842** |

The inflation is +0.3551 PR-AUC. The two columns are filled in after the ticket resolves, so
they are not available at prediction time. The audit keeps them in the CSV on purpose — the
probe is the evidence that the exclusion is load-bearing — and a test asserts
`set(FEATURES).isdisjoint(LEAKY)`.

### 3. The generator is content-identical but not byte-identical

Eight rows share a `created_at` minute. `make_tickets` assigns `ticket_id` before sorting,
and `clean` re-sorts with pandas' default unstable sort, so a fresh regeneration assigns the
tied ids in a different order. The content (all 17 columns except the id) is identical, and
the labels match as a multiset.

I am recording this rather than fixing it, for two reasons. First, it is a genuine audit
finding: "the generator reproduces the data" is a weaker claim than "the frozen file is
reproducible", and the project relies on the latter. Second, changing the sort now would
change the frozen file and break the Day 11/12 comparison for a cosmetic reason. The right
fix, if the generator were the contract, is a stable sort on `(created_at, ticket_id)`
before writing; the right fix for this project is to keep the hash.

## Preprocessing audit

The check is stronger than "the code calls `fit` on train":

- Fit on fold 1's 2,400 training rows, then transform a validation row. The result is
  identical whether or not the remaining validation rows are perturbed by `x*10+7`.
- Transform the same row twice: identical, so `transform` has no hidden randomness.
- Refit on train + validation: the learned means and standard deviations change, which
  proves the statistics are actually learned from the frame passed to `fit`.
- The source-fitted scaler used by the transfer arms is fitted on 27,000 *source* rows, so
  no target row — training, validation or test — can influence it. A separate test mutates
  target rows and confirms the transform is unchanged.

## What the audit does not cover

- The sealed test block. The audit deliberately does not score it; that happens once, at the
  end, for a pre-registered two-arm comparison.
- External validity. The data is synthetic, from one generator, and the audit can only
  verify internal consistency, not that a real support desk behaves this way.
- The choice of metric. PR-AUC is appropriate for a 19% positive class, but the audit checks
  that the implementation matches scikit-learn's definition, not that PR-AUC is the right
  business metric. A cost matrix would be a different decision.
- Bit-identical results on another machine. The audit runs on macOS arm64 with the pinned
  versions in `requirements.txt`; a different BLAS can move the last bits and flip an
  early-stopping epoch. The frozen folds, configs and seed protocol are what survive that
  move.

## Audit artefacts

- `results/audit.json` — the full report, including per-fold anchor rows and leakage values.
- `tests/test_transfer.py::test_audit_passes_on_the_frozen_experiment` — the same ten checks
  in the test suite, so a regression fails CI rather than a review.
- `evidence/test_output.txt` — the recorded pytest output.
