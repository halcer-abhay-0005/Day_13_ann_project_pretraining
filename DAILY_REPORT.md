# Day 13 daily report - ann project pretraining transfer learning

- **Developer:** Abhay Gour
- **Assignment:** Day 13 daily report - ann project pretraining transfer learning
- **Date:** 2026-12-17
- **Repository URL:** https://github.com/halcer-abhay-0005/Day_13_ann_project_pretraining.git
- **Latest commit hash:** `4db4f7d`
- **Pull Request:** N/A — no pull request created

**Topics learned**

How pretraining, fine-tuning and inference differ as activities rather than stages; what a
representation actually is in a 23-column tabular model; feature extraction versus partial
and full fine-tuning; covariate, label and concept shift as separate problems; how to audit
an inherited experiment (split, preprocessing, metrics, leakage, reproducibility); and what
a model card and provenance chain need to contain before a model can leave a notebook.

**What I can explain without notes**

- The difference between pretraining (source objective, large data, produces an encoder),
  fine-tuning (target labels, small data, produces a task model) and inference (no labels,
  forward pass only). The pretraining head is discarded because it encodes the source base
  rate; only the encoder and its preprocessing contract travel.
- Why freezing is not a comment: it is zeroed gradients, and the tests assert the frozen
  arrays are bit-identical after training.
- When to freeze: small target data, trusted representation, limited compute. When to
  fine-tune: enough data, shifted domain. Why freezing a wrong concept is the worst of both
  worlds.
- Domain shift in three flavours, with today's numbers: source vs target domain AUC 0.534
  and coefficient cosine +0.962; inverted vs target AUC 0.508 and cosine -0.934. The second
  case is invisible to a covariate-shift check.
- The evidence needed for a transfer claim: same folds, same budget, paired deltas, multiple
  seeds, a pre-registered rule, a scaler control, an LR sensitivity check, and a test block
  that was not used to select the arm.

**Implementation completed**

- `src/audit.py` — ten executable checks on the inherited Day 11/12 experiment; 10/10 pass,
  including an exact reproduction of the Day 12 anchor (0.6285 / 0.7159 / 0.6645).
- `src/source.py` — two extra synthetic desks: a related payments desk (30,000 rows) and an
  inverted-risk desk (8,000 rows), with matched schema and recorded hashes.
- `src/pretrain.py` — supervised and masked-reconstruction pretraining, source-scaler
  checkpointing, encoder→classifier hand-off that discards the head.
- `src/train.py` — `init=` and `trainable=` support, zeroed gradients for frozen layers,
  per-layer weight-change diagnostics.
- `src/nn.py` — masked autoencoder with its own backward pass and gradient check.
- `src/experiment.py` — eight arms, three folds, three seeds, data-efficiency and
  compute-efficiency curves, three-fold small-data check, domain-shift report, paired
  bootstrap.
- `src/run_transfer.py` — one command; 206.5 s in the recorded run (135 s on a quiet machine); writes all tables, figures, checkpoints and
  `results/results.json`.
- `src/viz.py` — seven figures; `tests/test_transfer.py` — 38 tests.
- Documentation: README technical report, pre-registered experiment plan with deviations,
  study notes with viva answers, audit report, model card.

**Tests/experiment results**

- `pytest -q`: **38 passed** in ~17 s (recorded in `evidence/test_output.txt`).
- Audit: **10/10** checks passed. Leakage probe 0.6290 → 0.9842 with the two post-outcome
  columns. Anchor exact.
- Full-data dev PR-AUC (3 folds × 3 seeds): scratch **0.6737**, frozen encoder **0.7140**,
  partial fine-tune **0.7166** (selected), full fine-tune **0.6950**, SSL **0.6477**,
  inverted fine-tune **0.6666**, inverted frozen **0.6343**.
- Selected arm versus scratch: **+0.0428 ±0.0301**, 3/3 folds, rule passed.
- Data efficiency at 120 rows: frozen **0.6914** vs scratch **0.4601**. At 3,600 rows:
  partial **0.6985** vs scratch **0.6715**.
- Compute: frozen encoder reaches **0.6911 after 50 updates**; scratch needs ~1,600 to
  reach 0.6581 (fold 2, three seeds).
- Sealed test (single look): selected **0.6911 AP** vs scratch **0.6752 AP**; difference
  **+0.0160**, 95% bootstrap CI **[-0.0057, 0.0378]** — inconclusive, no test claim.
- Checkpoint round-trip max probability difference **0.0**; same-seed difference **0.0**;
  frozen encoder weights unchanged bit-for-bit.

**One bug or challenge and its root cause**

The autoencoder gradient check failed with a relative error of exactly **1.0** on one bias
vector. The analytic gradient was not wrong: one training row had every first-layer
pre-activation negative, so its ReLU output was exactly zero and the second-layer bias sat
on the ReLU kink at `Z2 = 0`. The finite difference stepped across the kink, where the
function is not differentiable, while the analytic pass used the conventional
`(Z2 > 0)` derivative. The error was in the test's choice of evaluation point, not in the
backward pass. Root cause: testing a piecewise-linear network at a non-differentiable point.
Fix: run the check on a batch with positive inputs and positive weights so every unit is
away from the kink; the error drops to ~1e-8. I kept the kink caveat in the test docstring
rather than hiding it, because the next person will hit it too.

**Correction after code review (B1)**

The review found a worse bug of the same family: the masked autoencoder's loss compared the
reconstruction with the **masked** input, so the target had zeros in the hidden cells. The
gradient check passed because the gradient matched the loss as written — the error was in
the definition of the objective, not the derivative. The cheapest solution to "reproduce
this row with zeros in it" is to copy the visible input, so the encoder never learned to
predict a hidden value, and the reported validation MSE of 0.035 was measuring that copy.

Root cause: `ae_backward` read `cache["X"]`, which is the masked batch, and no caller passed
the unmasked row. Fix: `ae_backward`, `ae_loss` and `ae_gradient_check` now take an explicit
`target` and reject a shape mismatch; `masked_pretrain` passes the unmasked batch, early
stops on hidden-cell MSE, and reports hidden-cell and full-row error separately. New tests
pin the gradient to `mean((rec(X_masked) - X)^2)` and assert that the masked-input target is
a different objective. The corrected run gives hidden-cell MSE 0.654 (not 0.035) and T4 =
0.6477, -0.0260 against scratch — the direction survives, the size and the explanation
change. The lesson I am taking: a passing gradient check says the derivative matches the
loss, never that the loss is the right one.

**One design decision and why**

I held the input space fixed at the **source-fitted scaler** for every arm, including the
scratch baseline, instead of refitting preprocessing per target fold. The reason is that the
scaler is part of the pretrained artefact: refitting it on target rows silently changes the
contract the encoder was trained under. The risk is that the choice itself could explain the
gain, so I added `S0t_scratch_target_scaler` as a control; it differs from scratch by
+0.0013, well inside the fold spread. The design decision is now evidence-backed rather than
an assumption.

**Blocker and what I tried**

No suitable pretrained tabular checkpoint was available offline, and a downloaded image
backbone would have been meaningless on a 23-column CSV (and would have dragged third-party
weight licences into a provenance exercise). I considered three alternatives: (a) download a
small checkpoint and fine-tune it on tabular features — rejected as theatre and a licence
liability; (b) use scikit-learn's built-in datasets — rejected because there was no
pretrained component; (c) pretrain a small encoder on a related synthetic desk — chosen.
The limitation is stated everywhere it matters: this is a **guided minimal example**, not a
foundation model. The benefit is that the provenance chain is complete and every number is
reproducible on a laptop CPU.

**Tomorrow's plan**

Carry the protocol, not the numbers: (1) run the same audit/rule/CI template on the next
model; (2) give the masked objective a fair budget or a contrastive alternative before
judging self-supervision; (3) replace the "mean > fold spread" rule with one that handles
heteroscedastic gains, since `T1` was rejected despite 8/9 positive runs (the ninth was -0.0001); (4) if a real
pretrained backbone is introduced, fill the model card's licence and training-data sections
before training, not after.
