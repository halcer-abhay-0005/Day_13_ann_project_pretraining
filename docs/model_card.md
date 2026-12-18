# Model card — Day 13 support-desk classifier and pretrained encoder

This card covers two artefacts:

1. the **supervised encoder** produced by pretraining on the related payments desk
   (`results/checkpoints/supervised.npz`), and
2. the **selected target classifier** that uses that encoder with the last block and head
   fine-tuned (`results/checkpoints/final_selected.npz`).

It follows the spirit of the standard model-card sections: details, intended use, training
data, evaluation, limitations, ethics, licence and provenance. It is written for a reader
who has the repository but not the conversation that produced it.

## 1. Model details

| | Pretrained encoder | Selected classifier |
|---|---|---|
| Version | Day13-encoder-v1.0 | Day13-T2-v1.0 |
| Architecture | 23 → 64 → 32 (ReLU) | 23 → 64 → 32 → 1 (ReLU, sigmoid) |
| Parameters | 3,616 (encoder only) | 3,649 total, 2,113 trainable |
| Objective | binary cross-entropy on source labels | binary cross-entropy on target labels |
| Training data | 27,000 source rows, 3,000 validation | 3,840 target rows, 960 validation |
| Preprocessing | source-fitted medians, one-hot levels, means, stds | same frozen source-fitted state |
| Optimiser | Adam, `lr=1e-3`, batch 256, L2 `1e-2` | Adam, `lr=1e-3`, batch 64, L2 `1e-2` |
| Early stopping | validation log-loss, patience 8, max 40 epochs | validation log-loss, patience 12, max 80 epochs |
| Frozen layers | — | `W1,b1` frozen; `W2,b2,W3,b3` trained |
| Output | 32-dimensional representation | breach probability |
| Threshold | — | 0.3386, selected on the 960-row validation block for best F1 |

The encoder is **not a foundation model**. It is a small MLP trained from scratch on 30,000
synthetic tickets from a related product line. It is the smallest honest version of the
"pretrained on a related task" pattern, chosen because no suitable third-party checkpoint
was available offline and a downloaded model would have brought its own licence and
provenance questions into a day about provenance.

## 2. Intended use

**In scope**

- A worked example of pretraining, feature extraction and fine-tuning on tabular data.
- Benchmarking the *workflow*: frozen vs partial vs full fine-tuning, data-efficiency
  curves, compute-to-score curves, domain-shift checks.
- A teaching artefact for the 30-day ML/DL track: the code, tests and report are the
  deliverable, not a production service.

**Out of scope**

- Any real customer-support decision, SLA penalty, staffing or escalation policy.
- Any domain whose features or risk structure differ materially from the synthetic desks
  here. The encoder's representation is tied to these 23 columns and this generator.
- Any use that treats the output as calibrated risk without recalibration on real data.
- Redistribution as a general-purpose tabular model. It is a narrow, synthetic-data model.

## 3. Training data

| Domain | File | Rows | Breach rate | Generator | Licence |
|---|---|---|---|---|---|
| Target (SaaS desk) | `data/tickets.csv` | 6,000 | 0.1933 | `data.py`, seed 42 | CC0-1.0 |
| Source (payments desk) | `data/source_tickets.csv` | 30,000 | 0.2141 | `source.py`, seed 7 | CC0-1.0 |
| Inverted (stress test) | `data/shifted_tickets.csv` | 8,000 | 0.1920 | `source.py`, seed 11 | CC0-1.0 |

SHA-256:

- target `62968dc22201fe2a39032c36013b89dd58e6b93a1712a65cb87ad476033eb74d`
- source `376c80262f12a8068f19a0f1b45f1490704537435e344a13f7f88506b7a21c87`
- inverted `19ddae897afa02f0115857af87e861b2ef5c556be561741f4651a70ad2810303`

All three are synthetic. There is no scraped text, no personal data, and no third-party
training corpus. The target file is byte-identical to the Day 11/12 file, which is what
makes the three days comparable.

**Features (12 columns, expanded to 23 after one-hot):** priority, channel, category,
customer tier, agent experience, agent open tickets, past contacts in 30 days, message
words, attachments, hour of day, customer tenure, last-90-day CSAT.

**Excluded (2 columns):** first response minutes and resolution hours. Both are recorded
after the outcome. Including them lifts a logistic model from 0.6290 to 0.9842 mean PR-AUC,
which is leakage, not skill.

## 4. Evaluation

**Pretraining (source validation, 3,000 rows):** PR-AUC 0.7084, ROC-AUC 0.8884, log-loss
0.3187. This number describes the source task only; it is not evidence about the target.

**Target development (3 folds × 3 seeds, 3,600 training rows on the last fold):**

| Arm | Dev PR-AUC | vs scratch | Folds + |
|---|---|---|---|
| Scratch baseline | 0.6737 ± 0.0460 | — | — |
| Frozen encoder (T1) | 0.7140 ± 0.0205 | +0.0402 ± 0.0424 | 3/3 (rule failed on spread) |
| Last block + head (T2, selected) | **0.7166 ± 0.0247** | **+0.0428 ± 0.0301** | 3/3 (rule passed) |
| Full fine-tune (T3) | 0.6950 ± 0.0328 | +0.0213 ± 0.0151 | 3/3 (rule passed) |
| SSL + fine-tune (T4) | 0.6477 ± 0.0430 | -0.0260 ± 0.0078 | 0/3 |
| Inverted init, fine-tune (N1) | 0.6666 ± 0.0451 | -0.0071 ± 0.0055 | 0/3 |
| Inverted init, frozen (N2) | 0.6343 ± 0.0447 | -0.0394 ± 0.0355 | 0/3 |

**Sealed test block (1,200 rows, single look):**

| Model | PR-AUC | ROC-AUC | Log-loss | Brier | F1 at 0.5 |
|---|---|---|---|---|---|
| Scratch control | 0.6752 | 0.8813 | 0.3063 | 0.0931 | 0.6085 |
| Selected T2 | **0.6911** | 0.8837 | 0.3034 | 0.0915 | 0.6066 |
| Difference | +0.0160 | +0.0024 | -0.0029 | -0.0016 | -0.0019 |

Paired row bootstrap for the AP difference: **95% interval [-0.0057, +0.0378]**, 7.2% of
draws at or below zero. The interval includes zero. The development gain is supported; a
test-set improvement is **not** claimed.

**Data efficiency (fold 2, mean of 3 seeds):** at 120 target rows, frozen encoder 0.6914 vs
scratch 0.4601; at 3,600 rows, 0.6918 vs 0.6715. The frozen curve is flat by construction;
fine-tuning climbs from 0.6790 to 0.6985.

**Compute efficiency (fold 2, mean of 3 seeds):** frozen encoder reaches 0.6911 after 50
updates; scratch reaches 0.6581 after 1,600.

## 5. Limitations

- **Synthetic data.** One generator, one company, no real support desk. The results describe
  this synthetic process, not tabular deep learning in general.
- **Test reuse.** The sealed block was used on Day 11 and again here. The Day 13 comparison
  is a confirmation, not a fresh holdout. The interval includes zero, so the test result is
  inconclusive rather than negative.
- **Small folds.** Three folds of 1,200 validation rows; baseline seed sd 0.007–0.008. The
  design resolves effects above ~0.01, not below.
- **Frozen preprocessing.** The scaler and one-hot state is part of the pretrained artefact.
  The `S0t` control (+0.0013) shows this is not driving the result, but it is a deliberate
  choice.
- **Weak self-supervised arm.** The masked autoencoder ran to its 60-epoch cap (best epoch
  59, still improving slowly) and its target result is a lower bound for that objective,
  not a verdict on self-supervision. Its
  hidden-cell reconstruction MSE is **0.654** against a 1.0 predict-the-mean baseline, so
  the representation it learned is measurably thin — which is the finding, not a bug.
- **Threshold.** 0.3386 maximises F1 on validation. That is not necessarily the
  cost-minimising threshold for a real SLA; a cost matrix would be required.
- **No drift monitoring.** The model card describes a fixed artefact. Production use would
  need input drift checks, label-delay handling and periodic recalibration.

## 6. Ethics and risks

- No personal data is used; all rows are synthetic. The usual privacy risks of support-ticket
  data do not apply to this artefact.
- The real risk is **automation bias**: a probability that looks precise can be trusted
  beyond its evidence. The test interval is the antidote, and it should travel with the
  model.
- A breach prediction can drive punitive action against agents or customers. This model is
  not suitable for that, and the synthetic labels do not encode a fair policy.
- The inverted-domain experiment shows how easily a model can learn the opposite of the
  intended relationship when inputs look familiar. Any reuse should include the coefficient
  and downstream checks, not just a covariate-shift check.

## 7. Licence and provenance

| Asset | Licence | Notes |
|---|---|---|
| Code | MIT (`LICENSE`) | attribution, no warranty |
| Synthetic CSVs | CC0-1.0 | no personal data, no restrictions |
| Encoder checkpoint | derived from CC0 data, MIT code | same terms as the repository |
| Third-party weights | none | no external licence inherited |

Provenance chain: generator seeds → frozen CSV hashes → encoder checkpoint (weights +
source scaler) → target fine-tune → selected checkpoint → test predictions. The full JSON is
`results/results.json`; the short version is in the README.

**Version:** Day13-v1.0, generated 2026-12-17.
**Maintainer:** the author of this 30-day learning repository.
**Reproduce:** `.venv/bin/pytest -q` then `.venv/bin/python src/run_transfer.py` (about
2–4 minutes on this laptop). The run rewrites `results/` and prints the hashes it used.
