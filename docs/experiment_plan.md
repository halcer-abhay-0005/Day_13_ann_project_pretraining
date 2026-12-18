# Day 13 experiment plan (written before the recorded run)

The whole point of the day is a controlled answer to "does pretraining help, and how much
target data does it replace?". If I look at the scores first and invent the hypothesis
afterwards, I have written a story about a result, not run an experiment. So the hypotheses
below were written down first, the decision rule was fixed, and the deviations at the bottom
record every place the recorded run departed from the plan.

## Fixed setup

- Target task and data are unchanged from Day 11/12: 6,000 synthetic support tickets,
  predict `breached_sla` at creation, frozen `data/tickets.csv` (sha256 `62968dc2...`).
- Development = first 4,800 rows; test = last 1,200, sealed for the whole comparison.
- Three expanding folds (`TimeSeriesSplit`): 1,200 / 2,400 / 3,600 training rows, validate
  the next 1,200 each.
- Primary metric: validation PR-AUC (average precision), mean over three folds, with three
  downstream seeds (42/43/44) averaged inside each fold.
- Shared downstream budget: MLP 23-64-32-1, Adam, batch 64, 80 epochs, L2 `1e-2`, early
  stopping on validation log-loss, patience 12.
- Pretrained artefacts are fixed across the three downstream seeds: one checkpoint, three
  fine-tuning runs. Pretraining seed 42.
- Input space is held constant: every arm except the `S0t` control uses the **source-fitted
  scaler that ships with the encoder**, including the scratch baseline. The control refits
  the scaler on target training rows.

## Hypotheses

**H1 — supervised transfer beats scratch at full data.**
`T1` (frozen), `T2` (last block), `T3` (all layers) will each score above `S0` on the
three-fold mean. I expect the gain to be modest at 3,600 rows (+0.01 to +0.04), because the
target task is learnable from scratch and Day 11 already found the ANN only level with
logistic regression. Falsified if any transfer arm is below scratch by more than its fold
spread.

**H2 — the advantage is largest when target data is scarce.**
On the fold-2 data-efficiency curve, the transfer gain over scratch will shrink
monotonically as target rows rise from 120 to 3,600. At 120 rows I expect a large gain
(+0.10 or more) because a 3,649-parameter MLP cannot learn from 120 rows; at 3,600 rows I
expect less than +0.05. Falsified if the gain is flat or increases with data.

**H3 — feature extraction wins at small n; fine-tuning wins at large n.**
At 120 rows, `T1` (33 trainable parameters) will beat `T3` (3,649) by at least 0.03. At
3,600 rows, `T2` or `T3` will beat `T1`, because the frozen representation has a fixed
ceiling. Falsified if the ordering is the same at both ends.

**H4 — the pretraining objective matters.**
Supervised pretraining (`T1`–`T3`) will beat masked-reconstruction pretraining (`T4`) at
every data size. I expect `T4` to be close to scratch, and possibly below it, because
reconstruction on 23 tabular columns does not force the representation to preserve the
label direction. Falsified if `T4` is within 0.01 of `T1` or beats it.

**H5 — a wrong concept is harmful, and freezing makes it permanent.**
`N1` (inverted-domain encoder, all layers fine-tuned) will be below scratch at 120 rows by
at least 0.03, and will recover towards scratch by 3,600 rows as fine-tuning overwrites the
inverted features. A frozen version of the same encoder will stay well below scratch at
every size. Falsified if `N1` is never below scratch, or if the frozen version recovers.

**H6 — transfer buys updates, not just rows.**
At a matched number of parameter updates on fold 2, `T1` will reach scratch's final score
(about 0.66) within 100 updates, while scratch needs more than 1,000. Falsified if the
curves cross later than that or if `T1`'s early score is below scratch's final score.

**H7 — the two domains separate covariate from concept shift.**
The related source desk will have a domain-classifier AUC between 0.5 and 0.75 (mild
covariate shift) and a logistic coefficient cosine above +0.8 (same risk story). The
inverted desk will have an AUC near 0.5 (inputs look the same) and a cosine below -0.5
(the labels mean the opposite). Falsified if both domains look alike on both measures, or
if the inverted desk shows a large covariate shift instead.

## Decision rule (fixed before the run)

For each arm, compute the paired PR-AUC difference against `S0_scratch` on each of the three
folds, after averaging the three seeds inside each fold. An arm "passes" only if:

1. the mean paired gain is **larger than the standard deviation of the three fold deltas**,
   and
2. the gain is positive in **at least two of three folds**.

Among passing arms, select the highest seed-averaged dev PR-AUC. If none passes, keep the
scratch baseline. This is the Day 11/12 rule, unchanged, so the three days are comparable.

A second, descriptive check that is *not* the selection rule: count how many of the nine
individual runs (3 folds × 3 seeds) are positive. It is reported because a rule based on
mean-versus-spread can reject a consistent small gain when one fold is much easier than the
others; it is not used to override the rule.

## Pre-registered test comparison

After the dev table and the choice are written to disk, evaluate exactly two arms on the
sealed block: `S0t_scratch_target_scaler` and the selected transfer arm, both trained on the
same 80/20 development cut (3,840 train / 960 validation), seed 42. Report average precision
at 0.5 and at the validation-selected F1 threshold, plus a paired row bootstrap (2,000
draws) of the AP difference. No further arm selection after this point. The test block was
already used once on Day 11, so this is a confirmation, not a fresh holdout.

## Deviations (written after the run)

1. **The shifted domain was made fully inverted before the recorded run.** The first pilot
   used a partial inversion and produced a coefficient cosine of **+0.337** against the
   target — a concept shift, but not the clean opposite I wanted for a stress test. I
   changed every effect's sign and set the intercept to keep the base rate at 0.192. This
   happened before the recorded run and is a design change, not a result-driven one; the
   recorded table is the one reported.
2. **`N2_shifted_frozen_encoder` was added after the pilot.** The pilot showed `N1`
   recovering to scratch at full data, which raised the obvious next question: does
   freezing preserve the harm? `N2` tests that. It is an exploratory arm, added before the
   recorded run, and labelled as such in the table and report. It is not presented as a
   pre-registered hypothesis test.
3. **H1 was supported at full data, but not uniformly by arm.** `T2` (+0.0428) and `T3`
   (+0.0213) passed the rule; `T1` (+0.0402, 3/3 folds) **failed** the letter of the rule
   because fold 0's gain was +0.0889 while the other two were +0.0115 and +0.0203, so the
   fold spread (0.0424) exceeded the mean (0.0402). The descriptive check shows 8/9 runs
   positive for `T1`, with the ninth at -0.0001. This is reported as a rule failure, not quietly reclassified.
4. **H2 was supported in direction and understated in size.** The gain at 120 rows was
   +0.231 for the frozen encoder, +0.219 for partial fine-tuning, +0.152 for full
   fine-tuning. At 3,600 rows the gains were +0.020 / +0.027 / +0.015. The decline is
   monotonic for the frozen arm by construction and close to monotonic for the others.
5. **H3 was supported.** `T1` beat `T3` by 0.079 at 120 rows (0.6914 vs 0.6122). At 3,600
   rows `T2` beat `T1` by 0.0067 (0.6985 vs 0.6918), a small but consistent difference.
6. **H4 was supported at full data and falsified in the middle of the curve.** `T4` scored
   0.6477 at full data, -0.0260 against scratch, with 0/3 folds. But from 250 to 1,000 rows
   it was slightly *above* scratch (+0.0309, +0.0226, +0.0174, all 3/3 seeds positive), and
   the three-fold check at 500 rows passed the rule (+0.0130, 3/3). It also hit its 80-epoch
   cap on all three folds (`best_epoch` 80, 79.7, 79.3), so it is underfit as well as weak.
   Its hidden-cell reconstruction MSE is 0.654 against a 1.0 mean-predictor baseline, which
   is the representation this result reflects. The honest conclusion is "this masked
   objective, at this budget, produced a representation with a low ceiling and no advantage
   once the target has 2,000+ rows"; it is not "self-supervision cannot work on tabular
   data".
   *Correction:* an earlier version of this plan quoted 0.6310 / -0.0427. That run trained
   the decoder against the masked row, so it never had to predict a hidden value; the arm
   has been rerun with the unmasked row as the target.
7. **H5 was supported at the ends and falsified in the middle, which turned out to be the
   interesting part.** `N1` was -0.0938 at 120 rows and recovered to -0.0009 at 3,600, as
   predicted. `N2` collapsed to 0.2133 at 120 rows (-0.2468) and lost -0.0758 at 3,600, as
   predicted — but at 250 and 500 rows it was slightly *above* scratch (+0.0283 and
   +0.0243), and the three-fold check at 500 rows even passed the rule (+0.0312, 3/3). The
   "well below scratch at every size" prediction is therefore wrong. The explanation is
   the fixed 33-parameter head: at a few hundred rows, low variance beats a data-starved
   full MLP even when the representation is misleading. What the frozen wrong-concept
   encoder cannot do is improve with data; its curve is flat at ~0.59 while scratch climbs
   from 0.46 to 0.67. Harm from a wrong concept is worst at the extreme low end and at the
   high end, and masked in the middle by head regularisation.
8. **H6 was supported with room to spare.** On fold 2, the frozen encoder reached **0.6911
   after 50 updates**, versus scratch's final 0.6581 after 1,600. The 100-update prediction
   was too pessimistic.
9. **H7 was supported.** Source vs target: AUC 0.534, cosine +0.962. Inverted vs target:
   AUC 0.508, cosine -0.934.
10. **The sealed block did not confirm the dev gain.** The selected arm beat scratch by
    **+0.0160 AP**, 95% bootstrap interval **[-0.0057, 0.0378]**, 7.2% of draws below zero.
    The dev gain was +0.0428 with 3/3 folds; the test interval includes zero. No test-set
    improvement is claimed. This is the most important line in the report and the one that
    keeps the day honest.
11. **One pilot run was not recorded.** It was used to check runtime, one-fold behaviour and
    the shape of the compute curve. The recorded run is a clean rerun of the same code with
    the final domain definitions. The pilot is not in `results/` and is not quoted.

## What I would change next time

- Pre-register the rule for heteroscedastic gains. `T1`'s gain is largest exactly where data
  is scarcest; "mean > fold spread" treats that as inconsistency. A rule based on the
  minimum fold gain, or a hierarchical interval over folds and seeds, would describe the
  phenomenon better without lowering the bar for a claim.
- Give the masked objective a larger budget or a better objective (contrastive with a
  meaningful tabular augmentation). The current result is a lower bound.
- Use more than three folds for the small-data curve, or more seeds at 120 rows: the seed
  spread at 120 rows is 0.070 for scratch, which is large next to the 0.23 gain but still
  worth reporting.
- Test the frozen wrong-concept arm at 1,000–2,000 rows as well. The current curve suggests
  a crossover that deserves a cleaner measurement.
