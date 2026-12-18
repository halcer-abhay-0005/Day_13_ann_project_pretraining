| Arm | Strategy | Init | Trainable params | LR | Dev PR-AUC | Seed sd | vs scratch | Folds + | Rule | Decision |
|---|---|---|---|---|---|---|---|---|---|---|
| `S0_scratch` | baseline | random | 3,649 | 0.001 | 0.6737 ±0.0460 | 0.0080 | reference | - | - | reference |
| `S0t_scratch_target_scaler` | control | random | 3,649 | 0.001 | 0.6750 ±0.0471 | 0.0071 | +0.0013 ± 0.0021 | 2/3 | fail | rejected |
| `T1_frozen_encoder` | feature extraction | supervised | 33 | 0.003 | 0.7140 ±0.0205 | 0.0001 | +0.0402 ± 0.0424 | 3/3 | fail | rejected |
| `T2_unfreeze_last_block` | partial fine-tune | supervised | 2,113 | 0.001 | 0.7166 ±0.0247 | 0.0005 | +0.0428 ± 0.0301 | 3/3 | pass | **selected** |
| `T3_finetune_all` | full fine-tune | supervised | 3,649 | 0.0003 | 0.6950 ±0.0328 | 0.0052 | +0.0213 ± 0.0151 | 3/3 | pass | passed, not selected |
| `T4_ssl_finetune_all` | self-supervised + fine-tune | masked | 3,649 | 0.0003 | 0.6477 ±0.0430 | 0.0028 | -0.0260 ± 0.0078 | 0/3 | fail | rejected |
| `N1_shifted_finetune_all` | wrong-concept stress test | shifted | 3,649 | 0.0003 | 0.6666 ±0.0451 | 0.0025 | -0.0071 ± 0.0055 | 0/3 | fail | rejected |
| `N2_shifted_frozen_encoder` | wrong-concept stress test (frozen) | shifted | 33 | 0.003 | 0.6343 ±0.0447 | 0.0002 | -0.0394 ± 0.0355 | 0/3 | fail | rejected |
