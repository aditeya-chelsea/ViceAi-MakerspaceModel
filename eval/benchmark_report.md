# MLM AI Image Detection Benchmark & Calibration Report

## 1. Dataset Separation & Summary
- **Calibration Split (strictly separate):** 163 images (67 AI, 96 Real)
- **Evaluation Split (Base Originals):** 204 images (89 AI, 115 Real)
- **Evaluation Split (Full w/ Variations):** 354 images

## 2. Model Comparison (Evaluation Set — Base Originals)

| Model | Disk (MB) | VRAM (MB) | GPU (ms) | CPU (ms) | Acc | Prec | Recall | F1 | FPR | FNR | ROC-AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `detectra_v1_current` | 83.22 | 96.2 | 88.0 | nan | 0.809 | 0.931 | 0.607 | 0.735 | 0.035 | 0.393 | 0.8780 | 0.1634 | 0.1552 |
| `detectra_v1_exact` | 83.22 | 96.2 | 76.0 | 639.7 | 0.804 | 0.930 | 0.596 | 0.726 | 0.035 | 0.405 | 0.8749 | 0.1682 | 0.1614 |
| `openfake_swinv2` | 331.54 | 408.6 | 102.0 | 893.0 | 0.956 | 0.917 | 0.989 | 0.951 | 0.070 | 0.011 | 0.9937 | 0.0411 | 0.0571 |
| `detectra_openfake` | 28.9 | 0.0 | N/A | 188.1 | 0.868 | 0.798 | 0.933 | 0.860 | 0.183 | 0.067 | 0.9519 | 0.1023 | 0.0999 |
| `smaug_1crop` | 836.95 | 885.7 | 178.1 | 3352.1 | 0.936 | 0.987 | 0.865 | 0.922 | 0.009 | 0.135 | 0.9578 | 0.0632 | 0.0659 |
| `smaug_3crop` | 836.95 | 956.6 | 354.3 | 9293.5 | 0.902 | 0.897 | 0.876 | 0.886 | 0.078 | 0.124 | 0.9467 | 0.0809 | 0.0778 |

## 3. Model Comparison (Full Evaluation Set Including Variations)

| Model | Acc | Prec | Recall | F1 | FPR | FNR | ROC-AUC | Brier | ECE | TN / FP / FN / TP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `detectra_v1_current` | 0.808 | 0.944 | 0.622 | 0.750 | 0.032 | 0.378 | 0.9126 | 0.1590 | 0.1554 | 184 / 6 / 62 / 102 |
| `detectra_v1_exact` | 0.805 | 0.944 | 0.616 | 0.745 | 0.032 | 0.384 | 0.9108 | 0.1618 | 0.1568 | 184 / 6 / 63 / 101 |
| `openfake_swinv2` | 0.949 | 0.924 | 0.970 | 0.946 | 0.068 | 0.030 | 0.9915 | 0.0438 | 0.0512 | 177 / 13 / 5 / 159 |
| `detectra_openfake` | 0.878 | 0.838 | 0.915 | 0.875 | 0.153 | 0.085 | 0.9498 | 0.0968 | 0.0783 | 161 / 29 / 14 / 150 |
| `smaug_1crop` | 0.927 | 0.986 | 0.854 | 0.915 | 0.011 | 0.146 | 0.9702 | 0.0679 | 0.0638 | 188 / 2 / 24 / 140 |
| `smaug_3crop` | 0.910 | 0.929 | 0.872 | 0.899 | 0.058 | 0.128 | 0.9616 | 0.0744 | 0.0644 | 179 / 11 / 21 / 143 |

## 4. Category Breakdown (Base Originals)

| Category | GT | N | `detectra_v1_current` | `detectra_v1_exact` | `openfake_swinv2` | `detectra_openfake` | `smaug_1crop` | `smaug_3crop` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `ai_dalle` | ai | 9 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `ai_flux` | ai | 20 | 0.10 | 0.10 | 1.00 | 1.00 | 0.85 | 0.90 |
| `ai_midjourney` | ai | 20 | 0.60 | 0.60 | 1.00 | 0.80 | 0.85 | 0.85 |
| `ai_other` | ai | 20 | 0.65 | 0.65 | 0.95 | 0.90 | 0.70 | 0.70 |
| `ai_stable_diffusion` | ai | 20 | 0.90 | 0.85 | 1.00 | 1.00 | 1.00 | 1.00 |
| `real_artwork` | real | 10 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `real_dslr` | real | 15 | 0.93 | 0.93 | 0.93 | 0.67 | 1.00 | 0.80 |
| `real_edited` | real | 15 | 1.00 | 1.00 | 1.00 | 0.87 | 0.93 | 0.93 |
| `real_landscape` | real | 15 | 0.93 | 0.93 | 0.93 | 0.73 | 1.00 | 0.87 |
| `real_meme` | real | 15 | 1.00 | 1.00 | 0.73 | 0.73 | 1.00 | 0.87 |
| `real_portrait` | real | 15 | 1.00 | 1.00 | 0.93 | 0.80 | 1.00 | 1.00 |
| `real_screenshot` | real | 15 | 0.93 | 0.93 | 0.93 | 1.00 | 1.00 | 0.93 |
| `real_smartphone` | real | 15 | 0.93 | 0.93 | 1.00 | 0.80 | 1.00 | 1.00 |

## 5. Transformation Robustness (Accuracy by Variation)

| Variation | N | `detectra_v1_current` | `detectra_v1_exact` | `openfake_swinv2` | `detectra_openfake` | `smaug_1crop` | `smaug_3crop` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `original` | 204 | 0.809 | 0.804 | 0.956 | 0.868 | 0.936 | 0.902 |
| `var_color` | 30 | 0.833 | 0.833 | 0.933 | 0.900 | 0.900 | 0.900 |
| `var_crop` | 30 | 0.833 | 0.833 | 1.000 | 0.833 | 0.867 | 0.933 |
| `var_jpeg` | 30 | 0.767 | 0.767 | 0.900 | 0.967 | 0.933 | 0.933 |
| `var_resize` | 30 | 0.833 | 0.833 | 0.967 | 0.900 | 0.933 | 0.900 |
| `var_screenshot` | 30 | 0.767 | 0.767 | 0.900 | 0.867 | 0.933 | 0.933 |

## 6. Calibration Analysis (Fitted on Calibration Split, Tested on Full Evaluation Split)

| Model | Temp (T) | Platt (a, b) | Raw ECE | Temp ECE | Platt ECE | Raw Brier | Temp Brier | Platt Brier |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `detectra_v1_current` | 3.298 | (0.313, 0.132) | 0.1554 | 0.1110 | 0.0944 | 0.1590 | 0.1349 | 0.1301 |
| `detectra_v1_exact` | 3.243 | (0.319, 0.136) | 0.1568 | 0.1124 | 0.0950 | 0.1618 | 0.1362 | 0.1314 |
| `openfake_swinv2` | 1.265 | (0.696, -0.755) | 0.0512 | 0.0415 | 0.0260 | 0.0438 | 0.0442 | 0.0376 |
| `detectra_openfake` | 1.454 | (0.731, -1.099) | 0.0783 | 0.0691 | 0.0595 | 0.0968 | 0.0921 | 0.0845 |
| `smaug_1crop` | 2.051 | (0.657, 1.571) | 0.0638 | 0.0482 | 0.0326 | 0.0679 | 0.0615 | 0.0575 |
| `smaug_3crop` | 1.671 | (0.628, 0.327) | 0.0644 | 0.0384 | 0.0379 | 0.0744 | 0.0680 | 0.0695 |

## 7. Ensemble Experiments (Fitted on Calibration Split, Tested on Evaluation Split)

| Pair | Weights | Bias | Base Acc | Base AUC | Base FPR | Base FNR | Full Acc | Full AUC | Full ECE |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `smaug_3crop + detectra_v1_exact` | smaug_3crop:0.60, detectra_v1_exact:0.01 | 0.320 | 0.902 | 0.9477 | 0.078 | 0.124 | 0.907 | 0.9625 | 0.0321 |
| `smaug_3crop + openfake_swinv2` | smaug_3crop:0.27, openfake_swinv2:0.47 | -0.067 | 0.966 | 0.9935 | 0.043 | 0.022 | 0.969 | 0.9946 | 0.0252 |
| `smaug_3crop + detectra_openfake` | smaug_3crop:0.51, detectra_openfake:0.51 | 0.195 | 0.912 | 0.9756 | 0.096 | 0.079 | 0.912 | 0.9794 | 0.0451 |
| `smaug_1crop + openfake_swinv2` | smaug_1crop:0.35, openfake_swinv2:0.46 | 0.833 | 0.951 | 0.9936 | 0.052 | 0.045 | 0.958 | 0.9953 | 0.0268 |
| `smaug_1crop + detectra_openfake` | smaug_1crop:0.64, detectra_openfake:0.53 | 1.656 | 0.922 | 0.9807 | 0.087 | 0.067 | 0.927 | 0.9830 | 0.0433 |
| `detectra_v1_exact + openfake_swinv2` | detectra_v1_exact:0.30, openfake_swinv2:0.67 | 0.024 | 0.966 | 0.9962 | 0.052 | 0.011 | 0.952 | 0.9949 | 0.0263 |
