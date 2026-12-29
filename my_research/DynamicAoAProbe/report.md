# Dynamic AoA Probe — E01–E03

810 recordings, 30 subjects, 40500 raw CSI frames; CPU, 19.6 s (including tests; before final report write).
GT meters → mm; CSI filenames use GT index + 1. No held-room labels enter LORO model fitting or scaling.
Framewise constant-root 3D mean error (unit sanity check): 182.50 mm. This is not the clip-mean X RMSE.
Invalid amp/phase packet entries excluded: 1709; all-invalid frame/antenna/subcarrier cells zero-filled: 0.

A: dynamic cross-phase (51-D). B: raw cross-phase (51-D). C: dynamic Bartlett spectrum (19-D).
RidgeCV selects an alpha per axis using training-only LOOCV; its outer validation sets never fit the scaler.

## Level 1 — Within-room subject GroupKFold

| Room | Arm | Pooled X RMSE (mm) | Pooled Pearson r |
|---|---|---:|---:|
| E01 | constant | 81.707 | -0.166 |
| E01 | A_dynamic | 85.871 | 0.152 |
| E01 | B_raw | 84.637 | 0.144 |
| E01 | C_bartlett | 82.125 | -0.080 |
| E02 | constant | 116.973 | -0.438 |
| E02 | A_dynamic | 116.909 | 0.197 |
| E02 | B_raw | 116.811 | 0.197 |
| E02 | C_bartlett | 106.363 | 0.324 |
| E03 | constant | 142.769 | -0.657 |
| E03 | A_dynamic | 141.233 | 0.170 |
| E03 | B_raw | 141.799 | 0.164 |
| E03 | C_bartlett | 143.275 | -0.204 |

Each room has five folds. Pearson r is undefined for a constant within a fold; pooled baseline r can reflect changing fold means.

## Level 2 — Cross-room LORO (and Level 4 shuffle control)

| Arm | Overall X RMSE | Overall X MAE | E01 RMSE / MAE | E02 RMSE / MAE | E03 RMSE / MAE | RMSE gain | Paired p |
|---|---:|---:|---:|---:|---:|---:|---:|
| constant | 133.003 | 111.520 | 125.265 / 110.120 | 111.154 / 87.197 | 158.186 / 137.242 | — | — |
| A_dynamic | 167.717 | 138.217 | 175.493 / 142.791 | 137.049 / 111.012 | 186.567 / 160.848 | -34.714 | 0.00010 |
| B_raw | 166.866 | 137.410 | 173.633 / 140.986 | 136.873 / 110.750 | 186.146 / 160.494 | -33.863 | 0.00010 |
| C_bartlett | 147.364 | 122.604 | 149.453 / 128.226 | 118.810 / 92.519 | 169.401 / 147.067 | -14.361 | 0.00210 |
| A_recording_label_shuffle | 133.899 | 112.750 | 125.971 / 110.308 | 113.474 / 90.561 | 158.246 / 137.382 | -0.896 | 0.18148 |

All errors and gains above are in mm. Y/Z metrics and fold alphas are in summary.json.
Paired two-sided sign flips use each subject’s mean squared X-error difference (N=30; 10,000 draws, seed 42, add-one p). No multiplicity correction.
The shuffle permutes training-recording XYZ labels independently per LORO fold; it never permutes test labels.
Shuffle X RMSE no better than constant: yes.

## Level 3 — Room diagnostics

| Room | X mean (mm) | X SD (mm) | Pair 01 mean / SD (rad) | Pair 12 mean / SD (rad) | Pair 02 mean / SD (rad) |
|---|---:|---:|---:|---:|---:|
| E01 | -98.784 | 81.078 | -0.261 / 1.388 | -1.358 / 1.926 | -2.574 / 1.899 |
| E02 | -33.361 | 111.123 | 1.367 / 1.096 | -1.148 / 1.118 | -0.040 / 1.020 |
| E03 | 26.766 | 128.077 | -2.117 / 1.611 | -1.240 / 0.959 | -2.696 / 0.992 |

Each clip contributes one dynamic phase per pair. Room summaries are descriptive; they do not isolate RF-chain offsets from other room effects.

## H1 decision

H1 requires A or C to improve pooled LORO X RMSE by at least 5.0 mm versus the constant and have paired p < 0.05.
**H1 falsified under this protocol.** Close the tested zero-label cross-room X route; proceed to few-shot target-room calibration or fine-tuning.
