# P1 GlobalAuditAndRootFix

CPU-only, zero retraining; E01–E03, 30 subjects, 810 recordings. Lower pose errors are better.
Metrics use the existing Step 20a harness (native 17 joints, 50 frames, mm). The published Step 20b machine-readable ledger is used for reproduction.
Each statistical family is identified below. Negative deltas favor the new treatment.

## Execution

- audit_sota_dynamics.py: completed, 4.81 s
- verify_phys_root_router.py: completed, 17.22 s
- audit_seed_and_cost.py: completed, 326.01 s

Artifact and protocol inventory: [manifest](artifact_manifest.json).

## 1. Dynamic audit and temporal-mean controls

Metrics and p-values are in Abs / pelvis / Rel / PA order. XYZ denotes pelvis RMSE. Hybrid keeps original root and staticizes relative pose.

| Model | Cos mean/median/std | Var ratio mean/median/std | RMS ratio mean | Original | Static | Hybrid | Static Holm p | Hybrid Holm p | Root XYZ (original) | Subject diff std (Abs/Root) |
|---|---|---|---:|---|---|---|---|---|---|---|
| metafipp | 0.000/0.001/0.034 | 0.139/0.092/0.153 | 0.340 | 233.029 / 185.557 / 124.114 / 106.692 | 231.609 / 185.023 / 119.954 / 104.120 | 232.059 / 185.557 / 119.954 / 104.120 | 0.0040 / 0.0040 / 0.0040 / 0.0040 | 0.0040 / 1.0000 / 0.0040 / 0.0040 | 158.00/76.51/121.90 | 7.84/6.64 |
| hpeli | -0.001/0.000/0.050 | 0.004/0.001/0.007 | 0.050 | 243.901 / 199.383 / 119.828 / 103.672 | 243.421 / 198.937 / 119.723 / 103.628 | 243.816 / 199.383 / 119.723 / 103.628 | 0.0040 / 0.0040 / 0.0040 / 0.0040 | 0.0040 / 1.0000 / 0.0040 / 0.0040 | 173.27/78.48/124.64 | 21.46/26.66 |
| graphposefi | 0.005/0.004/0.067 | 0.504/0.316/0.602 | 0.641 | 262.413 / 216.849 / 133.024 / 113.198 | 249.730 / 204.582 / 126.021 / 108.144 | 260.715 / 216.849 / 126.021 / 108.144 | 0.0040 / 0.0040 / 0.0040 / 0.0040 | 0.0040 / 1.0000 / 0.0040 / 0.0040 | 190.06/84.34/135.16 | 22.21/27.22 |
| dtpose | 0.003/0.002/0.056 | 0.280/0.160/0.355 | 0.470 | 247.618 / 203.269 / 136.550 / 114.194 | 242.882 / 198.668 / 131.241 / 111.290 | 247.080 / 203.269 / 131.241 / 111.290 | 0.0040 / 0.0040 / 0.0040 / 0.0040 | 0.0040 / 1.0000 / 0.0040 / 0.0040 | 164.81/94.29/130.90 | 24.00/29.64 |
| xfi | -0.001/0.001/0.051 | 0.253/0.001/0.573 | 0.291 | 230.980 / 180.064 / 125.363 / 107.289 | 225.187 / 175.653 / 121.738 / 105.110 | 228.665 / 180.064 / 121.738 / 105.110 | 0.0040 / 0.0040 / 0.0040 / 0.0040 | 0.0040 / 1.0000 / 0.0040 / 0.0040 | 146.48/76.86/130.03 | 15.64/17.21 |

Constant sentinel (Abs/Root/Rel/PA): **227.957 / 183.267 / 115.357 / 102.716 mm**. Constant root XYZ RMSE: 154.93 / 75.93 / 122.36 mm.
Clip- and subject-level mean/median/std, raw p, wins and all tests: [JSON](sota_dynamic_audit.json) · [CSV](sota_dynamic_audit.csv). One Holm family for 40 tests. Staticization tests temporal averaging, not whether all dynamic information is absent.

## 2. Single-seed fairness and CPU complexity

Each held member (42/43/44) is evaluated separately with the same frozen source-OOF calibration, prototypes and fusion. Per-seed OOF members were not saved. Entries are mean ± population SD across three fixed seeds. The original v1 held-member logits are N/A_NOT_SAVED.

| Model | Router | Abs | Root | Rel | PA |
|---|---|---:|---:|---:|---:|
| freqtime_mix | V0_legacy_mse | 224.114 ± 0.327 | 180.908 ± 0.370 | 112.541 ± 0.116 | 98.396 ± 0.127 |
| freqtime_mix | V1_ruleA_mse | 224.083 ± 0.328 | 180.866 ± 0.372 | 112.541 ± 0.116 | 98.396 ± 0.127 |
| freqtime_mix | V2_ruleA_l2_fullgrid | 224.393 ± 0.272 | 181.240 ± 0.285 | 112.541 ± 0.116 | 98.396 ± 0.127 |
| freqtime_mix | V3_ruleA_l2_reuseTrel | 224.170 ± 0.203 | 181.120 ± 0.172 | 112.541 ± 0.116 | 98.396 ± 0.127 |
| freqtime_mix | V4_ruleA_mae_reuseTrel | 224.170 ± 0.203 | 181.120 ± 0.172 | 112.541 ± 0.116 | 98.396 ± 0.127 |
| geo_softce | V0_legacy_mse | 224.331 ± 0.149 | 181.356 ± 0.201 | 112.351 ± 0.074 | 98.236 ± 0.092 |
| geo_softce | V1_ruleA_mse | 224.215 ± 0.130 | 181.198 ± 0.181 | 112.351 ± 0.074 | 98.236 ± 0.092 |
| geo_softce | V2_ruleA_l2_fullgrid | 224.060 ± 0.144 | 181.004 ± 0.199 | 112.351 ± 0.074 | 98.236 ± 0.092 |
| geo_softce | V3_ruleA_l2_reuseTrel | 224.062 ± 0.152 | 181.114 ± 0.207 | 112.351 ± 0.074 | 98.236 ± 0.092 |
| geo_softce | V4_ruleA_mae_reuseTrel | 224.062 ± 0.152 | 181.114 ± 0.207 | 112.351 ± 0.074 | 98.236 ± 0.092 |
| geo_proto_e2e | V0_legacy_mse | 224.268 ± 0.184 | 181.276 ± 0.222 | 112.259 ± 0.150 | 98.028 ± 0.116 |
| geo_proto_e2e | V1_ruleA_mse | 224.138 ± 0.169 | 181.104 ± 0.204 | 112.259 ± 0.150 | 98.028 ± 0.116 |
| geo_proto_e2e | V2_ruleA_l2_fullgrid | 224.175 ± 0.244 | 181.131 ± 0.269 | 112.259 ± 0.150 | 98.028 ± 0.116 |
| geo_proto_e2e | V3_ruleA_l2_reuseTrel | 223.958 ± 0.227 | 180.959 ± 0.285 | 112.259 ± 0.150 | 98.028 ± 0.116 |
| geo_proto_e2e | V4_ruleA_mae_reuseTrel | 224.074 ± 0.216 | 181.086 ± 0.270 | 112.259 ± 0.150 | 98.028 ± 0.116 |

Each seed and the paired tests vs the five baselines are recorded in the [JSON](seed_and_cost_audit.json) and [CSV](seed_and_cost_table.csv).

| Model | Total params | Trainable params | Counted GFLOPs/clip | GMAC-equivalent | CPU median/p95 ms | Logged GPU hours | Profile status |
|---|---:|---:|---:|---:|---|---:|---|
| metafipp | 26517868 | 26517868 | 1613.431 | 806.716 | N/A | 4.260 | timeout_partial |
| hpeli | 2057619 | 2057619 | 44.233 | 22.116 | N/A | 3.668 | timeout_partial |
| graphposefi | 22433355 | 22433355 | 1481.341 | 740.671 | N/A | 16.062 | timeout_partial |
| dtpose | 4638723 | 1405699 | 91.108 | 45.554 | N/A | 33.984 | timeout_partial |
| xfi | 26825619 | 5549779 | 543.737 | 271.868 | N/A | 7.064 | timeout_partial |
| v1 | 126231 | 126231 | 0.038 | 0.019 | 1.833 / 2.735 | N/A | completed |
| geo_proto_e2e_x3 | 306510 | 306510 | 0.083 | 0.042 | 6.386 / 7.423 | 0.203 | completed |
| geo_proto_e2e_x1 | 104078 | 104078 | 0.028 | 0.014 | 2.910 / 4.834 | 0.026 | completed |

CPU FP32 model-forward only, one thread, 20 warmups + 100 timed clips. For frame models a clip forwards 50 frames serially at batch=1. For routers, the input is one precomputed spectrum and one pre-extracted TF105 vector; raw DSP, routing geometry and disk I/O are not timed. FLOP counts reflect supported operators only. No CUDA measurement in this CPU-only audit. Training durations use the per-model scopes recorded in the JSON; the single-member time is refit-only (seed 42) when checkpoint timing is available. A timeout reports no latency unless all 100 timed clips completed.

HPE-Li++ retry: 20 warmups and at least 90/100 timed clips recorded before the 120 s guard; no median or p95 is reported.

## 3. Physical root router

### Source-only physical ratios

| Held | R_X | R_Y | R_Z | Locked axes | X-only assertion |
|---|---:|---:|---:|---|---|
| E01 | 2.4278 | 12.0858 | 186297.3176 | none | FAIL |
| E02 | 0.7173 | 51.4561 | 126.2370 | X | PASS |
| E03 | 2.2132 | 52.7658 | 120.7728 | none | FAIL |

Source-only clip-mean L2 (V2/V3); V4 per-axis MAE; tolerance band 0.05 mm from true minimum. Reuse T_rel=1 because fused logits already temperature-calibrated.

| Model | Router | Overall Abs / Root / Rel / PA | E01 | E02 | E03 | Root XYZ RMSE | Holm p vs v1 | Holm p vs perm |
|---|---|---|---|---|---|---|---|---|
| v1 | V0_legacy_mse | 223.846 / 180.410 / 112.603 / 98.480 | 216.833 / 171.465 / 112.518 / 98.557 | 210.987 / 164.678 / 113.425 / 97.972 | 243.718 / 205.087 / 111.867 / 98.911 | 155.07/72.31/118.13 | 0.0408/1.0000/0.2655/0.2655 | 0.0160/0.0160/0.0160/0.0160 |
| v1 | V1_ruleA_mse | 223.768 / 180.307 / 112.603 / 98.480 | 216.833 / 171.465 / 112.518 / 98.557 | 210.753 / 164.370 / 113.425 / 97.972 | 243.718 / 205.087 / 111.867 / 98.911 | 154.93/72.31/118.13 | 0.3540/0.3540/0.3540/0.3540 | 0.0160/0.0160/0.0160/0.0160 |
| v1 | V2_ruleA_l2_fullgrid | 224.029 / 180.684 / 112.603 / 98.480 | 217.031 / 171.825 / 112.518 / 98.557 | 210.753 / 164.370 / 113.425 / 97.972 | 244.302 / 205.858 / 111.867 / 98.911 | 154.98/72.22/118.86 | 0.3540/0.3540/0.3540/0.3540 | 0.0160/0.0160/0.0160/0.0160 |
| v1 | V3_ruleA_l2_reuseTrel | 224.173 / 180.973 / 112.603 / 98.480 | 217.381 / 172.608 / 112.518 / 98.557 | 210.146 / 163.616 / 113.425 / 97.972 | 244.991 / 206.695 / 111.867 / 98.911 | 154.93/73.17/119.53 | 0.6181/0.6181/0.3540/0.3540 | 0.0160/0.0160/0.0160/0.0160 |
| v1 | V4_ruleA_mae_reuseTrel | 224.173 / 180.973 / 112.603 / 98.480 | 217.381 / 172.608 / 112.518 / 98.557 | 210.146 / 163.616 / 113.425 / 97.972 | 244.991 / 206.695 / 111.867 / 98.911 | 154.93/73.17/119.53 | 0.6181/0.6181/0.3540/0.3540 | 0.0160/0.0160/0.0160/0.0160 |
| freqtime_mix | V0_legacy_mse | 223.886 / 180.637 / 112.470 / 98.348 | 216.278 / 171.141 / 112.115 / 98.144 | 211.379 / 165.042 / 113.549 / 98.110 | 243.999 / 205.729 / 111.747 / 98.788 | 154.99/72.47/118.31 | 0.8654/0.8654/0.7967/0.8654 | 0.0160/0.0160/0.0160/0.0160 |
| freqtime_mix | V1_ruleA_mse | 223.855 / 180.596 / 112.470 / 98.348 | 216.278 / 171.141 / 112.115 / 98.144 | 211.289 / 164.920 / 113.549 / 98.110 | 243.999 / 205.729 / 111.747 / 98.788 | 154.93/72.47/118.31 | 0.9684/0.8957/0.7967/0.8654 | 0.0160/0.0160/0.0160/0.0160 |
| freqtime_mix | V2_ruleA_l2_fullgrid | 224.225 / 181.045 / 112.470 / 98.348 | 216.721 / 171.717 / 112.115 / 98.144 | 211.289 / 164.920 / 113.549 / 98.110 | 244.665 / 206.499 / 111.747 / 98.788 | 154.98/72.47/119.11 | 0.3891/0.1060/0.3984/0.3984 | 0.0160/0.0160/0.0160/0.0160 |
| freqtime_mix | V3_ruleA_l2_reuseTrel | 224.120 / 181.113 / 112.470 / 98.348 | 216.948 / 172.449 / 112.115 / 98.144 | 210.463 / 163.977 / 113.549 / 98.110 | 244.949 / 206.912 / 111.747 / 98.788 | 154.93/73.23/119.61 | 0.7967/0.7967/0.7967/0.7967 | 0.0160/0.0160/0.0160/0.0160 |
| freqtime_mix | V4_ruleA_mae_reuseTrel | 224.120 / 181.113 / 112.470 / 98.348 | 216.948 / 172.449 / 112.115 / 98.144 | 210.463 / 163.977 / 113.549 / 98.110 | 244.949 / 206.912 / 111.747 / 98.788 | 154.93/73.23/119.61 | 0.7967/0.7967/0.7967/0.7967 | 0.0160/0.0160/0.0160/0.0160 |
| geo_softce | V0_legacy_mse | 224.173 / 181.220 / 112.274 / 98.206 | 216.895 / 172.081 / 112.098 / 98.244 | 210.923 / 164.727 / 113.220 / 97.780 | 244.701 / 206.852 / 111.502 / 98.594 | 155.29/72.71/119.13 | 0.1677/0.0196/0.0196/0.0742 | 0.0160/0.0160/0.0160/0.0160 |
| geo_softce | V1_ruleA_mse | 224.061 / 181.066 / 112.274 / 98.206 | 216.895 / 172.081 / 112.098 / 98.244 | 210.586 / 164.265 / 113.220 / 97.780 | 244.701 / 206.852 / 111.502 / 98.594 | 155.08/72.71/119.13 | 0.3727/0.0756/0.0212/0.0756 | 0.0160/0.0160/0.0160/0.0160 |
| geo_softce | V2_ruleA_l2_fullgrid | 223.918 / 180.882 / 112.274 / 98.206 | 216.884 / 171.963 / 112.098 / 98.244 | 210.586 / 164.265 / 113.220 / 97.780 | 244.285 / 206.418 / 111.502 / 98.594 | 154.98/72.38/119.13 | 0.7587/0.1478/0.0212/0.1113 | 0.0160/0.0160/0.0160/0.0160 |
| geo_softce | V3_ruleA_l2_reuseTrel | 223.999 / 181.106 / 112.274 / 98.206 | 217.135 / 172.648 / 112.098 / 98.244 | 210.103 / 163.690 / 113.220 / 97.780 | 244.758 / 206.980 / 111.502 / 98.594 | 154.93/73.28/119.64 | 0.7626/0.4738/0.0212/0.1113 | 0.0160/0.0160/0.0160/0.0160 |
| geo_softce | V4_ruleA_mae_reuseTrel | 223.999 / 181.106 / 112.274 / 98.206 | 217.135 / 172.648 / 112.098 / 98.244 | 210.103 / 163.690 / 113.220 / 97.780 | 244.758 / 206.980 / 111.502 / 98.594 | 154.93/73.28/119.64 | 0.7626/0.4738/0.0212/0.1113 | 0.0160/0.0160/0.0160/0.0160 |
| geo_proto_e2e | V0_legacy_mse | 224.119 / 181.187 / 112.111 / 97.943 | 216.974 / 172.242 / 111.870 / 97.941 | 211.162 / 165.040 / 113.135 / 97.685 | 244.220 / 206.280 / 111.327 / 98.204 | 155.22/72.53/119.16 | 0.2270/0.0110/0.0018/0.0008 | 0.0160/0.0160/0.0160/0.0160 |
| geo_proto_e2e | V1_ruleA_mse | 223.996 / 181.022 / 112.111 / 97.943 | 216.974 / 172.242 / 111.870 / 97.941 | 210.795 / 164.546 / 113.135 / 97.685 | 244.220 / 206.280 / 111.327 / 98.204 | 155.00/72.53/119.16 | 0.4857/0.0536/0.0018/0.0008 | 0.0160/0.0160/0.0160/0.0160 |
| geo_proto_e2e | V2_ruleA_l2_fullgrid | 224.074 / 181.102 / 112.111 / 97.943 | 216.926 / 172.194 / 111.870 / 97.941 | 210.650 / 164.399 / 113.135 / 97.685 | 244.645 / 206.713 / 111.327 / 98.204 | 155.00/72.59/119.47 | 0.3783/0.0430/0.0018/0.0008 | 0.0160/0.0160/0.0160/0.0160 |
| geo_proto_e2e | V3_ruleA_l2_reuseTrel | 223.848 / 180.933 / 112.111 / 97.943 | 216.986 / 172.558 / 111.870 / 97.941 | 210.056 / 163.689 / 113.135 / 97.685 | 244.502 / 206.554 / 111.327 / 98.204 | 154.93/73.07/119.33 | 0.9961/0.7195/0.0018/0.0008 | 0.0160/0.0160/0.0160/0.0160 |
| geo_proto_e2e | V4_ruleA_mae_reuseTrel | 223.962 / 181.061 / 112.111 / 97.943 | 216.986 / 172.558 / 111.870 / 97.941 | 210.056 / 163.689 / 113.135 / 97.685 | 244.845 / 206.937 / 111.327 / 98.204 | 154.93/73.07/119.60 | 0.8190/0.5261/0.0018/0.0008 | 0.0160/0.0160/0.0160/0.0160 |

Per-fold calibration (pairs are T, γ for X / Y / Z):

| Model | Router | E01 | E02 | E03 |
|---|---|---|---|---|
| v1 | V0_legacy_mse | (0.5,0) / (0.5,1) / (0.5,0.6) | (1.5,0.8) / (0.5,0.8) / (0.5,1) | (0.5,0) / (0.5,0.8) / (0.5,0.8) |
| v1 | V1_ruleA_mse | (0.5,0) / (0.5,1) / (0.5,0.6) | (0.5,0) / (0.5,0.8) / (0.5,1) | (0.5,0) / (0.5,0.8) / (0.5,0.8) |
| v1 | V2_ruleA_l2_fullgrid | (3,1) / (0.5,1) / (1,1) | (3,0) / (0.5,0.8) / (0.5,1) | (3,1) / (1,1) / (0.5,0.6) |
| v1 | V3_ruleA_l2_reuseTrel | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) |
| v1 | V4_ruleA_mae_reuseTrel | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) |
| freqtime_mix | V0_legacy_mse | (0.5,0) / (0.5,1) / (0.5,0.6) | (1.5,0.4) / (0.5,0.8) / (0.5,1) | (0.5,0) / (0.5,0.8) / (0.5,0.8) |
| freqtime_mix | V1_ruleA_mse | (0.5,0) / (0.5,1) / (0.5,0.6) | (0.5,0) / (0.5,0.8) / (0.5,1) | (0.5,0) / (0.5,0.8) / (0.5,0.8) |
| freqtime_mix | V2_ruleA_l2_fullgrid | (3,1) / (0.5,1) / (1,1) | (3,0) / (0.5,0.8) / (0.5,1) | (3,1) / (0.5,0.8) / (0.5,0.6) |
| freqtime_mix | V3_ruleA_l2_reuseTrel | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) |
| freqtime_mix | V4_ruleA_mae_reuseTrel | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) |
| geo_softce | V0_legacy_mse | (0.5,0) / (0.5,0.8) / (1,1) | (1,0.8) / (0.5,0.8) / (0.5,1) | (2,1) / (0.5,0.8) / (0.5,0.6) |
| geo_softce | V1_ruleA_mse | (0.5,0) / (0.5,0.8) / (1,1) | (0.5,0) / (0.5,0.8) / (0.5,1) | (2,1) / (0.5,0.8) / (0.5,0.6) |
| geo_softce | V2_ruleA_l2_fullgrid | (3,1) / (0.5,1) / (1,1) | (3,0) / (0.5,0.8) / (0.5,1) | (3,1) / (1,1) / (0.5,0.6) |
| geo_softce | V3_ruleA_l2_reuseTrel | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) |
| geo_softce | V4_ruleA_mae_reuseTrel | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) |
| geo_proto_e2e | V0_legacy_mse | (0.5,0) / (0.5,0.8) / (1,1) | (1,0.8) / (0.5,0.8) / (0.5,1) | (3,0.8) / (0.5,0.6) / (0.5,0.6) |
| geo_proto_e2e | V1_ruleA_mse | (0.5,0) / (0.5,0.8) / (1,1) | (0.5,0) / (0.5,0.8) / (0.5,1) | (3,0.8) / (0.5,0.6) / (0.5,0.6) |
| geo_proto_e2e | V2_ruleA_l2_fullgrid | (3,1) / (0.5,0.8) / (1,1) | (3,0) / (1,1) / (0.5,1) | (3,1) / (1,1) / (1,1) |
| geo_proto_e2e | V3_ruleA_l2_reuseTrel | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) |
| geo_proto_e2e | V4_ruleA_mae_reuseTrel | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,1) | (1,0) / (1,1) / (1,0.8) |

### Revised v2 freeze decision

| geo_proto_e2e physical variant | Root ≤ 180.4 mm | Four overall endpoints ≤ v1 | Rooms passing all four | Verdict |
|---|---|---|---|---|
| V1_ruleA_mse | False | False | 1/3 | FAIL |
| V2_ruleA_l2_fullgrid | False | False | 1/3 | FAIL |
| V3_ruleA_l2_reuseTrel | False | False | 1/3 | FAIL |
| V4_ruleA_mae_reuseTrel | False | False | 1/3 | FAIL |

**Freeze verdict: FAIL.** No held scores were used to tune any router. V0 reproduced all four stored reference models. Permutation hash: **4923349**.
vs v1 per-row four endpoints; vs constant and permutation jointly across all rows. [Full JSON](phys_root_router_results.json) · [CSV](phys_root_router_summary.csv).
