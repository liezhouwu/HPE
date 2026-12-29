# V4 H1 — Lag and Linear-Amplitude Dynamic Audit

**full / all** · 810 clips, 30 subjects, 1591.57 s.

**H1: H1_marginal_or_not_cross_room** (see the preregistered gate below).

Raw MAT opens / unique: 240570 / 240570; violations: 0.
Seconds by stage: {'extract': 844.3500228000339, 'partA': 24.146196299931034, 'partB': 638.2588135001715, 'partC': 78.34722130000591}.
Resident float32 spectrograms: 97.20 MB.

## Part A — Guarded within-clip lag scan
270 clips; 24/23 anchors; packet overlap=0.
![Root dRoot lag curve](partA_lag_gap16.svg)

![Lag distribution](lag_distribution.svg)

| Room / mode | Clip lag mode | Median | IQR | Fraction −5 to −3 | Subject median | Root-optimal lag (room mean) | Rel-optimal lag |
|---|---:|---:|---|---:|---:|---:|---:|
| E01 / legacy_db | [0] | -1.0 | [-4.0, 0.0] | 33.3% | -4.0 | -5 | -4 |
| E01 / linear_amp | [0] | -2.0 | [-4.0, 0.0] | 41.1% | -4.0 | -4 | -4 |
| E02 / legacy_db | [0] | -2.0 | [-4.0, 0.0] | 31.1% | -4.0 | -4 | -4 |
| E02 / linear_amp | [0] | -1.5 | [-4.0, 0.0] | 40.0% | -4.0 | -4 | -4 |
| E03 / legacy_db | [0] | -1.0 | [-4.0, 0.0] | 38.9% | -4.0 | -4 | -3 |
| E03 / linear_amp | [0] | -1.0 | [-4.0, 0.0] | 34.4% | -3.0 | -3 | -5 |

| Mode / window | Lag 0 dRoot | Lag −4 dRoot | Lag 0 Rel | Lag −4 Rel |
|---|---:|---:|---:|---:|
| legacy_db/full31 | 57.581 | 52.208 | 62.175 | 58.364 |
| legacy_db/first15 | 58.915 | 56.264 | 63.097 | 61.737 |
| legacy_db/last15 | 57.907 | 56.839 | 62.436 | 61.743 |
| linear_amp/full31 | 58.234 | 52.628 | 62.725 | 59.337 |
| linear_amp/first15 | 58.902 | 56.736 | 63.093 | 62.418 |
| linear_amp/last15 | 58.281 | 56.653 | 62.946 | 62.300 |

| Mode / lag | Arm | dRoot | Rel |
|---|---|---:|---:|
| legacy_db / -4 | ridge | 52.208 | 58.364 |
| legacy_db / -4 | static_median | 58.205 | 62.142 |
| legacy_db / -4 | static_mean | 58.964 | 62.749 |
| legacy_db / -4 | time_reverse | 62.268 | 65.028 |
| legacy_db / -4 | half_roll | 62.379 | 65.665 |
| legacy_db / -4 | recording_frame_shuffle | 62.725 | 65.368 |
| legacy_db / 0 | ridge | 57.581 | 62.175 |
| legacy_db / 0 | static_median | 58.205 | 62.142 |
| legacy_db / 0 | static_mean | 58.964 | 62.749 |
| legacy_db / 0 | time_reverse | 60.340 | 64.042 |
| legacy_db / 0 | half_roll | 61.162 | 63.988 |
| legacy_db / 0 | recording_frame_shuffle | 60.954 | 64.005 |
| linear_amp / -4 | ridge | 52.628 | 59.337 |
| linear_amp / -4 | static_median | 58.205 | 62.142 |
| linear_amp / -4 | static_mean | 58.964 | 62.749 |
| linear_amp / -4 | time_reverse | 62.966 | 64.671 |
| linear_amp / -4 | half_roll | 63.574 | 65.433 |
| linear_amp / -4 | recording_frame_shuffle | 62.728 | 65.032 |
| linear_amp / 0 | ridge | 58.234 | 62.725 |
| linear_amp / 0 | static_median | 58.205 | 62.142 |
| linear_amp / 0 | static_mean | 58.964 | 62.749 |
| linear_amp / 0 | time_reverse | 61.192 | 64.293 |
| linear_amp / 0 | half_roll | 60.951 | 63.863 |
| linear_amp / 0 | recording_frame_shuffle | 60.887 | 63.939 |

Overall lag scans and per-clip minima are descriptive. Scattered lags or different half-window optima do not establish a fixed hardware delay.

## Part B — Historical-grid replay and frame-centered 2×2
| Arm | Abs | Root | Rel | PA | Root RMSE X/Y/Z | Top-1 / Top-3 (%) | dRoot | dRoot RMSE X/Y/Z | dRoot R² X/Y/Z |
|---|---:|---:|---:|---:|---|---|---:|---|---|
| const_sentinel | 227.957 | 183.267 | 115.357 | 102.716 | 154.935 / 75.934 / 122.361 | — | — | — | — |
| action_static_oracle | 208.421 | 183.267 | 81.094 | 65.590 | 154.935 / 75.934 / 122.361 | — | — | — | — |
| B0 | 223.765 | 180.697 | 112.230 | 98.018 | 154.935 / 73.294 / 118.933 | 27.654 / 55.679 | — | — | — |
| B0_tf | 223.533 | 180.586 | 111.988 | 97.805 | 154.935 / 73.232 / 118.558 | 28.148 / 57.407 | — | — | — |
| B1 | 223.266 | 180.400 | 111.811 | 97.400 | 154.935 / 72.903 / 118.528 | 27.778 / 55.679 | — | — | — |
| B2 | 224.589 | 181.549 | 112.610 | 98.474 | 154.935 / 73.960 / 120.112 | 22.963 / 47.901 | — | — | — |
| B3 | 224.661 | 181.774 | 112.468 | 98.373 | 154.935 / 73.788 / 120.371 | 23.457 / 49.012 | — | — | — |
| B3_clip_label_shuffle | 228.132 | 183.346 | 115.761 | 102.722 | 154.935 / 76.485 / 122.235 | 3.086 / 7.901 | — | — | — |

B0 minus historical 27.90% / 112.111 mm: -0.246 pp / +0.119 mm.
B0 uses uniform starts; B0_tf is the aligned legacy zero-lag corner used for all factorial contrasts. B0_tf vs B0 isolates the grid. The TF105 branch is unchanged across the main arms; all historic hyperparameters are fixed.
The historical arm uses three refit members and 80 epochs; seed-42-only is not required to reproduce the ensemble exactly.
Multi-seed follow-up trigger: False.

## Part C — Framewise 2×2 and controls
| Arm | Abs | Root | Rel | PA | Root RMSE X/Y/Z | Top-1 / Top-3 (%) | dRoot | dRoot RMSE X/Y/Z | dRoot R² X/Y/Z |
|---|---:|---:|---:|---:|---|---|---:|---|---|
| const_sentinel | 227.957 | 183.267 | 115.357 | 102.716 | 154.935 / 75.934 / 122.361 | — | 53.510 | 77.447 / 37.400 / 36.213 | 0.000 / 0.000 / 0.000 |
| zero_dynamic_median | 227.957 | 183.267 | 115.357 | 102.716 | 154.935 / 75.934 / 122.361 | — | 53.510 | 77.447 / 37.400 / 36.213 | 0.000 / 0.000 / 0.000 |
| action_static_oracle | 208.421 | 183.267 | 81.094 | 65.590 | 154.935 / 75.934 / 122.361 | — | 53.510 | 77.447 / 37.400 / 36.213 | 0.000 / 0.000 / 0.000 |
| C0 | 227.953 | 183.497 | 115.971 | 101.287 | 155.284 / 75.908 / 122.325 | — | 55.772 | 78.144 / 37.347 / 36.091 | -0.018 / 0.003 / 0.007 |
| C1 | 227.905 | 183.581 | 115.799 | 100.824 | 155.505 / 75.763 / 122.307 | — | 56.214 | 78.582 / 37.052 / 36.032 | -0.030 / 0.019 / 0.010 |
| C1_time_reverse | 228.056 | 183.359 | 116.247 | 101.406 | 154.998 / 76.036 / 122.418 | — | 56.044 | 77.573 / 37.607 / 36.406 | -0.003 / -0.011 / -0.011 |
| C1_half_roll | 228.076 | 183.410 | 116.269 | 101.444 | 155.028 / 76.041 / 122.395 | — | 56.109 | 77.633 / 37.616 / 36.329 | -0.005 / -0.012 / -0.006 |
| C1_recording_frame_shuffle | 228.116 | 183.419 | 116.280 | 101.452 | 155.058 / 76.017 / 122.396 | — | 56.079 | 77.694 / 37.568 / 36.331 | -0.006 / -0.009 / -0.007 |
| C1_static_input_control | 229.635 | 183.266 | 118.021 | 102.585 | 154.938 / 75.932 / 122.346 | — | 53.914 | 77.455 / 37.395 / 36.162 | -0.000 / 0.000 / 0.003 |
| C2 | 228.251 | 183.486 | 116.325 | 101.924 | 155.280 / 75.915 / 122.347 | — | 55.744 | 78.136 / 37.362 / 36.165 | -0.018 / 0.002 / 0.003 |
| C3 | 228.243 | 183.583 | 116.248 | 101.626 | 155.512 / 75.803 / 122.318 | — | 56.185 | 78.596 / 37.133 / 36.067 | -0.030 / 0.014 / 0.008 |
| C3_time_reverse | 228.287 | 183.349 | 116.581 | 102.042 | 155.004 / 76.020 / 122.401 | — | 55.947 | 77.586 / 37.574 / 36.347 | -0.004 / -0.009 / -0.007 |
| C3_half_roll | 228.280 | 183.373 | 116.586 | 102.055 | 155.005 / 76.030 / 122.382 | — | 55.972 | 77.588 / 37.594 / 36.286 | -0.004 / -0.010 / -0.004 |
| C3_recording_frame_shuffle | 228.300 | 183.391 | 116.587 | 102.050 | 155.041 / 76.004 / 122.384 | — | 55.969 | 77.660 / 37.541 / 36.291 | -0.006 / -0.008 / -0.004 |
| C3_static_input_control | 228.978 | 183.264 | 117.901 | 102.087 | 154.936 / 75.930 / 122.347 | — | 53.900 | 77.449 / 37.392 / 36.168 | -0.000 / 0.000 / 0.002 |
| C3_clip_label_shuffle | 228.519 | 183.290 | 117.307 | 103.611 | 154.947 / 75.962 / 122.364 | — | 54.949 | 77.472 / 37.456 / 36.223 | -0.001 / -0.003 / -0.001 |

C reuses 128 packets (1.28 s), so very fast motion may be smoothed. Absolute pose uses a frozen source root plus the predicted zero-mean dynamic root. dRoot truth is centered by its own clip mean for scoring only.
Historical reference rulers (not hard assertions): Clip-Static dRoot 53.510 mm; Action-Static Rel 81.547 mm.

| Arm | dRoot gain vs source geometric median zero-dynamic (mm) |
|---|---:|
| C0 | -2.262 |
| C1 | -2.704 |
| C2 | -2.233 |
| C3 | -2.675 |

## Preregistered H1 gate
C1 or C3 must improve dRoot or Rel by ≥5.0 mm over C0, with Holm p<0.05, and strictly beat each of its own time_reverse, half_roll and static_input_control on that same endpoint.
| Arm | Endpoint | Gain vs C0 | Holm p | Gains vs reverse / roll / static | Pass (numeric only in smoke) |
|---|---|---:|---:|---|---|
| C1 | d_root_err_mm | -0.442 | 0.00540 | -0.170 / -0.105 / -2.300 | False |
| C1 | rel_mpjpe_mm | +0.172 | 0.10539 | +0.449 / +0.470 / +2.222 | False |
| C3 | d_root_err_mm | -0.413 | 0.00540 | -0.238 / -0.213 / -2.286 | False |
| C3 | rel_mpjpe_mm | -0.277 | 1.00000 | +0.333 / +0.339 / +1.653 | False |

Decision: **H1_marginal_or_not_cross_room**.

Per-room/subject metrics and paired tests: JSON and section CSVs. [Source audit](h1_audit.md).
