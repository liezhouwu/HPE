# V4 H1 — Lag and Linear-Amplitude Dynamic Audit

**smoke / all** · 162 clips, 6 subjects, 214.44 s.

**Smoke only — six subjects, two epochs; no decision on H1 or historical parity.**

Raw MAT opens / unique: 48114 / 48114; violations: 0.
Seconds by stage: {'extract': 188.55278709996492, 'partA': 9.907181899994612, 'partB': 9.330376700032502, 'partC': 3.4990932000800967}.
Resident float32 spectrograms: 19.44 MB.

## Part A — Guarded within-clip lag scan
162 clips; 24/23 anchors; packet overlap=0.
![Root dRoot lag curve](partA_lag_gap16.svg)

![Lag distribution](lag_distribution.svg)

| Room / mode | Clip lag mode | Median | IQR | Fraction −5 to −3 | Subject median | Root-optimal lag (room mean) | Rel-optimal lag |
|---|---:|---:|---|---:|---:|---:|---:|
| E01 / legacy_db | [0] | -1.0 | [-4.0, 0.0] | 29.6% | -4.0 | -5 | -4 |
| E01 / linear_amp | [0] | 0.0 | [-3.75, 0.0] | 33.3% | -5.0 | -5 | -5 |
| E02 / legacy_db | [0] | -1.5 | [-4.0, 0.0] | 33.3% | -4.0 | -4 | -4 |
| E02 / linear_amp | [0] | -1.0 | [-4.0, 0.0] | 38.9% | -4.0 | -4 | -4 |
| E03 / legacy_db | [0] | -1.0 | [-4.0, 0.0] | 37.0% | -4.0 | -4 | -5 |
| E03 / linear_amp | [0] | -1.0 | [-4.0, 0.0] | 40.7% | -4.0 | -4 | -3 |

| Mode / window | Lag 0 dRoot | Lag −4 dRoot | Lag 0 Rel | Lag −4 Rel |
|---|---:|---:|---:|---:|
| legacy_db/full31 | 57.908 | 51.194 | 59.325 | 55.786 |
| legacy_db/first15 | 59.217 | 55.830 | 60.582 | 59.219 |
| legacy_db/last15 | 57.764 | 56.211 | 60.499 | 58.740 |
| linear_amp/full31 | 58.464 | 51.745 | 59.746 | 56.276 |
| linear_amp/first15 | 59.743 | 56.325 | 60.417 | 59.481 |
| linear_amp/last15 | 58.436 | 56.023 | 60.078 | 58.646 |

| Mode / lag | Arm | dRoot | Rel |
|---|---|---:|---:|
| legacy_db / -4 | ridge | 51.194 | 55.786 |
| legacy_db / -4 | static_median | 57.944 | 59.325 |
| legacy_db / -4 | static_mean | 59.124 | 60.036 |
| legacy_db / -4 | time_reverse | 61.872 | 62.762 |
| legacy_db / -4 | half_roll | 62.952 | 64.045 |
| legacy_db / -4 | recording_frame_shuffle | 62.231 | 63.488 |
| legacy_db / 0 | ridge | 57.908 | 59.325 |
| legacy_db / 0 | static_median | 57.944 | 59.325 |
| legacy_db / 0 | static_mean | 59.124 | 60.036 |
| legacy_db / 0 | time_reverse | 59.617 | 60.628 |
| legacy_db / 0 | half_roll | 62.548 | 62.154 |
| legacy_db / 0 | recording_frame_shuffle | 61.716 | 61.232 |
| linear_amp / -4 | ridge | 51.745 | 56.276 |
| linear_amp / -4 | static_median | 57.944 | 59.325 |
| linear_amp / -4 | static_mean | 59.124 | 60.036 |
| linear_amp / -4 | time_reverse | 62.158 | 62.022 |
| linear_amp / -4 | half_roll | 63.798 | 62.956 |
| linear_amp / -4 | recording_frame_shuffle | 62.431 | 62.749 |
| linear_amp / 0 | ridge | 58.464 | 59.746 |
| linear_amp / 0 | static_median | 57.944 | 59.325 |
| linear_amp / 0 | static_mean | 59.124 | 60.036 |
| linear_amp / 0 | time_reverse | 60.423 | 60.787 |
| linear_amp / 0 | half_roll | 62.343 | 61.480 |
| linear_amp / 0 | recording_frame_shuffle | 61.641 | 61.024 |

Overall lag scans and per-clip minima are descriptive. Scattered lags or different half-window optima do not establish a fixed hardware delay.

## Part B — Historical-grid replay and frame-centered 2×2
| Arm | Abs | Root | Rel | PA | Root RMSE X/Y/Z | Top-1 / Top-3 (%) | dRoot | dRoot RMSE X/Y/Z | dRoot R² X/Y/Z |
|---|---:|---:|---:|---:|---|---|---:|---|---|
| const_sentinel | 258.715 | 221.871 | 115.231 | 103.434 | 181.934 / 83.735 / 144.943 | — | — | — | — |
| action_static_oracle | 240.625 | 221.871 | 82.974 | 67.660 | 181.934 / 83.735 / 144.943 | — | — | — | — |
| B0 | 257.220 | 221.006 | 114.214 | 101.834 | 181.934 / 82.622 / 144.028 | 14.198 / 43.210 | — | — | — |
| B0_tf | 257.203 | 220.997 | 114.215 | 101.856 | 181.934 / 82.654 / 144.002 | 14.815 / 41.358 | — | — | — |
| B1 | 257.208 | 221.002 | 114.212 | 101.837 | 181.934 / 82.609 / 144.021 | 14.198 / 40.123 | — | — | — |
| B2 | 257.244 | 221.018 | 114.212 | 101.841 | 181.934 / 82.628 / 144.058 | 14.815 / 40.123 | — | — | — |
| B3 | 257.235 | 221.015 | 114.236 | 101.871 | 181.934 / 82.640 / 144.057 | 14.198 / 42.593 | — | — | — |
| B3_clip_label_shuffle | 259.007 | 222.217 | 115.354 | 103.418 | 181.934 / 83.626 / 145.693 | 4.321 / 11.728 | — | — | — |

B0 minus historical 27.90% / 112.111 mm: -13.702 pp / +2.103 mm.
B0 uses uniform starts; B0_tf is the aligned legacy zero-lag corner used for all factorial contrasts. B0_tf vs B0 isolates the grid. The TF105 branch is unchanged across the main arms; all historic hyperparameters are fixed.
The historical arm uses three refit members and 80 epochs; seed-42-only is not required to reproduce the ensemble exactly.
Multi-seed follow-up trigger: not applied in smoke.

## Part C — Framewise 2×2 and controls
| Arm | Abs | Root | Rel | PA | Root RMSE X/Y/Z | Top-1 / Top-3 (%) | dRoot | dRoot RMSE X/Y/Z | dRoot R² X/Y/Z |
|---|---:|---:|---:|---:|---|---|---:|---|---|
| const_sentinel | 258.715 | 221.871 | 115.231 | 103.434 | 181.934 / 83.735 / 144.943 | — | 52.762 | 79.604 / 38.928 / 35.565 | 0.000 / 0.000 / 0.000 |
| zero_dynamic_median | 258.715 | 221.871 | 115.231 | 103.434 | 181.934 / 83.735 / 144.943 | — | 52.762 | 79.604 / 38.928 / 35.565 | 0.000 / 0.000 / 0.000 |
| action_static_oracle | 240.625 | 221.871 | 82.974 | 67.660 | 181.934 / 83.735 / 144.943 | — | 52.762 | 79.604 / 38.928 / 35.565 | 0.000 / 0.000 / 0.000 |
| C0 | 409.465 | 253.696 | 315.689 | 252.489 | 196.454 / 114.548 / 163.822 | — | 143.076 | 108.770 / 87.321 / 84.226 | -0.867 / -4.032 / -4.609 |
| C1 | 407.961 | 253.985 | 314.643 | 251.159 | 196.283 / 115.672 / 163.924 | — | 142.935 | 108.461 / 88.791 / 84.424 | -0.856 / -4.203 / -4.635 |
| C1_time_reverse | 407.674 | 252.953 | 314.937 | 250.902 | 195.231 / 114.905 / 163.796 | — | 141.983 | 106.546 / 87.790 / 84.174 | -0.791 / -4.086 / -4.602 |
| C1_half_roll | 408.240 | 253.693 | 315.137 | 251.127 | 196.261 / 115.076 / 164.036 | — | 143.165 | 108.421 / 88.013 / 84.642 | -0.855 / -4.112 / -4.664 |
| C1_recording_frame_shuffle | 408.609 | 253.283 | 315.498 | 251.579 | 196.067 / 113.563 / 164.268 | — | 142.490 | 108.070 / 86.025 / 85.090 | -0.843 / -3.883 / -4.724 |
| C1_static_input_control | 353.564 | 224.576 | 268.510 | 222.266 | 183.586 / 87.231 / 145.763 | — | 66.787 | 83.310 / 45.967 / 38.772 | -0.095 / -0.394 / -0.188 |
| C2 | 416.524 | 254.575 | 325.407 | 253.851 | 196.114 / 115.508 / 164.378 | — | 144.066 | 108.155 / 88.577 / 85.302 | -0.846 / -4.178 / -4.753 |
| C3 | 415.912 | 255.228 | 322.757 | 250.909 | 196.832 / 117.306 / 164.197 | — | 145.252 | 109.451 / 90.910 / 84.953 | -0.890 / -4.454 / -4.706 |
| C3_time_reverse | 415.425 | 254.903 | 322.919 | 250.971 | 196.342 / 116.571 / 164.636 | — | 145.396 | 108.567 / 89.959 / 85.799 | -0.860 / -4.340 / -4.820 |
| C3_half_roll | 415.224 | 254.534 | 322.830 | 250.771 | 196.135 / 117.041 / 164.257 | — | 144.839 | 108.192 / 90.567 / 85.068 | -0.847 / -4.413 / -4.721 |
| C3_recording_frame_shuffle | 415.311 | 254.269 | 323.041 | 251.227 | 195.930 / 115.274 / 165.076 | — | 144.485 | 107.820 / 88.272 / 86.639 | -0.835 / -4.142 / -4.934 |
| C3_static_input_control | 357.145 | 224.168 | 272.289 | 219.892 | 183.134 / 87.132 / 145.795 | — | 64.808 | 82.310 / 45.780 / 38.889 | -0.069 / -0.383 / -0.196 |
| C3_clip_label_shuffle | 540.888 | 297.822 | 445.595 | 304.021 | 218.423 / 149.803 / 192.297 | — | 211.120 | 144.725 / 130.172 / 131.280 | -2.305 / -10.182 / -12.625 |

C reuses 128 packets (1.28 s), so very fast motion may be smoothed. Absolute pose uses a frozen source root plus the predicted zero-mean dynamic root. dRoot truth is centered by its own clip mean for scoring only.
Historical reference rulers (not hard assertions): Clip-Static dRoot 53.510 mm; Action-Static Rel 81.547 mm.

| Arm | dRoot gain vs source geometric median zero-dynamic (mm) |
|---|---:|
| C0 | -90.315 |
| C1 | -90.173 |
| C2 | -91.304 |
| C3 | -92.490 |

## Preregistered H1 gate
C1 or C3 must improve dRoot or Rel by ≥5.0 mm over C0, with Holm p<0.05, and strictly beat each of its own time_reverse, half_roll and static_input_control on that same endpoint.
| Arm | Endpoint | Gain vs C0 | Holm p | Gains vs reverse / roll / static | Pass (numeric only in smoke) |
|---|---|---:|---:|---|---|
| C1 | d_root_err_mm | +0.142 | 1.00000 | -0.951 / +0.230 / -76.147 | False |
| C1 | rel_mpjpe_mm | +1.046 | 1.00000 | +0.295 / +0.494 / -46.133 | False |
| C3 | d_root_err_mm | -2.175 | 1.00000 | +0.144 / -0.413 / -80.444 | False |
| C3 | rel_mpjpe_mm | -7.069 | 1.00000 | +0.162 / +0.072 / -50.469 | False |

Decision: **smoke_not_inferential**.

Per-room/subject metrics and paired tests: JSON and section CSVs. [Source audit](h1_audit.md).
