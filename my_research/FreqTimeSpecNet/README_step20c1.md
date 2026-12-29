# Step 20c-1: E01–E03 FreqTimeSpecNet

Completed arms: spec_gn_mix, freqtime_base, freqtime_mix.
Source-selected best arm: `freqtime_mix`. Incomplete arms are not ranked.
All errors in mm; deltas are new minus reference. One Holm family across reported endpoints.
Historical TF105 logits are unscaled then recalibrated on the existing fold-local source OOF.
Outer relative/root prototypes retain Step 20a fit-only geometry.

| Pose arm | abs | pelvis | relative | PA |
|---|---:|---:|---:|---:|
| old_const_root_cnn_rel | 226.633 | 183.267 | 113.441 | 99.622 |
| old_const_root_tf105_rel | 226.517 | 183.267 | 113.096 | 98.987 |
| old_ours_frozen | 223.846 | 180.410 | 112.603 | 98.480 |
| const_root_cnn_rel_spec_gn_mix | 226.916 | 183.267 | 114.376 | 100.814 |
| const_root_fused_rel_spec_gn_mix | 226.219 | 183.267 | 112.820 | 98.740 |
| ours_spec_gn_mix | 224.637 | 181.270 | 112.820 | 98.740 |
| const_root_cnn_rel_freqtime_base | 226.704 | 183.267 | 114.043 | 100.591 |
| const_root_fused_rel_freqtime_base | 225.869 | 183.267 | 112.570 | 98.475 |
| ours_freqtime_base | 224.347 | 181.130 | 112.570 | 98.475 |
| const_root_cnn_rel_freqtime_mix | 226.427 | 183.267 | 113.640 | 100.049 |
| const_root_fused_rel_freqtime_mix | 225.866 | 183.267 | 112.470 | 98.348 |
| ours_freqtime_mix | 223.886 | 180.637 | 112.470 | 98.348 |
| ours_best_perm | 231.850 | 186.521 | 117.731 | 103.842 |

| Encoder | Logits | Split | Top-1 % | Top-3 % | Top-5 % | Macro F1 % | NLL | H/log 27 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| spec_gn_mix | cnn | E01 | 12.9630 | 32.9630 | 52.2222 | 7.4039 | 2.5971 | 0.7225 |
| spec_gn_mix | cnn | E02 | 15.1852 | 32.2222 | 46.6667 | 11.8715 | 3.1901 | 0.6560 |
| spec_gn_mix | cnn | E03 | 12.5926 | 33.3333 | 50.7407 | 8.4646 | 2.7179 | 0.8107 |
| spec_gn_mix | cnn | overall | 13.5802 | 32.8395 | 49.8765 | 10.1247 | 2.8350 | 0.7297 |
| spec_gn_mix | tf | E01 | 27.4074 | 60.7407 | 75.5556 | 24.4152 | 2.2099 | 0.5500 |
| spec_gn_mix | tf | E02 | 22.9630 | 40.7407 | 59.6296 | 21.2359 | 3.1938 | 0.5477 |
| spec_gn_mix | tf | E03 | 20.7407 | 43.7037 | 60.3704 | 18.7864 | 2.6418 | 0.5957 |
| spec_gn_mix | tf | overall | 23.7037 | 48.3951 | 65.1852 | 22.6237 | 2.6818 | 0.5645 |
| spec_gn_mix | fused | E01 | 28.5185 | 60.7407 | 74.0741 | 24.4521 | 2.1088 | 0.6096 |
| spec_gn_mix | fused | E02 | 22.5926 | 41.4815 | 58.5185 | 21.1569 | 2.9694 | 0.5896 |
| spec_gn_mix | fused | E03 | 21.4815 | 45.9259 | 62.5926 | 19.5973 | 2.4782 | 0.6621 |
| spec_gn_mix | fused | overall | 24.1975 | 49.3827 | 65.0617 | 22.8526 | 2.5188 | 0.6205 |
| spec_gn_mix | cnn_seed42 | E01 | 11.4815 | 32.2222 | 51.4815 | 6.3293 | 2.6412 | 0.7296 |
| spec_gn_mix | cnn_seed42 | E02 | 13.7037 | 31.4815 | 45.5556 | 10.1652 | 3.2706 | 0.6608 |
| spec_gn_mix | cnn_seed42 | E03 | 11.1111 | 30.7407 | 46.2963 | 6.2261 | 2.7763 | 0.8121 |
| spec_gn_mix | cnn_seed42 | overall | 12.0988 | 31.4815 | 47.7778 | 8.2672 | 2.8960 | 0.7342 |
| spec_gn_mix | cnn_seed43 | E01 | 14.0741 | 35.5556 | 50.0000 | 9.2716 | 2.5598 | 0.7069 |
| spec_gn_mix | cnn_seed43 | E02 | 13.7037 | 29.2593 | 44.0741 | 10.2548 | 3.2044 | 0.6465 |
| spec_gn_mix | cnn_seed43 | E03 | 11.1111 | 28.8889 | 44.4444 | 8.4600 | 2.7321 | 0.8012 |
| spec_gn_mix | cnn_seed43 | overall | 12.9630 | 31.2346 | 46.1728 | 10.0537 | 2.8321 | 0.7182 |
| spec_gn_mix | cnn_seed44 | E01 | 11.4815 | 28.8889 | 48.5185 | 5.2374 | 2.7288 | 0.7170 |
| spec_gn_mix | cnn_seed44 | E02 | 12.5926 | 30.0000 | 45.5556 | 9.4528 | 3.2858 | 0.6441 |
| spec_gn_mix | cnn_seed44 | E03 | 13.7037 | 28.8889 | 41.8519 | 9.2509 | 2.8409 | 0.8010 |
| spec_gn_mix | cnn_seed44 | overall | 12.5926 | 29.2593 | 45.3086 | 8.9544 | 2.9519 | 0.7207 |
| freqtime_base | cnn | E01 | 27.0370 | 55.1852 | 72.5926 | 24.5496 | 2.3808 | 0.7974 |
| freqtime_base | cnn | E02 | 21.1111 | 47.0370 | 63.7037 | 19.0031 | 2.6275 | 0.7953 |
| freqtime_base | cnn | E03 | 19.2593 | 40.7407 | 55.9259 | 18.7938 | 3.0791 | 0.5453 |
| freqtime_base | cnn | overall | 22.4691 | 47.6543 | 64.0741 | 21.5780 | 2.6958 | 0.7126 |
| freqtime_base | tf | E01 | 27.4074 | 60.7407 | 75.5556 | 24.4152 | 2.2099 | 0.5500 |
| freqtime_base | tf | E02 | 22.9630 | 40.7407 | 59.6296 | 21.2359 | 3.1938 | 0.5477 |
| freqtime_base | tf | E03 | 20.7407 | 43.7037 | 60.3704 | 18.7864 | 2.6418 | 0.5957 |
| freqtime_base | tf | overall | 23.7037 | 48.3951 | 65.1852 | 22.6237 | 2.6818 | 0.5645 |
| freqtime_base | fused | E01 | 32.5926 | 67.0370 | 81.4815 | 29.1258 | 1.9764 | 0.6643 |
| freqtime_base | fused | E02 | 23.3333 | 46.6667 | 61.4815 | 21.1740 | 2.8338 | 0.6050 |
| freqtime_base | fused | E03 | 22.5926 | 52.5926 | 64.0741 | 21.2585 | 2.4672 | 0.6131 |
| freqtime_base | fused | overall | 26.1728 | 55.4321 | 69.0123 | 24.7552 | 2.4258 | 0.6275 |
| freqtime_base | cnn_seed42 | E01 | 22.2222 | 50.7407 | 65.9259 | 18.9180 | 2.5470 | 0.7181 |
| freqtime_base | cnn_seed42 | E02 | 20.3704 | 44.8148 | 56.6667 | 18.4481 | 2.8271 | 0.7444 |
| freqtime_base | cnn_seed42 | E03 | 17.0370 | 41.4815 | 50.7407 | 15.9002 | 3.7063 | 0.4518 |
| freqtime_base | cnn_seed42 | overall | 19.8765 | 45.6790 | 57.7778 | 18.6644 | 3.0268 | 0.6381 |
| freqtime_base | cnn_seed43 | E01 | 22.9630 | 50.3704 | 65.9259 | 21.4357 | 2.5940 | 0.7409 |
| freqtime_base | cnn_seed43 | E02 | 15.9259 | 41.4815 | 54.8148 | 14.5305 | 2.8725 | 0.7147 |
| freqtime_base | cnn_seed43 | E03 | 13.3333 | 31.1111 | 43.3333 | 12.8663 | 4.1965 | 0.4620 |
| freqtime_base | cnn_seed43 | overall | 17.4074 | 40.9877 | 54.6914 | 17.0490 | 3.2210 | 0.6392 |
| freqtime_base | cnn_seed44 | E01 | 21.4815 | 44.4444 | 57.7778 | 19.3879 | 2.7369 | 0.7471 |
| freqtime_base | cnn_seed44 | E02 | 17.7778 | 38.1481 | 52.2222 | 15.7608 | 2.9534 | 0.7319 |
| freqtime_base | cnn_seed44 | E03 | 20.0000 | 37.7778 | 50.7407 | 19.0844 | 3.7371 | 0.4393 |
| freqtime_base | cnn_seed44 | overall | 19.7531 | 40.1235 | 53.5802 | 18.6749 | 3.1425 | 0.6394 |
| freqtime_mix | cnn | E01 | 25.9259 | 59.6296 | 78.5185 | 23.9583 | 2.2288 | 0.7217 |
| freqtime_mix | cnn | E02 | 24.8148 | 47.0370 | 61.4815 | 22.8624 | 2.6464 | 0.7799 |
| freqtime_mix | cnn | E03 | 23.7037 | 44.8148 | 62.2222 | 22.1558 | 2.6367 | 0.7836 |
| freqtime_mix | cnn | overall | 24.8148 | 50.4938 | 67.4074 | 23.7842 | 2.5040 | 0.7618 |
| freqtime_mix | tf | E01 | 27.4074 | 60.7407 | 75.5556 | 24.4152 | 2.2099 | 0.5500 |
| freqtime_mix | tf | E02 | 22.9630 | 40.7407 | 59.6296 | 21.2359 | 3.1938 | 0.5477 |
| freqtime_mix | tf | E03 | 20.7407 | 43.7037 | 60.3704 | 18.7864 | 2.6418 | 0.5957 |
| freqtime_mix | tf | overall | 23.7037 | 48.3951 | 65.1852 | 22.6237 | 2.6818 | 0.5645 |
| freqtime_mix | fused | E01 | 32.5926 | 67.4074 | 82.9630 | 29.2304 | 1.9244 | 0.6395 |
| freqtime_mix | fused | E02 | 22.9630 | 44.8148 | 62.2222 | 21.1174 | 2.8551 | 0.6010 |
| freqtime_mix | fused | E03 | 27.4074 | 52.9630 | 65.9259 | 25.5501 | 2.3418 | 0.7016 |
| freqtime_mix | fused | overall | 27.6543 | 55.0617 | 70.3704 | 25.9346 | 2.3738 | 0.6474 |
| freqtime_mix | cnn_seed42 | E01 | 23.7037 | 51.8519 | 67.0370 | 21.4490 | 2.5092 | 0.6492 |
| freqtime_mix | cnn_seed42 | E02 | 25.1852 | 42.9630 | 54.0741 | 23.2459 | 2.8630 | 0.7027 |
| freqtime_mix | cnn_seed42 | E03 | 22.2222 | 42.9630 | 54.8148 | 20.9494 | 2.8167 | 0.6948 |
| freqtime_mix | cnn_seed42 | overall | 23.7037 | 45.9259 | 58.6420 | 22.6066 | 2.7296 | 0.6822 |
| freqtime_mix | cnn_seed43 | E01 | 24.8148 | 47.0370 | 62.9630 | 24.6454 | 2.6365 | 0.6458 |
| freqtime_mix | cnn_seed43 | E02 | 20.7407 | 41.1111 | 53.3333 | 19.2680 | 2.9809 | 0.6952 |
| freqtime_mix | cnn_seed43 | E03 | 17.7778 | 37.7778 | 51.1111 | 16.5874 | 3.0296 | 0.7271 |
| freqtime_mix | cnn_seed43 | overall | 21.1111 | 41.9753 | 55.8025 | 20.6899 | 2.8823 | 0.6894 |
| freqtime_mix | cnn_seed44 | E01 | 21.1111 | 48.5185 | 68.8889 | 19.4613 | 2.4746 | 0.6620 |
| freqtime_mix | cnn_seed44 | E02 | 18.1481 | 38.5185 | 50.7407 | 16.8750 | 3.0367 | 0.7292 |
| freqtime_mix | cnn_seed44 | E03 | 19.2593 | 39.2593 | 47.7778 | 18.2607 | 2.9620 | 0.7238 |
| freqtime_mix | cnn_seed44 | overall | 19.5062 | 42.0988 | 55.8025 | 18.4289 | 2.8244 | 0.7050 |

| Contrast | Endpoint | Delta | Wins | Holm p |
|---|---|---:|---:|---:|
| const_root_cnn_rel_spec_gn_mix vs old_const_root_cnn_rel | rel_mpjpe_mm | +0.935 | 6/30 | 0.01600 |
| const_root_cnn_rel_spec_gn_mix vs old_const_root_cnn_rel | pa_mpjpe_mm | +1.192 | 5/30 | 0.00280 |
| const_root_fused_rel_spec_gn_mix vs old_const_root_cnn_rel | rel_mpjpe_mm | -0.620 | 21/30 | 0.32227 |
| const_root_fused_rel_spec_gn_mix vs old_const_root_cnn_rel | pa_mpjpe_mm | -0.882 | 22/30 | 0.04480 |
| ours_spec_gn_mix vs old_ours_frozen | abs_mpjpe_mm | +0.791 | 9/30 | 0.07499 |
| ours_spec_gn_mix vs old_ours_frozen | root_err_mm | +0.860 | 5/30 | 0.07499 |
| ours_spec_gn_mix vs old_ours_frozen | rel_mpjpe_mm | +0.217 | 9/30 | 0.43696 |
| ours_spec_gn_mix vs old_ours_frozen | pa_mpjpe_mm | +0.259 | 11/30 | 0.43696 |
| const_root_cnn_rel_freqtime_base vs old_const_root_cnn_rel | rel_mpjpe_mm | +0.602 | 9/30 | 0.04420 |
| const_root_cnn_rel_freqtime_base vs old_const_root_cnn_rel | pa_mpjpe_mm | +0.969 | 7/30 | 0.00460 |
| const_root_fused_rel_freqtime_base vs old_const_root_cnn_rel | rel_mpjpe_mm | -0.871 | 24/30 | 0.03060 |
| const_root_fused_rel_freqtime_base vs old_const_root_cnn_rel | pa_mpjpe_mm | -1.147 | 23/30 | 0.00460 |
| ours_freqtime_base vs old_ours_frozen | abs_mpjpe_mm | +0.501 | 10/30 | 0.22918 |
| ours_freqtime_base vs old_ours_frozen | root_err_mm | +0.720 | 10/30 | 0.12349 |
| ours_freqtime_base vs old_ours_frozen | rel_mpjpe_mm | -0.033 | 16/30 | 1.00000 |
| ours_freqtime_base vs old_ours_frozen | pa_mpjpe_mm | -0.005 | 17/30 | 1.00000 |
| const_root_cnn_rel_freqtime_mix vs old_const_root_cnn_rel | rel_mpjpe_mm | +0.200 | 14/30 | 1.00000 |
| const_root_cnn_rel_freqtime_mix vs old_const_root_cnn_rel | pa_mpjpe_mm | +0.428 | 11/30 | 0.74153 |
| const_root_fused_rel_freqtime_mix vs old_const_root_cnn_rel | rel_mpjpe_mm | -0.970 | 24/30 | 0.01600 |
| const_root_fused_rel_freqtime_mix vs old_const_root_cnn_rel | pa_mpjpe_mm | -1.274 | 24/30 | 0.00630 |
| ours_freqtime_mix vs old_ours_frozen | abs_mpjpe_mm | +0.040 | 16/30 | 1.00000 |
| ours_freqtime_mix vs old_ours_frozen | root_err_mm | +0.227 | 14/30 | 1.00000 |
| ours_freqtime_mix vs old_ours_frozen | rel_mpjpe_mm | -0.133 | 17/30 | 1.00000 |
| ours_freqtime_mix vs old_ours_frozen | pa_mpjpe_mm | -0.133 | 16/30 | 1.00000 |
| ours_freqtime_mix vs ours_best_perm | abs_mpjpe_mm | -7.965 | 28/30 | 0.00280 |
| ours_freqtime_mix vs ours_best_perm | root_err_mm | -5.884 | 27/30 | 0.00280 |
| ours_freqtime_mix vs ours_best_perm | rel_mpjpe_mm | -5.261 | 30/30 | 0.00280 |
| ours_freqtime_mix vs ours_best_perm | pa_mpjpe_mm | -5.494 | 30/30 | 0.00280 |

| Action | Arm | Reference | Δ relative | Δ PA |
|---|---|---|---:|---:|
| A01 | const_root_cnn_rel_freqtime_mix | const_root_cnn_rel | -0.312 | -0.186 |
| A01 | const_root_cnn_rel_freqtime_mix | const_root_tf105_rel | +11.909 | +13.648 |
| A01 | ours_freqtime_mix | const_root_cnn_rel | -9.952 | -11.272 |
| A01 | ours_freqtime_mix | const_root_tf105_rel | +2.269 | +2.561 |
| A09 | const_root_cnn_rel_freqtime_mix | const_root_cnn_rel | -0.295 | -0.079 |
| A09 | const_root_cnn_rel_freqtime_mix | const_root_tf105_rel | +9.094 | +11.328 |
| A09 | ours_freqtime_mix | const_root_cnn_rel | -7.472 | -8.758 |
| A09 | ours_freqtime_mix | const_root_tf105_rel | +1.916 | +2.649 |
| A10 | const_root_cnn_rel_freqtime_mix | const_root_cnn_rel | -0.308 | -0.464 |
| A10 | const_root_cnn_rel_freqtime_mix | const_root_tf105_rel | +2.165 | +2.501 |
| A10 | ours_freqtime_mix | const_root_cnn_rel | -3.100 | -3.448 |
| A10 | ours_freqtime_mix | const_root_tf105_rel | -0.626 | -0.483 |
| A14 | const_root_cnn_rel_freqtime_mix | const_root_cnn_rel | -4.233 | -4.652 |
| A14 | const_root_cnn_rel_freqtime_mix | const_root_tf105_rel | -2.184 | -2.198 |
| A14 | ours_freqtime_mix | const_root_cnn_rel | -2.957 | -3.520 |
| A14 | ours_freqtime_mix | const_root_tf105_rel | -0.908 | -1.067 |
| A26 | const_root_cnn_rel_freqtime_mix | const_root_cnn_rel | -4.434 | -5.950 |
| A26 | const_root_cnn_rel_freqtime_mix | const_root_tf105_rel | +0.613 | +0.718 |
| A26 | ours_freqtime_mix | const_root_cnn_rel | -8.844 | -11.760 |
| A26 | ours_freqtime_mix | const_root_tf105_rel | -3.797 | -5.092 |

Per-fold calibration, action/group metrics and all other results: [JSON](step20c1_E01_E03.json).
