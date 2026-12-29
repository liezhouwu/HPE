# Step 20c-2: E01–E03 GeoProtoFreqTime

正式完成臂：geo_softce, geo_proto_e2e；仅按源域 Inner-LORO 选出的最佳臂：`geo_proto_e2e`。
所有姿态误差单位 mm；差值为新方法减参照。双臂骨干相同；Arm 2 同时更改了候选正则网格，因此臂间差值不等于固定超参数下的纯损失效应。
训练根损失的原型在 Y/Z 平面单独拟合，避免 X 通过联合几何中位数间接进入根监督。推理仍用原冻结三轴规则。
Primary 保留 Step 20a 网格与 fit-only 外层原型。Fine-Grid 单独报告，不参与选臂。
Source OOF 汇总按预测实例合并，相同录像在不同外折可重复；仅 seed 42 有 OOF，43/44 仅有 held-out 结果。

## Primary：总体与逐房间汇总

| 房间 | 方法 | Abs MPJPE | 骨盆 | Rel MPJPE | PA-MPJPE |
|---|---|---:|---:|---:|---:|
| overall | old_const_root_cnn_rel | 226.633 | 183.267 | 113.441 | 99.622 |
| overall | old_const_root_tf105_rel | 226.517 | 183.267 | 113.096 | 98.987 |
| overall | old_ours_frozen | 223.846 | 180.410 | 112.603 | 98.480 |
| overall | c1_const_root_cnn_rel_freqtime_mix | 226.427 | 183.267 | 113.640 | 100.049 |
| overall | c1_ours_freqtime_mix | 223.886 | 180.637 | 112.470 | 98.348 |
| overall | const_root_cnn_rel_geo_softce | 226.267 | 183.267 | 113.214 | 99.662 |
| overall | const_root_fused_rel_geo_softce | 225.750 | 183.267 | 112.274 | 98.206 |
| overall | ours_geo_softce | 224.173 | 181.220 | 112.274 | 98.206 |
| overall | const_root_cnn_rel_geo_proto_e2e | 226.304 | 183.267 | 113.054 | 99.495 |
| overall | const_root_fused_rel_geo_proto_e2e | 225.726 | 183.267 | 112.111 | 97.943 |
| overall | ours_geo_proto_e2e | 224.119 | 181.187 | 112.111 | 97.943 |
| overall | ours_best_perm | 231.909 | 186.274 | 118.233 | 104.219 |
| E01 | old_const_root_cnn_rel | 220.267 | 175.598 | 113.917 | 100.171 |
| E01 | old_const_root_tf105_rel | 220.529 | 175.598 | 113.293 | 99.650 |
| E01 | old_ours_frozen | 216.833 | 171.465 | 112.518 | 98.557 |
| E01 | c1_const_root_cnn_rel_freqtime_mix | 220.012 | 175.598 | 113.640 | 99.983 |
| E01 | c1_ours_freqtime_mix | 216.278 | 171.141 | 112.115 | 98.144 |
| E01 | const_root_cnn_rel_geo_softce | 220.339 | 175.598 | 113.809 | 100.353 |
| E01 | const_root_fused_rel_geo_softce | 219.324 | 175.598 | 112.098 | 98.244 |
| E01 | ours_geo_softce | 216.895 | 172.081 | 112.098 | 98.244 |
| E01 | const_root_cnn_rel_geo_proto_e2e | 220.248 | 175.598 | 113.615 | 100.173 |
| E01 | const_root_fused_rel_geo_proto_e2e | 219.184 | 175.598 | 111.870 | 97.941 |
| E01 | ours_geo_proto_e2e | 216.974 | 172.242 | 111.870 | 97.941 |
| E01 | ours_best_perm | 224.837 | 176.721 | 118.663 | 105.111 |
| E02 | old_const_root_cnn_rel | 212.349 | 165.161 | 113.761 | 98.771 |
| E02 | old_const_root_tf105_rel | 211.838 | 165.161 | 114.018 | 98.274 |
| E02 | old_ours_frozen | 210.987 | 164.678 | 113.425 | 97.972 |
| E02 | c1_const_root_cnn_rel_freqtime_mix | 212.185 | 165.161 | 114.364 | 99.717 |
| E02 | c1_ours_freqtime_mix | 211.379 | 165.042 | 113.549 | 98.110 |
| E02 | const_root_cnn_rel_geo_softce | 211.639 | 165.161 | 113.163 | 98.512 |
| E02 | const_root_fused_rel_geo_softce | 211.425 | 165.161 | 113.220 | 97.780 |
| E02 | ours_geo_softce | 210.923 | 164.727 | 113.220 | 97.780 |
| E02 | const_root_cnn_rel_geo_proto_e2e | 211.673 | 165.161 | 113.025 | 98.364 |
| E02 | const_root_fused_rel_geo_proto_e2e | 211.361 | 165.161 | 113.135 | 97.685 |
| E02 | ours_geo_proto_e2e | 211.162 | 165.040 | 113.135 | 97.685 |
| E02 | ours_best_perm | 219.587 | 170.893 | 119.084 | 103.679 |
| E03 | old_const_root_cnn_rel | 247.284 | 209.042 | 112.644 | 99.924 |
| E03 | old_const_root_tf105_rel | 247.184 | 209.042 | 111.975 | 99.037 |
| E03 | old_ours_frozen | 243.718 | 205.087 | 111.867 | 98.911 |
| E03 | c1_const_root_cnn_rel_freqtime_mix | 247.085 | 209.042 | 112.918 | 100.448 |
| E03 | c1_ours_freqtime_mix | 243.999 | 205.729 | 111.747 | 98.788 |
| E03 | const_root_cnn_rel_geo_softce | 246.824 | 209.042 | 112.669 | 100.122 |
| E03 | const_root_fused_rel_geo_softce | 246.500 | 209.042 | 111.502 | 98.594 |
| E03 | ours_geo_softce | 244.701 | 206.852 | 111.502 | 98.594 |
| E03 | const_root_cnn_rel_geo_proto_e2e | 246.991 | 209.042 | 112.520 | 99.948 |
| E03 | const_root_fused_rel_geo_proto_e2e | 246.634 | 209.042 | 111.327 | 98.204 |
| E03 | ours_geo_proto_e2e | 244.220 | 206.280 | 111.327 | 98.204 |
| E03 | ours_best_perm | 251.304 | 211.209 | 116.953 | 103.865 |

## Fine-Grid：仅诊断

| 方法 | 路由 | Abs MPJPE | 骨盆 | Rel MPJPE | PA-MPJPE |
|---|---|---:|---:|---:|---:|
| c1_freqtime_mix | const_root_cnn_rel | 226.310 | 183.267 | 113.470 | 99.811 |
| c1_freqtime_mix | const_root_fused_rel | 225.875 | 183.267 | 112.308 | 98.070 |
| c1_freqtime_mix | ours | 223.861 | 180.693 | 112.308 | 98.070 |
| geo_softce | const_root_cnn_rel | 226.267 | 183.267 | 113.214 | 99.662 |
| geo_softce | const_root_fused_rel | 225.781 | 183.267 | 112.379 | 98.338 |
| geo_softce | ours | 223.999 | 180.955 | 112.379 | 98.338 |
| geo_proto_e2e | const_root_cnn_rel | 226.304 | 183.267 | 113.054 | 99.495 |
| geo_proto_e2e | const_root_fused_rel | 225.712 | 183.267 | 112.018 | 97.888 |
| geo_proto_e2e | ours | 224.046 | 181.038 | 112.018 | 97.888 |

## Primary：分类与熵门控

| 臂 | 口径 | 分支 | 房间 | Top-1 % | Top-3 % | Top-5 % | Macro F1 % | NLL | H/log 27 | Mean conf |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| geo_softce | source_oof | cnn | overall | 17.1605 | 39.4444 | 53.5185 | 16.6714 | 3.0210 | 0.6570 | 0.3430 |
| geo_softce | source_oof | cnn | E01 | 18.8889 | 46.2963 | 63.7037 | 17.8045 | 2.6959 | 0.6570 | 0.3430 |
| geo_softce | source_oof | cnn | E02 | 16.1111 | 34.2593 | 47.7778 | 15.4606 | 3.2235 | 0.6438 | 0.3562 |
| geo_softce | source_oof | cnn | E03 | 16.4815 | 37.7778 | 49.0741 | 16.0554 | 3.1436 | 0.6700 | 0.3300 |
| geo_softce | source_oof | tf | overall | 19.3210 | 42.7160 | 57.5926 | 18.4390 | 2.9203 | 0.5992 | 0.4008 |
| geo_softce | source_oof | tf | E01 | 21.4815 | 49.0741 | 64.6296 | 19.5233 | 2.5448 | 0.5782 | 0.4218 |
| geo_softce | source_oof | tf | E02 | 18.1481 | 39.0741 | 54.4444 | 17.5695 | 3.2591 | 0.5978 | 0.4022 |
| geo_softce | source_oof | tf | E03 | 18.3333 | 40.0000 | 53.7037 | 17.3506 | 2.9571 | 0.6218 | 0.3782 |
| geo_softce | source_oof | fused | overall | 22.9630 | 47.2840 | 61.7284 | 22.1568 | 2.5831 | 0.6634 | 0.3366 |
| geo_softce | source_oof | fused | E01 | 27.0370 | 57.4074 | 71.2963 | 25.3763 | 2.2516 | 0.6388 | 0.3612 |
| geo_softce | source_oof | fused | E02 | 21.2963 | 41.6667 | 57.7778 | 20.5638 | 2.8268 | 0.6677 | 0.3323 |
| geo_softce | source_oof | fused | E03 | 20.5556 | 42.7778 | 56.1111 | 19.9827 | 2.6710 | 0.6837 | 0.3163 |
| geo_softce | source_oof | cnn_seed42 | overall | 17.1605 | 39.4444 | 53.5185 | 16.6714 | 3.0210 | 0.6570 | 0.3430 |
| geo_softce | source_oof | cnn_seed42 | E01 | 18.8889 | 46.2963 | 63.7037 | 17.8045 | 2.6959 | 0.6570 | 0.3430 |
| geo_softce | source_oof | cnn_seed42 | E02 | 16.1111 | 34.2593 | 47.7778 | 15.4606 | 3.2235 | 0.6438 | 0.3562 |
| geo_softce | source_oof | cnn_seed42 | E03 | 16.4815 | 37.7778 | 49.0741 | 16.0554 | 3.1436 | 0.6700 | 0.3300 |
| geo_softce | held_out | cnn | overall | 26.2963 | 52.4691 | 67.0370 | 25.3074 | 2.4642 | 0.7082 | 0.2918 |
| geo_softce | held_out | cnn | E01 | 28.8889 | 57.0370 | 75.1852 | 27.6957 | 2.2505 | 0.7009 | 0.2991 |
| geo_softce | held_out | cnn | E02 | 27.4074 | 50.7407 | 64.4444 | 25.6559 | 2.5277 | 0.6911 | 0.3089 |
| geo_softce | held_out | cnn | E03 | 22.5926 | 49.6296 | 61.4815 | 21.3298 | 2.6142 | 0.7326 | 0.2674 |
| geo_softce | held_out | tf | overall | 23.7037 | 48.3951 | 65.1852 | 22.6237 | 2.6818 | 0.5645 | 0.4355 |
| geo_softce | held_out | tf | E01 | 27.4074 | 60.7407 | 75.5556 | 24.4152 | 2.2099 | 0.5500 | 0.4500 |
| geo_softce | held_out | tf | E02 | 22.9630 | 40.7407 | 59.6296 | 21.2359 | 3.1938 | 0.5477 | 0.4523 |
| geo_softce | held_out | tf | E03 | 20.7407 | 43.7037 | 60.3704 | 18.7864 | 2.6418 | 0.5957 | 0.4043 |
| geo_softce | held_out | fused | overall | 26.0494 | 55.4321 | 70.2469 | 24.6499 | 2.3620 | 0.6361 | 0.3639 |
| geo_softce | held_out | fused | E01 | 31.4815 | 65.9259 | 81.1111 | 28.1893 | 1.9246 | 0.6369 | 0.3631 |
| geo_softce | held_out | fused | E02 | 22.9630 | 47.0370 | 61.8519 | 21.1904 | 2.8223 | 0.5893 | 0.4107 |
| geo_softce | held_out | fused | E03 | 23.7037 | 53.3333 | 67.7778 | 22.2417 | 2.3390 | 0.6821 | 0.3179 |
| geo_softce | held_out | cnn_seed42 | overall | 22.5926 | 48.7654 | 62.7160 | 21.6931 | 2.7582 | 0.6331 | 0.3669 |
| geo_softce | held_out | cnn_seed42 | E01 | 23.3333 | 54.4444 | 69.2593 | 21.7635 | 2.5114 | 0.6351 | 0.3649 |
| geo_softce | held_out | cnn_seed42 | E02 | 24.8148 | 45.9259 | 61.4815 | 23.5105 | 2.8406 | 0.6240 | 0.3760 |
| geo_softce | held_out | cnn_seed42 | E03 | 19.6296 | 45.9259 | 57.4074 | 18.7612 | 2.9228 | 0.6403 | 0.3597 |
| geo_softce | held_out | cnn_seed43 | overall | 21.9753 | 45.6790 | 59.2593 | 21.2671 | 2.7848 | 0.6444 | 0.3556 |
| geo_softce | held_out | cnn_seed43 | E01 | 23.3333 | 49.6296 | 68.1481 | 23.2070 | 2.5276 | 0.6441 | 0.3559 |
| geo_softce | held_out | cnn_seed43 | E02 | 23.3333 | 46.6667 | 57.4074 | 21.0620 | 2.8597 | 0.6108 | 0.3892 |
| geo_softce | held_out | cnn_seed43 | E03 | 19.2593 | 40.7407 | 52.2222 | 18.5000 | 2.9673 | 0.6783 | 0.3217 |
| geo_softce | held_out | cnn_seed44 | overall | 22.5926 | 43.9506 | 58.6420 | 21.8080 | 2.8343 | 0.6502 | 0.3498 |
| geo_softce | held_out | cnn_seed44 | E01 | 22.5926 | 46.6667 | 65.9259 | 20.9711 | 2.6029 | 0.6394 | 0.3606 |
| geo_softce | held_out | cnn_seed44 | E02 | 22.9630 | 44.4444 | 55.5556 | 21.8908 | 2.9472 | 0.6311 | 0.3689 |
| geo_softce | held_out | cnn_seed44 | E03 | 22.2222 | 40.7407 | 54.4444 | 21.7084 | 2.9526 | 0.6801 | 0.3199 |
| geo_proto_e2e | source_oof | cnn | overall | 18.7037 | 40.4938 | 54.5062 | 18.3675 | 3.1224 | 0.5836 | 0.4164 |
| geo_proto_e2e | source_oof | cnn | E01 | 22.2222 | 48.1481 | 63.7037 | 21.7448 | 2.7839 | 0.5656 | 0.4344 |
| geo_proto_e2e | source_oof | cnn | E02 | 17.5926 | 35.3704 | 47.7778 | 16.8621 | 3.3739 | 0.5657 | 0.4343 |
| geo_proto_e2e | source_oof | cnn | E03 | 16.2963 | 37.9630 | 52.0370 | 16.0083 | 3.2095 | 0.6194 | 0.3806 |
| geo_proto_e2e | source_oof | tf | overall | 19.3210 | 42.7160 | 57.5926 | 18.4390 | 2.9203 | 0.5992 | 0.4008 |
| geo_proto_e2e | source_oof | tf | E01 | 21.4815 | 49.0741 | 64.6296 | 19.5233 | 2.5448 | 0.5782 | 0.4218 |
| geo_proto_e2e | source_oof | tf | E02 | 18.1481 | 39.0741 | 54.4444 | 17.5695 | 3.2591 | 0.5978 | 0.4022 |
| geo_proto_e2e | source_oof | tf | E03 | 18.3333 | 40.0000 | 53.7037 | 17.3506 | 2.9571 | 0.6218 | 0.3782 |
| geo_proto_e2e | source_oof | fused | overall | 23.3333 | 48.5185 | 62.2222 | 22.7696 | 2.6034 | 0.6343 | 0.3657 |
| geo_proto_e2e | source_oof | fused | E01 | 26.4815 | 57.0370 | 72.0370 | 24.7299 | 2.2550 | 0.6050 | 0.3950 |
| geo_proto_e2e | source_oof | fused | E02 | 23.1481 | 42.7778 | 56.8519 | 22.4336 | 2.8657 | 0.6313 | 0.3687 |
| geo_proto_e2e | source_oof | fused | E03 | 20.3704 | 45.7407 | 57.7778 | 20.4987 | 2.6897 | 0.6667 | 0.3333 |
| geo_proto_e2e | source_oof | cnn_seed42 | overall | 18.7037 | 40.4938 | 54.5062 | 18.3675 | 3.1224 | 0.5836 | 0.4164 |
| geo_proto_e2e | source_oof | cnn_seed42 | E01 | 22.2222 | 48.1481 | 63.7037 | 21.7448 | 2.7839 | 0.5656 | 0.4344 |
| geo_proto_e2e | source_oof | cnn_seed42 | E02 | 17.5926 | 35.3704 | 47.7778 | 16.8621 | 3.3739 | 0.5657 | 0.4343 |
| geo_proto_e2e | source_oof | cnn_seed42 | E03 | 16.2963 | 37.9630 | 52.0370 | 16.0083 | 3.2095 | 0.6194 | 0.3806 |
| geo_proto_e2e | held_out | cnn | overall | 25.6790 | 52.8395 | 67.4074 | 24.7238 | 2.5130 | 0.6387 | 0.3613 |
| geo_proto_e2e | held_out | cnn | E01 | 25.5556 | 60.0000 | 78.8889 | 22.9861 | 2.2218 | 0.6556 | 0.3444 |
| geo_proto_e2e | held_out | cnn | E02 | 25.5556 | 50.0000 | 63.7037 | 24.0124 | 2.5852 | 0.6402 | 0.3598 |
| geo_proto_e2e | held_out | cnn | E03 | 25.9259 | 48.5185 | 59.6296 | 25.0058 | 2.7320 | 0.6204 | 0.3796 |
| geo_proto_e2e | held_out | tf | overall | 23.7037 | 48.3951 | 65.1852 | 22.6237 | 2.6818 | 0.5645 | 0.4355 |
| geo_proto_e2e | held_out | tf | E01 | 27.4074 | 60.7407 | 75.5556 | 24.4152 | 2.2099 | 0.5500 | 0.4500 |
| geo_proto_e2e | held_out | tf | E02 | 22.9630 | 40.7407 | 59.6296 | 21.2359 | 3.1938 | 0.5477 | 0.4523 |
| geo_proto_e2e | held_out | tf | E03 | 20.7407 | 43.7037 | 60.3704 | 18.7864 | 2.6418 | 0.5957 | 0.4043 |
| geo_proto_e2e | held_out | fused | overall | 27.9012 | 55.6790 | 70.8642 | 26.8456 | 2.3604 | 0.6140 | 0.3860 |
| geo_proto_e2e | held_out | fused | E01 | 34.0741 | 68.1481 | 82.9630 | 31.1324 | 1.9024 | 0.6171 | 0.3829 |
| geo_proto_e2e | held_out | fused | E02 | 24.0741 | 47.0370 | 62.9630 | 22.4766 | 2.8195 | 0.5834 | 0.4166 |
| geo_proto_e2e | held_out | fused | E03 | 25.5556 | 51.8519 | 66.6667 | 23.7727 | 2.3594 | 0.6415 | 0.3585 |
| geo_proto_e2e | held_out | cnn_seed42 | overall | 22.7160 | 47.5309 | 61.7284 | 21.8889 | 2.8944 | 0.5582 | 0.4418 |
| geo_proto_e2e | held_out | cnn_seed42 | E01 | 23.7037 | 54.8148 | 69.6296 | 20.4916 | 2.5415 | 0.5745 | 0.4255 |
| geo_proto_e2e | held_out | cnn_seed42 | E02 | 23.7037 | 45.5556 | 59.2593 | 22.1606 | 2.9150 | 0.5772 | 0.4228 |
| geo_proto_e2e | held_out | cnn_seed42 | E03 | 20.7407 | 42.2222 | 56.2963 | 20.3420 | 3.2266 | 0.5228 | 0.4772 |
| geo_proto_e2e | held_out | cnn_seed43 | overall | 20.7407 | 44.9383 | 58.2716 | 20.2347 | 2.9824 | 0.5665 | 0.4335 |
| geo_proto_e2e | held_out | cnn_seed43 | E01 | 21.4815 | 51.1111 | 66.2963 | 20.3645 | 2.7066 | 0.5879 | 0.4121 |
| geo_proto_e2e | held_out | cnn_seed43 | E02 | 21.4815 | 43.7037 | 57.0370 | 20.2926 | 3.0086 | 0.5559 | 0.4441 |
| geo_proto_e2e | held_out | cnn_seed43 | E03 | 19.2593 | 40.0000 | 51.4815 | 18.2834 | 3.2321 | 0.5557 | 0.4443 |
| geo_proto_e2e | held_out | cnn_seed44 | overall | 21.1111 | 43.9506 | 61.6049 | 20.1455 | 2.9411 | 0.5785 | 0.4215 |
| geo_proto_e2e | held_out | cnn_seed44 | E01 | 21.8519 | 51.1111 | 71.1111 | 20.6704 | 2.5130 | 0.5983 | 0.4017 |
| geo_proto_e2e | held_out | cnn_seed44 | E02 | 21.8519 | 42.2222 | 58.5185 | 19.9482 | 3.0891 | 0.5700 | 0.4300 |
| geo_proto_e2e | held_out | cnn_seed44 | E03 | 19.6296 | 38.5185 | 55.1852 | 18.0576 | 3.2211 | 0.5671 | 0.4329 |

## 联合 Holm 校正

| 对比 | 端点 | Δ mm | 胜率 | Raw p | Holm p |
|---|---|---:|---:|---:|---:|
| const_root_cnn_rel_geo_softce vs old_const_root_cnn_rel | rel_mpjpe_mm | -0.227 | 17/30 | 0.20888 | 1.00000 |
| const_root_cnn_rel_geo_softce vs old_const_root_cnn_rel | pa_mpjpe_mm | +0.041 | 17/30 | 0.82562 | 1.00000 |
| const_root_cnn_rel_geo_softce vs c1_const_root_cnn_rel_freqtime_mix | rel_mpjpe_mm | -0.427 | 20/30 | 0.02660 | 0.41756 |
| const_root_cnn_rel_geo_softce vs c1_const_root_cnn_rel_freqtime_mix | pa_mpjpe_mm | -0.387 | 19/30 | 0.05829 | 0.55894 |
| ours_geo_softce vs old_ours_frozen | abs_mpjpe_mm | +0.327 | 9/30 | 0.16768 | 1.00000 |
| ours_geo_softce vs old_ours_frozen | root_err_mm | +0.810 | 7/30 | 0.00490 | 0.10779 |
| ours_geo_softce vs old_ours_frozen | rel_mpjpe_mm | -0.329 | 20/30 | 0.00530 | 0.11129 |
| ours_geo_softce vs old_ours_frozen | pa_mpjpe_mm | -0.274 | 21/30 | 0.03710 | 0.44516 |
| ours_geo_softce vs c1_ours_freqtime_mix | abs_mpjpe_mm | +0.287 | 12/30 | 0.22958 | 1.00000 |
| ours_geo_softce vs c1_ours_freqtime_mix | root_err_mm | +0.583 | 11/30 | 0.03190 | 0.41756 |
| ours_geo_softce vs c1_ours_freqtime_mix | rel_mpjpe_mm | -0.197 | 19/30 | 0.02670 | 0.41756 |
| ours_geo_softce vs c1_ours_freqtime_mix | pa_mpjpe_mm | -0.141 | 19/30 | 0.14599 | 1.00000 |
| const_root_cnn_rel_geo_proto_e2e vs old_const_root_cnn_rel | rel_mpjpe_mm | -0.387 | 18/30 | 0.04350 | 0.47845 |
| const_root_cnn_rel_geo_proto_e2e vs old_const_root_cnn_rel | pa_mpjpe_mm | -0.127 | 15/30 | 0.52615 | 1.00000 |
| const_root_cnn_rel_geo_proto_e2e vs c1_const_root_cnn_rel_freqtime_mix | rel_mpjpe_mm | -0.587 | 20/30 | 0.01470 | 0.26457 |
| const_root_cnn_rel_geo_proto_e2e vs c1_const_root_cnn_rel_freqtime_mix | pa_mpjpe_mm | -0.554 | 17/30 | 0.02610 | 0.41756 |
| ours_geo_proto_e2e vs old_ours_frozen | abs_mpjpe_mm | +0.273 | 12/30 | 0.22698 | 1.00000 |
| ours_geo_proto_e2e vs old_ours_frozen | root_err_mm | +0.777 | 7/30 | 0.00550 | 0.11129 |
| ours_geo_proto_e2e vs old_ours_frozen | rel_mpjpe_mm | -0.492 | 24/30 | 0.00060 | 0.01380 |
| ours_geo_proto_e2e vs old_ours_frozen | pa_mpjpe_mm | -0.537 | 24/30 | 0.00020 | 0.00500 |
| ours_geo_proto_e2e vs c1_ours_freqtime_mix | abs_mpjpe_mm | +0.233 | 12/30 | 0.36056 | 1.00000 |
| ours_geo_proto_e2e vs c1_ours_freqtime_mix | root_err_mm | +0.550 | 13/30 | 0.05589 | 0.55894 |
| ours_geo_proto_e2e vs c1_ours_freqtime_mix | rel_mpjpe_mm | -0.359 | 26/30 | 0.01720 | 0.29237 |
| ours_geo_proto_e2e vs c1_ours_freqtime_mix | pa_mpjpe_mm | -0.404 | 24/30 | 0.00620 | 0.11779 |
| ours_geo_proto_e2e vs ours_best_perm | abs_mpjpe_mm | -7.791 | 28/30 | 0.00010 | 0.00280 |
| ours_geo_proto_e2e vs ours_best_perm | root_err_mm | -5.087 | 28/30 | 0.00030 | 0.00720 |
| ours_geo_proto_e2e vs ours_best_perm | rel_mpjpe_mm | -6.122 | 30/30 | 0.00010 | 0.00280 |
| ours_geo_proto_e2e vs ours_best_perm | pa_mpjpe_mm | -6.275 | 30/30 | 0.00010 | 0.00280 |

## 最佳臂 vs v1：独立四端点 Holm 校正

| 对比 | 端点 | Δ mm | 胜率 | Raw p | Holm p |
|---|---|---:|---:|---:|---:|
| ours_geo_proto_e2e vs old_ours_frozen | abs_mpjpe_mm | +0.273 | 12/30 | 0.22698 | 0.22698 |
| ours_geo_proto_e2e vs old_ours_frozen | root_err_mm | +0.777 | 7/30 | 0.00550 | 0.01100 |
| ours_geo_proto_e2e vs old_ours_frozen | rel_mpjpe_mm | -0.492 | 24/30 | 0.00060 | 0.00180 |
| ours_geo_proto_e2e vs old_ours_frozen | pa_mpjpe_mm | -0.537 | 24/30 | 0.00020 | 0.00080 |

## 表 A：原低频/包络短板

| 动作 | 最佳臂分支 | 参照 | Δ Rel | Δ PA |
|---|---|---|---:|---:|
| A01 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | -1.431 | -0.861 |
| A01 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -1.119 | -0.675 |
| A01 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | +7.890 | +9.889 |
| A01 | ours_geo_proto_e2e | old_const_root_cnn_rel | -10.260 | -11.482 |
| A01 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -9.948 | -11.297 |
| A01 | ours_geo_proto_e2e | old_ours_frozen | -0.939 | -0.733 |
| A09 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | -1.829 | -1.815 |
| A09 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -1.534 | -1.736 |
| A09 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | +3.687 | +5.006 |
| A09 | ours_geo_proto_e2e | old_const_root_cnn_rel | -8.890 | -10.571 |
| A09 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -8.595 | -10.492 |
| A09 | ours_geo_proto_e2e | old_ours_frozen | -3.374 | -3.750 |
| A10 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | -0.716 | -0.613 |
| A10 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -0.408 | -0.149 |
| A10 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | +2.020 | +2.208 |
| A10 | ours_geo_proto_e2e | old_const_root_cnn_rel | -2.848 | -3.190 |
| A10 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -2.540 | -2.726 |
| A10 | ours_geo_proto_e2e | old_ours_frozen | -0.113 | -0.369 |
| A14 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | -2.721 | -3.078 |
| A14 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | +1.512 | +1.573 |
| A14 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | -1.850 | -1.931 |
| A14 | ours_geo_proto_e2e | old_const_root_cnn_rel | -1.751 | -2.257 |
| A14 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | +2.482 | +2.394 |
| A14 | ours_geo_proto_e2e | old_ours_frozen | -0.880 | -1.110 |
| A26 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | -4.121 | -5.215 |
| A26 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | +0.313 | +0.735 |
| A26 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | +1.739 | +2.632 |
| A26 | ours_geo_proto_e2e | old_const_root_cnn_rel | -9.628 | -12.682 |
| A26 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -5.193 | -6.733 |
| A26 | ours_geo_proto_e2e | old_ours_frozen | -3.768 | -4.835 |

## 表 B：高几何混淆反噬监控

| 动作 | 最佳臂分支 | 参照 | Δ Rel | Δ PA |
|---|---|---|---:|---:|
| A02 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | +1.645 | +2.323 |
| A02 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -0.418 | -1.107 |
| A02 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | +2.941 | +3.313 |
| A02 | ours_geo_proto_e2e | old_const_root_cnn_rel | -1.869 | -1.627 |
| A02 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -3.932 | -5.057 |
| A02 | ours_geo_proto_e2e | old_ours_frozen | -0.573 | -0.637 |
| A12 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | +0.516 | +0.112 |
| A12 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -2.520 | -2.862 |
| A12 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | +0.054 | -0.111 |
| A12 | ours_geo_proto_e2e | old_const_root_cnn_rel | -0.303 | -0.764 |
| A12 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -3.339 | -3.738 |
| A12 | ours_geo_proto_e2e | old_ours_frozen | -0.766 | -0.987 |
| A16 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | -0.274 | -0.135 |
| A16 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -2.354 | -2.748 |
| A16 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | -0.691 | -0.522 |
| A16 | ours_geo_proto_e2e | old_const_root_cnn_rel | -1.630 | -1.839 |
| A16 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -3.710 | -4.452 |
| A16 | ours_geo_proto_e2e | old_ours_frozen | -2.047 | -2.226 |
| A17 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | +2.928 | +5.471 |
| A17 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -0.846 | -0.623 |
| A17 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | +3.104 | +7.047 |
| A17 | ours_geo_proto_e2e | old_const_root_cnn_rel | +2.962 | +2.163 |
| A17 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -0.813 | -3.931 |
| A17 | ours_geo_proto_e2e | old_ours_frozen | +3.138 | +3.738 |
| A18 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | -0.021 | +2.397 |
| A18 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -0.084 | -0.099 |
| A18 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | -1.273 | +0.916 |
| A18 | ours_geo_proto_e2e | old_const_root_cnn_rel | +1.409 | +2.019 |
| A18 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | +1.346 | -0.476 |
| A18 | ours_geo_proto_e2e | old_ours_frozen | +0.157 | +0.538 |
| A19 | const_root_cnn_rel_geo_proto_e2e | old_const_root_cnn_rel | +2.188 | +0.622 |
| A19 | const_root_cnn_rel_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -2.216 | -0.428 |
| A19 | const_root_cnn_rel_geo_proto_e2e | old_ours_frozen | +1.825 | +1.631 |
| A19 | ours_geo_proto_e2e | old_const_root_cnn_rel | -0.229 | -1.398 |
| A19 | ours_geo_proto_e2e | c1_const_root_cnn_rel_freqtime_mix | -4.633 | -2.448 |
| A19 | ours_geo_proto_e2e | old_ours_frozen | -0.591 | -0.389 |

逐折超参、逐动作与子集指标、三轴 RMSE：[JSON](step20c2_E01_E03.json)。
