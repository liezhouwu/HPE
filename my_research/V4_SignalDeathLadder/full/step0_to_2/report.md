# V4 Signal Death Ladder

**full / step0_to_2** | 810 clips, 30 subjects | 335.9 s | E01-E03 only.

**判定：至少一个已测表征在跨房仍有数值正增益；不能宣称物理墙。是否显著看预设 Holm 族。**
连续动作块最佳 Root 净增益 +3.783 mm，同房跨人 +8.639 mm，跨房 +3.147 mm；最佳格是描述性排序。
分房 Root 最小 lag：{'E01': -4, 'E02': -5, 'E03': -4}；仅当跨房与相关曲线共同稳定时才支持固定滞后。MAT 轴和配对校验通过不等于证明无同步缺陷。

## Step 0：精确方差恒等式

| 范围 | 口径 | 成分 | MSE X/Y/Z (mm²) | RMS X/Y/Z (mm) | mean L2 (mm) |
|---|---|---|---|---|---:|
| all | room_and_room_action | total | 20401.98 / 5532.75 / 14830.83 | 142.84 / 74.38 / 121.78 | 172.43 |
| all | room_and_room_action | room | 2628.69 / 126.66 / 24.65 | 51.27 / 11.25 / 4.96 | 47.28 |
| all | room_and_room_action | subject_given_room | 5368.99 / 989.99 / 3890.02 | 73.27 / 31.46 / 62.37 | 91.65 |
| all | room_and_room_action | action_given_room | 2761.07 / 2459.75 / 4472.01 | 52.55 / 49.60 / 66.87 | 85.17 |
| all | room_and_room_action | clip_interaction | 3645.19 / 557.57 / 5132.80 | 60.38 / 23.61 / 71.64 | 80.49 |
| all | room_and_room_action | frame_given_clip | 5998.03 / 1398.78 / 1311.35 | 77.45 / 37.40 / 36.21 | 53.51 |
| all | without_room_action | total | 20401.98 / 5532.75 / 14830.83 | 142.84 / 74.38 / 121.78 | 172.43 |
| all | without_room_action | room | 2628.69 / 126.66 / 24.65 | 51.27 / 11.25 / 4.96 | 47.28 |
| all | without_room_action | subject_given_room | 5368.99 / 989.99 / 3890.02 | 73.27 / 31.46 / 62.37 | 91.65 |
| all | without_room_action | clip_residual_no_room_action | 6406.26 / 3017.31 / 9604.81 | 80.04 / 54.93 / 98.00 | 115.40 |
| all | without_room_action | frame_given_clip | 5998.03 / 1398.78 / 1311.35 | 77.45 / 37.40 / 36.21 | 53.51 |
| all | room_centered | total | 17773.28 / 5406.09 / 14806.18 | 133.32 / 73.53 / 121.68 | 161.69 |
| all | room_centered | room | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 |
| all | room_centered | subject_given_room | 5368.99 / 989.99 / 3890.02 | 73.27 / 31.46 / 62.37 | 91.65 |
| all | room_centered | action_given_room | 2761.07 / 2459.75 / 4472.01 | 52.55 / 49.60 / 66.87 | 85.17 |
| all | room_centered | clip_interaction | 3645.19 / 557.57 / 5132.80 | 60.38 / 23.61 / 71.64 | 80.49 |
| all | room_centered | frame_given_clip | 5998.03 / 1398.78 / 1311.35 | 77.45 / 37.40 / 36.21 | 53.51 |
| E01 | within_room | total | 12969.52 / 5473.17 / 11807.59 | 113.88 / 73.98 / 108.66 | 141.64 |
| E01 | within_room | room | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 |
| E01 | within_room | subject_given_room | 367.62 / 831.79 / 5018.53 | 19.17 / 28.84 / 70.84 | 71.43 |
| E01 | within_room | action_given_room | 3222.82 / 2713.15 / 2224.50 | 56.77 / 52.09 / 47.16 | 78.95 |
| E01 | within_room | clip_interaction | 2983.18 / 462.29 / 3492.71 | 54.62 / 21.50 / 59.10 | 70.47 |
| E01 | within_room | frame_given_clip | 6395.90 / 1465.93 / 1071.85 | 79.97 / 38.29 / 32.74 | 55.18 |
| E02 | within_room | total | 17605.63 / 5356.71 / 14049.12 | 132.69 / 73.19 / 118.53 | 161.75 |
| E02 | within_room | room | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 |
| E02 | within_room | subject_given_room | 5686.52 / 981.09 / 2276.11 | 75.41 / 31.32 / 47.71 | 89.64 |
| E02 | within_room | action_given_room | 2414.02 / 2439.92 / 5183.95 | 49.13 / 49.40 / 72.00 | 85.18 |
| E02 | within_room | clip_interaction | 4247.75 / 716.63 / 4996.21 | 65.17 / 26.77 / 70.68 | 82.89 |
| E02 | within_room | frame_given_clip | 5257.33 / 1219.08 / 1592.84 | 72.51 / 34.92 / 39.91 | 52.17 |
| E03 | within_room | total | 22744.71 / 5388.39 / 18561.84 | 150.81 / 73.41 / 136.24 | 181.69 |
| E03 | within_room | room | 0.00 / 0.00 / 0.00 | 0.00 / 0.00 / 0.00 | 0.00 |
| E03 | within_room | subject_given_room | 10052.84 / 1157.11 / 4375.41 | 100.26 / 34.02 / 66.15 | 113.88 |
| E03 | within_room | action_given_room | 2646.36 / 2226.17 / 6007.59 | 51.44 / 47.18 / 77.51 | 91.38 |
| E03 | within_room | clip_interaction | 3704.63 / 493.77 / 6909.48 | 60.87 / 22.22 / 83.12 | 88.13 |
| E03 | within_room | frame_given_clip | 6340.87 / 1511.33 / 1269.37 | 79.63 / 38.88 / 35.63 | 53.18 |

`room_centered` 先扣房间均值；`without_room_action` 把动作效应留在段残差内；RMS 与 mean L2 不可相加。
- 各房同人跨段 SD X/Y/Z (mm)：`{'E01': [78.77817797109067, 56.35110486986714, 75.61219365217713], 'E02': [81.61967275668125, 56.183203561867735, 100.89681296325058], 'E03': [79.69312275471259, 52.15305816598999, 113.65329382215191]}`。
- 动作 Y 偏差绝对值 Top-10（保留符号）：`{'all': [{'action': 'A12', 'signed_y_mm': 116.40873155634374}, {'action': 'A19', 'signed_y_mm': 103.40019683547807}, {'action': 'A10', 'signed_y_mm': 97.74759131188974}, {'action': 'A09', 'signed_y_mm': 94.64446387766081}, {'action': 'A26', 'signed_y_mm': -51.24886824919526}, {'action': 'A15', 'signed_y_mm': 49.817054118613235}, {'action': 'A16', 'signed_y_mm': 46.17443953532963}, {'action': 'A17', 'signed_y_mm': -38.77421674396093}, {'action': 'A22', 'signed_y_mm': -37.219643946891125}, {'action': 'A03', 'signed_y_mm': -36.42171980114529}], 'E01': [{'action': 'A19', 'signed_y_mm': 130.40945574660594}, {'action': 'A12', 'signed_y_mm': 124.80709727709939}, {'action': 'A10', 'signed_y_mm': 85.29032426556412}, {'action': 'A09', 'signed_y_mm': 84.43476411742925}, {'action': 'A15', 'signed_y_mm': 59.31573369291926}, {'action': 'A16', 'signed_y_mm': 55.65608432209172}, {'action': 'A26', 'signed_y_mm': -54.06757857612194}, {'action': 'A18', 'signed_y_mm': -43.54466346794893}, {'action': 'A17', 'signed_y_mm': -42.41979785965911}, {'action': 'A03', 'signed_y_mm': -40.96735681178216}], 'E02': [{'action': 'A12', 'signed_y_mm': 117.69802990850438}, {'action': 'A10', 'signed_y_mm': 112.66657848205811}, {'action': 'A09', 'signed_y_mm': 105.41849194389208}, {'action': 'A19', 'signed_y_mm': 69.13279496567745}, {'action': 'A27', 'signed_y_mm': 51.88891520162765}, {'action': 'A26', 'signed_y_mm': -51.35546822813163}, {'action': 'A15', 'signed_y_mm': 46.49835242066937}, {'action': 'A17', 'signed_y_mm': -42.069984622146954}, {'action': 'A22', 'signed_y_mm': -41.92318641379079}, {'action': 'A16', 'signed_y_mm': 41.186549803976995}], 'E03': [{'action': 'A19', 'signed_y_mm': 110.65833979415082}, {'action': 'A12', 'signed_y_mm': 106.72106748342742}, {'action': 'A10', 'signed_y_mm': 95.285871188047}, {'action': 'A09', 'signed_y_mm': 94.08013557166109}, {'action': 'A26', 'signed_y_mm': -48.323557943332226}, {'action': 'A15', 'signed_y_mm': 43.63707624225107}, {'action': 'A16', 'signed_y_mm': 41.68068447992017}, {'action': 'A22', 'signed_y_mm': -39.114245292840856}, {'action': 'A03', 'signed_y_mm': -33.71305780589415}, {'action': 'A17', 'signed_y_mm': -31.832867750076733}]}`。
- E01 动作边界 Root 均值 174.48 mm，段内相邻原始帧 20.08 mm（8.69×）。无全局时间戳时不据动作编号断言录像连续。
- E02 动作边界 Root 均值 181.48 mm，段内相邻原始帧 17.65 mm（10.28×）。无全局时间戳时不据动作编号断言录像连续。
- E03 动作边界 Root 均值 161.60 mm，段内相邻原始帧 17.96 mm（9.00×）。无全局时间戳时不据动作编号断言录像连续。

### MAT 字段抽查

- `E01/S01/A01`：`{'CSIamp': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': 26.5991620006985, 'maximum': 48.46219552129427, 'range_is_magnitude': False, 'db_integer_power_evidence': {'n': 3420, 'n_near_positive_integer': 3420, 'max_residue': 7.275957614183426e-11, 'negative_db_count': 0, 'exact_db_power2': 0, 'exact_db_power49': 0}}, 'CSIphase': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': -3.1361579244889572, 'maximum': 3.141592653589793, 'range_is_magnitude': False}}`
- `E01/S02/A10`：`{'CSIamp': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': 16.901960800285135, 'maximum': 50.39239573080475, 'range_is_magnitude': False, 'db_integer_power_evidence': {'n': 3420, 'n_near_positive_integer': 3420, 'max_residue': 1.1641532182693481e-10, 'negative_db_count': 0, 'exact_db_power2': 0, 'exact_db_power49': 1}}, 'CSIphase': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': -3.1323336589276702, 'maximum': 3.141592653589793, 'range_is_magnitude': False}}`
- `E01/S03/A19`：`{'CSIamp': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': 3.010299956639812, 'maximum': 51.89260051326339, 'range_is_magnitude': False, 'db_integer_power_evidence': {'n': 3420, 'n_near_positive_integer': 3420, 'max_residue': 1.7462298274040222e-10, 'negative_db_count': 0, 'exact_db_power2': 2, 'exact_db_power49': 0}}, 'CSIphase': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': -3.1332595131496572, 'maximum': 3.141592653589793, 'range_is_magnitude': False}}`
- `E02/S11/A01`：`{'CSIamp': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': 11.139433523068368, 'maximum': 53.72359582524324, 'range_is_magnitude': False, 'db_integer_power_evidence': {'n': 3420, 'n_near_positive_integer': 3420, 'max_residue': 2.3283064365386963e-10, 'negative_db_count': 0, 'exact_db_power2': 0, 'exact_db_power49': 0}}, 'CSIphase': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': -3.1366665850613704, 'maximum': 3.141592653589793, 'range_is_magnitude': False}}`
- `E02/S12/A10`：`{'CSIamp': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': 28.280150642239768, 'maximum': 49.40765435631217, 'range_is_magnitude': False, 'db_integer_power_evidence': {'n': 3420, 'n_near_positive_integer': 3420, 'max_residue': 8.731149137020111e-11, 'negative_db_count': 0, 'exact_db_power2': 0, 'exact_db_power49': 0}}, 'CSIphase': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': -3.1342398449231026, 'maximum': 3.141592653589793, 'range_is_magnitude': False}}`
- `E02/S13/A19`：`{'CSIamp': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': 21.84691430817599, 'maximum': 51.027149112053, 'range_is_magnitude': False, 'db_integer_power_evidence': {'n': 3420, 'n_near_positive_integer': 3420, 'max_residue': 1.1641532182693481e-10, 'negative_db_count': 0, 'exact_db_power2': 0, 'exact_db_power49': 0}}, 'CSIphase': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': -3.137902633437593, 'maximum': 3.141592653589793, 'range_is_magnitude': False}}`
- `E03/S21/A01`：`{'CSIamp': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': 18.573324964312683, 'maximum': 51.68736073692755, 'range_is_magnitude': False, 'db_integer_power_evidence': {'n': 3420, 'n_near_positive_integer': 3420, 'max_residue': 1.4551915228366852e-10, 'negative_db_count': 0, 'exact_db_power2': 0, 'exact_db_power49': 0}}, 'CSIphase': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': -3.1372636763027337, 'maximum': 3.141592653589793, 'range_is_magnitude': False}}`
- `E03/S22/A10`：`{'CSIamp': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': 0.0, 'maximum': 49.43578596675224, 'range_is_magnitude': False, 'db_integer_power_evidence': {'n': 3420, 'n_near_positive_integer': 3420, 'max_residue': 7.275957614183426e-11, 'negative_db_count': 0, 'exact_db_power2': 1, 'exact_db_power49': 0}}, 'CSIphase': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': -3.135974735164838, 'maximum': 3.141592653589793, 'range_is_magnitude': False}}`
- `E03/S23/A19`：`{'CSIamp': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': 22.30448921378274, 'maximum': 50.18121886065767, 'range_is_magnitude': False, 'db_integer_power_evidence': {'n': 3420, 'n_near_positive_integer': 3420, 'max_residue': 8.731149137020111e-11, 'negative_db_count': 0, 'exact_db_power2': 0, 'exact_db_power49': 0}}, 'CSIphase': {'shape': [3, 114, 10], 'dtype': 'float64', 'nan': 0, 'inf': 0, 'minimum': -3.1344499179203797, 'maximum': 3.141592653589793, 'range_is_magnitude': False}}`
- `CSIamp`: `{'nan': 0, 'neg_inf': 10039, 'pos_inf': 0}`
- `CSIphase`: `{'nan': 0, 'neg_inf': 0, 'pos_inf': 0}`
- `amp_neg_inf_paired_phase`: `{'zero': 10039, 'finite_nonzero': 0, 'nan': 0, 'neg_inf': 0, 'pos_inf': 0}`
- Paired phase and repair samples are in JSON. A finite or zero phase is consistent with, but does not prove, a zero-power log input.

lag=1…5 的四类跨段自相关、相角相干度分位及非有限计数见 JSON。

## Rung 0：段内 sanity / 滞后

![滞后曲线](lag_curve.svg)

| 房间 | 切分 | Abs | Root | Rel | PA |
|---|---|---:|---:|---:|---:|
| E01 | block50 | 109.521 | 94.561 | 61.619 | 42.168 |
| E01 | block50/static_median | 119.044 | 102.585 | 68.273 | 46.776 |
| E01 | block50/static_mean | 116.851 | 101.774 | 66.476 | 44.906 |
| E01 | random80 | 107.755 | 92.055 | 62.139 | 44.501 |
| E01 | random80/static_median | 116.414 | 101.113 | 66.870 | 46.420 |
| E01 | random80/static_mean | 114.744 | 100.164 | 64.965 | 45.321 |
| E01 | frame_shuffle | 114.319 | 99.606 | 65.064 | 45.498 |
| E01 | frame_shuffle/static_median | 116.414 | 101.113 | 66.870 | 46.420 |
| E01 | frame_shuffle/static_mean | 114.744 | 100.164 | 64.965 | 45.321 |
| E02 | block50 | 96.103 | 78.952 | 62.588 | 43.706 |
| E02 | block50/static_median | 115.732 | 91.786 | 71.750 | 47.239 |
| E02 | block50/static_mean | 118.142 | 96.635 | 72.447 | 48.058 |
| E02 | random80 | 89.398 | 69.612 | 59.549 | 41.820 |
| E02 | random80/static_median | 111.099 | 87.058 | 71.330 | 45.929 |
| E02 | random80/static_mean | 114.744 | 91.168 | 72.737 | 47.141 |
| E02 | frame_shuffle | 114.017 | 90.317 | 72.194 | 47.061 |
| E02 | frame_shuffle/static_median | 111.099 | 87.058 | 71.330 | 45.929 |
| E02 | frame_shuffle/static_mean | 114.744 | 91.168 | 72.737 | 47.141 |
| E03 | block50 | 94.510 | 77.657 | 57.187 | 40.000 |
| E03 | block50/static_median | 107.810 | 81.924 | 65.310 | 41.983 |
| E03 | block50/static_mean | 108.461 | 84.650 | 64.602 | 42.444 |
| E03 | random80 | 89.238 | 72.751 | 56.327 | 38.686 |
| E03 | random80/static_median | 106.987 | 81.545 | 63.547 | 41.563 |
| E03 | random80/static_mean | 107.389 | 83.582 | 63.905 | 42.003 |
| E03 | frame_shuffle | 107.360 | 84.623 | 63.876 | 42.227 |
| E03 | frame_shuffle/static_median | 106.987 | 81.545 | 63.547 | 41.563 |
| E03 | frame_shuffle/static_mean | 107.389 | 83.582 | 63.905 | 42.003 |
- E01 shuffle minus static_mean, Abs / Root / Rel / PA (mm): -0.426 / -0.558 / 0.098 / 0.177.
- E02 shuffle minus static_mean, Abs / Root / Rel / PA (mm): -0.727 / -0.852 / -0.543 / -0.080.
- E03 shuffle minus static_mean, Abs / Root / Rel / PA (mm): -0.029 / 1.041 / -0.029 / 0.224.
- E01 Root/Rel 最低误差 lag：-4 / -4；能量与速度正相关峰：`{'amp_root_speed': -3, 'amp_relative_speed': -1, 'cross_root_speed': -3, 'cross_relative_speed': -1}`。
- E02 Root/Rel 最低误差 lag：-5 / -3；能量与速度正相关峰：`{'amp_root_speed': 2, 'amp_relative_speed': 6, 'cross_root_speed': 1, 'cross_relative_speed': 6}`。
- E03 Root/Rel 最低误差 lag：-4 / -4；能量与速度正相关峰：`{'amp_root_speed': 1, 'amp_relative_speed': 6, 'cross_root_speed': 1, 'cross_relative_speed': -5}`。

lag 以原始 10 Hz 帧为单位（1 帧 100 ms），预测用固定 50 个评估锚点。负 lag 表示将 CSI 时间轴向前校正（用较晚采集的 CSI 匹配当前 GT）。

## Rung 1/2：嵌套特征阶梯

| 协议 | 特征 | 模型 | 帧级 Root | 净增益（正=改善） | clip-mean RMSE X/Y/Z | clip-mean R² X/Y/Z |
|---|---|---|---:|---:|---|---|
| within_person_random5 | baseline | reference_mean | 134.978 | +0.000 | 83.315 / 57.604 / 102.832 | 0.000 / 0.000 / 0.000 |
| within_person_random5 | baseline | geometric_median | 131.143 | +3.835 | 82.842 / 58.416 / 102.670 | 0.011 / -0.028 / 0.003 |
| within_person_random5 | baseline | action_static | 131.143 | +3.835 | 82.842 / 58.416 / 102.670 | 0.011 / -0.028 / 0.003 |
| within_person_random5 | F0_clip_idx | Ridge | 129.926 | +5.052 | 81.905 / 57.991 / 96.038 | 0.034 / -0.013 / 0.128 |
| within_person_random5 | F0_clip_idx | RBF | 129.850 | +5.128 | 84.099 / 57.517 / 93.867 | -0.019 / 0.003 / 0.167 |
| within_person_random5 | F1_power_3 | Ridge | 132.852 | +2.126 | 82.581 / 56.933 / 102.744 | 0.018 / 0.023 / 0.002 |
| within_person_random5 | F1_power_3 | RBF | 132.860 | +2.118 | 82.566 / 57.438 / 101.954 | 0.018 / 0.006 / 0.017 |
| within_person_random5 | F2_amp_raw | Ridge | 130.999 | +3.980 | 80.766 / 56.355 / 99.656 | 0.060 / 0.043 / 0.061 |
| within_person_random5 | F2_amp_raw | RBF | 128.945 | +6.034 | 80.787 / 55.440 / 98.740 | 0.060 / 0.074 / 0.078 |
| within_person_random5 | F3_amp_deagc | Ridge | 130.993 | +3.985 | 80.465 / 56.940 / 99.626 | 0.067 / 0.023 / 0.061 |
| within_person_random5 | F3_amp_deagc | RBF | 128.171 | +6.808 | 80.512 / 55.218 / 97.618 | 0.066 / 0.081 / 0.099 |
| within_person_random5 | F4_cov_raw | Ridge | 126.796 | +8.183 | 77.064 / 56.119 / 95.409 | 0.144 / 0.051 / 0.139 |
| within_person_random5 | F4_cov_raw | RBF | 125.115 | +9.863 | 75.737 / 57.278 / 94.566 | 0.174 / 0.011 / 0.154 |
| within_person_random5 | F5_cov_ratio | Ridge | 127.992 | +6.986 | 78.493 / 56.911 / 97.130 | 0.112 / 0.024 / 0.108 |
| within_person_random5 | F5_cov_ratio | RBF | 125.355 | +9.623 | 77.523 / 56.507 / 95.390 | 0.134 / 0.038 / 0.139 |
| within_person_random5 | F6_dyn_psd_wide | Ridge | 134.264 | +0.714 | 81.785 / 57.883 / 105.610 | 0.036 / -0.010 / -0.055 |
| within_person_random5 | F6_dyn_psd_wide | RBF | 131.314 | +3.664 | 82.068 / 55.200 / 103.290 | 0.030 / 0.082 / -0.009 |
| within_person_random5 | F7_F3_locked | Ridge | 127.051 | +7.927 | 78.394 / 56.442 / 93.852 | 0.115 / 0.040 / 0.167 |
| within_person_random5 | F7_F3_locked | RBF | 125.821 | +9.157 | 77.884 / 54.787 / 93.968 | 0.126 / 0.095 / 0.165 |
| within_person_random5 | F8_concat_all | Ridge | 126.828 | +8.150 | 78.262 / 55.532 / 95.494 | 0.118 / 0.071 / 0.138 |
| within_person_random5 | F8_concat_all | RBF | 124.324 | +10.655 | 77.697 / 55.145 / 93.919 | 0.130 / 0.084 / 0.166 |
| within_person_random5 | F7_linear_fixed | Ridge | 124.573 | +10.405 | 76.713 / 55.616 / 91.642 | 0.152 / 0.068 / 0.206 |
| within_person_random5 | F7_linear_fixed | RBF | 121.508 | +13.471 | 75.620 / 53.652 / 89.969 | 0.176 / 0.132 / 0.235 |
| within_person_block3 | baseline | reference_mean | 144.355 | +0.000 | 86.323 / 57.775 / 114.363 | 0.000 / 0.000 / 0.000 |
| within_person_block3 | baseline | geometric_median | 139.972 | +4.383 | 86.640 / 58.508 / 112.065 | -0.007 / -0.026 / 0.040 |
| within_person_block3 | baseline | action_static | 139.972 | +4.383 | 86.640 / 58.508 / 112.065 | -0.007 / -0.026 / 0.040 |
| within_person_block3 | F0_clip_idx | Ridge | 146.072 | -1.716 | 87.877 / 60.765 / 113.531 | -0.036 / -0.106 / 0.015 |
| within_person_block3 | F0_clip_idx | RBF | 169.303 | -24.947 | 108.271 / 103.818 / 116.035 | -0.573 / -2.229 / -0.029 |
| within_person_block3 | F1_power_3 | Ridge | 144.790 | -0.435 | 84.378 / 60.280 / 113.730 | 0.045 / -0.089 / 0.011 |
| within_person_block3 | F1_power_3 | RBF | 148.647 | -4.292 | 85.560 / 63.737 / 117.688 | 0.018 / -0.217 / -0.059 |
| within_person_block3 | F2_amp_raw | Ridge | 147.954 | -3.598 | 84.326 / 64.635 / 116.445 | 0.046 / -0.252 / -0.037 |
| within_person_block3 | F2_amp_raw | RBF | 147.300 | -2.944 | 82.651 / 62.200 / 118.935 | 0.083 / -0.159 / -0.082 |
| within_person_block3 | F3_amp_deagc | Ridge | 147.266 | -2.911 | 85.536 / 64.175 / 114.346 | 0.018 / -0.234 / 0.000 |
| within_person_block3 | F3_amp_deagc | RBF | 145.174 | -0.818 | 81.366 / 61.410 / 115.274 | 0.112 / -0.130 / -0.016 |
| within_person_block3 | F4_cov_raw | Ridge | 143.092 | +1.263 | 83.003 / 61.986 / 112.122 | 0.075 / -0.151 / 0.039 |
| within_person_block3 | F4_cov_raw | RBF | 142.709 | +1.646 | 77.770 / 63.836 / 113.248 | 0.188 / -0.221 / 0.019 |
| within_person_block3 | F5_cov_ratio | Ridge | 145.796 | -1.440 | 85.733 / 63.763 / 113.792 | 0.014 / -0.218 / 0.010 |
| within_person_block3 | F5_cov_ratio | RBF | 144.968 | -0.613 | 81.240 / 64.026 / 114.696 | 0.114 / -0.228 / -0.006 |
| within_person_block3 | F6_dyn_psd_wide | Ridge | 149.471 | -5.116 | 87.171 / 65.319 / 117.537 | -0.020 / -0.278 / -0.056 |
| within_person_block3 | F6_dyn_psd_wide | RBF | 148.465 | -4.109 | 82.772 / 62.130 / 119.494 | 0.081 / -0.156 / -0.092 |
| within_person_block3 | F7_F3_locked | Ridge | 143.204 | +1.152 | 83.570 / 62.156 / 110.704 | 0.063 / -0.157 / 0.063 |
| within_person_block3 | F7_F3_locked | RBF | 141.798 | +2.557 | 78.528 / 62.314 / 110.581 | 0.172 / -0.163 / 0.065 |
| within_person_block3 | F8_concat_all | Ridge | 145.556 | -1.201 | 83.084 / 64.440 / 113.088 | 0.074 / -0.244 / 0.022 |
| within_person_block3 | F8_concat_all | RBF | 142.607 | +1.748 | 78.976 / 62.720 / 113.040 | 0.163 / -0.179 / 0.023 |
| within_person_block3 | F7_linear_fixed | Ridge | 142.310 | +2.045 | 82.944 / 62.626 / 109.301 | 0.077 / -0.175 / 0.087 |
| within_person_block3 | F7_linear_fixed | RBF | 140.572 | +3.783 | 79.909 / 61.924 / 107.505 | 0.143 / -0.149 / 0.116 |
| within_room_loso | baseline | reference_mean | 168.188 | +0.000 | 114.169 / 65.112 / 120.030 | 0.000 / 0.000 / 0.000 |
| within_room_loso | baseline | geometric_median | 166.515 | +1.673 | 113.082 / 65.664 / 120.254 | 0.019 / -0.017 / -0.004 |
| within_room_loso | baseline | action_static | 154.073 | +14.115 | 106.601 / 44.281 / 105.747 | 0.128 / 0.537 / 0.224 |
| within_room_loso | F0_clip_idx | Ridge | 166.331 | +1.857 | 114.229 / 65.137 / 115.982 | -0.001 / -0.001 / 0.066 |
| within_room_loso | F0_clip_idx | RBF | 163.174 | +5.014 | 113.266 / 57.238 / 110.461 | 0.016 / 0.227 / 0.153 |
| within_room_loso | F1_power_3 | Ridge | 169.530 | -1.342 | 110.972 / 66.341 / 123.807 | 0.055 / -0.038 / -0.064 |
| within_room_loso | F1_power_3 | RBF | 169.465 | -1.277 | 113.090 / 66.394 / 122.178 | 0.019 / -0.040 / -0.036 |
| within_room_loso | F2_amp_raw | Ridge | 169.782 | -1.594 | 114.966 / 65.483 / 121.079 | -0.014 / -0.011 / -0.018 |
| within_room_loso | F2_amp_raw | RBF | 162.921 | +5.267 | 103.965 / 64.574 / 118.135 | 0.171 / 0.016 / 0.031 |
| within_room_loso | F3_amp_deagc | Ridge | 167.154 | +1.034 | 111.917 / 65.671 / 119.361 | 0.039 / -0.017 / 0.011 |
| within_room_loso | F3_amp_deagc | RBF | 162.084 | +6.104 | 98.735 / 64.493 / 121.155 | 0.252 / 0.019 / -0.019 |
| within_room_loso | F4_cov_raw | Ridge | 175.238 | -7.050 | 118.291 / 69.605 / 126.056 | -0.074 / -0.143 / -0.103 |
| within_room_loso | F4_cov_raw | RBF | 160.721 | +7.467 | 98.415 / 64.292 / 121.185 | 0.257 / 0.025 / -0.019 |
| within_room_loso | F5_cov_ratio | Ridge | 170.093 | -1.905 | 113.844 / 68.249 / 122.430 | 0.006 / -0.099 / -0.040 |
| within_room_loso | F5_cov_ratio | RBF | 164.202 | +3.986 | 100.338 / 65.688 / 125.638 | 0.228 / -0.018 / -0.096 |
| within_room_loso | F6_dyn_psd_wide | Ridge | 168.508 | -0.320 | 111.771 / 63.159 / 123.632 | 0.042 / 0.059 / -0.061 |
| within_room_loso | F6_dyn_psd_wide | RBF | 166.520 | +1.668 | 105.108 / 63.853 / 122.731 | 0.152 / 0.038 / -0.046 |
| within_room_loso | F7_F3_locked | Ridge | 166.234 | +1.954 | 113.075 / 67.251 / 115.710 | 0.019 / -0.067 / 0.071 |
| within_room_loso | F7_F3_locked | RBF | 159.549 | +8.639 | 104.180 / 67.356 / 108.950 | 0.167 / -0.070 / 0.176 |
| within_room_loso | F8_concat_all | Ridge | 172.211 | -4.023 | 119.716 / 66.826 / 123.631 | -0.100 / -0.053 / -0.061 |
| within_room_loso | F8_concat_all | RBF | 161.292 | +6.896 | 101.966 / 64.269 / 118.019 | 0.202 / 0.026 / 0.033 |
| within_room_loso | F7_linear_fixed | Ridge | 169.718 | -1.530 | 118.706 / 69.834 / 116.938 | -0.081 / -0.150 / 0.051 |
| within_room_loso | F7_linear_fixed | RBF | 160.865 | +7.323 | 104.410 / 64.047 / 113.442 | 0.164 / 0.032 / 0.107 |
| cross_room_loro | baseline | reference_mean | 182.504 | +0.000 | 133.003 / 65.516 / 116.406 | 0.000 / 0.000 / 0.000 |
| cross_room_loro | baseline | geometric_median | 184.501 | -1.997 | 136.225 / 66.034 / 117.038 | -0.049 / -0.016 / -0.011 |
| cross_room_loro | baseline | action_static | 171.352 | +11.152 | 129.436 / 44.061 / 102.540 | 0.053 / 0.548 / 0.224 |
| cross_room_loro | F0_clip_idx | Ridge | 182.029 | +0.475 | 133.111 / 65.545 / 114.794 | -0.002 / -0.001 / 0.027 |
| cross_room_loro | F0_clip_idx | RBF | 176.833 | +5.671 | 132.454 / 57.114 / 106.117 | 0.008 / 0.240 / 0.169 |
| cross_room_loro | F1_power_3 | Ridge | 187.886 | -5.382 | 138.152 / 67.043 / 117.822 | -0.079 / -0.047 / -0.024 |
| cross_room_loro | F1_power_3 | RBF | 191.221 | -8.717 | 139.571 / 68.811 / 123.499 | -0.101 / -0.103 / -0.126 |
| cross_room_loro | F2_amp_raw | Ridge | 186.015 | -3.511 | 138.223 / 65.379 / 116.804 | -0.080 / 0.004 / -0.007 |
| cross_room_loro | F2_amp_raw | RBF | 188.977 | -6.473 | 137.038 / 66.557 / 122.798 | -0.062 / -0.032 / -0.113 |
| cross_room_loro | F3_amp_deagc | Ridge | 182.687 | -0.183 | 134.256 / 64.888 / 116.242 | -0.019 / 0.019 / 0.003 |
| cross_room_loro | F3_amp_deagc | RBF | 185.417 | -2.913 | 132.198 / 65.988 / 123.734 | 0.012 / -0.014 / -0.130 |
| cross_room_loro | F4_cov_raw | Ridge | 184.542 | -2.038 | 136.203 / 65.422 / 116.117 | -0.049 / 0.003 / 0.005 |
| cross_room_loro | F4_cov_raw | RBF | 189.756 | -7.252 | 145.253 / 64.901 / 116.037 | -0.193 / 0.019 / 0.006 |
| cross_room_loro | F5_cov_ratio | Ridge | 183.937 | -1.433 | 135.193 / 65.433 / 116.321 | -0.033 / 0.003 / 0.001 |
| cross_room_loro | F5_cov_ratio | RBF | 191.036 | -8.532 | 146.980 / 65.157 / 116.340 | -0.221 / 0.011 / 0.001 |
| cross_room_loro | F6_dyn_psd_wide | Ridge | 185.585 | -3.081 | 137.806 / 64.456 / 117.667 | -0.074 / 0.032 / -0.022 |
| cross_room_loro | F6_dyn_psd_wide | RBF | 179.357 | +3.147 | 127.511 / 64.195 / 120.505 | 0.081 / 0.040 / -0.072 |
| cross_room_loro | F7_F3_locked | Ridge | 185.010 | -2.506 | 137.154 / 66.039 / 117.787 | -0.063 / -0.016 / -0.024 |
| cross_room_loro | F7_F3_locked | RBF | 203.381 | -20.877 | 157.596 / 68.452 / 131.395 | -0.404 / -0.092 / -0.274 |
| cross_room_loro | F8_concat_all | Ridge | 185.148 | -2.644 | 137.979 / 64.552 / 116.227 | -0.076 / 0.029 / 0.003 |
| cross_room_loro | F8_concat_all | RBF | 186.853 | -4.349 | 138.087 / 65.312 / 119.033 | -0.078 / 0.006 / -0.046 |
| cross_room_loro | F7_linear_fixed | Ridge | 186.250 | -3.746 | 136.699 / 67.195 / 116.863 | -0.056 / -0.052 / -0.008 |
| cross_room_loro | F7_linear_fixed | RBF | 185.227 | -2.723 | 135.221 / 66.790 / 119.233 | -0.034 / -0.039 / -0.049 |

段均值列衡量静态骨盆可观测性；统一逐帧指标另外写入 CSV/JSON。同人 R² 参考为该人的训练段均值；同房为等权供体均值（无查询人标签的 EB 常数缩退）；跨房为训练房 Root 均值。`action_static` 无训练同类时回退至几何中位。
Action Probe: within_room_loso and cross_room_loro only; within-person held-clip folds are excluded.

| Protocol | Feature | Top-1 | Top-3 |
|---|---|---:|---:|
| within_room_loso | F2_amp_raw | 12.10% | 26.17% |
| within_room_loso | F3_amp_deagc | 13.33% | 27.28% |
| within_room_loso | F4_cov_raw | 7.90% | 20.12% |
| within_room_loso | F5_cov_ratio | 7.04% | 18.15% |
| within_room_loso | F6_dyn_psd_wide | 17.28% | 38.15% |
| within_room_loso | F7_F3_locked | 8.89% | 20.37% |
| within_room_loso | F8_concat_all | 14.69% | 34.07% |
| within_room_loso | F7_linear_fixed | 7.04% | 19.88% |
| cross_room_loro | F2_amp_raw | 6.17% | 20.25% |
| cross_room_loro | F3_amp_deagc | 8.27% | 20.99% |
| cross_room_loro | F4_cov_raw | 3.46% | 11.36% |
| cross_room_loro | F5_cov_ratio | 2.59% | 11.48% |
| cross_room_loro | F6_dyn_psd_wide | 12.35% | 30.62% |
| cross_room_loro | F7_F3_locked | 2.22% | 8.64% |
| cross_room_loro | F8_concat_all | 7.53% | 21.23% |
| cross_room_loro | F7_linear_fixed | 3.58% | 10.99% |

## 特征碰撞：最近 1% / 最远 50% 的 Root L2 比值

特征按其余同房人拟合标准化，严格排除同人配对。最优特征按同房 OOF 选定，仅作探索性描述，不用于显著性推断。
| 特征 | 距离 | 同动作 | 同动作标签洗牌 |
|---|---|---:|---:|
| F7_F3_locked | euclidean | 0.781 | 0.968 |
| F7_F3_locked | cosine | 0.738 | 0.831 |
| F7_linear_fixed | euclidean | 0.886 | 0.941 |
| F7_linear_fixed | cosine | 0.864 | 0.907 |
| F8_concat_all | euclidean | 0.787 | 0.939 |
| F8_concat_all | cosine | 0.751 | 0.881 |

### F7 single-variable contrast

| Protocol | Model | Root delta (linear - locked, mm) |
|---|---|---:|
| within_person_random5 | Ridge | -2.478 |
| within_person_random5 | RBF | -4.314 |
| within_person_block3 | Ridge | -0.894 |
| within_person_block3 | RBF | -1.226 |
| within_room_loso | Ridge | +3.483 |
| within_room_loso | RBF | +1.316 |
| cross_room_loro | Ridge | +1.240 |
| cross_room_loro | RBF | -18.155 |

Raw MAT opens / unique: 240570 / 240570; violations=0.
Rung 3 input pack: 0.000 GB; raw acquisition: 234.17s.
- rung02_seconds: 99.24s.
