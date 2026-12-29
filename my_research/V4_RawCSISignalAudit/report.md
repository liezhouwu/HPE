# V4 原始 CSI 物理信号体检

E01–E03，直接读取原始 MAT 与 GT。
**full**：30 人、810 段；CPU 8 工作线程；耗时 358.23 s。
单段工作线程 I/O / 计算均值 0.760 / 2.658 s；并行壁钟提取 0.429 s/段。

## 1. Stage 2A 源码取证

- **有符号特征公式**：直接对 H 做每链路窗内复均值减除 + 128 包 Hann FFT；没有跨天线共轭乘积。先取 |FFT|²，再跨 114 个子载波平均，故不是复数相消。保留非 DC ±1…±24 bins；log1p 后减录制 p10。窗内去 DC 不等同于完整多径/CFO 清洗。
  - `V4_Stage2A_InRoomNeuralAudit/features.py:13`, `V4_Stage2A_InRoomNeuralAudit/features.py:15`, `V4_Stage2A_InRoomNeuralAudit/features.py:22`, `V4_Stage2A_InRoomNeuralAudit/features.py:24`, `V4_Stage2A_InRoomNeuralAudit/features.py:26`
- **为何 A3 与 B1 翻转时 Root 恰好不变**：翻转的是整个动态输入的有符号频轴，不是只调用 Rel。A3 的 RootHead 只读空间编码 s，B1 没有 root_adapter 且断言固定 EB 根逐位不变。0/30 不能证伪原始 CSI 的方向信息。A1 的 RootHead 会读动态编码。
  - `V4_Stage2A_InRoomNeuralAudit/training.py:121`, `V4_Stage2A_InRoomNeuralAudit/neural.py:15`, `V4_Stage2A_InRoomNeuralAudit/neural.py:85`, `V4_Stage2A_InRoomNeuralAudit/neural.py:118`, `V4_Stage2A_InRoomNeuralAudit/episodes.py:224`, `V4_Stage2A_InRoomNeuralAudit/report.md:272`, `V4_Stage2A_InRoomNeuralAudit/report.md:280`
- **输入丢弃的维度**：动态流留 50 个窗中心、3 天线和 48 个功率 bin，丢包级波形、FFT 复相位及 114 子载波身份；三层卷积再把 48 个频点压到 6 个，时间轴仍为 50。空间流已是 F3/F1 的 339 维段内局部统计（CIR/PDP 与幅值轮廓/天线比），不保留逐包复相位、原样全子载波复数张量或其余 247 个中心；LayerNorm/线性投影为 64，TCN 不降采样时间。
  - `V4_Stage2A_InRoomNeuralAudit/features.py:12`, `V4_Stage2A_InRoomNeuralAudit/features.py:84`, `V4_Stage2A_InRoomNeuralAudit/features.py:15`, `V4_Stage2A_InRoomNeuralAudit/neural.py:45`, `V4_Stage2A_InRoomNeuralAudit/neural.py:35`, `V4_Stage2A_InRoomNeuralAudit/neural.py:37`

## 2. 原始硬件数据体检

比例按录像计算，再按受试者等权。增益方差比是公共轨迹方差 / 动态对数幅值方差，不是正交回归 R²。SFO 斜率波动也含传播相位变化。

| 指标 | E01 | E02 | E03 | Overall |
| --- | --- | --- | --- | --- |
| nonstandard_recording | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| frame_file_count | 297.0000 | 297.0000 | 297.0000 | 297.0000 |
| packet_count | 2970.0000 | 2970.0000 | 2970.0000 | 2970.0000 |
| nonstandard_packet_frames_fraction | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| missing_frame_fraction | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| malformed_frame_fraction | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| invalid_packet_fraction | 0.0053 | 0.0033 | 0.0036 | 0.0041 |
| nan_inf_packet_fraction | 0.0053 | 0.0033 | 0.0036 | 0.0041 |
| zero_packet_fraction | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| missing_packet_fraction | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| duplicate_fraction | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| agc_gt_0.05 | 0.2298 | 0.2322 | 0.2669 | 0.2430 |
| agc_gt_0.10 | 0.0545 | 0.0507 | 0.0714 | 0.0589 |
| agc_gt_0.20 | 0.0031 | 0.0038 | 0.0067 | 0.0045 |
| gain_variance_ratio | 0.0942 | 0.1208 | 0.1283 | 0.1144 |
| r_raw | 0.3109 | 0.2448 | 0.3136 | 0.2898 |
| r_conj | 0.9726 | 0.9736 | 0.9754 | 0.9739 |
| sfo_slope_sd_rad_per_bin | 0.0266 | 0.0249 | 0.0194 | 0.0236 |

## 3. 清洗管线与子载波集中度

SNR 是频带功率密度比，不是外部噪声真值。P4 在 0.3–15 Hz 带通之后测得的高 SNR 受滤波压噪影响；横向比较应使用同一复投影矩阵应用于带通前 P3 的宽带校验。Top20 指 23/114，按 SNR 排序，能量份额用低频功率。

| 组 | 处理 | snr_db | broadband_projection_snr_db | mean_abs_dai | sd_dai | gini_snr | top20_energy_share | top20_r_delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E01 | P0_RawAmp | 8.4991 | — | — | — | — | — | — |
| E01 | P1_DeAGC_Amp | 5.4522 | — | — | — | 0.3027 | 0.1834 | -0.0099 |
| E01 | P2_ConjProd_Mean | 15.0185 | — | 0.1656 | 0.2013 | — | — | — |
| E01 | P3_CSIRatio_PerSub | 14.1510 | — | 0.0982 | 0.1204 | 0.1843 | 0.3024 | 0.0068 |
| E01 | P4_CSIRatio_ComplexSVD | 48.8752 | 15.8042 | 0.1167 | 0.1431 | — | — | — |
| E01 | P3_Top20Sub | 15.7469 | — | 0.1428 | 0.1723 | — | — | — |
| E02 | P0_RawAmp | 7.6703 | — | — | — | — | — | — |
| E02 | P1_DeAGC_Amp | 5.3198 | — | — | — | 0.2902 | 0.2204 | 0.0101 |
| E02 | P2_ConjProd_Mean | 14.2664 | — | 0.1626 | 0.1964 | — | — | — |
| E02 | P3_CSIRatio_PerSub | 13.7100 | — | 0.0976 | 0.1193 | 0.1646 | 0.3174 | 0.0015 |
| E02 | P4_CSIRatio_ComplexSVD | 47.9121 | 14.6989 | 0.1196 | 0.1459 | — | — | — |
| E02 | P3_Top20Sub | 15.1440 | — | 0.1383 | 0.1672 | — | — | — |
| E03 | P0_RawAmp | 6.9032 | — | — | — | — | — | — |
| E03 | P1_DeAGC_Amp | 5.2016 | — | — | — | 0.2890 | 0.2195 | 0.0029 |
| E03 | P2_ConjProd_Mean | 14.2959 | — | 0.1655 | 0.2011 | — | — | — |
| E03 | P3_CSIRatio_PerSub | 13.4531 | — | 0.1108 | 0.1354 | 0.1714 | 0.3117 | 0.0025 |
| E03 | P4_CSIRatio_ComplexSVD | 47.5357 | 14.2795 | 0.1284 | 0.1566 | — | — | — |
| E03 | P3_Top20Sub | 14.9980 | — | 0.1503 | 0.1815 | — | — | — |
| Overall | P0_RawAmp | 7.6909 | — | — | — | — | — | — |
| Overall | P1_DeAGC_Amp | 5.3246 | — | — | — | 0.2940 | 0.2078 | 0.0010 |
| Overall | P2_ConjProd_Mean | 14.5269 | — | 0.1646 | 0.1996 | — | — | — |
| Overall | P3_CSIRatio_PerSub | 13.7714 | — | 0.1022 | 0.1250 | 0.1734 | 0.3105 | 0.0036 |
| Overall | P4_CSIRatio_ComplexSVD | 48.1077 | 14.9275 | 0.1216 | 0.1485 | — | — | — |
| Overall | P3_Top20Sub | 15.2963 | — | 0.1438 | 0.1737 | — | — | — |

## 4. 真值、时延与欠采样

lag > 0 表示 CSI 在 t 对应真值 t+lag。峰值取组内受试者等权曲线的最大有符号 r，不是逐录像挑峰。STFT 用有效窗；50 帧同时间跨度比较不重新差分。

| 组 | GT >0.89 Hz 动态能量比例 | AGC |dg| 与相对肢体速率 r | 骨盆速率 mm/s | 肢体速率 mm/s |
| --- | --- | --- | --- | --- |
| E01 | 0.7106 | 0.0113 | 166.8427 | 310.2406 |
| E02 | 0.6486 | 0.0018 | 144.4875 | 281.2429 |
| E03 | 0.6543 | -0.0011 | 150.3345 | 275.3225 |
| Overall | 0.6712 | 0.0040 | 153.8882 | 288.9354 |

| 组 | 处理 | r@0 | r@+4 | 峰值 lag | 峰值 r | 匹配区间 10Hz r | 50 帧 r | 50−10Hz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E01 | P0_RawAmp | -0.0280 | -0.0295 | -3 | 0.0750 | -0.0280 | -0.0330 | -0.0050 |
| E01 | P1_DeAGC_Amp | -0.0065 | -0.0119 | -3 | 0.0288 | -0.0056 | -0.0145 | -0.0090 |
| E01 | P2_ConjProd_Mean | -0.0113 | -0.0296 | -4 | 0.0994 | -0.0113 | -0.0094 | 0.0019 |
| E01 | P3_CSIRatio_PerSub | -0.0342 | -0.0344 | -4 | 0.0990 | -0.0340 | -0.0351 | -0.0011 |
| E01 | P4_CSIRatio_ComplexSVD | -0.0336 | -0.0368 | -4 | 0.1093 | -0.0335 | -0.0335 | 0.0000 |
| E01 | P3_Top20Sub | -0.0273 | -0.0446 | -4 | 0.1106 | -0.0271 | -0.0335 | -0.0064 |
| E02 | P0_RawAmp | 0.0132 | -0.0334 | -3 | 0.0946 | 0.0130 | 0.0051 | -0.0079 |
| E02 | P1_DeAGC_Amp | 0.0028 | -0.0068 | -3 | 0.0281 | 0.0016 | -0.0031 | -0.0047 |
| E02 | P2_ConjProd_Mean | 0.0197 | -0.0374 | -3 | 0.1083 | 0.0195 | 0.0196 | 0.0002 |
| E02 | P3_CSIRatio_PerSub | 0.0197 | -0.0481 | -3 | 0.1325 | 0.0192 | 0.0204 | 0.0013 |
| E02 | P4_CSIRatio_ComplexSVD | 0.0209 | -0.0517 | -3 | 0.1465 | 0.0202 | 0.0220 | 0.0018 |
| E02 | P3_Top20Sub | 0.0212 | -0.0455 | -3 | 0.1299 | 0.0210 | 0.0172 | -0.0038 |
| E03 | P0_RawAmp | -0.0095 | -0.0326 | -4 | 0.0622 | -0.0089 | -0.0102 | -0.0013 |
| E03 | P1_DeAGC_Amp | -0.0115 | -0.0168 | -4 | 0.0148 | -0.0113 | -0.0091 | 0.0022 |
| E03 | P2_ConjProd_Mean | 0.0008 | -0.0416 | -4 | 0.0824 | 0.0014 | 0.0067 | 0.0053 |
| E03 | P3_CSIRatio_PerSub | 0.0037 | -0.0527 | -3 | 0.1156 | 0.0041 | 0.0063 | 0.0022 |
| E03 | P4_CSIRatio_ComplexSVD | 0.0066 | -0.0567 | -3 | 0.1251 | 0.0069 | 0.0091 | 0.0022 |
| E03 | P3_Top20Sub | 0.0062 | -0.0521 | -3 | 0.1169 | 0.0063 | 0.0046 | -0.0017 |
| Overall | P0_RawAmp | -0.0081 | -0.0318 | -3 | 0.0769 | -0.0080 | -0.0127 | -0.0047 |
| Overall | P1_DeAGC_Amp | -0.0051 | -0.0118 | -3 | 0.0236 | -0.0051 | -0.0089 | -0.0038 |
| Overall | P2_ConjProd_Mean | 0.0030 | -0.0362 | -3 | 0.0961 | 0.0032 | 0.0056 | 0.0025 |
| Overall | P3_CSIRatio_PerSub | -0.0036 | -0.0451 | -3 | 0.1156 | -0.0036 | -0.0028 | 0.0008 |
| Overall | P4_CSIRatio_ComplexSVD | -0.0020 | -0.0484 | -3 | 0.1268 | -0.0021 | -0.0008 | 0.0013 |
| Overall | P3_Top20Sub | 0.0001 | -0.0474 | -3 | 0.1190 | 0.0001 | -0.0039 | -0.0040 |

`summary.json` 保存每组完整的 17 个 lag 点及所有骨盆/末端关节轴相关。极性反转使有符号 r 反号，但必然保留最大 |r|；绝对相关不变不能作为防作弊成功。时间反转同时翻转频号并反转帧序。

| 组 | 处理 | 对照 | DAI max |r| | 质心 max |r| | DAI→X signed r | DAI→Z signed r |
| --- | --- | --- | --- | --- | --- | --- |
| E01 | P2_ConjProd_Mean | clean | 0.2094 | 0.2016 | 0.0190 | -0.0250 |
| E01 | P2_ConjProd_Mean | doppler_flip | 0.2094 | 0.2016 | -0.0190 | 0.0250 |
| E01 | P2_ConjProd_Mean | time_reverse | 0.2224 | 0.2118 | -0.0137 | 0.0010 |
| E01 | P3_CSIRatio_PerSub | clean | 0.1997 | 0.1892 | 0.0140 | -0.0103 |
| E01 | P3_CSIRatio_PerSub | doppler_flip | 0.1997 | 0.1892 | -0.0140 | 0.0103 |
| E01 | P3_CSIRatio_PerSub | time_reverse | 0.2208 | 0.2051 | 0.0052 | -0.0076 |
| E01 | P4_CSIRatio_ComplexSVD | clean | 0.2001 | 0.1932 | 0.0162 | -0.0101 |
| E01 | P4_CSIRatio_ComplexSVD | doppler_flip | 0.2001 | 0.1932 | -0.0162 | 0.0101 |
| E01 | P4_CSIRatio_ComplexSVD | time_reverse | 0.2208 | 0.2105 | 0.0057 | -0.0073 |
| E01 | P3_Top20Sub | clean | 0.2264 | 0.2150 | 0.0353 | -0.0124 |
| E01 | P3_Top20Sub | doppler_flip | 0.2264 | 0.2150 | -0.0353 | 0.0124 |
| E01 | P3_Top20Sub | time_reverse | 0.2440 | 0.2426 | -0.0141 | 0.0006 |
| E02 | P2_ConjProd_Mean | clean | 0.2193 | 0.2071 | -0.0067 | 0.0009 |
| E02 | P2_ConjProd_Mean | doppler_flip | 0.2193 | 0.2071 | 0.0067 | -0.0009 |
| E02 | P2_ConjProd_Mean | time_reverse | 0.2190 | 0.2093 | 0.0019 | -0.0070 |
| E02 | P3_CSIRatio_PerSub | clean | 0.2103 | 0.1959 | -0.0170 | -0.0031 |
| E02 | P3_CSIRatio_PerSub | doppler_flip | 0.2103 | 0.1959 | 0.0170 | 0.0031 |
| E02 | P3_CSIRatio_PerSub | time_reverse | 0.2120 | 0.2001 | 0.0135 | -0.0020 |
| E02 | P4_CSIRatio_ComplexSVD | clean | 0.2088 | 0.1989 | -0.0208 | -0.0072 |
| E02 | P4_CSIRatio_ComplexSVD | doppler_flip | 0.2088 | 0.1989 | 0.0208 | 0.0072 |
| E02 | P4_CSIRatio_ComplexSVD | time_reverse | 0.2119 | 0.2052 | 0.0124 | -0.0041 |
| E02 | P3_Top20Sub | clean | 0.2151 | 0.2037 | -0.0254 | -0.0008 |
| E02 | P3_Top20Sub | doppler_flip | 0.2151 | 0.2037 | 0.0254 | 0.0008 |
| E02 | P3_Top20Sub | time_reverse | 0.2224 | 0.2146 | 0.0198 | 0.0039 |
| E03 | P2_ConjProd_Mean | clean | 0.2239 | 0.2126 | 0.0349 | -0.0221 |
| E03 | P2_ConjProd_Mean | doppler_flip | 0.2239 | 0.2126 | -0.0349 | 0.0221 |
| E03 | P2_ConjProd_Mean | time_reverse | 0.2350 | 0.2221 | 0.0291 | -0.0123 |
| E03 | P3_CSIRatio_PerSub | clean | 0.2129 | 0.1990 | -0.0000 | -0.0149 |
| E03 | P3_CSIRatio_PerSub | doppler_flip | 0.2129 | 0.1990 | 0.0000 | 0.0149 |
| E03 | P3_CSIRatio_PerSub | time_reverse | 0.2104 | 0.2013 | 0.0185 | 0.0048 |
| E03 | P4_CSIRatio_ComplexSVD | clean | 0.2079 | 0.1954 | -0.0048 | -0.0156 |
| E03 | P4_CSIRatio_ComplexSVD | doppler_flip | 0.2079 | 0.1954 | 0.0048 | 0.0156 |
| E03 | P4_CSIRatio_ComplexSVD | time_reverse | 0.2080 | 0.2010 | 0.0172 | 0.0046 |
| E03 | P3_Top20Sub | clean | 0.2172 | 0.2086 | -0.0118 | -0.0132 |
| E03 | P3_Top20Sub | doppler_flip | 0.2172 | 0.2086 | 0.0118 | 0.0132 |
| E03 | P3_Top20Sub | time_reverse | 0.2153 | 0.2092 | 0.0239 | 0.0077 |
| Overall | P2_ConjProd_Mean | clean | 0.2175 | 0.2071 | 0.0157 | -0.0154 |
| Overall | P2_ConjProd_Mean | doppler_flip | 0.2175 | 0.2071 | -0.0157 | 0.0154 |
| Overall | P2_ConjProd_Mean | time_reverse | 0.2255 | 0.2144 | 0.0058 | -0.0061 |
| Overall | P3_CSIRatio_PerSub | clean | 0.2077 | 0.1947 | -0.0010 | -0.0094 |
| Overall | P3_CSIRatio_PerSub | doppler_flip | 0.2077 | 0.1947 | 0.0010 | 0.0094 |
| Overall | P3_CSIRatio_PerSub | time_reverse | 0.2144 | 0.2022 | 0.0124 | -0.0016 |
| Overall | P4_CSIRatio_ComplexSVD | clean | 0.2056 | 0.1958 | -0.0031 | -0.0110 |
| Overall | P4_CSIRatio_ComplexSVD | doppler_flip | 0.2056 | 0.1958 | 0.0031 | 0.0110 |
| Overall | P4_CSIRatio_ComplexSVD | time_reverse | 0.2135 | 0.2056 | 0.0118 | -0.0022 |
| Overall | P3_Top20Sub | clean | 0.2196 | 0.2091 | -0.0006 | -0.0088 |
| Overall | P3_Top20Sub | doppler_flip | 0.2196 | 0.2091 | 0.0006 | 0.0088 |
| Overall | P3_Top20Sub | time_reverse | 0.2272 | 0.2221 | 0.0099 | 0.0041 |

## 5. Ridge 动作可分性与姿态原型

Top-k 为百分比，原型误差为 mm。受试者分组内验选择 α；源域每动作原型为录像时间均值的逐关节 3D 几何中位数。软路由固定温度 1。帧逆序、频轴翻转只作用于查询，不重新拟合。

| 组 | 协议 | 处理 | 对照 | Top-1 % | Top-3 % | 硬 Rel | 硬 PA | 软 Rel | 软 PA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E01 | within | P0_RawAmp | clean | 21.1111 | 36.2963 | 133.2658 | 114.5171 | 119.8233 | 103.6012 |
| E01 | within | P1_DeAGC_Amp | clean | 16.6667 | 38.1481 | 133.2935 | 116.5926 | 119.9620 | 103.7033 |
| E01 | within | P2_ConjProd_Mean | clean | 22.2222 | 42.9630 | 135.6461 | 117.5968 | 119.8167 | 103.5731 |
| E01 | within | P3_CSIRatio_PerSub | clean | 18.5185 | 36.6667 | 139.0723 | 121.8459 | 119.8521 | 103.6001 |
| E01 | within | P4_CSIRatio_ComplexSVD | clean | 21.8519 | 44.0741 | 137.2250 | 118.9227 | 119.7399 | 103.5163 |
| E01 | within | P3_Top20Sub | clean | 20.0000 | 45.1852 | 134.4120 | 115.6845 | 119.8101 | 103.5812 |
| E01 | loro | P0_RawAmp | clean | 18.8889 | 42.9630 | 131.9559 | 118.1272 | 118.5085 | 103.2769 |
| E01 | loro | P1_DeAGC_Amp | clean | 12.5926 | 36.2963 | 136.0117 | 122.1225 | 118.4761 | 103.2938 |
| E01 | loro | P2_ConjProd_Mean | clean | 19.6296 | 38.8889 | 133.8986 | 119.4122 | 118.4778 | 103.2982 |
| E01 | loro | P3_CSIRatio_PerSub | clean | 20.3704 | 43.7037 | 132.4437 | 117.4052 | 118.3525 | 103.1600 |
| E01 | loro | P4_CSIRatio_ComplexSVD | clean | 23.7037 | 48.8889 | 130.0052 | 113.5527 | 118.3951 | 103.1921 |
| E01 | loro | P3_Top20Sub | clean | 19.6296 | 41.8519 | 133.4344 | 118.7777 | 118.6112 | 103.4030 |
| E02 | within | P0_RawAmp | clean | 15.5556 | 35.5556 | 137.2004 | 118.3127 | 118.2346 | 101.6465 |
| E02 | within | P1_DeAGC_Amp | clean | 10.7407 | 25.5556 | 139.5504 | 122.2104 | 118.3269 | 101.7536 |
| E02 | within | P2_ConjProd_Mean | clean | 13.7037 | 33.7037 | 138.2875 | 121.6236 | 118.2284 | 101.6473 |
| E02 | within | P3_CSIRatio_PerSub | clean | 15.5556 | 34.8148 | 136.2977 | 119.2042 | 118.2374 | 101.6873 |
| E02 | within | P4_CSIRatio_ComplexSVD | clean | 15.9259 | 32.9630 | 135.4599 | 118.1015 | 118.2611 | 101.6806 |
| E02 | within | P3_Top20Sub | clean | 14.4444 | 32.2222 | 139.2763 | 121.9774 | 118.3119 | 101.7289 |
| E02 | loro | P0_RawAmp | clean | 17.4074 | 33.3333 | 132.7222 | 114.9299 | 119.0827 | 102.0038 |
| E02 | loro | P1_DeAGC_Amp | clean | 8.1481 | 22.5926 | 141.1110 | 124.9187 | 119.1862 | 102.1105 |
| E02 | loro | P2_ConjProd_Mean | clean | 17.7778 | 36.2963 | 138.7580 | 121.4968 | 119.0123 | 101.9251 |
| E02 | loro | P3_CSIRatio_PerSub | clean | 14.4444 | 34.4444 | 138.1714 | 121.6240 | 118.9890 | 101.9217 |
| E02 | loro | P4_CSIRatio_ComplexSVD | clean | 16.6667 | 39.2593 | 137.8781 | 122.9209 | 118.9415 | 101.8780 |
| E02 | loro | P3_Top20Sub | clean | 14.0741 | 35.5556 | 134.9068 | 119.6590 | 118.9668 | 101.9049 |
| E03 | within | P0_RawAmp | clean | 11.1111 | 27.7778 | 136.4809 | 119.8078 | 116.9021 | 102.1690 |
| E03 | within | P1_DeAGC_Amp | clean | 11.4815 | 25.1852 | 140.3339 | 126.4379 | 116.9543 | 102.2469 |
| E03 | within | P2_ConjProd_Mean | clean | 11.8519 | 33.7037 | 138.2461 | 122.8618 | 116.9116 | 102.1741 |
| E03 | within | P3_CSIRatio_PerSub | clean | 14.8148 | 33.7037 | 137.0298 | 121.7880 | 116.7649 | 102.0393 |
| E03 | within | P4_CSIRatio_ComplexSVD | clean | 13.3333 | 32.5926 | 138.8003 | 122.1704 | 116.8193 | 102.0801 |
| E03 | within | P3_Top20Sub | clean | 14.0741 | 30.3704 | 135.7388 | 118.8891 | 116.7539 | 102.0292 |
| E03 | loro | P0_RawAmp | clean | 14.0741 | 28.1481 | 134.2009 | 114.8909 | 116.5540 | 101.9716 |
| E03 | loro | P1_DeAGC_Amp | clean | 5.1852 | 18.1481 | 136.9389 | 122.8579 | 116.6180 | 102.0799 |
| E03 | loro | P2_ConjProd_Mean | clean | 14.0741 | 32.2222 | 140.1919 | 122.2165 | 116.5195 | 101.9507 |
| E03 | loro | P3_CSIRatio_PerSub | clean | 10.7407 | 30.7407 | 136.1690 | 121.1287 | 116.5152 | 101.9670 |
| E03 | loro | P4_CSIRatio_ComplexSVD | clean | 12.5926 | 33.7037 | 135.7089 | 120.1082 | 116.5324 | 101.9740 |
| E03 | loro | P3_Top20Sub | clean | 11.8519 | 29.6296 | 137.0073 | 119.2786 | 116.5374 | 101.9667 |
| Overall | within | P0_RawAmp | clean | 15.9259 | 33.2099 | 135.6490 | 117.5459 | 118.3200 | 102.4722 |
| Overall | within | P1_DeAGC_Amp | clean | 12.9630 | 29.6296 | 137.7259 | 121.7470 | 118.4144 | 102.5679 |
| Overall | within | P2_ConjProd_Mean | clean | 15.9259 | 36.7901 | 137.3932 | 120.6941 | 118.3189 | 102.4648 |
| Overall | within | P3_CSIRatio_PerSub | clean | 16.2963 | 35.0617 | 137.4666 | 120.9460 | 118.2848 | 102.4423 |
| Overall | within | P4_CSIRatio_ComplexSVD | clean | 17.0370 | 36.5432 | 137.1617 | 119.7315 | 118.2734 | 102.4256 |
| Overall | within | P3_Top20Sub | clean | 16.1728 | 35.9259 | 136.4757 | 118.8503 | 118.2920 | 102.4464 |
| Overall | loro | P0_RawAmp | clean | 16.7901 | 34.8148 | 132.9597 | 115.9826 | 118.0484 | 102.4175 |
| Overall | loro | P1_DeAGC_Amp | clean | 8.6420 | 25.6790 | 138.0205 | 123.2997 | 118.0934 | 102.4947 |
| Overall | loro | P2_ConjProd_Mean | clean | 17.1605 | 35.8025 | 137.6161 | 121.0418 | 118.0032 | 102.3914 |
| Overall | loro | P3_CSIRatio_PerSub | clean | 15.1852 | 36.2963 | 135.5947 | 120.0526 | 117.9523 | 102.3496 |
| Overall | loro | P4_CSIRatio_ComplexSVD | clean | 17.6543 | 40.6173 | 134.5308 | 118.8606 | 117.9563 | 102.3480 |
| Overall | loro | P3_Top20Sub | clean | 15.1852 | 35.6790 | 135.1162 | 119.2385 | 118.0385 | 102.4249 |
| Overall | within | P2_ConjProd_Mean | doppler_flip | 17.4074 | 36.2963 | 136.8624 | 120.7741 | 118.3309 | 102.4837 |
| Overall | within | P2_ConjProd_Mean | time_reverse | 17.0370 | 36.4198 | 137.2052 | 121.3551 | 118.3282 | 102.4797 |
| Overall | within | P3_CSIRatio_PerSub | doppler_flip | 14.8148 | 33.9506 | 136.7252 | 120.3058 | 118.3036 | 102.4674 |
| Overall | within | P3_CSIRatio_PerSub | time_reverse | 14.6914 | 34.6914 | 137.0946 | 120.3713 | 118.3013 | 102.4648 |
| Overall | within | P4_CSIRatio_ComplexSVD | doppler_flip | 16.2963 | 37.2840 | 135.7887 | 119.5166 | 118.2817 | 102.4455 |
| Overall | within | P4_CSIRatio_ComplexSVD | time_reverse | 16.6667 | 35.6790 | 136.2331 | 120.1662 | 118.2758 | 102.4396 |
| Overall | within | P3_Top20Sub | doppler_flip | 14.8148 | 33.0864 | 138.4331 | 120.5983 | 118.3139 | 102.4788 |
| Overall | within | P3_Top20Sub | time_reverse | 14.1975 | 32.4691 | 138.0215 | 120.6287 | 118.3098 | 102.4734 |
| Overall | loro | P2_ConjProd_Mean | doppler_flip | 17.5309 | 38.0247 | 136.0761 | 120.0631 | 118.0029 | 102.3919 |
| Overall | loro | P2_ConjProd_Mean | time_reverse | 16.6667 | 37.9012 | 136.9117 | 120.8945 | 118.0077 | 102.3975 |
| Overall | loro | P3_CSIRatio_PerSub | doppler_flip | 16.6667 | 37.1605 | 134.0109 | 118.1195 | 117.9363 | 102.3186 |
| Overall | loro | P3_CSIRatio_PerSub | time_reverse | 16.0494 | 36.4198 | 134.2252 | 119.0799 | 117.9431 | 102.3247 |
| Overall | loro | P4_CSIRatio_ComplexSVD | doppler_flip | 19.5062 | 40.9877 | 132.0159 | 115.8184 | 117.9362 | 102.3151 |
| Overall | loro | P4_CSIRatio_ComplexSVD | time_reverse | 19.8765 | 40.0000 | 131.4214 | 115.5947 | 117.9421 | 102.3205 |
| Overall | loro | P3_Top20Sub | doppler_flip | 15.0617 | 34.1975 | 134.7809 | 119.2208 | 118.0349 | 102.4093 |
| Overall | loro | P3_Top20Sub | time_reverse | 14.0741 | 33.7037 | 135.8953 | 121.2667 | 118.0411 | 102.4162 |

## 6. 受试者配对检验

N=30，双侧符号翻转，seed=42、10,000 次，族内 Holm。正负方向为左减右。

### hardware

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| hardware − hardware: r_conj | 0.6841 | 30/30 | 0.0001 | 0.0001 |

### signal

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| P1_DeAGC_Amp − P0_RawAmp: snr_db | -2.3663 | 0/30 | 0.0001 | 0.0004 |
| P3_CSIRatio_PerSub − P2_ConjProd_Mean: snr_db | -0.7556 | 6/30 | 0.0001 | 0.0004 |
| P4_CSIRatio_ComplexSVD − P2_ConjProd_Mean: broadband_projection_snr_db | 0.4006 | 20/30 | 0.0032 | 0.0032 |
| P3_Top20Sub − P3_CSIRatio_PerSub: snr_db | 1.5249 | 30/30 | 0.0001 | 0.0004 |

### kinematics

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| P1_DeAGC_Amp − P0_RawAmp: r_10hz | 0.0030 | 14/30 | 0.4143 | 1.0000 |
| P3_CSIRatio_PerSub − P2_ConjProd_Mean: r_10hz | -0.0066 | 14/30 | 0.1273 | 1.0000 |
| P4_CSIRatio_ComplexSVD − P2_ConjProd_Mean: r_10hz | -0.0051 | 15/30 | 0.2296 | 1.0000 |
| P3_Top20Sub − P3_CSIRatio_PerSub: r_10hz | 0.0036 | 16/30 | 0.1651 | 1.0000 |
| P0_RawAmp − P0_RawAmp: r_10hz_matched | 0.0047 | 15/30 | 0.2230 | 1.0000 |
| P1_DeAGC_Amp − P1_DeAGC_Amp: r_10hz_matched | 0.0038 | 18/30 | 0.2699 | 1.0000 |
| P2_ConjProd_Mean − P2_ConjProd_Mean: r_10hz_matched | -0.0025 | 13/30 | 0.5358 | 1.0000 |
| P3_CSIRatio_PerSub − P3_CSIRatio_PerSub: r_10hz_matched | -0.0008 | 16/30 | 0.8486 | 1.0000 |
| P4_CSIRatio_ComplexSVD − P4_CSIRatio_ComplexSVD: r_10hz_matched | -0.0013 | 17/30 | 0.7375 | 1.0000 |
| P3_Top20Sub − P3_Top20Sub: r_10hz_matched | 0.0040 | 19/30 | 0.3653 | 1.0000 |

### within

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: top1 | -0.0296 | 12/30 | 0.0440 | 0.9239 |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: top3 | -0.0358 | 11/30 | 0.0776 | 1.0000 |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: hard_rel_mm | 2.0769 | 14/30 | 0.2279 | 1.0000 |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: hard_pa_mm | 4.2011 | 9/30 | 0.0119 | 0.2618 |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: soft_rel_mm | 0.0944 | 6/30 | 0.0011 | 0.0253 |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: soft_pa_mm | 0.0957 | 6/30 | 0.0003 | 0.0072 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: top1 | 0.0037 | 14/30 | 0.8785 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: top3 | -0.0173 | 9/30 | 0.4316 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: hard_rel_mm | 0.0733 | 14/30 | 0.9656 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: hard_pa_mm | 0.2519 | 14/30 | 0.8894 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: soft_rel_mm | -0.0341 | 19/30 | 0.2595 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: soft_pa_mm | -0.0226 | 18/30 | 0.4636 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: top1 | 0.0111 | 15/30 | 0.5231 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: top3 | -0.0025 | 9/30 | 0.9462 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: hard_rel_mm | -0.2315 | 17/30 | 0.8967 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: hard_pa_mm | -0.9626 | 16/30 | 0.6432 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: soft_rel_mm | -0.0455 | 19/30 | 0.1352 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: soft_pa_mm | -0.0392 | 20/30 | 0.1733 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: top1 | -0.0012 | 14/30 | 1.0000 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: top3 | 0.0086 | 17/30 | 0.6906 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: hard_rel_mm | -0.9908 | 19/30 | 0.5569 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: hard_pa_mm | -2.0957 | 21/30 | 0.2059 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: soft_rel_mm | 0.0072 | 15/30 | 0.8020 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: soft_pa_mm | 0.0042 | 13/30 | 0.8747 | 1.0000 |

### loro

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: top1 | -0.0815 | 2/30 | 0.0001 | 0.0024 |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: top3 | -0.0914 | 3/30 | 0.0001 | 0.0024 |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: hard_rel_mm | 5.0609 | 9/30 | 0.0031 | 0.0620 |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: hard_pa_mm | 7.3171 | 5/30 | 0.0002 | 0.0044 |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: soft_rel_mm | 0.0450 | 10/30 | 0.0509 | 0.8143 |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: soft_pa_mm | 0.0773 | 5/30 | 0.0002 | 0.0044 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: top1 | -0.0198 | 10/30 | 0.2191 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: top3 | 0.0049 | 14/30 | 0.8550 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: hard_rel_mm | -2.0214 | 20/30 | 0.1710 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: hard_pa_mm | -0.9892 | 18/30 | 0.5054 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: soft_rel_mm | -0.0509 | 18/30 | 0.0724 | 0.9047 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: soft_pa_mm | -0.0418 | 19/30 | 0.0706 | 0.9047 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: top1 | 0.0049 | 13/30 | 0.8109 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: top3 | 0.0481 | 18/30 | 0.0592 | 0.8459 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: hard_rel_mm | -3.0854 | 19/30 | 0.0564 | 0.8459 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: hard_pa_mm | -2.1812 | 17/30 | 0.2324 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: soft_rel_mm | -0.0468 | 18/30 | 0.0696 | 0.9047 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: soft_pa_mm | -0.0433 | 18/30 | 0.0475 | 0.8074 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: top1 | 0.0000 | 12/30 | 1.0000 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: top3 | -0.0062 | 13/30 | 0.7529 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: hard_rel_mm | -0.4785 | 17/30 | 0.7367 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: hard_pa_mm | -0.8142 | 17/30 | 0.5566 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: soft_rel_mm | 0.0862 | 9/30 | 0.0045 | 0.0855 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: soft_pa_mm | 0.0753 | 11/30 | 0.0058 | 0.1044 |

### controls

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| within/P2_ConjProd_Mean/clean − within/P2_ConjProd_Mean/doppler_flip: top1 | -0.0148 | 9/30 | 0.2704 | 1.0000 |
| loro/P2_ConjProd_Mean/clean − loro/P2_ConjProd_Mean/doppler_flip: top1 | -0.0037 | 12/30 | 0.8579 | 1.0000 |
| within/P2_ConjProd_Mean/clean − within/P2_ConjProd_Mean/time_reverse: top1 | -0.0111 | 8/30 | 0.4328 | 1.0000 |
| loro/P2_ConjProd_Mean/clean − loro/P2_ConjProd_Mean/time_reverse: top1 | 0.0049 | 12/30 | 0.7641 | 1.0000 |
| P2_ConjProd_Mean − P2_ConjProd_Mean: dai_max_abs_r_clean | -0.0080 | 13/30 | 0.0856 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P3_CSIRatio_PerSub/doppler_flip: top1 | 0.0148 | 13/30 | 0.2009 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P3_CSIRatio_PerSub/doppler_flip: top1 | -0.0148 | 10/30 | 0.3269 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P3_CSIRatio_PerSub/time_reverse: top1 | 0.0160 | 14/30 | 0.2424 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P3_CSIRatio_PerSub/time_reverse: top1 | -0.0086 | 12/30 | 0.6131 | 1.0000 |
| P3_CSIRatio_PerSub − P3_CSIRatio_PerSub: dai_max_abs_r_clean | -0.0067 | 14/30 | 0.1933 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P4_CSIRatio_ComplexSVD/doppler_flip: top1 | 0.0074 | 11/30 | 0.6798 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P4_CSIRatio_ComplexSVD/doppler_flip: top1 | -0.0185 | 11/30 | 0.3202 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P4_CSIRatio_ComplexSVD/time_reverse: top1 | 0.0037 | 9/30 | 0.8629 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P4_CSIRatio_ComplexSVD/time_reverse: top1 | -0.0222 | 11/30 | 0.1866 | 1.0000 |
| P4_CSIRatio_ComplexSVD − P4_CSIRatio_ComplexSVD: dai_max_abs_r_clean | -0.0079 | 11/30 | 0.1204 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_Top20Sub/doppler_flip: top1 | 0.0136 | 16/30 | 0.3587 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_Top20Sub/doppler_flip: top1 | 0.0012 | 9/30 | 1.0000 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_Top20Sub/time_reverse: top1 | 0.0198 | 16/30 | 0.1727 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_Top20Sub/time_reverse: top1 | 0.0111 | 12/30 | 0.4204 | 1.0000 |
| P3_Top20Sub − P3_Top20Sub: dai_max_abs_r_clean | -0.0077 | 12/30 | 0.1632 | 1.0000 |

## 7. 建议与局限

- 公共增益方差比 11.4%；P3 相对 P2 的动态频带 SNR 差为 -0.76 dB。不同清洗同时改变多项物理因素，不能把差异全部归于子载波平均。
- GT 速率有 67.1% 的去均值谱能量高于约 0.89 Hz；50 帧相关变化见同跨度表。这并不直接等于模型误差损失。
- 同房最高 Top-1 为 `P4_CSIRatio_ComplexSVD`，LORO 为 `P4_CSIRatio_ComplexSVD`；只按这些正式/冒烟比较的范围解读。
- 后续优先做 10 Hz 的 P1 增益分离包络及 P3 天线对 × 子载波（或分频带）× 有符号频率功率；用轻量共享时序编码器和训练折内通道门控。保留未滤噪声对照，不以 P4 带通后 SNR 单独选型。方向回归需固定坐标映射和跨人验证，不能以最大绝对相关代替。
