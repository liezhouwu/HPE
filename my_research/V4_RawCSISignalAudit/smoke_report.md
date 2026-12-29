# V4 原始 CSI 物理信号体检

E01–E03，直接读取原始 MAT 与 GT。
**smoke**：6 人、162 段；CPU 8 工作线程；耗时 71.14 s。
单段工作线程 I/O / 计算均值 0.708 / 2.673 s；并行壁钟提取 0.429 s/段。

全量外推 **355.6 s**；本次仅冒烟，统计为 N=6 描述性输出；同房为 K=1 验证运行，固定 Ridge α=10，不是正式 K=9。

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
| invalid_packet_fraction | 0.0068 | 0.0066 | 0.0033 | 0.0056 |
| nan_inf_packet_fraction | 0.0068 | 0.0066 | 0.0033 | 0.0056 |
| zero_packet_fraction | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| missing_packet_fraction | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| duplicate_fraction | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| agc_gt_0.05 | 0.2344 | 0.2427 | 0.2674 | 0.2482 |
| agc_gt_0.10 | 0.0617 | 0.0538 | 0.0713 | 0.0622 |
| agc_gt_0.20 | 0.0030 | 0.0028 | 0.0066 | 0.0041 |
| gain_variance_ratio | 0.0989 | 0.0679 | 0.1299 | 0.0989 |
| r_raw | 0.2851 | 0.1453 | 0.2673 | 0.2326 |
| r_conj | 0.9744 | 0.9659 | 0.9715 | 0.9706 |
| sfo_slope_sd_rad_per_bin | 0.0270 | 0.0340 | 0.0205 | 0.0272 |

## 3. 清洗管线与子载波集中度

SNR 是频带功率密度比，不是外部噪声真值。P4 在 0.3–15 Hz 带通之后测得的高 SNR 受滤波压噪影响；横向比较应使用同一复投影矩阵应用于带通前 P3 的宽带校验。Top20 指 23/114，按 SNR 排序，能量份额用低频功率。

| 组 | 处理 | snr_db | broadband_projection_snr_db | mean_abs_dai | sd_dai | gini_snr | top20_energy_share | top20_r_delta |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E01 | P0_RawAmp | 8.6665 | — | — | — | — | — | — |
| E01 | P1_DeAGC_Amp | 5.3859 | — | — | — | 0.3162 | 0.1642 | -0.0330 |
| E01 | P2_ConjProd_Mean | 15.3458 | — | 0.1464 | 0.1777 | — | — | — |
| E01 | P3_CSIRatio_PerSub | 14.3861 | — | 0.0860 | 0.1054 | 0.1775 | 0.2646 | -0.0086 |
| E01 | P4_CSIRatio_ComplexSVD | 49.3366 | 16.2868 | 0.1034 | 0.1269 | — | — | — |
| E01 | P3_Top20Sub | 16.1159 | — | 0.1263 | 0.1509 | — | — | — |
| E02 | P0_RawAmp | 9.1124 | — | — | — | — | — | — |
| E02 | P1_DeAGC_Amp | 5.3267 | — | — | — | 0.3289 | 0.1466 | 0.0053 |
| E02 | P2_ConjProd_Mean | 15.2656 | — | 0.1595 | 0.1951 | — | — | — |
| E02 | P3_CSIRatio_PerSub | 13.9234 | — | 0.0947 | 0.1169 | 0.1691 | 0.2967 | -0.0049 |
| E02 | P4_CSIRatio_ComplexSVD | 48.6191 | 15.4940 | 0.1207 | 0.1488 | — | — | — |
| E02 | P3_Top20Sub | 15.3880 | — | 0.1380 | 0.1688 | — | — | — |
| E03 | P0_RawAmp | 7.5731 | — | — | — | — | — | — |
| E03 | P1_DeAGC_Amp | 5.5993 | — | — | — | 0.2792 | 0.2074 | -0.0103 |
| E03 | P2_ConjProd_Mean | 14.7664 | — | 0.1784 | 0.2160 | — | — | — |
| E03 | P3_CSIRatio_PerSub | 13.7363 | — | 0.1210 | 0.1481 | 0.1600 | 0.2839 | 0.0169 |
| E03 | P4_CSIRatio_ComplexSVD | 47.8279 | 14.5763 | 0.1399 | 0.1704 | — | — | — |
| E03 | P3_Top20Sub | 15.2332 | — | 0.1616 | 0.1959 | — | — | — |
| Overall | P0_RawAmp | 8.4507 | — | — | — | — | — | — |
| Overall | P1_DeAGC_Amp | 5.4373 | — | — | — | 0.3081 | 0.1727 | -0.0127 |
| Overall | P2_ConjProd_Mean | 15.1259 | — | 0.1614 | 0.1963 | — | — | — |
| Overall | P3_CSIRatio_PerSub | 14.0153 | — | 0.1006 | 0.1234 | 0.1689 | 0.2817 | 0.0011 |
| Overall | P4_CSIRatio_ComplexSVD | 48.5945 | 15.4523 | 0.1213 | 0.1487 | — | — | — |
| Overall | P3_Top20Sub | 15.5790 | — | 0.1419 | 0.1719 | — | — | — |

## 4. 真值、时延与欠采样

lag > 0 表示 CSI 在 t 对应真值 t+lag。峰值取组内受试者等权曲线的最大有符号 r，不是逐录像挑峰。STFT 用有效窗；50 帧同时间跨度比较不重新差分。

| 组 | GT >0.89 Hz 动态能量比例 | AGC |dg| 与相对肢体速率 r | 骨盆速率 mm/s | 肢体速率 mm/s |
| --- | --- | --- | --- | --- |
| E01 | 0.7495 | 0.0086 | 164.3946 | 303.2092 |
| E02 | 0.5945 | 0.0192 | 140.5006 | 273.3850 |
| E03 | 0.6126 | 0.0064 | 144.2738 | 263.4438 |
| Overall | 0.6522 | 0.0114 | 149.7230 | 280.0127 |

| 组 | 处理 | r@0 | r@+4 | 峰值 lag | 峰值 r | 匹配区间 10Hz r | 50 帧 r | 50−10Hz |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E01 | P0_RawAmp | 0.0001 | -0.0232 | -3 | 0.0913 | -0.0017 | 0.0066 | 0.0083 |
| E01 | P1_DeAGC_Amp | 0.0096 | 0.0014 | -3 | 0.0389 | 0.0116 | 0.0333 | 0.0217 |
| E01 | P2_ConjProd_Mean | -0.0282 | 0.0069 | -4 | 0.1020 | -0.0290 | -0.0085 | 0.0205 |
| E01 | P3_CSIRatio_PerSub | -0.0197 | -0.0192 | -3 | 0.1073 | -0.0210 | -0.0052 | 0.0157 |
| E01 | P4_CSIRatio_ComplexSVD | -0.0234 | -0.0187 | -3 | 0.1131 | -0.0243 | -0.0028 | 0.0215 |
| E01 | P3_Top20Sub | -0.0284 | -0.0070 | -4 | 0.1001 | -0.0299 | -0.0127 | 0.0172 |
| E02 | P0_RawAmp | 0.0178 | -0.0441 | -3 | 0.0988 | 0.0167 | -0.0145 | -0.0312 |
| E02 | P1_DeAGC_Amp | 0.0029 | -0.0057 | 8 | 0.0339 | -0.0004 | 0.0017 | 0.0022 |
| E02 | P2_ConjProd_Mean | 0.0462 | -0.0651 | -3 | 0.1537 | 0.0461 | 0.0306 | -0.0155 |
| E02 | P3_CSIRatio_PerSub | 0.0384 | -0.0775 | -3 | 0.1709 | 0.0382 | 0.0184 | -0.0198 |
| E02 | P4_CSIRatio_ComplexSVD | 0.0437 | -0.0867 | -3 | 0.1957 | 0.0433 | 0.0225 | -0.0208 |
| E02 | P3_Top20Sub | 0.0335 | -0.0720 | -3 | 0.1658 | 0.0341 | 0.0147 | -0.0194 |
| E03 | P0_RawAmp | 0.0017 | -0.0600 | -3 | 0.0833 | 0.0012 | -0.0060 | -0.0072 |
| E03 | P1_DeAGC_Amp | -0.0019 | -0.0276 | -3 | 0.0196 | -0.0038 | -0.0247 | -0.0209 |
| E03 | P2_ConjProd_Mean | -0.0004 | -0.0528 | -3 | 0.1009 | 0.0001 | 0.0187 | 0.0185 |
| E03 | P3_CSIRatio_PerSub | 0.0064 | -0.0855 | -3 | 0.1588 | 0.0051 | 0.0019 | -0.0032 |
| E03 | P4_CSIRatio_ComplexSVD | 0.0146 | -0.0932 | -3 | 0.1791 | 0.0131 | 0.0080 | -0.0051 |
| E03 | P3_Top20Sub | 0.0233 | -0.0869 | -3 | 0.1668 | 0.0222 | 0.0174 | -0.0048 |
| Overall | P0_RawAmp | 0.0065 | -0.0424 | -3 | 0.0912 | 0.0054 | -0.0046 | -0.0100 |
| Overall | P1_DeAGC_Amp | 0.0035 | -0.0107 | -3 | 0.0222 | 0.0025 | 0.0034 | 0.0010 |
| Overall | P2_ConjProd_Mean | 0.0059 | -0.0370 | -3 | 0.1184 | 0.0057 | 0.0136 | 0.0078 |
| Overall | P3_CSIRatio_PerSub | 0.0084 | -0.0607 | -3 | 0.1456 | 0.0074 | 0.0050 | -0.0024 |
| Overall | P4_CSIRatio_ComplexSVD | 0.0116 | -0.0662 | -3 | 0.1626 | 0.0107 | 0.0092 | -0.0015 |
| Overall | P3_Top20Sub | 0.0095 | -0.0553 | -3 | 0.1438 | 0.0088 | 0.0064 | -0.0023 |

`summary.json` 保存每组完整的 17 个 lag 点及所有骨盆/末端关节轴相关。极性反转使有符号 r 反号，但必然保留最大 |r|；绝对相关不变不能作为防作弊成功。时间反转同时翻转频号并反转帧序。

| 组 | 处理 | 对照 | DAI max |r| | 质心 max |r| | DAI→X signed r | DAI→Z signed r |
| --- | --- | --- | --- | --- | --- | --- |
| E01 | P2_ConjProd_Mean | clean | 0.2117 | 0.2041 | 0.0156 | -0.0496 |
| E01 | P2_ConjProd_Mean | doppler_flip | 0.2117 | 0.2041 | -0.0156 | 0.0496 |
| E01 | P2_ConjProd_Mean | time_reverse | 0.2125 | 0.1869 | -0.0261 | -0.0040 |
| E01 | P3_CSIRatio_PerSub | clean | 0.2032 | 0.1854 | 0.0044 | -0.0044 |
| E01 | P3_CSIRatio_PerSub | doppler_flip | 0.2032 | 0.1854 | -0.0044 | 0.0044 |
| E01 | P3_CSIRatio_PerSub | time_reverse | 0.1993 | 0.1860 | 0.0153 | 0.0161 |
| E01 | P4_CSIRatio_ComplexSVD | clean | 0.2000 | 0.1880 | 0.0032 | -0.0020 |
| E01 | P4_CSIRatio_ComplexSVD | doppler_flip | 0.2000 | 0.1880 | -0.0032 | 0.0020 |
| E01 | P4_CSIRatio_ComplexSVD | time_reverse | 0.1984 | 0.1835 | 0.0126 | 0.0141 |
| E01 | P3_Top20Sub | clean | 0.2284 | 0.2124 | 0.0398 | -0.0111 |
| E01 | P3_Top20Sub | doppler_flip | 0.2284 | 0.2124 | -0.0398 | 0.0111 |
| E01 | P3_Top20Sub | time_reverse | 0.2249 | 0.2292 | -0.0287 | 0.0336 |
| E02 | P2_ConjProd_Mean | clean | 0.2197 | 0.2036 | 0.0889 | -0.0047 |
| E02 | P2_ConjProd_Mean | doppler_flip | 0.2197 | 0.2036 | -0.0889 | 0.0047 |
| E02 | P2_ConjProd_Mean | time_reverse | 0.2128 | 0.2012 | 0.0171 | -0.0094 |
| E02 | P3_CSIRatio_PerSub | clean | 0.2247 | 0.2087 | 0.0793 | -0.0036 |
| E02 | P3_CSIRatio_PerSub | doppler_flip | 0.2247 | 0.2087 | -0.0793 | 0.0036 |
| E02 | P3_CSIRatio_PerSub | time_reverse | 0.2278 | 0.2006 | -0.0076 | 0.0125 |
| E02 | P4_CSIRatio_ComplexSVD | clean | 0.2228 | 0.2134 | 0.0740 | -0.0074 |
| E02 | P4_CSIRatio_ComplexSVD | doppler_flip | 0.2228 | 0.2134 | -0.0740 | 0.0074 |
| E02 | P4_CSIRatio_ComplexSVD | time_reverse | 0.2323 | 0.2111 | -0.0043 | 0.0104 |
| E02 | P3_Top20Sub | clean | 0.2219 | 0.2095 | 0.0723 | -0.0123 |
| E02 | P3_Top20Sub | doppler_flip | 0.2219 | 0.2095 | -0.0723 | 0.0123 |
| E02 | P3_Top20Sub | time_reverse | 0.2224 | 0.2050 | -0.0259 | 0.0287 |
| E03 | P2_ConjProd_Mean | clean | 0.2556 | 0.2493 | 0.0633 | -0.0292 |
| E03 | P2_ConjProd_Mean | doppler_flip | 0.2556 | 0.2493 | -0.0633 | 0.0292 |
| E03 | P2_ConjProd_Mean | time_reverse | 0.2646 | 0.2575 | 0.0241 | 0.0456 |
| E03 | P3_CSIRatio_PerSub | clean | 0.2291 | 0.2197 | 0.0158 | 0.0046 |
| E03 | P3_CSIRatio_PerSub | doppler_flip | 0.2291 | 0.2197 | -0.0158 | -0.0046 |
| E03 | P3_CSIRatio_PerSub | time_reverse | 0.2380 | 0.2346 | -0.0052 | 0.0652 |
| E03 | P4_CSIRatio_ComplexSVD | clean | 0.2237 | 0.2141 | 0.0101 | 0.0091 |
| E03 | P4_CSIRatio_ComplexSVD | doppler_flip | 0.2237 | 0.2141 | -0.0101 | -0.0091 |
| E03 | P4_CSIRatio_ComplexSVD | time_reverse | 0.2391 | 0.2386 | -0.0091 | 0.0647 |
| E03 | P3_Top20Sub | clean | 0.2325 | 0.2271 | 0.0427 | 0.0034 |
| E03 | P3_Top20Sub | doppler_flip | 0.2325 | 0.2271 | -0.0427 | -0.0034 |
| E03 | P3_Top20Sub | time_reverse | 0.2354 | 0.2435 | -0.0043 | 0.0491 |
| Overall | P2_ConjProd_Mean | clean | 0.2290 | 0.2190 | 0.0559 | -0.0278 |
| Overall | P2_ConjProd_Mean | doppler_flip | 0.2290 | 0.2190 | -0.0559 | 0.0278 |
| Overall | P2_ConjProd_Mean | time_reverse | 0.2300 | 0.2152 | 0.0050 | 0.0107 |
| Overall | P3_CSIRatio_PerSub | clean | 0.2190 | 0.2046 | 0.0332 | -0.0011 |
| Overall | P3_CSIRatio_PerSub | doppler_flip | 0.2190 | 0.2046 | -0.0332 | 0.0011 |
| Overall | P3_CSIRatio_PerSub | time_reverse | 0.2217 | 0.2071 | 0.0008 | 0.0313 |
| Overall | P4_CSIRatio_ComplexSVD | clean | 0.2155 | 0.2052 | 0.0291 | -0.0001 |
| Overall | P4_CSIRatio_ComplexSVD | doppler_flip | 0.2155 | 0.2052 | -0.0291 | 0.0001 |
| Overall | P4_CSIRatio_ComplexSVD | time_reverse | 0.2232 | 0.2111 | -0.0003 | 0.0298 |
| Overall | P3_Top20Sub | clean | 0.2276 | 0.2163 | 0.0516 | -0.0066 |
| Overall | P3_Top20Sub | doppler_flip | 0.2276 | 0.2163 | -0.0516 | 0.0066 |
| Overall | P3_Top20Sub | time_reverse | 0.2276 | 0.2259 | -0.0196 | 0.0371 |

## 5. Ridge 动作可分性与姿态原型

Top-k 为百分比，原型误差为 mm。受试者分组内验选择 α；源域每动作原型为录像时间均值的逐关节 3D 几何中位数。软路由固定温度 1。帧逆序、频轴翻转只作用于查询，不重新拟合。

| 组 | 协议 | 处理 | 对照 | Top-1 % | Top-3 % | 硬 Rel | 硬 PA | 软 Rel | 软 PA |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E01 | within | P0_RawAmp | clean | 5.5556 | 20.3704 | 158.7804 | 134.9894 | 123.4514 | 104.1172 |
| E01 | within | P1_DeAGC_Amp | clean | 1.8519 | 5.5556 | 155.6221 | 132.8470 | 123.7598 | 104.4850 |
| E01 | within | P2_ConjProd_Mean | clean | 7.4074 | 18.5185 | 151.8187 | 125.7513 | 123.2819 | 103.9579 |
| E01 | within | P3_CSIRatio_PerSub | clean | 11.1111 | 22.2222 | 144.4468 | 123.1914 | 123.5332 | 104.2232 |
| E01 | within | P4_CSIRatio_ComplexSVD | clean | 9.2593 | 20.3704 | 146.6339 | 125.6286 | 123.8468 | 104.3843 |
| E01 | within | P3_Top20Sub | clean | 16.6667 | 31.4815 | 147.4378 | 122.5485 | 123.3689 | 104.0886 |
| E01 | loro | P0_RawAmp | clean | 12.9630 | 31.4815 | 136.0160 | 123.8229 | 118.1407 | 102.8828 |
| E01 | loro | P1_DeAGC_Amp | clean | 9.2593 | 25.9259 | 143.3181 | 132.0402 | 117.7038 | 102.9080 |
| E01 | loro | P2_ConjProd_Mean | clean | 14.8148 | 29.6296 | 133.0373 | 120.3204 | 117.8926 | 102.8371 |
| E01 | loro | P3_CSIRatio_PerSub | clean | 16.6667 | 35.1852 | 135.5555 | 117.9563 | 118.0277 | 102.8090 |
| E01 | loro | P4_CSIRatio_ComplexSVD | clean | 18.5185 | 44.4444 | 127.6648 | 110.7825 | 118.0528 | 102.8243 |
| E01 | loro | P3_Top20Sub | clean | 18.5185 | 35.1852 | 135.6842 | 119.6221 | 118.0374 | 102.8776 |
| E02 | within | P0_RawAmp | clean | 11.1111 | 24.0741 | 167.1346 | 135.5077 | 131.5140 | 103.5664 |
| E02 | within | P1_DeAGC_Amp | clean | 1.8519 | 7.4074 | 156.0744 | 125.9999 | 131.3622 | 103.6472 |
| E02 | within | P2_ConjProd_Mean | clean | 7.4074 | 16.6667 | 153.0473 | 125.9061 | 131.1412 | 103.2480 |
| E02 | within | P3_CSIRatio_PerSub | clean | 7.4074 | 24.0741 | 155.7074 | 123.8480 | 131.3646 | 103.3936 |
| E02 | within | P4_CSIRatio_ComplexSVD | clean | 12.9630 | 27.7778 | 152.1656 | 119.7209 | 131.1787 | 103.1874 |
| E02 | within | P3_Top20Sub | clean | 9.2593 | 18.5185 | 151.9185 | 119.4737 | 131.3546 | 103.4582 |
| E02 | loro | P0_RawAmp | clean | 16.6667 | 31.4815 | 136.6244 | 116.2755 | 120.7488 | 102.5313 |
| E02 | loro | P1_DeAGC_Amp | clean | 7.4074 | 16.6667 | 146.7451 | 128.6342 | 120.8524 | 102.6668 |
| E02 | loro | P2_ConjProd_Mean | clean | 12.9630 | 38.8889 | 142.6046 | 126.8855 | 120.7494 | 102.5694 |
| E02 | loro | P3_CSIRatio_PerSub | clean | 11.1111 | 31.4815 | 147.5047 | 127.8842 | 120.7228 | 102.4952 |
| E02 | loro | P4_CSIRatio_ComplexSVD | clean | 12.9630 | 27.7778 | 135.1441 | 116.2612 | 120.7889 | 102.5940 |
| E02 | loro | P3_Top20Sub | clean | 14.8148 | 29.6296 | 145.3972 | 129.9799 | 120.8062 | 102.5979 |
| E03 | within | P0_RawAmp | clean | 12.9630 | 29.6296 | 135.4018 | 120.2565 | 117.2173 | 103.3725 |
| E03 | within | P1_DeAGC_Amp | clean | 7.4074 | 22.2222 | 145.4909 | 123.4272 | 117.1537 | 103.4726 |
| E03 | within | P2_ConjProd_Mean | clean | 9.2593 | 16.6667 | 139.0204 | 118.9552 | 117.1422 | 103.4333 |
| E03 | within | P3_CSIRatio_PerSub | clean | 5.5556 | 16.6667 | 159.4969 | 139.4832 | 117.4295 | 103.6162 |
| E03 | within | P4_CSIRatio_ComplexSVD | clean | 3.7037 | 12.9630 | 154.6999 | 139.1298 | 117.3895 | 103.5694 |
| E03 | within | P3_Top20Sub | clean | 9.2593 | 16.6667 | 148.8501 | 129.2505 | 117.4448 | 103.5683 |
| E03 | loro | P0_RawAmp | clean | 11.1111 | 24.0741 | 132.8436 | 118.5519 | 115.5989 | 103.7100 |
| E03 | loro | P1_DeAGC_Amp | clean | 9.2593 | 20.3704 | 141.4979 | 129.0813 | 115.6156 | 103.7077 |
| E03 | loro | P2_ConjProd_Mean | clean | 12.9630 | 33.3333 | 131.7251 | 116.4409 | 115.6067 | 103.6741 |
| E03 | loro | P3_CSIRatio_PerSub | clean | 9.2593 | 22.2222 | 130.7636 | 116.1144 | 115.3128 | 103.4893 |
| E03 | loro | P4_CSIRatio_ComplexSVD | clean | 11.1111 | 18.5185 | 139.8161 | 124.1748 | 115.3120 | 103.5238 |
| E03 | loro | P3_Top20Sub | clean | 7.4074 | 29.6296 | 133.5799 | 118.2710 | 115.5312 | 103.6339 |
| Overall | within | P0_RawAmp | clean | 9.8765 | 24.6914 | 153.7723 | 130.2512 | 124.0609 | 103.6854 |
| Overall | within | P1_DeAGC_Amp | clean | 3.7037 | 11.7284 | 152.3958 | 127.4247 | 124.0919 | 103.8683 |
| Overall | within | P2_ConjProd_Mean | clean | 8.0247 | 17.2840 | 147.9621 | 123.5375 | 123.8551 | 103.5464 |
| Overall | within | P3_CSIRatio_PerSub | clean | 8.0247 | 20.9877 | 153.2170 | 128.8409 | 124.1091 | 103.7443 |
| Overall | within | P4_CSIRatio_ComplexSVD | clean | 8.6420 | 20.3704 | 151.1665 | 128.1598 | 124.1383 | 103.7137 |
| Overall | within | P3_Top20Sub | clean | 11.7284 | 22.2222 | 149.4021 | 123.7576 | 124.0561 | 103.7051 |
| Overall | loro | P0_RawAmp | clean | 13.5802 | 29.0123 | 135.1613 | 119.5501 | 118.1628 | 103.0414 |
| Overall | loro | P1_DeAGC_Amp | clean | 8.6420 | 20.9877 | 143.8537 | 129.9186 | 118.0573 | 103.0941 |
| Overall | loro | P2_ConjProd_Mean | clean | 13.5802 | 33.9506 | 135.7890 | 121.2156 | 118.0829 | 103.0269 |
| Overall | loro | P3_CSIRatio_PerSub | clean | 12.3457 | 29.6296 | 137.9413 | 120.6516 | 118.0211 | 102.9312 |
| Overall | loro | P4_CSIRatio_ComplexSVD | clean | 14.1975 | 30.2469 | 134.2083 | 117.0728 | 118.0512 | 102.9807 |
| Overall | loro | P3_Top20Sub | clean | 13.5802 | 31.4815 | 138.2204 | 122.6243 | 118.1249 | 103.0365 |
| Overall | within | P2_ConjProd_Mean | doppler_flip | 6.7901 | 19.7531 | 146.5333 | 123.7430 | 123.8601 | 103.5531 |
| Overall | within | P2_ConjProd_Mean | time_reverse | 7.4074 | 22.2222 | 148.5725 | 125.3522 | 123.8698 | 103.5532 |
| Overall | within | P3_CSIRatio_PerSub | doppler_flip | 9.2593 | 24.6914 | 154.8332 | 131.0311 | 124.1771 | 103.8418 |
| Overall | within | P3_CSIRatio_PerSub | time_reverse | 8.0247 | 25.9259 | 154.0568 | 130.4628 | 124.1317 | 103.8121 |
| Overall | within | P4_CSIRatio_ComplexSVD | doppler_flip | 6.7901 | 28.3951 | 158.9505 | 134.7979 | 124.1366 | 103.7104 |
| Overall | within | P4_CSIRatio_ComplexSVD | time_reverse | 9.2593 | 29.0123 | 155.1893 | 129.8379 | 124.0988 | 103.6922 |
| Overall | within | P3_Top20Sub | doppler_flip | 11.7284 | 22.8395 | 155.8171 | 131.3701 | 124.2306 | 103.9075 |
| Overall | within | P3_Top20Sub | time_reverse | 11.1111 | 24.0741 | 152.0536 | 127.3228 | 124.2360 | 103.9146 |
| Overall | loro | P2_ConjProd_Mean | doppler_flip | 11.7284 | 30.8642 | 137.4771 | 120.4518 | 118.1091 | 103.0079 |
| Overall | loro | P2_ConjProd_Mean | time_reverse | 9.2593 | 27.1605 | 139.1121 | 122.7194 | 118.1287 | 103.0354 |
| Overall | loro | P3_CSIRatio_PerSub | doppler_flip | 14.8148 | 27.1605 | 134.4845 | 118.9547 | 118.1025 | 102.9887 |
| Overall | loro | P3_CSIRatio_PerSub | time_reverse | 12.3457 | 27.1605 | 134.9044 | 118.3545 | 118.1028 | 102.9904 |
| Overall | loro | P4_CSIRatio_ComplexSVD | doppler_flip | 14.1975 | 33.9506 | 136.4443 | 120.8514 | 118.0975 | 103.0122 |
| Overall | loro | P4_CSIRatio_ComplexSVD | time_reverse | 13.5802 | 32.0988 | 135.6926 | 119.7248 | 118.1061 | 103.0160 |
| Overall | loro | P3_Top20Sub | doppler_flip | 11.1111 | 24.6914 | 138.1069 | 122.3696 | 118.1605 | 103.0583 |
| Overall | loro | P3_Top20Sub | time_reverse | 9.2593 | 20.9877 | 136.9945 | 121.1508 | 118.1610 | 103.0574 |

## 6. 受试者配对检验

N=6，双侧符号翻转，seed=42、10,000 次，族内 Holm。正负方向为左减右。

### hardware

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| hardware − hardware: r_conj | 0.7380 | 6/6 | 0.0320 | 0.0320 |

### signal

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| P1_DeAGC_Amp − P0_RawAmp: snr_db | -3.0134 | 0/6 | 0.0320 | 0.1280 |
| P3_CSIRatio_PerSub − P2_ConjProd_Mean: snr_db | -1.1106 | 0/6 | 0.0320 | 0.1280 |
| P4_CSIRatio_ComplexSVD − P2_ConjProd_Mean: broadband_projection_snr_db | 0.3264 | 4/6 | 0.4002 | 0.4002 |
| P3_Top20Sub − P3_CSIRatio_PerSub: snr_db | 1.5637 | 6/6 | 0.0320 | 0.1280 |

### kinematics

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| P1_DeAGC_Amp − P0_RawAmp: r_10hz | -0.0030 | 2/6 | 0.7556 | 1.0000 |
| P3_CSIRatio_PerSub − P2_ConjProd_Mean: r_10hz | 0.0025 | 3/6 | 0.7207 | 1.0000 |
| P4_CSIRatio_ComplexSVD − P2_ConjProd_Mean: r_10hz | 0.0057 | 4/6 | 0.4725 | 1.0000 |
| P3_Top20Sub − P3_CSIRatio_PerSub: r_10hz | 0.0011 | 3/6 | 0.9054 | 1.0000 |
| P0_RawAmp − P0_RawAmp: r_10hz_matched | 0.0100 | 4/6 | 0.3430 | 1.0000 |
| P1_DeAGC_Amp − P1_DeAGC_Amp: r_10hz_matched | -0.0010 | 3/6 | 0.9063 | 1.0000 |
| P2_ConjProd_Mean − P2_ConjProd_Mean: r_10hz_matched | -0.0078 | 2/6 | 0.2880 | 1.0000 |
| P3_CSIRatio_PerSub − P3_CSIRatio_PerSub: r_10hz_matched | 0.0024 | 3/6 | 0.7831 | 1.0000 |
| P4_CSIRatio_ComplexSVD − P4_CSIRatio_ComplexSVD: r_10hz_matched | 0.0015 | 3/6 | 0.9072 | 1.0000 |
| P3_Top20Sub − P3_Top20Sub: r_10hz_matched | 0.0023 | 4/6 | 0.8787 | 1.0000 |

### within

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: top1 | -0.0617 | 0/6 | 0.0320 | 0.7679 |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: top3 | -0.1296 | 0/6 | 0.0320 | 0.7679 |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: hard_rel_mm | -1.3764 | 4/6 | 0.7152 | 1.0000 |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: hard_pa_mm | -2.8265 | 2/6 | 0.6231 | 1.0000 |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: soft_rel_mm | 0.0310 | 3/6 | 0.8109 | 1.0000 |
| within/P1_DeAGC_Amp/clean − within/P0_RawAmp/clean: soft_pa_mm | 0.1829 | 1/6 | 0.1263 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: top1 | 0.0000 | 4/6 | 1.0000 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: top3 | 0.0370 | 2/6 | 0.5009 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: hard_rel_mm | 5.2549 | 2/6 | 0.4742 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: hard_pa_mm | 5.3033 | 2/6 | 0.4095 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: soft_rel_mm | 0.2540 | 1/6 | 0.1600 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P2_ConjProd_Mean/clean: soft_pa_mm | 0.1979 | 1/6 | 0.0619 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: top1 | 0.0062 | 2/6 | 1.0000 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: top3 | 0.0309 | 3/6 | 0.4920 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: hard_rel_mm | 3.2043 | 2/6 | 0.6848 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: hard_pa_mm | 4.6223 | 2/6 | 0.4431 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: soft_rel_mm | 0.2833 | 2/6 | 0.1248 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P2_ConjProd_Mean/clean: soft_pa_mm | 0.1673 | 2/6 | 0.3155 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: top1 | 0.0370 | 3/6 | 0.2477 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: top3 | 0.0123 | 3/6 | 0.8740 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: hard_rel_mm | -3.8149 | 3/6 | 0.2571 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: hard_pa_mm | -5.0833 | 5/6 | 0.0641 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: soft_rel_mm | -0.0530 | 4/6 | 0.4968 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_CSIRatio_PerSub/clean: soft_pa_mm | -0.0393 | 5/6 | 0.4101 | 1.0000 |

### loro

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: top1 | -0.0494 | 1/6 | 0.1825 | 1.0000 |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: top3 | -0.0802 | 0/6 | 0.0320 | 0.7679 |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: hard_rel_mm | 8.6924 | 0/6 | 0.0320 | 0.7679 |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: hard_pa_mm | 10.3685 | 0/6 | 0.0320 | 0.7679 |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: soft_rel_mm | -0.1055 | 2/6 | 0.8759 | 1.0000 |
| loro/P1_DeAGC_Amp/clean − loro/P0_RawAmp/clean: soft_pa_mm | 0.0528 | 2/6 | 0.5286 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: top1 | -0.0123 | 2/6 | 0.8171 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: top3 | -0.0432 | 3/6 | 0.4502 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: hard_rel_mm | 2.1523 | 2/6 | 0.4963 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: hard_pa_mm | -0.5640 | 3/6 | 0.9099 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: soft_rel_mm | -0.0618 | 4/6 | 0.5609 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P2_ConjProd_Mean/clean: soft_pa_mm | -0.0957 | 3/6 | 0.2453 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: top1 | 0.0062 | 2/6 | 1.0000 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: top3 | -0.0370 | 2/6 | 0.5905 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: hard_rel_mm | -1.5807 | 4/6 | 0.6244 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: hard_pa_mm | -4.1428 | 4/6 | 0.3740 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: soft_rel_mm | -0.0317 | 2/6 | 0.8464 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P2_ConjProd_Mean/clean: soft_pa_mm | -0.0462 | 2/6 | 0.6194 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: top1 | 0.0123 | 3/6 | 0.8158 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: top3 | 0.0185 | 4/6 | 0.7865 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: hard_rel_mm | 0.2792 | 2/6 | 0.9053 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: hard_pa_mm | 1.9727 | 2/6 | 0.5923 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: soft_rel_mm | 0.1038 | 1/6 | 0.0641 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_CSIRatio_PerSub/clean: soft_pa_mm | 0.1053 | 0/6 | 0.0320 | 0.7679 |

### controls

| 比较 | Δ | 胜场 | p | Holm p |
| --- | --- | --- | --- | --- |
| within/P2_ConjProd_Mean/clean − within/P2_ConjProd_Mean/doppler_flip: top1 | 0.0123 | 3/6 | 0.6206 | 1.0000 |
| loro/P2_ConjProd_Mean/clean − loro/P2_ConjProd_Mean/doppler_flip: top1 | 0.0185 | 3/6 | 0.6290 | 1.0000 |
| within/P2_ConjProd_Mean/clean − within/P2_ConjProd_Mean/time_reverse: top1 | 0.0062 | 2/6 | 1.0000 | 1.0000 |
| loro/P2_ConjProd_Mean/clean − loro/P2_ConjProd_Mean/time_reverse: top1 | 0.0432 | 5/6 | 0.1908 | 1.0000 |
| P2_ConjProd_Mean − P2_ConjProd_Mean: dai_max_abs_r_clean | -0.0010 | 3/6 | 0.9063 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P3_CSIRatio_PerSub/doppler_flip: top1 | -0.0123 | 3/6 | 0.7817 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P3_CSIRatio_PerSub/doppler_flip: top1 | -0.0247 | 1/6 | 0.3723 | 1.0000 |
| within/P3_CSIRatio_PerSub/clean − within/P3_CSIRatio_PerSub/time_reverse: top1 | 0.0000 | 3/6 | 1.0000 | 1.0000 |
| loro/P3_CSIRatio_PerSub/clean − loro/P3_CSIRatio_PerSub/time_reverse: top1 | 0.0000 | 2/6 | 1.0000 | 1.0000 |
| P3_CSIRatio_PerSub − P3_CSIRatio_PerSub: dai_max_abs_r_clean | -0.0027 | 3/6 | 0.7178 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P4_CSIRatio_ComplexSVD/doppler_flip: top1 | 0.0185 | 2/6 | 0.6187 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P4_CSIRatio_ComplexSVD/doppler_flip: top1 | 0.0000 | 1/6 | 1.0000 | 1.0000 |
| within/P4_CSIRatio_ComplexSVD/clean − within/P4_CSIRatio_ComplexSVD/time_reverse: top1 | -0.0062 | 2/6 | 1.0000 | 1.0000 |
| loro/P4_CSIRatio_ComplexSVD/clean − loro/P4_CSIRatio_ComplexSVD/time_reverse: top1 | 0.0062 | 2/6 | 1.0000 | 1.0000 |
| P4_CSIRatio_ComplexSVD − P4_CSIRatio_ComplexSVD: dai_max_abs_r_clean | -0.0077 | 1/6 | 0.4080 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_Top20Sub/doppler_flip: top1 | 0.0000 | 2/6 | 1.0000 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_Top20Sub/doppler_flip: top1 | 0.0247 | 3/6 | 0.6256 | 1.0000 |
| within/P3_Top20Sub/clean − within/P3_Top20Sub/time_reverse: top1 | 0.0062 | 3/6 | 1.0000 | 1.0000 |
| loro/P3_Top20Sub/clean − loro/P3_Top20Sub/time_reverse: top1 | 0.0432 | 3/6 | 0.5008 | 1.0000 |
| P3_Top20Sub − P3_Top20Sub: dai_max_abs_r_clean | 0.0000 | 3/6 | 1.0000 | 1.0000 |

## 7. 建议与局限

- 公共增益方差比 9.9%；P3 相对 P2 的动态频带 SNR 差为 -1.11 dB。不同清洗同时改变多项物理因素，不能把差异全部归于子载波平均。
- GT 速率有 65.2% 的去均值谱能量高于约 0.89 Hz；50 帧相关变化见同跨度表。这并不直接等于模型误差损失。
- 同房最高 Top-1 为 `P3_Top20Sub`，LORO 为 `P4_CSIRatio_ComplexSVD`；只按这些正式/冒烟比较的范围解读。
- 后续优先做 10 Hz 的 P1 增益分离包络及 P3 天线对 × 子载波（或分频带）× 有符号频率功率；用轻量共享时序编码器和训练折内通道门控。保留未滤噪声对照，不以 P4 带通后 SNR 单独选型。方向回归需固定坐标映射和跨人验证，不能以最大绝对相关代替。

**本报告是冒烟材料，不能给出全量物理结论或 N=30 显著性判断。**
