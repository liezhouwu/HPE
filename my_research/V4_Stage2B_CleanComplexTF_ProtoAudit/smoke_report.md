# V4 Stage 2B 清洗复数时频原型审计

**smoke**：6 人 / 162 段，cuda，2 epoch / fit，总耗时 42.22s。模型参数 110,580。

**仅冒烟，不作 Go/No-Go 判定。** 每房 2 人：同房为单支持人且无内层验证；Tier2 inductive 空池时回退到锚点原型；三种 Root 预算臂在冒烟同为 1 人。8 人池隔离和 27 段分配另由单测覆盖。

剩余全量估计 1036.7s，按训练步数、提取剩余段数与非训练阶段实测外推。

## 入口历史回放

| 资产 | 观测（mm） | 锚定参考（mm） | 最大偏差（mm） |
| --- | --- | --- | --- |
| ours_v2 | 223.8479 / 180.9333 / 112.1109 / 97.9434 | 223.8480 / 180.9330 / 112.1110 / 97.9430 | 0.0004 |
| A3_K9_Root | 154.5337 | 154.5340 | 0.0003 |
| Baseline_3D_EB | 225.1657 / 182.9084 / 112.1109 / 97.9434 | 225.1660 / 182.9080 / 112.1110 / 97.9430 | 0.0004 |
| GPR_Gated_F3_1Subj | 179.7794 | 179.7790 | 0.0004 |

训练只用当前折估计标准化与姿态原型；Rel 始终为 27 个骨盆归零原型的凸组合。新训练采用固定几何 loss 温度 1；预测温度与融合权重使用内层验证锁定。

Tier2 的软传播使用后验加权类均值（防池规模改变锚点权重），可选边缘均衡；Inductive 仅指排除当前查询人，不等同于完全无目标房无标签数据。

3×9 采用循环块 10 组，受试者各作 3 次支持、7 次查询；不同组查询集合必然重叠，组内严格不交。历史 243 段参照为 Probe F 的 Nyström GPR。

## Module 1 零样本

| 臂 | 房间 | Abs | Root | Rel | PA | Root RMSE XYZ | Top1 % | Top3 % | 熵(nat) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Z0_ours_v2 | Overall | 229.4426 | 191.2173 | 110.9288 | 97.8381 | 150.6661 / 78.8646 / 133.6290 | 30.2469 | 61.7284 | 2.0328 |
| Z0_ours_v2 | E01 | 231.7348 | 191.1455 | 110.4860 | 97.3854 | 131.2715 / 64.3732 / 151.7691 | 31.4815 | 68.5185 | 1.9947 |
| Z0_ours_v2 | E02 | 234.1181 | 199.9432 | 110.5357 | 94.8022 | 171.7941 / 76.0916 / 122.2173 | 29.6296 | 59.2593 | 1.9770 |
| Z0_ours_v2 | E03 | 222.4747 | 182.5632 | 111.7648 | 101.3265 | 146.1348 / 93.4079 / 124.8966 | 29.6296 | 57.4074 | 2.1267 |
| Z1_P4_ZeroShot | Overall | 232.6401 | 191.2173 | 117.3365 | 102.4005 | 150.6661 / 78.8646 / 133.6290 | 8.0247 | 19.1358 | 3.1507 |
| Z1_P4_ZeroShot | E01 | 234.0396 | 191.1455 | 117.0669 | 102.0932 | 131.2715 / 64.3732 / 151.7691 | 7.4074 | 18.5185 | 3.1681 |
| Z1_P4_ZeroShot | E02 | 238.0852 | 199.9432 | 120.1648 | 102.2853 | 171.7941 / 76.0916 / 122.2173 | 7.4074 | 20.3704 | 3.1180 |
| Z1_P4_ZeroShot | E03 | 225.7953 | 182.5632 | 114.7777 | 102.8229 | 146.1348 / 93.4079 / 124.8966 | 9.2593 | 18.5185 | 3.1660 |
| Z2_DualFusion_P4_V2 | Overall | 229.5527 | 191.2173 | 112.2757 | 97.8751 | 150.6661 / 78.8646 / 133.6290 | 29.0123 | 62.3457 | 2.5470 |
| Z2_DualFusion_P4_V2 | E01 | 231.7215 | 191.1455 | 111.5367 | 97.3625 | 131.2715 / 64.3732 / 151.7691 | 31.4815 | 68.5185 | 2.4820 |
| Z2_DualFusion_P4_V2 | E02 | 233.1988 | 199.9432 | 112.7920 | 94.8870 | 171.7941 / 76.0916 / 122.2173 | 29.6296 | 59.2593 | 2.3783 |
| Z2_DualFusion_P4_V2 | E03 | 223.7380 | 182.5632 | 112.4985 | 101.3757 | 146.1348 / 93.4079 / 124.8966 | 25.9259 | 59.2593 | 2.7806 |

## Module 2 Oracle 与 Tier1/2

| 臂 | 房间 | Abs | Root | Rel | PA | Root RMSE XYZ | Top1 % | Top3 % | 熵(nat) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| O1_K9_P4_Proto | Overall | 238.4838 | 191.2173 | 123.8559 | 103.4630 | 150.6661 / 78.8646 / 133.6290 | 6.7901 | 19.1358 | 3.2314 |
| O1_K9_P4_Proto | E01 | 237.4879 | 191.1455 | 122.9271 | 103.7581 | 131.2715 / 64.3732 / 151.7691 | 3.7037 | 14.8148 | 3.2302 |
| O1_K9_P4_Proto | E02 | 249.7275 | 199.9432 | 131.3275 | 103.1328 | 171.7941 / 76.0916 / 122.2173 | 9.2593 | 20.3704 | 3.2317 |
| O1_K9_P4_Proto | E03 | 228.2361 | 182.5632 | 117.3131 | 103.4980 | 146.1348 / 93.4079 / 124.8966 | 7.4074 | 22.2222 | 3.2322 |
| O2_K9_Dual_P4_V2_Proto | Overall | 235.7473 | 191.2173 | 119.4882 | 99.1692 | 150.6661 / 78.8646 / 133.6290 | 30.2469 | 64.1975 | 2.6971 |
| O2_K9_Dual_P4_V2_Proto | E01 | 235.2462 | 191.1455 | 117.9690 | 99.0972 | 131.2715 / 64.3732 / 151.7691 | 27.7778 | 66.6667 | 2.7077 |
| O2_K9_Dual_P4_V2_Proto | E02 | 246.4669 | 199.9432 | 126.0438 | 97.2722 | 171.7941 / 76.0916 / 122.2173 | 33.3333 | 59.2593 | 2.6075 |
| O2_K9_Dual_P4_V2_Proto | E03 | 225.5287 | 182.5632 | 114.4518 | 101.1381 | 146.1348 / 93.4079 / 124.8966 | 29.6296 | 66.6667 | 2.7762 |
| O3_K9_Composite_Oracle | Overall | 232.9010 | 185.4790 | 119.4882 | 99.1692 | 143.2215 / 94.0968 / 136.1131 | 30.2469 | 64.1975 | 2.6971 |
| O3_K9_Composite_Oracle | E01 | 210.4705 | 157.6256 | 117.9690 | 99.0972 | 94.6135 / 74.7618 / 143.2975 | 27.7778 | 66.6667 | 2.7077 |
| O3_K9_Composite_Oracle | E02 | 237.2148 | 180.6826 | 126.0438 | 97.2722 | 141.0535 / 86.4475 / 133.9593 | 33.3333 | 59.2593 | 2.6075 |
| O3_K9_Composite_Oracle | E03 | 251.0178 | 218.1290 | 114.4518 | 101.1381 | 180.8020 / 116.1899 / 130.7711 | 29.6296 | 66.6667 | 2.7762 |
| T1_P4_ProtoBlend/EB | Overall | 244.9159 | 202.8859 | 117.3251 | 102.1581 | 132.8357 / 86.0981 / 164.5109 | 9.2593 | 23.4568 | 2.7859 |
| T1_P4_ProtoBlend/EB | E01 | 290.2496 | 252.6502 | 118.0434 | 102.9802 | 129.6162 / 64.4834 / 223.9645 | 9.2593 | 22.2222 | 2.5255 |
| T1_P4_ProtoBlend/EB | E02 | 213.6721 | 167.2043 | 119.2970 | 101.4067 | 125.9920 / 85.1318 / 123.0948 | 9.2593 | 25.9259 | 2.9531 |
| T1_P4_ProtoBlend/EB | E03 | 230.8259 | 188.8032 | 114.6349 | 102.0875 | 142.3433 / 104.0823 / 126.0124 | 9.2593 | 22.2222 | 2.8790 |
| T1_P4_ProtoBlend/GPR | Overall | 245.3472 | 203.3626 | 117.3251 | 102.1581 | 131.1317 / 87.4909 / 166.0148 | 9.2593 | 23.4568 | 2.7859 |
| T1_P4_ProtoBlend/GPR | E01 | 292.0617 | 254.2486 | 118.0434 | 102.9802 | 125.7682 / 65.3383 / 228.0100 | 9.2593 | 22.2222 | 2.5255 |
| T1_P4_ProtoBlend/GPR | E02 | 214.8398 | 168.6113 | 119.2970 | 101.4067 | 128.4005 / 84.9626 / 123.3726 | 9.2593 | 25.9259 | 2.9531 |
| T1_P4_ProtoBlend/GPR | E03 | 229.1401 | 187.2279 | 114.6349 | 102.0875 | 138.8604 / 107.1273 / 124.3918 | 9.2593 | 22.2222 | 2.8790 |
| T2_Transductive_9Subj/P4 | Overall | 245.1047 | 203.3626 | 116.9067 | 101.7291 | 131.1317 / 87.4909 / 166.0148 | 9.8765 | 23.4568 | 2.7766 |
| T2_Transductive_9Subj/P4 | E01 | 291.6590 | 254.2486 | 117.0312 | 102.0593 | 125.7682 / 65.3383 / 228.0100 | 11.1111 | 22.2222 | 2.5791 |
| T2_Transductive_9Subj/P4 | E02 | 214.5606 | 168.6113 | 119.1214 | 101.2047 | 128.4005 / 84.9626 / 123.3726 | 7.4074 | 24.0741 | 2.9050 |
| T2_Transductive_9Subj/P4 | E03 | 229.0945 | 187.2279 | 114.5676 | 101.9233 | 138.8604 / 107.1273 / 124.3918 | 11.1111 | 24.0741 | 2.8457 |
| T2_Inductive_8Subj/P4 | Overall | 245.2631 | 203.3626 | 117.3496 | 102.1142 | 131.1317 / 87.4909 / 166.0148 | 9.2593 | 25.3086 | 2.7416 |
| T2_Inductive_8Subj/P4 | E01 | 292.0617 | 254.2486 | 118.0434 | 102.9802 | 125.7682 / 65.3383 / 228.0100 | 9.2593 | 22.2222 | 2.5255 |
| T2_Inductive_8Subj/P4 | E02 | 214.5717 | 168.6113 | 119.2576 | 101.3015 | 128.4005 / 84.9626 / 123.3726 | 7.4074 | 29.6296 | 2.8813 |
| T2_Inductive_8Subj/P4 | E03 | 229.1559 | 187.2279 | 114.7480 | 102.0609 | 138.8604 / 107.1273 / 124.3918 | 11.1111 | 24.0741 | 2.8180 |
| T1_Dual_ProtoBlend/EB | Overall | 242.4567 | 202.8859 | 112.6620 | 98.1291 | 132.8357 / 86.0981 / 164.5109 | 25.9259 | 58.6420 | 2.3899 |
| T1_Dual_ProtoBlend/EB | E01 | 288.5981 | 252.6502 | 112.8344 | 98.6252 | 129.6162 / 64.4834 / 223.9645 | 25.9259 | 61.1111 | 2.2733 |
| T1_Dual_ProtoBlend/EB | E02 | 209.5409 | 167.2043 | 112.7920 | 94.8870 | 125.9920 / 85.1318 / 123.0948 | 29.6296 | 59.2593 | 2.3783 |
| T1_Dual_ProtoBlend/EB | E03 | 229.2310 | 188.8032 | 112.3597 | 100.8750 | 142.3433 / 104.0823 / 126.0124 | 22.2222 | 55.5556 | 2.5182 |
| T1_Dual_ProtoBlend/GPR | Overall | 242.9086 | 203.3626 | 112.6620 | 98.1291 | 131.1317 / 87.4909 / 166.0148 | 25.9259 | 58.6420 | 2.3899 |
| T1_Dual_ProtoBlend/GPR | E01 | 290.4288 | 254.2486 | 112.8344 | 98.6252 | 125.7682 / 65.3383 / 228.0100 | 25.9259 | 61.1111 | 2.2733 |
| T1_Dual_ProtoBlend/GPR | E02 | 210.7202 | 168.6113 | 112.7920 | 94.8870 | 128.4005 / 84.9626 / 123.3726 | 29.6296 | 59.2593 | 2.3783 |
| T1_Dual_ProtoBlend/GPR | E03 | 227.5767 | 187.2279 | 112.3597 | 100.8750 | 138.8604 / 107.1273 / 124.3918 | 22.2222 | 55.5556 | 2.5182 |
| T2_Transductive_9Subj/Dual | Overall | 242.9561 | 203.3626 | 112.7977 | 98.2414 | 131.1317 / 87.4909 / 166.0148 | 25.9259 | 60.4938 | 2.4426 |
| T2_Transductive_9Subj/Dual | E01 | 290.2385 | 254.2486 | 112.6112 | 98.4016 | 125.7682 / 65.3383 / 228.0100 | 25.9259 | 64.8148 | 2.2798 |
| T2_Transductive_9Subj/Dual | E02 | 210.9439 | 168.6113 | 113.3587 | 95.5898 | 128.4005 / 84.9626 / 123.3726 | 27.7778 | 55.5556 | 2.5412 |
| T2_Transductive_9Subj/Dual | E03 | 227.6860 | 187.2279 | 112.4231 | 100.7328 | 138.8604 / 107.1273 / 124.3918 | 24.0741 | 61.1111 | 2.5069 |
| T2_Inductive_8Subj/Dual | Overall | 242.9644 | 203.3626 | 112.9064 | 98.3129 | 131.1317 / 87.4909 / 166.0148 | 24.6914 | 59.2593 | 2.4352 |
| T2_Inductive_8Subj/Dual | E01 | 290.4288 | 254.2486 | 112.8344 | 98.6252 | 125.7682 / 65.3383 / 228.0100 | 25.9259 | 61.1111 | 2.2733 |
| T2_Inductive_8Subj/Dual | E02 | 210.9266 | 168.6113 | 113.3759 | 95.5740 | 128.4005 / 84.9626 / 123.3726 | 29.6296 | 57.4074 | 2.5392 |
| T2_Inductive_8Subj/Dual | E03 | 227.5377 | 187.2279 | 112.5090 | 100.7394 | 138.8604 / 107.1273 / 124.3918 | 18.5185 | 59.2593 | 2.4929 |
| Baseline_3D_EB | Overall | 242.2731 | 202.8859 | 110.9288 | 97.8381 | 132.8357 / 86.0981 / 164.5109 | — | — | — |
| Baseline_3D_EB | E01 | 287.8850 | 252.6502 | 110.4860 | 97.3854 | 129.6162 / 64.4834 / 223.9645 | — | — | — |
| Baseline_3D_EB | E02 | 210.1041 | 167.2043 | 110.5357 | 94.8022 | 125.9920 / 85.1318 / 123.0948 | — | — | — |
| Baseline_3D_EB | E03 | 228.8301 | 188.8032 | 111.7648 | 101.3265 | 142.3433 / 104.0823 / 126.0124 | — | — | — |
| GPR_Gated_F3_1Subj | Overall | 242.7767 | 203.3626 | 110.9288 | 97.8381 | 131.1317 / 87.4909 / 166.0148 | — | — | — |
| GPR_Gated_F3_1Subj | E01 | 289.6591 | 254.2486 | 110.4860 | 97.3854 | 125.7682 / 65.3383 / 228.0100 | — | — | — |
| GPR_Gated_F3_1Subj | E02 | 211.3192 | 168.6113 | 110.5357 | 94.8022 | 128.4005 / 84.9626 / 123.3726 | — | — | — |
| GPR_Gated_F3_1Subj | E03 | 227.3519 | 187.2279 | 111.7648 | 101.3265 | 138.8604 / 107.1273 / 124.3918 | — | — | — |

## Module 3 等预算空间秩亏

| 臂 | 房间 | Abs | Root | Rel | PA | Root RMSE XYZ | Top1 % | Top3 % | 熵(nat) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R_Budget27_1Subj/Ridge | Overall | — | 214.0257 | — | — | 117.9508 / 97.1100 / 185.4401 | — | — | — |
| R_Budget27_1Subj/Ridge | E01 | — | 275.2480 | — | — | 108.7512 / 72.1220 / 257.8532 | — | — | — |
| R_Budget27_1Subj/Ridge | E02 | — | 184.3519 | — | — | 119.2902 / 90.9334 / 145.5701 | — | — | — |
| R_Budget27_1Subj/Ridge | E03 | — | 182.4773 | — | — | 125.2207 / 121.7399 / 124.4395 | — | — | — |
| R_Budget27_1Subj/GPR_Gated | Overall | — | 203.3626 | — | — | 131.1317 / 87.4909 / 166.0148 | — | — | — |
| R_Budget27_1Subj/GPR_Gated | E01 | — | 254.2486 | — | — | 125.7682 / 65.3383 / 228.0100 | — | — | — |
| R_Budget27_1Subj/GPR_Gated | E02 | — | 168.6113 | — | — | 128.4005 / 84.9626 / 123.3726 | — | — | — |
| R_Budget27_1Subj/GPR_Gated | E03 | — | 187.2279 | — | — | 138.8604 / 107.1273 / 124.3918 | — | — | — |
| R_Budget27_3Subj/Ridge | Overall | — | 214.0257 | — | — | 117.9508 / 97.1100 / 185.4401 | — | — | — |
| R_Budget27_3Subj/Ridge | E01 | — | 275.2480 | — | — | 108.7512 / 72.1220 / 257.8532 | — | — | — |
| R_Budget27_3Subj/Ridge | E02 | — | 184.3519 | — | — | 119.2902 / 90.9334 / 145.5701 | — | — | — |
| R_Budget27_3Subj/Ridge | E03 | — | 182.4773 | — | — | 125.2207 / 121.7399 / 124.4395 | — | — | — |
| R_Budget27_3Subj/GPR_Gated | Overall | — | 203.3626 | — | — | 131.1316 / 87.4909 / 166.0148 | — | — | — |
| R_Budget27_3Subj/GPR_Gated | E01 | — | 254.2486 | — | — | 125.7682 / 65.3383 / 228.0100 | — | — | — |
| R_Budget27_3Subj/GPR_Gated | E02 | — | 168.6113 | — | — | 128.4005 / 84.9626 / 123.3726 | — | — | — |
| R_Budget27_3Subj/GPR_Gated | E03 | — | 187.2280 | — | — | 138.8604 / 107.1273 / 124.3918 | — | — | — |
| R_Budget27_9Subj/Ridge | Overall | — | 214.0257 | — | — | 117.9508 / 97.1100 / 185.4401 | — | — | — |
| R_Budget27_9Subj/Ridge | E01 | — | 275.2480 | — | — | 108.7512 / 72.1220 / 257.8532 | — | — | — |
| R_Budget27_9Subj/Ridge | E02 | — | 184.3519 | — | — | 119.2902 / 90.9334 / 145.5701 | — | — | — |
| R_Budget27_9Subj/Ridge | E03 | — | 182.4773 | — | — | 125.2207 / 121.7399 / 124.4395 | — | — | — |
| R_Budget27_9Subj/GPR_Gated | Overall | — | 203.3626 | — | — | 131.1316 / 87.4909 / 166.0148 | — | — | — |
| R_Budget27_9Subj/GPR_Gated | E01 | — | 254.2486 | — | — | 125.7682 / 65.3383 / 228.0100 | — | — | — |
| R_Budget27_9Subj/GPR_Gated | E02 | — | 168.6113 | — | — | 128.4005 / 84.9626 / 123.3726 | — | — | — |
| R_Budget27_9Subj/GPR_Gated | E03 | — | 187.2279 | — | — | 138.8604 / 107.1273 / 124.3918 | — | — | — |
| Upper_Nystrom_GPR_F3_243 | Overall | — | 188.4073 | — | — | 146.7090 / 83.1262 / 140.4525 | — | — | — |
| Upper_Nystrom_GPR_F3_243 | E01 | — | 164.4329 | — | — | 101.4484 / 65.4616 / 153.5198 | — | — | — |
| Upper_Nystrom_GPR_F3_243 | E02 | — | 183.9374 | — | — | 147.8657 / 76.4489 / 136.2677 | — | — | — |
| Upper_Nystrom_GPR_F3_243 | E03 | — | 216.8517 | — | — | 180.0403 / 102.9574 / 130.5508 | — | — | — |
| Baseline_3D_EB | Overall | 242.2731 | 202.8859 | 110.9288 | 97.8381 | 132.8357 / 86.0981 / 164.5109 | — | — | — |
| Baseline_3D_EB | E01 | 287.8850 | 252.6502 | 110.4860 | 97.3854 | 129.6162 / 64.4834 / 223.9645 | — | — | — |
| Baseline_3D_EB | E02 | 210.1041 | 167.2043 | 110.5357 | 94.8022 | 125.9920 / 85.1318 / 123.0948 | — | — | — |
| Baseline_3D_EB | E03 | 228.8301 | 188.8032 | 111.7648 | 101.3265 | 142.3433 / 104.0823 / 126.0124 | — | — | — |

## 反作弊对照

| 臂 | 房间 | Abs | Root | Rel | PA | Root RMSE XYZ | Top1 % | Top3 % | 熵(nat) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Z1_P4_ZeroShot/time_block_shuffle | Overall | 232.6071 | 191.2173 | 117.2995 | 102.3737 | 150.6661 / 78.8646 / 133.6290 | 8.6420 | 23.4568 | 3.1512 |
| Z1_P4_ZeroShot/time_block_shuffle | E01 | 234.1526 | 191.1455 | 117.1749 | 102.1281 | 131.2715 / 64.3732 / 151.7691 | 7.4074 | 24.0741 | 3.1672 |
| Z1_P4_ZeroShot/time_block_shuffle | E02 | 237.9586 | 199.9432 | 120.0398 | 102.2187 | 171.7941 / 76.0916 / 122.2173 | 7.4074 | 24.0741 | 3.1211 |
| Z1_P4_ZeroShot/time_block_shuffle | E03 | 225.7099 | 182.5632 | 114.6837 | 102.7744 | 146.1348 / 93.4079 / 124.8966 | 11.1111 | 22.2222 | 3.1653 |
| T2_Transductive_NoBalance/P4 | Overall | 245.2214 | 203.3626 | 117.0433 | 101.8566 | 131.1317 / 87.4909 / 166.0148 | 9.2593 | 24.0741 | 2.7735 |
| T2_Transductive_NoBalance/P4 | E01 | 291.8972 | 254.2486 | 117.3186 | 102.3910 | 125.7682 / 65.3383 / 228.0100 | 9.2593 | 22.2222 | 2.5711 |
| T2_Transductive_NoBalance/P4 | E02 | 214.6092 | 168.6113 | 119.1901 | 101.2352 | 128.4005 / 84.9626 / 123.3726 | 7.4074 | 25.9259 | 2.9046 |
| T2_Transductive_NoBalance/P4 | E03 | 229.1579 | 187.2279 | 114.6211 | 101.9437 | 138.8604 / 107.1273 / 124.3918 | 11.1111 | 24.0741 | 2.8448 |
| T1_P4_ProtoBlend/EB/calib_label_shuffle | Overall | 245.2681 | 202.8859 | 118.7653 | 103.6931 | 132.8357 / 86.0981 / 164.5109 | 6.7901 | 20.3704 | 2.8122 |
| T1_P4_ProtoBlend/EB/calib_label_shuffle | E01 | 290.1320 | 252.6502 | 120.4775 | 105.4004 | 129.6162 / 64.4834 / 223.9645 | 5.5556 | 14.8148 | 2.5409 |
| T1_P4_ProtoBlend/EB/calib_label_shuffle | E02 | 213.8299 | 167.2043 | 119.9435 | 101.8393 | 125.9920 / 85.1318 / 123.0948 | 9.2593 | 25.9259 | 2.9786 |
| T1_P4_ProtoBlend/EB/calib_label_shuffle | E03 | 231.8423 | 188.8032 | 115.8750 | 103.8395 | 142.3433 / 104.0823 / 126.0124 | 5.5556 | 20.3704 | 2.9171 |
| T1_P4_ProtoBlend/GPR/calib_label_shuffle | Overall | 245.6990 | 203.3626 | 118.7653 | 103.6931 | 131.1317 / 87.4909 / 166.0148 | 6.7901 | 20.3704 | 2.8122 |
| T1_P4_ProtoBlend/GPR/calib_label_shuffle | E01 | 291.8961 | 254.2486 | 120.4775 | 105.4004 | 125.7682 / 65.3383 / 228.0100 | 5.5556 | 14.8148 | 2.5409 |
| T1_P4_ProtoBlend/GPR/calib_label_shuffle | E02 | 214.9925 | 168.6113 | 119.9435 | 101.8393 | 128.4005 / 84.9626 / 123.3726 | 9.2593 | 25.9259 | 2.9786 |
| T1_P4_ProtoBlend/GPR/calib_label_shuffle | E03 | 230.2084 | 187.2279 | 115.8750 | 103.8395 | 138.8604 / 107.1273 / 124.3918 | 5.5556 | 20.3704 | 2.9171 |
| T2_Transductive_9Subj/P4/calib_label_shuffle | Overall | 245.9086 | 203.3626 | 118.6679 | 103.6346 | 131.1317 / 87.4909 / 166.0148 | 7.4074 | 22.2222 | 2.7962 |
| T2_Transductive_9Subj/P4/calib_label_shuffle | E01 | 291.9883 | 254.2486 | 119.7318 | 104.8414 | 125.7682 / 65.3383 / 228.0100 | 7.4074 | 16.6667 | 2.5838 |
| T2_Transductive_9Subj/P4/calib_label_shuffle | E02 | 215.3473 | 168.6113 | 120.2565 | 102.0985 | 128.4005 / 84.9626 / 123.3726 | 9.2593 | 27.7778 | 2.9298 |
| T2_Transductive_9Subj/P4/calib_label_shuffle | E03 | 230.3901 | 187.2279 | 116.0153 | 103.9638 | 138.8604 / 107.1273 / 124.3918 | 5.5556 | 22.2222 | 2.8749 |
| T2_Inductive_8Subj/P4/calib_label_shuffle | Overall | 245.7404 | 203.3626 | 118.8521 | 103.8013 | 131.1317 / 87.4909 / 166.0148 | 6.7901 | 18.5185 | 2.7597 |
| T2_Inductive_8Subj/P4/calib_label_shuffle | E01 | 291.8961 | 254.2486 | 120.4775 | 105.4004 | 125.7682 / 65.3383 / 228.0100 | 5.5556 | 14.8148 | 2.5409 |
| T2_Inductive_8Subj/P4/calib_label_shuffle | E02 | 215.0071 | 168.6113 | 120.1279 | 101.8842 | 128.4005 / 84.9626 / 123.3726 | 9.2593 | 22.2222 | 2.8955 |
| T2_Inductive_8Subj/P4/calib_label_shuffle | E03 | 230.3180 | 187.2279 | 115.9508 | 104.1193 | 138.8604 / 107.1273 / 124.3918 | 5.5556 | 18.5185 | 2.8426 |
| T2_Transductive_NoBalance/Dual | Overall | 242.9564 | 203.3626 | 112.8012 | 98.2545 | 131.1317 / 87.4909 / 166.0148 | 25.9259 | 59.8765 | 2.4422 |
| T2_Transductive_NoBalance/Dual | E01 | 290.2567 | 254.2486 | 112.6241 | 98.4179 | 125.7682 / 65.3383 / 228.0100 | 25.9259 | 62.9630 | 2.2777 |
| T2_Transductive_NoBalance/Dual | E02 | 210.9564 | 168.6113 | 113.3640 | 95.5956 | 128.4005 / 84.9626 / 123.3726 | 27.7778 | 55.5556 | 2.5412 |
| T2_Transductive_NoBalance/Dual | E03 | 227.6561 | 187.2279 | 112.4156 | 100.7501 | 138.8604 / 107.1273 / 124.3918 | 24.0741 | 61.1111 | 2.5076 |
| T1_Dual_ProtoBlend/EB/calib_label_shuffle | Overall | 242.6790 | 202.8859 | 113.2928 | 98.9799 | 132.8357 / 86.0981 / 164.5109 | 29.0123 | 58.0247 | 2.3623 |
| T1_Dual_ProtoBlend/EB/calib_label_shuffle | E01 | 288.2102 | 252.6502 | 113.5387 | 99.7562 | 129.6162 / 64.4834 / 223.9645 | 35.1852 | 51.8519 | 2.1989 |
| T1_Dual_ProtoBlend/EB/calib_label_shuffle | E02 | 209.5409 | 167.2043 | 112.7920 | 94.8870 | 125.9920 / 85.1318 / 123.0948 | 29.6296 | 59.2593 | 2.3783 |
| T1_Dual_ProtoBlend/EB/calib_label_shuffle | E03 | 230.2857 | 188.8032 | 113.5477 | 102.2966 | 142.3433 / 104.0823 / 126.0124 | 22.2222 | 62.9630 | 2.5098 |
| T1_Dual_ProtoBlend/GPR/calib_label_shuffle | Overall | 243.1619 | 203.3626 | 113.2928 | 98.9799 | 131.1317 / 87.4909 / 166.0148 | 29.0123 | 58.0247 | 2.3623 |
| T1_Dual_ProtoBlend/GPR/calib_label_shuffle | E01 | 290.0673 | 254.2486 | 113.5387 | 99.7562 | 125.7682 / 65.3383 / 228.0100 | 35.1852 | 51.8519 | 2.1989 |
| T1_Dual_ProtoBlend/GPR/calib_label_shuffle | E02 | 210.7202 | 168.6113 | 112.7920 | 94.8870 | 128.4005 / 84.9626 / 123.3726 | 29.6296 | 59.2593 | 2.3783 |
| T1_Dual_ProtoBlend/GPR/calib_label_shuffle | E03 | 228.6983 | 187.2279 | 113.5477 | 102.2966 | 138.8604 / 107.1273 / 124.3918 | 22.2222 | 62.9630 | 2.5098 |
| T2_Transductive_9Subj/Dual/calib_label_shuffle | Overall | 243.2184 | 203.3626 | 113.4174 | 99.0693 | 131.1317 / 87.4909 / 166.0148 | 29.0123 | 59.2593 | 2.4329 |
| T2_Transductive_9Subj/Dual/calib_label_shuffle | E01 | 289.8394 | 254.2486 | 113.1304 | 99.2376 | 125.7682 / 65.3383 / 228.0100 | 35.1852 | 57.4074 | 2.2380 |
| T2_Transductive_9Subj/Dual/calib_label_shuffle | E02 | 211.0641 | 168.6113 | 113.4864 | 95.7049 | 128.4005 / 84.9626 / 123.3726 | 29.6296 | 57.4074 | 2.5577 |
| T2_Transductive_9Subj/Dual/calib_label_shuffle | E03 | 228.7518 | 187.2279 | 113.6353 | 102.2654 | 138.8604 / 107.1273 / 124.3918 | 22.2222 | 62.9630 | 2.5028 |
| T2_Inductive_8Subj/Dual/calib_label_shuffle | Overall | 243.4371 | 203.3626 | 113.8160 | 99.5234 | 131.1317 / 87.4909 / 166.0148 | 27.7778 | 55.5556 | 2.4052 |
| T2_Inductive_8Subj/Dual/calib_label_shuffle | E01 | 290.0673 | 254.2486 | 113.5387 | 99.7562 | 125.7682 / 65.3383 / 228.0100 | 35.1852 | 51.8519 | 2.1989 |
| T2_Inductive_8Subj/Dual/calib_label_shuffle | E02 | 211.0380 | 168.6113 | 113.6570 | 95.8166 | 128.4005 / 84.9626 / 123.3726 | 27.7778 | 55.5556 | 2.5657 |
| T2_Inductive_8Subj/Dual/calib_label_shuffle | E03 | 229.2060 | 187.2279 | 114.2523 | 102.9973 | 138.8604 / 107.1273 / 124.3918 | 20.3704 | 59.2593 | 2.4509 |

## 锚点安全性

| 臂 | 指标 | 均值 | 中位数 | SD | 最坏 | 受试者 | vs V2 最大恶化 | 受试者 | vs EB 最大恶化 | 受试者 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1_P4_ProtoBlend/EB | abs_mpjpe_mm | 244.9159 | 230.8259 | 33.5410 | 293.1301 | S01 | 79.4195 | S01 | 8.3430 | S02 |
| T1_P4_ProtoBlend/EB | rel_mpjpe_mm | 117.3251 | 117.7794 | 4.8504 | 124.5087 | S02 | 9.7108 | S02 | 9.7108 | S02 |
| T1_P4_ProtoBlend/GPR | abs_mpjpe_mm | 245.3472 | 229.6356 | 34.2363 | 296.7151 | S01 | 83.0045 | S01 | 8.3822 | S02 |
| T1_P4_ProtoBlend/GPR | rel_mpjpe_mm | 117.3251 | 117.7794 | 4.8504 | 124.5087 | S02 | 9.7108 | S02 | 9.7108 | S02 |
| T2_Transductive_9Subj/P4 | abs_mpjpe_mm | 245.1047 | 229.7213 | 34.1905 | 296.4461 | S01 | 82.7355 | S01 | 7.8459 | S02 |
| T2_Transductive_9Subj/P4 | rel_mpjpe_mm | 116.9067 | 117.6026 | 5.0090 | 123.7953 | S02 | 8.9974 | S02 | 8.9974 | S02 |
| T2_Inductive_8Subj/P4 | abs_mpjpe_mm | 245.2631 | 229.5708 | 34.3282 | 296.7151 | S01 | 83.0045 | S01 | 8.3822 | S02 |
| T2_Inductive_8Subj/P4 | rel_mpjpe_mm | 117.3497 | 117.9286 | 4.8492 | 124.5087 | S02 | 9.7108 | S02 | 9.7108 | S02 |
| T1_Dual_ProtoBlend/EB | abs_mpjpe_mm | 242.4567 | 229.2310 | 34.6080 | 294.3797 | S01 | 80.6691 | S01 | 3.7906 | S02 |
| T1_Dual_ProtoBlend/EB | rel_mpjpe_mm | 112.6620 | 112.7920 | 4.8857 | 119.2972 | S02 | 4.4993 | S02 | 4.4993 | S02 |
| T1_Dual_ProtoBlend/GPR | abs_mpjpe_mm | 242.9086 | 227.6999 | 35.3119 | 298.0052 | S01 | 84.2947 | S01 | 3.8263 | S02 |
| T1_Dual_ProtoBlend/GPR | rel_mpjpe_mm | 112.6620 | 112.7920 | 4.8857 | 119.2972 | S02 | 4.4993 | S02 | 4.4993 | S02 |
| T2_Transductive_9Subj/Dual | abs_mpjpe_mm | 242.9561 | 227.7029 | 35.1285 | 297.8659 | S01 | 84.1553 | S01 | 3.5850 | S02 |
| T2_Transductive_9Subj/Dual | rel_mpjpe_mm | 112.7977 | 113.3587 | 4.7547 | 118.9597 | S02 | 4.1618 | S02 | 4.1618 | S02 |
| T2_Inductive_8Subj/Dual | abs_mpjpe_mm | 242.9644 | 227.5377 | 35.2100 | 298.0052 | S01 | 84.2947 | S01 | 3.8263 | S02 |
| T2_Inductive_8Subj/Dual | rel_mpjpe_mm | 112.9064 | 113.3759 | 4.7440 | 119.2972 | S02 | 4.4993 | S02 | 4.4993 | S02 |

## 配对符号翻转与 Holm

N=6，seed=42，10,000 次双侧置换，逐族校正。

### ZeroShot

| 左 | 右 | 指标 | 差值 | 胜场 | raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| Z1_P4_ZeroShot | Z0_ours_v2 | abs_mpjpe_mm | 3.1975 | 1/6 | 0.0641 | 0.3846 |
| Z1_P4_ZeroShot | Z0_ours_v2 | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| Z1_P4_ZeroShot | Z0_ours_v2 | rel_mpjpe_mm | 6.4077 | 0/6 | 0.0320 | 0.2560 |
| Z1_P4_ZeroShot | Z0_ours_v2 | pa_mpjpe_mm | 4.5624 | 0/6 | 0.0320 | 0.2560 |
| Z2_DualFusion_P4_V2 | Z0_ours_v2 | abs_mpjpe_mm | 0.1102 | 2/6 | 0.8765 | 1.0000 |
| Z2_DualFusion_P4_V2 | Z0_ours_v2 | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| Z2_DualFusion_P4_V2 | Z0_ours_v2 | rel_mpjpe_mm | 1.3469 | 2/6 | 0.1256 | 0.6279 |
| Z2_DualFusion_P4_V2 | Z0_ours_v2 | pa_mpjpe_mm | 0.0370 | 3/6 | 0.9109 | 1.0000 |

### Oracle

| 左 | 右 | 指标 | 差值 | 胜场 | raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| O1_K9_P4_Proto | Z0_ours_v2 | abs_mpjpe_mm | 9.0413 | 0/6 | 0.0320 | 0.3300 |
| O1_K9_P4_Proto | Z0_ours_v2 | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| O1_K9_P4_Proto | Z0_ours_v2 | rel_mpjpe_mm | 12.9271 | 0/6 | 0.0001 | 0.0012 |
| O1_K9_P4_Proto | Z0_ours_v2 | pa_mpjpe_mm | 5.6249 | 0/6 | 0.0320 | 0.3300 |
| O2_K9_Dual_P4_V2_Proto | Z0_ours_v2 | abs_mpjpe_mm | 6.3047 | 0/6 | 0.0320 | 0.3300 |
| O2_K9_Dual_P4_V2_Proto | Z0_ours_v2 | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| O2_K9_Dual_P4_V2_Proto | Z0_ours_v2 | rel_mpjpe_mm | 8.5594 | 1/6 | 0.0300 | 0.3300 |
| O2_K9_Dual_P4_V2_Proto | Z0_ours_v2 | pa_mpjpe_mm | 1.3311 | 1/6 | 0.0572 | 0.3432 |
| O3_K9_Composite_Oracle | Z0_ours_v2 | abs_mpjpe_mm | 3.4585 | 3/6 | 0.7501 | 1.0000 |
| O3_K9_Composite_Oracle | Z0_ours_v2 | root_err_mm | -5.7383 | 3/6 | 0.7466 | 1.0000 |
| O3_K9_Composite_Oracle | Z0_ours_v2 | rel_mpjpe_mm | 8.5594 | 1/6 | 0.0300 | 0.3300 |
| O3_K9_Composite_Oracle | Z0_ours_v2 | pa_mpjpe_mm | 1.3311 | 1/6 | 0.0572 | 0.3432 |

### FewShot

| 左 | 右 | 指标 | 差值 | 胜场 | raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| T1_P4_ProtoBlend/EB | Z0_ours_v2 | abs_mpjpe_mm | 15.4733 | 3/6 | 0.4397 | 1.0000 |
| T1_P4_ProtoBlend/EB | Z0_ours_v2 | root_err_mm | 11.6686 | 3/6 | 0.6278 | 1.0000 |
| T1_P4_ProtoBlend/EB | Z0_ours_v2 | rel_mpjpe_mm | 6.3963 | 0/6 | 0.0320 | 1.0000 |
| T1_P4_ProtoBlend/EB | Z0_ours_v2 | pa_mpjpe_mm | 4.3201 | 0/6 | 0.0320 | 1.0000 |
| T1_P4_ProtoBlend/EB | Baseline_3D_EB | abs_mpjpe_mm | 2.6428 | 2/6 | 0.1854 | 1.0000 |
| T1_P4_ProtoBlend/EB | Baseline_3D_EB | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T1_P4_ProtoBlend/EB | Baseline_3D_EB | rel_mpjpe_mm | 6.3963 | 0/6 | 0.0320 | 1.0000 |
| T1_P4_ProtoBlend/EB | Baseline_3D_EB | pa_mpjpe_mm | 4.3201 | 0/6 | 0.0320 | 1.0000 |
| T1_P4_ProtoBlend/GPR | Z0_ours_v2 | abs_mpjpe_mm | 15.9046 | 3/6 | 0.4713 | 1.0000 |
| T1_P4_ProtoBlend/GPR | Z0_ours_v2 | root_err_mm | 12.1453 | 3/6 | 0.6278 | 1.0000 |
| T1_P4_ProtoBlend/GPR | Z0_ours_v2 | rel_mpjpe_mm | 6.3963 | 0/6 | 0.0320 | 1.0000 |
| T1_P4_ProtoBlend/GPR | Z0_ours_v2 | pa_mpjpe_mm | 4.3201 | 0/6 | 0.0320 | 1.0000 |
| T1_P4_ProtoBlend/GPR | Baseline_3D_EB | abs_mpjpe_mm | 3.0741 | 2/6 | 0.0925 | 1.0000 |
| T1_P4_ProtoBlend/GPR | Baseline_3D_EB | root_err_mm | 0.4767 | 2/6 | 0.5239 | 1.0000 |
| T1_P4_ProtoBlend/GPR | Baseline_3D_EB | rel_mpjpe_mm | 6.3963 | 0/6 | 0.0320 | 1.0000 |
| T1_P4_ProtoBlend/GPR | Baseline_3D_EB | pa_mpjpe_mm | 4.3201 | 0/6 | 0.0320 | 1.0000 |
| T2_Transductive_9Subj/P4 | Z0_ours_v2 | abs_mpjpe_mm | 15.6622 | 3/6 | 0.4713 | 1.0000 |
| T2_Transductive_9Subj/P4 | Z0_ours_v2 | root_err_mm | 12.1453 | 3/6 | 0.6278 | 1.0000 |
| T2_Transductive_9Subj/P4 | Z0_ours_v2 | rel_mpjpe_mm | 5.9779 | 0/6 | 0.0001 | 0.0064 |
| T2_Transductive_9Subj/P4 | Z0_ours_v2 | pa_mpjpe_mm | 3.8910 | 0/6 | 0.0320 | 1.0000 |
| T2_Transductive_9Subj/P4 | Baseline_3D_EB | abs_mpjpe_mm | 2.8317 | 2/6 | 0.0925 | 1.0000 |
| T2_Transductive_9Subj/P4 | Baseline_3D_EB | root_err_mm | 0.4767 | 2/6 | 0.5239 | 1.0000 |
| T2_Transductive_9Subj/P4 | Baseline_3D_EB | rel_mpjpe_mm | 5.9779 | 0/6 | 0.0001 | 0.0064 |
| T2_Transductive_9Subj/P4 | Baseline_3D_EB | pa_mpjpe_mm | 3.8910 | 0/6 | 0.0001 | 0.0064 |
| T2_Inductive_8Subj/P4 | Z0_ours_v2 | abs_mpjpe_mm | 15.8205 | 3/6 | 0.4713 | 1.0000 |
| T2_Inductive_8Subj/P4 | Z0_ours_v2 | root_err_mm | 12.1453 | 3/6 | 0.6278 | 1.0000 |
| T2_Inductive_8Subj/P4 | Z0_ours_v2 | rel_mpjpe_mm | 6.4208 | 0/6 | 0.0320 | 1.0000 |
| T2_Inductive_8Subj/P4 | Z0_ours_v2 | pa_mpjpe_mm | 4.2762 | 0/6 | 0.0320 | 1.0000 |
| T2_Inductive_8Subj/P4 | Baseline_3D_EB | abs_mpjpe_mm | 2.9900 | 2/6 | 0.1244 | 1.0000 |
| T2_Inductive_8Subj/P4 | Baseline_3D_EB | root_err_mm | 0.4767 | 2/6 | 0.5239 | 1.0000 |
| T2_Inductive_8Subj/P4 | Baseline_3D_EB | rel_mpjpe_mm | 6.4208 | 0/6 | 0.0320 | 1.0000 |
| T2_Inductive_8Subj/P4 | Baseline_3D_EB | pa_mpjpe_mm | 4.2762 | 0/6 | 0.0001 | 0.0064 |
| T1_Dual_ProtoBlend/EB | Z0_ours_v2 | abs_mpjpe_mm | 13.0141 | 3/6 | 0.5348 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Z0_ours_v2 | root_err_mm | 11.6686 | 3/6 | 0.6278 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Z0_ours_v2 | rel_mpjpe_mm | 1.7332 | 1/6 | 0.0616 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Z0_ours_v2 | pa_mpjpe_mm | 0.2910 | 2/6 | 0.6524 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Baseline_3D_EB | abs_mpjpe_mm | 0.1836 | 2/6 | 0.8201 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Baseline_3D_EB | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Baseline_3D_EB | rel_mpjpe_mm | 1.7332 | 1/6 | 0.0616 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Baseline_3D_EB | pa_mpjpe_mm | 0.2910 | 2/6 | 0.6524 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Z0_ours_v2 | abs_mpjpe_mm | 13.4660 | 3/6 | 0.5029 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Z0_ours_v2 | root_err_mm | 12.1453 | 3/6 | 0.6278 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Z0_ours_v2 | rel_mpjpe_mm | 1.7332 | 1/6 | 0.0616 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Z0_ours_v2 | pa_mpjpe_mm | 0.2910 | 2/6 | 0.6524 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Baseline_3D_EB | abs_mpjpe_mm | 0.6355 | 2/6 | 0.5269 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Baseline_3D_EB | root_err_mm | 0.4767 | 2/6 | 0.5239 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Baseline_3D_EB | rel_mpjpe_mm | 1.7332 | 1/6 | 0.0616 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Baseline_3D_EB | pa_mpjpe_mm | 0.2910 | 2/6 | 0.6524 | 1.0000 |
| T2_Transductive_9Subj/Dual | Z0_ours_v2 | abs_mpjpe_mm | 13.5136 | 3/6 | 0.5348 | 1.0000 |
| T2_Transductive_9Subj/Dual | Z0_ours_v2 | root_err_mm | 12.1453 | 3/6 | 0.6278 | 1.0000 |
| T2_Transductive_9Subj/Dual | Z0_ours_v2 | rel_mpjpe_mm | 1.8689 | 1/6 | 0.0935 | 1.0000 |
| T2_Transductive_9Subj/Dual | Z0_ours_v2 | pa_mpjpe_mm | 0.4033 | 2/6 | 0.4278 | 1.0000 |
| T2_Transductive_9Subj/Dual | Baseline_3D_EB | abs_mpjpe_mm | 0.6830 | 2/6 | 0.4027 | 1.0000 |
| T2_Transductive_9Subj/Dual | Baseline_3D_EB | root_err_mm | 0.4767 | 2/6 | 0.5239 | 1.0000 |
| T2_Transductive_9Subj/Dual | Baseline_3D_EB | rel_mpjpe_mm | 1.8689 | 1/6 | 0.0935 | 1.0000 |
| T2_Transductive_9Subj/Dual | Baseline_3D_EB | pa_mpjpe_mm | 0.4033 | 2/6 | 0.4597 | 1.0000 |
| T2_Inductive_8Subj/Dual | Z0_ours_v2 | abs_mpjpe_mm | 13.5218 | 3/6 | 0.5348 | 1.0000 |
| T2_Inductive_8Subj/Dual | Z0_ours_v2 | root_err_mm | 12.1453 | 3/6 | 0.6278 | 1.0000 |
| T2_Inductive_8Subj/Dual | Z0_ours_v2 | rel_mpjpe_mm | 1.9776 | 1/6 | 0.0616 | 1.0000 |
| T2_Inductive_8Subj/Dual | Z0_ours_v2 | pa_mpjpe_mm | 0.4748 | 2/6 | 0.4291 | 1.0000 |
| T2_Inductive_8Subj/Dual | Baseline_3D_EB | abs_mpjpe_mm | 0.6913 | 2/6 | 0.4363 | 1.0000 |
| T2_Inductive_8Subj/Dual | Baseline_3D_EB | root_err_mm | 0.4767 | 2/6 | 0.5239 | 1.0000 |
| T2_Inductive_8Subj/Dual | Baseline_3D_EB | rel_mpjpe_mm | 1.9776 | 1/6 | 0.0616 | 1.0000 |
| T2_Inductive_8Subj/Dual | Baseline_3D_EB | pa_mpjpe_mm | 0.4748 | 2/6 | 0.4610 | 1.0000 |

### Controls

| 左 | 右 | 指标 | 差值 | 胜场 | raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| Z1_P4_ZeroShot | Z1_P4_ZeroShot/time_block_shuffle | abs_mpjpe_mm | 0.0330 | 3/6 | 0.6372 | 1.0000 |
| Z1_P4_ZeroShot | Z1_P4_ZeroShot/time_block_shuffle | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| Z1_P4_ZeroShot | Z1_P4_ZeroShot/time_block_shuffle | rel_mpjpe_mm | 0.0370 | 1/6 | 0.6309 | 1.0000 |
| Z1_P4_ZeroShot | Z1_P4_ZeroShot/time_block_shuffle | pa_mpjpe_mm | 0.0267 | 2/6 | 0.5712 | 1.0000 |
| Z1_P4_ZeroShot | Z1_P4_ZeroShot/time_block_shuffle | top1 | -0.0062 | 2/6 | 1.0000 | 1.0000 |
| T1_P4_ProtoBlend/EB | T1_P4_ProtoBlend/EB/calib_label_shuffle | abs_mpjpe_mm | -0.3522 | 4/6 | 0.4342 | 1.0000 |
| T1_P4_ProtoBlend/EB | T1_P4_ProtoBlend/EB/calib_label_shuffle | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T1_P4_ProtoBlend/EB | T1_P4_ProtoBlend/EB/calib_label_shuffle | rel_mpjpe_mm | -1.4403 | 4/6 | 0.2758 | 1.0000 |
| T1_P4_ProtoBlend/EB | T1_P4_ProtoBlend/EB/calib_label_shuffle | pa_mpjpe_mm | -1.5349 | 5/6 | 0.0628 | 1.0000 |
| T1_P4_ProtoBlend/EB | T1_P4_ProtoBlend/EB/calib_label_shuffle | top1 | 0.0247 | 3/6 | 0.2544 | 1.0000 |
| T1_P4_ProtoBlend/GPR | T1_P4_ProtoBlend/GPR/calib_label_shuffle | abs_mpjpe_mm | -0.3518 | 4/6 | 0.4608 | 1.0000 |
| T1_P4_ProtoBlend/GPR | T1_P4_ProtoBlend/GPR/calib_label_shuffle | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T1_P4_ProtoBlend/GPR | T1_P4_ProtoBlend/GPR/calib_label_shuffle | rel_mpjpe_mm | -1.4403 | 4/6 | 0.2758 | 1.0000 |
| T1_P4_ProtoBlend/GPR | T1_P4_ProtoBlend/GPR/calib_label_shuffle | pa_mpjpe_mm | -1.5349 | 5/6 | 0.0628 | 1.0000 |
| T1_P4_ProtoBlend/GPR | T1_P4_ProtoBlend/GPR/calib_label_shuffle | top1 | 0.0247 | 3/6 | 0.2544 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_9Subj/P4/calib_label_shuffle | abs_mpjpe_mm | -0.8038 | 5/6 | 0.0629 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_9Subj/P4/calib_label_shuffle | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_9Subj/P4/calib_label_shuffle | rel_mpjpe_mm | -1.7611 | 4/6 | 0.0934 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_9Subj/P4/calib_label_shuffle | pa_mpjpe_mm | -1.9055 | 6/6 | 0.0320 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_9Subj/P4/calib_label_shuffle | top1 | 0.0247 | 4/6 | 0.3178 | 1.0000 |
| T2_Inductive_8Subj/P4 | T2_Inductive_8Subj/P4/calib_label_shuffle | abs_mpjpe_mm | -0.4773 | 4/6 | 0.3707 | 1.0000 |
| T2_Inductive_8Subj/P4 | T2_Inductive_8Subj/P4/calib_label_shuffle | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T2_Inductive_8Subj/P4 | T2_Inductive_8Subj/P4/calib_label_shuffle | rel_mpjpe_mm | -1.5024 | 4/6 | 0.2444 | 1.0000 |
| T2_Inductive_8Subj/P4 | T2_Inductive_8Subj/P4/calib_label_shuffle | pa_mpjpe_mm | -1.6871 | 5/6 | 0.0628 | 1.0000 |
| T2_Inductive_8Subj/P4 | T2_Inductive_8Subj/P4/calib_label_shuffle | top1 | 0.0247 | 3/6 | 0.3778 | 1.0000 |
| T1_Dual_ProtoBlend/EB | T1_Dual_ProtoBlend/EB/calib_label_shuffle | abs_mpjpe_mm | -0.2223 | 3/6 | 0.4982 | 1.0000 |
| T1_Dual_ProtoBlend/EB | T1_Dual_ProtoBlend/EB/calib_label_shuffle | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T1_Dual_ProtoBlend/EB | T1_Dual_ProtoBlend/EB/calib_label_shuffle | rel_mpjpe_mm | -0.6307 | 3/6 | 0.2530 | 1.0000 |
| T1_Dual_ProtoBlend/EB | T1_Dual_ProtoBlend/EB/calib_label_shuffle | pa_mpjpe_mm | -0.8509 | 4/6 | 0.1255 | 1.0000 |
| T1_Dual_ProtoBlend/EB | T1_Dual_ProtoBlend/EB/calib_label_shuffle | top1 | -0.0309 | 2/6 | 0.7536 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | T1_Dual_ProtoBlend/GPR/calib_label_shuffle | abs_mpjpe_mm | -0.2534 | 3/6 | 0.3761 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | T1_Dual_ProtoBlend/GPR/calib_label_shuffle | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | T1_Dual_ProtoBlend/GPR/calib_label_shuffle | rel_mpjpe_mm | -0.6307 | 3/6 | 0.2530 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | T1_Dual_ProtoBlend/GPR/calib_label_shuffle | pa_mpjpe_mm | -0.8509 | 4/6 | 0.1255 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | T1_Dual_ProtoBlend/GPR/calib_label_shuffle | top1 | -0.0309 | 2/6 | 0.7536 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_9Subj/Dual/calib_label_shuffle | abs_mpjpe_mm | -0.2623 | 5/6 | 0.4076 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_9Subj/Dual/calib_label_shuffle | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_9Subj/Dual/calib_label_shuffle | rel_mpjpe_mm | -0.6197 | 5/6 | 0.2537 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_9Subj/Dual/calib_label_shuffle | pa_mpjpe_mm | -0.8279 | 6/6 | 0.0001 | 0.0055 |
| T2_Transductive_9Subj/Dual | T2_Transductive_9Subj/Dual/calib_label_shuffle | top1 | -0.0309 | 1/6 | 0.6253 | 1.0000 |
| T2_Inductive_8Subj/Dual | T2_Inductive_8Subj/Dual/calib_label_shuffle | abs_mpjpe_mm | -0.4727 | 4/6 | 0.3134 | 1.0000 |
| T2_Inductive_8Subj/Dual | T2_Inductive_8Subj/Dual/calib_label_shuffle | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T2_Inductive_8Subj/Dual | T2_Inductive_8Subj/Dual/calib_label_shuffle | rel_mpjpe_mm | -0.9096 | 5/6 | 0.0626 | 1.0000 |
| T2_Inductive_8Subj/Dual | T2_Inductive_8Subj/Dual/calib_label_shuffle | pa_mpjpe_mm | -1.2105 | 6/6 | 0.0320 | 1.0000 |
| T2_Inductive_8Subj/Dual | T2_Inductive_8Subj/Dual/calib_label_shuffle | top1 | -0.0309 | 3/6 | 0.5669 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_NoBalance/P4 | abs_mpjpe_mm | -0.1167 | 4/6 | 0.1229 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_NoBalance/P4 | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_NoBalance/P4 | rel_mpjpe_mm | -0.1366 | 6/6 | 0.0320 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_NoBalance/P4 | pa_mpjpe_mm | -0.1275 | 5/6 | 0.0309 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_NoBalance/P4 | top1 | 0.0062 | 1/6 | 1.0000 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_NoBalance/Dual | abs_mpjpe_mm | -0.0003 | 5/6 | 1.0000 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_NoBalance/Dual | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_NoBalance/Dual | rel_mpjpe_mm | -0.0036 | 4/6 | 0.7787 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_NoBalance/Dual | pa_mpjpe_mm | -0.0132 | 5/6 | 0.1201 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_NoBalance/Dual | top1 | 0.0000 | 0/6 | 1.0000 | 1.0000 |

### Root

| 左 | 右 | 指标 | 差值 | 胜场 | raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| R_Budget27_3Subj/Ridge | R_Budget27_1Subj/Ridge | root_err_mm | 0.0000 | 0/6 | 1.0000 | 1.0000 |
| R_Budget27_3Subj/GPR_Gated | R_Budget27_1Subj/GPR_Gated | root_err_mm | -0.0000 | 3/6 | 0.8667 | 1.0000 |
| R_Budget27_9Subj/Ridge | R_Budget27_1Subj/Ridge | root_err_mm | 0.0000 | 0/6 | 0.4965 | 1.0000 |
| R_Budget27_9Subj/GPR_Gated | R_Budget27_1Subj/GPR_Gated | root_err_mm | -0.0000 | 2/6 | 0.4911 | 1.0000 |

## 判定

Tier 最差锚点爆炸的操作阈值：相对 EB 或 ours_v2 单锚点 Abs 恶化 >10 mm。

源域选参、空间支撑质心秩（>0.001 mm）及实测阶段耗时详见汇总 JSON。

```cmd
python -B -u V4_Stage2B_CleanComplexTF_ProtoAudit\run_stage2b.py --mode full --device cuda --timeout-sec 480
```
