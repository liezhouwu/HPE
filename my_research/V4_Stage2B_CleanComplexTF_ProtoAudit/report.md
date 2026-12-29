# V4 Stage 2B 清洗复数时频原型审计

**full**：30 人 / 810 段，cuda，30 epoch / fit，总耗时 434.36s。模型参数 110,580。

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
| Z0_ours_v2 | Overall | 223.8479 | 180.9333 | 112.1109 | 97.9434 | 154.9346 / 73.0724 / 119.3308 | 27.9012 | 55.6790 | 2.0237 |
| Z0_ours_v2 | E01 | 216.9858 | 172.5576 | 111.8705 | 97.9413 | 148.0752 / 69.8685 / 106.3908 | 34.0741 | 68.1482 | 2.0339 |
| Z0_ours_v2 | E02 | 210.0556 | 163.6886 | 113.1351 | 97.6845 | 134.3827 / 70.8715 / 117.8806 | 24.0741 | 47.0370 | 1.9228 |
| Z0_ours_v2 | E03 | 244.5023 | 206.5539 | 111.3273 | 98.2045 | 178.9670 / 78.1943 / 132.3053 | 25.5556 | 51.8519 | 2.1143 |
| Z1_P4_ZeroShot | Overall | 225.1611 | 180.9333 | 114.6636 | 98.9334 | 154.9346 / 73.0724 / 119.3308 | 21.4815 | 47.4074 | 2.6591 |
| Z1_P4_ZeroShot | E01 | 216.6573 | 172.5576 | 113.9332 | 98.8926 | 148.0752 / 69.8685 / 106.3908 | 25.5556 | 53.7037 | 2.8389 |
| Z1_P4_ZeroShot | E02 | 211.5388 | 163.6886 | 115.5861 | 98.4200 | 134.3827 / 70.8715 / 117.8806 | 21.1111 | 44.0741 | 2.5557 |
| Z1_P4_ZeroShot | E03 | 247.2873 | 206.5539 | 114.4716 | 99.4875 | 178.9670 / 78.1943 / 132.3053 | 17.7778 | 44.4444 | 2.5827 |
| Z2_DualFusion_P4_V2 | Overall | 224.3175 | 180.9333 | 112.8823 | 96.9296 | 154.9346 / 73.0724 / 119.3308 | 27.2840 | 56.9136 | 2.3113 |
| Z2_DualFusion_P4_V2 | E01 | 215.7272 | 172.5576 | 111.6988 | 96.9192 | 148.0752 / 69.8685 / 106.3908 | 34.0741 | 64.8148 | 2.6192 |
| Z2_DualFusion_P4_V2 | E02 | 210.8699 | 163.6886 | 114.3592 | 96.6352 | 134.3827 / 70.8715 / 117.8806 | 24.8148 | 51.1111 | 2.0788 |
| Z2_DualFusion_P4_V2 | E03 | 246.3554 | 206.5539 | 112.5890 | 97.2346 | 178.9670 / 78.1943 / 132.3053 | 22.9630 | 54.8148 | 2.2359 |

## Module 2 Oracle 与 Tier1/2

| 臂 | 房间 | Abs | Root | Rel | PA | Root RMSE XYZ | Top1 % | Top3 % | 熵(nat) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| O1_K9_P4_Proto | Overall | 224.7537 | 180.9333 | 115.1517 | 99.5765 | 154.9346 / 73.0724 / 119.3308 | 19.1358 | 41.8519 | 2.7325 |
| O1_K9_P4_Proto | E01 | 217.3677 | 172.5576 | 115.3002 | 99.6454 | 148.0752 / 69.8685 / 106.3908 | 21.4815 | 46.6667 | 2.6006 |
| O1_K9_P4_Proto | E02 | 211.5120 | 163.6886 | 116.1778 | 99.6032 | 134.3827 / 70.8715 / 117.8806 | 16.6667 | 38.5185 | 2.9096 |
| O1_K9_P4_Proto | E03 | 245.3813 | 206.5539 | 113.9772 | 99.4810 | 178.9670 / 78.1943 / 132.3053 | 19.2593 | 40.3704 | 2.6875 |
| O2_K9_Dual_P4_V2_Proto | Overall | 223.6165 | 180.9333 | 112.7774 | 96.8171 | 154.9346 / 73.0724 / 119.3308 | 29.5062 | 57.2839 | 2.1710 |
| O2_K9_Dual_P4_V2_Proto | E01 | 216.1012 | 172.5576 | 112.2950 | 96.7036 | 148.0752 / 69.8685 / 106.3908 | 36.6667 | 67.0370 | 2.0751 |
| O2_K9_Dual_P4_V2_Proto | E02 | 210.1125 | 163.6886 | 113.9728 | 96.7340 | 134.3827 / 70.8715 / 117.8806 | 25.1852 | 48.5185 | 2.1565 |
| O2_K9_Dual_P4_V2_Proto | E03 | 244.6360 | 206.5539 | 112.0644 | 97.0136 | 178.9670 / 78.1943 / 132.3053 | 26.6667 | 56.2963 | 2.2814 |
| O3_K9_Composite_Oracle | Overall | 200.3062 | 154.5337 | 112.7774 | 96.8171 | 117.7397 / 79.5515 / 117.7744 | 29.5062 | 57.2839 | 2.1710 |
| O3_K9_Composite_Oracle | E01 | 185.2701 | 134.2028 | 112.2950 | 96.7036 | 95.5391 / 76.7174 / 104.5530 | 36.6667 | 67.0370 | 2.0751 |
| O3_K9_Composite_Oracle | E02 | 199.1607 | 150.5432 | 113.9728 | 96.7340 | 116.6652 / 74.3877 / 113.0075 | 25.1852 | 48.5185 | 2.1565 |
| O3_K9_Composite_Oracle | E03 | 216.4876 | 178.8551 | 112.0644 | 97.0136 | 137.2933 / 86.9839 / 133.8297 | 26.6667 | 56.2963 | 2.2814 |
| T1_P4_ProtoBlend/EB | Overall | 225.8200 | 182.9084 | 114.4350 | 99.0142 | 153.7384 / 73.6842 / 124.9251 | 20.2881 | 45.5830 | 2.7228 |
| T1_P4_ProtoBlend/EB | E01 | 215.4859 | 171.2090 | 113.9651 | 99.0328 | 139.4062 / 70.2167 / 117.5518 | 22.6749 | 50.0823 | 2.6837 |
| T1_P4_ProtoBlend/EB | E02 | 216.3072 | 170.2042 | 115.3301 | 98.4772 | 140.1851 / 74.0294 / 118.0301 | 19.6708 | 42.9218 | 2.7292 |
| T1_P4_ProtoBlend/EB | E03 | 245.6667 | 207.3119 | 114.0099 | 99.5325 | 178.3830 / 76.6638 / 138.0917 | 18.5185 | 43.7449 | 2.7555 |
| T1_P4_ProtoBlend/GPR | Overall | 223.2015 | 179.7794 | 114.4350 | 99.0142 | 150.2365 / 73.8805 / 124.1282 | 20.2881 | 45.5830 | 2.7228 |
| T1_P4_ProtoBlend/GPR | E01 | 210.7597 | 165.4726 | 113.9651 | 99.0328 | 132.6237 / 70.8907 / 116.1678 | 22.6749 | 50.0823 | 2.6837 |
| T1_P4_ProtoBlend/GPR | E02 | 213.9981 | 167.4950 | 115.3301 | 98.4772 | 137.2245 / 74.1838 / 116.5198 | 19.6708 | 42.9218 | 2.7292 |
| T1_P4_ProtoBlend/GPR | E03 | 244.8468 | 206.3706 | 114.0099 | 99.5325 | 176.8995 / 76.4609 / 138.3894 | 18.5185 | 43.7449 | 2.7555 |
| T2_Transductive_9Subj/P4 | Overall | 223.2505 | 179.7794 | 114.5355 | 98.9516 | 150.2365 / 73.8805 / 124.1282 | 20.2469 | 46.1591 | 2.5706 |
| T2_Transductive_9Subj/P4 | E01 | 210.5507 | 165.4726 | 113.7482 | 98.8142 | 132.6237 / 70.8907 / 116.1678 | 23.5802 | 52.5103 | 2.7512 |
| T2_Transductive_9Subj/P4 | E02 | 214.1289 | 167.4950 | 115.5200 | 98.4326 | 137.2245 / 74.1838 / 116.5198 | 18.8066 | 41.7284 | 2.4670 |
| T2_Transductive_9Subj/P4 | E03 | 245.0717 | 206.3706 | 114.3383 | 99.6079 | 176.8995 / 76.4609 / 138.3894 | 18.3539 | 44.2387 | 2.4937 |
| T2_Inductive_8Subj/P4 | Overall | 223.2515 | 179.7794 | 114.5351 | 98.9623 | 150.2365 / 73.8805 / 124.1282 | 20.2743 | 46.1180 | 2.5747 |
| T2_Inductive_8Subj/P4 | E01 | 210.5524 | 165.4726 | 113.7506 | 98.8167 | 132.6237 / 70.8907 / 116.1678 | 23.5802 | 52.5103 | 2.7516 |
| T2_Inductive_8Subj/P4 | E02 | 214.1325 | 167.4950 | 115.5230 | 98.4504 | 137.2245 / 74.1838 / 116.5198 | 18.9300 | 41.8107 | 2.4730 |
| T2_Inductive_8Subj/P4 | E03 | 245.0697 | 206.3706 | 114.3316 | 99.6199 | 176.8995 / 76.4609 / 138.3894 | 18.3128 | 44.0329 | 2.4996 |
| T1_Dual_ProtoBlend/EB | Overall | 225.0720 | 182.9084 | 112.8945 | 97.1568 | 153.7384 / 73.6842 / 124.9251 | 26.6804 | 56.2277 | 2.3978 |
| T1_Dual_ProtoBlend/EB | E01 | 214.3239 | 171.2090 | 111.7618 | 96.9566 | 139.4062 / 70.2167 / 117.5518 | 31.8519 | 64.2387 | 2.5070 |
| T1_Dual_ProtoBlend/EB | E02 | 215.9769 | 170.2042 | 114.3592 | 96.6352 | 140.1851 / 74.0294 / 118.0301 | 24.8148 | 51.1111 | 2.0788 |
| T1_Dual_ProtoBlend/EB | E03 | 244.9153 | 207.3119 | 112.5626 | 97.8787 | 178.3830 / 76.6638 / 138.0917 | 23.3745 | 53.3333 | 2.6074 |
| T1_Dual_ProtoBlend/GPR | Overall | 222.4275 | 179.7794 | 112.8945 | 97.1568 | 150.2365 / 73.8805 / 124.1282 | 26.6804 | 56.2277 | 2.3978 |
| T1_Dual_ProtoBlend/GPR | E01 | 209.5831 | 165.4726 | 111.7618 | 96.9566 | 132.6237 / 70.8907 / 116.1678 | 31.8519 | 64.2387 | 2.5070 |
| T1_Dual_ProtoBlend/GPR | E02 | 213.6200 | 167.4950 | 114.3592 | 96.6352 | 137.2245 / 74.1838 / 116.5198 | 24.8148 | 51.1111 | 2.0788 |
| T1_Dual_ProtoBlend/GPR | E03 | 244.0794 | 206.3706 | 112.5626 | 97.8787 | 176.8995 / 76.4609 / 138.3894 | 23.3745 | 53.3333 | 2.6074 |
| T2_Transductive_9Subj/Dual | Overall | 222.4501 | 179.7794 | 112.9827 | 97.2536 | 150.2365 / 73.8805 / 124.1282 | 26.1043 | 54.6228 | 2.3432 |
| T2_Transductive_9Subj/Dual | E01 | 209.7562 | 165.4726 | 112.0213 | 97.1587 | 132.6237 / 70.8907 / 116.1678 | 30.0000 | 61.3580 | 2.3811 |
| T2_Transductive_9Subj/Dual | E02 | 213.3512 | 167.4950 | 114.1038 | 96.5633 | 137.2245 / 74.1838 / 116.5198 | 24.9794 | 50.7819 | 2.1803 |
| T2_Transductive_9Subj/Dual | E03 | 244.2428 | 206.3706 | 112.8230 | 98.0387 | 176.8995 / 76.4609 / 138.3894 | 23.3333 | 51.7284 | 2.4680 |
| T2_Inductive_8Subj/Dual | Overall | 222.4519 | 179.7794 | 112.9899 | 97.2669 | 150.2365 / 73.8805 / 124.1282 | 26.0219 | 54.5816 | 2.3466 |
| T2_Inductive_8Subj/Dual | E01 | 209.7644 | 165.4726 | 112.0339 | 97.1714 | 132.6237 / 70.8907 / 116.1678 | 30.0000 | 61.3169 | 2.3822 |
| T2_Inductive_8Subj/Dual | E02 | 213.3482 | 167.4950 | 114.1013 | 96.5675 | 137.2245 / 74.1838 / 116.5198 | 24.8560 | 50.6996 | 2.1842 |
| T2_Inductive_8Subj/Dual | E03 | 244.2430 | 206.3706 | 112.8343 | 98.0620 | 176.8995 / 76.4609 / 138.3894 | 23.2099 | 51.7284 | 2.4732 |
| Baseline_3D_EB | Overall | 225.1657 | 182.9084 | 112.1109 | 97.9434 | 153.7384 / 73.6842 / 124.9251 | — | — | — |
| Baseline_3D_EB | E01 | 215.7049 | 171.2090 | 111.8705 | 97.9413 | 139.4062 / 70.2167 / 117.5518 | — | — | — |
| Baseline_3D_EB | E02 | 215.1851 | 170.2042 | 113.1351 | 97.6845 | 140.1851 / 74.0294 / 118.0301 | — | — | — |
| Baseline_3D_EB | E03 | 244.6071 | 207.3119 | 111.3273 | 98.2045 | 178.3830 / 76.6638 / 138.0917 | — | — | — |
| GPR_Gated_F3_1Subj | Overall | 222.4898 | 179.7794 | 112.1109 | 97.9434 | 150.2365 / 73.8805 / 124.1282 | — | — | — |
| GPR_Gated_F3_1Subj | E01 | 210.8095 | 165.4726 | 111.8705 | 97.9413 | 132.6237 / 70.8907 / 116.1678 | — | — | — |
| GPR_Gated_F3_1Subj | E02 | 212.8989 | 167.4950 | 113.1351 | 97.6845 | 137.2245 / 74.1838 / 116.5198 | — | — | — |
| GPR_Gated_F3_1Subj | E03 | 243.7610 | 206.3706 | 111.3273 | 98.2045 | 176.8995 / 76.4609 / 138.3894 | — | — | — |

## Module 3 等预算空间秩亏

| 臂 | 房间 | Abs | Root | Rel | PA | Root RMSE XYZ | Top1 % | Top3 % | 熵(nat) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R_Budget27_1Subj/Ridge | Overall | — | 191.1660 | — | — | 152.1738 / 79.4748 / 139.6062 | — | — | — |
| R_Budget27_1Subj/Ridge | E01 | — | 163.3313 | — | — | 118.9376 / 76.4286 / 129.6711 | — | — | — |
| R_Budget27_1Subj/Ridge | E02 | — | 188.8612 | — | — | 148.7057 / 81.8144 / 134.0095 | — | — | — |
| R_Budget27_1Subj/Ridge | E03 | — | 221.3056 | — | — | 182.2390 / 80.0861 / 153.9368 | — | — | — |
| R_Budget27_1Subj/GPR_Gated | Overall | — | 179.7794 | — | — | 150.2365 / 73.8805 / 124.1282 | — | — | — |
| R_Budget27_1Subj/GPR_Gated | E01 | — | 165.4726 | — | — | 132.6237 / 70.8907 / 116.1678 | — | — | — |
| R_Budget27_1Subj/GPR_Gated | E02 | — | 167.4950 | — | — | 137.2245 / 74.1838 / 116.5198 | — | — | — |
| R_Budget27_1Subj/GPR_Gated | E03 | — | 206.3706 | — | — | 176.8994 / 76.4609 / 138.3894 | — | — | — |
| R_Budget27_3Subj/Ridge | Overall | — | 172.8530 | — | — | 138.2158 / 75.7541 / 129.5274 | — | — | — |
| R_Budget27_3Subj/Ridge | E01 | — | 150.8508 | — | — | 115.1224 / 76.1319 / 116.5384 | — | — | — |
| R_Budget27_3Subj/Ridge | E02 | — | 168.2245 | — | — | 135.3813 / 74.6275 / 121.5347 | — | — | — |
| R_Budget27_3Subj/Ridge | E03 | — | 199.4836 | — | — | 160.4044 / 76.4899 / 148.2571 | — | — | — |
| R_Budget27_3Subj/GPR_Gated | Overall | — | 168.3635 | — | — | 137.0144 / 74.0729 / 123.1330 | — | — | — |
| R_Budget27_3Subj/GPR_Gated | E01 | — | 147.5135 | — | — | 116.1856 / 72.8115 / 108.7513 | — | — | — |
| R_Budget27_3Subj/GPR_Gated | E02 | — | 164.8719 | — | — | 131.1860 / 74.6577 / 118.3814 | — | — | — |
| R_Budget27_3Subj/GPR_Gated | E03 | — | 192.7052 | — | — | 160.0311 / 74.7333 / 140.1578 | — | — | — |
| R_Budget27_9Subj/Ridge | Overall | — | 165.2139 | — | — | 133.8393 / 73.4550 / 124.9482 | — | — | — |
| R_Budget27_9Subj/Ridge | E01 | — | 148.5608 | — | — | 114.7390 / 71.6579 / 118.9185 | — | — | — |
| R_Budget27_9Subj/Ridge | E02 | — | 161.1952 | — | — | 129.1794 / 75.0071 / 119.0625 | — | — | — |
| R_Budget27_9Subj/Ridge | E03 | — | 185.8857 | — | — | 154.5527 / 73.6614 / 136.0833 | — | — | — |
| R_Budget27_9Subj/GPR_Gated | Overall | — | 159.5157 | — | — | 130.9740 / 74.9263 / 117.7630 | — | — | — |
| R_Budget27_9Subj/GPR_Gated | E01 | — | 139.3601 | — | — | 113.1746 / 71.3746 / 106.3156 | — | — | — |
| R_Budget27_9Subj/GPR_Gated | E02 | — | 160.1546 | — | — | 124.8359 / 77.0688 / 118.0704 | — | — | — |
| R_Budget27_9Subj/GPR_Gated | E03 | — | 179.0322 | — | — | 151.8882 / 76.2096 / 127.9091 | — | — | — |
| Upper_Nystrom_GPR_F3_243 | Overall | — | 160.8800 | — | — | 128.7817 / 75.3237 / 120.0939 | — | — | — |
| Upper_Nystrom_GPR_F3_243 | E01 | — | 138.0556 | — | — | 110.2649 / 73.3247 / 103.0837 | — | — | — |
| Upper_Nystrom_GPR_F3_243 | E02 | — | 161.4488 | — | — | 127.2853 / 75.2895 / 117.8145 | — | — | — |
| Upper_Nystrom_GPR_F3_243 | E03 | — | 183.1358 | — | — | 146.2678 / 77.3042 / 136.9713 | — | — | — |
| Baseline_3D_EB | Overall | 225.1657 | 182.9084 | 112.1109 | 97.9434 | 153.7384 / 73.6842 / 124.9251 | — | — | — |
| Baseline_3D_EB | E01 | 215.7049 | 171.2090 | 111.8705 | 97.9413 | 139.4062 / 70.2167 / 117.5518 | — | — | — |
| Baseline_3D_EB | E02 | 215.1851 | 170.2042 | 113.1351 | 97.6845 | 140.1851 / 74.0294 / 118.0301 | — | — | — |
| Baseline_3D_EB | E03 | 244.6071 | 207.3119 | 111.3273 | 98.2045 | 178.3830 / 76.6638 / 138.0917 | — | — | — |

## 反作弊对照

| 臂 | 房间 | Abs | Root | Rel | PA | Root RMSE XYZ | Top1 % | Top3 % | 熵(nat) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Z1_P4_ZeroShot/time_block_shuffle | Overall | 225.3367 | 180.9333 | 114.6441 | 99.0215 | 154.9346 / 73.0724 / 119.3308 | 20.1235 | 46.4198 | 2.6598 |
| Z1_P4_ZeroShot/time_block_shuffle | E01 | 216.9699 | 172.5576 | 114.4182 | 99.2567 | 148.0752 / 69.8685 / 106.3908 | 23.3333 | 52.9630 | 2.8307 |
| Z1_P4_ZeroShot/time_block_shuffle | E02 | 211.5936 | 163.6886 | 115.5432 | 98.2672 | 134.3827 / 70.8715 / 117.8806 | 19.6296 | 42.9630 | 2.5612 |
| Z1_P4_ZeroShot/time_block_shuffle | E03 | 247.4467 | 206.5539 | 113.9708 | 99.5406 | 178.9670 / 78.1943 / 132.3053 | 17.4074 | 43.3333 | 2.5874 |
| T2_Transductive_NoBalance/P4 | Overall | 223.2486 | 179.7794 | 114.5275 | 98.9507 | 150.2365 / 73.8805 / 124.1282 | 20.3292 | 46.2277 | 2.5651 |
| T2_Transductive_NoBalance/P4 | E01 | 210.5512 | 165.4726 | 113.7491 | 98.8145 | 132.6237 / 70.8907 / 116.1678 | 23.5802 | 52.4280 | 2.7511 |
| T2_Transductive_NoBalance/P4 | E02 | 214.1160 | 167.4950 | 115.4927 | 98.4284 | 137.2245 / 74.1838 / 116.5198 | 18.8477 | 42.4280 | 2.4576 |
| T2_Transductive_NoBalance/P4 | E03 | 245.0785 | 206.3706 | 114.3408 | 99.6092 | 176.8995 / 76.4609 / 138.3894 | 18.5597 | 43.8272 | 2.4865 |
| T1_P4_ProtoBlend/EB/calib_label_shuffle | Overall | 226.4213 | 182.9084 | 115.5985 | 100.1566 | 153.7384 / 73.6842 / 124.9251 | 16.0768 | 36.5295 | 2.8697 |
| T1_P4_ProtoBlend/EB/calib_label_shuffle | E01 | 216.5910 | 171.2090 | 115.9715 | 101.0646 | 139.4062 / 70.2167 / 117.5518 | 16.7901 | 35.2675 | 2.8601 |
| T1_P4_ProtoBlend/EB/calib_label_shuffle | E02 | 216.7691 | 170.2042 | 116.1123 | 99.2404 | 140.1851 / 74.0294 / 118.0301 | 15.8025 | 37.7366 | 2.8642 |
| T1_P4_ProtoBlend/EB/calib_label_shuffle | E03 | 245.9039 | 207.3119 | 114.7118 | 100.1649 | 178.3830 / 76.6638 / 138.0917 | 15.6379 | 36.5844 | 2.8848 |
| T1_P4_ProtoBlend/GPR/calib_label_shuffle | Overall | 223.8109 | 179.7794 | 115.5985 | 100.1566 | 150.2365 / 73.8805 / 124.1282 | 16.0768 | 36.5295 | 2.8697 |
| T1_P4_ProtoBlend/GPR/calib_label_shuffle | E01 | 211.8891 | 165.4726 | 115.9715 | 101.0646 | 132.6237 / 70.8907 / 116.1678 | 16.7901 | 35.2675 | 2.8601 |
| T1_P4_ProtoBlend/GPR/calib_label_shuffle | E02 | 214.4707 | 167.4950 | 116.1123 | 99.2404 | 137.2245 / 74.1838 / 116.5198 | 15.8025 | 37.7366 | 2.8642 |
| T1_P4_ProtoBlend/GPR/calib_label_shuffle | E03 | 245.0730 | 206.3706 | 114.7118 | 100.1649 | 176.8995 / 76.4609 / 138.3894 | 15.6379 | 36.5844 | 2.8848 |
| T2_Transductive_9Subj/P4/calib_label_shuffle | Overall | 223.8112 | 179.7794 | 115.7029 | 100.1525 | 150.2365 / 73.8805 / 124.1282 | 16.5569 | 36.6255 | 2.7068 |
| T2_Transductive_9Subj/P4/calib_label_shuffle | E01 | 211.0752 | 165.4726 | 114.7537 | 99.8423 | 132.6237 / 70.8907 / 116.1678 | 21.5638 | 44.4856 | 2.8961 |
| T2_Transductive_9Subj/P4/calib_label_shuffle | E02 | 214.8205 | 167.4950 | 116.7823 | 99.7633 | 137.2245 / 74.1838 / 116.5198 | 14.0741 | 33.3745 | 2.5981 |
| T2_Transductive_9Subj/P4/calib_label_shuffle | E03 | 245.5380 | 206.3706 | 115.5727 | 100.8517 | 176.8995 / 76.4609 / 138.3894 | 14.0329 | 32.0165 | 2.6262 |
| T2_Inductive_8Subj/P4/calib_label_shuffle | Overall | 223.8095 | 179.7794 | 115.7021 | 100.1582 | 150.2365 / 73.8805 / 124.1282 | 16.5432 | 36.6118 | 2.7104 |
| T2_Inductive_8Subj/P4/calib_label_shuffle | E01 | 211.0762 | 165.4726 | 114.7554 | 99.8441 | 132.6237 / 70.8907 / 116.1678 | 21.6461 | 44.3621 | 2.8964 |
| T2_Inductive_8Subj/P4/calib_label_shuffle | E02 | 214.8213 | 167.4950 | 116.7833 | 99.7733 | 137.2245 / 74.1838 / 116.5198 | 14.0329 | 33.4979 | 2.6030 |
| T2_Inductive_8Subj/P4/calib_label_shuffle | E03 | 245.5308 | 206.3706 | 115.5677 | 100.8571 | 176.8995 / 76.4609 / 138.3894 | 13.9506 | 31.9753 | 2.6319 |
| T2_Transductive_NoBalance/Dual | Overall | 222.4511 | 179.7794 | 112.9802 | 97.2521 | 150.2365 / 73.8805 / 124.1282 | 26.0768 | 54.6228 | 2.3410 |
| T2_Transductive_NoBalance/Dual | E01 | 209.7611 | 165.4726 | 112.0251 | 97.1634 | 132.6237 / 70.8907 / 116.1678 | 29.9589 | 61.3992 | 2.3806 |
| T2_Transductive_NoBalance/Dual | E02 | 213.3477 | 167.4950 | 114.0956 | 96.5578 | 137.2245 / 74.1838 / 116.5198 | 25.0206 | 50.8642 | 2.1778 |
| T2_Transductive_NoBalance/Dual | E03 | 244.2446 | 206.3706 | 112.8199 | 98.0351 | 176.8995 / 76.4609 / 138.3894 | 23.2510 | 51.6049 | 2.4645 |
| T1_Dual_ProtoBlend/EB/calib_label_shuffle | Overall | 225.2515 | 182.9084 | 113.2909 | 97.5773 | 153.7384 / 73.6842 / 124.9251 | 25.6241 | 52.9630 | 2.4793 |
| T1_Dual_ProtoBlend/EB/calib_label_shuffle | E01 | 214.7251 | 171.2090 | 112.5039 | 97.8081 | 139.4062 / 70.2167 / 117.5518 | 29.9589 | 58.6420 | 2.6494 |
| T1_Dual_ProtoBlend/EB/calib_label_shuffle | E02 | 215.9769 | 170.2042 | 114.3592 | 96.6352 | 140.1851 / 74.0294 / 118.0301 | 24.8148 | 51.1111 | 2.0788 |
| T1_Dual_ProtoBlend/EB/calib_label_shuffle | E03 | 245.0524 | 207.3119 | 113.0097 | 98.2886 | 178.3830 / 76.6638 / 138.0917 | 22.0988 | 49.1358 | 2.7098 |
| T1_Dual_ProtoBlend/GPR/calib_label_shuffle | Overall | 222.6112 | 179.7794 | 113.2909 | 97.5773 | 150.2365 / 73.8805 / 124.1282 | 25.6241 | 52.9630 | 2.4793 |
| T1_Dual_ProtoBlend/GPR/calib_label_shuffle | E01 | 210.0066 | 165.4726 | 112.5039 | 97.8081 | 132.6237 / 70.8907 / 116.1678 | 29.9589 | 58.6420 | 2.6494 |
| T1_Dual_ProtoBlend/GPR/calib_label_shuffle | E02 | 213.6200 | 167.4950 | 114.3592 | 96.6352 | 137.2245 / 74.1838 / 116.5198 | 24.8148 | 51.1111 | 2.0788 |
| T1_Dual_ProtoBlend/GPR/calib_label_shuffle | E03 | 244.2070 | 206.3706 | 113.0097 | 98.2886 | 176.8995 / 76.4609 / 138.3894 | 22.0988 | 49.1358 | 2.7098 |
| T2_Transductive_9Subj/Dual/calib_label_shuffle | Overall | 222.9077 | 179.7794 | 113.8486 | 98.2090 | 150.2365 / 73.8805 / 124.1282 | 23.5940 | 47.0919 | 2.4466 |
| T2_Transductive_9Subj/Dual/calib_label_shuffle | E01 | 210.8311 | 165.4726 | 113.7465 | 99.0946 | 132.6237 / 70.8907 / 116.1678 | 25.7613 | 47.0782 | 2.5334 |
| T2_Transductive_9Subj/Dual/calib_label_shuffle | E02 | 213.3690 | 167.4950 | 114.1743 | 96.7085 | 137.2245 / 74.1838 / 116.5198 | 24.5267 | 49.8765 | 2.2268 |
| T2_Transductive_9Subj/Dual/calib_label_shuffle | E03 | 244.5227 | 206.3706 | 113.6251 | 98.8239 | 176.8995 / 76.4609 / 138.3894 | 20.4938 | 44.3210 | 2.5795 |
| T2_Inductive_8Subj/Dual/calib_label_shuffle | Overall | 222.9062 | 179.7794 | 113.8528 | 98.2190 | 150.2365 / 73.8805 / 124.1282 | 23.6214 | 46.9822 | 2.4502 |
| T2_Inductive_8Subj/Dual/calib_label_shuffle | E01 | 210.8356 | 165.4726 | 113.7534 | 99.1019 | 132.6237 / 70.8907 / 116.1678 | 25.7202 | 47.0782 | 2.5344 |
| T2_Inductive_8Subj/Dual/calib_label_shuffle | E02 | 213.3656 | 167.4950 | 114.1723 | 96.7133 | 137.2245 / 74.1838 / 116.5198 | 24.6091 | 49.8354 | 2.2317 |
| T2_Inductive_8Subj/Dual/calib_label_shuffle | E03 | 244.5173 | 206.3706 | 113.6326 | 98.8420 | 176.8995 / 76.4609 / 138.3894 | 20.5350 | 44.0329 | 2.5846 |

## 锚点安全性

| 臂 | 指标 | 均值 | 中位数 | SD | 最坏 | 受试者 | vs V2 最大恶化 | 受试者 | vs EB 最大恶化 | 受试者 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| T1_P4_ProtoBlend/EB | abs_mpjpe_mm | 225.8200 | 217.5849 | 19.9619 | 280.2347 | S21 | 51.4133 | S01 | 2.6332 | S29 |
| T1_P4_ProtoBlend/EB | rel_mpjpe_mm | 114.4350 | 114.5683 | 1.0554 | 117.3559 | S19 | 3.5163 | S21 | 3.5163 | S21 |
| T1_P4_ProtoBlend/GPR | abs_mpjpe_mm | 223.2015 | 217.0916 | 20.8643 | 277.2062 | S21 | 43.8035 | S01 | 5.0140 | S18 |
| T1_P4_ProtoBlend/GPR | rel_mpjpe_mm | 114.4350 | 114.5683 | 1.0554 | 117.3559 | S19 | 3.5163 | S21 | 3.5163 | S21 |
| T2_Transductive_9Subj/P4 | abs_mpjpe_mm | 223.2505 | 216.9571 | 20.9740 | 277.4914 | S21 | 43.7431 | S01 | 5.2927 | S18 |
| T2_Transductive_9Subj/P4 | rel_mpjpe_mm | 114.5355 | 114.5918 | 1.1706 | 117.6715 | S19 | 4.0904 | S21 | 4.0904 | S21 |
| T2_Inductive_8Subj/P4 | abs_mpjpe_mm | 223.2515 | 216.9569 | 20.9712 | 277.4833 | S21 | 43.7449 | S01 | 5.2980 | S18 |
| T2_Inductive_8Subj/P4 | rel_mpjpe_mm | 114.5351 | 114.5941 | 1.1699 | 117.6665 | S19 | 4.0709 | S21 | 4.0709 | S21 |
| T1_Dual_ProtoBlend/EB | abs_mpjpe_mm | 225.0720 | 216.7522 | 20.0704 | 279.3065 | S21 | 51.0305 | S01 | 2.0487 | S12 |
| T1_Dual_ProtoBlend/EB | rel_mpjpe_mm | 112.8945 | 112.7655 | 1.3978 | 116.2523 | S19 | 1.9671 | S21 | 1.9671 | S21 |
| T1_Dual_ProtoBlend/GPR | abs_mpjpe_mm | 222.4275 | 216.4515 | 20.9905 | 276.2982 | S21 | 43.4316 | S01 | 4.5013 | S18 |
| T1_Dual_ProtoBlend/GPR | rel_mpjpe_mm | 112.8945 | 112.7655 | 1.3978 | 116.2523 | S19 | 1.9671 | S21 | 1.9671 | S21 |
| T2_Transductive_9Subj/Dual | abs_mpjpe_mm | 222.4501 | 216.1630 | 21.0477 | 276.5714 | S21 | 43.6529 | S01 | 4.3288 | S18 |
| T2_Transductive_9Subj/Dual | rel_mpjpe_mm | 112.9827 | 112.9411 | 1.2446 | 116.1496 | S19 | 2.4959 | S21 | 2.4959 | S21 |
| T2_Inductive_8Subj/Dual | abs_mpjpe_mm | 222.4518 | 216.1628 | 21.0458 | 276.5677 | S21 | 43.6614 | S01 | 4.3307 | S18 |
| T2_Inductive_8Subj/Dual | rel_mpjpe_mm | 112.9899 | 112.9511 | 1.2397 | 116.1452 | S19 | 2.5013 | S21 | 2.5013 | S21 |

## 配对符号翻转与 Holm

N=30，seed=42，10,000 次双侧置换，逐族校正。

### ZeroShot

| 左 | 右 | 指标 | 差值 | 胜场 | raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| Z1_P4_ZeroShot | Z0_ours_v2 | abs_mpjpe_mm | 1.3132 | 10/30 | 0.0126 | 0.0756 |
| Z1_P4_ZeroShot | Z0_ours_v2 | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| Z1_P4_ZeroShot | Z0_ours_v2 | rel_mpjpe_mm | 2.5527 | 5/30 | 0.0001 | 0.0008 |
| Z1_P4_ZeroShot | Z0_ours_v2 | pa_mpjpe_mm | 0.9899 | 8/30 | 0.0387 | 0.1935 |
| Z2_DualFusion_P4_V2 | Z0_ours_v2 | abs_mpjpe_mm | 0.4696 | 14/30 | 0.3364 | 1.0000 |
| Z2_DualFusion_P4_V2 | Z0_ours_v2 | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| Z2_DualFusion_P4_V2 | Z0_ours_v2 | rel_mpjpe_mm | 0.7714 | 10/30 | 0.0525 | 0.2100 |
| Z2_DualFusion_P4_V2 | Z0_ours_v2 | pa_mpjpe_mm | -1.0138 | 24/30 | 0.0077 | 0.0539 |

### Oracle

| 左 | 右 | 指标 | 差值 | 胜场 | raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| O1_K9_P4_Proto | Z0_ours_v2 | abs_mpjpe_mm | 0.9058 | 12/30 | 0.1793 | 1.0000 |
| O1_K9_P4_Proto | Z0_ours_v2 | root_err_mm | -0.0000 | 3/30 | 0.8450 | 1.0000 |
| O1_K9_P4_Proto | Z0_ours_v2 | rel_mpjpe_mm | 3.0408 | 5/30 | 0.0001 | 0.0012 |
| O1_K9_P4_Proto | Z0_ours_v2 | pa_mpjpe_mm | 1.6331 | 5/30 | 0.0009 | 0.0090 |
| O2_K9_Dual_P4_V2_Proto | Z0_ours_v2 | abs_mpjpe_mm | -0.2314 | 21/30 | 0.7305 | 1.0000 |
| O2_K9_Dual_P4_V2_Proto | Z0_ours_v2 | root_err_mm | -0.0000 | 3/30 | 0.8450 | 1.0000 |
| O2_K9_Dual_P4_V2_Proto | Z0_ours_v2 | rel_mpjpe_mm | 0.6665 | 17/30 | 0.2924 | 1.0000 |
| O2_K9_Dual_P4_V2_Proto | Z0_ours_v2 | pa_mpjpe_mm | -1.1264 | 20/30 | 0.0067 | 0.0536 |
| O3_K9_Composite_Oracle | Z0_ours_v2 | abs_mpjpe_mm | -23.5417 | 23/30 | 0.0005 | 0.0055 |
| O3_K9_Composite_Oracle | Z0_ours_v2 | root_err_mm | -26.3996 | 23/30 | 0.0013 | 0.0117 |
| O3_K9_Composite_Oracle | Z0_ours_v2 | rel_mpjpe_mm | 0.6665 | 17/30 | 0.2924 | 1.0000 |
| O3_K9_Composite_Oracle | Z0_ours_v2 | pa_mpjpe_mm | -1.1264 | 20/30 | 0.0067 | 0.0536 |

### FewShot

| 左 | 右 | 指标 | 差值 | 胜场 | raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| T1_P4_ProtoBlend/EB | Z0_ours_v2 | abs_mpjpe_mm | 1.9720 | 16/30 | 0.5954 | 1.0000 |
| T1_P4_ProtoBlend/EB | Z0_ours_v2 | root_err_mm | 1.9750 | 16/30 | 0.6471 | 1.0000 |
| T1_P4_ProtoBlend/EB | Z0_ours_v2 | rel_mpjpe_mm | 2.3241 | 5/30 | 0.0001 | 0.0064 |
| T1_P4_ProtoBlend/EB | Z0_ours_v2 | pa_mpjpe_mm | 1.0708 | 8/30 | 0.0138 | 0.6071 |
| T1_P4_ProtoBlend/EB | Baseline_3D_EB | abs_mpjpe_mm | 0.6542 | 11/30 | 0.1407 | 1.0000 |
| T1_P4_ProtoBlend/EB | Baseline_3D_EB | root_err_mm | -0.0000 | 3/30 | 1.0000 | 1.0000 |
| T1_P4_ProtoBlend/EB | Baseline_3D_EB | rel_mpjpe_mm | 2.3241 | 5/30 | 0.0001 | 0.0064 |
| T1_P4_ProtoBlend/EB | Baseline_3D_EB | pa_mpjpe_mm | 1.0708 | 8/30 | 0.0138 | 0.6071 |
| T1_P4_ProtoBlend/GPR | Z0_ours_v2 | abs_mpjpe_mm | -0.6464 | 18/30 | 0.8655 | 1.0000 |
| T1_P4_ProtoBlend/GPR | Z0_ours_v2 | root_err_mm | -1.1539 | 18/30 | 0.7960 | 1.0000 |
| T1_P4_ProtoBlend/GPR | Z0_ours_v2 | rel_mpjpe_mm | 2.3241 | 5/30 | 0.0001 | 0.0064 |
| T1_P4_ProtoBlend/GPR | Z0_ours_v2 | pa_mpjpe_mm | 1.0708 | 8/30 | 0.0138 | 0.6071 |
| T1_P4_ProtoBlend/GPR | Baseline_3D_EB | abs_mpjpe_mm | -1.9642 | 20/30 | 0.0065 | 0.3055 |
| T1_P4_ProtoBlend/GPR | Baseline_3D_EB | root_err_mm | -3.1290 | 25/30 | 0.0001 | 0.0064 |
| T1_P4_ProtoBlend/GPR | Baseline_3D_EB | rel_mpjpe_mm | 2.3241 | 5/30 | 0.0001 | 0.0064 |
| T1_P4_ProtoBlend/GPR | Baseline_3D_EB | pa_mpjpe_mm | 1.0708 | 8/30 | 0.0138 | 0.6071 |
| T2_Transductive_9Subj/P4 | Z0_ours_v2 | abs_mpjpe_mm | -0.5974 | 18/30 | 0.8769 | 1.0000 |
| T2_Transductive_9Subj/P4 | Z0_ours_v2 | root_err_mm | -1.1539 | 18/30 | 0.7960 | 1.0000 |
| T2_Transductive_9Subj/P4 | Z0_ours_v2 | rel_mpjpe_mm | 2.4246 | 5/30 | 0.0001 | 0.0064 |
| T2_Transductive_9Subj/P4 | Z0_ours_v2 | pa_mpjpe_mm | 1.0081 | 9/30 | 0.0246 | 0.9347 |
| T2_Transductive_9Subj/P4 | Baseline_3D_EB | abs_mpjpe_mm | -1.9152 | 19/30 | 0.0094 | 0.4278 |
| T2_Transductive_9Subj/P4 | Baseline_3D_EB | root_err_mm | -3.1290 | 25/30 | 0.0001 | 0.0064 |
| T2_Transductive_9Subj/P4 | Baseline_3D_EB | rel_mpjpe_mm | 2.4246 | 5/30 | 0.0001 | 0.0064 |
| T2_Transductive_9Subj/P4 | Baseline_3D_EB | pa_mpjpe_mm | 1.0081 | 9/30 | 0.0246 | 0.9347 |
| T2_Inductive_8Subj/P4 | Z0_ours_v2 | abs_mpjpe_mm | -0.5964 | 18/30 | 0.8770 | 1.0000 |
| T2_Inductive_8Subj/P4 | Z0_ours_v2 | root_err_mm | -1.1539 | 18/30 | 0.7960 | 1.0000 |
| T2_Inductive_8Subj/P4 | Z0_ours_v2 | rel_mpjpe_mm | 2.4241 | 5/30 | 0.0001 | 0.0064 |
| T2_Inductive_8Subj/P4 | Z0_ours_v2 | pa_mpjpe_mm | 1.0189 | 9/30 | 0.0225 | 0.8999 |
| T2_Inductive_8Subj/P4 | Baseline_3D_EB | abs_mpjpe_mm | -1.9142 | 19/30 | 0.0093 | 0.4278 |
| T2_Inductive_8Subj/P4 | Baseline_3D_EB | root_err_mm | -3.1290 | 25/30 | 0.0001 | 0.0064 |
| T2_Inductive_8Subj/P4 | Baseline_3D_EB | rel_mpjpe_mm | 2.4241 | 5/30 | 0.0001 | 0.0064 |
| T2_Inductive_8Subj/P4 | Baseline_3D_EB | pa_mpjpe_mm | 1.0189 | 9/30 | 0.0225 | 0.8999 |
| T1_Dual_ProtoBlend/EB | Z0_ours_v2 | abs_mpjpe_mm | 1.2241 | 18/30 | 0.7433 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Z0_ours_v2 | root_err_mm | 1.9750 | 16/30 | 0.6471 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Z0_ours_v2 | rel_mpjpe_mm | 0.7836 | 10/30 | 0.0507 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Z0_ours_v2 | pa_mpjpe_mm | -0.7866 | 21/30 | 0.0303 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Baseline_3D_EB | abs_mpjpe_mm | -0.0937 | 15/30 | 0.8381 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Baseline_3D_EB | root_err_mm | -0.0000 | 3/30 | 1.0000 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Baseline_3D_EB | rel_mpjpe_mm | 0.7836 | 10/30 | 0.0507 | 1.0000 |
| T1_Dual_ProtoBlend/EB | Baseline_3D_EB | pa_mpjpe_mm | -0.7866 | 21/30 | 0.0303 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Z0_ours_v2 | abs_mpjpe_mm | -1.4204 | 20/30 | 0.7082 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Z0_ours_v2 | root_err_mm | -1.1539 | 18/30 | 0.7960 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Z0_ours_v2 | rel_mpjpe_mm | 0.7836 | 10/30 | 0.0507 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Z0_ours_v2 | pa_mpjpe_mm | -0.7866 | 21/30 | 0.0303 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Baseline_3D_EB | abs_mpjpe_mm | -2.7382 | 23/30 | 0.0004 | 0.0192 |
| T1_Dual_ProtoBlend/GPR | Baseline_3D_EB | root_err_mm | -3.1290 | 25/30 | 0.0001 | 0.0064 |
| T1_Dual_ProtoBlend/GPR | Baseline_3D_EB | rel_mpjpe_mm | 0.7836 | 10/30 | 0.0507 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | Baseline_3D_EB | pa_mpjpe_mm | -0.7866 | 21/30 | 0.0303 | 1.0000 |
| T2_Transductive_9Subj/Dual | Z0_ours_v2 | abs_mpjpe_mm | -1.3978 | 19/30 | 0.7120 | 1.0000 |
| T2_Transductive_9Subj/Dual | Z0_ours_v2 | root_err_mm | -1.1539 | 18/30 | 0.7960 | 1.0000 |
| T2_Transductive_9Subj/Dual | Z0_ours_v2 | rel_mpjpe_mm | 0.8718 | 11/30 | 0.0329 | 1.0000 |
| T2_Transductive_9Subj/Dual | Z0_ours_v2 | pa_mpjpe_mm | -0.6899 | 18/30 | 0.0607 | 1.0000 |
| T2_Transductive_9Subj/Dual | Baseline_3D_EB | abs_mpjpe_mm | -2.7156 | 22/30 | 0.0003 | 0.0150 |
| T2_Transductive_9Subj/Dual | Baseline_3D_EB | root_err_mm | -3.1290 | 25/30 | 0.0001 | 0.0064 |
| T2_Transductive_9Subj/Dual | Baseline_3D_EB | rel_mpjpe_mm | 0.8718 | 11/30 | 0.0329 | 1.0000 |
| T2_Transductive_9Subj/Dual | Baseline_3D_EB | pa_mpjpe_mm | -0.6899 | 18/30 | 0.0607 | 1.0000 |
| T2_Inductive_8Subj/Dual | Z0_ours_v2 | abs_mpjpe_mm | -1.3961 | 19/30 | 0.7124 | 1.0000 |
| T2_Inductive_8Subj/Dual | Z0_ours_v2 | root_err_mm | -1.1539 | 18/30 | 0.7960 | 1.0000 |
| T2_Inductive_8Subj/Dual | Z0_ours_v2 | rel_mpjpe_mm | 0.8789 | 11/30 | 0.0317 | 1.0000 |
| T2_Inductive_8Subj/Dual | Z0_ours_v2 | pa_mpjpe_mm | -0.6765 | 18/30 | 0.0639 | 1.0000 |
| T2_Inductive_8Subj/Dual | Baseline_3D_EB | abs_mpjpe_mm | -2.7139 | 22/30 | 0.0003 | 0.0150 |
| T2_Inductive_8Subj/Dual | Baseline_3D_EB | root_err_mm | -3.1290 | 25/30 | 0.0001 | 0.0064 |
| T2_Inductive_8Subj/Dual | Baseline_3D_EB | rel_mpjpe_mm | 0.8789 | 11/30 | 0.0317 | 1.0000 |
| T2_Inductive_8Subj/Dual | Baseline_3D_EB | pa_mpjpe_mm | -0.6765 | 18/30 | 0.0639 | 1.0000 |

### Controls

| 左 | 右 | 指标 | 差值 | 胜场 | raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| Z1_P4_ZeroShot | Z1_P4_ZeroShot/time_block_shuffle | abs_mpjpe_mm | -0.1757 | 16/30 | 0.5277 | 1.0000 |
| Z1_P4_ZeroShot | Z1_P4_ZeroShot/time_block_shuffle | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| Z1_P4_ZeroShot | Z1_P4_ZeroShot/time_block_shuffle | rel_mpjpe_mm | 0.0196 | 17/30 | 0.9541 | 1.0000 |
| Z1_P4_ZeroShot | Z1_P4_ZeroShot/time_block_shuffle | pa_mpjpe_mm | -0.0881 | 16/30 | 0.7482 | 1.0000 |
| Z1_P4_ZeroShot | Z1_P4_ZeroShot/time_block_shuffle | top1 | 0.0136 | 16/30 | 0.4121 | 1.0000 |
| T1_P4_ProtoBlend/EB | T1_P4_ProtoBlend/EB/calib_label_shuffle | abs_mpjpe_mm | -0.6014 | 24/30 | 0.0001 | 0.0055 |
| T1_P4_ProtoBlend/EB | T1_P4_ProtoBlend/EB/calib_label_shuffle | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| T1_P4_ProtoBlend/EB | T1_P4_ProtoBlend/EB/calib_label_shuffle | rel_mpjpe_mm | -1.1635 | 28/30 | 0.0001 | 0.0055 |
| T1_P4_ProtoBlend/EB | T1_P4_ProtoBlend/EB/calib_label_shuffle | pa_mpjpe_mm | -1.1425 | 29/30 | 0.0001 | 0.0055 |
| T1_P4_ProtoBlend/EB | T1_P4_ProtoBlend/EB/calib_label_shuffle | top1 | 0.0421 | 27/30 | 0.0001 | 0.0055 |
| T1_P4_ProtoBlend/GPR | T1_P4_ProtoBlend/GPR/calib_label_shuffle | abs_mpjpe_mm | -0.6094 | 24/30 | 0.0001 | 0.0055 |
| T1_P4_ProtoBlend/GPR | T1_P4_ProtoBlend/GPR/calib_label_shuffle | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| T1_P4_ProtoBlend/GPR | T1_P4_ProtoBlend/GPR/calib_label_shuffle | rel_mpjpe_mm | -1.1635 | 28/30 | 0.0001 | 0.0055 |
| T1_P4_ProtoBlend/GPR | T1_P4_ProtoBlend/GPR/calib_label_shuffle | pa_mpjpe_mm | -1.1425 | 29/30 | 0.0001 | 0.0055 |
| T1_P4_ProtoBlend/GPR | T1_P4_ProtoBlend/GPR/calib_label_shuffle | top1 | 0.0421 | 27/30 | 0.0001 | 0.0055 |
| T2_Transductive_9Subj/P4 | T2_Transductive_9Subj/P4/calib_label_shuffle | abs_mpjpe_mm | -0.5608 | 22/30 | 0.0001 | 0.0055 |
| T2_Transductive_9Subj/P4 | T2_Transductive_9Subj/P4/calib_label_shuffle | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_9Subj/P4/calib_label_shuffle | rel_mpjpe_mm | -1.1674 | 28/30 | 0.0001 | 0.0055 |
| T2_Transductive_9Subj/P4 | T2_Transductive_9Subj/P4/calib_label_shuffle | pa_mpjpe_mm | -1.2009 | 29/30 | 0.0001 | 0.0055 |
| T2_Transductive_9Subj/P4 | T2_Transductive_9Subj/P4/calib_label_shuffle | top1 | 0.0369 | 26/30 | 0.0001 | 0.0055 |
| T2_Inductive_8Subj/P4 | T2_Inductive_8Subj/P4/calib_label_shuffle | abs_mpjpe_mm | -0.5579 | 22/30 | 0.0001 | 0.0055 |
| T2_Inductive_8Subj/P4 | T2_Inductive_8Subj/P4/calib_label_shuffle | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| T2_Inductive_8Subj/P4 | T2_Inductive_8Subj/P4/calib_label_shuffle | rel_mpjpe_mm | -1.1671 | 28/30 | 0.0001 | 0.0055 |
| T2_Inductive_8Subj/P4 | T2_Inductive_8Subj/P4/calib_label_shuffle | pa_mpjpe_mm | -1.1958 | 29/30 | 0.0001 | 0.0055 |
| T2_Inductive_8Subj/P4 | T2_Inductive_8Subj/P4/calib_label_shuffle | top1 | 0.0373 | 26/30 | 0.0001 | 0.0055 |
| T1_Dual_ProtoBlend/EB | T1_Dual_ProtoBlend/EB/calib_label_shuffle | abs_mpjpe_mm | -0.1794 | 15/30 | 0.0254 | 0.6603 |
| T1_Dual_ProtoBlend/EB | T1_Dual_ProtoBlend/EB/calib_label_shuffle | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| T1_Dual_ProtoBlend/EB | T1_Dual_ProtoBlend/EB/calib_label_shuffle | rel_mpjpe_mm | -0.3964 | 20/30 | 0.0001 | 0.0055 |
| T1_Dual_ProtoBlend/EB | T1_Dual_ProtoBlend/EB/calib_label_shuffle | pa_mpjpe_mm | -0.4205 | 20/30 | 0.0001 | 0.0055 |
| T1_Dual_ProtoBlend/EB | T1_Dual_ProtoBlend/EB/calib_label_shuffle | top1 | 0.0106 | 12/30 | 0.0415 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | T1_Dual_ProtoBlend/GPR/calib_label_shuffle | abs_mpjpe_mm | -0.1837 | 16/30 | 0.0232 | 0.6263 |
| T1_Dual_ProtoBlend/GPR | T1_Dual_ProtoBlend/GPR/calib_label_shuffle | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| T1_Dual_ProtoBlend/GPR | T1_Dual_ProtoBlend/GPR/calib_label_shuffle | rel_mpjpe_mm | -0.3964 | 20/30 | 0.0001 | 0.0055 |
| T1_Dual_ProtoBlend/GPR | T1_Dual_ProtoBlend/GPR/calib_label_shuffle | pa_mpjpe_mm | -0.4205 | 20/30 | 0.0001 | 0.0055 |
| T1_Dual_ProtoBlend/GPR | T1_Dual_ProtoBlend/GPR/calib_label_shuffle | top1 | 0.0106 | 12/30 | 0.0415 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_9Subj/Dual/calib_label_shuffle | abs_mpjpe_mm | -0.4575 | 22/30 | 0.0016 | 0.0464 |
| T2_Transductive_9Subj/Dual | T2_Transductive_9Subj/Dual/calib_label_shuffle | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_9Subj/Dual/calib_label_shuffle | rel_mpjpe_mm | -0.8659 | 27/30 | 0.0001 | 0.0055 |
| T2_Transductive_9Subj/Dual | T2_Transductive_9Subj/Dual/calib_label_shuffle | pa_mpjpe_mm | -0.9554 | 27/30 | 0.0001 | 0.0055 |
| T2_Transductive_9Subj/Dual | T2_Transductive_9Subj/Dual/calib_label_shuffle | top1 | 0.0251 | 26/30 | 0.0002 | 0.0062 |
| T2_Inductive_8Subj/Dual | T2_Inductive_8Subj/Dual/calib_label_shuffle | abs_mpjpe_mm | -0.4543 | 21/30 | 0.0018 | 0.0504 |
| T2_Inductive_8Subj/Dual | T2_Inductive_8Subj/Dual/calib_label_shuffle | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| T2_Inductive_8Subj/Dual | T2_Inductive_8Subj/Dual/calib_label_shuffle | rel_mpjpe_mm | -0.8629 | 27/30 | 0.0001 | 0.0055 |
| T2_Inductive_8Subj/Dual | T2_Inductive_8Subj/Dual/calib_label_shuffle | pa_mpjpe_mm | -0.9521 | 27/30 | 0.0001 | 0.0055 |
| T2_Inductive_8Subj/Dual | T2_Inductive_8Subj/Dual/calib_label_shuffle | top1 | 0.0240 | 24/30 | 0.0002 | 0.0062 |
| T2_Transductive_9Subj/P4 | T2_Transductive_NoBalance/P4 | abs_mpjpe_mm | 0.0019 | 16/30 | 0.7968 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_NoBalance/P4 | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_NoBalance/P4 | rel_mpjpe_mm | 0.0080 | 15/30 | 0.3428 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_NoBalance/P4 | pa_mpjpe_mm | 0.0009 | 13/30 | 0.8908 | 1.0000 |
| T2_Transductive_9Subj/P4 | T2_Transductive_NoBalance/P4 | top1 | -0.0008 | 6/30 | 0.2973 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_NoBalance/Dual | abs_mpjpe_mm | -0.0010 | 19/30 | 0.7465 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_NoBalance/Dual | root_err_mm | 0.0000 | 0/30 | 1.0000 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_NoBalance/Dual | rel_mpjpe_mm | 0.0025 | 16/30 | 0.5396 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_NoBalance/Dual | pa_mpjpe_mm | 0.0015 | 17/30 | 0.6257 | 1.0000 |
| T2_Transductive_9Subj/Dual | T2_Transductive_NoBalance/Dual | top1 | 0.0003 | 7/30 | 0.6655 | 1.0000 |

### Root

| 左 | 右 | 指标 | 差值 | 胜场 | raw p | Holm p |
| --- | --- | --- | --- | --- | --- | --- |
| R_Budget27_3Subj/Ridge | R_Budget27_1Subj/Ridge | root_err_mm | -18.3131 | 30/30 | 0.0001 | 0.0004 |
| R_Budget27_3Subj/GPR_Gated | R_Budget27_1Subj/GPR_Gated | root_err_mm | -11.4159 | 27/30 | 0.0001 | 0.0004 |
| R_Budget27_9Subj/Ridge | R_Budget27_1Subj/Ridge | root_err_mm | -25.9521 | 29/30 | 0.0001 | 0.0004 |
| R_Budget27_9Subj/GPR_Gated | R_Budget27_1Subj/GPR_Gated | root_err_mm | -20.2638 | 27/30 | 0.0001 | 0.0004 |

## 判定

Tier 最差锚点爆炸的操作阈值：相对 EB 或 ours_v2 单锚点 Abs 恶化 >10 mm。

| 门槛 | 判定 |
| --- | --- |
| zero_shot | No-Go |
| oracle | No-Go |
| tier | No-Go |
| root | Go |

源域选参、空间支撑质心秩（>0.001 mm）及实测阶段耗时详见汇总 JSON。

```cmd
python -B -u V4_Stage2B_CleanComplexTF_ProtoAudit\run_stage2b.py --mode full --device cuda
```
