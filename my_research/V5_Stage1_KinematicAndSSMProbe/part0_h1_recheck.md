# H1 归档复核

读取 `D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini/V4_H1_LagLinearDynAudit` 下的已保存指标。逐段 CSV 字段为 `mode, window, room, subject, action, best_lag, d_root_err_mm`。逐段最优 lag 与 JSON 一致。

## Lag 聚合

| 幅值 / 房间 | 静态 lag=0 | 大动态 lag=0 | 大动态众数 | 受试者最优 lag 中位数 | 房均 0−(−4) mm |
|---|---:|---:|---:|---:|---:|
| legacy_db / E01 | 100.0% | 5.0% | [-4] | -4 | 5.846 |
| legacy_db / E02 | 100.0% | 5.0% | [-4, -2] | -4 | 4.725 |
| legacy_db / E03 | 100.0% | 10.0% | [-5, -4] | -4 | 5.547 |
| linear_amp / E01 | 100.0% | 3.3% | [-3] | -4 | 8.204 |
| linear_amp / E02 | 100.0% | 11.7% | [-3] | -4 | 4.191 |
| linear_amp / E03 | 100.0% | 8.3% | [-4] | -3 | 4.424 |

逐段众数先对每段取误差最小的 lag。受试者指标先对同一受试者的动作误差逐 lag 求均值，再取最小值。两种统计可以同时出现众数 0 和中位数 −4。源码对完全相同的误差优先取绝对值较小的 lag，但逐段归档只保存最小点，无法判断静态段有多少平局，也无法计算逐段锐度、速度前半筛选或逐段双峰。CSV 提供分组频数及房间平均曲线的锐度代理。

## C1 轴向误差

| 房间 | C1 X RMSE mm | X R² | Y R² | Z R² |
|---|---:|---:|---:|---:|
| E01 | 80.236 | -0.0065 | 0.0249 | 0.0040 |
| E02 | 74.380 | -0.0523 | 0.0169 | 0.0104 |
| E03 | 80.965 | -0.0338 | 0.0138 | 0.0144 |
| all | 78.582 | -0.0295 | 0.0185 | 0.0099 |

各房 X 轴 R² 均为负。归档缺少预测与真值的 Pearson r，表中标记 `missing_in_json`。R² 无法区分极性翻转与近零相关。Module 2 的 CPU dRoot 代理可提供分房相关性，历史 C1 的极性仍需要其原始预测。

## H1 文件清单

- `DELIVERY.md`
- `config.py`
- `features.py`
- `h1_audit.md`
- `lag_probe.py`
- `metrics.py`
- `neural.py`
- `run_h1_audit.py`
- `full\RESULTS_BRIEF.md`
- `full\h1_audit.md`
- `full\lag_distribution.svg`
- `full\metrics_summary.json`
- `full\opened_files_manifest.json`
- `full\partA_lag_gap16.svg`
- `full\partA_lag_sweep.csv`
- `full\partA_per_clip_lag.csv`
- `full\partA_per_subject_lag.csv`
- `full\partB_paired_holm.csv`
- `full\partB_results.csv`
- `full\partC_paired_holm.csv`
- `full\partC_results.csv`
- `full\progress.json`
- `full\report.md`
- `smoke\execution.log`
- `smoke\h1_audit.md`
- `smoke\lag_distribution.svg`
- `smoke\metrics_summary.json`
- `smoke\opened_files_manifest.json`
- `smoke\partA_lag_gap16.svg`
- `smoke\partA_lag_sweep.csv`
- `smoke\partA_per_clip_lag.csv`
- `smoke\partA_per_subject_lag.csv`
- `smoke\partB_paired_holm.csv`
- `smoke\partB_results.csv`
- `smoke\partC_paired_holm.csv`
- `smoke\partC_results.csv`
- `smoke\progress.json`
- `smoke\report.md`
- `tests\test_h1.py`
