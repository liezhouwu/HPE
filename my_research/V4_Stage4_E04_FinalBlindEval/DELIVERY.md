# Stage 4 — E04 预注册盲测交付

## 准入与冻结

Stage 3 的 `no_safe_candidate` 保留原样，运行时核对其 SHA-256。`e04_preregistered_config.json` 是独立的 Stage 4 预注册；授权仅对 E04 T0_Raw 的 +10 mm 硬门槛豁免，报告仍披露每个方法的配对尾部。配置与 `e04_source_eb.json` 在读取 E04 前冻结并校验哈希。

- GPR：length=1.5、noise=0.3、beta=3.0；Ridge：alpha=100000；Nyström：600 landmarks、alpha=10、length=1.5。无时序后处理、无 E04 调参。
- EB：用 E01–E03 全部 810 段的 GT–ours_v2 OOF 骨盆均值估计偏移先验；用 30 个按房间去中心的受试者 GT 骨盆均值计算联合方差（df=27），标定噪声按实际支持人数 K 缩放为 variance / K。
- F3：直接调用 Probe F 的 `read_recording` / `spatial`，沿用原版 31 包窗口；仅新建原始 CSI 派生的 `cache/f3_E04.npz`。它包含顺序校验后的 270 段 F3 与 GT。未使用旧 CSI 缓存或修改历史产物。

## 验收

| 验收项目 | 实测 |
|---|---|
| pytest | 6 项通过，4.71 秒 |
| ours_v2 回放 | 353.178716 / 326.644727 / 114.709136 / 97.514139 mm，最大偏差 0.000284 mm |
| const_sentinel 回放 | Abs 357.574872 mm，四指标及分轴复核最大偏差 0.000345 mm |
| CPU 冒烟 | 58.80 秒，其中原始 F3 提取、校验及写缓存约 54.54 秒；限时 480 秒以内 |
| 冒烟覆盖 | 19 个方法，S31 / S32 两名查询受试者，预算重复 R=2，另含 243 段诊断上限；70 行逐试验、38 行逐受试者结果 |

冒烟会为历史回放和合法支持集加载完整 E04 缓存，但只在两名查询受试者上评估标定，不输出正式 N=10 p 值。没有启动 `--mode full`。

## 文件清单

| 文件 | 职责 |
|---|---|
| `e04_preregistered_config.json` / `e04_source_eb.json` | 独立冻结参数、豁免范围和只用源房估计的 EB 数值 |
| `config.py` | 预注册哈希、路径防护、数据准入与输出边界 |
| `e04_data_and_f3.py` | Step 21/22 只读回放和 F3 缓存 |
| `exact_stats.py` | 1024 次完整枚举、16 项配对同族 Holm |
| `run_e04_blind_eval.py` | 19 个方法、尾部审计和报告入口 |
| `tests/test_e04_blind.py` | 隔离、回放、冻结、精确推断及洗牌测试 |

## 正式运行（CMD，从 gemini 目录）

```cmd
D:\myapp\anaconda\anaconda_app\envs\pytorch\python.exe -B -u V4_Stage4_E04_FinalBlindEval\run_e04_blind_eval.py --mode full --device cpu --workers 8
```

复用已构建的 F3 缓存，按冒烟粗估 **20–60 秒**，不是实测全量时间。正式输出在 `full/`：`report.md`、`metrics_summary.json`、`per_subject_e04.csv`、`calibration_trials_e04.csv` 和 `completed.json`。正式完成后入口不会覆盖已有结果。
