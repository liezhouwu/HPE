# V4 Signal Death Ladder — Pre-Flight 交付

## 验收状态

- 最新测试 **12/12 PASS（1.29 s）**。原 5 项：路径防护、滞后回收、方差恒等式、历史 F7 一致性（最大绝对误差 **0.0**）、训练侧标准化防泄漏；第 6 项：外层/内层切分隔离。其余覆盖帧/段指标、双源房 held 标签投毒、dB 特征回归、dB 解码/de-AGC/历史 F7 输入、Rung 0 训练索引隔离及房间对照。
- 最新 CUDA 冒烟 **38.04 s**：E01/S01–S03，81 段、24,057 个 MAT，打开次数 = 唯一路径数，违规 0。原始幅值有 1,594 个非有限值按规则填补，相位 0 个；特征、训练损失、预测与落盘指标均有限。LORO 用合成数据验证切分和查询标签隔离；未跑真实三房全量。
- 修正 F1 二次 log 和 F4 伪线性复乘；F7/MetaFi++ 的历史输入兼容口径不变。Rung 3 两个新对照已落表，正常臂及洗牌臂均跑 2 epoch × 3 batch 并输出 epoch 指标。`smoke/report.md` 无 `np.str_`。
- 历史目录和已有历史资产只读；未读 E04、旧缓存或 `env_lag4`。未启动正式全量。

## 正式运行（从 gemini 目录，CMD）

```cmd
D:\myapp\anaconda\anaconda_app\envs\pytorch\python.exe -B -u V4_SignalDeathLadder\run_signal_death_ladder.py --mode full --device cuda --workers 8
```

| 阶段 | 本次 CUDA 冒烟 | 全量估算 | 依据 |
|---|---:|---:|---|
| 原始 MAT I/O + 特征 + float32 打包 | 21.77 s | 3–5 分钟 | 81→810 段，受磁盘和缓存影响；全量 CSI 输入保留 0.678 GB。 |
| Step 0 / Rung 0–2 | 3.05 s | 1–2 分钟 | 全量内层折更多、训练矩阵更大且新增 3 折 LORO，非线性外推。 |
| Rung 3 | 13.07 s | 约 4–6 小时 | 两臂各 30 epoch，每轮 1,296 个训练 batch、254 个验证 batch；烟测热态速度与笔记本持续负载均有不确定性。 |

正式全量由用户触发，不套用烟测的 475 s 子进程超时。产物写到 `full/`；`full/progress.json` 记录所处阶段，终端打印 epoch 1、每 5 epoch 和末轮日志。只有 `progress.json` 为 `completed` 且 `metrics_summary.json` 已生成时才是本次正式结果。

## 交付入口

- `feature_audit.md`：历史 F3 / ours_v2 / MetaFi++ 源码口径及 Pre-Flight 修复和实测证据。
- `smoke/report.md` / `smoke/metrics_summary.json` / `smoke/execution.log`：冒烟结果、epoch 指标和耗时。
- `smoke/opened_files_manifest.json`：实际 MAT / GT 文件访问及重读审计。
- `run_signal_death_ladder.py` / `tests/test_signal_death.py`：全流程与测试入口。

## 阶段解耦更新（本轮）

- **21/21 单测通过**，包括三个阶段的合成调度/报告检查及 81 段合成物理流水线。历史 F7 最大绝对误差 **0**；`F7_linear_fixed` 对真实线性幅值的参考最大绝对误差 **7.58e-11**。本轮没有跑真实数据冒烟、全量或 GPU 基准；上方 38.04 s 为此前 Pre-Flight 的实测。
- `--mode full` 不指定 `--stage` 仍等同 `--stage all`：原来的两条 MetaFi++ 臂均训练 30 epoch，与物理阶段合跑。单独阶段不覆盖合跑目录。

仅先执行物理阶段（预计 **4–7 分钟**，从 `gemini` 执行；输出 `full/step0_to_2/`）：

```cmd
D:\myapp\anaconda\anaconda_app\envs\pytorch\python.exe -B -u V4_SignalDeathLadder\run_signal_death_ladder.py --mode full --stage step0_to_2 --device cpu --workers 8
```

按需独立测正常臂 **1 个完整 GPU epoch**，另计固定查询集验证（不保存 checkpoint、不做正式统计、输出 `full/rung3/bench_one_epoch/`）：

```cmd
D:\myapp\anaconda\anaconda_app\envs\pytorch\python.exe -B -u V4_SignalDeathLadder\run_signal_death_ladder.py --mode full --stage rung3 --device cuda --workers 8 --rung3-bench-one-epoch
```

移除基准开关即可正式跑 Rung 3；用 `--rung3-arms normal_only` 跳过洗牌臂，或用 `--rung3-arms both`（默认）保留洗牌臂。正式路径分别为 `full/rung3/normal_only/` 与 `full/rung3/both/`。全量独立 Rung 3 读取的不同 MAT 数为 `648×64 + 162×50 = 49,572`；其余模式仍通过相应阶段的读取范围和完整性门控。

