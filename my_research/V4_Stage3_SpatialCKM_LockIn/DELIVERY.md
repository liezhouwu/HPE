# V4 Stage 3：交付与复现

## 验收状态

- `pytest -q -p no:cacheprovider tests/test_stage3.py`：**14 passed（19.03 s）**。包括作用域守卫、30 人全部标定组合、源房路由与超参选取隔离、置换对照、符号翻转/Holm、GPR 均值一致性和历史回放。
- CUDA 冒烟：E01 的 S01/S02、每预算 R=2、原生幅值 CNN 2 epochs。首次训练从空检查点完成约 **16.9 s**；最终代码重跑（恢复已完成的 2 epoch 检查点）约 **18.4 s**。冒烟阶段只为验证代码链路，不做三房选参或 N=30 推断。
- 历史重放：ours_v2 四指标最大偏差 **0.000428 mm**；1×27 GPR Root 总体/E03 **179.779419 / 206.370621**；9×3 GPR **159.515671 / 179.032211**；A3 K=9 Root **154.533737 / 178.855148**。各项偏差均 <0.001 mm。Nyström 的 Root 也通过独立 30 折回放单测。
- 未启动全量训练，未读取 E04、S31–S40 或禁止的旧缓存；所有新写入均在当前目录。冒烟锁型文件明确不可用于目标房评估。

## 核心代码

| 文件 | 职责 |
|---|---|
| `config.py` / `data_reuse.py` | 固定路径与读写守卫、E01–E03 资产重建与历史数值门控 |
| `spatial_ckm_eval.py` | 5 个预算、Ridge / 门控 GPR、配对 EB、243 段 Nyström、四指标和单折尾部 |
| `temporal_shrinkage.py` | T0–T3、外折内部两源房重建与选参、帧/标签置换 |
| `k9_tf105_oracle.py` | K=9 复用 `geo_proto_e2e` 的模型、训练函数及几何中位数原型 |
| `stats_utils.py` / `run_stage3.py` | 双侧配对统计、分族 Holm、总入口和报告 |

历史模型的真实输入是 `spec2d-v1` 的 5×24×50 原生幅值时频谱；TF105 是独立的 105 维统计支路。Oracle 用单种子 42 训练历史 `freqtime_mix` / `geo_proto_e2e` 的 101,216 参数成员，复用原 AdamW、增广、几何损失和 CosineAnnealingLR；每折仅替换拟合受试者和相对姿态原型。模型训练与 CNN 单支路的温度/门控参数取自对应房间原先的「另外两房」日志，不用查询人标签选参。

时序正式结果对每个留出房重新使用其**内部的两个源房**互验轨迹，而不是借用曾用当前留出房做训练的其它外折预测。未来房间用的单一固定配方与上述嵌套评估分开，并对实际固定配方重做 E03 单折安全审计；如果没有通过的候选，锁型状态为 `no_safe_candidate`。

## 运行命令（从 gemini 目录）

```cmd
cd /d D:\OUC\summer_vocation\dataset\try3\benchmark_research\gemini
D:\myapp\anaconda\anaconda_app\envs\pytorch\python.exe -B -u V4_Stage3_SpatialCKM_LockIn\run_stage3.py --mode full --device cuda
```

不设壁钟超时。按本机短跑粗估约 **15–35 分钟**，主要开销为 30 折 × 80 epoch；这个区间不是实际全量用时。K=9 检查点按 epoch 保存，若中断，使用相同命令可恢复 CNN 训练，空间和时序评估会重算。

`smoke/` 与 `full/` 隔离。全量目录将包含 `report.md`、`metrics_summary.json`、`frozen_lockin_config.json`、`per_subject.csv`、`calibration_trials.csv` 和 `k9_predictions.npz`。未完成全量之前不要拿冒烟数字做性能结论。
