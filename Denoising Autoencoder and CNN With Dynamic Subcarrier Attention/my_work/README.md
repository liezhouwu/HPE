# Denoising Autoencoder and CNN With Dynamic Subcarrier Attention

论文为 Nguyen 等，IEEE Internet of Things Journal 12(11), 17066–17079，DOI `10.1109/JIOT.2025.3535156`。本实现使用 MMFi WiFi CSI 幅值 `[3,114,10]` 预测同帧的 17 个 XYZ 关节。每段为 297 帧，P3 使用 A01–A27。

## 实验口径

默认 `seed=44`，对 E01–E03 的 30 位受试者执行与 MetaFi++ 相同的确定性 24/6 训练与验证划分。源 Denoiser 以源验证重建 MSE 选模，源 Estimator 以源验证 MPJPE 选模。默认每段使用全部 297 帧。对齐当前 MetaFi++ 的训练帧预算时，可从新实验开始把 `source_train_shot` 设为 `64shot`，使用相同的分段中心取帧。验证和测试均使用整段。

| 设置 | 模型 | 测试集 | 段数 |
| --- | --- | --- | ---: |
| `e04_all` | 源验证最优 | E04/S31–S40 | 270 |
| `zero_label` | 同一源验证最优 | E04/S32–S40 | 243 |
| `s31_adapt` | 从源最优出发，用 E04/S31 的 27 段标注定轮数微调 Estimator，取最后一轮 | E04/S32–S40 | 243 |

测试推理数据集只读取 CSI。测试标注由 `evaluate/evaluate_predictions.py` 在预测归档写完后读取。指标使用项目的 `evaluate/mmfi_evaluation.py`，沿用 MMFi XYZ 坐标和毫米单位。各受试者及总体指标按帧数加权汇总。

## 论文对应与实现选择

- **Fig. 4–5、Table IV P3**。两组 `Conv2d→BN→ReLU→MaxPool` 编码，通道为 22、151，卷积核和池化窗口分别为 3、2。按 Fig. 5 的顺序用卷积与上采样还原 `[3,114,10]`，以 MSE 重建干净 CSI。RMSprop 初始学习率 `0.0002`、动量 `0.5`，第 46 轮起按式 (5) 乘 `exp(-0.1)`。第二阶段保留编码器，冻结其权重和 BN 统计量。
- **Fig. 6、式 (6)–(10)、Table V P3**。沿包维平均，经过两个 Conv1d 计算注意力，按温度 Softmax 得到每样本的基核权重。加权后的卷积核用于 Conv2d，随后是 BN、ReLU、池化和姿态 FC 头。姿态 MSE 用 Adam 优化。论文将注意力描述为逐子载波标量，Table V 的基核数与输入子载波数不同。本实现令第二个 Conv1d 在子载波轴上投影到 `K` 个基核 logits。第一层注意力通道取 `max(4, C // 4)`。卷积采用保形补零，边界池化使用 `ceil_mode`，解码采用对齐两个编码尺度的最近邻上采样。FC 隐藏层使用 ReLU 和表中 dropout。以上为论文细节未完全披露处的实现选择。
- **`denoised`** 为本项目默认对照配置。它用 Table IV 的 P3 去噪自编码器做噪声重建预训练，并结合 Table V 的 P3 Original 单层 Estimator（44 个基核、温度 33、隐藏维度 128）在原始预处理 CSI 上训练和评估姿态。此组合是为本项目三档对比设定的。
- **`original`** 按论文原始数据对比口径直接训练 Estimator，原始 `[3,114,10]` CSI 直入 SDy-CNN。**`noisy30`** 使用 Table IV 和 Table V 的 P3 30% 噪声列，包含冻结编码器和三层 SDy-CNN（223 个基核、温度 30、隐藏维度 64）。噪声采用 `x + 0.30 * N(0,1)`，施加在项目 min-max 预处理后，保留扰动值。每个测试动作使用固定噪声种子，使三档的重叠动作使用相同扰动。两种带 Denoiser 的配置均使用相同的 AE 噪声预训练方式。
- 使用论文给出的贝叶斯优化结果作为固定超参数。共享缓存沿用 MetaFi++ 的逐帧 min-max 与缺失值填充方式。源划分、校验频率、S31 微调的 50 轮与 `0.0001` 学习率由本项目指定或继承自 MetaFi++。论文 Table VIII 的 P3/S3 Original 为 MPJPE `310.42` / PA-MPJPE `91.29` mm，30% 噪声为 `312.13` / `94.16` mm，属于论文报告值。

## 运行

在本 `my_work` 目录中使用已有 `pytorch` 环境运行。`config.json` 保存默认参数。可通过 `--config` 读取覆盖配置，或用 `--profile`、`--seed`、`--device`、`--dataset-root` 覆盖对应值。

```powershell
conda run -n pytorch python reproduce_sdy_cnn.py --smoke-test
conda run -n pytorch python reproduce_sdy_cnn.py --build-cache
```

`--smoke-test` 默认用 CPU，在真实数据上以每个微型 epoch 一个两帧 batch 验证 AE、姿态反向、S31 冻结约束和断点恢复，并用一个完整动作检查 NPZ 和共享评估输出。临时产物随测试结束清理。`--build-cache` 复用有效的共享 CSI 缓存，缺项补到 `my_work/cache/`，只处理 CSI。加载时依次查本地缓存、共享缓存、原始文件。若切换到不同版本的数据源，可在该实验配置中将 `shared_cache_root` 设为 `null`，并使用和数据源匹配的本地缓存。

正式实验入口按下面顺序运行。`original` 配置直接从 `--train` 开始；同一实验的各命令使用相同 `--profile` 和 `--seed`。

```powershell
conda run -n pytorch python reproduce_sdy_cnn.py --train-denoiser
conda run -n pytorch python reproduce_sdy_cnn.py --train
conda run -n pytorch python reproduce_sdy_cnn.py --predict-e04-all
conda run -n pytorch python reproduce_sdy_cnn.py --predict-zero-label
conda run -n pytorch python reproduce_sdy_cnn.py --adapt-s31
conda run -n pytorch python reproduce_sdy_cnn.py --predict-s31-adapt
```

任一训练阶段有已保存的 epoch 后，可以在对应命令末尾加 `--resume`。各阶段的 `last.pt` 保存模型、优化器、调度器（AE）、AMP 状态、随机数状态、选模状态和日志历史。恢复从最近完成的 epoch 的下一轮开始。正在执行的 epoch 在中断后重新运行。训练日志沿用 MetaFi++ 的 `seed=… epoch=… phase=…` 格式、`source_validation.csv` 和 `training_time.json`。源划分写入 `manifests/source_seed_<seed>.json`。其他配置的检查点和结果各自放在 `original/` 或 `noisy30/` 子目录。

默认结果保存在 `results/e04_all_seed_44.{npz,csv}`、`results/zero_label_seed_44.{npz,csv}` 和 `results/s31_adapt_full_seed_44.{npz,csv}`。沿用 MetaFi++ 的 `predictions`、`metadata` 字段和 `sequence`、`subject`、`overall` CSV 行结构。
