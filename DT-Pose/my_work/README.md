# DT-Pose · MMFi P3 Cross-Scene

## 官方配方复现（100 + 50 轮）

在已激活的 PyTorch 环境中，从 `benchmark_research` 执行以下一行。第一次从头跑；同一命令重跑会从各阶段最近一个完整 epoch 自动接着跑，并跳过已完成的阶段。

```powershell
python -B -u DT-Pose/my_work/run_official_p3.py
```

- 配置见 [`official_p3.json`](official_p3.json)。数据地址为 `D:/OUC/summer_vocation/dataset/my_dataset`。训练遵循官方 P3 `cross_scene_split`，使用 E01–E03/S01–S30 全部 810 段录像；两个训练阶段都从原始 MAT 复用官方的逐帧归一化顺序，每段用前 296 帧作锚点，E04 不参与训练。
- 预训练为 FP32、100 轮、10 轮 warmup；80% 掩码、256 对/micro-batch、16 次梯度求和后更新（有效 batch 4096），累积跨 epoch，不在轮末补步。AdamW 学习率按公开代码从 `1.5e-4` 缩放到 `0.0024` 再调度，保留其 warmup/余弦公式和 InfoNCE 源码中的 `epoch / 400`。每轮约 936 个 micro-batch，100 轮为 5,850 次 AdamW 更新。
- 源姿态是 FP32、50 轮、冻结 encoder、batch 32、全局 shuffle 与 `drop_last`、MPJPE 损失和官方 SGD（`lr=1e-3, weight_decay=0.01`）。官方 P3 的 E04 验证选模不适用于本项目，改为固定最后一轮；`best.pt` 仅为项目评估兼容文件名，实际为第 50 轮，不表示在 E04 上挑选过。省略官方的中途目标验证和大体积 feature dump。
- 输出独立保存在 `official_p3_run/`。断点按 epoch 原子保存，含累积但未更新的梯度、跨轮 micro-batch 计数、优化器、调度器和 RNG。中断于轮中时会重跑本轮；此前实验的断点不能混用。禁止同时打开第二个相同训练进程。

训练结束后按原有三档评估。S31 微调仍沿用本项目定义，可用 `--adapt-shot` 指定档位，并在两条 S31 命令中传同一值；不指定时为 `full`。三档结果均保留逐受试者和整体 MPJPE/PA-MPJPE。

```powershell
python -B -u DT-Pose/my_work/run_official_p3.py predict-e04-all
python -B -u DT-Pose/my_work/run_official_p3.py predict-zero-label
python -B -u DT-Pose/my_work/run_official_p3.py adapt-s31
python -B -u DT-Pose/my_work/run_official_p3.py predict-s31-adapt
```

最小验证命令：`python -B -u DT-Pose/my_work/run_official_p3.py smoke`。真实的 256 对 FP32 micro-batch 已接近本机 8 GiB 显存上限，正式启动前请关闭其他占用 GPU 的程序。预训练与姿态的正式命令不自动执行 E04 评估。

## 可选加速：源域缓存与 TF32

```powershell
python -B -u DT-Pose/my_work/run_official_p3.py build-source-cache
python -B -u DT-Pose/my_work/run_official_p3.py --source-cache --tf32
```

源域缓存按当前 MAT 读取逻辑先归一化再转 FP32，保存在 `source_mat_cache_v1/`；只包含 E01–E03 的 CSI，不包含姿态标签。构建中断后可重跑第一行；如果原始数据内容已更换，需要重建缓存。不加 `--source-cache` 就继续读原始 MAT；该选项不影响同一精度跑次的续训。共享缓存不变，S31 微调和 E04 评估仍走原有数据路径。

`--tf32` 仅降低预训练和源域姿态训练中 FP32 CUDA 矩阵乘法的内部精度；它不启用混合精度，不更改缓存、参数和梯度的存储类型。该试验的训练、断点与评估输出独立放在 `official_p3_tf32_run/`，用相同命令续训。评估 TF32 跑次时给各评估命令加 `--tf32` 选中对应权重；推理和 S31 微调保留原设置。

## FP16 预训练 + TF32 姿态训练

```powershell
python -B -u DT-Pose/my_work/run_official_p3.py --source-cache --fp16-pretrain
```

此命令先以 FP16 混合精度预训练 100 轮，再以 TF32 训练源域姿态 50 轮。预训练保留 FP32 权重、优化器状态及损失输入，使用动态梯度缩放；每 16 个 micro-batch 尝试更新一次。轮末打印累计跳过更新次数 `overflow_skips` 和当前 `loss_scale`。断点额外保存梯度缩放状态，与尚未更新的梯度一同恢复。

该模式独立写入 `official_p3_fp16_pretrain_run/`，同一命令用于续训。原 FP32 和 TF32 跑次保持各自的命令与输出目录，断点不混用。预测或 S31 微调命令使用 `--fp16-pretrain` 选中本跑次；该选项只改变训练阶段的精度，不改变三档评估和微调设置。

### 对齐官方每轮采样器行为（新跑次）

使用 `--exhaust-loader` 时，预训练和姿态训练都完整迭代 DataLoader 到结束，并保留 `drop_last=True`。这与正式复制版旧跑次的截断行为不同：每轮更新数相同，但第二轮起的样本顺序不同。新开 FP16 预训练 + TF32 姿态的示例（同一条命令负责两阶段与续训）：

```powershell
python -B -u DT-Pose/my_work/run_official_p3.py --source-cache --fp16-pretrain --exhaust-loader
```

新跑次使用 `official_p3_fp16_pretrain_run_exhaust/`，预测或 S31 微调时也传 `--fp16-pretrain --exhaust-loader`。历史跑次仍用原命令，不会被改写或切换采样策略；两种模式不混用断点。此选项对齐采样器行为，并不表示已验证该变化会降低 E04 误差。

## 既有 MetaFi++ 对齐实验

复用 `MetaFi++/my_work/reproduce_metafi_pp.py` 的 `source_split`、`segment_frame_indices`、序列索引与批采样器。CSI 从 `csi_cache/official_frames_v1` 读取，不重新预处理；每帧为 `[3,114,10]`。输入、标签与预测保留 MMFi 帧号和原始 XYZ 坐标约定。

| 阶段或评估档 | 数据 | 用途 |
|---|---|---|
| 源域预训练及姿态训练 | E01–E03 中按种子抽出的源训练受试者，A01–A27 | 默认 seed 42 / `full`，24 人 / 648 段。姿态训练按 `source_train_shot` 取帧；自监督预训练使用相同锚点和同段下一帧，不读姿态标签。`full` 的最后一帧只用于构成相邻对，不作为锚点。 |
| 源域验证 | E01–E03 中剩余受试者，A01–A27 的全部 297 帧 | 默认 6 人 / 162 段。仅按源验证 MPJPE 最低值保存 `best.pt`。 |
| `e04_all` | E04 S31–S40，270 段 | 用源域 `best.pt` 评估。 |
| `zero_label` | E04 S32–S40，243 段 | 用同一源域 `best.pt` 评估；训练与选模不接触 E04。 |
| `s31_adapt` | 仅用 E04/S31 的 27 段微调；测试 E04 S32–S40 的 243 段 | 从源域 `best.pt` 初始化，仅更新姿态 prompt 和解码头。微调轮数预先指定，使用最后一轮，不用目标测试受试者选模。 |

源域侧与 S31 均支持 `4shot / 8shot / 16shot / 32shot / 64shot / full`。前五档每动作等分时间段并取中点，`full` 为 297 帧。测试均使用全帧。E04 推理阶段仅加载 CSI，写出预测后才由共享评估脚本读取该档测试标签并评分。

## 方法与配置

`dtpose_model.py` 基于 `official_code` 的 MMFi 模型（commit `2fbbef2`），保留 4 层 MAE 编码器、2 层重建解码器、时序对比投影头和姿态 Prompt/GCN/Transformer 结构。修复官方姿态 forward 中不存在的 `feature.device` 引用，邻接矩阵随模型设备迁移。姿态训练和微调均冻结预训练编码器，优化 MPJPE；为兼容 MetaFi++ 日志，`mse` / `train_mse` 仍记录单独计算的坐标 MSE。

当前默认：80% 掩码、预训练 50 轮 / 5 轮 warmup / AdamW / batch 256, pose decoder 30 epochs / SGD / batch 32。预训练完成 warmup 后接余弦衰减；InfoNCE 权重从首轮的 `1e-4` 线性上升到最后一轮的 `1e-2`。官方公开 YAML 的预训练有效 batch 为 4096；这里默认用论文的 batch 256。若显存不足，可在新跑次中降低 `pretrain_micro_batch`（需整除 `pretrain_batch_size`）；会做梯度累积，但 InfoNCE 的负样本范围也随 microbatch 缩小。S31 默认 `full`、5 轮、学习率 `1e-4`，与 MetaFi++ 工作区默认值一致。

## 用法

从 `benchmark_research` 运行。当前工作区已在 `.deps` 放置运行所需的 `timm` 和 `einops`；只在需要重建时执行依赖安装行（以已有 PyTorch/CUDA 环境为基础）。切换跑次时，后续所有阶段传相同的 `--seed`、`--source-train-shot`，微调和其预测传相同的 `--adapt-shot`。其余配置可通过 `--config` 指向 JSON 覆盖。

```powershell
conda run -n pytorch python -m pip install --no-deps -r DT-Pose/my_work/requirements.txt --target DT-Pose/my_work/.deps
conda run -n pytorch python DT-Pose/my_work/reproduce_dt_pose.py --smoke-test

# 以下命令由操作者按需运行，不属于最小验证。
conda run -n pytorch python DT-Pose/my_work/reproduce_dt_pose.py --pretrain
conda run -n pytorch python DT-Pose/my_work/reproduce_dt_pose.py --train
conda run -n pytorch python DT-Pose/my_work/reproduce_dt_pose.py --predict-e04-all
conda run -n pytorch python DT-Pose/my_work/reproduce_dt_pose.py --predict-zero-label
conda run -n pytorch python DT-Pose/my_work/reproduce_dt_pose.py --adapt-s31
conda run -n pytorch python DT-Pose/my_work/reproduce_dt_pose.py --predict-s31-adapt
```

### 断点与输出

- 各阶段有独立 `last.pt`，按 epoch 原子保存模型、优化器、适用的调度器/AMP 状态、随机状态、日志记录与最佳源验证记录。重跑原阶段命令并追加 `--resume`；配置须匹配。可加 `--stop-after-epoch N` 在指定轮次正常停下而不改变训练计划。若中断于轮次中间，从最近已保存轮次之后重做，不承诺 CUDA 混合精度逐位一致。
- 断点位于 `checkpoints/seed_<seed>/<source_train_shot>/`：预训练在 `pretrain/`、源姿态训练在当前目录、微调在 `adapt_<adapt_shot>/`。验证日志为 `source_validation.csv`，耗时为 `training_time.json`；其格式及屏幕上 `phase=train/val/val_done` 进度行与 MetaFi++ 对齐。
- `manifests/<source_train_shot>/source_seed_<seed>.json` 保存和 MetaFi++ 相同结构的源 split/采样清单。
- `results/<source_train_shot>/` 使用 MetaFi++ 命名：`e04_all_seed_<seed>`、`zero_label_seed_<seed>`、`s31_adapt_<adapt_shot>_seed_<seed>`。每档写 `.npz`（`predictions` 和 `metadata`）及共享 `evaluate/evaluate_predictions.py` 生成的 `.csv`，含逐段、逐受试者、总体 MPJPE / PA-MPJPE（mm）。
- 默认配置的结果目录为 `results/full/`，文件基名为 `e04_all_seed_42`、`zero_label_seed_42`、`s31_adapt_full_seed_42`。

`--smoke-test` 先核对真实缓存、数据划分和六档采样，再在临时目录中为每阶段做每轮一个 batch 的两轮验证，测试续训与冻结参数，并为每档预测一个完整动作以检查导出。临时模型和指标不会写进正式结果目录。

### 修正版：种子 43、44 与双选模评估

在 `benchmark_research` 的 PyTorch/CUDA 环境中运行：

```powershell
python -B -u DT-Pose/my_work/run_official_p3_seeds.py --seeds 43 44
```

每个种子依次执行 100 轮 FP16 预训练（warmup 10、micro-batch 256、每 16 批累计一次更新）、50 轮 TF32 姿态训练、双选模与评估。训练用 E01–E03 全源、缓存输入和完整 DataLoader 迭代，两个阶段均 `workers=0`。全局种子 43/44 对应内部初始化及采样种子 1/2（延续 seed 42 对应 0 的约定）。中断后重跑相同命令，从已保存轮次续训；两种选模各自续训 S31 微调。已有 seed 42 跑次不变。

两支均在 50 个姿态候选中按 MPJPE 选模。`source_selected` 仅看 E01–E03 各录像第 297 帧；该帧不是姿态监督锚点，但与训练共享录像和受试者，不是独立受试者验证。`e04_selected` 用 E04 全量标签事后选模，因此其三档均是诊断结果；其中 `zero_label` 只表示未用目标标签做梯度更新，不能当作严格零标签成绩。两支分别保存 E04 全量、S32–S40 无微调、S31 微调后测 S32–S40。微调默认使用 S31 全量标签，可通过 `--adapt-shot` 选 MetaFi++ 的档位。

每个种子输出到 `official_p3_multiseed_exhaust/seed_<seed>/`，由 `summary_seed_<seed>_adapt_full.csv` 汇总六条结果。分支 `source_selected/`、`e04_selected/` 分别保存评估权重、逐录像/逐受试者/总体指标和预测文件；文件名包含选模方式与种子，例如 `e04_all_source_selected_seed_43.csv`。可加 `--smoke` 在临时目录验证端到端流程。
