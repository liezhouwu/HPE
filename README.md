# HPE Benchmark Research

本仓库整理 WiFi 感知人体姿态估计相关的复现实验、基准代码和研究资料。内容来自本地 `benchmark_research` 目录，上传时保留代码、配置、论文和说明文档，并忽略本地生成的模型权重、检查点、缓存、日志、结果数组和可视化产物。

## 目录说明

| 目录 | 内容 |
| --- | --- |
| [`benchmark`](benchmark) | MMFi 数据集上的训练、验证、评估脚本，以及模型定义和实验配置。 |
| [`csi_cache`](csi_cache) | CSI 数据缓存构建工具、缓存配置和相关使用说明。实际缓存数据不上传。 |
| [`Denoising Autoencoder and CNN With Dynamic Subcarrier Attention`](Denoising%20Autoencoder%20and%20CNN%20With%20Dynamic%20Subcarrier%20Attention) | 基于去噪自编码器和动态子载波注意力 CNN 的 WiFi 人体姿态估计论文资料与复现实验。 |
| [`DT-Pose`](DT-Pose) | DT-Pose 方法的论文资料、官方代码和复现实验代码。 |
| [`evaluate`](evaluate) | 预测结果评估、指标计算和评估测试脚本。 |
| [`GraphPose-Fi`](GraphPose-Fi) | 基于图结构的 WiFi 三维人体姿态估计论文资料、官方代码和复现实验。 |
| [`HPE-Li++`](HPE-Li%2B%2B) | HPE-Li++ 方法的论文资料、官方代码和复现实验。 |
| [`MetaFi++`](MetaFi%2B%2B) | MetaFi++ 方法的论文资料、官方代码和复现实验代码。 |
| [`RePos`](RePos) | RePos 方法的论文资料和复现实验记录。 |
| [`X-Fi`](X-Fi) | X-Fi 方法的论文资料、官方代码、实验代码和多模态人体感知相关资料。 |
| [`history`](history) | HPE 仓库在本次整理前已有的文件归档。原有 README 已按整理要求移除。 |

## 文件管理

模型权重、检查点、缓存数组、实验结果目录、日志、CSV 结果和可视化 GIF 默认通过根目录 `.gitignore` 忽略。这些内容保留在本地 `benchmark_research` 目录中，不会因本次上传操作被删除。

## 说明

本仓库不包含 `benchmark_research/my_method`。该目录继续保留在本地工作区。
