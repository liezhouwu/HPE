# Stage 1 交付

[报告](report.md) · [Part 0](../part0_h1_recheck.md) · [读取清单](opened_files_manifest.json) · [裁决](decision.json)

81 段 / 24,057 MAT。墙钟 101.5 s，进程 CPU 250.6 s，峰值工作集 1025 MiB。
Full 估算墙钟 1558–2918 s，CPU 3037–4363 s，峰值工作集约 2423–2935 MiB。
提取和 Module 1 按录像数量 ×10 外推。Module 2 按折数和训练集尺寸外推，包含 RBF 特征分解开销的不确定性。

人工启动 PowerShell 命令。输出写入 `full/`。

```powershell
& 'D:/myapp/anaconda/anaconda_app/envs/pytorch/python.exe' -B 'D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini/V5_Stage1_KinematicAndSSMProbe/run_stage1.py' --mode full --data-root 'D:/OUC/summer_vocation/dataset/my_dataset' --h1-dir 'D:/OUC/summer_vocation/dataset/try3/benchmark_research/gemini/V4_H1_LagLinearDynAudit' --workers 4
```
