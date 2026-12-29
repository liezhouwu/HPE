# V4 H1 — 交付与正式运行

## 验收

- Pytest **6/6**：路径防护及合法 `frame040.mat` 回归、所有规定 lag 的包隔离及 −4/128 包边界、53 dB 线性 FFT / −Inf / 无效相位处理、源域 scaler 与时序反制、BN/IN 禁用、历史原生窗口频谱逐值一致（最大误差 0）。
- CUDA 冒烟整流程 **214.44 s**（worker 上限 475 s）。E01–E03 前 2 人/房，6 人 162 段；直接读取 **48,114 / 48,114** MAT、162 GT，重复打开 0、路径违规 0，Part A 实际包交集 0。提取 **188.55 s**，A **9.91 s**，B **9.33 s**，C **3.50 s**。内存中的五组 float32 谱张量约 **19.44 MB**，未落盘频谱缓存。A/B/C 分别导出 48/42/54 项配对检验；烟测样本数不足作 H1 判定。
- 冒烟 B0 的 Top-1 **14.20%** / Rel **114.214 mm**，与历史的 27.90% / 112.111 mm 不同；冒烟少了 78 轮、2 个 refit 成员，且每房只有 2 人，不能当作历史复现。C 的单段动态几何中位基线 **52.762 mm**；2-epoch C0–C3 误差高于该基线，**不能当作正式 No-Go**。
- 正式全量未执行；原历史目录只读，未读任何历史特征、预测、权重缓存或 E04 数据。

## 正式 CUDA 命令（从 gemini，CMD）

一次 I/O 共享 A/B/C；B=80 epoch / seed 42，C=40 epoch / seed 42；Part A 270 段、每房 90 段。B 共有历史 B0、frame-centered B0_tf、B1–B3 和训练标签洗牌；C 4 主臂和独立训练洗牌臂。在正式多 seed 复核时加 `--seeds 42,43,44`；B 会输出成员指标和 logits 集成结果，C 不变。

```cmd
D:\myapp\anaconda\anaconda_app\envs\pytorch\python.exe -B -u V4_H1_LagLinearDynAudit\run_h1_audit.py --mode full --stage all --device cuda --workers 8 --seeds 42
```

本机粗估：MAT 与谱计算 **约 12–18 分钟**，A 探针与报表 **<1 分钟**，B **约 10–20 分钟**，C **约 2–6 分钟**；单种子合跑预计 **25–45 分钟**，不是全量实测。正式命令不加冒烟熔断。默认 A 使用分层 270 段；`--a-all` 可强制 A 覆盖 810 段。

独立阶段将各自重读所需 MAT，合跑才共享一次读取。有需要可用：

```cmd
D:\myapp\anaconda\anaconda_app\envs\pytorch\python.exe -B -u V4_H1_LagLinearDynAudit\run_h1_audit.py --mode full --stage partA --device cpu --workers 8
D:\myapp\anaconda\anaconda_app\envs\pytorch\python.exe -B -u V4_H1_LagLinearDynAudit\run_h1_audit.py --mode full --stage partB --device cuda --workers 8 --seeds 42
D:\myapp\anaconda\anaconda_app\envs\pytorch\python.exe -B -u V4_H1_LagLinearDynAudit\run_h1_audit.py --mode full --stage partC --device cuda --workers 8
```

## 产物路径

- `h1_audit.md`：历史训练/读取/原型与路由源文件、参数锁定、窗口与公式审计。
- `smoke/`：报告、JSON、配对统计 CSV、分房/逐人结果、逐录像 lag、两份 SVG、读取清单及终端日志。
- 合跑正式输出到 `full/`；独立阶段输出到 `full/partA/`、`full/partB/`、`full/partC/`。不同 seed 配置在相同模式/阶段下复用同一输出目录，启动前可先保留上一轮报告。
