# D1 原版 P2 归档核对

| 臂 | Rel | PA | rPA | static_err | A06 static_err | gmed_self Rel |
|---|---:|---:|---:|---:|---:|---:|
| D1_ref_P2 | 112.536 | 98.477 | 103.633 | 92.270 | 78.932 | 112.536 |
| D1_lag0_amp_P2head | — | — | — | — | — | — |
| D1_lag4_amp_P2head | — | — | — | — | — | — |
| D1_lag4_conj_raw_P2head | — | — | — | — | — | — |
| D1_lag4_conj_clutterfree_P2head | — | — | — | — | — | — |

P2 参考使用历史三个成员的 logits 集成，归档评测覆盖 E01–E03 共 30 人、810 段。

Native P2 requires 5-channel 24-bin maps, a separate TF branch, and source absolute root-YZ training targets. The authorized cache holds 18-band pooled root-relative features.

lag=0 幅值谱缺失。输入帧打乱依赖可执行的历史权重。
