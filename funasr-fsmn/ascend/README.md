# FunASR-Nano Ascend 910B4 适配与变长 FSMN 优化

在单张 Ascend 910B4、ARM64、CANN 9.1.0、vLLM 0.27.1 与 vLLM Ascend 0.27.1rc1 上，将 [RTX 4090 变长 FSMN 项目](../README.md) 扩展到 NPU。回迁社区 Packed Encoder/Adaptor，接入插件的 FIA TND Attention，并实现支持样本边界与真实 QKV stride 的 Triton Ascend FSMN。

## 核心实测

66 组真实 Encoder Batch、352 条中英双语音频离线回归。下表为各真实 B16 batch 交替三次墙钟计时后，先取组内中位数，再取跨 22 组中位数。基线 A1 是本次适配后的社区 Packed 实现，A4 是一次 padded 批量 Conv1d，A2 是 64×64 Grid Triton。

| 指标 | A1 | A4 | A2 |
|---|---:|---:|---:|
| B16 Encoder (ms) | 406.65 | 127.16 | **123.87** |
| 固定 B16 整模 RTFx | 26.96 | 28.53 | 28.37 |
| 同口径离线 Token 回归 | 基准 | 352/352 | 352/352 |

A2 的 B16 Encoder 耗时降低 **69.54%**，较强 PyTorch A4 再降低 2.59%。在固定同步 B16 下，整模 RTFx 提升 5.23%。三对一次性全量连续输入的 RTFx 中位数提升 0.81%，平均实际 Encoder batch 仅 1.42，收益有波动。Eager C16 的 hybrid 单对在线探索吞吐下降 1.50%。完整负结果、Profile 和实际执行分支计数均在 [实测报告](REPORT.md) 中记录。

## 代码与复核

- [Triton Ascend FSMN 内核](bench/funasr_ascend/kernels/funasr_fsmn_npu.py)、[vLLM 模型集成](bench/funasr_ascend/patches/integrate_npu.py)、[旧版 Packed 回迁](bench/funasr_ascend/patches/backport_cann91.py)。
- [N05 与 N06 精确实测源码快照](snapshots/)及[集成改动](patches/n05_integration.diff)、[Hybrid 改动](patches/n06_hybrid_integration.diff)。
- [真实 Encoder 逐批计时及正确性](data/real_encoder.json)、[固定批](data/fixed.json)、[连续三对](data/continuous.json)、[HTTP 配对汇总](data/http_summary.json)、[设备任务 Profile](data/pilot_trace.json)、[Triton Profile](data/triton_trace.json)。
- [完整复跑操作](REPRODUCE.md)包括环境安装、固定输入、模型快照校验和独立复测脚本。

克隆仓库后，在本目录运行 `python -B verify.py` 即可使用 Python 标准库离线复核文件 SHA256、逐批时延、设备任务计数、离线生成序列摘要和在线请求级指标。公开数值来自已实际完成的 NPU 实验，模型权重、音频、原始主机日志和逐条生成内容通过原始来源与独立复跑获得。顺序生成摘要支持核对记录内的相等性，完整逐 Token 对照需要执行模型复测。

开发及实验整理使用了 AI 辅助。上游来源和许可证见[第三方说明](third_party/NOTICE.md)。
