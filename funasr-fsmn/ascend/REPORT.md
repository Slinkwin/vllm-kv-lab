# Ascend 910B4 FunASR-Nano 真机适配与优化报告

实验日期 2026-12-22。在单张 Ascend 910B4 上运行同一份固定 FunASR-Nano BF16 权重与公开测试集中英双语音频，所有数据来自真机实测。复核脚本可独立重算公开数值。

## 1. 冻结环境与增量基线

| 项目 | 实测配置 |
|---|---|
| 设备 | Ascend 910B4 单卡，32 GB HBM，实际 40 个 Vector Core |
| 运行时 | HCE2.0 ARM64、glibc 2.34、CANN 9.1.0、HDK 25.5.1 |
| 框架 | Python 3.12.3、PyTorch 2.10.0+cpu、torch_npu 2.10.0.post4、vLLM 0.27.1+empty、vLLM Ascend 0.27.1rc1、Triton Ascend 包 3.2.2 |
| 推理 | BF16、TP1、Eager、4096 context、16 slots、实际 KV 9344 tokens、禁用 APC 与多模态缓存、greedy |
| 输入 | 固定权重，LibriSpeech test-clean 与 AISHELL-1 test 子集各 176 条，352 holdout；另有 32 pilot |

A0 为 vLLM 0.27.1 原生 FunASR。A1 使用社区 Packed Encoder/Adaptor 回迁，Ascend 插件的 FIA TND 路径使用 Host 累计长度。A3 为分桶 Conv1d，A4 为一次性 padded Conv1d，A2 为变长共享 Tile 的 Triton Ascend FSMN。社区 Packed 的已有收益归属原作者；个人优化的性能比较均从 A1 开始。

[环境检查](data/n00_smoke.json)通过五项 NPU 核心测试，包含 BF16 Depthwise Conv1d、QKV stride (1536,1) 和 FIA TND 样本隔离。原生 A0 采用无 padding 的 BS1 逐条 pilot，与 Packed A1 32 条音频有 30/32 条 Token 相同。A0/A1 的差异与批形态不同，未完成原因分解。[A0/A1 对照](data/pilot_a0_a1_match.json)。

## 2. 设备侧瓶颈与强 PyTorch 对照

真实混合 B16 pilot（2819 帧、各 3 次活动采样）：

| 每 Encoder | A1 | A3 | A4 |
|---|---:|---:|---:|
| 设备任务数 | 17310 | 6600 | 2820 |
| 设备任务总时长 (ms) | 241.46 | 113.35 | 70.63 |
| Encoder Event 中位 (ms) | 411.96 | 207.71 | 128.69 |

A1 的 `TransData` 4480 次、98.62 ms，`Transpose` 2240 次、39.03 ms、`MemSet` 3360 次、37.48 ms。`Conv2D` 1120 次、7.38 ms。A4 将 TransData 和 Conv2D 分别降至 280 次、70 次。消除逐条卷积触发的布局转换、填充和任务下发是 NPU 大批量优化的主要收益。设备任务累计时长不直接等价于墙钟时间，亦不足以单独解算 Host 开销。[原始数值 Profile 汇总](data/pilot_trace.json)。

## 3. Triton Ascend 实现与故障处理

1. 共享 TilePlan 在 Encoder 入口生成有效帧 Tile 与样本边界，供 70 层 SANM 复用。Triton masked load 维护样本边界，FP32 累加后舍入到激活 dtype 再融合残差。
2. 初次 Grid/Persistent 可运行但产生大至 6.875 的误差。用随机真权重、连续及非连续 Value、中心 tap-only 复现，改为独立加载 residual 后误差归零。实际编译器内部根因尚未定位；[诊断](data/residual_diagnosis.json)、[差异](patches/residual_fix.diff)。修复后的两种内核均通过 11 组 BF16 几何与隔离测试。[数值记录](data/n04_triton_fixed_quick/correctness.json)。
3. 16×64 初版 Triton 在 NPU 上比 A4 慢。八组 Grid Tile 消融将 T=1408 混合 B16 预分配输出 Event 中位数从 1.452 ms 降至 0.451 ms，最终选定 64×64；T=4096 仍由 A4 表现更佳。[Tile sweep](data/n04_tile_sweep/microbench.json)。
4. 真实模型初次回放触发布局检查回退，实际 Value 为 ND（format=2），Weight 为 format=0。直接格式转换后模式切回 Conv1d 时出现 CANN Conv2D/TransData 构图失败。采用独立 ND 权重副本与只读缓存，保持原 Conv1d 参数，并验证真实路径切换成功。具体 CANN 内部错误机制尚无底层诊断依据。[最终快照](snapshots/)与[集成补丁](patches/n05_integration.diff)。
5. 安装中解决 ARM64 wheel variant、ATB 与 op-tiling 动态库搜索、进程启动序列化限制；冻结已有 Torch/CANN，不改基础镜像。HTTP 服务实际以独立进程成功运行，离线引擎使用单进程模式。云端中断后利用持久化模型、隔离环境与缓存恢复；正式实验每批 checkpoint，失败数据保全。

## 4. 全部真实 Encoder 与整模回归

352 条 holdout 按原顺序分成 22 个 B16，分别取每组前 2/1 条构造 B2/B1。每组交替测试三次，先取组内中位数再取跨组中位数。

| Batch | A1 wall ms | A4 wall ms | A2 wall ms | A2 vs A1 | A2 vs A4 |
|---|---:|---:|---:|---:|---:|
| B1 | 112.72 | 113.83 | 120.78 | +7.15% | +6.10% |
| B2 | 133.18 | 122.79 | 121.76 | -8.57% | -0.84% |
| B16 | 406.65 | 127.16 | 123.87 | **-69.54%** | -2.59% |

66 组 BF16 隐藏输出 bit-exact。A2 的核回归阶段执行 4620 次真实 Triton、A4 执行 4620 次 batched_conv，均回退 0。[逐批记录](data/real_encoder.json)。

独立评估 holdout 首组 B16（2107 帧）A2 Profile，每次 1630 个设备任务，其中 `_varlen_fsmn_grid_kernel` 70 次、累计 48.337 ms。A1/A4 Profile 来自另一组 2819 帧 pilot，因此任务归因与执行计数用于确认实际路径，设备时长不可直接作跨输入配对提速比较。[A2 Profile](data/triton_trace.json)。

固定 16 条同步提交整模测试，A1/A4/A2 均 352/352 Token 与文本一致，WER=75/4397（1.706%）、CER=78/2729（2.858%）。A4/A2 各执行 1540 次对应路径、回退 0。

| 模式 | 墙钟 (s) | RTFx | 相对 A1 |
|---|---:|---:|---:|
| A1 | 100.873 | 26.96 | 基准 |
| A4 | 95.316 | 28.53 | +5.83% |
| A2 | 95.856 | 28.37 | +5.23% |

[固定批数值及生成序列摘要](data/fixed.json)。A2 在 B16 Encoder 中位延迟略占优，但 A4 的固定整模时间稍短。依据实际 Encoder 精确及 B16 墙钟中位数选择 A2，进行三对 `LLM.generate(352)` 一次性提交。

| 对照 | A1 RTFx | A2 RTFx | 相对变化 |
|---|---:|---:|---:|
| 1 | 36.175 | 36.862 | +1.90% |
| 2 | 36.592 | 36.857 | +0.72% |
| 3 | 36.563 | 35.530 | -2.82% |
| 模式中位数 | 36.563 | 36.857 | +0.81% |

每轮 17360 次对应 FSMN 调用、回退 0，每轮 352/352 Token/文本与首轮 A1 完全相同。实际 248 次 Encoder 调用，平均 Batch 1.419，B1 退化和长 Decode 制约连续整模提速。[连续配对](data/continuous.json)。独立 B16 各组中位时间累计 A1/A2 约 8.98/2.76 s，原始固定整模约 100.87 s，Amdahl 估算等效吞吐提升约 6.6%，与实际 5.23% 同量级。

## 5. 线上单对探索

Hybrid 采用 B1 native、B≥2 Triton，采用独立 N06 快照；一对 Eager C16 HTTP 闭环、32 pilot 预热后 352 holdout，同配置实际 KV 9344 tokens。两种模式都 352/352 HTTP 成功、无抢占，确认 Hybrid 的两条路径实际执行且无布局回退告警。

| 指标 | A1 | Hybrid | 变化 |
|---|---:|---:|---:|
| RTFx | 38.895 | 38.313 | -1.50% |
| P95 (s) | 7.693 | 7.945 | +3.28% |
| P99 (s) | 9.161 | 9.505 | +3.75% |
| 平均 Prefill (ms) | 337.55 | 332.97 | -1.36% |
| 平均 Decode (ms) | 2565.01 | 2657.17 | +3.59% |
| WER | 1.683% | 1.706% | +0.023 个百分点 |
| CER | 2.895% | 2.895% | 0 |

在线 HTTP 输出文本 346/352 相同，API 未返回 Token IDs。异步调度下的文本差异及 Decode 波动尚无足够对照证据进行归因。该轮单对探索没有取得服务吞吐增益，[HTTP 汇总](data/http_summary.json)、[A1 逐请求数值](data/http_native.json)、[Hybrid 逐请求数值](data/http_hybrid.json)。未测试 NPU ACLGraph 与 Poisson 正式到达压测。

## 6. 工程判断

与强 A4 相比，Ascend 上定制 Triton 的 B16 Encoder 额外收益仅约 2.6%，大部分收益来自减少逐样本布局转换及小任务。RTX 4090 的 [原有实测](../README.md) 中，同类 Triton 实现相对 A4 降时约 38.2%。这两个平台分别支持独立的 A/B 结论，框架版本、运行时、内核配置、Decoder Graph 等不同，绝对速度不可作公平的硬件比较。此次适配的可验证贡献是跨平台变长算子、真实模型接入、数值正确性及设备侧瓶颈归因；在线提速指标仍以已验收的 4090 配对数据为准。
