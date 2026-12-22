# FunASR-Nano 跨平台推理优化

| 平台 | B16 Encoder 实测 | 相比 Packed A1 降时 | 代码与报告 |
|---|---:|---:|---|
| RTX 4090 | 43.80 → 13.77 ms | 68.56% | 本文（CUDA） |
| Ascend 910B4 | 406.65 → 123.87 ms | 69.54% | [昇腾适配与复跑](ascend/README.md)、[完整 NPU 报告](ascend/REPORT.md) |

两平台分别通过 352 条真实双语音频离线 Token 与各自 Packed 基线一致的回归。昇腾是在 CANN 9.1 上的独立回迁、FIA TND 和 Triton Ascend 集成，连续整模与在线收益有限，详细实测与负结果见 NPU 报告。

## RTX 4090 · Packed Varlen FSMN Triton 优化

在 RTX 4090、vLLM 0.34.0、BF16 下，以社区 [Packed Varlen PR #71299](https://github.com/vllm-project/vllm/pull/71299) 为增量优化基线。该社区改造消除了 Encoder 的 padding Attention，但 FSMN 仍对每条音频依次执行卷积。个人实现使用共享有效帧 Tile、分段 Mask 与 Triton 融合 Depthwise Conv1d 和 Residual。

## 实测结果

所有提升均在相同模型、执行配置和负载下对比社区 Packed A1。RTFx 为音频秒/执行墙钟秒。网络请求与完整 LLM 生成均计入 HTTP 测量。

| 测试 | 对照实现 | Triton A2 | 变化 |
|---|---:|---:|---:|
| 352 条真实语音 B16 Encoder 中位时延 | 43.80 ms | 13.77 ms | −68.56% |
| 相同 Encoder 输入，单次 padded Conv1d A4 对照 | 22.28 ms | 13.77 ms | −38.19% |
| 合成混合 B16 Encoder GPU Kernel 发射 | 6386 | 856 | −86.60% |
| 同一 Profile 的 GPU Kernel 累计执行时间 | 20.92 ms | 10.75 ms | −48.64% |
| 352 条一次性连续离线提交 RTFx | 306.94 | 318.55 | +3.78% |
| Decoder Graph16 C16 闭环 RTFx | 503.98 | 560.31 | +11.18% |
| Decoder Graph16 C16 P95 | 533.60 ms | 474.83 ms | −11.02% |
| Poisson 126 req/s 过载 RTFx | 738.05 | 831.95 | +12.72% |
| Poisson 126 req/s 过载 P95 | 1844.37 ms | 1487.40 ms | −19.35% |
| Poisson 126 req/s SLO 音频 goodput | 471.48 | 657.32 | +39.42% |

真实数据使用固定的 LibriSpeech test-clean 与 AISHELL-1 test 子集各 176 条（共 352 条，约 2719 秒音频）。固定批以及一次性提交分别对照，352/352 条完整生成 Token 均相同，同一口径的 WER/CER 一致。[真实 Encoder 逐批计时](data/real_encoder_trials.json)、[四模式连续离线汇总](data/continuous.json)。

Poisson 126 req/s 由 Graph64、4 GiB KV 下 A1 闭环容量 109.29 req/s 冻结。三对测试分别提升 RTFx 18.52%、12.72%、8.34%，P95 分别下降 33.63%、17.71%、11.69%。SLO 为 1200 ms，过载时优化后 P95 仍超过 SLO，达标音频吞吐得到改善。98 req/s 突发负载下 P95 中位下降 34.66%。[配置矩阵逐轮汇总](data/configs.json)、[开放负载逐轮汇总](data/open.json)、[速率冻结](data/rate_freeze.json)。

## 实现

1. **分段卷积及共享 Tile。** 输入 Value 是消除 padding 后的 Packed 帧序列。每个 Tile 记录实际帧起点和所属音频边界，在 70 层 SANM 之间复用。通过 masked load 阻止相邻音频的边界串扰。FP32 累加后先舍入至激活 dtype，再融合残差，复现原语义。
2. **布局与设备侧校准。** 复用中心 tap 输入。常用连续/QKV 行 stride 采用有限静态特化，外部其他 row stride 使用动态参数。独立 CUDA Graph replay 微基准显示直接动态化 stride 在大形状上回退明显。RTX 4090 最终按总有效帧数选 8×32、2 warps（≤256）或 32×64、4 warps （>256）；保留显式固定配置。
3. **实际模型接入。** [Kernel 源码](tools/fsmn_v2/varlen_fsmn.py)、[模型集成](tools/fsmn_v2/integrate.py)、[社区源码补丁](patches/fsmn_v2.diff)。优化默认关闭，检查卷积几何、padding、dtype 与 layout，未支持层回退原实现。另保留 PyTorch 分桶（A3）、单次 padded Conv1d（A4）用于公平比较。

设备侧统计将 eager 调用墙钟时间与 CUDA Graph stream 时间区分。[初版动态 stride 结果](data/device_initial_dynamic.json)、[静态/动态 stride 消融](data/device_bench.json)、[Tile 校准](data/dispatch.json)、[阈值留出](data/adaptive.json)、[多缓冲压力形状](data/rotating.json)、[Profile 计数](data/trace_counts.json)。Nsight Compute 访问 GPU 硬件计数器遇到 `ERR_NVGPUCTRPERM`，因此未报告硬件利用率或 DRAM 带宽。

## 系统层面的边界

- 全 Eager C16 的 RTFx 增量约 3%。LLM Decoder Graph16 令原生服务更快，这部分引擎配置收益与个人算子增量分开归因。所有 Encoder 图捕获/编译均关闭。
- Decode-only Graph64、4 GiB KV 的 C64 满载闭环曾出现 A2 RTFx 下降 3.29%、P95 上升。独立迭代日志观察到 mixed prefill/decode 生成比例增加，且无 KV 抢占。开启仅 LLM 的 FULL_AND_PIECEWISE 后，C64 短窗吞吐恢复正增益。每轮只有 352 条音频（约 3 秒），尾部延迟受调度节奏影响，有额外现场复测反馈指出波动。短窗原始对照保留作为系统权衡案例，不外推为稳定 C64 尾延迟优势。[调度诊断计数](data/diagnostics.json)、[Hybrid 补测](data/hybrid.json)。
- 社区 Packed 本身的 padding 消除收益归社区。此处的 CUDA 数据仅比较社区 Packed 与个人 FSMN 改动。动态 Encoder CUDA Graph 尚未实现。NPU 适配独立记录于 [Ascend 实测报告](ascend/REPORT.md)。

## 复核与复现

在本目录运行 `python -B verify.py`，使用 Python 标准库验证公开文件哈希、真实 Encoder 逐批计时、三轮 HTTP 数据、准确率计数和核心中位指标。数据为实际测试的数值记录与汇总，GPU 实验需按 [REPRODUCE.md](REPRODUCE.md) 另行运行。仓库提供实现所需脚本、固定源版本及公开数据选择策略，仅发布数值证据，模型、音频及逐请求转写文本通过原来源独立下载与生成。

上游：[vLLM](https://github.com/vllm-project/vllm)（[第三方许可说明](third_party/NOTICE.md)）、[Fun-ASR-Nano-2512-vllm](https://huggingface.co/FunAudioLLM/Fun-ASR-Nano-2512-vllm)、[LibriSpeech](https://huggingface.co/datasets/openslr/librispeech_asr)、[AISHELL-1 测试集转码副本](https://huggingface.co/datasets/TwinkStart/AISHELL-1)。开发和实验整理使用了 AI 辅助。
