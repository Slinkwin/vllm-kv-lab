# GPU 实验复跑

## 1. 环境和输入

本次实测 Linux、RTX 4090 单卡、驱动 580.126.20、Python 3.12、vLLM 0.34.0、PyTorch 2.14.0+cu130、Triton 3.8.0、BF16、FlashAttention 2。请先在自己的独立 GPU Python 环境满足该组合。辅助依赖包括 `numpy`、`safetensors`、`soundfile==0.13.1`、`pyarrow==19.0.1`、`scipy`、`aiohttp`、`huggingface_hub`。GPU 服务脚本依赖 Linux `bash`、`curl`、`ss` 和 `nvidia-smi`。

在 `funasr-fsmn/` 中执行。准备脚本会下载并校验固定 commit 的 community `funasr.py`、固定模型 revision 和两份测试 Parquet 的 SHA256，建立独立 Packed overlay。对于已经下载的固定输入，可以加 `--local-only`。已安装的 vLLM 包只被复制。

```bash
python -B verify.py
python -B prepare_inputs.py
python -B tools/fsmn/prepare_corpus.py --datasets datasets --out datasets/holdout_audio
python -B tools/fsmn/prepare_audio.py models/native audio

BASE=results/reproduce_01
mkdir -p "$BASE"
# 两个 V2 overlay 只需要准备一次；如已存在，使用既有版本。
python3 -B tools/fsmn_v2/prepare_overlays.py "$PWD" --diff "$BASE/fsmn_v2.diff"
```

公开输入模型为 `FunAudioLLM/Fun-ASR-Nano-2512-vllm` revision `a4362c943d48951f98ca2a62181cc028970270c5`。源模型文件基于 #71299 的 `86e33caa7ca8d1131eb31a30dc67bfbc95e134a1`。数据采用 `openslr/librispeech_asr` revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1` 的 `all/test.clean/0000.parquet`，及 `TwinkStart/AISHELL-1` revision `2a509ef3a7a88d3234205eaeecba39fdd9d50518` 的 `data/test-00000-of-00003.parquet`。精确 SHA256 已定义在 `prepare_inputs.py`。按语言、音频长度分层与固定种子 1203/1204/29311 划分 32 条 pilot 和 352 条 holdout；[输入签名](data/input_signature.json)可用于核对再生的 manifest。合成混合时长输入来自该模型的公开中英文示例重复/截断，仅用于时延和边界验证。

两个 V2 overlay 对称地将 torchcodec fallback 的告警调整为 `warning_once`，实际 audio backend fallback 保持相同。A1 使用社区固定模型源码，A2 是匹配 SHA256 的集成补丁。默认 `FUNASR_FSMN_MODE=native`。

## 2. 算子正确性、纯设备侧与实际 Encoder 性能

```bash
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TRITON_CACHE_DIR="$PWD/cache/fsmn_v2/triton"
python -B -u tools/fsmn_v2/device_bench.py --model models/native/model.safetensors \
  --v1 tools/fsmn/varlen_fsmn.py --out "$BASE/device"
python -B -u tools/fsmn_v2/dispatch_probe.py --model models/native/model.safetensors --out "$BASE/dispatch.json"
python -B -u tools/fsmn_v2/final_device.py --model models/native/model.safetensors \
  --v1 tools/fsmn/varlen_fsmn.py --out "$BASE/final_device"

export PYTHONPATH="$PWD/tools/fsmn:$PWD/overlays/fsmn_v2:$PWD/deps/service"
export VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_CACHE_ROOT="$PWD/cache/fsmn_v2/vllm" FUNASR_FSMN_TILE_POLICY=auto
python -B -u tools/fsmn/integration_eval.py --model "$PWD/models/native" \
  --audio "$PWD/audio" --out "$BASE/f04_trace"
```

`device_bench.py` 记录 eager 调用墙钟计时与预分配输出的 CUDA Graph stream 计时。`dispatch_probe.py` 校准 Tile，`final_device.py` 验证自动策略以及轮换多套缓冲的大工作集。`integration_eval.py` 测实际 Encoder、模式切换的生成回归，并生成完整 Chrome Trace（trace 本身可能含有运行环境路径，因此公开数据仅包含计数）。使用 `FUNASR_FSMN_TILE_POLICY=fixed` 与 `FUNASR_FSMN_BLOCK_T/D/NUM_WARPS` 可强制固定 Tile。

## 3. 全量离线 Continuous Batching 与准确率

```bash
python -B -u tools/fsmn_v2/offline_continuous.py --model "$PWD/models/native" \
  --manifest datasets/holdout_audio/holdout.json --out "$BASE/f05_continuous"
python3 tools/fsmn_v2/summarize.py "$BASE/f05_continuous" --kind continuous \
  --out "$BASE/f05_continuous_summary.json"
```

`LLM.generate(all_352_audio)` 一次性提交，禁用 APC 和 MM processor cache，固定 KV 1 GiB（实测 9344 tokens）、max sequence 16。固定同步批另行做精确的语义回归。输出 WER/CER 及 Token 一致性、完整耗时和独立 Encoder 各模式数据。

## 4. 在线服务配置和到达分布

`run_http.sh` 使用当前环境中的 `python` 和 `vllm`，也可以通过 `PYTHON_BIN`、`VLLM_BIN` 指定可执行文件。每轮启动、预热、测量、停止独立实验服务，仅在本地端口 18153 监听，启动前检查 GPU 空闲和端口。真实配置、KV 数、源码 SHA、实际 Triton 执行信息和 Prometheus 数据保存在每个运行目录。

```bash
for config in eager16kv1 graph16kv1 graph64kv1 graph64kv4; do
  bash tools/fsmn_v2/config_matrix.sh "$config" 1 3 "$BASE/f05_configs"
done
python3 tools/fsmn_v2/summarize.py "$BASE/f05_configs" --out "$BASE/f05_config_summary.json"
bash tools/fsmn_v2/open_matrix.sh "$BASE"
bash tools/fsmn_v2/diagnostics.sh "$BASE" diag_reproduce_01
bash tools/fsmn_v2/hybrid_followup.sh 1 3 "$BASE"
```

四配置分别为 eager16 KV 1 GiB、decode-only Graph16 KV 1 GiB、decode-only Graph64 KV 1 GiB、decode-only Graph64 KV 4 GiB。每组 C16/C64，独立重启且三对轮换。Graph 使用 `mode=0`、`FULL_DECODE_ONLY`，Encoder compile 和 CUDA Graph 均关闭；Hybrid 补测保持 Encoder eager，LLM `mode=3,FULL_AND_PIECEWISE`。所有组都固定 max model len=4096、max batched tokens=4096、APC/MM processor cache off、FlashInfer sampler off。

`open_matrix.sh` 根据完成的 A1 Graph64/KV4 实际闭环吞吐先冻结近容量和过载速率，复跑时如果硬件或运行时不同，实际冻结速率可能不同。归档实测值见 [rate_freeze.json](data/rate_freeze.json)。各对使用相同音频顺序和种子，等间隔/Poisson/突发到达按客户端指定 offset 等待，SLO 均为 1200 ms。需要完全重放原负载时指定固定 98/126 与种子 20261221～20261223。`run_http.sh` 接受显式 phase，例如：

```bash
bash tools/fsmn_v2/run_http.sh "$BASE/manual" trial native graph 64 4 \
  poisson_over:128:126:poisson:20261221
```

诊断 Overlay 独立添加 Batch CSV、调度迭代日志和 Metrics 时间序列，因此诊断吞吐不混入正式性能。原始模型对齐、逐轮服务测试及 GPU 粒度的复现均需实际运行。公开仓库仅发布经过筛选的实测数值证据，保留负结果和短窗限制。
