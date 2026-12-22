# Ascend CANN 9.1 实验复跑

实测设备为单卡 Ascend 910B4、ARM64/HCE2.0、CANN 9.1.0、Python 3.12、PyTorch 2.10.0 和 torch_npu 2.10.0.post4。本手册沿用真机已经验证的 vLLM 0.27.1+empty 与 Ascend 0.27.1rc1 组合，运行时路径针对 ModelArts 同类预置镜像。一般服务器需要按实际 CANN/ATB 安装位置调整环境脚本。所有命令在 `funasr-fsmn/ascend/` 内执行，使用独立实验环境与新结果目录。

## 1. 离线核验和前置准备

```bash
python3 -B verify.py
npu-smi info
uname -m
python3 -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0))'
```

预先下载已冻结的公开版本文件，避免在计费窗口中传输大包。文件原始地址、大小与 SHA256 见 [dependency_provenance.json](data/dependency_provenance.json)，脚本会复核后复用已下载文件。`torch_npu` 由配套镜像提供。

```bash
python3 -B prepare_ascend_inputs.py --dependencies-only
bash bench/funasr_ascend/n00/install_modelarts_cann91.sh "$PWD"
cp bench/funasr_ascend/n00/modelarts_cann91_runtime.sh modelarts_cann91_runtime.sh
source modelarts_cann91_runtime.sh
bash bench/funasr_ascend/n00/install_modelarts_plugin_cann91.sh "$PWD"
```

当前组合的通用 PyPI vLLM wheel 与镜像 Torch 版本冲突，安装脚本按 `VLLM_TARGET_DEVICE=empty` 使用固定 sdist 构建，保留基础镜像 Torch/CANN。910B 专用 Ascend wheel 经实际设备、内部 variant 标签、ABI 标签和 SHA256 检测后，以原内容安装。两个包的 FastAPI 声明存在依赖元数据冲突；实测保留 vLLM core 的 common requirements 并单独安装匹配的插件，HTTP 验证成功。不要将这一方法外推到未验证的版本组合。

## 2. 固定权重、数据与 Packed 回迁

模型和数据与 [4090 实验](../REPRODUCE.md) 使用同一固定版本及具体筛选逻辑。`prepare_ascend_inputs.py` 复用共享源版本与数据校验方法，只准备输入文件。`--local-only` 可核对已有输入。音频建议提前在独立 CPU 环境中生成后迁移到 NPU 项目，确保 `src/packed_funasr.py`、`models/native`、`datasets/holdout_audio` 均在项目根目录下。输入生成所需依赖为 huggingface_hub、PyArrow 19.0.1、SciPy、soundfile 0.13.1 和 NumPy。

```bash
python -B prepare_ascend_inputs.py
python -B ../tools/fsmn/prepare_corpus.py --datasets datasets --out datasets/holdout_audio
sha256sum datasets/holdout_audio/pilot.json datasets/holdout_audio/holdout.json
```

核对 [input_signature.json](data/input_signature.json) 中固定两份 manifest SHA256。现有兼容版本的 vLLM 原生 FunASR 源码必须与 [source_provenance.json](data/source_provenance.json) 的 `native_sha256` 相同。需要独立验证回迁生成过程时可执行：

```bash
NATIVE=$(python -c 'import importlib.util,pathlib; print(pathlib.Path(importlib.util.find_spec("vllm").origin).parent/"model_executor/models/funasr.py")')
python -B bench/funasr_ascend/patches/backport_cann91.py \
    --native "$NATIVE" --packed src/packed_funasr.py --out src/backport_027
sha256sum src/backport_027/packed_funasr_027.py snapshots/packed_cann91.py
```

准备 private overlay，使用原生源码及 backport 固定 SHA256 检查，避免改动已安装包。默认的集成生成器包含后来添加的 Hybrid 路径，N05 固定评测使用发布的精确 N05 快照。切换前需确保没有其它模型进程正在使用 overlay。

```bash
python -B bench/funasr_ascend/prepare_overlay.py \
   --packed-source snapshots/packed_cann91.py \
   --expected-native-sha 0cc059845327614a82259c0fe7bd5a1f868565e7e011c113b24c18a47f79c5c7 \
   --expected-packed-sha 1ca108a975a62f378f28e8650bd818ce58ee633208655602f333cfaa3a14b140 \
   --overlay overlays/cann91_fsmn --out results/overlay_cann91_recheck
cmp results/overlay_cann91_recheck/fsmn_npu_funasr.py snapshots/n06_funasr.py
cp snapshots/n05_funasr.py overlays/cann91_fsmn/vllm/model_executor/models/funasr.py
sha256sum overlays/cann91_fsmn/vllm/model_executor/models/funasr*.py
```

## 3. N00、原生 Golden 和 N04 算子验证

执行 N00 核心五项检查及无 padding BS1 原生 pilot 时不应用 Packed overlay。

```bash
source modelarts_cann91_runtime.sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_WORKER_MULTIPROC_METHOD=spawn
python -B bench/funasr_ascend/n00/n00_op_smoke.py --out results/n00_recheck.json --skip-triton --skip-profiler
python -B bench/funasr_ascend/benchmarks/offline_continuous_npu.py \
  --model models/native --manifest datasets/holdout_audio/pilot.json \
  --out results/a0_recheck --modes native --fixed-batch-size 1 --only-fixed --require-npu
```

独立算子微基准与 tile 扫描采用实际权重、相同 BF16 输入。不要在其他推理任务共享 NPU 时复跑时延测试。

```bash
export TRITON_CACHE_DIR="$PWD/.triton-cann91"
python -B bench/funasr_ascend/benchmarks/fsmn_microbench.py --device npu:0 \
  --model models/native/model.safetensors --out results/n04_quick_recheck \
  --modes native,bucket,padded,triton_persistent,triton_grid --quick \
  --shapes b1_short,b16_mixed,frames4096 --iterations 10
python -B bench/funasr_ascend/benchmarks/fsmn_microbench.py --device npu:0 \
  --model models/native/model.safetensors --out results/n04_sweep_recheck \
  --modes native,padded,triton_grid --quick --shapes b16_mixed,frames4096 --iterations 10 --sweep
```

## 4. N03 Profile 与 N05 整模

N03 pilot 的 A1/A3/A4 Profile 在相同 B16 真实音频产生，正式 N05 才启用选定的 A2 Grid 64×64。固定 1 GiB KV、16 slots、Eager、BF16、TP1、4096 context，禁用 APC 和多模态缓存。

```bash
export PYTHONPATH="$PWD/overlays/cann91_fsmn:$PYTHONPATH"
python -B bench/funasr_ascend/benchmarks/offline_continuous_npu.py \
  --model models/native --manifest datasets/holdout_audio/pilot.json \
  --out results/a1_pilot_recheck --modes native,bucket,padded --pairs 0 \
  --encoder-max-batches 1 --encoder-profile-dir results/a1_trace_recheck --require-npu

bash bench/funasr_ascend/run_second_window_cann91.sh n05_recheck
python -B bench/funasr_ascend/benchmarks/summarize.py results/n05_recheck --kind continuous \
  --out results/n05_recheck_summary.json
python -B bench/funasr_ascend/benchmarks/summarize_npu_trace.py \
  --root results/n05_recheck_triton_trace --out results/n05_recheck_trace_summary.json
```

N05 首先对 66 个真实 Encoder batch 进行 bit-exact 与分支计数回归、轮换时延测试；随后固定 B16 整模及三对全量连续生成。连续候选预先按照真实 B16 Encoder wall 中位数、全部精确条件选择 A2。正式实验输出目录保留每批 checkpoint 和逐请求结果。

## 5. N06 单对 HTTP 探索

停止之前所有实验进程，切换到实际 Hybrid 快照。现有服务器端口自用 `127.0.0.1:18153`，runner 完成后退出。此处复现单对探索结果；更多配对及开放负载需要新的实验验证。

```bash
cp snapshots/n06_funasr.py overlays/cann91_fsmn/vllm/model_executor/models/funasr.py
bash bench/funasr_ascend/run_http_cann91_pair.sh n06_recheck
python -B bench/funasr_ascend/benchmarks/summarize.py results/n06_recheck \
  --kind paired --candidate-mode hybrid --out results/n06_recheck_summary.json
```

公开报告仅包含数值证据与序列摘要。复跑可生成完整输出、自身的 Profile CSV 和原始日志。所有实验代码位于此目录，第三方权重、运行库和输入数据独立取得。
