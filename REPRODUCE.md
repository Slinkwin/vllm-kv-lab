# 复现指南

从仓库根目录运行。原实验使用 Linux、Python 3.12、vLLM 0.34.0、PyTorch 2.14.0+cu130、RTX 4090 24 GB、FlashAttention 2 和本地 Qwen3-8B BF16。项目依赖 vLLM 内部接口，其他版本需要重新核对。两项实验分别对应 `bench/e12` 的有界准入和 `bench/e14` 的分段 LRU。

## 1. 无显卡检查

```bash
python -B verify.py
python -B prepare_traces.py
```

第一条用标准库重算逐策略中位数，检查冻结参数、文件散列、计数守恒和输出文件摘要。第二条从保存的相对到达时间构造 mixed 与 unique 两份合成轨迹，各 248 行，性能测试取 mixed 的前 56 行。请按仓库原样保留换行，尤其是冻结版 run.py 末尾的空行。遇到哈希不符，检查输入版本或文件改动。

[逐轮准入结果](data/admission.json) 存放客户端百分位数与时长。每轮总吞吐为输入、输出 token 数之和除以总秒数。ITL 对该轮流式输出间隔取分位数，TPOT 先将每条请求的生成时间减去首响后除以输出长度减一，再跨请求取分位数。两种统计的权重不同。

[逐轮缓存结果](data/cache.json) 的 slow、mixed、agent 分别表示 1 RPS、2 RPS、Mooncake 独立窗口。compute 和 hits 使用服务端对应计数增量。原生组没有保护段，脚本以短横线显示借用数。分段策略没有借用事件时该计数器未生成，按零次计。

## 2. 为整套 GPU 回放准备数据

按 [Mooncake 固定版本说明](https://github.com/kvcache-ai/Mooncake/blob/f6efa278f3378df138c344f24754ace021e0f8e4/FAST25-release/README.md) 获取原始 Tool/Agent 文件。以下命令使用新目录，不修改仓库中的测量记录。

```bash
set -eu
mkdir -p results
scratch=$(mktemp -d)
curl -fL 'https://raw.githubusercontent.com/kvcache-ai/Mooncake/f6efa278f3378df138c344f24754ace021e0f8e4/FAST25-release/traces/toolagent_trace.jsonl' -o "$scratch/toolagent_trace.jsonl"
python -B prepare_traces.py --mooncake "$scratch/toolagent_trace.jsonl"
```

脚本检查源文件与派生窗口的 SHA256。只保留输入和输出都为正且长度之和不超过 8,192 的记录。调参窗取原始时间 [0, 120) 秒，留出窗取 [3000, 3120) 秒。各自减去首条时间戳，共 468、683 条。E12 使用留出窗第 1–55 条，E14 使用第 94–128 条。两者未联合运行。公开轨迹按 512 token 块还原共享结构。

将可用的 Qwen3-8B 权重和分词器置于 `models/Qwen3-8B/`。避免在其他工作负载使用的 Python 环境中改动依赖。进入已经准备好的 vLLM 环境后，先运行以下使用真实分配器的 CPU 检查。

```bash
CUDA_VISIBLE_DEVICES="" python -B bench/e12/test_fit.py
CUDA_VISIBLE_DEVICES="" python -B bench/e12/test_allocator.py
CUDA_VISIBLE_DEVICES="" python -B bench/e14/test_hot.py
```

## 3. 单卡配对回放

仅在已获使用许可且空闲的 GPU 0 上执行。运行器针对 RTX 4090 固定了设备检查。每次启动前两次采样，要求没有其他计算进程、至少 23,000 MiB 空闲且利用率不超过 5%。检测到其他计算任务会退出本轮，只清理自己创建的进程。检查是离散采样，请同时遵守集群调度规则。

实验使用独立本地端口和全新引擎，3 GiB KV Cache 共 21,840 token，块长 16，最大上下文 8,192，调度预算 4,096，最多 16 条并发。开启 APC、Chunked Prefill，固定采样后端和种子 42。无额外请求预热。正确性阶段开启批次不变模式，性能阶段关闭。

```bash
set -eu
nvidia-smi
tag=run_$(date +%Y%m%d_%H%M%S)
python -B bench/e12/run.py "${tag}_off" fit --case check --skip 0
python -B bench/e12/run.py "${tag}_on" fit --case check --skip 2
cmp "results/e12/${tag}_off/cases.json" "results/e12/${tag}_on/cases.json"
python -B bench/e12/series.py "${tag}_a"
python -B bench/e12/audit.py --series "${tag}_a" --save "results/e12/${tag}_review"
python -B bench/e14/series.py "${tag}_k"
python -B bench/e14/slow.py "${tag}_s"
python -B bench/e14/evaluate.py --series "${tag}_k" --slow "${tag}_s" --save "results/e14/${tag}_review"
```

E12 源码开关为 `E12_SKIP`，默认 0，配对组设为 2，窗口设为 8。E14 使用 `E14_PROTECTED_PCT`，默认 0，配对组设为 50。两者均通过不同的 scheduler class 加载，移除自定义调度器即可恢复原生路径。E14 启动两个正确性组并核验输出，随后回放两类负载，slow 仅将合成轨迹的到达间隔加倍。

若启动失败，先查看对应新标签目录的 gpu.log、startup.log 和 benchmark.log。若后端、输入、环境或容量与冻结条件不一致，保留失败日志并在新的标签下进行独立对照。短窗测量会受同刻到达顺序与排队波动影响，复跑时应核对机制与分布，不能要求每次延迟逐位相同。
