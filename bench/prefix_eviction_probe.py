#!/usr/bin/env python3
"""E07: sequential cache-pollution probe for vLLM APC (single GPU, no concurrent clients)."""
import argparse
import json
import random
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

BASE = 'http://127.0.0.1:8000'
MODEL = 'Qwen/Qwen3-8B'
PREFIX, SUFFIX, COLD_LEN, OUTPUT, BLOCK = 2048, 32, 4096, 16, 16
HOT_LABELS = ('hot_seed', 'hot_before_pressure', 'hot_after_low',
              'hot_after_high', 'hot_recovered')
LABELS = ('warmup', 'hot_seed', 'hot_before_pressure',
          'low_cold_01', 'low_cold_02', 'hot_after_low',
          *(f'high_cold_{i:02d}' for i in range(1, 7)),
          'hot_after_high', 'hot_recovered')


def make_workload(seed):
    rng = random.Random(seed)

    def tokens(n):
        return [rng.randrange(1000, 10000) for _ in range(n)]

    # Distinct first-token markers prevent accidental shared prefixes across families.
    prefix = [1000] + tokens(PREFIX - 1)
    workload = {}
    for i, label in enumerate(LABELS, 1):
        if label in HOT_LABELS:
            # Distinct first suffix token ensures exactly 2048 shared prompt tokens.
            workload[label] = prefix + [1100 + i] + tokens(SUFFIX - 1)
        else:
            n = PREFIX + SUFFIX if label == 'warmup' else COLD_LEN
            workload[label] = [1200 + i] + tokens(n - 1)
    return workload


def validate_workload(workload):
    if set(workload) != set(LABELS):
        raise ValueError('Unexpected workload labels')
    p = workload['hot_seed'][:PREFIX]
    suffix_markers, cold_markers = set(), {p[0]}
    for label in LABELS:
        prompt = workload[label]
        length = PREFIX + SUFFIX if label in HOT_LABELS or label == 'warmup' else COLD_LEN
        if not isinstance(prompt, list) or len(prompt) != length or not all(type(t) is int and 1000 <= t < 10000 for t in prompt):
            raise ValueError(f'Invalid token list: {label}')
        if label in HOT_LABELS:
            if prompt[:PREFIX] != p or prompt[PREFIX] in suffix_markers:
                raise ValueError(f'Invalid hot prefix/suffix: {label}')
            suffix_markers.add(prompt[PREFIX])
        else:
            if prompt[0] in cold_markers:
                raise ValueError(f'Non-hot first token must be unique: {label}')
            cold_markers.add(prompt[0])


def snapshot():
    with urlopen(BASE + '/metrics', timeout=10) as resp:
        raw = resp.read().decode()
    values = {}
    for line in raw.splitlines():
        if not line or line.startswith('#'):
            continue
        m = re.match(r'^([^\s{]+)(?:\{.*\})?\s+(\S+)', line)
        if m:
            name, value = m.groups()
            values[name] = values.get(name, 0.0) + float(value)
    return raw, values


def delta(before, after, name):
    if name not in before or name not in after:
        return None
    return after[name] - before[name]


def run_case(run_dir, label, prompt):
    raw, before = snapshot()
    (run_dir / f'{label}_before.prom').write_text(raw)
    body = {'model': MODEL, 'prompt': prompt, 'add_special_tokens': False,
            'max_tokens': OUTPUT, 'temperature': 0, 'ignore_eos': True}
    req = Request(BASE + '/v1/completions', json.dumps(body).encode(),
                  {'Content-Type': 'application/json'})
    start = time.perf_counter()
    with urlopen(req, timeout=120) as resp:
        result = json.load(resp)
    elapsed = time.perf_counter() - start
    (run_dir / f'{label}_response.json').write_text(json.dumps(result, indent=2))
    usage = result['usage']
    if usage['prompt_tokens'] != len(prompt) or usage['completion_tokens'] != OUTPUT:
        raise RuntimeError(f'Unexpected token counts: {label}: {usage}')

    e2e_count = 'vllm:e2e_request_latency_seconds_count'
    ttft_count = 'vllm:time_to_first_token_seconds_count'
    for _ in range(60):
        raw, after = snapshot()
        completed = delta(before, after, e2e_count)
        tc = delta(before, after, ttft_count)
        if completed is not None and completed >= 1 and tc is not None and tc >= 1:
            break
        time.sleep(0.1)
    (run_dir / f'{label}_after.prom').write_text(raw)
    valid = completed == 1 and tc == 1
    ts = delta(before, after, 'vllm:time_to_first_token_seconds_sum')
    return {
        'case': label,
        'prompt_tokens': usage['prompt_tokens'], 'output_tokens': usage['completion_tokens'],
        'prefix_queries': delta(before, after, 'vllm:prefix_cache_queries_total'),
        'prefix_hits': delta(before, after, 'vllm:prefix_cache_hits_total'),
        'new_prefill_tokens': delta(before, after, 'vllm:request_prefill_kv_computed_tokens_sum'),
        'preemptions': delta(before, after, 'vllm:num_preemptions_total'),
        'server_ttft_ms': round(ts * 1000, 3) if valid and ts is not None and ts >= 0 else None,
        'client_e2e_ms': round(elapsed * 1000, 3),
        'metrics_single_request_valid': valid,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tag', default='a1', choices=('a1', 'a2', 'a3', 'pilot'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--inputs', type=Path, help='Replay an E07 inputs.json')
    args = parser.parse_args()
    if args.inputs:
        saved = json.loads(args.inputs.read_text())
        seed, workload = saved['seed'], saved['prompts']
    else:
        seed, workload = args.seed, make_workload(args.seed)
    validate_workload(workload)
    run_id = time.time_ns()
    run_dir = Path('results') / f'prefix_eviction_{args.tag}_{run_id}'
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / 'inputs.json').write_text(json.dumps({'seed': seed, 'prompts': workload}))
    (run_dir / 'run_config.json').write_text(json.dumps({
        'tag': args.tag, 'seed': seed, 'run_id': run_id,
        'base_url': BASE, 'model': MODEL, 'block_size_assumed': BLOCK,
        'kv_tokens_assumed': 21840, 'max_tokens': OUTPUT, 'temperature': 0,
        'ignore_eos': True, 'add_special_tokens': False, 'order': LABELS,
        'input_source': str(args.inputs) if args.inputs else None,
    }, indent=2))
    print('tag:', args.tag, 'seed:', seed, 'output:', run_dir, flush=True)
    with urlopen(BASE + '/health', timeout=10) as resp:
        if resp.status != 200:
            raise RuntimeError('Server is not healthy')
    raw, initial = snapshot()
    (run_dir / 'initial.prom').write_text(raw)
    for name in ('vllm:num_requests_running', 'vllm:num_requests_waiting'):
        if initial.get(name) != 0:
            raise RuntimeError(f'Expected idle server: {name}={initial.get(name)}')
    rows = []
    for label in LABELS:
        row = run_case(run_dir, label, workload[label])
        rows.append(row)
        # Preserve completed measurements even when an assertion later stops the run.
        (run_dir / 'summary.json').write_text(json.dumps(rows, indent=2))
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if not row['metrics_single_request_valid'] or row['server_ttft_ms'] is None:
            raise RuntimeError('Cannot attribute metrics to one request; inspect saved metrics.')
        for field in ('prefix_queries', 'prefix_hits', 'new_prefill_tokens'):
            if row[field] is None or row[field] < 0:
                raise RuntimeError(f'Missing/invalid counter delta: {field}')
        if row['prefix_queries'] <= 0:
            raise RuntimeError('No APC queries observed; verify that APC is enabled.')
        if label not in HOT_LABELS or label == 'hot_seed':
            if row['prefix_hits'] != 0:
                raise RuntimeError(f'Unexpected cold hit: {label}; restart server and replay.')
        if label == 'hot_before_pressure' and row['prefix_hits'] != PREFIX:
            raise RuntimeError('Hot baseline did not hit 2048 tokens; do not interpret pressure test.')
    by_label = {r['case']: r for r in rows}
    print('Hot probe summary:')
    for label in HOT_LABELS:
        r = by_label[label]
        print(label, 'hits=', r['prefix_hits'], 'new_prefill=', r['new_prefill_tokens'],
              'ttft_ms=', r['server_ttft_ms'], flush=True)


if __name__ == '__main__':
    main()
