#!/usr/bin/env python3
"""E08: replay E07 and attribute vLLM KV event hashes to the shared hot prefix.
Requires prefix_eviction_probe.py in the same directory and the existing vLLM
Python environment (pyzmq + msgspec). No server source changes.
"""
import argparse
import json
import time
from pathlib import Path

from prefix_eviction_probe import (
    BASE, BLOCK, LABELS, PREFIX, HOT_LABELS, snapshot, run_case, validate_workload,
)


def decode_payload(payload):
    try:
        import msgspec
    except ImportError:
        import msgpack  # optional alternative, only if already available
        value = msgpack.unpackb(payload, raw=False, strict_map_key=False)
    else:
        value = msgspec.msgpack.decode(payload)
    # EventBatch is array-like in the upstream example. Also accept a map.
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        ts, events = value[0], value[1]
    elif isinstance(value, dict) and 'ts' in value and 'events' in value:
        ts, events = value['ts'], value['events']
    else:
        raise ValueError(f'Unknown KV event batch format: {type(value).__name__}')
    if not isinstance(events, list) or any(not isinstance(e, dict) or 'type' not in e for e in events):
        raise ValueError('Unexpected KV event encoding; inspect installed kv_events.py')
    return ts, events


def json_default(value):
    if isinstance(value, bytes):
        return {'bytes_hex': value.hex()}
    raise TypeError(f'Cannot serialize {type(value).__name__}')


def replay_from(endpoint, start):
    """ROUTER/DEALER envelope follows the v0.34.0 _service_replay implementation."""
    import zmq
    context = zmq.Context.instance()
    sock = context.socket(zmq.DEALER)
    sock.setsockopt(zmq.LINGER, 0)
    sock.setsockopt(zmq.RCVTIMEO, 10000)
    sock.setsockopt(zmq.SNDTIMEO, 10000)
    sock.connect(endpoint)
    records = []
    try:
        sock.send_multipart([b'', start.to_bytes(8, 'big')])
        expected = start
        while True:
            frames = sock.recv_multipart()
            if len(frames) != 4 or frames[0] != b'' or len(frames[2]) != 8:
                raise RuntimeError(f'Unexpected replay framing: {[len(x) for x in frames]}')
            _, topic, seq_bytes, payload = frames
            if not payload:
                if seq_bytes != b'\xff' * 8:
                    raise RuntimeError('Invalid end-of-replay marker')
                return records
            seq = int.from_bytes(seq_bytes, 'big')
            if seq != expected:
                raise RuntimeError(f'KV event stream gap: expected {expected}, got {seq}')
            ts, events = decode_payload(payload)
            records.append({'seq': seq, 'topic': topic.decode(errors='replace'),
                            'ts': ts, 'events': events})
            expected += 1
    finally:
        sock.close()


def collect(endpoint, cursor, label, raw_file):
    """Drain replay buffer until two consecutive empty snapshots; preserve ordering."""
    records, quiet = [], 0
    for _ in range(20):
        batch = replay_from(endpoint, cursor)
        for record in batch:
            raw_file.write(json.dumps({'case': label, **record}, default=json_default) + '\n')
        raw_file.flush()
        records.extend(batch)
        cursor += len(batch)
        quiet = 0 if batch else quiet + 1
        if quiet >= 2:
            return cursor, records
        time.sleep(0.25)
    raise RuntimeError(f'KV event replay did not become quiet after {label}')


def flatten(records):
    return [event for record in records for event in record['events']]


def key(group, h):
    # Single full-attention group in this experiment. Keep group in the key.
    return (group, h)


def stored_entries(events):
    """Extract complete 16-token blocks; a store report can also mean reuse."""
    for event in events:
        if event['type'] != 'BlockStored':
            continue
        hashes, tokens, size = event['block_hashes'], event['token_ids'], event['block_size']
        if size != BLOCK or len(tokens) != size * len(hashes):
            continue
        group = event.get('group_idx')
        parent = event.get('parent_block_hash')
        for i, h in enumerate(hashes):
            yield key(group, h), parent, tuple(tokens[i*size:(i+1)*size])
            parent = h


def identify_hot(events, prompt):
    # Recover the exact prefix by matching each token block AND its parent hash.
    entries = list(stored_entries(events))
    groups = {k[0] for k, _, _ in entries}
    chains = []
    for group in groups:
        chain, parent = [], None
        for start in range(0, PREFIX, BLOCK):
            chunk = tuple(prompt[start:start+BLOCK])
            candidates = {k for k, p, t in entries if k[0] == group and p == parent and t == chunk}
            if len(candidates) != 1:
                break
            k = next(iter(candidates))
            chain.append(k)
            parent = k[1]
        if len(chain) == PREFIX // BLOCK:
            chains.append(chain)
    if len(chains) != 1 or len(set(chains[0])) != PREFIX // BLOCK:
        raise RuntimeError('Could not reconstruct one complete 128-block hot hash chain; raw events retained')
    return chains[0]


def event_counts(events, hot, live):
    removed, stored, clears = set(), set(), 0
    removed_total, stored_total = 0, 0
    for event in events:
        typ = event['type']
        if typ == 'AllBlocksCleared':
            clears += 1
            live.clear()
        elif typ in ('BlockStored', 'BlockRemoved'):
            ks = {key(event.get('group_idx'), h) for h in event['block_hashes']}
            if typ == 'BlockStored':
                stored_total += len(event['block_hashes'])
                stored |= ks & hot
                live.update(ks & hot)
            else:
                removed_total += len(event['block_hashes'])
                removed |= ks & hot
                live.difference_update(ks & hot)
        else:
            raise RuntimeError(f'Unknown KV event type: {typ}')
    return {'stored_hash_reports': stored_total, 'removed_hash_reports': removed_total,
            'hot_stored_distinct': len(stored), 'hot_removed_distinct': len(removed),
            'hot_hashes_observed_live': len(live), 'all_blocks_cleared': clears}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True, type=Path)
    parser.add_argument('--endpoint', default='tcp://127.0.0.1:5558')
    args = parser.parse_args()
    saved = json.loads(args.inputs.read_text())
    workload = saved['prompts']
    validate_workload(workload)
    run_dir = Path('results') / f'kv_event_audit_{time.time_ns()}'
    run_dir.mkdir(parents=True)
    (run_dir / 'inputs.json').write_text(json.dumps(saved))
    (run_dir / 'run_config.json').write_text(json.dumps({'input_source': str(args.inputs),
        'endpoint': args.endpoint, 'base_url': BASE, 'order': LABELS,
        'purpose': 'diagnostic only; event tracing and inter-request drain enabled'}, indent=2))
    print('output:', run_dir, flush=True)
    raw, initial = snapshot()
    (run_dir / 'initial.prom').write_text(raw)
    for n in ('vllm:num_requests_running', 'vllm:num_requests_waiting',
              'vllm:prompt_tokens_total'):
        if initial.get(n) != 0:
            raise RuntimeError(f'Requires a freshly started idle server: {n}={initial.get(n)}')
    rows, cursor, hot, live = [], 0, set(), set()
    with (run_dir / 'kv_events.jsonl').open('w') as raw_file:
        cursor, _ = collect(args.endpoint, cursor, 'initial', raw_file)
        for label in LABELS:
            metrics = run_case(run_dir, label, workload[label])
            cursor, records = collect(args.endpoint, cursor, label, raw_file)
            events = flatten(records)
            if label == 'hot_seed':
                chain = identify_hot(events, workload[label])
                hot = set(chain)
                (run_dir / 'hot_hashes.json').write_text(json.dumps(chain, default=json_default, indent=2))
            counts = event_counts(events, hot, live)
            row = {**metrics, 'event_batches': len(records), **counts}
            rows.append(row)
            (run_dir / 'summary.json').write_text(json.dumps(rows, indent=2))
            print(json.dumps(row), flush=True)
            if not row['metrics_single_request_valid'] or row['prefix_queries'] is None or row['prefix_queries'] <= 0:
                raise RuntimeError('Single-request attribution/APC validation failed')
            if label == 'hot_seed' and len(live) != PREFIX // BLOCK:
                raise RuntimeError('Hot hash chain not fully observed after seed')
            if label == 'hot_before_pressure' and row['prefix_hits'] != PREFIX:
                raise RuntimeError('Hot prefix did not hit before pressure')
            if label not in HOT_LABELS and row['prefix_hits'] != 0:
                raise RuntimeError('Unexpected cold hit')
            if counts['all_blocks_cleared']:
                raise RuntimeError('Unexpected cache reset during diagnostic run')
    print('Hot/pressure event summary:', flush=True)
    for row in rows:
        if row['case'] in HOT_LABELS or row['case'].startswith('high_cold_'):
            print(row['case'], 'hits=', row['prefix_hits'],
                  'hot_removed=', row['hot_removed_distinct'],
                  'observed_live=', row['hot_hashes_observed_live'], flush=True)
    print('Diagnostic complete. Event-based residency is an observation, not physical block IDs.', flush=True)


if __name__ == '__main__':
    main()
