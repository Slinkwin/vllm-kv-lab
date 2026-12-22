"""Offline verification of the published Ascend numerical evidence (standard library)."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / 'data' / name).read_text(encoding='utf-8'))


def close(actual, expected):
    assert math.isclose(actual, expected, rel_tol=1e-10, abs_tol=1e-9), (actual, expected)


def change(original, new):
    return 100 * (new / original - 1)


def percentile(values, q):
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    index = int(position)
    return ordered[index] + (ordered[min(index + 1, len(ordered) - 1)] - ordered[index]) * (position - index)


def check_files():
    manifest = json.loads((ROOT / 'manifest.json').read_text(encoding='utf-8'))
    for path, expected in manifest.items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == expected, path
    provenance = read('source_provenance.json')
    for path, key in (
        ('snapshots/packed_cann91.py', 'backport_sha256'),
        ('snapshots/n05_funasr.py', 'n05_sha256'),
        ('snapshots/n06_funasr.py', 'n06_sha256'),
        ('bench/funasr_ascend/kernels/funasr_fsmn_npu.py', 'kernel_sha256'),
    ):
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == provenance[key], path
    print(f'Verified {len(manifest)} files and the exact model/kernel snapshots by SHA256.')


def check_accuracy(run):
    assert len(run['accuracy_counts']) == run['request_count']
    for lang, metric in (('en', 'wer'), ('zh', 'cer')):
        errors = sum(row[1] for row in run['accuracy_counts'] if row[0] == lang)
        units = sum(row[2] for row in run['accuracy_counts'] if row[0] == lang)
        expected = run['summary'][metric]
        assert errors == expected['errors'] and units == expected['reference_units']
        close(errors / units, expected['rate'])


def check_microbench():
    smoke = read('n00_smoke.json')
    assert len(smoke) == 5 and all(test['status'] == 'pass' for test in smoke.values())
    corrections = read('n04_triton_fixed_quick/correctness.json')
    assert len(corrections) == 11
    for row in corrections:
        for mode in ('bucket', 'padded', 'triton_persistent', 'triton_grid'):
            assert row[mode]['exact'] and row[mode]['max_abs'] == 0
    sweep = read('n04_tile_sweep/microbench.json')
    values = sweep['b16_mixed']['sweep']
    assert len(values) == 8
    assert min(values, key=lambda k: values[k]['event_median_ms']) == 'grid_64x64'
    print('N00 5/5 pass; N04 11 BF16 cases exact; 64x64 fastest of 8 Grid tiles at mixed B16.')


def check_encoder():
    rows = read('real_encoder.json')
    assert len(rows) == 66
    for size in (1, 2, 16):
        group = [r for r in rows if r['batch'] == size]
        assert len(group) == 22
        results = {}
        for mode, counter in (('native', 'native'), ('padded', 'batched_conv'), ('triton', 'triton')):
            assert all(r['diff_vs_native'][mode]['exact'] for r in group)
            assert all(r['diff_vs_native'][mode]['max_abs'] == 0 for r in group)
            assert all(r['fsmn_exec_counts'][mode][counter] == 70 for r in group)
            assert all(r['fsmn_exec_counts'][mode]['fallback'] == 0 for r in group)
            results[mode] = median(median(t['wall_ms'] for t in r['modes'][mode]) for r in group)
        a, b, c = (results[m] for m in ('native', 'padded', 'triton'))
        print(f'B{size} wall ms: A1={a:.2f} A4={b:.2f} A2={c:.2f}; '
              f'A2 vs A1 {change(a, c):+.2f}%, vs A4 {change(b, c):+.2f}%')
    pilot = read('pilot_trace.json')
    triton = read('triton_trace.json')['triton']
    assert median(pilot['native']['tasks_per_step'].values()) == 17310
    assert median(pilot['padded']['tasks_per_step'].values()) == 2820
    assert triton['types']['_varlen_fsmn_grid_kernel']['median_count'] == 70
    print('All 66 batches bit-exact; real Triton execution and fallback counters verified.')


def check_offline():
    audio_s = read('input_signature.json')['holdout']['duration']
    fixed = read('fixed.json')
    assert set(fixed) == {'native', 'padded', 'triton'}
    reference = fixed['native']
    for mode, run in fixed.items():
        assert run['request_count'] == 352 and run['match']['same_tokens'] == 352
        assert run['ordered_token_sha256'] == reference['ordered_token_sha256']
        assert run['ordered_input_sha256'] == reference['ordered_input_sha256']
        assert run['ordered_text_sha256'] == reference['ordered_text_sha256']
        assert run['fsmn_exec_counts']['fallback'] == 0
        check_accuracy(run)
        close(run['rtfx'], audio_s / run['seconds'])
        print(f'Fixed B16 {mode}: {run["rtfx"]:.3f} RTFx, {run["seconds"]:.3f}s')

    rows = read('continuous.json')
    assert len(rows) == 6
    for run in rows:
        assert run['request_count'] == 352 and run['first_native_match']['same_tokens'] == 352
        assert run['ordered_token_sha256'] == rows[0]['ordered_token_sha256']
        assert run['ordered_input_sha256'] == rows[0]['ordered_input_sha256']
        assert run['ordered_text_sha256'] == rows[0]['ordered_text_sha256']
        assert run['fsmn_exec_counts']['fallback'] == 0
        assert run['fsmn_exec_counts'][run['mode']] == 17360
        check_accuracy(run)
        close(run['rtfx'], audio_s / run['seconds'])
    for pair in (1, 2, 3):
        group = {row['mode']: row['rtfx'] for row in rows if row['pair'] == pair}
        print(f'Continuous pair {pair}: {group["native"]:.3f} -> {group["triton"]:.3f}, '
              f'{change(group["native"], group["triton"]):+.2f}%')
    a, b = (median(row['rtfx'] for row in rows if row['mode'] == mode) for mode in ('native', 'triton'))
    print(f'Continuous RTFx median: {a:.3f} -> {b:.3f} ({change(a, b):+.2f}%)')
    print(f'Mean encoder batch = {352 / (17360 / 70):.3f}')
    assert sum(read('pilot_a0_a1_match.json')['token_matches']) == 30


def check_http():
    output = {}
    for mode in ('native', 'hybrid'):
        run = read('http_' + mode + '.json')
        rows = run['rows']
        summary = run['summary']
        assert len(rows) == 352 and all(row['status'] == 200 and row['success'] for row in rows)
        elapsed = max(row['finish_s'] for row in rows)
        close(elapsed, summary['elapsed_s'])
        close(sum(row['duration'] for row in rows) / elapsed, summary['rtfx'])
        close(percentile([row['arrival_to_finish_ms'] for row in rows], .95), summary['arrival_to_finish_ms']['p95'])
        for lang, metric in (('en', 'wer'), ('zh', 'cer')):
            group = [r for r in rows if r['language'] == lang]
            close(sum(r['errors'] for r in group) / sum(r['reference_units'] for r in group), summary[metric]['rate'])
        output[mode] = summary
    flags = read('http_text_match_flags.json')
    assert len(flags) == 352 and sum(flags) == 346
    a, b = (output[m] for m in ('native', 'hybrid'))
    print(f'HTTP single pair: RTFx {a["rtfx"]:.3f} -> {b["rtfx"]:.3f} '
          f'({change(a["rtfx"], b["rtfx"]):+.2f}%); text match {sum(flags)}/{len(flags)}')


if __name__ == '__main__':
    check_files()
    check_microbench()
    check_encoder()
    check_offline()
    check_http()
