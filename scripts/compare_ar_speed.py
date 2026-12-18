"""Check test_ar.py exports on CPU, including every predictor feature bit.

python scripts/compare_ar_speed.py BASELINE_SAMPLE_DIR FAST_SAMPLE_DIR [--prefix-only]

Use --prefix-only when the candidate was generated with a shorter token cap.
Elapsed time includes conditioning and export. Only compare equal-length runs.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np


# Compare the actual window and sampling settings, independent of implementation.
SETTINGS = (
    'seed', 'window_size_effective', 'temperature', 'topk', 'topp_argument',
    'topp_used', 'eos_stop_enabled', 'eos_allowed_at_all_token_positions',
    'n_discrete_size', 'num_faces', 'global_min', 'global_max', 'n_sample_points',
)


def _load(directory):
    meta = json.loads((directory / 'generation.json').read_text(encoding='utf8'))
    if meta['status'] != 'complete':
        raise ValueError('Incomplete generation')
    name = meta['ar_feature_file']
    if Path(name).name != name or not name.endswith('_embed.npy'):
        raise ValueError('Expected a local *_embed.npy filename')
    ids = np.load(directory / (name[:-len('_embed.npy')] + '.npy'), allow_pickle=False)
    features = np.load(directory / name, allow_pickle=False, mmap_mode='r')
    if ids.ndim != 2 or ids.shape[0] != 1 or ids.dtype.kind not in 'iu':
        raise ValueError('Expected [1, tokens] integer IDs')
    if features.shape != (1, ids.size - 1, 1024) or features.dtype != np.float32:
        raise ValueError('Expected [1, tokens - 1, 1024] FP32 predictor features')

    params = meta['parameters']
    prompt, cap = meta['prompt_tokens'], params['max_new_tokens']
    generated = ids.size - prompt
    if (prompt < 4 or prompt % 4 or cap <= 0 or cap % 4 or
            not 0 <= generated <= cap or generated % 4):
        raise ValueError('Invalid prompt, output length or cap')
    if not np.all(ids[0, :4] == params['n_discrete_size'] + params['num_faces']):
        raise ValueError('Incorrect initial BOS tokens')
    prefix = meta.get('prefix')
    if meta['prompt_mode'] == 'explicit_npy' and (
            not prefix or prefix['prompt_tokens'] != prompt or not prefix['sha256']):
        raise ValueError('Invalid explicit prefix metadata')

    gen = meta.get('generation', {})
    stop = gen['stop_reason'] if params['eos_stop_enabled'] else 'token_cap'
    if (stop not in ('token_cap', 'eos') or (stop == 'token_cap') != (generated == cap)
            or gen.get('actual_new_tokens', generated) != generated
            or gen.get('max_new_tokens', cap) != cap
            or gen.get('window_size', params['window_size_effective']) != params['window_size_effective']
            or gen.get('feature_rows', ids.size - 1) != ids.size - 1):
        raise ValueError('Generation metadata disagrees with saved arrays or settings')
    elapsed = float(meta['elapsed_seconds'])
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise ValueError('Expected positive elapsed_seconds')
    timing = dict(elapsed_seconds=elapsed, new_tokens=generated, stop_reason=stop,
                  max_new_tokens=cap, tokens_per_second=generated / elapsed)
    return meta, ids[0], features[0], timing


def _features(a, b):
    # Compare bit patterns, including signed zero. Keep scratch space bounded
    # even for full 120999-row files on shared storage.
    first = None
    peak = 0.
    for start in range(0, len(b), 1024):
        x, y = a[start:min(start + 1024, len(b))], b[start:start + 1024]
        if not (np.isfinite(x).all() and np.isfinite(y).all()):
            raise ValueError('Non-finite predictor feature')
        changes = x.view(np.uint32) != y.view(np.uint32)
        if changes.any():
            if first is None:
                row, column = divmod(int(changes.argmax()), x.shape[1])
                first = [start + row, column]
            peak = max(peak, float(np.abs(np.subtract(x, y, dtype=np.float64)).max()))
    return first, peak


def compare(baseline, candidate, prefix_only=False):
    a, ids, emb, before = _load(Path(baseline))
    b, new_ids, new_emb, after = _load(Path(candidate))
    for key in ('sample_id', 'prompt_mode', 'prompt_tokens', 'ar_feature_file'):
        if a[key] != b[key]:
            raise ValueError(f'Inconsistent {key}')
    for key in SETTINGS:
        if a['parameters'][key] != b['parameters'][key]:
            raise ValueError(f'Inconsistent {key}')
    if (a.get('prefix') or {}).get('sha256') != (b.get('prefix') or {}).get('sha256'):
        raise ValueError('Inconsistent prefix SHA256')
    if ids.dtype != new_ids.dtype:
        raise ValueError('Inconsistent token dtype')
    if prefix_only:
        if (after['max_new_tokens'] > before['max_new_tokens'] or len(new_ids) > len(ids)
                or after['new_tokens'] == 0
                or (after['stop_reason'] == 'eos' and len(new_ids) < len(ids))):
            raise ValueError('Expected a shorter capped run, not a longer run or premature EOS')
    elif any(before[k] != after[k] for k in ('max_new_tokens', 'new_tokens', 'stop_reason')):
        raise ValueError('Inconsistent token caps, lengths or stop reasons')

    prompt = a['prompt_tokens']
    changes = np.flatnonzero(ids[:len(new_ids)] != new_ids)
    first = int(changes[0]) if changes.size else None
    feature, peak = _features(emb, new_emb)
    passed = first is None and feature is None
    return dict(
        status='PASS' if passed else 'FAIL', sample_id=a['sample_id'],
        prefix_only=prefix_only, prompt_tokens=prompt, prompt_equal=first is None or first >= prompt,
        tokens_compared=len(new_ids), mismatched_tokens=int(changes.size),
        first_token_mismatch_zero_based=first,
        first_new_token_mismatch_one_based=(first - prompt + 1 if first is not None and first >= prompt else None),
        feature_rows_compared=len(new_emb), features_bitwise_equal=feature is None,
        first_feature_mismatch_zero_based=feature, max_abs_feature_diff=peak,
        baseline=before, candidate=after,
        speedup=(before['elapsed_seconds'] / after['elapsed_seconds'] if passed and not prefix_only else None),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--prefix-only', action='store_true')
    args = parser.parse_args()
    try:
        report = compare(args.baseline, args.candidate, args.prefix_only)
    except (OSError, ValueError, KeyError, TypeError, EOFError, AttributeError) as error:
        report = dict(status='INVALID', error=str(error))
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0 if report['status'] == 'PASS' else 1


if __name__ == '__main__':
    raise SystemExit(main())
