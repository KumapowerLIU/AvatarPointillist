"""CPU validation and duplicate reporting for the opt-in point generator."""
import numpy as np
from check_ar_prefix import _validate_point_tokens


def validate_fixed_output(ids, embedding_shape, prompt, cap, generation,
                          coord_bins=1024, num_faces=10144):
    ids, prompt = np.asarray(ids), np.asarray(prompt)
    if ids.ndim != 2 or ids.shape[0] != 1 or prompt.ndim != 2 or prompt.shape[0] != 1:
        raise ValueError('Expected single-sample token arrays')
    actual = ids.shape[1] - prompt.shape[1]
    if actual < 0 or actual > cap or actual % 4 or prompt.shape[1] % 4:
        raise ValueError('Output contains an incomplete point or exceeds the cap')
    if not np.array_equal(ids[:, :prompt.shape[1]], prompt):
        raise ValueError('Output changed the supplied prompt')
    if not np.all(ids[:, :4] == coord_bins + num_faces):
        raise ValueError('Expected four initial BOS tokens')
    if generation['actual_new_tokens'] != actual or generation['stop_reason'] not in ('eos', 'token_cap'):
        raise ValueError('Generation metadata does not match saved tokens')
    if generation['stop_reason'] == 'token_cap' and actual != cap:
        raise ValueError('Token cap completion has unexpected length')
    groups = _validate_point_tokens(ids[0, 4:], coord_bins, num_faces)
    if not len(groups):
        raise ValueError('EOS produced no geometry; preserve raw artifacts but do not run decoder')
    if tuple(embedding_shape) != (1, ids.shape[1] - 1, 1024):
        raise ValueError('Expected predictor features [1, tokens - 1, 1024]')
    return {
        'num_points': len(groups), 'retained_prefix_points': (prompt.shape[1] - 4) // 4,
        'new_points': actual // 4, 'decoder_feature_start': 3,
        'decoder_feature_rows': embedding_shape[1] - 3, 'decoder_feature_rows_per_point': 4,
        'raw_embedding_shape': list(embedding_shape), 'valid': True,
    }


def audit_duplicates(ids, prompt_tokens):
    """Report quantized duplicates, including prefix, without deleting any point."""
    groups = np.asarray(ids)[0, 4:].reshape(-1, 4)
    start = (prompt_tokens - 4) // 4
    result = {'action': 'report_only', 'all_points_retained': True}
    for name, rows in (('all', groups), ('generated', groups[start:])):
        unique_tuple = len(np.unique(rows, axis=0))
        unique_xyz = len(np.unique(rows[:, :3], axis=0))
        repeated = np.all(rows[1:] == rows[:-1], axis=1)
        longest = run = 1 if len(rows) else 0
        for same in repeated:
            run = run + 1 if same else 1
            longest = max(longest, run)
        result[name] = {
            'points': len(rows), 'duplicate_xyz_excess': len(rows) - unique_xyz,
            'duplicate_xyz_binding_excess': len(rows) - unique_tuple,
            'adjacent_identical_tuple_pairs': int(repeated.sum()),
            'longest_identical_tuple_run': longest,
        }
    return result
