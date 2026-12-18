"""CPU-only validation for an explicit raw xyz/binding AR prefix.

No clipping or reordering is performed. The original decoder retains prefix
points and consumes predictor features from row 3, four rows per output point.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np


MEAN_FLOOR_SHA256 = 'cb50bc92359f8597075616fac5e773d1b6fe5cafa446adbd8ddff726213b7770'


def add_height_rollback_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--height_rollback', '--height-rollback', action='store_true',
                       help='Enable Y rollback (default for greedy sequence_mean_floor.npy inference)')
    group.add_argument('--no_height_rollback', '--no-height-rollback', dest='height_rollback',
                       action='store_false', help='Disable Y rollback for this run')
    parser.set_defaults(height_rollback=None)


def resolve_height_rollback(args, prefix):
    """Default only the calibrated trajectory to rollback. Keep custom prompts opt-in."""
    compatible = (prefix is not None and prefix['prompt_tokens'] == 1000
                  and args.n_discrete_size == 1024 and args.temp == 0 and args.window_size == 9600)
    if args.height_rollback is None:
        return compatible and prefix['sha256'] == MEAN_FLOOR_SHA256
    if args.height_rollback and not compatible:
        raise ValueError('--height_rollback requires a 249-point --prefix_path, '
                         '1024 coordinate bins, temperature 0 and window 9600')
    return args.height_rollback


def _validate_point_tokens(tokens, coord_bins, num_faces):
    groups = tokens.reshape(-1, 4)
    if not ((groups[:, :3] >= 0) & (groups[:, :3] < coord_bins)).all():
        raise ValueError("xyz tokens must be in [0, coord_bins)")
    if not ((groups[:, 3] >= coord_bins) &
            (groups[:, 3] < coord_bins + num_faces)).all():
        raise ValueError("binding tokens must be in [coord_bins, coord_bins + num_faces)")
    return groups


def load_prefix_tokens(path, coord_bins=1024, num_faces=10144):
    """Load raw geometry tokens; BOS/EOS must not be present in this file."""
    path = Path(path).expanduser().resolve(strict=True)
    values = np.load(path, allow_pickle=False)
    if not isinstance(values, np.ndarray) or values.ndim != 1:
        raise ValueError("Prefix must be a one-dimensional .npy array")
    if not values.size or values.size % 4:
        raise ValueError("Prefix must contain nonempty complete xyz/binding groups")
    if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
        raise ValueError("Prefix must contain finite numeric tokens")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError("Prefix tokens must already be integral; no rounding is applied")
    groups = _validate_point_tokens(values, coord_bins, num_faces)
    tokens = values.astype(np.int64)
    xyz = groups[:, :3]
    previous, following = xyz[:-1], xyz[1:]
    # np.lexsort((z, x, y)): y, then x, then z. Record violations without repair.
    drops = ((following[:, 1] < previous[:, 1]) |
             ((following[:, 1] == previous[:, 1]) &
              ((following[:, 0] < previous[:, 0]) |
               ((following[:, 0] == previous[:, 0]) &
                (following[:, 2] < previous[:, 2])))))
    metadata = {
        "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "source_dtype": str(values.dtype), "raw_tokens": int(tokens.size),
        "prefix_points": int(tokens.size // 4), "bos_tokens_added": 4,
        "prompt_tokens": int(tokens.size + 4),
        "training_yxz_order_violations": int(drops.sum()),
        "token_order_preserved": True, "points_retained_in_output": True,
    }
    return tokens, metadata


def validate_output_contract(ids, embedding_shape, prompt, new_tokens,
                             coord_bins=1024, num_faces=10144):
    """Reject unusable decoder artifacts without changing original generation.

The original generation keeps prompts, predicts exactly new_tokens, and saves
one fewer feature row than token rows. EOS generation remains enabled upstream;
if it makes a tuple invalid, preserve raw files and fail instead of silently
dropping geometry and misaligning decoder features.
"""
    ids, prompt = np.asarray(ids), np.asarray(prompt)
    if ids.ndim != 2 or ids.shape[0] != 1 or prompt.ndim != 2 or prompt.shape[0] != 1:
        raise ValueError("Output validation currently requires batch size one")
    if new_tokens <= 0 or new_tokens % 4 or prompt.shape[1] % 4:
        raise ValueError("Prompt and token cap must contain complete groups")
    if ids.shape[1] != prompt.shape[1] + new_tokens:
        raise ValueError("Original token-cap generation returned an unexpected length")
    if not np.array_equal(ids[:, :prompt.shape[1]], prompt):
        raise ValueError("Generated IDs do not retain the supplied prompt")
    if not np.all(ids[:, :4] == coord_bins + num_faces):
        raise ValueError("Expected exactly four initial BOS tokens")
    groups = _validate_point_tokens(ids[0, 4:], coord_bins, num_faces)
    if (len(embedding_shape) != 3 or tuple(embedding_shape[:2]) != (1, ids.shape[1] - 1)
            or embedding_shape[2] != 1024):
        raise ValueError("Expected cached predictor embeddings with shape [1, tokens - 1, 1024]")
    return {
        "num_points": int(len(groups)),
        "retained_prefix_points": int((prompt.shape[1] - 4) // 4),
        "new_points": int(new_tokens // 4),
        "decoder_feature_start": 3,
        "decoder_feature_rows": int(embedding_shape[1] - 3),
        "decoder_feature_rows_per_point": 4,
        "raw_embedding_shape": list(embedding_shape),
        "valid": True,
    }


def self_test():
    good = np.array([1, 2, 3, 1024, 4, 5, 6, 1025], dtype=np.float64)
    checked = 0
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "prefix.npy"
        np.save(path, good)
        tokens, metadata = load_prefix_tokens(path)
        assert tokens.dtype == np.int64 and metadata["prompt_tokens"] == 12
        assert np.array_equal(tokens, good)
        checked += 1
        invalid = [good[:-1], good.reshape(2, 4), np.array([]),
                   np.array([1.5, 2, 3, 1024]), np.array([np.nan, 2, 3, 1024]),
                   np.array([1024, 2, 3, 1024]), np.array([1, 2, 3, 1023]),
                   np.array([1, 2, 3, 11168])]
        for values in invalid:
            np.save(path, values)
            try:
                load_prefix_tokens(path)
            except ValueError:
                checked += 1
            else:
                raise AssertionError("Invalid prefix was accepted")
        prompt = np.concatenate([np.full(4, 11168), tokens])[None]
        ids = np.concatenate([prompt, np.array([[7, 8, 9, 1026]])], axis=1)
        contract = validate_output_contract(ids, (1, 15, 1024), prompt, 4)
        assert contract["num_points"] == 3 and contract["decoder_feature_rows"] == 12
        checked += 1
        for bad_ids, shape in [(ids, (1, 16, 1024)), (ids, (1, 15, 512)),
                               (ids[:, :-1], (1, 14, 1024)),
                               (np.concatenate([prompt, [[11169, 8, 9, 1026]]], axis=1), (1, 15, 1024))]:
            try:
                validate_output_contract(bad_ids, shape, prompt, 4)
            except ValueError:
                checked += 1
            else:
                raise AssertionError("Misaligned decoder artifact was accepted")
        # Execute only the real __getitem__ AST with CPU stand-ins for the image
        # processor and FLAME sampler. No torch/model/module imports or GPU calls.
        dataset_path = Path(__file__).parent / 'avatarpointillist/argeometry/dataset/datasetgpt_test.py'
        tree = ast.parse(dataset_path.read_text())
        dataset_class = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                             and node.name == 'DataHeadARGPTTest')
        item = next(node for node in dataset_class.body if isinstance(node, ast.FunctionDef)
                    and node.name == '__getitem__')
        import os
        namespace = {'np': np, 'os': os, 'Image': SimpleNamespace(open=lambda _: None),
                     'to_rgb_image': lambda image: image}
        exec(compile(ast.Module(body=[item], type_ignores=[]), str(dataset_path), 'exec'), namespace)
        def unexpected_ply(*args):
            raise AssertionError('Explicit-prefix path attempted to load GT PLY')
        sample = SimpleNamespace(
            all_id=['076_FREE'], data={'076_FREE': {'img_path': 'portrait.png', 'flame_path': 'shape.npz'}},
            prefix_tokens=tokens, bos_token_id=11168, eos_token_id=11169,
            ply_load=unexpected_ply,
            dino_img_processor=lambda **kwargs: SimpleNamespace(pixel_values=np.zeros((1, 3, 2, 2))),
            get_pc_condition=lambda _: (np.ones((2, 3)), np.zeros((2, 3)), None))
        output = namespace['__getitem__'](sample, 0)
        assert np.array_equal(output['sequence'], prompt[0])
        assert output['sample_id'] == '076_FREE' and 'ply_path' not in output['source_paths']
        checked += 1
    return {"checks_passed": checked}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix_path", nargs="?")
    parser.add_argument("--expected_tokens", type=int, default=996)
    parser.add_argument("--coord_bins", type=int, default=1024)
    parser.add_argument("--num_faces", type=int, default=10144)
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        print(json.dumps(self_test(), indent=2))
    if args.prefix_path:
        tokens, metadata = load_prefix_tokens(args.prefix_path, args.coord_bins, args.num_faces)
        if tokens.size != args.expected_tokens:
            raise ValueError(f"Expected {args.expected_tokens} prefix tokens, got {tokens.size}")
        print(json.dumps(metadata, indent=2))
    elif not args.self_test:
        parser.error("Supply prefix_path or --self_test")


if __name__ == "__main__":
    main()
