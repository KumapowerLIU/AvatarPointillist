"""Build a representative *real* AR prefix on CPU, without averaging face IDs.

The output has 4 tokens per point and no BOS; test_ar.py adds its four BOS.
Use --canonical-dir for precomputed .npz files containing xyz and binding, or
--input-root for the original GSAFitting/<id>/point_cloud/iteration_600000 layout.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

GLOBAL_MIN = np.array([-0.37134886, -0.26413554, -0.3435335], dtype=np.float32)
GLOBAL_MAX = np.array([0.30597788, 0.21042103, 0.12734485], dtype=np.float32)


def quantize_coords_numpy(coords, num_bins=1024, coord_range=(0.0, 1.0)):
    lo, hi = coord_range
    if num_bins < 2 or not np.all(np.asarray(hi) > np.asarray(lo)):
        raise ValueError('Quantization needs increasing bounds and at least two bins')
    return np.floor(np.clip((coords-lo)/(hi-lo), 0, 1)*(num_bins-1)).astype(np.int64)


def sort_point_cloud(xyz, binding, bound_lower=GLOBAL_MIN, bound_upper=GLOBAL_MAX,
                     coord_bins=1024, num_faces=10144):
    xyz = np.asarray(xyz, dtype=np.float32)
    binding = np.asarray(binding)
    lo, hi = np.asarray(bound_lower, dtype=np.float32), np.asarray(bound_upper, dtype=np.float32)
    if lo.shape != (3,) or hi.shape != (3,) or not np.isfinite([lo, hi]).all() or not np.all(hi > lo):
        raise ValueError('global_min must be finite and below global_max on every axis')
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError('Expected finite nonempty xyz [N,3]')
    if binding.ndim == 2 and binding.shape[1] == 1:
        binding = binding[:, 0]
    if binding.shape != (len(xyz),) or not np.isfinite(binding).all() or not np.equal(binding, np.floor(binding)).all():
        raise ValueError('Expected one integer binding ID per point')
    if (binding < 0).any() or (binding >= num_faces).any():
        raise ValueError('Binding ID outside the trained face vocabulary')
    coords = quantize_coords_numpy((xyz-lo)/(hi-lo), coord_bins)
    order = np.lexsort((coords[:, 2], coords[:, 0], coords[:, 1]))
    return np.column_stack((coords[order], binding[order].astype(np.int64)+coord_bins)).reshape(-1)


def choose_real_prefix(samples, prefix_points=249, coord_bins=1024, num_faces=10144):
    """Choose the real prefix nearest the all-sample mean of XYZ tokens only."""
    if prefix_points < 1 or not samples:
        raise ValueError('Need positive prefix_points and at least one sample')
    prefixes, ids = [], []
    for sample_id, sequence in samples:
        sequence = np.asarray(sequence)
        if sequence.ndim != 1 or sequence.size % 4 or sequence.size < 4*prefix_points:
            raise ValueError(f'{sample_id}: incomplete or too-short point sequence')
        if not np.isfinite(sequence).all() or not np.equal(sequence, np.floor(sequence)).all():
            raise ValueError(f'{sample_id}: non-integer sequence')
        points = sequence.reshape(-1, 4)
        if (points[:, :3] < 0).any() or (points[:, :3] >= coord_bins).any():
            raise ValueError(f'{sample_id}: coordinate token outside vocabulary')
        if (points[:, 3] < coord_bins).any() or (points[:, 3] >= coord_bins+num_faces).any():
            raise ValueError(f'{sample_id}: binding token outside vocabulary')
        order = np.lexsort((points[:, 2], points[:, 0], points[:, 1]))
        if not np.array_equal(points[:, :3], points[order, :3]):
            raise ValueError(f'{sample_id}: sequence is not in training yxz order')
        prefixes.append(points[:prefix_points].astype(np.int64, copy=True))
        ids.append(str(sample_id))
    candidates = np.stack(prefixes)
    mean_xyz = candidates[:, :, :3].astype(np.float64).mean(axis=0)
    distance = ((candidates[:, :, :3]-mean_xyz)**2).mean(axis=(1, 2))
    # A stable tie-breaker independent of filesystem enumeration order.
    selected = min(range(len(ids)), key=lambda i: (float(distance[i]), ids[i]))
    return candidates[selected].reshape(-1).copy(), dict(
        strategy='real_prefix_nearest_all_sample_xyz_token_mean', sample_count=len(ids),
        selected_id=ids[selected], prefix_points=prefix_points, bos_tokens=0,
        binding_averaged=False, candidate_distances={sid: float(d) for sid, d in zip(ids, distance)})


def save_prefix(output, tokens, metadata):
    output = Path(output)
    sidecar = output.with_suffix('.json')
    if output.suffix != '.npy':
        raise ValueError('Output must end with .npy')
    if output.resolve() == Path(__file__).with_name('sequence_mean_floor.npy').resolve():
        raise ValueError('The original sequence_mean_floor.npy is protected')
    if output.exists() or sidecar.exists():
        raise FileExistsError(f'Refuse to overwrite {output} or {sidecar}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as f:
        np.save(f, np.asarray(tokens, dtype=np.int64), allow_pickle=False)
    metadata = {**metadata, 'output_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}
    with sidecar.open('x') as f:
        json.dump(metadata, f, indent=2)
        f.write('\n')


def load_gsa_samples(root, assets, iteration):
    """Same neutral canonical conversion as datasetgpt.py; CPU and lazy imports."""
    import torch
    from plyfile import PlyData
    from avatarpointillist.argeometry.dataset.data_utils import compute_face_orientation
    from avatarpointillist.flame_condition.flame import FlameHead
    if assets is None:
        raise ValueError('--flame-assets is required with --input-root')
    model = FlameHead(300, 100, flame_model_path=str(assets/'flame2023.pkl'),
        flame_lmk_embedding_path=str(assets/'landmark_embedding_with_eyes.npy'),
        flame_template_mesh_path=str(assets/'head_template_mesh.obj'),
        flame_mask_path=str(assets/'FLAME_masks.pkl')).cpu().eval()
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        base = folder/'point_cloud'/f'iteration_{iteration}'
        vertex = PlyData.read(base/'point_cloud.ply').elements[0]
        xyz = np.stack([np.asarray(vertex[a]) for a in ('x', 'y', 'z')], axis=1)
        names = sorted((p.name for p in vertex.properties if p.name.startswith('binding_')),
                       key=lambda n: int(n.split('_')[-1]))
        if len(names) != 1:
            raise ValueError(f'{folder}: expected one binding channel, got {names}')
        binding = np.asarray(vertex[names[0]])
        fp = np.load(base/'flame_param.npz', allow_pickle=False)
        with torch.no_grad():
            _, cano = model(torch.from_numpy(fp['shape'])[None].float(),
                *[torch.zeros(fp[k][[0]].shape) for k in
                  ('expr','rotation','neck_pose','jaw_pose','eyes_pose','translation')],
                zero_centered_at_root_node=False, return_landmarks=False,
                return_verts_cano=True, static_offset=None, dynamic_offset=None)
            center = cano[:, model.faces].mean(dim=-2).squeeze(0)
            orient, scale = compute_face_orientation(cano.squeeze(0), model.faces.squeeze(0), return_scale=True)
            b = torch.as_tensor(binding, dtype=torch.long)
            xyz = (torch.bmm(orient[b], torch.from_numpy(xyz).float()[..., None]).squeeze(-1)*scale[b]+center[b]).numpy()
        yield folder.name, xyz, binding


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--input-root', type=Path)
    group.add_argument('--canonical-dir', type=Path, help='All *.npz with canonical xyz and binding')
    parser.add_argument('--flame-assets', type=Path)
    parser.add_argument('--iteration', type=int, default=600000)
    parser.add_argument('--prefix-points', type=int, default=249)
    parser.add_argument('--coord-bins', type=int, default=1024)
    parser.add_argument('--num-faces', type=int, default=10144)
    parser.add_argument('--global-min', nargs=3, type=float, default=GLOBAL_MIN.tolist())
    parser.add_argument('--global-max', nargs=3, type=float, default=GLOBAL_MAX.tolist())
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError(f'Refuse existing output: {args.output}')
    if args.canonical_dir:
        samples = []
        for path in sorted(args.canonical_dir.glob('*.npz')):
            with np.load(path, allow_pickle=False) as data:
                samples.append((path.stem, data['xyz'], data['binding']))
    else:
        samples = load_gsa_samples(args.input_root, args.flame_assets, args.iteration)
    sequences = [(name, sort_point_cloud(xyz, binding, args.global_min, args.global_max,
                                         args.coord_bins, args.num_faces)) for name, xyz, binding in samples]
    tokens, metadata = choose_real_prefix(sequences, args.prefix_points, args.coord_bins, args.num_faces)
    metadata.update(global_min=args.global_min, global_max=args.global_max,
                    coord_bins=args.coord_bins, num_faces=args.num_faces,
                    input_root=str((args.canonical_dir or args.input_root).resolve()),
                    token_order='x,y,z,binding+coord_bins; points sorted y,x,z')
    save_prefix(args.output, tokens, metadata)
    print(json.dumps(metadata, indent=2))


if __name__ == '__main__':
    main()
