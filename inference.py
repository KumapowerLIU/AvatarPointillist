"""Fit a portrait with Pixel3DMM, generate AR points and decode a Gaussian head."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from PIL import Image

from ar_output_audit import validate_fixed_output
from check_ar_prefix import MEAN_FLOOR_SHA256, load_prefix_tokens
from scripts.inference_support import STEM, check_id, decoder_source, save, sha, valid_media

ROOT = Path(__file__).resolve().parent
PREFIX = ROOT / 'sequence_mean_floor.npy'
FLAGS = dict(AP_CAMERA_FIX='1', AP_CROP_FIX='1', AP_DISPLAY_FIX='1', AP_ROTATE_GS='1',
             AP_STABLE_INTERP='1', AP_CLEAN_SHOULDERS='0', AP_AR_GRAPH='0', AP_AR_FIX='1')


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def check_portrait(image, mask, *, ar_only=False):
    with Image.open(image) as im:
        if ar_only:
            im.load()
            return
        require(im.format == 'PNG' and image.suffix == '.png' and im.mode in ('RGB', 'RGBA'),
                'Use an RGB or RGBA .png portrait')
        if im.mode == 'RGBA':
            require(mask is None, 'RGBA uses its alpha channel. Remove the external mask.')
            foreground = np.asarray(im.getchannel('A')) > 0
        else:
            require(mask is not None, 'An RGB portrait requires --mask (8-bit grayscale PNG)')
            with Image.open(mask) as fg:
                require(fg.size == im.size and fg.mode == 'L' and fg.format == 'PNG',
                        'Expected matching 8-bit grayscale PNG mask')
                foreground = np.asarray(fg) > 180
        require(foreground.any(), 'Empty foreground mask')
        im.load()


def inputs(image, mask, *, ar_only=False):
    params = image.with_name('canonical_flame_param.npz')
    with np.load(params, allow_pickle=False) as f:
        shape = f['shape']
        require(shape.shape == (300,) and shape.dtype.kind == 'f' and np.isfinite(shape).all(),
                'Expected 300 finite shape coefficients')
    check_portrait(image, mask, ar_only=ar_only)
    return dict(img_path=str(image), flame_path=str(params))


def fitted_portrait(original, folder):
    """Bind the fitted shape to the full-resolution source, including alpha."""
    report = json.loads((folder / 'identity.json').read_text())
    require(report['method'] == 'Pixel3DMM', 'Expected a Pixel3DMM identity')
    for name in ('portrait.png', 'canonical_flame_param.npz'):
        require(sha(folder / name) == report['files_sha256'][name], f'Changed fitted input {name}')
    portrait = folder / 'portrait.png'
    # PNG re-encoding can change metadata. Compare the actual pixels.
    with Image.open(original) as src, Image.open(portrait) as fit:
        require(src.mode == fit.mode and src.size == fit.size and
                np.array_equal(np.asarray(src), np.asarray(fit)),
                'The fitted portrait differs from --image')
    return portrait


def fit_portrait(args, folder):
    if folder.exists() or folder.is_symlink():
        raise FileExistsError(f'Preserving existing fit at {folder}')
    if not (args.pixel3dmm_root / 'scripts/network_inference.py').is_file():
        raise FileNotFoundError(
            f'Pixel3DMM checkout missing at {args.pixel3dmm_root}. See docs/pixel3dmm.md '
            'or use --identity provided with a matching canonical_flame_param.npz.')
    cmd = [str(args.pixel3dmm_python), '-m', 'scripts.fit_pixel3dmm',
           '--pixel3dmm-root', str(args.pixel3dmm_root), '--image', str(args.image),
           '--output', str(folder)]
    if args.check:
        cmd.append('--check')
    # Keep the fitting process and its CUDA allocations separate from AR.
    subprocess.run(cmd, check=True)
    if not args.check:
        args.image = fitted_portrait(args.image, folder)


def decode_portrait(args, case, folder):
    """A decoder retry must use the AR identity, even when fitting is unavailable."""
    _, ar = decoder_source(case, args.output)
    recorded = json.loads((ar / 'generation.json').read_text())['source_paths']
    fitted = Path(recorded['img_path']) == folder / 'portrait.png'
    method = 'pixel3dmm' if fitted else 'provided'
    require(args.identity in (None, method), f'AR used --identity {method}')
    if fitted:
        args.image = fitted_portrait(args.image, folder)
    return inputs(args.image, args.mask)


def motion_inputs(directory):
    """Check the time-major, synchronized 16-camera input before any slow AR job."""
    frames = json.loads((directory / 'transforms.json').read_text())['frames']
    require(0 < len(frames) <= 3000 and len(frames) % 16 == 0, 'Expected 16 cameras per timestep')
    frames = sorted(frames, key=lambda item: item['flame_param_path'])
    seen = set()
    size = (frames[0]['h'], frames[0]['w'])
    camera_ids = [frame['camera_index'] for frame in frames[:16]]
    require(len(set(camera_ids)) == 16 and min(size) > 0, 'Invalid camera set or resolution')
    for start in range(0, len(frames), 16):
        group = frames[start:start+16]
        name = group[0]['flame_param_path']
        require(name not in seen and all(f['flame_param_path'] == name for f in group)
                and [f['camera_index'] for f in group] == camera_ids,
                'Expected the same 16 cameras for every motion frame')
        seen.add(name)
        for f in group:
            extr = np.asarray(f['transform_matrix'])
            require((f['h'], f['w']) == size and extr.shape == (4, 4) and np.isfinite(extr).all()
                    and min(f['fl_x'], f['fl_y']) > 0
                    and np.isfinite([f[k] for k in ('fl_x', 'fl_y', 'cx', 'cy')]).all(),
                    'Inconsistent camera size or invalid pose/intrinsics')
        with np.load(directory / name, allow_pickle=False) as pose:
            for k, n in dict(expr=100, rotation=3, neck_pose=3, jaw_pose=3, eyes_pose=6, translation=3).items():
                value = pose[k]
                require(value.shape == (1, n) and np.isfinite(value).all(), f'Invalid {name} {k}')
    return len(frames)


def check_ar(case, run, source, receipt_required=True):
    _, ar = decoder_source(case, run)
    meta = json.loads((ar / 'generation.json').read_text())
    require(meta['status'] == 'complete' and meta['sample_id'] == case, 'Wrong or incomplete AR export')
    require(meta['checkpoint']['strict_load'] and meta['prompt_mode'] == 'explicit_npy',
            'Expected strictly loaded AR and a fixed prefix')
    for key, path in source.items():
        require(Path(meta['source_paths'][key]).resolve() == Path(path).resolve(),
                f'AR generated from another {key}')
    prefix, info = load_prefix_tokens(PREFIX)
    require(info['sha256'] == meta['prefix']['sha256'] == MEAN_FLOOR_SHA256, 'Unexpected prompt')
    prompt = np.r_[np.full(4, 11168), prefix][None]
    files = [STEM+'.npy', STEM+'_embed.npy', 'new_point_data.npy', 'gs_interp.npz']
    ids, features = [np.load(ar / f, mmap_mode='r') for f in files[:2]]
    p = meta['parameters']
    contract = validate_fixed_output(ids, features.shape, prompt, p['max_new_tokens'], meta['generation'])
    count = contract['num_points']
    require(count == meta['num_points'] and count > 249 and features.dtype == np.float32
            and np.isfinite(features).all(), 'Invalid point count or features')
    points = np.load(ar / files[2], allow_pickle=True).item()  # trusted local output only
    groups = ids[0, 4:].reshape(-1, 4)
    np.testing.assert_array_equal(points['binding'], groups[:, 3] - 1024)
    lo, hi = [np.asarray(p[k], dtype=np.float32) for k in ('global_min', 'global_max')]
    np.testing.assert_allclose(points['xyz'], groups[:, :3]/1023*(hi-lo)+lo, atol=2e-7)
    with np.load(ar / files[3]) as interp:
        weights = interp['my_lbs_weights']
        dirs = interp['my_shapedirs_up']
        require(weights.shape == (count, 5) and dirs.shape == (count, 3, 400)
                and np.isfinite(dirs).all() and np.isfinite(weights).all()
                and weights.min() >= -1.e-6 and weights.max() <= 1+1.e-6
                and np.max(np.abs(weights.sum(-1) - 1)) < 2.e-6, 'Invalid FLAME interpolation')
    receipt = run / (case+'-ar.json')
    data = dict(source=str(ar), contract=contract, sha256={f: sha(ar/f) for f in files},
                inputs={k: sha(v) for k, v in source.items()})
    if receipt.exists():
        require(json.loads(receipt.read_text()) == data, 'AR files or conditioning inputs changed')
    elif receipt_required:
        save(receipt, data)
    return ar


def _run_decoder(runner, teeth):
    """Apply the optional render-only refinement to this one decoder run."""
    if not teeth:
        runner.run()
        return {'dental_refinement': 'off'}

    from scripts.dental import refine_model
    report = {}

    def refine(head, shape, bind, model, lbs, dirs):
        refined, weights, directions, metadata = refine_model(head, shape, bind, model, lbs, dirs)
        require(len(refined.xyz) == len(weights) == len(directions) == metadata['gaussians'],
                'Refined Gaussian and skinning counts differ')
        report.update(metadata)
        return refined, weights, directions

    runner.model.refine_gaussians = refine
    try:
        runner.run()
    finally:
        del runner.model.refine_gaussians
    require('dental_refinement' in report, 'Missing dental refinement status')
    return report


def decode(args, case, ar, directory, count):
    from omegaconf import OmegaConf
    sys.path.insert(1, str(ROOT / 'avatarpointillist'))
    import torch
    from gstransformer.runners.infer.lam import LAMInferrer
    from gstransformer.utils.config import parse_configs

    require(torch.cuda.device_count() == 1, 'Expose one allocated CUDA device')
    torch.manual_seed(0)
    cfg = OmegaConf.load(ROOT / 'configs/inference_decoder.yaml')
    cfg.image_input = str(args.image.parent)
    cfg.input_image_name = args.image.name
    cfg.source_mask_path = str(args.mask) if args.mask else None
    cfg.motion_seqs_dir = str(args.motion) + '/'
    cfg.gs_input = str(ar)
    cfg.model_name = str(args.decoder_weights)
    cfg.output_dir = str(directory)
    diag = directory / 'diagnostics'
    cfg.diagnostics_dir = str(diag)
    directory.mkdir(parents=True, exist_ok=False)
    yaml = directory / 'decoder.yaml'
    OmegaConf.save(cfg, yaml)
    resolved = parse_configs(['--config', str(yaml)])
    start = time.monotonic()
    calls = Counter()
    with LAMInferrer(cfg=resolved) as runner, torch.no_grad():
        model = runner.model
        require(model.use_ar_embedding_as_condition and model.use_binding_as_condion,
                'Reference decoder requires AR features and binding')
        for i, layer in enumerate(model.transformer.layers):
            require(type(layer.attn.processor).__name__ == 'QKNormJointAttnProcessor2_0',
                    'Expected normalized joint attention')
            for name in ('norm_q', 'norm_k', 'norm_added_q', 'norm_added_k'):
                getattr(layer.attn, name).register_forward_hook(
                    lambda *a, k=f'{i}.{name}': calls.update([k]))
        dental = _run_decoder(runner, args.teeth)
    require(len(calls) == 40 and min(calls.values()) >= 1, 'Missing attention normalization')
    raw = np.load(diag / 'raw_rgb_float32.npy', mmap_mode='r')
    require(raw.ndim == 4 and raw.shape[0] == count and raw.shape[-1] == 3
            and all(np.isfinite(frame).all() for frame in raw), 'Invalid rendered frames')
    canonical = diag / 'canonical_gaussian_000.npz'
    with np.load(canonical) as gs:
        dental.setdefault('gaussians', len(gs['xyz']))
        require(all(np.isfinite(gs[k]).all() for k in gs.files) and gs['scaling'].min() > 0
                and gs['opacity'].min() >= 0 and gs['opacity'].max() <= 1, 'Invalid Gaussians')
        np.testing.assert_allclose(np.linalg.norm(gs['rotation'], axis=-1), 1, atol=1.e-5)
    require(len(list(directory.rglob('*.mp4'))) == 17, 'Expected 16 views and one grid')
    save(directory / 'decoder-complete.json',
         dict(case=case, flags=FLAGS, elapsed_seconds=time.monotonic()-start,
              raw_shape=list(raw.shape), raw_sha256=sha(diag / 'raw_rgb_float32.npy'),
              canonical_sha256=sha(canonical), norm_calls=dict(calls), **dental))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all', 'ar', 'decode', 'verify'), default='all')
    parser.add_argument('--image', type=Path, help='Source portrait PNG')
    parser.add_argument('--identity', choices=('pixel3dmm', 'provided'),
                        help='Fit with Pixel3DMM (default) or use the sibling canonical_flame_param.npz. '
                             'Decode reuses the AR identity.')
    parser.add_argument('--pixel3dmm-root', type=Path,
                        default=os.environ.get('PIXEL3DMM_ROOT') or ROOT.parent / 'pixel3dmm',
                        help='External checkout (PIXEL3DMM_ROOT or ../pixel3dmm)')
    parser.add_argument('--pixel3dmm-python', type=Path,
                        default=os.environ.get('PIXEL3DMM_PYTHON') or sys.executable,
                        help='Fitting interpreter (PIXEL3DMM_PYTHON or current Python)')
    parser.add_argument('--mask', type=Path, help='Grayscale PNG for RGB source')
    parser.add_argument('--case', help='Defaults to the portrait folder name')
    parser.add_argument('--output', type=Path, required=True, help='Run root, never overwritten')
    parser.add_argument('--motion', type=Path, default=Path('toy_data/motion_demo/076_FREE'))
    parser.add_argument('--ar-weights', type=Path, default=Path('pretrain_model/checkpoint_ar.pth'))
    parser.add_argument('--decoder-weights', type=Path, default=Path('pretrain_model/gaussian_decoder'))
    parser.add_argument('--fast', action='store_true', help='Use the tested SM90 single-query kernel')
    parser.add_argument('--no-height-rollback', action='store_true')
    parser.add_argument('--no-teeth', dest='teeth', action='store_false',
                        help='Disable training-free teeth refinement during rendering')
    parser.add_argument('--check', action='store_true', help='CPU preflight only')
    args = parser.parse_args(argv)
    if args.stage == 'verify' and args.check:
        parser.error('Use --stage verify directly to validate the exported videos')
    if args.stage == 'decode' and (args.fast or args.no_height_rollback):
        parser.error('AR settings cannot change an existing export')
    if not args.image and (args.stage != 'verify' or not args.case):
        parser.error('--image is required except for --stage verify --case ID')
    for field in ('image', 'mask', 'motion', 'output', 'ar_weights', 'decoder_weights'):
        if getattr(args, field):
            setattr(args, field, getattr(args, field).expanduser().resolve())
    if args.stage in ('all', 'ar') and args.identity != 'provided':
        args.pixel3dmm_root = args.pixel3dmm_root.expanduser().resolve()
        # Resolving a venv's Python symlink would bypass that environment.
        args.pixel3dmm_python = args.pixel3dmm_python.expanduser().absolute()
    case = args.case or args.image.parent.name
    check_id(case)
    os.chdir(ROOT)
    os.environ.update(FLAGS)
    run = args.output
    directory = run / 'decoder' / case
    if args.stage == 'verify':
        from scripts.check_validation_media import verify
        review = run / 'review' / case
        if not valid_media(directory, review):
            result = verify(directory, review)
            save(review / 'media.json', result)
        require(valid_media(directory, review), 'Media verification failed')
        print('Verified both frames of all 16 views and the grid in', review)
        return
    identity_dir = run / 'identity' / case
    if args.stage == 'decode':
        source = decode_portrait(args, case, identity_dir)
    elif args.identity == 'provided':
        source = inputs(args.image, args.mask, ar_only=args.stage == 'ar')
    else:
        check_portrait(args.image, args.mask, ar_only=args.stage == 'ar')
    require(sha(PREFIX) == MEAN_FLOOR_SHA256, 'Reference prefix changed')
    if args.stage in ('all', 'decode'):
        count = motion_inputs(args.motion)
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(f'Preserving existing decoder output at {directory}')
        if not (args.decoder_weights / 'model.safetensors').is_file():
            raise FileNotFoundError(args.decoder_weights / 'model.safetensors')
    if args.stage in ('all', 'ar'):
        from omegaconf import OmegaConf
        cfg = OmegaConf.load('configs/inference_ar.yaml')
        for item in [cfg.face_npy_path, cfg.index_npy_path, cfg.point_encoder_ckpt_path,
                     *(Path(cfg.dino_path) / key for key in
                       ('config.json', 'model.safetensors', 'preprocessor_config.json')),
                     *(Path(cfg.flame_base_path) / key for key in
                       ('flame2023.pkl', 'head_template_mesh.obj', 'landmark_embedding_with_eyes.npy', 'FLAME_masks.pkl'))]:
            if not Path(item).is_file():
                raise FileNotFoundError(item)
        if not args.ar_weights.is_file():
            raise FileNotFoundError(args.ar_weights)
        manifest = run / 'inputs' / (case + '.json')
        if manifest.exists() or (run / 'ar' / case).exists() or (run / (case+'-ar.json')).exists():
            raise FileExistsError(f'Preserving existing inputs and AR in {run}')
        if args.identity != 'provided':
            fit_portrait(args, identity_dir)
            if not args.check:
                source = inputs(args.image, args.mask, ar_only=args.stage == 'ar')
        if not args.check:
            manifest.parent.mkdir(parents=True, exist_ok=True)
            with manifest.open('x') as f:
                json.dump({case: source}, f, indent=2)
            cmd = ['bash', 'scripts/run_fast_ar.sh'] if args.fast else [sys.executable, 'test_ar.py']
            cmd += ['--file_path_test', str(manifest), '--pretrained_weights', str(args.ar_weights),
                    '--output_dir', str(run/'ar')]
            if args.no_height_rollback:
                cmd.append('--no-height-rollback')
            subprocess.run(cmd, check=True, env=dict(os.environ, PYTHON=sys.executable))
    if args.check:
        if args.stage == 'decode':
            check_ar(case, run, source, receipt_required=False)
        print('Checked source and requested stage inputs for', case)
        return
    ar = check_ar(case, run, source)
    if args.stage in ('all', 'decode'):
        decode(args, case, ar, directory, count)
        print('Decoder output in', directory)


if __name__ == '__main__':
    main()
