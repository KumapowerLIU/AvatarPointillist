"""Turn a portrait into a downloadable, animated Gaussian head."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from scripts.inference_support import check_id, save, sha
from scripts.portrait_matte import prepare_portrait, save_preview

ROOT = Path(__file__).resolve().parent
FILES = ('portrait.png', 'mask.png', 'preview.png', 'flame_mesh.obj', 'point_cloud.ply',
         'gaussian_avatar.ply', 'rotation.mp4', 'animation.mp4')


def report(progress, fraction, text):
    print(f'[{fraction:.0%}] {text}', flush=True)
    if progress:
        progress(fraction, text)


def check_replay(frames, controls):
    """Catch missing replay assets and invalid motion before starting a GPU job."""
    import numpy as np
    from scripts.cpu_raster import _backend
    if frames < 0:
        raise ValueError('Use zero for the entire motion or a positive frame count')
    if controls is None:
        from scripts.drive_flame import load_controls
        _, weights, _ = load_controls(ROOT/'toy_data/flame/flame_assets')
        count = len(weights)
    else:
        with np.load(controls, allow_pickle=False) as params:
            count = len(params['expr'])
            for key, width in dict(expr=100, jaw_pose=3, eyes_pose=6, neck_pose=3,
                                   rotation=3, translation=3).items():
                value = params[key]
                if value.shape != (count, width) or not np.isfinite(value).all():
                    raise ValueError('Invalid FLAME controls for ' + key)
    if not count or frames > count:
        raise ValueError(f'The motion contains {count} frames. Choose a frame limit from 0 to {count}.')
    for fast in (False, True):
        _backend(fast)
    return frames or count


def generate(image, run, case, fast, progress, *, refine_teeth=True):
    """Run the release CLI in a clean process so AR releases CUDA before decoding."""
    cmd = [sys.executable, '-u', 'inference.py', '--image', str(image),
           '--case', case, '--output', str(run)]
    if fast:
        cmd.append('--fast')
    if not refine_teeth:
        cmd.append('--no-teeth')
    report(progress, .05, 'Fitting FLAME with Pixel3DMM')
    fit_step = 0
    error = ''
    with (run.parent/'inference.log').open('x') as log, subprocess.Popen(
            cmd, cwd=ROOT, env=dict(os.environ, PYTHONUNBUFFERED='1'),
            text=True, errors='replace', stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            match = re.search(r'\[AR\] tokens=(\d+)/(\d+)', line)
            if match:
                done, total = map(int, match.groups())
                report(progress, .12 + .62 * done / total, f'AR · {done:,} / {total:,} tokens')
            elif 'Loss ' in line:
                step = re.search(r'\b(\d+)/800\b', line)
                if step and int(step[1]) >= fit_step + 80:
                    fit_step = int(step[1])
                    report(progress, .05 + .05 * fit_step / 800, f'Fitting FLAME · {fit_step} / 800')
            elif 'Landmark reprojection error' in line:
                report(progress, .11, 'Loading the geometry model')
            elif 'Test completed!' in line:
                report(progress, .75, 'Decoding Gaussian appearance')
            elif re.match(r'^[A-Za-z]+Error: ', line):
                error = line.strip()[:260] + ' '
        if process.wait():
            raise RuntimeError(f'Inference failed. {error}See {log.name}')


def package(folder, metadata):
    files = {name: sha(folder/name) for name in FILES}
    save(folder/'demo.json', dict(metadata, sha256=files))
    part = folder/'avatar.zip.partial'
    with zipfile.ZipFile(part, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as bundle:
        for name in (*FILES, 'demo.json'):
            bundle.write(folder/name, name)
    part.replace(folder/'avatar.zip')


def finish(run, case, output, frames, controls, progress, metadata, *, refine_teeth=True):
    from scripts.demo_export import export_demo
    report(progress, .80, 'Exporting avatar and rendering motion')
    with tempfile.TemporaryDirectory(dir=output, prefix='.export-') as temp:
        stage = Path(temp)
        exported = export_demo(
            run, case, stage, frames=frames, controls=controls, refine_teeth=refine_teeth,
            progress=lambda value, msg: report(progress, .80 + .18 * value, msg)) or {}
        for name in FILES[2:]:
            if not (stage/name).is_file() or (stage/name).stat().st_size == 0:
                raise ValueError(f'Missing export {name}')
        for name in FILES[2:]:
            (stage/name).replace(output/name)
    meta = json.loads((run/'ar'/case/'generation.json').read_text())
    receipt = dict(metadata, case=case, points=meta['num_points'], prompt_tokens=meta['prompt_tokens'])
    for key in ('gaussians', 'dental_refinement', 'dental_reason'):
        if key in exported:
            receipt[key] = exported[key]
    package(output, receipt)
    status = receipt.get('dental_refinement')
    note = {'auto': 'Teeth refined', 'skipped': 'Teeth refinement skipped',
            'off': 'Teeth refinement off'}.get(status)
    if status == 'skipped' and receipt.get('dental_reason'):
        note += f" ({receipt['dental_reason']})"
    report(progress, 1., f'Avatar ready · {note}' if note else 'Avatar ready')
    return output


def run_demo(image, output, *, mask=None, fast=False, frames=0, progress=None,
             case='portrait', controls=None, refine_teeth=True):
    check_id(case)
    image = Path(image).expanduser().resolve(strict=True)
    output = Path(output).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f'Please choose a new output folder. Preserving {output}')
    report(progress, .01, 'Preparing portrait and foreground')
    start = time.monotonic()
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix='.portrait-') as tmp:
        cutout, mode = prepare_portrait(image, Path(tmp), mask)
        count = check_replay(frames, controls)
        output.mkdir(exist_ok=False)
        for path in Path(tmp).iterdir():
            path.replace(output/path.name)
    run = output/'run'
    generate(output/cutout.name, run, case, fast, progress, refine_teeth=refine_teeth)
    return finish(run, case, output, frames, controls, progress,
                  dict(identity='Pixel3DMM', mask=mode, fast=fast, motion_frames=count,
                       inference_seconds=round(time.monotonic()-start, 2)), refine_teeth=refine_teeth)


def from_run(run, case, output, frames=0, controls=None, *, refine_teeth=True):
    """Re-export a trusted local result without repeating fitting or inference."""
    from inference import check_ar
    from PIL import Image
    check_id(case)
    run = Path(run).expanduser().resolve(strict=True)
    output = Path(output).expanduser().absolute()
    source = json.loads((run/'ar'/case/'generation.json').read_text())['source_paths']
    if not (run/(case+'-ar.json')).is_file():
        raise ValueError('Missing the original AR receipt')
    check_ar(case, run, source, receipt_required=False)
    diag = run/'decoder'/case/'diagnostics'
    if sha(diag/'source_original.png') != sha(source['img_path']):
        raise ValueError('Decoder and AR source images differ')
    count = check_replay(frames, controls)
    output.mkdir(parents=True, exist_ok=False)
    with Image.open(diag/'source_original.png') as im:
        save_preview(im, output/'portrait.png')
        if im.mode == 'RGBA':
            im.getchannel('A').save(output/'mask.png')
        else:
            shutil.copyfile(diag/'source_mask_original.png', output/'mask.png')
    return finish(run, case, output, frames, controls, None,
                  dict(identity='reused', motion_frames=count), refine_teeth=refine_teeth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--image', type=Path, help='JPEG or PNG portrait')
    source.add_argument('--from-run', type=Path, help='Re-export trusted inference.py results on CPU')
    parser.add_argument('--case', help='Case ID, defaults to portrait for a new image')
    parser.add_argument('--mask', type=Path, help='Optional grayscale PNG foreground mask')
    parser.add_argument('--output', type=Path, help='New directory (default outputs/<image stem>)')
    parser.add_argument('--frames', type=int, default=0, help='Motion frame limit, zero for all')
    parser.add_argument('--controls', type=Path, help='Optional trusted 30 fps FLAME controls NPZ')
    parser.add_argument('--fast', action='store_true', help='Enable the H100 fast AR kernel')
    parser.add_argument('--no-teeth', dest='refine_teeth', action='store_false',
                        help='Disable automatic teeth refinement for generation and export')
    args = parser.parse_args()
    if args.frames < 0:
        parser.error('--frames must be nonnegative')
    if args.controls:
        args.controls = args.controls.expanduser().resolve(strict=True)
    if args.from_run:
        if not args.case or args.mask or args.fast:
            parser.error('--from-run needs --case and cannot change the mask or AR')
        dest = from_run(args.from_run, args.case, args.output or Path('outputs')/args.case,
                        args.frames, args.controls, refine_teeth=args.refine_teeth)
    else:
        dest = run_demo(args.image, args.output or Path('outputs')/args.image.stem, mask=args.mask,
                        fast=args.fast, frames=args.frames, controls=args.controls,
                        case=args.case or 'portrait', refine_teeth=args.refine_teeth)
    print(dest/'avatar.zip')


if __name__ == '__main__':
    main()
