"""Replay a decoded avatar with fitted FLAME expression, eye and jaw controls on CPU."""
import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(ROOT / 'avatarpointillist'))
from scripts.inference_support import decoder_source, save, sha


def checked(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_text())


def load_controls(folder):
    motion = read(folder/'pred_expression.json')
    basis = np.load(folder/'flame_arkit_bs.npy', allow_pickle=False)
    names = motion['names']
    rows = motion['frames']
    weights = np.array([r['weights'] for r in rows],dtype=np.float32)
    times = np.array([r['time'] for r in rows])
    head = np.array(motion['head_pose'],dtype=np.float32)
    checked(basis.shape==(52,5023,3) and weights.shape==(len(rows),52)
            and head.shape==(len(rows),3), 'Unexpected expression dimensions')
    checked(len(set(names))==len(names)==52 and names[8:10]==['eyeBlinkLeft','eyeBlinkRight']
            and names[24]=='jawOpen' and names[26]=='mouthClose' and names[37]=='mouthPucker'
            and names[43:45]==['mouthSmileLeft','mouthSmileRight'], 'Unexpected ARKit order')
    checked(np.isfinite(basis).all() and np.isfinite(weights).all() and np.isfinite(head).all(),
            'Non-finite expression or head control')
    checked(len(rows)>1 and np.allclose(times,np.arange(len(rows))/30,rtol=0,atol=1e-5),
            'Expected 30 fps controls')
    return basis,weights,head


def camera():
    # Constant virtual frontal camera. World up = +Y, camera looks down -Z.
    c=np.diag([1.,-1.,-1.,1.]).astype(np.float32)
    c[:3,3]=[0.,.012,1.14]
    k=np.eye(4,dtype=np.float32)
    k[0,0]=k[1,1]=2049.18
    k[0,2]=k[1,2]=319.5
    return c,k


def load_head(weights, assets):
    from safetensors import safe_open
    from avatarpointillist.gstransformer.models.rendering.flame_model.flame_GSA import FlameHead
    folder = assets / 'flame'
    head = FlameHead(300, 100, flame_model_path=str(folder/'flame2023.pkl'),
                     flame_lmk_embedding_path=str(folder/'landmark_embedding_with_eyes.npy'),
                     flame_mask_path=str(folder/'FLAME_masks.pkl'),
                     flame_template_mesh_path=str(folder/'head_template_mesh.obj')).cpu().eval()
    prefix = 'renderer.flame_model_new.'
    with safe_open(str(weights), framework='pt', device='cpu') as f:
        state = {k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)}
    head.load_state_dict(state, strict=True)
    return head


def fit_controls(head, assets, dest):
    from scripts.fit_arkit_flame import fit
    basis, weights, neck = load_controls(assets)
    expr, jaw, eyes, metrics = fit(head, basis.astype('f'), weights)
    params = dict(expr=expr, jaw_pose=jaw, eyes_pose=eyes, neck_pose=neck,
                  rotation=neck*0, translation=neck*0)
    path = dest / 'fit.npz'
    np.savez(path, **params)
    metrics.update(sha256=sha(path), source=sha(assets/'pred_expression.json'),
                   basis=sha(assets/'flame_arkit_bs.npy'), head_pose='neck axis-angle in radians')
    save(dest / 'fit.json', metrics)
    return path


def render(case, head, ar, folder, dest, controls, frames, *, refine_teeth=True):
    import imageio_ffmpeg as ff
    import torch
    from scripts.cpu_raster import render as raster
    from PIL import Image

    params = {k: torch.from_numpy(v).float() for k, v in np.load(controls).items()}
    count = len(params['expr'])
    for key, width in dict(expr=100, jaw_pose=3, eyes_pose=6, neck_pose=3, rotation=3, translation=3).items():
        field = params[key]
        checked(field.shape == (count, width) and torch.isfinite(field).all(), 'Invalid ' + key)
    checked(0 < count and 0 <= frames <= count, 'Invalid frame limit')
    count = frames or count
    diag = folder/'diagnostics'
    canonical = diag/'canonical_gaussian_000.npz'
    checked(sha(canonical) == read(folder/'decoder-complete.json')['canonical_sha256'], 'Stale decoder')
    gs = dict(np.load(canonical))
    receipt = read(ar.parents[1]/(case+'-ar.json'))
    checked(sha(ar/'new_point_data.npy') == receipt['sha256']['new_point_data.npy'], 'Stale AR')
    source = Path(read(ar/'generation.json')['source_paths']['flame_path'])
    checked(sha(source) == receipt['inputs']['flame_path'], 'Stale shape')
    shape = torch.from_numpy(np.load(source)['shape']).float().reshape(1, 300)
    data = np.load(ar/'new_point_data.npy', allow_pickle=True).item()
    bind = torch.from_numpy(data['binding']).long()
    checked(len(bind) == len(gs['xyz']) and bind.min() >= 0 and bind.max() < len(head.faces), 'Invalid binding')
    # The original driver interpolates on the pre-offset positions using its
    # original denominator floor. The corrected multiview path is independent.
    lbs, dirs = head.calculate_interpolated_properties(torch.from_numpy(data['xyz']).float(), bind)
    dental = dict(gaussians=len(bind), dental_refinement='off')
    if refine_teeth:
        from scripts.dental import refine
        gs, lbs, dirs, dental = refine(head, shape, bind, gs, lbs, dirs)
    print('Dental refinement:', dental)
    centers = torch.from_numpy(gs['xyz']).float()
    c, k = camera()

    def draw(xyz, fast):
        return raster(xyz, gs['scaling'], gs['rotation'], gs['opacity'], gs['shs'], c, k, 640, 640, fast=fast)

    path = dest/(case+'-flame.mp4')
    tmp = path.with_suffix('.part.mp4')
    stream = ff.write_frames(str(tmp), (640, 640), fps=30, codec='libx264', pix_fmt_out='yuv420p',
                             quality=None, macro_block_size=1,
                             output_params=['-threads', '2', '-crf', '15', '-preset', 'fast', '-movflags', '+faststart'])
    stream.send(None)
    try:
        for idx in range(0, count, 24):
            end = min(count, idx + 24)
            piece = {key: field[idx:end] for key, field in params.items()}
            result = head.animation_forward_new(v_cano=centers, shape=shape.repeat(end-idx, 1),
                         expr=piece['expr'], rotation=piece['rotation'], neck=piece['neck_pose'],
                         jaw=piece['jaw_pose'], eyes=piece['eyes_pose'], translation=piece['translation'],
                         zero_centered_at_root_node=False, return_landmarks=False, return_verts_cano=False,
                         static_offset=None, my_shapedirs_up=dirs, my_lbs_weights=lbs)
            for i, frame in enumerate(result['animated'].numpy(), idx):
                rgb = draw(frame, True)
                checked(np.isfinite(rgb).all(), 'Non-finite raster output')
                if i in (0, 249, 941):
                    checked(np.array_equal(rgb, draw(frame, False)), 'Raster backend mismatch')
                image = (np.clip(rgb, 0, 1)*255).astype(np.uint8)
                if i in (0, 129, 249, 351, 675, 799, 802, 935, 941, count-1):
                    Image.fromarray(image).save(dest/f'{case}-flame-{i:04d}.png')
                stream.send(np.ascontiguousarray(image))
    finally:
        stream.close()
    reader = ff.read_frames(str(tmp))
    meta = next(reader)
    checked(meta['fps'] == 30 and tuple(meta['size']) == (640, 640)
            and sum(1 for _ in reader) == count, 'Incomplete video')
    tmp.replace(path)
    save(dest/'replay.json', dict(frames=count, fps=30, sha256=sha(path), controls_sha256=sha(controls),
         canonical_sha256=sha(canonical), rotation='canonical', pose_source='FLAME controls', **dental))
    print(path)
    return gs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--case', required=True)
    parser.add_argument('--controls', type=Path, help='Precomputed 30 fps FLAME controls, otherwise fit the reference clip')
    parser.add_argument('--frames', type=int, default=0, help='Short test limit, zero renders the entire sequence')
    parser.add_argument('--out', type=Path, help='New directory, default <run>/motion/<case>')
    parser.add_argument('--no-teeth', action='store_true', help='Replay the untouched decoder Gaussians')
    args = parser.parse_args()
    os.environ.update(CUDA_VISIBLE_DEVICES='', AP_STABLE_INTERP='0', AP_ROTATE_GS='0')
    import torch
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    run, ar = decoder_source(args.case, args.run)
    folder = run/'decoder'/args.case
    audit = read(folder/'diagnostics'/'checkpoint_load.json')
    weights = Path(audit['checkpoint_path'])
    checked(sha(weights) == audit['checkpoint_sha256'], 'Decoder checkpoint changed')
    assets = ROOT/'toy_data/flame/flame_assets'
    head = load_head(weights, assets)
    out = args.out or run/'motion'/args.case
    out.mkdir(exist_ok=False, parents=True)
    controls = args.controls or fit_controls(head, assets, out)
    render(args.case, head, ar, folder, out, controls, args.frames, refine_teeth=not args.no_teeth)


if __name__ == '__main__':
    main()
