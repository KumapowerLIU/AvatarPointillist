"""Prepare one full-resolution portrait without sending any image to a service."""
import os
from pathlib import Path
import shutil
import tempfile
import urllib.request

import numpy as np
from PIL import Image, ImageOps

from scripts.inference_support import sha

URL = ('https://huggingface.co/Xenova/modnet/resolve/'
       'fa2fa546052fba4c08921230a26cc69a333fca12/onnx/model.onnx')
DIGEST = '07c308cf0fc7e6e8b2065a12ed7fc07e1de8febb7dc7839d7b7f15dd66584df9'


def weights():
    override = os.environ.get('AP_MODNET_PATH')
    path = (Path(override).expanduser() if override else
            Path.home()/'.cache/avatarpointillist/modnet.onnx')
    if not path.is_file():
        if override or os.environ.get('HF_HUB_OFFLINE', '').lower() in ('1', 'true', 'yes', 'on'):
            raise FileNotFoundError(f'Missing MODNet at {path}. See docs/demo.md or supply a mask.')
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            part = Path(tmp.name)
        try:
            with urllib.request.urlopen(URL, timeout=60) as src, part.open('wb') as dst:
                shutil.copyfileobj(src, dst)
            if sha(part) != DIGEST:
                raise ValueError('MODNet download failed SHA256 verification')
            part.replace(path)
        finally:
            part.unlink(missing_ok=True)
    if sha(path) != DIGEST:
        raise ValueError(f'MODNet SHA256 mismatch at {path}')
    return path


def modnet(rgb):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError('Automatic matting needs onnxruntime. See docs/demo.md.') from exc
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    session = ort.InferenceSession(str(weights()), sess_options=options,
                                   providers=['CPUExecutionProvider'])
    w, h = rgb.size
    scale = min(512 / min(w, h), 1536 / max(w, h))
    size = tuple(max(32, round(x * scale / 32) * 32) for x in (w, h))
    pixels = np.asarray(rgb.resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    tensor = np.ascontiguousarray(((pixels / 127.5) - 1).transpose(2, 0, 1)[None])
    alpha = session.run(['output'], {'input': tensor})[0][0, 0]
    if alpha.shape != size[::-1] or not np.isfinite(alpha).all():
        raise ValueError('Invalid MODNet alpha prediction')
    alpha = np.clip(np.rint(alpha * 255), 0, 255).astype(np.uint8)
    # Suppress near-zero background noise that would enlarge the foreground crop.
    alpha[alpha < 5] = 0
    alpha[alpha > 250] = 255
    return Image.fromarray(alpha).resize(rgb.size, Image.Resampling.BILINEAR)


def read_photo(path):
    with Image.open(path) as src:
        if src.format not in ('PNG', 'JPEG') or getattr(src, 'n_frames', 1) != 1:
            raise ValueError('Upload a single PNG or JPEG portrait')
        if max(src.size) > 8192 or src.width * src.height > 32_000_000:
            raise ValueError('Use at most 32 megapixels with each side at most 8192 pixels')
        portrait = ImageOps.exif_transpose(src).convert('RGBA')
        # Honor orientation, but never forward camera metadata or GPS tags.
        portrait.info.clear()
        return portrait


def save_preview(photo, path):
    """Exclude pixels hidden by a transparent source from the shared RGB file."""
    rgb = photo.convert('RGB')
    if photo.mode == 'RGBA':
        rgb = Image.composite(rgb, Image.new('RGB', rgb.size, 'white'), photo.getchannel('A'))
    rgb.info.clear()
    rgb.save(path)


def prepare_portrait(image, folder, mask=None):
    """Apply the same soft matte to fitting, geometry and appearance."""
    portrait = read_photo(image)
    alpha = portrait.getchannel('A')
    if mask is not None:
        if alpha.getextrema()[0] != 255:
            raise ValueError('Use either transparency or a separate mask')
        with Image.open(mask) as fg:
            if (fg.format != 'PNG' or fg.mode != 'L' or fg.size != portrait.size
                    or getattr(fg, 'n_frames', 1) != 1):
                raise ValueError('Use a matching 8-bit grayscale mask PNG')
            alpha = fg.copy()
            alpha.info.clear()
        mode = 'provided'
    elif alpha.getextrema()[0] != 255:
        mode = 'alpha'
    else:
        alpha = modnet(portrait.convert('RGB'))
        mode = 'modnet'
        if alpha.getextrema()[0] > 180:
            raise ValueError('No background detected. Try a portrait with more margin or provide a mask.')
    if alpha.getextrema()[1] <= (180 if mode == 'modnet' else 0):
        raise ValueError('No foreground detected. Please supply a portrait mask.')
    rgb = portrait.convert('RGB')
    save_preview(portrait, folder/'portrait.png')
    alpha.save(folder/'mask.png')
    # Preserve soft hair edges for the AR image, Pixel3DMM fit and Gaussian decoder.
    rgb.putalpha(alpha)
    rgb.save(folder/'cutout.png')
    return folder/'cutout.png', mode
