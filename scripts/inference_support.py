"""Content checks shared by the inference CLI and offline replay."""
import hashlib
import json
import math
from pathlib import Path

STEM = 'topk_1_topp_0.95_temp_0.0'


def sha(path):
    obj = hashlib.sha256()
    with open(path, 'rb') as f:
        for buf in iter(lambda: f.read(4 << 20), b''):
            obj.update(buf)
    return obj.hexdigest()


def save(path, obj):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def check_id(case):
    if not case or not case.strip() or case in ('.', '..') or '/' in case or chr(92) in case:
        raise ValueError(f'Expected a single sample ID, got {case!r}')


def decoder_source(case, run_dir):
    """Never select archived geometry or predictor features by sample name alone."""
    check_id(case)
    base = Path(run_dir).expanduser().resolve()
    ar = base / 'ar' / case
    if ar.resolve() != ar:
        raise ValueError(f'Expected AR inside this run, got {ar.resolve()}')
    for name in ('generation.json', STEM+'.npy', STEM+'_embed.npy',
                 'new_point_data.npy', 'gs_interp.npz'):
        if (ar/name).is_symlink():
            raise ValueError(f'Expected a local AR export, got a symlink at {ar/name}')
    if not (ar/'generation.json').is_file():
        raise FileNotFoundError(f'No generation metadata in {ar}')
    prior = base/(case+'-ar.json')
    if prior.exists() and Path(json.loads(prior.read_text())['source']).resolve() != ar:
        raise ValueError(f'{prior} refers to another AR. Use a separate run directory.')
    return base, ar


def check_feature_source(geometry, ar):
    name = STEM+'_embed.npy'
    feature = Path(geometry)/name
    expected = Path(ar)/name
    if not expected.is_file() or feature.resolve(strict=True) != expected.resolve(strict=True):
        raise ValueError(f'Expected predictor features from {expected}, got {feature.resolve()}')


def valid_media(directory,review):
    try:
        report=json.loads((review/'media.json').read_text())
        return (report['status']=='PASS' and report['video_count']==len(report['videos'])==17
                and report['single_view_image_count']==32 and len(report['review_artifacts'])==4
                and sha(directory/report['raw_rgb']['path'])==report['raw_rgb']['sha256']
                and all(sha(folder/item['path'])==item['sha256']
                        for folder,group in ((directory,'videos'),(review,'review_artifacts'))
                        for item in report[group]))
    except (OSError,KeyError,ValueError,TypeError):
        return False


def verify_pose_sources(report, expected):
    """Reject stale exports even if both the pose and its sidecar still exist."""
    for key, file in expected.items():
        if (Path(report['source_paths'][key]).resolve() != file.resolve()
                or report[key+'_sha256'] != sha(file)):
            raise ValueError(f'Pose {key} changed. Preserve this export and verify sources before re-exporting.')
    rows=report['cpu_cuda_comparisons']
    frames={0,8,10,16,24,26}
    required={(variant, i, i//16) for variant in ('raw','clean') for i in frames}
    if len(rows)!=len(required) or {(r['variant'],r['frame'],r['pose']) for r in rows}!=required:
        raise ValueError('Incomplete CPU/CUDA replay coverage')
    if not all(math.isfinite(r['mae']) and 0<=r['mae']<.002 for r in rows):
        raise ValueError('CPU/CUDA replay mismatch')
