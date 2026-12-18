"""Offline integrity check for the reference models. Never downloads an asset."""
import argparse
import json
from pathlib import Path

if __package__:
    from .inference_support import sha
else:
    from inference_support import sha

ROOT = Path(__file__).resolve().parents[1]


def verify(root=ROOT):
    hashes = json.loads((ROOT / 'configs/model_sha256.json').read_text())
    failures = []
    for name, expected in hashes.items():
        file = Path(root) / name
        if not file.is_file() or sha(file) != expected:
            failures.append(name)
    if failures:
        raise ValueError('Missing or changed reference files\n' + '\n'.join(failures))
    return hashes


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    print(f'{len(verify(parser.parse_args().root))} reference files verified')
