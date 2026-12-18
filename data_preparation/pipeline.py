"""Portable stages for the released VHAP -> GSA -> AR -> decoder data layout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile
from zipfile import BadZipFile

from gaussian_avatar.combine_nerf_datasets import NeRFDatasetAssembler

from . import checks

ROOT = Path(__file__).resolve().parents[1]
GSA = ROOT / "gaussian_avatar"
SPLITS = ("train", "val")


def write_manifests(folder, files):
    """Validate all collisions before creating files. Identical reruns are safe."""
    folder.mkdir(parents=True, exist_ok=True)
    pending = {}
    for name, value in files.items():
        path = folder / (name + ".json")
        if path.exists():
            checks.require(checks.load(path) == value, f"Refusing to overwrite a different manifest at {path}")
        else:
            pending[path] = value
    for path, value in pending.items():
        with tempfile.NamedTemporaryFile("w", dir=folder, encoding="utf-8", delete=False) as out:
            tmp = Path(out.name)
            json.dump(value, out, indent=2, sort_keys=True)
            out.write("\n")
        try:
            os.link(tmp, path)
        finally:
            tmp.unlink()
        print(f"Wrote {path} ({len(value)} entries)")


def subjects(root):
    checks.require(root.is_dir(), f"Missing VHAP export directory {root}")
    folders = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("."))
    checks.require(folders, f"No tracked subjects in {root}")
    checks.require(len({p.resolve() for p in folders}) == len(folders),
                   f"Multiple subject IDs resolve to one directory in {root}")
    for folder in folders:
        checks.require(re.fullmatch(r"[0-9]+", folder.name), f"Expected a numeric subject ID at {folder}")
    return folders


def sequences(folder):
    paths = sorted(p for p in folder.iterdir()
                   if p.is_dir() and not p.name.startswith((".", "UNION")))
    checks.require(len(paths) >= 2, f"Need at least two tracked sequences at {folder}")
    for path in paths:
        checks.require(re.fullmatch(r"[A-Za-z0-9_-]+", path.name), f"Unsupported sequence name at {path}")
        checks.file(path / "transforms.json")
    return paths


def union_paths(subject):
    path = subject / "UNION"
    checks.file(path / "canonical_flame_param.npz")
    for split in ("train", "val", "test"):
        checks.file(path / f"transforms_{split}.json")
    train = checks.file(path / "sequences_trainval.txt").read_text().splitlines()
    test = checks.file(path / "sequences_test.txt").read_text().splitlines()
    folders = sequences(subject)
    checks.require(train and test and sorted(train + test) == [p.name for p in folders],
                   f"UNION lists at {path} must cover each source sequence exactly once")
    checks.require(checks.load(path / "checksums.json") == checks.describe_union(path, folders),
                   f"Stale or corrupt merged transforms in {path}")
    return path, train, test


def combine(args):
    for subject in subjects(args.data_root / "tracked"):
        folders = sequences(subject)
        target = subject / "UNION"
        plan = NeRFDatasetAssembler(folders, target, args.division_mode)
        print(f"{target} from {len(folders)} sequences")
        if target.exists() and args.resume:
            _, train, test = union_paths(subject)
            checks.require(train == [p.name for p in plan.src_folders_train] and
                           test == [p.name for p in plan.src_folders_test], f"Split changed for {target}")
            continue
        checks.require(not target.exists(), f"Refusing to replace {target}. Use --resume to verify its split")
        if not args.dry_run:
            plan.write()


def fit_dir(root, subject, iterations):
    return root / "fits" / subject.name / "point_cloud" / f"iteration_{iterations}"


def fit(args):
    jobs = []
    for subject in subjects(args.data_root / "tracked"):
        union, _, _ = union_paths(subject)
        output = args.data_root / "fits" / subject.name
        result = fit_dir(args.data_root, subject, args.iterations)
        if output.exists() and args.resume:
            checks.fit_output(result)
            print(f"Reusing {result}")
            continue
        checks.require(not output.exists(), f"Refusing to overwrite {output}")
        steps = str(args.iterations)
        command = [sys.executable, "train.py", "-s", str(union.resolve()), "-m", str(output.resolve()),
                   "--eval", "--white_background", "--bind_to_mesh", "--use_rgb",
                   "--iterations", steps, "--save_iterations", steps, "--checkpoint_iterations", steps]
        if not args.evaluate:
            command += ["--test_iterations", "-1"]
        jobs.append((output, result, command))
    if jobs and not args.dry_run:
        for asset in ("flame2023.pkl", "FLAME_masks.pkl", "head_template_mesh.obj",
                      "landmark_embedding_with_eyes.npy"):
            checks.file(GSA / "flame_model" / "assets" / "flame" / asset)
    for output, result, command in jobs:
        print(f"(cd gaussian_avatar && {shlex.join(command)})", flush=True)
        if not args.dry_run:
            output.mkdir(parents=True, exist_ok=False)
            subprocess.run(command, cwd=GSA, check=True)
            checks.fit_output(result)


def ar_manifests(root, val_subjects, iterations):
    folders = subjects(root / "tracked")
    val = set(val_subjects)
    checks.require(len(val) == len(val_subjects) and val and val < {p.name for p in folders},
                   "Validation IDs must exist and leave a separate nonempty training set")
    data = {"ar_train": {}, "ar_val": {}}
    for subject in folders:
        union, _, _ = union_paths(subject)
        base = fit_dir(root, subject, iterations)
        checks.fit_output(base)
        key = "ar_val" if subject.name in val else "ar_train"
        data[key]["sample_" + subject.name] = {"img_path": str(union), "base_path": str(base)}
    return data


def index_ar(args):
    write_manifests(args.data_root / "manifests",
                    ar_manifests(args.data_root, args.val_subjects, args.iterations))


def indexed_subjects(root):
    """Require complete subject coverage, even when resuming a partially exported batch."""
    records = {}
    subjects_seen = set()
    for split in SPLITS:
        data = checks.load(root / "manifests" / f"ar_{split}.json")
        checks.require(isinstance(data, dict) and data, f"Expected a nonempty AR {split} mapping")
        for key, item in data.items():
            checks.require(re.fullmatch(r"sample_[0-9]+", key) and key not in records,
                           f"Invalid or overlapping subject {key}")
            sid = key[7:]
            subject = root / "tracked" / sid
            union, train, test = union_paths(subject)
            base = Path(item["base_path"])
            checks.require(Path(item["img_path"]) == union and
                           base.parent == root / "fits" / sid / "point_cloud" and
                           re.fullmatch(r"iteration_[1-9]\d*", base.name),
                           f"AR paths do not match {key}")
            checks.fit_output(base)
            records[key] = (split, base, union, train, test)
            subjects_seen.add(sid)
    checks.require(subjects_seen == {p.name for p in subjects(root / "tracked")},
                   "AR manifests must cover every tracked subject")
    return records


def source_paths(row, legacy):
    _, base, union, train, _ = row
    sequence = union.parent / train[0]
    frames = checks.load(sequence / "transforms.json")["frames"]
    candidates = [Path(f["file_path"]) for f in frames if checks.IMAGE.fullmatch(str(Path(f["file_path"])))]
    checks.require(candidates, f"No AR conditioning views in {sequence}")
    rgb = min(candidates, key=lambda p: (not p.name.endswith("_08.png"), int(p.stem.split("_")[0]), p.name))
    source = {"img_path": str(checks.file(sequence / rgb)), "flame_path": str(base / "flame_param.npz")}
    if legacy:
        source["ply_path"] = str(base / "point_cloud.ply")
    return source


def export_ar(args):
    root = args.data_root
    pending = {}
    output = root / "ar_exports"
    for key, row in indexed_subjects(root).items():
        source = source_paths(row, args.legacy_gt_prefix)
        target = output / key
        if target.exists() and args.resume:
            meta = checks.ar_output(target, source, args.legacy_gt_prefix)
            checks.require(meta["resolved_paths"]["pretrained_weights"] == str(args.weights.resolve())
                           and meta["resolved_paths"]["config_dir"] == str(args.config.resolve())
                           and meta["parameters"]["max_new_tokens"] == args.max_new_tokens
                           and meta["parameters"]["fast_ar"] == args.fast_ar,
                           f"Export settings changed for {key}")
            print(f"Reusing {target}")
            continue
        checks.require(not target.exists(), f"Refusing to overwrite {target}")
        pending[key] = source
    if not pending:
        return
    digest = hashlib.sha256(json.dumps(pending, sort_keys=True).encode()).hexdigest()[:16]
    name = "ar_inputs_" + digest
    manifest = root / "manifests" / (name + ".json")
    command = [sys.executable, "test_ar.py", "--file_path_test", str(manifest),
               "--config_dir", str(args.config), "--pretrained_weights", str(args.weights),
               "--output_dir", str(output), "--max_length", str(args.max_new_tokens)]
    command += ["--legacy_gt_prefix"] if args.legacy_gt_prefix else ["--prefix_path", "sequence_mean_floor.npy"]
    if args.fast_ar:
        command.append("--fast_ar")
    print(f"Pending {len(pending)} subjects: {', '.join(pending)}")
    print(shlex.join(command), flush=True)
    if args.dry_run:
        return
    checks.file(args.config)
    checks.file(args.weights)
    if not args.legacy_gt_prefix:
        _, info = checks.load_prefix_tokens("sequence_mean_floor.npy")
        checks.require(info["sha256"] == checks.MEAN_FLOOR_SHA256, "Unexpected mean-floor prefix")
    write_manifests(manifest.parent, {name: pending})
    env = dict(os.environ, AP_AR_FIX="1", AP_AR_GRAPH="0", AP_STABLE_INTERP="1")
    subprocess.run(command, cwd=ROOT, check=True, env=env)
    for key, source in pending.items():
        checks.ar_output(output / key, source, args.legacy_gt_prefix)


def decoder_manifests(root, legacy):
    data = {"decoder_gs": {}, "decoder_train": [], "decoder_val": []}
    expected = None
    for key, row in indexed_subjects(root).items():
        split, _, union, train, test = row
        export = root / "ar_exports" / key
        meta = checks.ar_output(export, source_paths(row, legacy), legacy)
        settings = (meta["resolved_paths"]["pretrained_weights"], meta["resolved_paths"]["config_dir"],
                    meta["parameters"])
        if expected is None:
            expected = settings
        checks.require(settings == expected, f"Mixed AR checkpoints or sampling options at {key}")
        data["decoder_gs"][key] = {"base_path": str(export), "img_path": str(union)}
        # GSA holds out sequences within a subject. Decoder splits hold out entire subjects.
        for seq in sorted(train + test):
            data["decoder_" + split].append(f"{key[7:]}_{seq}")
    return data


def index_decoder(args):
    write_manifests(args.data_root / "manifests",
                    decoder_manifests(args.data_root, args.legacy_gt_prefix))


def validate(args):
    root = args.data_root
    for subject in subjects(root / "tracked"):
        for folder in sequences(subject):
            checks.sequence(folder, decode=True)
    if args.stage == "ar":
        indexed_subjects(root)
    elif args.stage == "decoder":
        for name, expected in decoder_manifests(root, args.legacy_gt_prefix).items():
            path = root / "manifests" / (name + ".json")
            checks.require(checks.load(path) == expected, f"Stale or inconsistent manifest {path}")
    print(f"Validated {args.stage} data in {root}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m data_preparation", description=__doc__)
    stages = parser.add_subparsers(required=True)
    for fn in (combine, fit, index_ar, export_ar, index_decoder, validate):
        p = stages.add_parser(fn.__name__.replace("_", "-"))
        p.set_defaults(run=fn)
        p.add_argument("--data-root", type=Path, default=Path("data"))
        if fn in (combine, fit, export_ar):
            p.add_argument("--dry-run", action="store_true", help="List planned jobs without writing files")
            p.add_argument("--resume", action="store_true", help="Check completed outputs before reuse")
        if fn is combine:
            p.add_argument("--division-mode", choices=("random_single", "random_group", "last"),
                           default="random_group")
        if fn in (fit, index_ar):
            p.add_argument("--iterations", type=int, default=600000)
        if fn is fit:
            p.add_argument("--evaluate", action="store_true", help="Run GSA validation during fitting")
        if fn is index_ar:
            p.add_argument("--val-subjects", nargs="+", required=True, help="Validation IDs with leading zeros")
        if fn is export_ar:
            p.add_argument("--config", type=Path, default=Path("configs/inference_ar.yaml"))
            p.add_argument("--weights", type=Path, default=Path("pretrain_model/checkpoint_ar.pth"))
            p.add_argument("--fast-ar", action="store_true")
            p.add_argument("--max-new-tokens", type=int, default=120000,
                           help="Use a short multiple of four only for isolated installation checks")
        if fn in (export_ar, index_decoder, validate):
            p.add_argument("--legacy_gt_prefix", action="store_true",
                           help="Research only. Use the first 4000 fitted GT tokens, including BOS.")
        if fn is validate:
            p.add_argument("--stage", choices=("tracked", "ar", "decoder"), default="decoder")
    args = parser.parse_args(argv)
    if Path.cwd().resolve() != ROOT:
        parser.error("Run from the repository root")
    if args.run is export_ar and (args.max_new_tokens <= 0 or args.max_new_tokens % 4):
        parser.error("--max-new-tokens must be positive and divisible by four")
    if getattr(args, "iterations", 1) <= 0:
        parser.error("--iterations must be positive")
    try:
        args.run(args)
    except (OSError, ValueError, KeyError, TypeError, IndexError, BadZipFile, EOFError,
            subprocess.CalledProcessError) as error:
        parser.error(str(error))
