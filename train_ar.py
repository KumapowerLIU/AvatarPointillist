"""Train the autoregressive geometry model from fitted Gaussian avatars."""

import argparse
import hashlib
import logging
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def repo_path(value):
    return (ROOT / Path(value).expanduser()).resolve()


def parse_config(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--config_dir", default="configs/train_ar.yaml")
    parser.add_argument("--manifest", dest="file_path_train")
    parser.add_argument("--checkpoint-dir", "--checkpoint_dir")
    parser.add_argument("--mask-prob", "--mask_prob", type=float)
    parser.add_argument("--max-steps", type=int, help="Stop after this many total optimizer updates")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--resume", "--pretrained_weights", help="Resume a complete training checkpoint")
    group.add_argument("--init-weights", help="Initialize only model weights and start a new run")
    parser.add_argument("--trust-legacy-checkpoint", action="store_true",
                        help="Permit pickle deserialization of trusted legacy --init-weights only")
    cli = parser.parse_args(argv)

    from omegaconf import OmegaConf
    config = OmegaConf.to_container(OmegaConf.load(repo_path(cli.config)), resolve=True)
    for key, value in vars(cli).items():
        if value is not None and key != "config":
            config[key] = value
    if config.get("pretrained_weights"):
        if config.get("resume") or config.get("init_weights"):
            raise ValueError("Choose only one checkpoint")
        config["resume"] = config["pretrained_weights"]
    if config.get("resume") and config.get("init_weights"):
        raise ValueError("Choose either resume or init_weights")
    if cli.trust_legacy_checkpoint and not config.get("init_weights"):
        raise ValueError("--trust-legacy-checkpoint requires --init-weights")
    if config.get("start_epoch", -1) not in (-1, 0) or config.get("no_load_optimizer"):
        raise ValueError("Use --resume for continuation or --init-weights for a new optimizer")

    for key in ("file_path_train", "checkpoint_dir", "dino_path", "flame_base_path",
                "point_encoder_ckpt_path", "face_npy_path", "index_npy_path"):
        config[key] = str(repo_path(config[key]))
    for key in ("resume", "init_weights"):
        config[key] = str(repo_path(config[key])) if config.get(key) else None
        if config[key] and not Path(config[key]).is_file():
            raise FileNotFoundError(config[key])
    config.setdefault("mask_prob", 0.0)
    config.setdefault("num_workers", 0)
    config.setdefault("max_steps", None)
    args = argparse.Namespace(**config)
    for key in ("batchsize_per_gpu", "gradient_accumulation_steps", "max_epoch", "window_size",
                "save_every", "log_every", "num_faces", "n_sample_points", "n_discrete_size"):
        if not isinstance(config[key], int) or config[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if args.max_steps is not None and (not isinstance(args.max_steps, int) or args.max_steps <= 0):
        raise ValueError("max_steps must be positive")
    if args.window_size % 4 or not 0 <= args.mask_prob < 1:
        raise ValueError("Use a multiple of 4 for window_size and mask_prob in [0, 1)")
    if args.num_workers != 0:
        raise ValueError("FLAME runs on the training device, so num_workers must be 0")
    if args.precision not in ("no", "fp16", "bf16"):
        raise ValueError("precision must be one of 'no', 'fp16', 'bf16'")
    args.manifest_sha256 = hashlib.sha256(Path(args.file_path_train).read_bytes()).hexdigest()
    return args


def collate_fn(data):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    # The wrapper substitutes its padding token only in the input and ignores
    # targets equal to -100 when computing shifted next-token cross entropy.
    return {
        "dino_imgs": torch.stack([item["dino_img"] for item in data]),
        "sequences": pad_sequence(
            [torch.as_tensor(item["sequence"], dtype=torch.long) for item in data],
            batch_first=True, padding_value=-100,
        ),
        "pc_normals": torch.stack([torch.as_tensor(item["pc_normal"]) for item in data]),
    }


def setup_accelerator(args):
    from accelerate import Accelerator, DataLoaderConfiguration
    from accelerate.utils import DistributedDataParallelKwargs

    return Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        mixed_precision=args.precision,
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=args.seed),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )


def create_dataloader(dataset, args):
    import torch
    return torch.utils.data.DataLoader(
        dataset, batch_size=args.batchsize_per_gpu, collate_fn=collate_fn,
        shuffle=True, drop_last=False, num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )


def create_ar_model(args, *, dim=1024, depth=24, heads=16, cond_dim=768, flash=True):
    from avatarpointillist.argeometry.Transformer.autoregressive_wrapper import AutoregressiveWrapper
    from avatarpointillist.argeometry.Transformer.decoder import Decoder
    from avatarpointillist.argeometry.Transformer.transformerwarper import TransformerWrapper

    layers = Decoder(
        dim=dim, depth=depth, heads=heads, cross_attend=True,
        rotary_pos_emb=True, attn_flash=flash, use_rmsnorm=True,
    )
    vocab_size = args.num_faces + args.n_discrete_size + 3
    net = TransformerWrapper(num_tokens=vocab_size, max_seq_len=args.window_size, attn_layers=layers)
    return AutoregressiveWrapper(
        net, pad_value=vocab_size - 1, ignore_index=-100, mask_prob=args.mask_prob, cond_dim=cond_dim,
    )


def load_conditioners(args):
    from transformers import Dinov2Model
    from point_encoder.miche.encode import load_model

    dino, info = Dinov2Model.from_pretrained(
        args.dino_path, local_files_only=True, output_loading_info=True,
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(key):
            raise ValueError(f"Incomplete DINOv2 checkpoint, {key}: {info[key]}")
    return dino, load_model(args.point_encoder_ckpt_path)


def main(argv=None):
    args = parse_config(argv)
    # ShapeVAE loads its own repository-relative architecture YAML.
    os.chdir(ROOT)
    from accelerate.utils import set_seed
    from avatarpointillist.argeometry.dataset.datasetgpt import DataHeadARGPT
    from avatarpointillist.argeometry.engine import do_train

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    accelerator = setup_accelerator(args)
    if accelerator.device.type == "cpu" and args.precision != "no":
        raise ValueError("Use precision: 'no' for CPU training")
    set_seed(args.seed, device_specific=True)
    dataset = DataHeadARGPT(args, accelerator.device)
    loader = create_dataloader(dataset, args)
    model = create_ar_model(args)
    dino, shape_encoder = load_conditioners(args)
    accelerator.print(f"{len(dataset)} samples, {sum(p.numel() for p in model.parameters()):,} AR parameters")
    do_train(args, model, dino, shape_encoder, loader, accelerator)
    accelerator.end_training()


if __name__ == "__main__":
    main()
