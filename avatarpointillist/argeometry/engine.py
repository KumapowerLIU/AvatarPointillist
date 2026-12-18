"""AR training with one scheduler step per successful optimizer update."""

import logging
import math
from pathlib import Path
import tempfile

import torch
from accelerate.utils import gather_object

LOG = logging.getLogger(__name__)


def training_settings(args, accelerator, batches):
    # Keep public checkpoints portable. Avoid embedding absolute paths.
    keys = (
        "manifest_sha256", "window_size", "n_discrete_size", "num_faces", "n_sample_points",
        "global_min", "global_max", "mask_prob", "batchsize_per_gpu", "gradient_accumulation_steps",
        "base_lr", "weight_decay", "clip_gradient", "max_epoch", "warm_lr_epochs", "precision", "seed",
    )
    settings = {key: getattr(args, key) for key in keys}
    settings.update(world_size=accelerator.num_processes, batches_per_epoch=batches)
    return settings


def save_checkpoint(path, accelerator, settings, model, optimizer, scheduler, epoch, next_batch, step):
    """Write one atomic, inference-compatible state at an optimizer boundary."""
    rng = {"cpu": torch.get_rng_state()}
    if accelerator.device.type == "cuda":
        rng["cuda"] = torch.cuda.get_rng_state(accelerator.device)
    states = gather_object([rng])
    if accelerator.is_main_process:
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": accelerator.scaler.state_dict() if accelerator.scaler is not None else None,
            "epoch": epoch, "next_batch": next_batch, "global_step": step,
            "args": settings, "rng_states": states,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
        try:
            torch.save(state, temp)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
        LOG.info("Saved %s", path)
    accelerator.wait_for_everyone()


def load_checkpoint(path, accelerator, settings, model, optimizer, scheduler):
    state = torch.load(path, map_location="cpu", weights_only=True)
    needed = {"args", "model", "optimizer", "scheduler", "scaler", "rng_states",
              "epoch", "next_batch", "global_step"}
    if missing := needed.difference(state):
        raise ValueError(f"Incomplete AR checkpoint. Missing {sorted(missing)}")
    if state["args"] != settings:
        changed = sorted(k for k, v in settings.items() if state["args"].get(k) != v)
        raise ValueError(f"Incompatible resume settings {changed}. Use --init-weights to start a new run")
    epoch, batch, step = state["epoch"], state["next_batch"], state["global_step"]
    batches = settings["batches_per_epoch"]
    accumulation = settings["gradient_accumulation_steps"]
    if not all(type(value) is int for value in (epoch, batch, step)):
        raise ValueError("AR progress counters must be integers")
    if not (0 <= epoch <= settings["max_epoch"] and 0 <= batch < batches
            and batch % accumulation == 0 and (epoch < settings["max_epoch"] or batch == 0)):
        raise ValueError("Invalid resume epoch or batch")
    if (not 0 < step <= epoch * math.ceil(batches / accumulation) + batch // accumulation
            or state["scheduler"]["last_epoch"] != step
            or state["scheduler"]["total_steps"] != scheduler.total_steps):
        raise ValueError("Inconsistent global_step or scheduler position")
    if not state["optimizer"]["state"]:
        raise ValueError("Cannot restore empty AdamW state")
    if (accelerator.scaler is None) != (state["scaler"] is None):
        raise ValueError("Incompatible gradient scaler")
    model.load_state_dict(state["model"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scheduler.get_last_lr() != [group["lr"] for group in optimizer.param_groups]:
        raise ValueError("Optimizer and scheduler learning rates disagree")
    if accelerator.scaler is not None:
        accelerator.scaler.load_state_dict(state["scaler"])
    rng = state["rng_states"][accelerator.process_index]
    torch.set_rng_state(rng["cpu"])
    if accelerator.device.type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], accelerator.device)
    return epoch, batch, step


def do_train(args, model, dino, shape_encoder, loader, accelerator):
    """Train with frozen conditioners. max_steps caps work without changing the LR curve."""
    if args.init_weights:
        # The original checkpoint includes Python Namespace and OmegaConf metadata.
        state = torch.load(args.init_weights, map_location="cpu",
                           weights_only=not args.trust_legacy_checkpoint)
        model.load_state_dict(state["model"], strict=True)
        del state

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.base_lr, weight_decay=args.weight_decay,
    )
    # Keep a direct reference for single-device / DDP checkpoints. Avoid
    # Accelerate.unwrap_model's optional DeepSpeed import on CPU-only hosts.
    if accelerator.distributed_type.name not in ("NO", "MULTI_CPU", "MULTI_GPU"):
        raise ValueError("AR checkpoints require single-device training or standard DDP")
    bare_model = model
    loader, model, optimizer = accelerator.prepare(loader, model, optimizer)
    batches = len(loader)
    if not batches:
        raise ValueError("Empty AR training loader")
    settings = training_settings(args, accelerator, batches)
    accumulation = args.gradient_accumulation_steps
    updates = math.ceil(batches / accumulation)
    total = args.max_epoch * updates
    if total < 3:
        raise ValueError("Configure at least three scheduled updates. Use --max-steps 1 for a smoke test")
    warmup = max(2, min(total - 1, args.warm_lr_epochs * updates))
    # Never wrap this scheduler in Accelerate. Its horizon is already per rank.
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.base_lr, total_steps=total, pct_start=warmup / total,
        anneal_strategy="cos",
    )
    start_epoch, start_batch, step = 0, 0, 0
    if args.resume:
        start_epoch, start_batch, step = load_checkpoint(
            args.resume, accelerator, settings, bare_model, optimizer, scheduler,
        )
    limit = min(total, args.max_steps or total)
    if step >= limit or start_epoch >= args.max_epoch:
        accelerator.print(f"Already complete at update {step}")
        return step

    directory = Path(args.checkpoint_dir)
    if any(int(p.stem.split("_")[-1]) > (step if args.resume else -1)
           for p in directory.glob("checkpoint_*.pth") if p.stem.split("_")[-1].isdigit()):
        raise FileExistsError("A later AR checkpoint exists. Resume the latest or use a new directory")

    dtype = {"no": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[args.precision]
    for encoder in (dino, shape_encoder):
        encoder.to(accelerator.device, dtype=dtype).eval().requires_grad_(False)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(start_epoch, args.max_epoch):
        offset = start_batch if epoch == start_epoch else 0
        loader.set_epoch(epoch)
        epoch_loader = accelerator.skip_first_batches(loader, offset) if offset else loader
        epoch_loader.set_epoch(epoch)
        for i, batch in enumerate(epoch_loader, start=offset):
            with torch.no_grad():
                image = dino(batch["dino_imgs"].to(dtype)).last_hidden_state
                points = shape_encoder.encode_latents(batch["pc_normals"].to(dtype))
                latents = shape_encoder.to_shape_latents(points[:, 1:])
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    loss = model(batch["sequences"], face_features=image,
                                 pc_feature=points, shape_latents=latents)
                mean_loss = accelerator.reduce(loss.detach(), reduction="mean")
                if not torch.isfinite(mean_loss):
                    raise FloatingPointError(f"Nonfinite AR loss at epoch {epoch}, batch {i}")
                # Accelerator.backward divides by accumulation, including short last groups.
                group = min(accumulation, batches - (i // accumulation) * accumulation)
                accelerator.backward(loss * (accumulation / group))
                if accelerator.sync_gradients and args.clip_gradient > 0:
                    accelerator.clip_grad_norm_(model.parameters(), args.clip_gradient)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if not accelerator.sync_gradients:
                continue
            if not accelerator.optimizer_step_was_skipped:
                scheduler.step()
                step += 1
                if step % args.log_every == 0 and accelerator.is_main_process:
                    LOG.info("Epoch %d update %d/%d loss %.6f next LR %.3g",
                             epoch, step, total, mean_loss.item(), scheduler.get_last_lr()[0])
            elif epoch != args.max_epoch - 1 or i != batches - 1:
                continue
            finished = step >= limit or (epoch == args.max_epoch - 1 and i == batches - 1)
            if finished or step % args.save_every == 0:
                if not step:
                    raise FloatingPointError("No successful optimizer updates")
                next_epoch, next_batch = (epoch + 1, 0) if i == batches - 1 else (epoch, i + 1)
                save_checkpoint(directory / f"checkpoint_{step}.pth", accelerator, settings,
                                bare_model, optimizer, scheduler, next_epoch, next_batch, step)
            if finished:
                return step
