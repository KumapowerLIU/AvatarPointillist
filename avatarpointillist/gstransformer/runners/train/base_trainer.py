# Copyright (c) 2023-2024, Zexin He
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Accelerate training with one variable-length identity per local batch."""
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from accelerate import Accelerator, DataLoaderConfiguration
from accelerate.utils import DistributedDataParallelKwargs, DistributedType, set_seed
from omegaconf import OmegaConf
from safetensors.torch import load_file, save_file


def _optimizer(model, cfg):
    no_decay = {id(p) for layer in model.modules() if isinstance(layer, torch.nn.LayerNorm)
                for p in layer.parameters()}
    decay, exempt = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (exempt if id(param) in no_decay or name.endswith(".bias") else decay).append(param)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": exempt, "weight_decay": 0.}],
        lr=cfg.lr, betas=(cfg.beta1, cfg.beta2),
    )


def _lr_factor(step, warmup, total):
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1., (step - warmup) / max(1, total - warmup))
    return (1 + math.cos(math.pi * progress)) / 2


def _forward_loss(model, objective, batch):
    motion_keys = ("expr", "rotation", "neck_pose", "jaw_pose", "eyes_pose", "translation", "betas")
    output = model(
        image=batch["source_rgbs"],
        source_c2ws=batch["source_c2ws"], source_intrs=batch["source_intrs"],
        render_c2ws=batch["c2ws"], render_intrs=batch["intrs"],
        render_bg_colors=batch["render_bg_colors"], render_hw=batch["render_image"].shape[-2:],
        flame_params={k: batch[k] for k in motion_keys},
        query_points=batch["gs_xyz"], query_binding=batch["gs_binding"],
        ar_features=batch["ar_features"], my_lbs_weights=batch["my_lbs_weights"],
        my_shapedirs_up=batch["my_shapedirs_up"],
    )
    return objective(output, batch["render_image"])


class Trainer:
    def __init__(self, cfg, *, cpu=False):
        self.cfg = cfg
        self.accelerator = Accelerator(
            cpu=cpu, mixed_precision=cfg.train.mixed_precision,
            gradient_accumulation_steps=cfg.train.accum_steps,
            dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=cfg.experiment.seed),
            kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
            step_scheduler_with_optimizer=False,
        )
        if self.accelerator.distributed_type not in (
            DistributedType.NO, DistributedType.MULTI_GPU, DistributedType.MULTI_CPU
        ):
            raise ValueError("only single-process or plain DDP training is supported")
        set_seed(cfg.experiment.seed)
        self.step = 0
        self.output = Path(cfg.saver.output_dir)

    def _signature(self, datasets):
        # Allow a new early stop and destination, but never reinterpret an old cursor
        # under a different sampler, world size, ID order, optimizer or LR schedule.
        cfg = OmegaConf.to_container(self.cfg, resolve=True)
        for key in ("max_steps", "resume", "init_model"):
            cfg["train"].pop(key)
        cfg.pop("saver")
        cfg.pop("val")
        cfg["world_size"] = self.accelerator.num_processes
        cfg["ids"] = [dataset.uids for dataset in datasets]
        cfg["exports"] = datasets[0].exports
        return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()

    def _restore(self, raw_model, optimizer, scheduler, batches):
        if not self.cfg.train.resume:
            return 0, 0
        root = Path(self.cfg.train.resume)
        state = json.loads((root / "progress.json").read_text())
        if state["signature"] != self.signature:
            raise ValueError("incompatible decoder resume configuration, world size or split IDs")
        step, epoch, batch = state["step"], state["epoch"], state["batch"]
        accum, epochs = self.cfg.train.accum_steps, self.cfg.train.epochs
        if (any(type(v) is not int for v in (step, epoch, batch)) or step <= 0
                or not 0 <= epoch <= epochs or not 0 <= batch < batches
                or (epoch == epochs and batch) or batch % accum
                or step != epoch * math.ceil(batches / accum) + batch // accum):
            raise ValueError("invalid decoder checkpoint cursor")
        raw_model.load_state_dict(load_file(root / "model.safetensors"), strict=True)
        state_dict = torch.load(root / "optimizer.pt", map_location="cpu", weights_only=True)
        if state_dict["scheduler"]["last_epoch"] != step:
            raise ValueError("scheduler and decoder checkpoint steps disagree")
        optimizer.load_state_dict(state_dict["optimizer"])
        scheduler.load_state_dict(state_dict["scheduler"])
        rank = self.accelerator.process_index
        rng = torch.load(root / f"rng-{rank}.pt", map_location="cpu", weights_only=True)
        torch.set_rng_state(rng["cpu"])
        if self.accelerator.device.type == "cuda":
            torch.cuda.set_rng_state(rng["cuda"], self.accelerator.device)
        self.step = step
        return epoch, batch

    def _save(self, raw_model, optimizer, scheduler, epoch, batch):
        root = self.output / f"step-{self.step:08d}"
        acc = self.accelerator
        if root.exists():
            raise FileExistsError(f"refusing to overwrite {root}")
        acc.wait_for_everyone()
        if acc.is_main_process:
            root.mkdir(parents=True)
        acc.wait_for_everyone()
        rng = {"cpu": torch.get_rng_state()}
        if acc.device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state(acc.device)
        torch.save(rng, root / f"rng-{acc.process_index}.pt")
        acc.wait_for_everyone()
        if acc.is_main_process:
            # Write the original module, without DDP's "module." prefix. Inference
            # can load this file directly with its existing strict key check.
            save_file({k: v.contiguous() for k, v in raw_model.state_dict().items()},
                      root / "model.safetensors")
            torch.save({"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
                       root / "optimizer.pt")
            OmegaConf.save(self.cfg, root / "training.yaml", resolve=True)
            state = dict(step=self.step, epoch=epoch, batch=batch, signature=self.signature)
            tmp = root / ".progress.tmp"
            tmp.write_text(json.dumps(state, indent=2))
            tmp.replace(root / "progress.json")
            acc.print(f"Saved {root}")
        acc.wait_for_everyone()

    @torch.no_grad()
    def _validate(self, model, objective, loader):
        model.eval()
        losses = []
        for batch in loader:
            loss, _ = _forward_loss(model, objective, batch)
            losses.append(self.accelerator.gather_for_metrics(loss[None]))
        self.accelerator.print(f"step={self.step} val_loss={torch.cat(losses).mean().item():.7g}")

    def train(self, model, objective, datasets):
        acc, cfg = self.accelerator, self.cfg
        self.signature = self._signature(datasets)
        train, val = datasets
        if cfg.val.max_batches is not None:
            # Limit before sharding. A partially consumed Accelerate validation
            # iterator can interfere with the last short accumulation window.
            limit = min(len(val), cfg.val.max_batches * acc.num_processes)
            val = Subset(val, range(limit))
        kwargs = dict(cfg.data.loader)
        # A dedicated loader generator keeps resumed iterator creation independent
        # of the model RNG. The seedable sampler and dataset both use epoch IDs.
        generator = torch.Generator().manual_seed(cfg.experiment.seed)
        train_loader = DataLoader(train, batch_size=1, shuffle=True, generator=generator, **kwargs)
        val_loader = DataLoader(val, batch_size=1, shuffle=False, generator=generator, **kwargs)
        train_loader, val_loader = acc.prepare(train_loader, val_loader)
        batches = len(train_loader)
        accum = cfg.train.accum_steps
        total = math.ceil(batches / accum) * cfg.train.epochs
        stop = min(total, cfg.train.max_steps or total)
        optimizer = _optimizer(model, cfg.train.optim)
        warmup = min(total, cfg.train.scheduler.warmup_steps)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: _lr_factor(s, warmup, total))
        raw_model = model
        model, optimizer, scheduler = acc.prepare(model, optimizer, scheduler)
        set_seed(cfg.experiment.seed, device_specific=True)
        start_epoch, skip = self._restore(raw_model, optimizer, scheduler, batches)
        if self.step >= stop:
            acc.print(f"Already reached step {stop}")
            return

        optimizer.zero_grad(set_to_none=True)
        for epoch in range(start_epoch, cfg.train.epochs):
            train.epoch = epoch
            train_loader.set_epoch(epoch)
            loader = acc.skip_first_batches(train_loader, skip) if skip else train_loader
            # skip_first_batches creates a fresh DataLoaderShard at epoch zero.
            # Explicitly align its sampler too, or late resumes reshuffle rows.
            if skip:
                loader.set_epoch(epoch)
            metrics = []
            for index, batch in enumerate(loader, start=skip):
                if index == skip or not model.training:
                    model.train()
                    if cfg.model.encoder_freeze:
                        raw_model.encoder.model.eval()
                with acc.accumulate(model):
                    loss, terms = _forward_loss(model, objective, batch)
                    # Accelerate divides by accum, including a short final window.
                    actual = min(accum, batches - index // accum * accum)
                    acc.backward(loss * (accum / actual))
                    metrics.append(torch.stack([loss.detach(), *terms.values()]))
                    if not acc.sync_gradients:
                        continue
                    clip = cfg.train.optim.clip_grad_norm
                    norm = acc.clip_grad_norm_(model.parameters(), clip if clip > 0 else math.inf)
                    if not torch.isfinite(norm):
                        raise FloatingPointError("non-finite decoder gradient")
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if acc.optimizer_step_was_skipped:
                        raise RuntimeError("optimizer skipped a decoder update")
                    scheduler.step()
                self.step += 1
                mean = acc.reduce(torch.stack(metrics).mean(0), reduction="mean")
                metrics.clear()
                names = ["loss", *terms]
                line = " ".join(f"{k}={v:.7g}" for k, v in zip(names, mean.tolist()))
                acc.print(f"step={self.step}/{total} {line} grad_norm={norm.item():.7g}")
                if self.step % cfg.saver.every_steps == 0 or self.step == stop:
                    cursor = (epoch + 1, 0) if index + 1 == batches else (epoch, index + 1)
                    self._save(raw_model, optimizer, scheduler, *cursor)
                if self.step % cfg.val.every_steps == 0 or self.step == stop:
                    self._validate(model, objective, val_loader)
                if self.step == stop:
                    return
            skip = 0
