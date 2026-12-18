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

"""Train the AR-conditioned Gaussian decoder or inspect a single stage."""
import argparse
import math
import os
import sys

from omegaconf import OmegaConf

from .. import REGISTRY_RUNNERS
from ..abstract import Runner


def load_config(path, overrides=()):
    cfg = OmegaConf.load(path)
    base = OmegaConf.load(cfg.base_config)
    # Inherit the inference architecture, never its data or runtime options.
    cfg.model = OmegaConf.merge(OmegaConf.to_container(base.model, resolve=True), cfg.model)
    OmegaConf.set_struct(cfg, True)
    if any("=" not in option for option in overrides):
        raise ValueError("overrides must be key=value")
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(cfg)
    m, tr, val, data = cfg.model, cfg.train, cfg.val, cfg.data
    if cfg.experiment.type != "lam" or not (m.use_binding_as_condion and m.use_ar_embedding_as_condition):
        raise ValueError("train.lam requires both binding and AR features")
    if (m.encoder_type, m.encoder_model_name, m.latent_query_points_type, m.transformer_type) != (
            "dinov2_fusion", "dinov2_vitl14_reg", "e2e_flame", "sd3_cond"):
        raise ValueError("this recipe requires the DINOv2 ViT-L/14, FLAME and SD3 decoder")
    if (m.transformer_dim, m.encoder_feat_dim, m.pcl_dim, m.gs_query_dim) != (1024,) * 4:
        raise ValueError("decoder and feature widths must be 1024")
    if not all(type(flag) is bool for flag in (
            m.use_binding_as_condion, m.use_ar_embedding_as_condition, m.encoder_freeze,
            m.encoder_pretrained, data.loader.pin_memory)):
        raise ValueError("model and loader switches must be booleans")
    if tr.batch_size != 1 or val.batch_size != 1:
        raise ValueError("variable point counts require batch_size=1, increase train.accum_steps instead")
    if tr.resume and tr.init_model:
        raise ValueError("set only one of train.init_model or train.resume")
    if not (tr.resume or tr.init_model or m.encoder_pretrained) and m.encoder_freeze:
        raise ValueError("refusing to freeze a randomly initialized DINO encoder")
    if tr.mixed_precision is False:  # YAML parses unquoted 'no' as false.
        tr.mixed_precision = "no"
    if tr.mixed_precision not in ("no", "bf16"):
        raise ValueError("train.mixed_precision must be bf16 or 'no'")
    positive = [tr.epochs, tr.accum_steps, val.every_steps, cfg.saver.every_steps,
                data.dataset.render_image_res, data.dataset.source_image_res]
    positive.extend(x for x in (tr.max_steps, val.max_batches) if x is not None)
    if any(type(x) is not int or x <= 0 for x in positive):
        raise ValueError("epochs, step intervals, sizes and limits must be positive integers")
    non_negative = (data.loader.num_workers, data.dataset.sample_side_views,
                    tr.scheduler.warmup_steps, cfg.experiment.seed)
    if data.dataset.source_image_res < 14 or any(type(x) is not int or x < 0 for x in non_negative):
        raise ValueError("invalid resolution, workers, side view count, warmup or seed")
    low, high = data.dataset.enlarge_ratio
    if not 0 < low <= high or tr.optim.lr <= 0:
        raise ValueError("invalid enlargement range or learning rate")
    weights = [value for key, value in tr.loss.items() if key.endswith("_weight")]
    if any(not math.isfinite(w) or w < 0 for w in weights) or not any(weights):
        raise ValueError("loss weights must be finite, non-negative and include a positive weight")
    if tr.loss.pixel_loss_fn not in ("mse", "l1") or type(tr.loss.legacy_double_pixel) is not bool:
        raise ValueError("invalid pixel loss configuration")
    if bool(tr.loss.parsing_weight) != bool(tr.parsing_model_dir):
        raise ValueError("enable face parsing with both parsing_model_dir and a positive parsing_weight")
    return cfg


def build_datasets(cfg):
    from ...datasets import MV_VideoHeadDataset

    train, val = [MV_VideoHeadDataset(cfg.data, split, cfg.experiment.seed) for split in ("train", "val")]
    overlap = train.identities & val.identities
    if overlap:
        raise ValueError(f"train/val identity overlap: {sorted(overlap)}")
    return train, val


def build_model(cfg):
    from safetensors.torch import load_file
    from ...models import ModelLAM

    weights = cfg.train.init_model
    kwargs = dict(cfg.model)
    if weights or cfg.train.resume:
        kwargs["encoder_pretrained"] = False
    model = ModelLAM(**kwargs)
    if weights:
        state = load_file(weights, device="cpu")
        model.load_state_dict(state, strict=True)
        print(f"Strictly loaded {len(state)} decoder tensors from {weights}")
    return model


@REGISTRY_RUNNERS.register("train.lam")
class LAMTrainer(Runner):
    def __init__(self, argv=None):
        if argv is None:
            argv = sys.argv[1:]
        if argv and argv[0] == "train.lam":
            argv = argv[1:]
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--config", default="configs/train_decoder.yaml")
        modes = parser.add_mutually_exclusive_group()
        modes.add_argument("--check", action="store_true", help="resolve configuration without model/data")
        modes.add_argument("--check-data", action="store_true", help="load one sample per split on CPU")
        modes.add_argument("--check-model", action="store_true", help="strictly load train.init_model on CPU")
        parser.add_argument("overrides", nargs="*", metavar="key=value")
        self.args = parser.parse_args(argv)
        self.cfg = load_config(self.args.config, self.args.overrides)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def run(self):
        cfg = self.cfg
        if self.args.check:
            print(OmegaConf.to_yaml(cfg, resolve=True))
            return
        if self.args.check_data:
            for split, dataset in zip(("train", "val"), build_datasets(cfg)):
                sample = dataset[0]
                print(split, len(dataset), sample["uid"],
                      {k: tuple(v.shape) for k, v in sample.items() if hasattr(v, "shape")})
                del sample
            return
        if self.args.check_model:
            if not cfg.train.init_model:
                raise ValueError("--check-model requires train.init_model=path/to/model.safetensors")
            build_model(cfg)
            return

        import torch
        from .base_trainer import Trainer
        from ...losses.decoder import DecoderLoss

        if not torch.cuda.is_available():
            raise RuntimeError("decoder training needs CUDA and the differentiable Gaussian rasterizer")
        torch._dynamo.config.disable = True
        os.environ.update(AP_CAMERA_FIX="1", AP_CROP_FIX="1", AP_ROTATE_GS="1",
                          AP_STABLE_INTERP="1", AP_DISPLAY_FIX="1", AP_CLEAN_SHOULDERS="0")
        trainer = Trainer(cfg)
        try:
            datasets = build_datasets(cfg)
            with trainer.accelerator.main_process_first():
                model = build_model(cfg)
                objective = DecoderLoss(cfg.train, trainer.accelerator.device)
            trainer.train(model, objective, datasets)
        finally:
            trainer.accelerator.end_training()
