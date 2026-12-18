import os
import hashlib
import json
import torch

from typing import Literal
from safetensors.torch import load_file
from omegaconf import OmegaConf

from gstransformer.models import model_dict


def build_model(cfg, exp_type: Literal['lam'] = 'lam') -> torch.nn.Module:
    # The complete decoder checkpoint includes the image encoder. No auxiliary
    # pretrained download or permissive partial initialization is needed.
    cfg.model.encoder_pretrained = False
    diagnostics_dir = os.path.abspath(cfg.get(
        'diagnostics_dir', os.path.join(cfg.save_tmp_dump, 'diagnostics')))
    os.makedirs(diagnostics_dir, exist_ok=True)
    OmegaConf.save(config=cfg, f=os.path.join(diagnostics_dir, 'resolved_config.yaml'), resolve=True)
    assert cfg.model_name is not None, 'model_name is required'
    resume = os.path.realpath(os.path.join(cfg.model_name, 'model.safetensors'))
    audit = {'checkpoint_path': resume, 'strict': True, 'status': 'loading'}
    audit_path = os.path.join(diagnostics_dir, 'checkpoint_load.json')
    def save_audit():
        with open(audit_path, 'w', encoding='utf-8') as handle:
            json.dump(audit, handle, indent=2)
    save_audit()
    digest = hashlib.sha256()
    with open(resume, 'rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    audit.update(checkpoint_sha256=digest.hexdigest(), checkpoint_bytes=os.path.getsize(resume))
    save_audit()
    model_class = model_dict[exp_type]
    print(f"model class: {model_class}")
    model = model_class(**cfg.model)
    print("loading pretrained weight from:", resume)
    ckpt = load_file(resume, device='cpu')
    state_dict = model.state_dict()
    missing = sorted(state_dict.keys() - ckpt.keys())
    unexpected = sorted(ckpt.keys() - state_dict.keys())
    mismatches = {key: {'checkpoint': list(ckpt[key].shape), 'model': list(state_dict[key].shape)}
                  for key in state_dict.keys() & ckpt.keys()
                  if state_dict[key].shape != ckpt[key].shape}
    audit.update(expected_tensor_count=len(state_dict), checkpoint_tensor_count=len(ckpt),
                 loaded_tensor_count=0, missing_keys=missing, unexpected_keys=unexpected,
                 shape_mismatches=mismatches)
    if missing or unexpected or mismatches:
        audit['status'] = 'rejected'
        save_audit()
        raise RuntimeError(f'Checkpoint does not exactly match the model; see {audit_path}')
    model.load_state_dict(ckpt, strict=True)
    audit.update(status='loaded', loaded_tensor_count=len(ckpt))
    save_audit()
    print(f"Strictly loaded all {len(ckpt)} tensors; audit: {audit_path}")
    del ckpt
    return model.eval()
