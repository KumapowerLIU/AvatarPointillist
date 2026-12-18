from importlib.util import find_spec
from pathlib import Path

import torch


def normalize_activation(x, eps=1e-10):
    norm_factor = torch.sqrt(torch.sum(x ** 2, dim=1, keepdim=True) + eps)
    return x / (norm_factor + eps)


def get_state_dict(net_type: str = 'alex', version: str = '0.1'):
    """Use the calibrated weights included in the pinned lpips distribution."""
    spec = find_spec("lpips")
    if spec is None or spec.origin is None:
        raise ImportError("lpips==0.1.4 is required for the decoder perceptual loss")
    filename = Path(spec.origin).parent / "weights" / f"v{version}" / f"{net_type}.pth"
    state = torch.load(filename, map_location="cpu", weights_only=True)
    return {k.removeprefix("lin").replace("model.", ""): v for k, v in state.items()}
