"""Loss terms for composited multiview decoder predictions."""
import torch
from torch import nn

from .pixelwise import PixelLoss
from .offset_reg import OffsetReg
from .ssim import ssim


class DecoderLoss(nn.Module):
    def __init__(self, train, device):
        super().__init__()
        self.cfg = train.loss
        self.pixel = PixelLoss(option=self.cfg.pixel_loss_fn)
        self.offset = OffsetReg(sigma=self.cfg.offset_sigma)
        if self.cfg.perceptual_weight:
            from .lpips.lpips import LPIPS

            self.perceptual = LPIPS(net_type="alex").to(device).requires_grad_(False).eval()
        if self.cfg.parsing_weight:
            from facexlib.parsing import init_parsing_model

            self.parser = init_parsing_model(model_name="bisenet", device=device,
                                             model_rootpath=train.parsing_model_dir)
            self.parser.requires_grad_(False).eval()

    @torch.no_grad()
    def _face_mask(self, rgb):
        from torchvision.transforms.functional import normalize

        images = rgb.flatten(0, 1)
        preds = self.parser(normalize(images, [.485, .456, .406], [.229, .224, .225]))[0]
        labels = preds.argmax(1, keepdim=True)
        mask = torch.isin(labels, labels.new_tensor([2, 3, 4, 5, 6, 11, 12, 13]))
        return mask.unflatten(0, rgb.shape[:2])

    def forward(self, prediction, target):
        rgb = prediction["comp_rgb"].float()
        if rgb.shape != target.shape or rgb.ndim != 5 or rgb.shape[2] != 3:
            raise ValueError(f"expected matching [B,V,3,H,W] RGB, got {rgb.shape}, {target.shape}")
        cfg, terms = self.cfg, {}
        if cfg.pixel_weight:
            weight = cfg.pixel_weight * (2 if cfg.legacy_double_pixel else 1)
            terms["pixel"] = weight * self.pixel(rgb, target)
        if cfg.perceptual_weight:
            # Preserve the decoder recipe's [0,1] LPIPS inputs.
            terms["perceptual"] = cfg.perceptual_weight * self.perceptual(rgb, target)
        if cfg.parsing_weight:
            mask = self._face_mask(rgb)
            terms["parsing"] = cfg.parsing_weight * self.pixel(rgb * mask, target * mask)
        if cfg.offset_reg_weight:
            offsets = torch.stack([gs.offset.float() for gs in prediction["cano_gs_lst"]])
            terms["offset"] = cfg.offset_reg_weight * self.offset(offsets)
        if cfg.ssim_weight:
            terms["ssim"] = cfg.ssim_weight * (1 - ssim(rgb, target))
        loss = sum(terms.values())
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite decoder loss: {terms}")
        return loss, {key: value.detach() for key, value in terms.items()}
