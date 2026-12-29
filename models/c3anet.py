import re
from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones.res2net import res2net50_v1b_26w_4s
from .backbones.swin import SwinLargeEncoder
from .modules import BERM, CBR, CCAM, RRM

_UNUSED_ARCONV_RE = re.compile(r"\.arconv\.convs\.[1-8]\.")


class C3ANet(nn.Module):
    def __init__(
        self,
        img_size: int = 504,
        backbone: str = "RS",
        embed_dims: Tuple[int, int, int, int] = (64, 128, 192, 256),
        swin_ckpt: Optional[str] = None,
        res2net_ckpt: Optional[str] = None,
        freeze_backbone: bool = True,
    ):
        super().__init__()
        backbone = backbone.upper()
        if backbone not in ("R", "S", "RS"):
            raise ValueError(f"Unsupported backbone variant: {backbone}")

        self.img_size = img_size
        self.backbone_type = backbone
        self.embed_dims = embed_dims
        self.freeze_backbone = freeze_backbone

        if backbone in ("RS", "S"):
            self.rgb_encoder = SwinLargeEncoder(img_size=img_size, ckpt_path=swin_ckpt)
            rgb_dims = (192, 384, 768, 768)
        else:
            self.rgb_encoder = res2net50_v1b_26w_4s(ckpt_path=res2net_ckpt)
            rgb_dims = (256, 512, 1024, 2048)

        if backbone in ("RS", "R"):
            self.depth_encoder = res2net50_v1b_26w_4s(ckpt_path=res2net_ckpt)
            depth_dims = (256, 512, 1024, 2048)
        else:
            self.depth_encoder = SwinLargeEncoder(img_size=img_size, ckpt_path=swin_ckpt)
            depth_dims = (192, 384, 768, 768)

        if freeze_backbone:
            self.set_backbone_frozen(True)

        self.rgb_proj = nn.ModuleList([CBR(ci, co, kernel_size=1) for ci, co in zip(rgb_dims, embed_dims)])
        self.depth_proj = nn.ModuleList([CBR(ci, co, kernel_size=1) for ci, co in zip(depth_dims, embed_dims)])
        self.berm = nn.ModuleList([BERM(c) for c in embed_dims])
        self.ccam = nn.ModuleList([CCAM(c) for c in embed_dims])

        c1, c2, c3, c4 = embed_dims
        self.rrm3 = RRM(low_channels=c3, high_channels=c4, out_channels=c3)
        self.rrm2 = RRM(low_channels=c2, high_channels=c3, out_channels=c2)
        self.rrm1 = RRM(low_channels=c1, high_channels=c2, out_channels=c1)

    def set_backbone_frozen(self, frozen: bool = True):
        self.freeze_backbone = frozen
        for module in (self.rgb_encoder, self.depth_encoder):
            for param in module.parameters():
                param.requires_grad = not frozen
            if frozen:
                module.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_backbone:
            self.rgb_encoder.eval()
            self.depth_encoder.eval()
        return self

    def forward(self, image: torch.Tensor, depth: torch.Tensor, epoch: int = 50, return_trust_maps: bool = False):
        in_size = image.shape[-2:]
        if depth.shape[1] == 1:
            depth = depth.repeat(1, 3, 1, 1)

        if self.freeze_backbone:
            with torch.no_grad():
                raw_i = self.rgb_encoder(image)
                raw_d = self.depth_encoder(depth)
        else:
            raw_i = self.rgb_encoder(image)
            raw_d = self.depth_encoder(depth)

        i_feats = [proj(f) for proj, f in zip(self.rgb_proj, raw_i)]
        d_feats = []
        for proj, fd, fi in zip(self.depth_proj, raw_d, i_feats):
            fd_p = proj(fd)
            if fd_p.shape[-2:] != fi.shape[-2:]:
                fd_p = F.interpolate(fd_p, size=fi.shape[-2:], mode="bilinear", align_corners=False)
            d_feats.append(fd_p)

        e_feats = [berm_n(fi) for berm_n, fi in zip(self.berm, i_feats)]

        fca_feats, w_depths, w_edges = [], [], []
        for ccam_n, fi, fe, fd in zip(self.ccam, i_feats, e_feats, d_feats):
            fca_n, w_d, w_e = ccam_n(fi, fe, fd, epoch=epoch)
            fca_feats.append(fca_n)
            w_depths.append(w_d)
            w_edges.append(w_e)

        fca1, fca2, fca3, fca4 = fca_feats
        fcc3, p3 = self.rrm3(fca3, fca4)
        fcc2, p2 = self.rrm2(fca2, fcc3)
        _, p1 = self.rrm1(fca1, fcc2)

        preds = tuple(F.interpolate(p, size=in_size, mode="bilinear", align_corners=False) for p in (p1, p2, p3))
        edges = tuple(F.interpolate(e, size=in_size, mode="bilinear", align_corners=False) for e in e_feats)
        if return_trust_maps:
            return preds, edges, {"w_depth": w_depths, "w_edge": w_edges}
        return preds, edges


def clean_state_dict(raw_ckpt) -> Tuple[Dict[str, torch.Tensor], Dict]:
    meta = {}
    if isinstance(raw_ckpt, dict) and "state_dict" in raw_ckpt:
        state_dict = raw_ckpt["state_dict"]
        meta = {k: v for k, v in raw_ckpt.items() if k != "state_dict"}
    elif isinstance(raw_ckpt, dict) and "model" in raw_ckpt:
        state_dict = raw_ckpt["model"]
        meta = {k: v for k, v in raw_ckpt.items() if k != "model"}
    else:
        state_dict = raw_ckpt

    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        key = k.replace("module.", "", 1)
        if key.endswith("atten_mask") or key.endswith("attn_mask"):
            continue
        if _UNUSED_ARCONV_RE.search(key):
            continue
        cleaned[key] = v
    return cleaned, meta


def load_c3anet_checkpoint(model: nn.Module, ckpt_path: str, strict: bool = True) -> Dict:
    raw_ckpt = torch.load(ckpt_path, map_location="cpu")
    cleaned, meta = clean_state_dict(raw_ckpt)
    model.load_state_dict(cleaned, strict=strict)
    return meta
