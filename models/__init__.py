from typing import Optional, Tuple
from .c3net import C3Net, clean_state_dict, load_c3net_checkpoint
from .c3net_r import C3Net_R
from .c3net_rs import C3Net_RS
from .c3net_s import C3Net_S


def build_c3net(
    variant: str = "RS",
    img_size: int = 504,
    embed_dims: Tuple[int, int, int, int] = (64, 128, 192, 256),
    swin_ckpt: Optional[str] = None,
    res2net_ckpt: Optional[str] = None,
    freeze_backbone: bool = True,
):
    key = variant.upper()
    if key == "R":
        return C3Net_R(
            img_size=img_size,
            embed_dims=embed_dims,
            res2net_ckpt=res2net_ckpt,
            freeze_backbone=freeze_backbone,
        )
    if key == "S":
        return C3Net_S(
            img_size=img_size,
            embed_dims=embed_dims,
            swin_ckpt=swin_ckpt,
            freeze_backbone=freeze_backbone,
        )
    if key == "RS":
        return C3Net_RS(
            img_size=img_size,
            embed_dims=embed_dims,
            swin_ckpt=swin_ckpt,
            res2net_ckpt=res2net_ckpt,
            freeze_backbone=freeze_backbone,
        )
    raise ValueError(f"Unsupported C3Net variant: {variant}")


__all__ = [
    "C3Net",
    "C3Net_R",
    "C3Net_S",
    "C3Net_RS",
    "build_c3net",
    "clean_state_dict",
    "load_c3net_checkpoint",
]
