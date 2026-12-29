from typing import Optional, Tuple
from .c3anet import C3ANet, clean_state_dict, load_c3anet_checkpoint
from .c3anet_r import C3ANet_R
from .c3anet_rs import C3ANet_RS
from .c3anet_s import C3ANet_S


def build_c3anet(
    variant: str = "RS",
    img_size: int = 504,
    embed_dims: Tuple[int, int, int, int] = (64, 128, 192, 256),
    swin_ckpt: Optional[str] = None,
    res2net_ckpt: Optional[str] = None,
    freeze_backbone: bool = True,
):
    key = variant.upper()
    if key == "R":
        return C3ANet_R(
            img_size=img_size,
            embed_dims=embed_dims,
            res2net_ckpt=res2net_ckpt,
            freeze_backbone=freeze_backbone,
        )
    if key == "S":
        return C3ANet_S(
            img_size=img_size,
            embed_dims=embed_dims,
            swin_ckpt=swin_ckpt,
            freeze_backbone=freeze_backbone,
        )
    if key == "RS":
        return C3ANet_RS(
            img_size=img_size,
            embed_dims=embed_dims,
            swin_ckpt=swin_ckpt,
            res2net_ckpt=res2net_ckpt,
            freeze_backbone=freeze_backbone,
        )
    raise ValueError(f"Unsupported C3ANet variant: {variant}")


__all__ = [
    "C3ANet",
    "C3ANet_R",
    "C3ANet_S",
    "C3ANet_RS",
    "build_c3anet",
    "clean_state_dict",
    "load_c3anet_checkpoint",
]
