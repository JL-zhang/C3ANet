from typing import Optional, Tuple
from .c3net import C3Net


class C3Net_RS(C3Net):
    def __init__(
        self,
        img_size: int = 504,
        embed_dims: Tuple[int, int, int, int] = (64, 128, 192, 256),
        swin_ckpt: Optional[str] = None,
        res2net_ckpt: Optional[str] = None,
        freeze_backbone: bool = True,
    ):
        super().__init__(
            img_size=img_size,
            backbone="RS",
            embed_dims=embed_dims,
            swin_ckpt=swin_ckpt,
            res2net_ckpt=res2net_ckpt,
            freeze_backbone=freeze_backbone,
        )
