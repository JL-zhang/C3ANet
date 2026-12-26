from typing import Optional, Tuple
from .c3net import C3Net


class C3Net_R(C3Net):
    def __init__(
        self,
        img_size: int = 504,
        embed_dims: Tuple[int, int, int, int] = (64, 128, 192, 256),
        res2net_ckpt: Optional[str] = None,
        freeze_backbone: bool = True,
    ):
        super().__init__(
            img_size=img_size,
            backbone="R",
            embed_dims=embed_dims,
            swin_ckpt=None,
            res2net_ckpt=res2net_ckpt,
            freeze_backbone=freeze_backbone,
        )
