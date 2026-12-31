import os
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms

from SINet import SINet_ResNet50

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def list_images_by_stem(root: str) -> Dict[str, str]:
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Directory not found: {root}")
    return {
        os.path.splitext(name)[0]: os.path.join(root, name)
        for name in sorted(os.listdir(root))
        if name.lower().endswith(IMG_EXTENSIONS)
    }


class AttackDataset(Dataset):
    def __init__(self, img_dir: str, gt_dir: str, img_size: int = 352):
        self.img_size = img_size
        imgs = list_images_by_stem(img_dir)
        gts = list_images_by_stem(gt_dir)
        self.stems = sorted(set(imgs) & set(gts))
        if not self.stems:
            raise RuntimeError(f"No matched image/GT pairs found in {img_dir} and {gt_dir}")
        self.img_paths = [imgs[s] for s in self.stems]
        self.gt_paths = [gts[s] for s in self.stems]
        self.img_tf = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
            ]
        )
        self.gt_tf = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
            ]
        )

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int):
        img_path = self.img_paths[idx]
        gt_path = self.gt_paths[idx]
        img_pil = Image.open(img_path).convert("RGB")
        gt_pil = Image.open(gt_path).convert("L")
        orig_w, orig_h = img_pil.size
        return (
            self.img_tf(img_pil),
            self.gt_tf(gt_pil),
            img_path,
            os.path.basename(img_path),
            torch.tensor([orig_h, orig_w], dtype=torch.long),
        )


def load_sinet_surrogate(ckpt_path: str, device: torch.device, channel: int = 32) -> nn.Module:
    if not ckpt_path or not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"SINet checkpoint not found: {ckpt_path}")
    model = SINet_ResNet50(channel=channel)
    raw = torch.load(ckpt_path, map_location="cpu")
    if isinstance(raw, dict) and "state_dict" in raw:
        state_dict = raw["state_dict"]
    elif isinstance(raw, dict) and "model" in raw:
        state_dict = raw["model"]
    else:
        state_dict = raw
    cleaned = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(cleaned, strict=False)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def normalize_imagenet(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=x.dtype, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def compute_surrogate_loss(
    cam_sm: torch.Tensor,
    cam_im: torch.Tensor,
    target: torch.Tensor,
    loss_type: str = "bce",
) -> torch.Tensor:
    if loss_type == "l2":
        return F.mse_loss(torch.sigmoid(cam_sm), target) + F.mse_loss(torch.sigmoid(cam_im), target)
    return F.binary_cross_entropy_with_logits(cam_sm, target) + F.binary_cross_entropy_with_logits(cam_im, target)


def save_adversarial_batch(
    delta_batch: torch.Tensor,
    img_paths: List[str],
    filenames: List[str],
    save_dir: str,
):
    os.makedirs(save_dir, exist_ok=True)
    to_tensor = transforms.ToTensor()
    for i in range(delta_batch.shape[0]):
        orig_pil = Image.open(img_paths[i]).convert("RGB")
        orig_w, orig_h = orig_pil.size
        orig_t = to_tensor(orig_pil).unsqueeze(0).to(delta_batch.device)
        delta_up = F.interpolate(
            delta_batch[i : i + 1].detach(),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        )
        adv_t = torch.clamp(orig_t + delta_up, 0.0, 1.0)[0].cpu().permute(1, 2, 0).numpy()
        adv_u8 = np.clip(adv_t * 255.0, 0.0, 255.0).astype(np.uint8)
        Image.fromarray(adv_u8).save(os.path.join(save_dir, filenames[i]))
