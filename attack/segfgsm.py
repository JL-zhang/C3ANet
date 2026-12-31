import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from attack_utils import (
    AttackDataset,
    load_sinet_surrogate,
    normalize_imagenet,
    save_adversarial_batch,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="../Data")
    parser.add_argument("--datasets", type=str, nargs="+", default=["CAMO", "COD10K"])
    parser.add_argument("--sinet_ckpt", type=str, default="./SINet/SINet_40.pth")
    parser.add_argument("--save_root", type=str, default="./AdvImages/SegFGSM")
    parser.add_argument("--img_size", type=int, default=352)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--eps", type=float, default=8.0 / 255.0)
    parser.add_argument("--alpha", type=float, default=8.0 / 255.0)
    parser.add_argument("--loss", type=str, default="bce", choices=["bce", "l2"])
    return parser.parse_args()


def seg_pixel_loss(logits: torch.Tensor, gts: torch.Tensor, loss_type: str) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    gt_bin = (gts >= 0.5).float()
    correct_mask = ((probs >= 0.5).float() == gt_bin).float()
    if loss_type == "l2":
        per_pixel = (probs - gt_bin) ** 2
    else:
        per_pixel = F.binary_cross_entropy_with_logits(logits, gt_bin, reduction="none")
    correct_count = correct_mask.sum().clamp(min=1.0)
    return (per_pixel * correct_mask).sum() / correct_count


def segfgsm_attack_batch(
    model: torch.nn.Module,
    images: torch.Tensor,
    gts: torch.Tensor,
    eps: float,
    alpha: float,
    loss_type: str,
) -> torch.Tensor:
    delta = torch.zeros_like(images, requires_grad=True)
    adv_images = torch.clamp(images + delta, 0.0, 1.0)
    cam_sm, cam_im = model(normalize_imagenet(adv_images))
    loss = seg_pixel_loss(cam_sm, gts, loss_type) + seg_pixel_loss(cam_im, gts, loss_type)
    grad = torch.autograd.grad(loss, delta, retain_graph=False, create_graph=False)[0]
    delta = torch.clamp(alpha * grad.sign(), -eps, eps)
    delta = torch.clamp(images + delta, 0.0, 1.0) - images
    return delta.detach()


def main():
    opt = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_sinet_surrogate(opt.sinet_ckpt, device=device)

    for ds in opt.datasets:
        img_dir = os.path.join(opt.data_root, ds, "Imgs")
        gt_dir = os.path.join(opt.data_root, ds, "GT")
        save_dir = os.path.join(opt.save_root, ds, "Imgs")
        dataset = AttackDataset(img_dir, gt_dir, img_size=opt.img_size)
        loader = DataLoader(dataset, batch_size=opt.batch_size, shuffle=False, num_workers=opt.num_workers)

        for images, gts, img_paths, filenames, _ in tqdm(loader, desc=f"SegFGSM [{ds}]"):
            images = images.to(device, non_blocking=True)
            gts = gts.to(device, non_blocking=True)
            delta = segfgsm_attack_batch(
                model=model,
                images=images,
                gts=gts,
                eps=opt.eps,
                alpha=opt.alpha,
                loss_type=opt.loss,
            )
            save_adversarial_batch(delta, list(img_paths), list(filenames), save_dir)


if __name__ == "__main__":
    main()
