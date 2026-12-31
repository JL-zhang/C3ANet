import argparse
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from attack_utils import (
    AttackDataset,
    compute_surrogate_loss,
    load_sinet_surrogate,
    normalize_imagenet,
    save_adversarial_batch,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="../Data")
    parser.add_argument("--datasets", type=str, nargs="+", default=["CAMO", "COD10K"])
    parser.add_argument("--sinet_ckpt", type=str, default="./SINet/SINet_40.pth")
    parser.add_argument("--save_root", type=str, default="./AdvImages/UPGD")
    parser.add_argument("--img_size", type=int, default=352)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--eps", type=float, default=8.0 / 255.0)
    parser.add_argument("--alpha", type=float, default=0.005)
    parser.add_argument("--decay", type=float, default=1.0)
    parser.add_argument("--loss", type=str, default="bce", choices=["bce", "l2"])
    return parser.parse_args()


def upgd_attack_batch(
    model: torch.nn.Module,
    images: torch.Tensor,
    steps: int,
    eps: float,
    alpha: float,
    decay: float,
    loss_type: str,
) -> torch.Tensor:
    target = torch.zeros((images.shape[0], 1, images.shape[2], images.shape[3]), device=images.device, dtype=images.dtype)
    delta = torch.zeros_like(images)
    momentum = torch.zeros_like(images)

    for _ in range(steps):
        delta.requires_grad_(True)
        adv_images = torch.clamp(images + delta, 0.0, 1.0)
        cam_sm, cam_im = model(normalize_imagenet(adv_images))
        loss = compute_surrogate_loss(cam_sm, cam_im, target, loss_type=loss_type)
        grad = torch.autograd.grad(loss, delta, retain_graph=False, create_graph=False)[0]
        grad_norm = grad / torch.mean(torch.abs(grad), dim=(1, 2, 3), keepdim=True).clamp(min=1e-12)
        momentum = momentum * decay + grad_norm
        delta = delta.detach() - alpha * momentum.sign()
        delta = torch.clamp(delta, -eps, eps)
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

        for images, _, img_paths, filenames, _ in tqdm(loader, desc=f"UPGD [{ds}]"):
            images = images.to(device, non_blocking=True)
            delta = upgd_attack_batch(
                model=model,
                images=images,
                steps=opt.steps,
                eps=opt.eps,
                alpha=opt.alpha,
                decay=opt.decay,
                loss_type=opt.loss,
            )
            save_adversarial_batch(delta, list(img_paths), list(filenames), save_dir)


if __name__ == "__main__":
    main()
