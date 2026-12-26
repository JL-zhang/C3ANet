import argparse
import os
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from models import build_c3net, load_c3net_checkpoint
from utils import CODTestDataset


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="RS", choices=["R", "S", "RS"])
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data_root", type=str, default="./data/TestDataset")
    parser.add_argument("--datasets", type=str, nargs="+", default=["CHAMELEON", "CAMO", "COD10K", "NC4K"])
    parser.add_argument("--img_size", type=int, default=504)
    parser.add_argument("--save_dir", type=str, default="./results")
    parser.add_argument("--save_edge", action="store_true")
    parser.add_argument("--num_workers", type=int, default=2)
    return parser.parse_args()


def _save_prob_map(prob, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    norm = (prob - prob.min()) / (prob.max() - prob.min() + 1e-8)
    arr = (norm * 255.0).astype(np.uint8)
    Image.fromarray(arr).save(path)


@torch.no_grad()
def main():
    opt = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_c3net(
        variant=opt.variant,
        img_size=opt.img_size,
        freeze_backbone=True,
    )
    meta = load_c3net_checkpoint(model, opt.ckpt, strict=True)
    epoch = int(meta.get("epoch", 50)) if isinstance(meta, dict) else 50
    model.to(device).eval()

    for dataset_name in opt.datasets:
        dataset_root = os.path.join(opt.data_root, dataset_name)
        if not os.path.isdir(dataset_root):
            continue

        dataset = CODTestDataset(dataset_root, img_size=opt.img_size)
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=opt.num_workers)
        out_dir = os.path.join(opt.save_dir, f"C3Net_{opt.variant}", dataset_name)
        os.makedirs(out_dir, exist_ok=True)
        edge_dir = os.path.join(out_dir, "Edge")
        if opt.save_edge:
            os.makedirs(edge_dir, exist_ok=True)

        for images, depths, orig_sizes, names in tqdm(loader, desc=f"C3Net-{opt.variant} [{dataset_name}]"):
            images = images.to(device, non_blocking=True)
            depths = depths.to(device, non_blocking=True)
            orig_h = int(orig_sizes[0, 0].item())
            orig_w = int(orig_sizes[0, 1].item())

            preds, edges = model(images, depths, epoch=epoch)
            p1 = F.interpolate(preds[0], size=(orig_h, orig_w), mode="bilinear", align_corners=False)
            prob = torch.sigmoid(p1)[0, 0].cpu().numpy()
            _save_prob_map(prob, os.path.join(out_dir, f"{names[0]}.png"))

            if opt.save_edge:
                e1 = F.interpolate(edges[0], size=(orig_h, orig_w), mode="bilinear", align_corners=False)
                e_prob = e1[0, 0].cpu().numpy()
                _save_prob_map(e_prob, os.path.join(edge_dir, f"{names[0]}.png"))


if __name__ == "__main__":
    main()
