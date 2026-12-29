import argparse
import os
import time
from datetime import datetime
import torch
from torch.utils.data import DataLoader

from models import build_c3anet, load_c3anet_checkpoint
from utils import (
    AverageMeter,
    CODTrainDataset,
    c3anet_loss,
    clip_gradient,
    poly_lr,
    save_checkpoint,
    seed_everything,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, default="RS", choices=["R", "S", "RS"])
    parser.add_argument("--data_root", type=str, default="./data/TrainDataset")
    parser.add_argument("--img_size", type=int, default=504)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--clip", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--swin_ckpt", type=str, default=None)
    parser.add_argument("--res2net_ckpt", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--save_dir", type=str, default="./checkpoints")
    parser.add_argument("--save_freq", type=int, default=5)
    parser.add_argument("--print_freq", type=int, default=50)
    parser.add_argument("--freeze_backbone", dest="freeze_backbone", action="store_true", default=True)
    parser.add_argument("--unfreeze_backbone", dest="freeze_backbone", action="store_false")
    return parser.parse_args()


def main():
    opt = parse_args()
    seed_everything(opt.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_c3anet(
        variant=opt.variant,
        img_size=opt.img_size,
        swin_ckpt=opt.swin_ckpt,
        res2net_ckpt=opt.res2net_ckpt,
        freeze_backbone=opt.freeze_backbone,
    ).to(device)

    if opt.resume is not None:
        load_c3anet_checkpoint(model, opt.resume, strict=True)

    train_dataset = CODTrainDataset(opt.data_root, img_size=opt.img_size)
    train_loader = DataLoader(
        train_dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_workers,
        pin_memory=True,
        drop_last=True,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    total_count = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_count = sum(p.numel() for p in trainable_params) / 1e6
    optimizer = torch.optim.AdamW(trainable_params, lr=opt.lr, weight_decay=opt.weight_decay)

    print(
        f"[C3ANet-{opt.variant}] device={device} img_size={opt.img_size} "
        f"freeze_backbone={opt.freeze_backbone} total={total_count:.2f}M "
        f"trainable={trainable_count:.2f}M samples={len(train_dataset)}"
    )

    total_step = len(train_loader)
    for epoch in range(opt.epochs):
        cur_lr = poly_lr(optimizer, opt.lr, epoch, opt.epochs)
        model.train()

        loss_meter = AverageMeter()
        seg_meter = AverageMeter()
        edge_meter = AverageMeter()
        start_time = time.time()

        for step, (images, depths, gts, edges_gt) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=True)
            depths = depths.to(device, non_blocking=True)
            gts = gts.to(device, non_blocking=True)
            edges_gt = edges_gt.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            preds, edges = model(images, depths, epoch=epoch + 1)
            loss, loss_seg, loss_edge = c3anet_loss(preds, edges, gts, edges_gt)
            loss.backward()
            clip_gradient(optimizer, opt.clip)
            optimizer.step()

            batch_n = images.size(0)
            loss_meter.update(loss.item(), batch_n)
            seg_meter.update(loss_seg.item(), batch_n)
            edge_meter.update(loss_edge.item(), batch_n)

            if step % opt.print_freq == 0 or step == total_step:
                now = datetime.now().strftime("%H:%M:%S")
                print(
                    f"[{now}] Epoch [{epoch + 1:03d}/{opt.epochs:03d}] "
                    f"Step [{step:04d}/{total_step:04d}] lr {cur_lr:.6f} "
                    f"loss {loss_meter.avg:.4f} seg {seg_meter.avg:.4f} edge {edge_meter.avg:.4f}"
                )

        elapsed = time.time() - start_time
        print(f"[Epoch {epoch + 1:03d}] time {elapsed:.1f}s avg_loss {loss_meter.avg:.4f}")

        if (epoch + 1) % opt.save_freq == 0 or (epoch + 1) == opt.epochs:
            ckpt_name = f"C3ANet_{opt.variant}_{opt.img_size}_epoch{epoch + 1}.pth"
            ckpt_path = os.path.join(opt.save_dir, ckpt_name)
            save_checkpoint(
                model,
                ckpt_path,
                epoch=epoch + 1,
                variant=opt.variant,
                img_size=opt.img_size,
                freeze_backbone=opt.freeze_backbone,
            )


if __name__ == "__main__":
    main()
