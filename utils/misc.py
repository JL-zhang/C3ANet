import os
import random
import numpy as np
import torch


def seed_everything(seed=2021):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def clip_gradient(optimizer, grad_clip):
    for group in optimizer.param_groups:
        for param in group["params"]:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def poly_lr(optimizer, init_lr, curr_epoch, max_epoch, power=0.9):
    lr = init_lr * (1.0 - float(curr_epoch) / float(max_epoch)) ** power
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr
    return lr


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / max(self.count, 1)


def save_checkpoint(model, path, epoch, variant, img_size, freeze_backbone):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    net = model.module if hasattr(model, "module") else model
    payload = {
        "epoch": epoch,
        "backbone": variant,
        "img_size": img_size,
        "embed_dims": tuple(net.embed_dims),
        "freeze_backbone": freeze_backbone,
        "state_dict": net.state_dict(),
    }
    torch.save(payload, path)
