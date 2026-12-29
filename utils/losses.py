import torch
import torch.nn.functional as F


def structure_loss(pred, mask):
    weight = 1.0 + 5.0 * torch.abs(F.avg_pool2d(mask, kernel_size=31, stride=1, padding=15) - mask)

    wbce = F.binary_cross_entropy_with_logits(pred, mask, reduction="none")
    wbce = (weight * wbce).sum(dim=(2, 3)) / weight.sum(dim=(2, 3))

    pred_prob = torch.sigmoid(pred)
    inter = ((pred_prob * mask) * weight).sum(dim=(2, 3))
    union = ((pred_prob + mask) * weight).sum(dim=(2, 3))
    wiou = 1.0 - (inter + 1.0) / (union - inter + 1.0)
    return (wbce + wiou).mean()


def dice_loss(pred, target, smooth=1.0):
    pred_flat = pred.contiguous().view(pred.shape[0], -1)
    target_flat = target.contiguous().view(target.shape[0], -1)
    num = 2.0 * torch.sum(pred_flat * target_flat, dim=1) + smooth
    den = torch.sum(pred_flat.pow(2) + target_flat.pow(2), dim=1) + smooth
    return (1.0 - num / den).mean()


def c3anet_loss(preds, edges, gt, edge_gt):
    seg_losses = [structure_loss(p, gt) for p in preds]
    edge_losses = [dice_loss(e, edge_gt) for e in edges]
    loss_seg = sum(seg_losses)
    loss_edge = sum(edge_losses)
    total = loss_seg + loss_edge
    return total, loss_seg, loss_edge
