import os
import random
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp")
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def _list_by_stem(root):
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Directory not found: {root}")
    return {
        os.path.splitext(name)[0]: os.path.join(root, name)
        for name in sorted(os.listdir(root))
        if name.lower().endswith(IMG_EXTENSIONS)
    }


def _read_gray(path):
    return np.array(Image.open(path).convert("L"), dtype=np.uint8)


class CODTrainDataset(Dataset):
    def __init__(self, data_root, img_size=504):
        self.img_size = img_size
        images = _list_by_stem(os.path.join(data_root, "Imgs"))
        gts = _list_by_stem(os.path.join(data_root, "GT"))
        depths = _list_by_stem(os.path.join(data_root, "Depth"))

        edge_dir = os.path.join(data_root, "Edge")
        self.has_edge_dir = os.path.isdir(edge_dir)
        if self.has_edge_dir:
            edges = _list_by_stem(edge_dir)
            self.stems = sorted(set(images) & set(gts) & set(depths) & set(edges))
            self.edges = [edges[s] for s in self.stems]
        else:
            self.stems = sorted(set(images) & set(gts) & set(depths))
            self.edges = []

        if not self.stems:
            raise RuntimeError(f"No matched training samples found in {data_root}")

        self.images = [images[s] for s in self.stems]
        self.gts = [gts[s] for s in self.stems]
        self.depths = [depths[s] for s in self.stems]

        self.img_transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )
        self.mask_transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
            ]
        )
        self.kernel = np.ones((5, 5), np.uint8)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, index):
        image = Image.open(self.images[index]).convert("RGB")
        depth = Image.open(self.depths[index]).convert("RGB")
        gt = Image.open(self.gts[index]).convert("L")

        if self.has_edge_dir:
            edge = _read_gray(self.edges[index])
            edge = cv2.dilate(edge, self.kernel, iterations=1)
        else:
            gt_np = np.array(gt, dtype=np.uint8)
            edge = cv2.morphologyEx(gt_np, cv2.MORPH_GRADIENT, self.kernel)

        if random.random() < 0.5:
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            depth = depth.transpose(Image.FLIP_LEFT_RIGHT)
            gt = gt.transpose(Image.FLIP_LEFT_RIGHT)
            edge = np.ascontiguousarray(edge[:, ::-1])

        image = self.img_transform(image)
        depth = self.img_transform(depth)
        gt = self.mask_transform(gt)
        edge = self.mask_transform(Image.fromarray(edge))
        return image, depth, gt, edge


class CODTestDataset(Dataset):
    def __init__(self, dataset_root, img_size=504):
        self.img_size = img_size
        images = _list_by_stem(os.path.join(dataset_root, "Imgs"))
        depths = _list_by_stem(os.path.join(dataset_root, "Depth"))
        gt_dir = os.path.join(dataset_root, "GT")
        self.has_gt = os.path.isdir(gt_dir)

        if self.has_gt:
            gts = _list_by_stem(gt_dir)
            self.stems = sorted(set(images) & set(depths) & set(gts))
            self.gts = [gts[s] for s in self.stems]
        else:
            self.stems = sorted(set(images) & set(depths))
            self.gts = []

        if not self.stems:
            raise RuntimeError(f"No matched test samples found in {dataset_root}")

        self.images = [images[s] for s in self.stems]
        self.depths = [depths[s] for s in self.stems]

        self.img_transform = transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            ]
        )

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, index):
        image = Image.open(self.images[index]).convert("RGB")
        depth = Image.open(self.depths[index]).convert("RGB")
        if self.has_gt:
            with Image.open(self.gts[index]) as gt_img:
                orig_w, orig_h = gt_img.size
        else:
            orig_w, orig_h = image.size

        return (
            self.img_transform(image),
            self.img_transform(depth),
            torch.tensor([orig_h, orig_w], dtype=torch.long),
            self.stems[index],
        )
