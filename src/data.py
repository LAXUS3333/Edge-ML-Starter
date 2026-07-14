"""ImageFolder loaders. Nothing clever, which is the point."""
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def build_transforms(cfg, train):
    size = cfg.data.image_size
    norm = transforms.Normalize(mean=cfg.data.mean, std=cfg.data.std)
    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize(int(size * 1.14)),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        norm,
    ])


def build_loader(cfg, split, shuffle=None):
    sub = getattr(cfg.data, f"{split}_dir")
    root = Path(cfg.data.root) / sub
    if not root.exists():
        raise FileNotFoundError(
            f"{root} does not exist. Expected ImageFolder layout: "
            f"{cfg.data.root}/{sub}/<class_name>/*.jpg"
        )
    is_train = split == "train"
    ds = datasets.ImageFolder(root, transform=build_transforms(cfg, is_train))
    if len(ds.classes) != cfg.model.num_classes:
        raise ValueError(
            f"Found {len(ds.classes)} class folders in {root} but config says "
            f"num_classes={cfg.model.num_classes}. Fix one of them."
        )
    loader = DataLoader(
        ds,
        batch_size=cfg.data.batch_size,
        shuffle=is_train if shuffle is None else shuffle,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=is_train,
        persistent_workers=cfg.data.num_workers > 0,
    )
    return loader, ds.classes
