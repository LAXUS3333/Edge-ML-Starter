"""Test-set eval with a confusion matrix. Run after train.py.

python -m src.eval --config configs/default.yaml --ckpt runs/baseline/best.pt
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")   # Kaggle and headless Pi have no display. Set before pyplot.
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix

from src.config import load_config
from src.data import build_loader
from src.models import load_checkpoint


@torch.no_grad()
def collect(model, loader, device):
    preds, trues = [], []
    for x, y in loader:
        out = model(x.to(device))
        preds.append(out.argmax(1).cpu().numpy())
        trues.append(y.numpy())
    return np.concatenate(trues), np.concatenate(preds)


def plot_cm(cm, classes, path, normalize=True):
    m = cm.astype(float) / cm.sum(axis=1, keepdims=True) if normalize else cm
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(len(classes)):
        for j in range(len(classes)):
            val = f"{m[i, j]:.2f}" if normalize else int(m[i, j])
            ax.text(j, i, val, ha="center", va="center",
                    color="white" if m[i, j] > (m.max() / 2) else "black", fontsize=8)
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(cfg.run.device if torch.cuda.is_available() else "cpu")
    model, ckpt = load_checkpoint(args.ckpt, map_location=device)
    model = model.to(device)
    classes = ckpt["classes"]

    loader, loader_classes = build_loader(cfg, args.split, shuffle=False)
    if loader_classes != classes:
        raise ValueError(
            f"Class order mismatch. Checkpoint: {classes}. Data: {loader_classes}. "
            "ImageFolder sorts alphabetically, so a renamed folder silently remaps "
            "your labels. Fix the folder names."
        )

    y_true, y_pred = collect(model, loader, device)
    report = classification_report(y_true, y_pred, target_names=classes, digits=4, output_dict=True)
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))

    cm = confusion_matrix(y_true, y_pred)
    plot_cm(cm, classes, cfg.run.dir / f"confusion_{args.split}.png")
    with open(cfg.run.dir / f"report_{args.split}.json", "w") as f:
        json.dump({"report": report, "confusion_matrix": cm.tolist(), "classes": classes}, f, indent=2)


if __name__ == "__main__":
    main()
