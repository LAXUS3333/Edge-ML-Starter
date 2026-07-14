"""Train loop. Run: python -m src.train --config configs/default.yaml"""
import argparse
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from src.config import load_config, save_config
from src.data import build_loader
from src.models import build_model, load_checkpoint


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Determinism costs some speed. For a thesis, pay it.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def kd_loss(student_logits, teacher_logits, targets, T, alpha, ce):
    """Hinton KD. The T*T factor keeps gradient magnitude comparable across T."""
    soft = F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction="batchmean",
    ) * (T * T)
    hard = ce(student_logits, targets)
    return alpha * soft + (1 - alpha) * hard


@torch.no_grad()
def evaluate(model, loader, device, ce):
    model.eval()
    loss_sum, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += ce(out, y).item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        n += y.size(0)
    return loss_sum / n, correct / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg.run.seed)
    device = torch.device(cfg.run.device if torch.cuda.is_available() else "cpu")
    if device.type == "cpu" and cfg.run.device == "cuda":
        print("[warn] cuda requested but not available, falling back to cpu")

    train_loader, classes = build_loader(cfg, "train")
    val_loader, _ = build_loader(cfg, "val")
    print(f"classes: {classes}")

    model = build_model(
        cfg.model.arch, cfg.model.num_classes, cfg.model.pretrained, cfg.model.eca
    ).to(device)

    teacher = None
    if cfg.distill.enabled:
        teacher, _ = load_checkpoint(cfg.distill.teacher_ckpt, map_location=device)
        teacher = teacher.to(device).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print(f"distilling from {cfg.distill.teacher_ckpt} (T={cfg.distill.temperature}, alpha={cfg.distill.alpha})")

    ce = nn.CrossEntropyLoss(label_smoothing=cfg.train.label_smoothing)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.train.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.train.amp and device.type == "cuda")

    best_acc, patience, history = 0.0, 0, []
    save_config(cfg, cfg.run.dir / "config.yaml")

    for epoch in range(1, cfg.train.epochs + 1):
        model.train()
        t0 = time.time()
        running = 0.0
        for x, y in tqdm(train_loader, desc=f"epoch {epoch}/{cfg.train.epochs}", leave=False):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=scaler.is_enabled()):
                out = model(x)
                if teacher is not None:
                    with torch.no_grad():
                        t_out = teacher(x)
                    loss = kd_loss(out, t_out, y, cfg.distill.temperature, cfg.distill.alpha, ce)
                else:
                    loss = ce(out, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running += loss.item() * y.size(0)
        sched.step()

        val_loss, val_acc = evaluate(model, val_loader, device, ce)
        train_loss = running / len(train_loader.dataset)
        print(f"epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | acc {val_acc:.4f} | {time.time()-t0:.0f}s")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_acc": val_acc})

        if val_acc > best_acc:
            best_acc, patience = val_acc, 0
            torch.save({
                "state_dict": model.state_dict(),
                "arch": cfg.model.arch,
                "num_classes": cfg.model.num_classes,
                "eca": cfg.model.eca,
                "classes": classes,
                "val_acc": val_acc,
                "epoch": epoch,
                "image_size": cfg.data.image_size,
                "mean": cfg.data.mean,
                "std": cfg.data.std,
            }, cfg.run.dir / "best.pt")
        else:
            patience += 1
            if patience >= cfg.train.early_stop_patience:
                print(f"no val improvement for {patience} epochs, stopping")
                break

    with open(cfg.run.dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    print(f"best val acc {best_acc:.4f} -> {cfg.run.dir / 'best.pt'}")


if __name__ == "__main__":
    main()
