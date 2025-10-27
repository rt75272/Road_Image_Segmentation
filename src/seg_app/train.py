from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from .datasets import RoadsDataset
from .model import UNet
from .metrics import dice_coeff, iou_score
from .utils import save_visualization
try:
    import segmentation_models_pytorch as smp  # type: ignore
except Exception:  # pragma: no cover - optional dep
    smp = None

def bce_dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(logits, targets)
    probs = torch.sigmoid(logits)
    num = 2 * (probs * targets).sum(dim=(1, 2, 3)) + smooth
    den = (probs + targets).sum(dim=(1, 2, 3)) + smooth
    dice = 1 - (num / den)
    return bce * 0.5 + dice.mean() * 0.5

def focal_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.25, gamma: float = 2.0) -> torch.Tensor:
    # Binary focal loss with logits
    probs = torch.sigmoid(logits)
    ce = nn.functional.binary_cross_entropy(probs, targets, reduction="none")
    pt = torch.where(targets == 1, probs, 1 - probs)
    loss = alpha * (1 - pt) ** gamma * ce
    return loss.mean()

def tversky_loss(logits: torch.Tensor, targets: torch.Tensor, alpha: float = 0.7, beta: float = 0.3, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    tp = (probs * targets).sum(dim=(1, 2, 3))
    fp = (probs * (1 - targets)).sum(dim=(1, 2, 3))
    fn = ((1 - probs) * targets).sum(dim=(1, 2, 3))
    tversky = (tp + eps) / (tp + alpha * fp + beta * fn + eps)
    return 1 - tversky.mean()

def train_one_epoch(model, loader, optimizer, device, scaler=None, use_amp: bool = False, loss_name: str = "bce_dice"):
    model.train()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    n = 0
    pbar = tqdm(loader, desc="train", leave=False)
    for batch in pbar:
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        optimizer.zero_grad(set_to_none=True)
        if use_amp and scaler is not None:
            with torch.amp.autocast(device_type="cuda"):
                logits = model(images)
                if loss_name == "bce_dice":
                    loss = bce_dice_loss(logits, masks)
                elif loss_name == "focal":
                    loss = focal_loss(logits, masks)
                elif loss_name == "tversky":
                    loss = tversky_loss(logits, masks)
                else:
                    raise ValueError(f"Unknown loss: {loss_name}")
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            if loss_name == "bce_dice":
                loss = bce_dice_loss(logits, masks)
            elif loss_name == "focal":
                loss = focal_loss(logits, masks)
            elif loss_name == "tversky":
                loss = tversky_loss(logits, masks)
            else:
                raise ValueError(f"Unknown loss: {loss_name}")
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            iou = iou_score(logits, masks)
            dice = dice_coeff(logits, masks)
        total_loss += loss.item() * images.size(0)
        total_iou += iou.item() * images.size(0)
        total_dice += dice.item() * images.size(0)
        n += images.size(0)
        pbar.set_postfix({"loss": f"{loss.item():.3f}", "iou": f"{iou.item():.3f}"})
    return total_loss / n, total_iou / n, total_dice / n

def validate(model, loader, device):
    model.eval()
    total_loss = 0.0
    total_iou = 0.0
    total_dice = 0.0
    n = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = model(images)
            loss = bce_dice_loss(logits, masks)
            iou = iou_score(logits, masks)
            dice = dice_coeff(logits, masks)
            total_loss += loss.item() * images.size(0)
            total_iou += iou.item() * images.size(0)
            total_dice += dice.item() * images.size(0)
            n += images.size(0)
    return total_loss / n, total_iou / n, total_dice / n

def parse_args():
    p = argparse.ArgumentParser(description="Train a road segmentation model (U-Net)")
    p.add_argument("--data-root", type=str, default="data", help="Path to data directory containing images/ and masks/")
    p.add_argument("--csv-path", type=str, default="data/roads_segmentation.csv", help="CSV listing images")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-dir", type=str, default="runs")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--augment", action="store_true", help="Enable data augmentations")
    p.add_argument(
        "--model",
        type=str,
        default="smp_unet_resnet34",
        choices=["unet", "smp_unet_resnet34", "smp_deeplabv3_resnet50", "smp_fpn_resnet34"],
        help="Model architecture",
    )
    p.add_argument("--patience", type=int, default=10, help="Early stopping patience on val IoU")
    p.add_argument("--use-amp", action="store_true", help="Use mixed precision (CUDA only)")
    p.add_argument("--loss", type=str, default="bce_dice", choices=["bce_dice", "focal", "tversky"], help="Loss function")
    p.add_argument("--topk", type=int, default=3, help="Keep top-K best IoU checkpoints")
    return p.parse_args()

def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    ds = RoadsDataset(
        data_root=args.data_root,
        csv_file=args.csv_path,
        image_size=(args.img_size, args.img_size),
        augment=args.augment,
    )

    val_len = max(1, int(len(ds) * args.val_split))
    train_len = len(ds) - val_len
    train_ds, val_ds = random_split(ds, [train_len, val_len])

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)

    device = torch.device(args.device)
    # Build model
    if args.model == "unet":
        model = UNet(n_channels=3, n_classes=1, base=32)
        arch = "unet"
        model_args = {"n_channels": 3, "n_classes": 1, "base": 32}
    elif args.model == "smp_unet_resnet34":
        if smp is None:
            raise RuntimeError("segmentation-models-pytorch is not installed; cannot use smp_unet_resnet34")
        model = smp.Unet(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=1)
        arch = "smp_unet_resnet34"
        model_args = {"encoder_name": "resnet34", "encoder_weights": "imagenet", "in_channels": 3, "classes": 1}
    elif args.model == "smp_deeplabv3_resnet50":
        if smp is None:
            raise RuntimeError("segmentation-models-pytorch is not installed; cannot use smp_deeplabv3_resnet50")
        model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights="imagenet", in_channels=3, classes=1)
        arch = "smp_deeplabv3_resnet50"
        model_args = {"encoder_name": "resnet50", "encoder_weights": "imagenet", "in_channels": 3, "classes": 1}
    elif args.model == "smp_fpn_resnet34":
        if smp is None:
            raise RuntimeError("segmentation-models-pytorch is not installed; cannot use smp_fpn_resnet34")
        model = smp.FPN(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=1)
        arch = "smp_fpn_resnet34"
        model_args = {"encoder_name": "resnet34", "encoder_weights": "imagenet", "in_channels": 3, "classes": 1}
    else:
        raise ValueError(f"Unknown model: {args.model}")
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    use_amp = args.use_amp and device.type == "cuda"
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp) if use_amp else None

    best_iou = 0.0
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    patience_counter = 0
    # metrics CSV
    metrics_path = out_dir / "metrics.csv"
    if not metrics_path.exists():
        with open(metrics_path, "w") as f:
            f.write("epoch,train_loss,val_loss,val_iou,val_dice,lr\n")
    # top-K management
    topk = args.topk
    saved_ckpts: list[tuple[float, Path]] = []  # list of (iou, path)

    for epoch in range(1, args.epochs + 1):
        tl, ti, td = train_one_epoch(model, train_loader, optimizer, device, scaler=scaler, use_amp=use_amp, loss_name=args.loss)
        vl, vi, vd = validate(model, val_loader, device)
        print(f"Epoch {epoch:02d}: train_loss={tl:.4f} val_loss={vl:.4f} val_iou={vi:.4f} val_dice={vd:.4f}")
        scheduler.step(vl)
        # log row
        lr = optimizer.param_groups[0]["lr"]
        with open(metrics_path, "a") as f:
            f.write(f"{epoch},{tl:.6f},{vl:.6f},{vi:.6f},{vd:.6f},{lr:.8f}\n")

        # Save a visualization from a small batch of val
        for batch in val_loader:
            images = batch["image"].to(device)
            masks = batch["mask"].to(device)
            logits = model(images)
            save_visualization(images, masks, logits, out_path=str(out_dir / f"epoch_{epoch:02d}_viz.png"))
            break

        if vi > best_iou:
            best_iou = vi
            # Save named checkpoint
            ckpt_named = out_dir / f"best_model_epoch{epoch:02d}_iou{vi:.4f}.pth"
            payload = {
                "model_state": model.state_dict(),
                "epoch": epoch,
                "iou": float(vi),
                "arch": arch,
                "model_args": model_args,
            }
            torch.save(payload, ckpt_named)
            # Update best_model.pth symlink/copy
            ckpt_path = out_dir / "best_model.pth"
            try:
                if ckpt_path.exists() or ckpt_path.is_symlink():
                    ckpt_path.unlink()
                ckpt_path.symlink_to(ckpt_named.name)
            except Exception:
                # Fallback to copy semantics
                torch.save(payload, ckpt_path)
            print(f"Saved best model to {ckpt_named} (IoU={best_iou:.4f})")
            # Manage top-K
            saved_ckpts.append((float(vi), ckpt_named))
            saved_ckpts.sort(key=lambda x: x[0], reverse=True)
            if len(saved_ckpts) > topk:
                for _, path in saved_ckpts[topk:]:
                    if path.exists():
                        try:
                            path.unlink()
                        except Exception:
                            pass
                saved_ckpts = saved_ckpts[:topk]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"Early stopping at epoch {epoch} (no IoU improvement in {args.patience} epochs)")
                break

if __name__ == "__main__":
    main()
