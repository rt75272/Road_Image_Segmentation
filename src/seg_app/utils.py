from __future__ import annotations
import os
from typing import Tuple
import torch
from torchvision.utils import make_grid
import matplotlib.pyplot as plt

def save_visualization(
    images: torch.Tensor,
    masks: torch.Tensor,
    preds: torch.Tensor,
    out_path: str,
    max_items: int = 6,
) -> None:
    """
    Save a grid visualization of images, ground-truth masks, and predictions.
    images: (N,3,H,W) normalized
    masks: (N,1,H,W)
    preds: (N,1,H,W) logits
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with torch.no_grad():
        imgs = images[:max_items].cpu().clone()
        # Unnormalize for visualization
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        imgs = imgs * std + mean
        masks_bin = (masks[:max_items].cpu() > 0.5).float()
        preds_bin = (torch.sigmoid(preds[:max_items].cpu()) > 0.5).float()

        # Create color overlays
        overlays = []
        for i in range(imgs.size(0)):
            img = imgs[i]
            gt = masks_bin[i]
            pr = preds_bin[i]
            overlay = overlay_mask(img, gt, color=(0, 1, 0), alpha=0.4)
            overlay = overlay_mask(overlay, pr, color=(1, 0, 0), alpha=0.4)
            overlays.append(overlay)
        overlays = torch.stack(overlays)

        grid = make_grid(overlays, nrow=min(max_items, 3))
        nd = grid.permute(1, 2, 0).numpy()
        plt.figure(figsize=(10, 6))
        plt.axis("off")
        plt.imshow(nd)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()

def overlay_mask(
    image: torch.Tensor, mask: torch.Tensor, color: Tuple[float, float, float], alpha: float = 0.4
) -> torch.Tensor:
    """
    image: (3,H,W) in [0,1]
    mask: (1,H,W) binary
    color: RGB tuple in [0,1]
    returns (3,H,W)
    """
    img = image.clone()
    if img.max() > 1.0:
        img = img / 255.0
    mask3 = mask.repeat(3, 1, 1)
    color_t = torch.tensor(color).view(3, 1, 1).type_as(img)
    img = img * (1 - mask3) + (alpha * color_t + (1 - alpha) * img) * mask3
    return img
