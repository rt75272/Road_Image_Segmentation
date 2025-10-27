import os
import sys
from pathlib import Path
# Ensure src is on path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))
import torch
from torch.utils.data import DataLoader
from seg_app.datasets import RoadsDataset
from seg_app.model import UNet

def main():
    data_root = ROOT / "data"
    csv_path = data_root / "roads_segmentation.csv"
    ds = RoadsDataset(str(data_root), str(csv_path), image_size=(128, 128))
    assert len(ds) > 0, "Dataset should have at least one sample"
    dl = DataLoader(ds, batch_size=2, shuffle=False)
    images = None
    masks = None
    for batch in dl:
        images = batch["image"]
        masks = batch["mask"]
        break
    assert images is not None and masks is not None
    model = UNet(n_channels=3, n_classes=1, base=16)
    logits = model(images)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, masks)
    loss.backward()
    print("Smoke test passed: forward/backward ok. Loss=", loss.item())

if __name__ == "__main__":
    main()
