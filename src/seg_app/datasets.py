from __future__ import annotations
import os
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Dict, Any
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random

@dataclass
class SegmentationSample:
    image: torch.Tensor  # (3, H, W)
    mask: torch.Tensor   # (1, H, W) with {0,1}
    path: str

class RoadsDataset(Dataset):
    """Dataset for road segmentation with paired image/mask files.

    CSV format expected: columns [image_id, image_name] where image_name is a path
    relative to the data root (e.g., images/0.png). The mask is inferred from
    data_root/masks/<basename> with same extension.
    """
    def __init__(
        self,
        data_root: str,
        csv_file: str,
        image_size: Tuple[int, int] = (256, 256),
        augment: bool = False,
        transform: Optional[Callable] = None,
    ) -> None:
        super().__init__()
        self.data_root = data_root
        self.df = pd.read_csv(csv_file)
        if "image_name" not in self.df.columns:
            raise ValueError(
                f"CSV {csv_file} must contain an 'image_name' column; got columns: {list(self.df.columns)}"
            )
        self.image_size = image_size
        self.augment = augment
        self.extra_transform = transform

        # Basic transforms: resize, to tensor, normalize
        self.img_transform = T.Compose(
            [
                T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR),
                T.ToTensor(),
                # Normalize to ImageNet stats (okay for generalization)
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.mask_transform = T.Compose(
            [
                T.Resize(image_size, interpolation=T.InterpolationMode.NEAREST),
                T.PILToTensor(),  # Produces (C, H, W) with values in [0,255]
            ]
        )

    def __len__(self) -> int:
        return len(self.df)

    def _infer_mask_path(self, image_rel_path: str) -> str:
        base = os.path.basename(image_rel_path)
        return os.path.join(self.data_root, "masks", base)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.df.iloc[idx]
        image_rel = row["image_name"]
        img_path = os.path.join(self.data_root, image_rel)
        mask_path = self._infer_mask_path(image_rel)

        with Image.open(img_path) as im, Image.open(mask_path) as mm:
            im = im.convert("RGB")
            mm = mm.convert("L")

            # Joint augmentations on PIL images
            if self.augment:
                # horizontal flip
                if random.random() < 0.5:
                    im = TF.hflip(im)
                    mm = TF.hflip(mm)
                # vertical flip
                if random.random() < 0.2:
                    im = TF.vflip(im)
                    mm = TF.vflip(mm)
                # 0/90/180/270 rotation
                k = random.randint(0, 3)
                if k:
                    angle = 90 * k
                    im = TF.rotate(im, angle, interpolation=T.InterpolationMode.BILINEAR)
                    mm = TF.rotate(mm, angle, interpolation=T.InterpolationMode.NEAREST)
                # mild random affine (small translate/scale)
                if random.random() < 0.3:
                    translate = (random.uniform(-0.03, 0.03), random.uniform(-0.03, 0.03))
                    scale = random.uniform(0.95, 1.05)
                    shear = (0.0, 0.0)
                    im = TF.affine(im, angle=0.0, translate=(int(translate[0]*im.size[0]), int(translate[1]*im.size[1])),
                                   scale=scale, shear=shear, interpolation=T.InterpolationMode.BILINEAR)
                    mm = TF.affine(mm, angle=0.0, translate=(int(translate[0]*mm.size[0]), int(translate[1]*mm.size[1])),
                                   scale=scale, shear=shear, interpolation=T.InterpolationMode.NEAREST)
                # light color jitter only to image
                if random.random() < 0.3:
                    jitter = T.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.05, hue=0.02)
                    im = jitter(im)

            image = self.img_transform(im)
            mask = self.mask_transform(mm).float() / 255.0
            mask = (mask > 0.5).float()
            if mask.shape[0] != 1:
                mask = mask[:1]

        if self.extra_transform is not None:
            image, mask = self.extra_transform(image, mask)

        return {"image": image, "mask": mask, "path": img_path}
