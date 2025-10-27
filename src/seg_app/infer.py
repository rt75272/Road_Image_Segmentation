from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import List
import torch
from PIL import Image
import torchvision.transforms as T
import numpy as np
from .model import UNet
try:
    import segmentation_models_pytorch as smp  # type: ignore
except Exception:  # optional
    smp = None
try:
    from skimage.morphology import remove_small_objects
except Exception:
    remove_small_objects = None

def load_model(ckpt_path: str, device: str = "cpu") -> torch.nn.Module:
    device_t = torch.device(device)
    data = torch.load(ckpt_path, map_location=device_t)
    arch = data.get("arch", "unet")
    if arch == "unet":
        model = UNet(n_channels=3, n_classes=1, base=32)
    elif arch == "smp_unet_resnet34":
        if smp is None:
            raise RuntimeError("segmentation-models-pytorch not installed; cannot load SMP checkpoint")
        args = data.get("model_args", {})
        model = smp.Unet(**{**{"encoder_name": "resnet34", "encoder_weights": None, "in_channels": 3, "classes": 1}, **args})
    else:
        raise ValueError(f"Unknown arch in checkpoint: {arch}")
    state = data.get("model_state", data)
    model.load_state_dict(state)
    model.to(device_t)
    model.eval()
    return model

def infer_image(
    model: torch.nn.Module,
    image_path: str,
    out_mask_path: str,
    out_overlay_path: str,
    img_size: int = 256,
    tta: bool = True,
    min_area: int | None = None,
):
    device = next(model.parameters()).device
    tfm = T.Compose(
        [
            T.Resize((img_size, img_size), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    with Image.open(image_path) as im:
        im = im.convert("RGB")
        t = tfm(im)
    with torch.no_grad():
        inp = t.unsqueeze(0).to(device)
        logits = model(inp)
        prob = torch.sigmoid(logits)[0, 0]
        if tta:
            # Horizontal flip TTA: predict on flipped image and unflip
            t_flip = torch.flip(inp, dims=[3])
            logits_flip = model(t_flip)
            prob_flip = torch.sigmoid(logits_flip)[0, 0]
            prob_flip = torch.flip(prob_flip, dims=[1])
            prob = (prob + prob_flip) / 2.0
        mask = (prob > 0.5).cpu().float()

    # Remove tiny components
    if min_area is not None and min_area > 0 and remove_small_objects is not None:
        arr = mask.numpy().astype(bool)
        arr = remove_small_objects(arr, min_size=min_area)
        mask = torch.from_numpy(arr.astype(np.float32))

    # Save mask resized back to original size
    mask_img = T.ToPILImage()(mask)
    mask_img = mask_img.resize(im.size, resample=Image.NEAREST)
    Path(os.path.dirname(out_mask_path)).mkdir(parents=True, exist_ok=True)
    mask_img.save(out_mask_path)

    # Overlay and save
    overlay = overlay_on_image(im, mask_img)
    overlay.save(out_overlay_path)

def overlay_on_image(image: Image.Image, mask_image: Image.Image) -> Image.Image:
    # Convert mask to RGBA red overlay
    mask_rgba = Image.new("RGBA", image.size, (255, 0, 0, 0))
    mask_l = mask_image.convert("L")
    # Create alpha from mask
    alpha = mask_l.point(lambda p: 120 if p > 127 else 0)
    mask_rgba.putalpha(alpha)
    out = image.convert("RGBA")
    out.alpha_composite(mask_rgba)
    return out.convert("RGB")

def parse_args():
    p = argparse.ArgumentParser(description="Run inference with a trained road segmentation model")
    p.add_argument("--ckpt", type=str, required=True, help="Path to model checkpoint .pth")
    p.add_argument("--image", type=str, required=True, help="Path to an image or a folder of images")
    p.add_argument("--out-dir", type=str, default="predictions", help="Directory to save outputs")
    p.add_argument("--img-size", type=int, default=256)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-tta", action="store_true", help="Disable horizontal flip test-time augmentation")
    p.add_argument("--min-area", type=int, default=0, help="Remove components smaller than this pixel area (0=off)")
    return p.parse_args()

def main():
    args = parse_args()
    model = load_model(args.ckpt, device=args.device)

    in_path = Path(args.image)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    images: List[Path] = []
    if in_path.is_dir():
        images = [p for p in in_path.glob("*.png")] + [p for p in in_path.glob("*.jpg")] + [p for p in in_path.glob("*.jpeg")]
    else:
        images = [in_path]

    for img_p in images:
        out_mask = out_dir / f"{img_p.stem}_mask.png"
        out_overlay = out_dir / f"{img_p.stem}_overlay.png"
        # If user didn't pass min-area, set a default relative threshold (0.1% of image area)
        min_area = args.min_area if args.min_area > 0 else int(0.001 * args.img_size * args.img_size)
        infer_image(
            model,
            str(img_p),
            str(out_mask),
            str(out_overlay),
            img_size=args.img_size,
            tta=not args.no_tta,
            min_area=min_area,
        )
        print(f"Saved {out_mask} and {out_overlay}")

if __name__ == "__main__":
    main()
