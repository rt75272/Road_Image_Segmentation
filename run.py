#!/usr/bin/env python3
import os
import sys
import glob
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
PY = sys.executable

def find_default_ckpt(runs_dir: Path) -> Path | None:
    # Prefer runs/best_model.pth, else newest **/best_model.pth under runs
    direct = runs_dir / "best_model.pth"
    if direct.exists():
        return direct
    candidates = list(runs_dir.rglob("best_model.pth"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]

def train():
    # Defaults (overridable via env)
    data_root = os.environ.get("DATA_ROOT", str(ROOT / "data"))
    csv_path = os.environ.get("CSV_PATH", str(ROOT / "data/roads_segmentation.csv"))
    out_dir = os.environ.get("OUT_DIR", str(ROOT / "runs"))
    epochs = os.environ.get("EPOCHS", "20")
    batch = os.environ.get("BATCH_SIZE", "4")
    img_size = os.environ.get("IMG_SIZE", "256")
    model = os.environ.get("MODEL", "smp_unet_resnet34")
    loss = os.environ.get("LOSS", "bce_dice")
    topk = os.environ.get("TOPK", "3")

    # Use AMP iff CUDA is available
    use_amp_flag = []
    try:
        import torch
        if torch.cuda.is_available():
            use_amp_flag = ["--use-amp"]
    except Exception:
        pass

    # Ensure seg_app is importable when running as a module
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}:" + env.get("PYTHONPATH", "")

    cmd = [
        PY,
        "-m",
        "seg_app.train",
        "--data-root", data_root,
        "--csv-path", csv_path,
        "--out-dir", out_dir,
        "--epochs", epochs,
        "--batch-size", batch,
        "--img-size", img_size,
        "--model", model,
        "--augment",
        "--loss", loss,
        "--topk", topk,
        *use_amp_flag,
    ]
    print("Running:", " ".join(cmd))
    sys.exit(subprocess.call(cmd, env=env))

def infer():
    image = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / "data/images/0.png")
    runs_dir = Path(os.environ.get("RUNS_DIR", str(ROOT / "runs")))
    ckpt = os.environ.get("CKPT")
    if not ckpt:
        ckpt_path = find_default_ckpt(runs_dir)
        if ckpt_path is None:
            print("No checkpoint found under", runs_dir)
            sys.exit(1)
        ckpt = str(ckpt_path)
    out_dir = os.environ.get("PRED_DIR", str(ROOT / "predictions"))
    img_size = os.environ.get("IMG_SIZE", "256")
    min_area = os.environ.get("MIN_AREA")

    # Ensure seg_app is importable when running as a module
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}:" + env.get("PYTHONPATH", "")

    cmd = [
        PY,
        "-m",
        "seg_app.infer",
        "--ckpt", ckpt,
        "--image", image,
        "--out-dir", out_dir,
        "--img-size", img_size,
    ]
    if min_area:
        cmd += ["--min-area", str(min_area)]
    print("Running:", " ".join(cmd))
    sys.exit(subprocess.call(cmd, env=env))

def main():
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        print("Usage: python run.py [train|infer] [optional image for infer]\n"
              "Environment overrides: DATA_ROOT, CSV_PATH, OUT_DIR, EPOCHS, BATCH_SIZE, IMG_SIZE, MODEL, CKPT, RUNS_DIR, PRED_DIR")
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "train":
        train()
    elif cmd == "infer":
        infer()
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(1)

if __name__ == "__main__":
    main()
