# Road Image Segmentation (U-Net, PyTorch)

This project trains a simple U-Net model to segment roads from images using the dataset in the `data/` folder.

- Images: `data/images/*.png`
- Masks: `data/masks/*.png` (same basename as image)
- CSV: `data/roads_segmentation.csv` with an `image_name` column (e.g., `images/0.png`).

## Quick start

### 1) Set up environment

Install dependencies from `requirements.txt` (CPU-only is fine):

```bash
# (Optional) Use the bundled venv in ./road
source road/bin/activate  # if you want to use the provided venv

pip install -r requirements.txt
```

### 2) Smoke test (fast)

```bash
python -m tests.smoke_test
```

This builds the dataset and model, runs a tiny forward/backward pass, and prints a loss.

### 3) Train (minimal)

```bash
python run.py train
```

Defaults:
- data: `data/` (images/masks and CSV)
- epochs: 20, batch: 4, img-size: 256
- model: pretrained U-Net (ResNet-34 encoder)
- augmentations: on; AMP on when CUDA is available

You can override via environment variables, e.g.:

```bash
EPOCHS=5 BATCH_SIZE=2 IMG_SIZE=128 OUT_DIR=runs_small python run.py train
```

Artifacts:
- Best checkpoint: `runs/best_model.pth`
- Sample visualizations: `runs/epoch_XX_viz.png`

### 4) Inference (minimal)

```bash
python run.py infer  # uses latest best_model under runs/
```

Or specify an image:

```bash
python run.py infer data/images/0.png
```

Environment overrides:

```bash
CKPT=runs/best_model.pth PRED_DIR=predictions IMG_SIZE=256 python run.py infer data/images/0.png
```

This will write `predictions/0_mask.png` and `predictions/0_overlay.png`.

## Notes

- The model and transforms assume binary segmentation (road vs background). Masks are binarized at value > 0.
- You can adjust model capacity with `--img-size` and the `base` channels in `UNet` (see `src/seg_app/model.py`). Try `--augment` for better generalization.
- If your GPU is available, the scripts will default to using it; otherwise they run on CPU.

Optional: if you prefer module execution, set PYTHONPATH so that `src/` is discoverable, then run modules directly:

```bash
export PYTHONPATH=$PWD/src:$PYTHONPATH
python -m seg_app.train --data-root data --csv-path data/roads_segmentation.csv --augment --use-amp
python -m seg_app.infer --ckpt runs/best_model.pth --image data/images/0.png
```

### Advanced

- Prefer running modules directly to avoid path issues:

```bash
export PYTHONPATH=$PWD/src:$PYTHONPATH
python -m seg_app.train --data-root data --csv-path data/roads_segmentation.csv --augment --use-amp
python -m seg_app.infer --ckpt runs/best_model.pth --image data/images/0.png
```

- The checkpoint stores the architecture; inference auto-reconstructs the correct model.

### Cleanup artifacts

Training and inference produce outputs that are already ignored by Git via `.gitignore`:

- `runs/` and any `runs_*` experiment folders (checkpoints, visualizations)
- `predictions/` and `predictions_*` (generated masks/overlays)

You can safely delete these folders at any time to reclaim space; models can be re-trained and predictions re-generated as needed.
