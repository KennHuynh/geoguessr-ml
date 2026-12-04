# GeoGuessr-style image geolocation

Given a single street-level photo, the model guesses where on Earth it was taken. It is trained on a
~340k-image subset of [OSV-5M](https://huggingface.co/datasets/osv5m/osv5m). The world is split into
2,500 K-means regions (fit on the training photos only), and the model predicts a probability over those regions.

**Best model** (`geoguessr-ml/runs/r3_final`): frozen StreetCLIP + SigLIP image features, an MLP region
classifier with distance-aware label smoothing, a separate country classifier, and nearest-neighbour snapping to
training photos inside the top regions. On the held-out test split (1-degree map tiles never seen in training):

| model | median error | country accuracy | GeoGuessr score (of 5000) |
|---|---|---|---|
| ResNet-50 fine-tuned, 250 regions (`runs/k250_100k`) | 737 km | 50% | 2520 |
| StreetCLIP + MLP, 250 regions (`runs/v2_streetclip_k250_100k`) | 242 km | 76% | 3820 |
| + 2,500 regions, kNN, more data (`runs/r2_final`) | 180 km | 81% | 3995 |
| + SigLIP fusion, country head, 3x data (`runs/r3_final`) | **166 km** | **85.6%** | **4096** |

Each run folder has `results.json` (all test metrics, arguments, and per-epoch train/val loss) and
`country_confusion.csv`. Model weights (`*.pt`, up to 2.9 GB) are not in the repo; retrain to reproduce them.

## Where the code is

All code is in [`geoguessr-ml/`](geoguessr-ml); run commands from that folder.

| file | what it does |
|---|---|
| `train.py` | **Training and evaluation.** Builds the split and regions, trains, evaluates on the test split, writes `runs/<name>/` |
| `app.py` | **Demo / inference.** Gradio web app: top-5 guesses on a world map, Grad-CAM heatmap, and a game mode (you vs. the model) |
| `geo/data.py` | Matches images to metadata, location-grouped train/val/test split, augmentation |
| `geo/regions.py` | K-means regions on 3-D unit vectors (handles longitude wrap-around) |
| `geo/model.py` | Backbones (ResNet-50, StreetCLIP, CLIP, SigLIP, DINOv2, and combinations) and classifier heads |
| `geo/metrics.py` | Accuracy, F1, confusion matrix, haversine distance, GeoGuessr score |
| `scripts/download_subset.py` | Downloads and unzips OSV-5M shards from Hugging Face |
| `scripts/make_fake_data.py` | Tiny synthetic dataset to check the pipeline runs without downloading anything |
| `EXPERIMENTS.md` | Full experiment log: every round, every flag, and what each change was worth |

## Requirements

Python 3 and an NVIDIA GPU are recommended (developed on an RTX 4070-class card with 16 GB). The ResNet-50
runs and the smoke test also work on CPU.

```
pip install torch torchvision          # pick the CUDA build for your GPU at https://pytorch.org
pip install -r geoguessr-ml/requirements.txt
```

Packages: torch, torchvision, numpy, pandas, pillow, scikit-learn, huggingface_hub, transformers, gradio,
plotly, matplotlib.

## How to run

From the `geoguessr-ml/` folder.

**0. Smoke test (no download, a minute on CPU)**
```
python scripts/make_fake_data.py
python train.py --image-root data/fake/img --csv data/fake/fake.csv --max-images 600 --k 5 \
  --head-epochs 2 --ft-epochs 1 --no-pretrained --workers 0 --out runs/smoke
```

**1. Download data** (each training shard is ~50k photos)
```
python scripts/download_subset.py --train-shards 0 1
python scripts/download_subset.py --out data/osv5m_extra --train-shards 2 3 4 5 6 7
```

**2. Train and evaluate.** `train.py` trains, then evaluates on the held-out test split and writes the metrics
to `runs/<name>/results.json`. Simple baseline (ResNet-50, feature extraction then fine-tuning):
```
python train.py --image-root data/osv5m/extracted/train --csv data/osv5m/train.csv \
  --max-images 100000 --k 250 --out runs/k250_100k
```
Best model (about 3 hours on a 16 GB GPU, most of it embedding images once):
```
python train.py --image-root data/osv5m/extracted/train --csv data/osv5m/train.csv --max-images 100000 \
  --extra-image-root data/osv5m_extra/extracted/train --extra-csv data/osv5m_extra/train.csv \
  --backbone streetclip+siglip-so400m --cache-features --ft-epochs 0 --head-epochs 30 --lr 1e-3 \
  --sched cosine --tta --select-by score --patience 6 --k 2500 --hidden 1024 --geo-smoothing-km 150 \
  --knn 16 --country-epochs 30 --country-hidden 2048 --out runs/r3_final
```
Keep `--max-images 100000 --seed 0` the same so every run uses the same split and regions and results are comparable.

**3. Demo.** Needs a trained run folder (with `model.pt`) and the downloaded images, for the game mode:
```
python app.py --run runs/r3_final
```
Then open http://127.0.0.1:7860. Add `--share` for a public link.

**Hugging Face environment variables.** With transformers 5, the CLIP/SigLIP backbones can hit Hugging Face's
anonymous rate limit (HTTP 429) during long runs. After the model weights have downloaded once, set these before
training or running the demo:
```
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1                  # Linux/macOS
$env:USE_HUB_KERNELS="NO"; $env:HF_HUB_OFFLINE="1"          # Windows PowerShell
```

## Notes

- Train/val/test are split by 1-degree map tile, so photos of the same place never land in both train and test.
- No horizontal-flip augmentation: flipping swaps the side of the road people drive on, which is a strong clue.
- StreetCLIP weights are CC-BY-NC; OSV-5M has its own license on Hugging Face.
- I used Claude Code as a coding assistant on this project. It helped with switching the backbone to StreetCLIP, the accuracy experiments, and writing this README. I directed the work, ran training on my own GPU, and reviewed the results.
