# GeoGuessr-style geolocation (CS4210 project)

Pipeline: OSV-5M subset -> split by location -> K-means regions (classes) -> ResNet-50
(feature extraction, then fine-tuning) -> accuracy/F1/confusion matrix + distance metrics.

## Setup (Windows/Linux, RTX 4070 Ti SUPER)
1. Install PyTorch with CUDA from https://pytorch.org (pick your CUDA version), then `pip install -r requirements.txt`
2. `python scripts/download_subset.py --train-shards 0`   (check how many images a shard has; add shard 1 if you want more)
3. Baseline (softmax regression on frozen features):
   `python train.py --image-root data/osv5m/extracted/train --csv data/osv5m/train.csv --head linear --ft-epochs 0 --out runs/baseline`
4. Main model (feature extraction -> fine-tuning):
   `python train.py --image-root data/osv5m/extracted/train --csv data/osv5m/train.csv --out runs/finetune`
5. Experiments to compare: `--k 100/250/500/1000`, `--ft-epochs 0` vs `6`. Each run writes `results.json`
   (test metrics + per-epoch train/val loss for your learning curves) and `country_confusion.csv`.

Start with `--max-images 20000`, then scale to 50-100k. Pipeline smoke test without data: `python scripts/make_fake_data.py`.

## Notes
- K-means is fit on the training split only and run on 3-D unit vectors so longitude wrap-around doesn't break it.
- No horizontal-flip augmentation on purpose (flipping swaps the driving side).
- Not done yet: Grad-CAM, Gradio app + game mode, feature caching, augmentation on/off flag.
