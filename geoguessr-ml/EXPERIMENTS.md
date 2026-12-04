# Experiment log

Detailed notes on every training round, all flags, and results. For setup and the quick start, see the [main README](../README.md).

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

## Improved recipe (accuracy)
`pip install transformers` (in requirements.txt), then:
```
python train.py --image-root data/osv5m/extracted/train --csv data/osv5m/train.csv --max-images 100000 --k 250 \
  --backbone streetclip --cache-features --head-epochs 30 --ft-epochs 0 --lr 1e-3 --batch-size 32 \
  --geo-smoothing-km 150 --sched cosine --strong-aug --tta --select-by score --patience 4 --out runs/v2_streetclip_k250_100k
```
On Windows/PowerShell, after StreetCLIP has downloaded once, set `$env:USE_HUB_KERNELS="NO"; $env:HF_HUB_OFFLINE="1"` first:
transformers 5 otherwise queries the Hub every epoch and can hit its anonymous rate limit (HTTP 429).

Result on the 100k set (same split and regions as `runs/k250_100k`): median error 737 km -> 242 km,
country accuracy 50% -> 76%, within 750 km 50% -> 85%, GeoGuessr score 2520 -> 3820. Fine-tuning StreetCLIP
(`--ft-epochs 3 --ft-lr 1e-5`) gave no further gain (245 vs 242 km) for 60% of the run time, so it is off above.

Compare with `runs/k250_100k` (same images, same split, same regions since `--max-images/--k/--seed` match).
Compare on `median_km`, `geoguessr_score`, `within_*km` and `country_accuracy`; `refined_*` use the
min-expected-distance guess. Every new flag is off by default, so the old commands above still give the old results.

| flag | what it does |
|---|---|
| `--backbone streetclip/clip-l14/clip-b16` | CLIP ViT backbone instead of ResNet-50 (StreetCLIP is CLIP further trained for geolocation; CC-BY-NC) |
| `--cache-features` | embed images once with the frozen backbone, train the head on cached vectors (reused across `--k`) |
| `--geo-smoothing-km T` | haversine label smoothing: soft targets over regions ~ exp(-dist/T) |
| `--sched cosine` | AdamW + warmup + cosine decay |
| `--strong-aug` | wider crops, mild rotation/blur (still no flip) |
| `--tta` | average predictions over 6 views at test time |
| `--select-by score` | keep the checkpoint with the best val GeoGuessr score instead of val loss |

Round 2 result (same val/test as above, chosen by validation score): `--k 2500 --hidden 1024 --geo-smoothing-km 150
--knn 16` plus ~80k extra training photos from shards 2-3 gives median 180 km (was 242), country accuracy 81% (was 76%),
within 200 km 53% (was 39%), GeoGuessr score ~3995 (was 3820). Finer regions were the largest gain, extra data the next;
kNN refinement matters at k=250 (-25 km) but adds little at k=2500.
```
python train.py --image-root data/osv5m/extracted/train --csv data/osv5m/train.csv --max-images 100000 \
  --extra-image-root data/osv5m_extra/extracted/train --extra-csv data/osv5m_extra/train.csv \
  --backbone streetclip --cache-features --ft-epochs 0 --head-epochs 30 --lr 1e-3 --sched cosine --tta \
  --select-by score --patience 6 --k 2500 --hidden 1024 --geo-smoothing-km 150 --knn 16 --out runs/r2_final
```

## Round 3 options (country accuracy)
| flag | what it does |
|---|---|
| `--country-epochs N` (`--country-hidden`) | dedicated country classifier on the cached features, blended with the region model's country marginal (weight chosen on val). Reports `country_accuracy_marg`, `_head`, `_blend` |
| `--backbone streetclip+siglip-so400m` | concatenate frozen features of several backbones (also `dinov2-l`); needs `--cache-features --ft-epochs 0`. Each part is cached separately, so StreetCLIP features are reused |

Round 3 result (same val/test, chosen on val): StreetCLIP+SigLIP fusion, ~241k extra photos (shards 2-7),
`--country-epochs 30 --country-hidden 2048` gives country accuracy 85.6% (blend; was 81.2%), median 166 km (was 180),
within 750 km 89%, GeoGuessr score ~4096. Each lever (country head, SigLIP, 3x extra data) was worth about +2 points.
Cost: ~3 h on an RTX 4070-class GPU (SigLIP embeds ~65 img/s), ~10 GB more images, ~2.8 GB caches, 2.9 GB model.pt.
`app.py` shows the region's country (83.1% for this model); the 85.6% blend uses `country_head.pt`.

`country_accuracy` is still the old definition (country of the argmax region), so it stays comparable with earlier runs.
More shards: `python scripts/download_subset.py --out data/osv5m_extra --train-shards 4 5`; the zips in
`data/osv5m_extra/images/train/` can be deleted after extraction.

## Notes
- K-means is fit on the training split only and run on 3-D unit vectors so longitude wrap-around doesn't break it.
- No horizontal-flip augmentation on purpose (flipping swaps the driving side).
