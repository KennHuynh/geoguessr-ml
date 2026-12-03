"""Download a SUBSET of OSV-5M (a few image shards + metadata) and unzip it.

Each train shard (images/train/NN.zip) holds roughly 50k images (5.1M / 98 shards,
estimated -- check after downloading). 1-2 shards is plenty for this project.
Usage: python scripts/download_subset.py --train-shards 0 1 --test-shards 0
"""
import argparse, zipfile
from pathlib import Path
from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="data/osv5m")
ap.add_argument("--train-shards", type=int, nargs="+", default=[0])
ap.add_argument("--test-shards", type=int, nargs="*", default=[])
a = ap.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

def get(name):
    return hf_hub_download("osv5m/osv5m", name, repo_type="dataset", local_dir=out)

get("train.csv")
if a.test_shards:
    get("test.csv")
for split, shards in (("train", a.train_shards), ("test", a.test_shards)):
    for i in shards:
        z = get(f"images/{split}/{i:02d}.zip")
        print("extracting", z)
        with zipfile.ZipFile(z) as f:
            f.extractall(out / "extracted" / split / f"{i:02d}")
print("done ->", out)
