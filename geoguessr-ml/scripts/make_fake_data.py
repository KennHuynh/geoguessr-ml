"""Tiny synthetic dataset to smoke-test the pipeline without downloading OSV-5M."""
import numpy as np, pandas as pd
from pathlib import Path
from PIL import Image
rng = np.random.default_rng(0); out = Path("data/fake"); (out / "img").mkdir(parents=True, exist_ok=True)
cities = [(48.8, 2.3, "FR"), (35.7, 139.7, "JP"), (-33.9, 151.2, "AU"), (40.7, -74.0, "US"), (-23.5, -46.6, "BR")]
rows = []
for i in range(600):
    la, lo, c = cities[i % 5]; la += rng.normal(0, 1.5); lo += rng.normal(0, 1.5)
    col = (np.array([60 + 40 * (i % 5)] * 3) + rng.normal(0, 20, 3)).clip(0, 255)
    Image.fromarray(np.full((64, 64, 3), col, dtype=np.uint8)).save(out / "img" / f"{i}.jpg")
    rows.append(dict(id=str(i), latitude=la, longitude=lo, country=c))
pd.DataFrame(rows).to_csv(out / "fake.csv", index=False)
