from pathlib import Path
import numpy as np, pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms as T
from sklearn.model_selection import GroupShuffleSplit

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]  # ImageNet statistics (feature scaling)

def build_index(image_root, csv_path, max_images=None, seed=0):
    """Match extracted images to their metadata rows (id, latitude, longitude, country)."""
    files = {p.stem: str(p) for p in Path(image_root).rglob("*")
             if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    df = pd.read_csv(csv_path, usecols=["id", "latitude", "longitude", "country"], dtype={"id": str})
    df = df[df["id"].isin(files)].copy()
    df["path"] = df["id"].map(files)
    if max_images and len(df) > max_images:
        df = df.sample(max_images, random_state=seed)
    return df.reset_index(drop=True)

def split_by_location(df, val=0.1, test=0.1, seed=0):
    """Train/val/test split by 1-degree map tile, so nearby photos never leak across splits."""
    groups = (np.floor(df.latitude).astype(int).astype(str) + "_" +
              np.floor(df.longitude).astype(int).astype(str)).values
    gss = GroupShuffleSplit(1, test_size=test, random_state=seed)
    trval, te = next(gss.split(df, groups=groups))
    gss2 = GroupShuffleSplit(1, test_size=val / (1 - test), random_state=seed)
    tr, va = next(gss2.split(df.iloc[trval], groups=groups[trval]))
    return df.iloc[trval[tr]].reset_index(drop=True), df.iloc[trval[va]].reset_index(drop=True), df.iloc[te].reset_index(drop=True)

def make_transform(train, size=224):
    # NOTE: no horizontal flip -- flipping a photo swaps the driving side, which is a real label cue.
    if train:
        return T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.ColorJitter(0.2, 0.2, 0.2),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(MEAN, STD)])

class GeoDataset(Dataset):
    def __init__(self, df, labels, train):
        self.paths, self.labels, self.tf = df.path.tolist(), np.asarray(labels), make_transform(train)
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), int(self.labels[i])
