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

def make_transform(train, size=224, mean=MEAN, std=STD, strong=False):
    # NOTE: no horizontal flip -- flipping a photo swaps the driving side, which is a real label cue.
    if train:
        if strong:  # wider crops/aspect + mild blur/rotation; still no flip and no grayscale (colour = soil/vegetation cue)
            return T.Compose([T.RandomResizedCrop(size, scale=(0.5, 1.0), ratio=(0.75, 1.6)),
                              T.ColorJitter(0.3, 0.3, 0.3, 0.03), T.RandomRotation(5),
                              T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.2),
                              T.ToTensor(), T.Normalize(mean, std)])
        return T.Compose([T.RandomResizedCrop(size, scale=(0.7, 1.0)), T.ColorJitter(0.2, 0.2, 0.2),
                          T.ToTensor(), T.Normalize(mean, std)])
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])

class TTATransform:
    """Test-time augmentation: the full (squashed) image + 5 crops (corners + centre) at ~85% scale.
    Returns a (6, 3, size, size) tensor; predictions are averaged over the views. No flips (driving side).
    A class (not a lambda) so DataLoader workers can pickle it on Windows / spawn-based multiprocessing."""
    def __init__(self, size=224, mean=MEAN, std=STD):
        self.norm = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
        self.full, self.big = T.Resize((size, size)), T.Resize((int(size / 0.85), int(size / 0.85)))
        self.five = T.FiveCrop(size)
    def __call__(self, im):
        return torch.stack([self.norm(self.full(im))] + [self.norm(c) for c in self.five(self.big(im))])

def make_tta_transform(size=224, mean=MEAN, std=STD):
    return TTATransform(size, mean, std)

class GeoDataset(Dataset):
    """Yields (image, region label, true lat, true lon). `tf` overrides the default transform."""
    def __init__(self, df, labels, train, tf=None):
        self.paths, self.labels = df.path.tolist(), np.asarray(labels)
        self.lat = df.latitude.values.astype(np.float32); self.lon = df.longitude.values.astype(np.float32)
        self.tf = tf or make_transform(train)
    def __len__(self): return len(self.paths)
    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), int(self.labels[i]), self.lat[i], self.lon[i]
