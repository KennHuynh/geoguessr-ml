import numpy as np
from sklearn.cluster import KMeans

def to_xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1)

def from_xyz(xyz):
    xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    return np.degrees(np.arcsin(xyz[:, 2])), np.degrees(np.arctan2(xyz[:, 1], xyz[:, 0]))

class Regions:
    """K-means regions. Clustering is done on 3-D unit vectors (not raw lat/lon) so that
    the +/-180 degree longitude wrap-around and the poles don't distort distances."""
    def __init__(self, k, seed=0):
        self.km = KMeans(n_clusters=k, n_init=3, random_state=seed)
    def fit(self, lat, lon):  # fit on the TRAINING split only
        self.km.fit(to_xyz(lat, lon))
        self.center_lat, self.center_lon = from_xyz(self.km.cluster_centers_)
        return self
    def predict(self, lat, lon): return self.km.predict(to_xyz(lat, lon))
