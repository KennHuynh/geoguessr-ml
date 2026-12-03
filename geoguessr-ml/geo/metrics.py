import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def haversine_km(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))

def center_distances(center_lat, center_lon):
    """(k, k) great-circle distance matrix between region centres, in km."""
    return haversine_km(center_lat[:, None], center_lon[:, None], center_lat[None, :], center_lon[None, :])

def min_expected_distance_guess(probs, center_dist, topn=10):
    """Geo-aware guess: among the top-n regions, pick the one that minimises the EXPECTED distance to the
    truth under the predicted distribution. When the model is torn between e.g. Spain and Portugal it lands
    in between instead of gambling on one; this is exactly what GeoGuessr's distance-based score rewards."""
    top = np.argsort(-probs, 1)[:, :topn]                      # (n, topn) candidate regions
    cost = np.einsum("nk,nkc->nc", probs, center_dist[:, top].transpose(1, 0, 2))  # E[d(truth, cand)]
    return top[np.arange(len(top)), cost.argmin(1)]

def geoguessr_score(d_km): return 5000 * np.exp(-np.asarray(d_km) / 1492.7)

def report(y_true, y_pred, true_lat, true_lon, regions, region_country=None, true_country=None, guess=None, guess_latlon=None):
    """Classification metrics (accuracy, macro precision/recall/F1) + geographic distance metrics.
    `guess` (optional) = region whose centre is used as the location guess (default: y_pred)."""
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    g = y_pred if guess is None else guess
    glat, glon = guess_latlon if guess_latlon is not None else (regions.center_lat[g], regions.center_lon[g])
    d = haversine_km(true_lat, true_lon, glat, glon)
    out = {"region_accuracy": accuracy_score(y_true, y_pred), "macro_precision": p, "macro_recall": r,
           "macro_f1": f1, "median_km": float(np.median(d)), "mean_km": float(d.mean()),
           "geoguessr_score": float(geoguessr_score(d).mean())}
    for km in (1, 25, 200, 750, 2500):
        out[f"within_{km}km"] = float((d <= km).mean())
    cm = None
    if region_country is not None:  # country-level accuracy + confusion matrix of the top countries
        pred_c = np.asarray(region_country)[y_pred]
        out["country_accuracy"] = float((pred_c == np.asarray(true_country)).mean())
        top = list(dict.fromkeys(np.asarray(true_country)))[:15]
        cm = (top, confusion_matrix(true_country, pred_c, labels=top))
    return out, cm
