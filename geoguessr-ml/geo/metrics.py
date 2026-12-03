import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

def haversine_km(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))

def report(y_true, y_pred, true_lat, true_lon, regions, region_country=None, true_country=None):
    """Classification metrics (accuracy, macro precision/recall/F1) + geographic distance metrics."""
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    d = haversine_km(true_lat, true_lon, regions.center_lat[y_pred], regions.center_lon[y_pred])
    out = {"region_accuracy": accuracy_score(y_true, y_pred), "macro_precision": p, "macro_recall": r,
           "macro_f1": f1, "median_km": float(np.median(d)), "mean_km": float(d.mean())}
    for km in (25, 200, 750, 2500):
        out[f"within_{km}km"] = float((d <= km).mean())
    cm = None
    if region_country is not None:  # country-level accuracy + confusion matrix of the top countries
        pred_c = np.asarray(region_country)[y_pred]
        out["country_accuracy"] = float((pred_c == np.asarray(true_country)).mean())
        top = list(dict.fromkeys(np.asarray(true_country)))[:15]
        cm = (top, confusion_matrix(true_country, pred_c, labels=top))
    return out, cm
