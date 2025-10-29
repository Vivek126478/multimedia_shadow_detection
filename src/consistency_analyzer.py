# src/consistency_analyzer.py
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from scipy.stats import circmean

def angular_difference(a, b):
    # compute minimal angular difference in degrees
    diff = np.abs((a - b + 180) % 360 - 180)
    return diff

def cluster_angles_kmeans(angle_list, n_clusters=2):
    X = np.array(angle_list).reshape(-1,1)
    if len(X) < n_clusters:
        return np.zeros(len(X), dtype=int)
    k = KMeans(n_clusters=n_clusters, random_state=42)
    labels = k.fit_predict(X)
    return labels

def analyze_consistency(vector_results, tol_deg=15):
    """
    vector_results: list of dicts from compute_shadow_vectors
    returns suspicious mask (list indices), mean_angle, stats
    """
    if len(vector_results) == 0:
        return [], None, {}
    angles = np.array([v["vector_angle_deg"] for v in vector_results])
    # normalize to [0,360)
    angles_norm = (angles + 360) % 360

    # compute circular mean
    try:
        mean_angle = circmean(angles_norm, high=360, low=0)
    except Exception:
        mean_angle = np.mean(angles_norm)

    # mark suspicious where difference > tol_deg or where gradient mismatch is significant
    suspicious_idx = []
    stats = []
    for i, v in enumerate(vector_results):
        ang = (v["vector_angle_deg"] + 360) % 360
        diff = angular_difference(ang, mean_angle)
        grad_angle = (v.get("gradient_angle_deg", 0.0) + 360) % 360
        grad_diff = angular_difference(ang, grad_angle)
        # suspicious if either deviant from mean lighting OR gradient mismatch
        is_suspicious = (diff > tol_deg) or (grad_diff > tol_deg * 1.2)
        if is_suspicious:
            suspicious_idx.append(i)
        stats.append({
            "index": i,
            "angle": float(ang),
            "diff_from_mean": float(diff),
            "grad_angle": float(grad_angle),
            "grad_diff": float(grad_diff),
            "suspicious": bool(is_suspicious)
        })
    return suspicious_idx, float(mean_angle), {"per_region": stats}
