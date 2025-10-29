# src/main.py
import os
from preprocess import load_and_resize, to_gray, edge_enhance
from shadow_detector import detect_shadow_contours
from gradient_analysis import compute_gradient_field, local_mean_gradient_angle
from illumination_direction import compute_shadow_vectors
from consistency_analyzer import analyze_consistency
from visualize_results import draw_vectors, heatmap_overlay
from utils.metrics import timeit, log_run

import cv2
import numpy as np

@timeit
def analyze_image_path(image_path, debug=False):
    base = os.path.basename(image_path)
    img = load_and_resize(image_path, size=(900,900))
    gray = to_gray(img)
    edges = edge_enhance(gray)

    # shadow contours
    shadow_contours, shadow_mask = detect_shadow_contours(img)

    # gradient field
    gx, gy, mag, angle_rad = compute_gradient_field(gray)
    # local mean gradient angle in degrees
    gradient_angle_map = local_mean_gradient_angle(angle_rad, np.ones_like(gray), kernel_size=51)

    # compute per-shadow vector estimations
    vector_results = compute_shadow_vectors(img, shadow_contours, edges, gradient_angle_map)

    # consistency analysis
    suspicious_idx, mean_angle, stats = analyze_consistency(vector_results, tol_deg=16)

    # visualization
    vec_img = draw_vectors(img, vector_results, suspicious_indices=suspicious_idx, arrow_len=50)
    heat_img = heatmap_overlay(img, vector_results, suspicious_idx)

    # prepare results dict
    results = {
        "image": base,
        "num_shadows": len(vector_results),
        "num_suspicious": len(suspicious_idx),
        "mean_angle": mean_angle,
        "per_region": stats.get("per_region", [])
    }

    return {
        "vec_img": vec_img,
        "heat_img": heat_img,
        "shadow_mask": shadow_mask,
        "vector_results": vector_results,
        "suspicious_idx": suspicious_idx,
        "results": results
    }

def analyze_and_save(image_path, out_dir="results/processed"):
    os.makedirs(out_dir, exist_ok=True)
    (res, duration) = analyze_image_path(image_path)
    base = os.path.splitext(os.path.basename(image_path))[0]
    cv2.imwrite(os.path.join(out_dir, base + "_vectors.jpg"), res["vec_img"])
    cv2.imwrite(os.path.join(out_dir, base + "_heat.jpg"), res["heat_img"])
    cv2.imwrite(os.path.join(out_dir, base + "_shadowmask.jpg"), res["shadow_mask"])
    log_run(image_path, res["results"])
    return res

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="input image path")
    parser.add_argument("--out", default="results/processed", help="output folder")
    args = parser.parse_args()
    out = analyze_and_save(args.image, args.out)
    print("Done. Results:", out["results"])
