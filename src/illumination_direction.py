# src/illumination_direction.py
import cv2
import numpy as np

def contour_centroid(contour):
    M = cv2.moments(contour)
    if M['m00'] == 0:
        return None
    cx = int(M['m10'] / M['m00'])
    cy = int(M['m01'] / M['m00'])
    return (cx, cy)

def nearest_edge_point(centroid, edge_map):
    # get coordinates of edge pixels
    ys, xs = np.where(edge_map != 0)
    if len(xs) == 0:
        return None
    pts = np.vstack((xs, ys)).T
    centroid_arr = np.array(centroid)[None, :]
    dists = np.linalg.norm(pts - centroid_arr, axis=1)
    idx = np.argmin(dists)
    return (int(pts[idx,0]), int(pts[idx,1]))

def compute_shadow_vectors(img, shadow_contours, edge_map, gray_angle_field):
    """
    For each shadow contour, estimate a vector from object edge -> shadow centroid.
    Also compare with local gradient angle.
    Returns list of dicts with: centroid, edge_point, vector_angle_deg, gradient_angle_deg
    """
    results = []
    for c in shadow_contours:
        centroid = contour_centroid(c)
        if centroid is None:
            continue
        edge_point = nearest_edge_point(centroid, edge_map)
        if edge_point is None:
            continue
        # vector from object (edge_point) to shadow (centroid) -> direction of shadow relative to object
        dx = centroid[0] - edge_point[0]
        dy = centroid[1] - edge_point[1]
        if dx == 0 and dy == 0:
            continue
        vec_angle_rad = np.arctan2(dy, dx)  # radians
        vec_angle_deg = np.degrees(vec_angle_rad)

        # get gradient-based local angle from gray_angle_field at centroid (may be 0)
        gy_deg = gray_angle_field[centroid[1], centroid[0]] if centroid[1] < gray_angle_field.shape[0] and centroid[0] < gray_angle_field.shape[1] else 0.0

        results.append({
            "centroid": centroid,
            "edge_point": edge_point,
            "vector_angle_deg": vec_angle_deg,
            "gradient_angle_deg": gy_deg,
            "contour": c
        })
    return results
