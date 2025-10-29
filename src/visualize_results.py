# src/visualize_results.py
import cv2
import numpy as np
import matplotlib.pyplot as plt

def draw_vectors(img, vector_results, suspicious_indices=None, arrow_len=60):
    out = img.copy()
    for i, v in enumerate(vector_results):
        cx, cy = v["centroid"]
        ex, ey = v["edge_point"]
        color = (0, 255, 0)
        if suspicious_indices and i in suspicious_indices:
            color = (0, 0, 255)
        # draw centroid and edge point
        cv2.circle(out, (cx, cy), 4, color, -1)
        cv2.circle(out, (ex, ey), 3, (255, 255, 0), -1)
        # vector arrow
        dx = int(arrow_len * np.cos(np.radians(v["vector_angle_deg"])))
        dy = int(arrow_len * np.sin(np.radians(v["vector_angle_deg"])))
        cv2.arrowedLine(out, (ex, ey), (ex + dx, ey + dy), color, 2, tipLength=0.2)
    return out

def heatmap_overlay(img, vector_results, suspicious_indices):
    # produce a crude mask from suspicious contours and overlay a heatmap
    mask = np.zeros(img.shape[:2], dtype=np.uint8)
    for i in suspicious_indices:
        cnt = vector_results[i]["contour"]
        cv2.drawContours(mask, [cnt], -1, 255, -1)
    if mask.sum() == 0:
        return img
    heat = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(img, 0.65, heat, 0.35, 0)
    return blended

def show_matplotlib(img, title="Result"):
    # utility to display in tests
    plt.figure(figsize=(10,10))
    plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    plt.title(title)
    plt.axis('off')
    plt.show()
