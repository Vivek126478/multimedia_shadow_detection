# src/shadow_detector.py
import cv2
import numpy as np

def hsv_shadow_mask(img, v_thresh=0.55, s_thresh=0.55):
    """
    Simple illumination-based shadow detection using HSV thresholds.
    v_thresh and s_thresh are relative to [0,1] scale.
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32) / 255.0
    h, s, v = cv2.split(hsv)
    # Shadows often have lower V but similar hue; we combine low V with low S to avoid dark colored regions
    mask = (v < v_thresh) & (s < s_thresh)
    mask = (mask.astype('uint8') * 255)
    # morphological cleanups
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask

def detect_shadow_contours(img, min_area=100):
    mask = hsv_shadow_mask(img)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filtered = []
    for c in contours:
        area = cv2.contourArea(c)
        if area >= min_area:
            filtered.append(c)
    return filtered, mask
