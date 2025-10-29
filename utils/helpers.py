# src/utils/helpers.py
import cv2
import numpy as np

def mask_to_contour_list(mask):
    contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours

def draw_contours_outline(img, contours, color=(0,255,255)):
    out = img.copy()
    cv2.drawContours(out, contours, -1, color, 2)
    return out
