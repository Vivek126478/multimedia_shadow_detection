# src/gradient_analysis.py
import cv2
import numpy as np

def compute_gradient_field(gray):
    # Use Sobel to get gradients
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=5)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=5)
    magnitude = np.sqrt(gx**2 + gy**2)
    angle = np.arctan2(gy, gx)  # radians: [-pi, pi]
    return gx, gy, magnitude, angle

def local_mean_gradient_angle(angle_field, mask, kernel_size=31):
    """
    Approximate local dominant gradient angle in regions defined by mask.
    We compute a smoothed orientation map using cos/sin averaging.
    """
    # cos/sin representation for circular mean
    cos_map = np.cos(angle_field)
    sin_map = np.sin(angle_field)

    # smoothing
    cos_smooth = cv2.blur(cos_map.astype('float32'), (kernel_size, kernel_size))
    sin_smooth = cv2.blur(sin_map.astype('float32'), (kernel_size, kernel_size))

    mean_angle = np.arctan2(sin_smooth, cos_smooth)  # radians
    mean_angle_deg = np.degrees(mean_angle)
    # mask out where mask==0
    masked_angles = mean_angle_deg * (mask > 0)
    return masked_angles
