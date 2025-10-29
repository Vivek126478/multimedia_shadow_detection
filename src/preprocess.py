# src/preprocess.py
import cv2
import numpy as np

def load_and_resize(path, size=(800, 800)):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    h, w = img.shape[:2]
    if max(h, w) > max(size):
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    return img

def to_gray(img, blur_ksize=5):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    return gray

def edge_enhance(gray):
    # Sobel-based edge for object boundaries
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = np.uint8(np.clip((mag / mag.max()) * 255, 0, 255))
    _, edges = cv2.threshold(mag, 30, 255, cv2.THRESH_BINARY)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3,3), np.uint8))
    return edges
