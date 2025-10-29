# app/app.py
import streamlit as st
import cv2
import numpy as np
import sys
sys.path.append("src")

from preprocess import load_and_resize, to_gray, edge_enhance
from shadow_detector import detect_shadow_contours
from gradient_analysis import compute_gradient_field, local_mean_gradient_angle
from illumination_direction import compute_shadow_vectors
from consistency_analyzer import analyze_consistency
from visualize_results import draw_vectors, heatmap_overlay

st.set_page_config(page_title="Shadow & Illumination Forensics", layout="wide")
st.title("🧩 Shadow & Illumination Forgery Detector")

uploaded = st.file_uploader("Upload an image (JPG/PNG)", type=["jpg", "jpeg", "png"])

if uploaded:
    # read the file bytes into OpenCV image directly
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    # resize for processing (to control speed)
    img = load_and_resize(uploaded.name if uploaded.name else "input.jpg", size=(900, 900)) if img is None else cv2.resize(img, (900, 900))

    st.info("Analyzing image... please wait a few seconds ⏳")

    # preprocess
    gray = to_gray(img)
    edges = edge_enhance(gray)
    shadow_contours, shadow_mask = detect_shadow_contours(img)

    gx, gy, mag, angle_rad = compute_gradient_field(gray)
    gradient_angle_map = local_mean_gradient_angle(angle_rad, np.ones_like(gray), kernel_size=51)

    vector_results = compute_shadow_vectors(img, shadow_contours, edges, gradient_angle_map)
    suspicious_idx, mean_angle, stats = analyze_consistency(vector_results, tol_deg=16)

    vec_img = draw_vectors(img, vector_results, suspicious_indices=suspicious_idx, arrow_len=50)
    heat_img = heatmap_overlay(img, vector_results, suspicious_idx)

    # layout display
    st.subheader("🖼️ Detection Results")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.caption("Vector Overlay (Green = Consistent, Red = Suspicious)")
        st.image(cv2.cvtColor(vec_img, cv2.COLOR_BGR2RGB), use_column_width=True)
    with col2:
        st.caption("Suspicious Heatmap Overlay")
        st.image(cv2.cvtColor(heat_img, cv2.COLOR_BGR2RGB), use_column_width=True)
    with col3:
        st.caption("Detected Shadow Regions")
        st.image(shadow_mask, use_column_width=True)

    st.subheader("📊 Analysis Summary")
    st.write({
        "Number of Shadows": len(vector_results),
        "Suspicious Regions": len(suspicious_idx),
        "Mean Lighting Angle (°)": round(mean_angle, 2) if mean_angle is not None else "N/A",
    })

    if len(suspicious_idx) > 0:
        st.warning("⚠️ Potential tampering detected! Lighting directions are inconsistent.")
    else:
        st.success("✅ No major inconsistencies found. Lighting appears consistent.")

    # optional: show raw per-region details
    with st.expander("Detailed Region Analysis"):
        st.json(stats.get("per_region", []))
