# 🔍 Image Forensics Project – Lighting Consistency Detection

## 📘 Overview

This project is designed to detect possible image tampering or forgery by analyzing **lighting inconsistencies** across an image. It uses advanced image processing and statistical analysis to infer if parts of an image might have been manipulated by comparing the direction and intensity of light on various regions.

The system is implemented as a **Streamlit web application** for easy interaction, built collaboratively by a **three-member team**.

## ⚙️ How It Works

1. **Image Upload:**
   Users upload an image directly through the Streamlit interface. No need to save the file manually—processing is handled in-memory.

2. **Preprocessing:**
   The uploaded image is converted to grayscale and resized to standard dimensions.
   Noise reduction and edge detection are applied for accurate gradient calculations.

3. **Gradient Analysis:**
   The system computes horizontal and vertical gradients of the image using **Sobel operators**.
   From these, it calculates the **lighting direction (angle)** for each segment.

4. **Lighting Direction Estimation:**
   The mean and standard deviation of the lighting angles are calculated.

   * Consistent lighting → Authentic image.
   * Irregular lighting → Possible forgery or splicing.

5. **Results Display:**
   The Streamlit dashboard displays:

   * The analyzed image with gradient overlays.
   * Mean lighting angle and standard deviation.
   * A verdict indicating if inconsistencies were detected.

---

## 🧠 Mechanism Behind Lighting Analysis

Each pixel in an image reflects light based on its **surface orientation and illumination source**.
By computing gradients:

* **Gradient X (Gx)** captures intensity changes along the X-axis.
* **Gradient Y (Gy)** captures intensity changes along the Y-axis.
* The **lighting angle θ = arctan(Gy / Gx)** approximates the direction of light.

If an image is tampered with (e.g., an object pasted from another photo), the light direction around that object will statistically deviate from the rest of the image.
This deviation is captured using **standard deviation of lighting angles**.

---

## 🧩 Tech Stack

* **Language:** Python 3.x
* **Libraries:** OpenCV, NumPy, Streamlit, PIL
* **Framework:** Streamlit Web App

---

## 🚀 Running the Project

1. Clone the repository:

   ```bash
   git clone https://github.com/yourusername/image-forensics.git
   cd image-forensics
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the app:

   ```bash
   streamlit run app.py
   ```

4. Upload an image and let the system analyze lighting consistency automatically.

---

## 📊 Example Output

| Metric              | Description                          | Example Value      |
| ------------------- | ------------------------------------ | ------------------ |
| Mean Lighting Angle | Average direction of illumination    | 45.3°              |
| Std Deviation       | Variation in lighting across regions | 2.7°               |
| Verdict             | Interpretation of consistency        | "Likely authentic" |

---

## 💡 Future Improvements

* Integrate **machine learning** for more accurate tampering classification.
* Extend to **shadow analysis** and **color inconsistency detection**.
* Add **heatmap visualization** for local light direction differences.

---

## 🧾 License

This project is released under the **MIT License**.
Feel free to use and modify it for educational or research purposes.

---

> Built with curiosity, code, and caffeine ☕.
