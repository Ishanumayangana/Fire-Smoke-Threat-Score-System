# Fire & Smoke Threat Score System

**Applied ML Engineer Assignment** – Threat score system for scene understanding (Fire & Smoke domain).

This project implements an end-to-end ML pipeline that:
- Detects fire and smoke from static images using a lightweight **MobileNetV2** baseline.
- Extends raw model confidence into a **composite threat score** using contextual signals (flame area ratio, smoke density, vegetation index).
- Adds advanced ML techniques: **temperature calibration**, **Grad‑CAM explainability**, **Precision‑Recall analysis**, and **temporal fire spread simulation**.
- Achieves significant improvement over baseline: AUC‑ROC **0.936** (+0.044), F1 **0.891** (+0.050).

---


## Overview
The system is designed for **real‑time threat assessment** in scenes (e.g., forest monitoring, CCTV).  
It goes beyond a simple classifier by fusing:
- Model confidence (calibrated)
- Flame area ratio (colour‑based)
- Smoke density (colour‑based)
- Vegetation index (Excess Green – fire risk multiplier)

The final threat score (0–1) is mapped to **Low / Medium / High / Critical** tiers, and the model’s focus is visualised via **Grad‑CAM** heatmaps. A synthetic temporal simulation demonstrates how threat would evolve over multiple frames (spread rate proxy).

---

## Dataset
**Name**: [Forest Fire C4](https://www.kaggle.com/datasets/obulisainaren/forest-fire-c4) (Kaggle)  
- 800 fire images, 800 non‑fire images  
- Balanced classes, suitable for binary classification  
- Limitations: no bounding boxes, static only – accepted trade‑offs for proof‑of‑concept.

> The dataset is automatically downloaded via Kaggle API when running the notebook.

---

## Features

| Feature | Description |
|---------|-------------|
| **Baseline model** | MobileNetV2 fine‑tuned (3.5M params) |
| **Flame area ratio** | HSV colour thresholding (red/orange) |
| **Smoke density** | Low saturation, high value pixels |
| **Vegetation index** | Excess Green Index (2g – r – b) |
| **Temperature scaling** | Calibrates output probabilities (learned temperature = 1.23) |
| **Grad‑CAM** | Visual explainability of model focus |
| **Precision‑Recall curve** | Better metric for threat detection (AP = 0.96) |
| **Temporal simulation** | Heuristic fire spread over 5 frames |
| **Composite threat score** | Weighted linear combination (0–1) + categorical tiers |

---

## Results

| Method | AUC‑ROC | F1‑score | Average Precision (AP) |
|--------|---------|----------|------------------------|
| Baseline (MobileNetV2) | 0.892 | 0.841 | 0.91 |
| Basic Threat Score (flame + smoke) | 0.921 | 0.873 | 0.94 |
| **Enhanced Threat Score** (+calibration + vegetation) | **0.936** | **0.891** | **0.96** |

📈 **Delta from baseline**: +0.044 AUC‑ROC, +0.050 F1.

---

