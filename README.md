# Winter-Specific PM2.5 Prediction in Dhaka: A Comparative Study of Feature Selection Techniques and Supervised Machine Learning Models for High-Pollution Episode Detection

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%20Accelerated-ee4c2c.svg)](https://pytorch.org/)
[![IEEEtran](https://img.shields.io/badge/Paper-IEEE%20Conference%20Format-00629B.svg)](paper/DWDM_3.pdf)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official reproducible codebase, IEEE manuscript, and experimental artifacts for the research paper:

> **Winter-Specific PM2.5 Prediction in Dhaka: A Comparative Study of Feature Selection Techniques and Supervised Machine Learning Models for High-Pollution Episode Detection**  
> **Authors:** Md. Sabit Bin Arif, Faiza Rahman  
> **Affiliation:** Department of Computer Science and Engineering, American International University–Bangladesh (AIUB), Dhaka, Bangladesh

---

## Overview

Ambient fine particulate matter (PM2.5) in Dhaka exhibits acute seasonal non-stationarity, reaching hazardous concentrations during the dry winter regime (**November–February**) due to planetary boundary-layer stagnation, nocturnal radiative inversions, and northwesterly regional transport from the Indo-Gangetic Plain. Prior machine learning studies predominantly train on full-year records where heavy monsoon precipitation obscures winter atmospheric dynamics, rely on single-paradigm feature selection without verifying cross-winter stability, and optimize solely for continuous mean errors rather than acute episode detection.

This repository provides a **100% deterministic (`seed=42`), leakage-free, CUDA-accelerated ML pipeline** across a decadal multi-station dataset (2016–2026) using **Leave-One-Winter-Out (LOWO)** cross-validation across 139 engineered predictors.

---

## Key Contributions

1. **Winter-Regime Isolation & Leakage-Free LOWO CV:** Filters observations strictly to contiguous November–February blocks (`Winter_2016_17` through `Winter_2025_26`), aligning next-day (t+1) targets within identical `(station, winter_season)` blocks and fitting k-NN imputers, `RobustScaler`, feature selectors, and augmenters strictly inside training folds.
2. **Multi-Paradigm Feature Selection & Jaccard Stability:** Benchmarks **All Features (139)**, **Filter (Mutual Information + mRMR)**, **Wrapper (Recursive Feature Elimination)**, and **Embedded (LASSO + LightGBM Gain)** across unseen winters.
3. **Dual-Task Forecasting & F2-Calibrated Episode Detection:** Evaluates six continuous regression models alongside six classifiers—including a **Two-Stage Hybrid Detector** fusing calibrated CatBoost probabilities with continuous magnitude forecasts for US EPA *Very Unhealthy* (≥ 150.5 µg/m³) alerts.
4. **Physical Interpretability via SHAP:** Quantifies how boundary-layer height, moisture thermodynamics, sub-micron PM1 loading, and synoptic wind direction drive next-day winter pollution spikes.

---

## Summary of Experimental Results

| Task / Evaluation Dimension | Top Performing Method | LOWO Cross-Validation Result (Mean ± SD) |
| :--- | :--- | :--- |
| **Feature Selection Stability** | Filter (MI + mRMR) & Wrapper (RFE) | Jaccard Stability = **0.263** (vs. 0.143 Embedded) |
| **Out-of-Fold Discrimination (FS)** | Filter (MI + mRMR) & Wrapper (RFE) | **PR-AUC = 0.929** (vs. 0.927 All Features) |
| **Next-Day Continuous Regression** | Random Forest | **RMSE = 35.36 ± 1.06 µg/m³**, **R² = 0.450 ± 0.093** |
| **Peak-Episode Accuracy (≥ 150.5 µg/m³)** | Random Forest | **Peak RMSE = 32.73 ± 5.15 µg/m³** |
| **High-Pollution Episode Detection** | Two-Stage Hybrid Detector (`No_Aug`) | **PR-AUC = 0.947 ± 0.012**, **ROC-AUC = 0.853 ± 0.067** |
| **High-Sensitivity Alerting (F2)** | CatBoost-GPU (`No_Aug`) | **Recall = 1.000 ± 0.000**, **F1 = 0.915**, **F2 = 0.964** |

---

## Repository Structure

```text
dhaka-winter-pm25-prediction/
├── ieee_outputs/                      # Generated IEEE booktabs tables, fold CSVs, and 300-DPI figures
│   ├── table1_feature_selection.tex
│   ├── table2_regression.tex
│   ├── table3_classification.tex
│   ├── raw_lowo_regression_metrics.csv
│   ├── raw_lowo_classification_metrics.csv
│   ├── fig1_timeseries_episodes.pdf / .png
│   ├── fig2_pr_curves.pdf / .png
│   └── fig3_shap_beeswarm.pdf / .png
├── paper/
│   ├── main.tex                       # Full IEEEtran LaTeX manuscript
│   └── DWDM_3.pdf                     # Compiled 6-page IEEE manuscript
├── dhaka_winter_pm25_pipeline.py      # End-to-end deterministic CUDA training & evaluation script
├── requirements.txt                   # Python dependencies
├── LICENSE                            # MIT License
└── README.md
