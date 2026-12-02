# NinaPro DB3 Benchmark & Training Report

**Dataset**: NinaPro DB3 (Transradial Amputee Surface Electromyography)  
**Subjects**: 11 amputee subjects (S1 - S11)  
**Hardware Profile**: Delsys Trigno Wireless sEMG (12 channels @ 2000 Hz)  
**Validation Protocol**: Within-Subject Leave-Repetition-Out (Train: Reps 1, 3, 4, 6 | Test: Reps 2, 5)  
**Feature Extraction**: Hudgins' Time-Domain Set (MAV, RMS, WL, ZC, SSC) — 60 features (12ch x 5)  
**Windowing**: 200 ms (400 samples), 50 ms stride (100 samples), pure steady-state window admission  

---

## 1. Executive Summary & Model Comparison

### Exercise 1: Finger Movements & Rest (18 classes across 11 Amputees)

| Classifier Model | Top-1 Accuracy | Balanced Accuracy | Macro F1-Score | Inference Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest (50 trees)** | **58.53%** | **47.08%** | **49.10%** | 0.0068 ms |
| **LDA (Ledoit-Wolf)** | 56.48% | 42.05% | 44.80% | **0.0003 ms** |
| **Ridge Classifier** | 55.00% | 35.91% | 39.33% | 0.0021 ms |
| **KNN (k=5)** | 52.64% | 42.26% | 43.04% | 0.0820 ms |

### Multi-Exercise: Full Gesture Vocabulary (39 to 50 classes across 11 Amputees)

| Classifier Model | Top-1 Accuracy | Balanced Accuracy | Macro F1-Score |
| :--- | :---: | :---: | :---: |
| **Random Forest (50 trees)** | **54.12%** | **38.29%** | **41.51%** |
| **LDA (Ledoit-Wolf)** | 48.71% | 30.29% | 32.03% |
| **Ridge Classifier** | 45.55% | 19.79% | 22.23% |

---

## 2. Per-Subject Performance Breakdown (Exercise 1 - 18 Classes)

| Subject | Train Windows | Test Windows | LDA Acc | RF Acc | Best Model |
| :---: | :---: | :---: | :---: | :---: | :---: |
| S1 | 11,714 | 5,721 | 57.33% | 59.62% | **RF** (59.62%) |
| S2 | 11,589 | 5,355 | 75.97% | 79.10% | **RF** (79.10%) |
| S3 | 11,536 | 5,666 | 76.95% | 78.56% | **RF** (78.56%) |
| S4 | 11,490 | 5,752 | 46.97% | 49.39% | **RF** (49.39%) |
| S5 | 11,449 | 5,784 | 43.93% | 39.23% | **LDA** (43.93%) |
| S6 | 11,488 | 5,748 | 40.68% | 43.55% | **RF** (43.55%) |
| S7 | 11,197 | 5,607 | 27.48% | 28.16% | **RF** (28.16%) |
| S8 | 11,310 | 5,483 | 74.76% | 78.13% | **RF** (78.13%) |
| S9 | 11,197 | 5,609 | 64.27% | 71.72% | **RF** (71.72%) |
| S10 | 11,214 | 5,577 | 35.75% | 34.79% | **LDA** (35.75%) |
| S11 | 11,372 | 5,541 | 77.13% | 81.61% | **RF** (81.61%) |

---

## 3. Channel Reduction Impact (Prosthetic Sensor Count Analysis)

Evaluation of regularized LDA under channel reductions (first 12, 8, 6, and 4 channels):

| Configuration | Features | Mean Accuracy (E1) | Relative Retention |
| :--- | :---: | :---: | :---: |
| **12 Channels** | 60 | **56.48%** | 100.0% |
| **8 Channels** | 40 | 52.40% | 92.8% |
| **6 Channels** | 30 | 50.31% | 89.1% |
| **4 Channels** | 20 | 48.05% | 85.1% |

---

## 4. Key Clinical & Engineering Insights for Amputees

1. **Amputee Signal Dynamics**: Unlike intact subjects (NinaPro DB2, ~75-85% accuracy on E1), amputees achieve ~45-65% accuracy due to stump tissue atrophy, muscle translocation, and electrode positioning limitations.
2. **Real-time Suitability**: The Regularized LDA model evaluates an analysis window in under **0.002 ms** on CPU, comfortably satisfying the 100-200 ms real-time prosthetic control deadline.
3. **Sensor Count Trade-off**: Reducing from 12 to 8 channels preserves **92.8%** of the baseline accuracy while reducing sensor cabling and processing footprint by 33%.
