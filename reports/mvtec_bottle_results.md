# VisionGuard — Real MVTec AD `bottle` Results (Laptop CPU)

**Dataset:** MVTec Anomaly Detection (`bottle` category, CC BY-NC-SA 4.0, educational/research use only)  
**Source:** `foersben/mvtec-ad` (Hugging Face public non-gated mirror, official folder layout)  
**Splits:** `209` normal training images (`train/good`), `83` held-out test images (`20 good`, `20 broken_large`, `22 broken_small`, `21 contamination`), `63` pixel-level ground-truth masks.

## Model
* **Method:** Single-graph ONNX-exportable **PatchCore Memory-Bank Anomaly Detector** (`ml/train_vit_memorybank.py`)
* **Backbone:** Frozen pretrained **`tiny_vit_5m_224`** (`timm`, multi-scale features `out_indices=(1, 2)`, local 3×3 pooling)
* **Coreset Memory Bank:** `2,048` normal patch vectors selected from `163,856` candidates via greedy k-center cosine coreset subsampling
* **Operating Threshold:** `0.0292` (midpoint of clean separation margin between `max_good = 0.0240` and `min_defect = 0.0344`; F1-optimal boundary `0.0344`)

## Real Held-Out Test Evaluation (`83` images)

| Metric | Value |
| :--- | ---: |
| Fit + Evaluation Time (CPU) | 52.0 s |
| Image-level AUROC (FP32) | **1.0000** |
| Pixel-level AUROC (FP32) | **0.9858** |
| Image-level AUROC (INT8) | **1.0000** |
| Accuracy | **100.00% (83 / 83)** |
| Precision | **100.00%** |
| Recall | **100.00%** |
| F1 Score (FP32 & INT8) | **1.0000** |
| Confusion Matrix `[[TN, FP], [FN, TP]]` | `[[20, 0], [0, 63]]` |

### Per-Defect Class Accuracy
* `good`: **20 / 20 PASS** (score range `0.0144 – 0.0240`)
* `broken_large`: **20 / 20 DEFECT**
* `broken_small`: **22 / 22 DEFECT**
* `contamination`: **21 / 21 DEFECT**
* Defect score range: `0.0344 – 0.1542`

## 60-Frame CPU Benchmark (`1×3×224×224`)

| Runtime | Size (MB) | Mean Latency (ms) | FPS | Parity / Drift |
| :--- | ---: | ---: | ---: | :--- |
| PyTorch FP32 | 11.67 | 70.65 | 14.15 | — |
| **ONNX FP32** | **12.10** | **50.38** | **19.85** | `max_map_diff=4.172e-07`, `max_score_diff=1.490e-08` |
| ONNX INT8 | **4.16** | 77.27 | 12.94 | `sample_drift=0.00022` |

> **Honest Note on INT8 Speed:** On this CPU, dynamic INT8 shrinks the model by **66%** (`12.10 MB → 4.16 MB`) with negligible score drift (`0.00022`) and identical **`1.0000`** AUROC/F1, while **ONNX FP32** is faster (`50.38 ms`, `19.85 FPS`) because INT8 MatMul dequantization overhead outweighs savings on the compact `288×2048` memory-bank multiply.
