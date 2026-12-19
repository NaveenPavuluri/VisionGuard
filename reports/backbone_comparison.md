# VisionGuard Backbone Comparison (Laptop CPU)

Measured on this laptop (Python 3.12.10, `torch 2.14.0+cpu`, `onnxruntime 1.32.0`, `CPUExecutionProvider`).  
Dataset: Synthetic `--mock` `bottle` category (`40` normal train / `22` test images, `224×224`, `12` epochs, `batch_size=16`, seed `42`).

## Detection & Localization Metrics

| Backbone | Training Time (CPU) | Best Loss (Ep 12) | Image AUROC | Pixel AUROC | Best F1 | Optimal Threshold |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `mobilevitv2_100` | 3m 18s | 0.3137 | **0.6417** | 0.8518 | **0.7586** | 0.5972 |
| `tiny_vit_5m_224` | **52s** | **0.1865** | 0.4750 | **0.9145** | 0.7059 | 0.6175 |

## 60-Frame CPU Inference Benchmark (`1×3×224×224`)

| Backbone | Runtime | Size (MB) | Mean Latency (ms) | Throughput (FPS) | PyTorch→ONNX Parity | INT8 vs FP32 Score Drift |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| `mobilevitv2_100` | PyTorch FP32 | 24.38 | 123.08 | 8.12 | — | — |
| `mobilevitv2_100` | ONNX FP32 | 24.32 | 90.56 | 11.04 | Passed (`2.384e-07`) | — |
| `mobilevitv2_100` | ONNX INT8 | 24.37 | 86.43 | 11.57 | — | 0.00000 |
| `tiny_vit_5m_224` | PyTorch FP32 | 30.44 | 63.23 | 15.81 | — | — |
| `tiny_vit_5m_224` | ONNX FP32 | 30.83 | 35.63 | 28.07 | Passed (`3.725e-07`) | — |
| `tiny_vit_5m_224` | ONNX INT8 | **17.56** | **26.05** | **38.39** | — | 0.07821 |

## Key Takeaways for the Project Report
1. **Real-time CPU performance achieved:** `tiny_vit_5m_224` with ONNX INT8 reaches **38.39 FPS (26.05 ms)** on CPU alone—**2.43× faster than PyTorch CPU** and **3.32× faster than `mobilevitv2_100` INT8**, while cutting model size by **43%** (`30.83 MB → 17.56 MB`).
2. **Quantization trade-off:** Dynamic INT8 (`MatMul`/`Gemm`) heavily accelerates and shrinks `tiny_vit_5m_224` because of its attention linear layers, but introduces a sample score drift of **`0.07821`** (thresholds should be recalibrated on INT8 before deployment). `mobilevitv2_100` showed `0.00000` drift because most compute stayed in FP32 convolutions.
3. **Localization vs. image-level score:** On the synthetic mock dataset, `tiny_vit_5m_224` achieved stronger pixel-level defect localization (**Pixel AUROC `0.9145` vs. `0.8518`**), while `mobilevitv2_100` had higher image-level ranking (**`0.6417` vs. `0.4750`**). Evaluating both on real MVTec AD data is the natural next experiment.
