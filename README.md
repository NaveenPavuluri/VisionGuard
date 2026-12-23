# VisionGuard — Laptop Edge-AI Visual Inspection Prototype

Real-time industrial defect detection and anomaly localization using **Lightweight Vision Transformers** (`mobilevitv2_100` / `tiny_vit_5m_224`) + **ONNX Runtime** on CPU, with a **FastAPI** backend, **SQLite** storage, laptop edge simulator (`psutil` telemetry + webcam/folder streaming), and a **Next.js** monitoring dashboard.

## Project Structure

```text
e:\final project\
├── ml/                   # Teacher-student ViT anomaly detector, dataset loader, ONNX export & benchmark
│   ├── dataset.py        # MVTec AD loader + synthetic --mock generator
│   ├── model.py          # VisionGuardAnomalyModel (MobileViTv2 / TinyViT)
│   ├── train.py          # Training, AUROC/F1 evaluation, heatmap validation strips
│   ├── export_onnx.py    # ONNX FP32 export, parity check, dynamic INT8 quantization & CPU benchmark
│   └── inference_onnx.py # Standalone VisionGuardONNX engine (zero PyTorch dependency)
├── backend/              # FastAPI REST + WebSocket API + SQLite persistence
│   ├── main.py
│   ├── inference_service.py
│   ├── database.py
│   └── schemas.py
├── edge/
│   └── edge_runner.py    # Laptop webcam or folder stream + psutil CPU/RAM telemetry
├── frontend/             # Next.js 15 + Tailwind CSS + Recharts monitoring dashboard
└── outputs/              # Runtime SQLite DB, saved originals & anomaly heatmaps
```

## Quick Start (3 Terminals on Windows PowerShell)

### 1. Train & Export the Model (already run once during setup)
```powershell
cd "e:\final project\ml"
python train.py --mock --category bottle --backbone mobilevitv2_100 --epochs 12
python export_onnx.py --category bottle --backbone mobilevitv2_100 --benchmark-frames 60
```

### 2. Start the FastAPI Backend
```powershell
cd "e:\final project\backend"
python -m uvicorn main:app --host 127.0.0.1 --port 8000 --reload
```
API docs: http://127.0.0.1:8000/docs

### 3. Start the Next.js Dashboard
```powershell
cd "e:\final project\frontend"
npm run dev
```
Dashboard: http://localhost:3000

### 4. (Optional) Start the Laptop Edge Simulator / Webcam Runner
```powershell
cd "e:\final project"
# Stream held-out mock test images like a conveyor belt + real CPU/RAM metrics:
python edge/edge_runner.py --mode folder --interval 3

# Or capture from your laptop webcam:
python edge/edge_runner.py --mode webcam --interval 2
```

## Using a Real MVTec AD Dataset
Download a category (e.g. `bottle`) from MVTec AD into `ml/data/bottle/` and re-run without `--mock`:
```powershell
cd "e:\final project\ml"
python train.py --data-dir data --category bottle --backbone mobilevitv2_100 --epochs 20
python export_onnx.py --category bottle --backbone mobilevitv2_100 --benchmark-frames 60
```

## Notes for Laptop-Only Deployment
- **CPU-only mode:** Runs PyTorch CPU and ONNX Runtime (`CPUExecutionProvider`) with FP32 and dynamic INT8 quantization. TensorRT and Jetson/Raspberry Pi hardware targets from the design report are deferred as future hardware deployment options.
- **No fabricated metrics:** All AUROC, F1, latency, FPS, model size, CPU, and RAM values displayed in the dashboard come from actual runs on this laptop. Windows does not expose CPU temperature via `psutil`, so temperature is honestly displayed as `N/A`.
