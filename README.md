# MAKERSPACE LANGUAGE MODEL (MLM)

**A local-first AI image detection application powered by machine learning.**

**MAKERSPACE LANGUAGE MODEL (MLM)** (`mlm-v2.0-cal`) is a self-hosted web application built with **FastAPI**, **PyTorch**, and **Hugging Face Transformers**. It analyzes 1–3 uploaded images locally on your CPU or NVIDIA GPU and reports calibrated AI-generation likelihood estimates inside a restrained Vice City–inspired interface.

---

## Introduction

Many single-model AI image detectors exhibit high false-negative rates on modern diffusion/autoregressive generators or misclassify non-photographic human media (artwork, memes, screenshots). Following an internal benchmark across 354 held-out evaluation images and 163 separate calibration images (documented in [eval/benchmark_report.md](eval/benchmark_report.md)), MLM combines two complementary vision architectures into a calibrated ensemble:

- [`abacusai/Smaug-AI-Image-Detector`](https://huggingface.co/abacusai/Smaug-AI-Image-Detector) — `EmbeddingGemma-2` vision encoder (439M parameters) evaluating three native-resolution `528×528` crops (`bfloat16` on CUDA, `float32` on CPU).
- [`bendavidsteel/openfake-swinv2-base`](https://huggingface.co/bendavidsteel/openfake-swinv2-base) — `SwinV2-Base` `256×256` classifier (87M parameters, `float32`).

On the held-out 354-image evaluation suite, the calibrated ensemble reached **96.9% accuracy**, **0.9946 ROC-AUC**, **0.0252 ECE**, **2.44% FNR**, and **3.68% FPR** (compared to 80.8% accuracy and 0.1554 ECE for the earlier single-model `TensorFold/detectra-v1` baseline).

---

## Features

- **100% Local On-Device Inference:** Runs entirely on localhost with zero external detection APIs, no cloud uploads, no database, and no user accounts.
- **Calibrated Dual-Architecture Ensemble (`mlm-v2.0-cal`):** Combines Platt-calibrated logits from `Smaug-AI-Image-Detector` and `OpenFake-SwinV2`.
- **Native-Resolution Pixel Handling:** Preserves native resolution with EXIF orientation correction and a 40-megapixel decompression-bomb limit.
- **Inter-Model Disagreement & Reliability:** Flags `HIGH`, `MODERATE`, or `LOW` reliability and raises an explicit warning whenever the two detectors disagree materially.
- **Automatic Hardware Acceleration:** Uses CUDA automatically when available and falls back gracefully to CPU execution.
- **Zero-Build Frontend:** Single-file HTML5, CSS, inline SVG, and vanilla JavaScript UI in `frontend/index.html` with drag-and-drop, 1–3 image batching, live hardware telemetry, and voluntary UPI developer support.

---

## Technology Stack

- **Backend:** Python 3.10+, FastAPI, Uvicorn, `python-multipart`
- **ML & Imaging:** PyTorch, Torchvision, Hugging Face `transformers`, `huggingface_hub`, `safetensors`, Pillow
- **Frontend:** HTML5, CSS3, Vanilla JavaScript, Inline SVG (no Node/npm build step)

---

## Installation

### Prerequisites

- Python **3.10+** (tested on Python 3.12)
- Internet access on **first startup** to download ~1.17 GB of Hugging Face weights into `~/.cache/huggingface/hub/`
- Optional: NVIDIA GPU with CUDA-compatible PyTorch (~1.4 GB VRAM required for CUDA inference)

### Setup

```bash
git clone <repository-url>
cd makerspace-language-model

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### CUDA Verification (Optional)

Ensure your installed PyTorch wheel matches your local NVIDIA CUDA environment before running on GPU:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
```

---

## Running the Application

Start the FastAPI server from the repository root:

```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Then open in your browser:

```text
http://127.0.0.1:8000
```

On first launch, `backend/main.py` downloads and caches `abacusai/Smaug-AI-Image-Detector` and `bendavidsteel/openfake-swinv2-base` in your local Hugging Face cache. Subsequent startups load from local cache.

---

## Model Information & Verdict Thresholds

`backend/main.py` loads both models once during FastAPI `lifespan` startup, runs them sequentially inside `torch.inference_mode()` with `torch.cuda.synchronize()` timing on CUDA, and combines their logits with calibration parameters fitted on the separate 163-image calibration split:

- **Score Tiers:**
  - `>= 75%`: `LIKELY AI-GENERATED`
  - `40% – 74.99%`: `UNCERTAIN / MIXED`
  - `< 40%`: `LIKELY REAL / HUMAN`
- **Reliability Indicator:**
  - `HIGH`: `>= 85%` or `<= 15%` without inter-model disagreement
  - `MODERATE`: `65% – 84.99%` or `15.01% – 35%` (or moderate inter-model divergence)
  - `LOW`: mid-band scores (`35.01% – 64.99%`) or strong inter-model disagreement (`|Δp| >= 0.45`)

---

## API Endpoints

### `GET /`

Serves `frontend/index.html`.

### `GET /api/health`

Returns service health, active device (`cuda` or `cpu`), model identifiers, and load state:

```json
{
  "status": "online",
  "model": "Smaug-AI-Image-Detector + OpenFake-SwinV2",
  "detector_version": "mlm-v2.0-cal",
  "models": [
    "abacusai/Smaug-AI-Image-Detector",
    "bendavidsteel/openfake-swinv2-base"
  ],
  "device": "cuda",
  "model_loaded": true
}
```

### `POST /api/detect`

Accepts `multipart/form-data` with **1 to 3** images (`PNG`, `JPG`, `JPEG`, `WEBP`; max 10 MB per image) under `files` (also accepts `images`, `file`, or `image`):

```json
{
  "device_used": "cuda",
  "detector_name": "Smaug-AI-Image-Detector + OpenFake-SwinV2",
  "detector_version": "mlm-v2.0-cal",
  "inference_time_ms": 456.3,
  "results": [
    {
      "filename": "image01.jpg",
      "ai_percentage": 98.42,
      "verdict": "LIKELY AI-GENERATED",
      "confidence": "HIGH",
      "reliability": "HIGH",
      "inference_time_ms": 456.3,
      "model_disagreement": false,
      "disagreement_warning": null,
      "model_breakdown": {
        "smaug_ai_percentage": 96.81,
        "swinv2_ai_percentage": 99.14
      }
    }
  ]
}
```

---

## Project Structure

```text
makerspace-language-model/
├── backend/
│   ├── __init__.py
│   └── main.py                 # FastAPI app, lifespan model loader, validation & inference
├── frontend/
│   └── index.html              # Self-contained UI (HTML5 + CSS + Vanilla JS)
├── eval/
│   ├── build_dataset.py        # Disjoint calibration & evaluation dataset builder
│   ├── metrics.py              # ROC-AUC, ECE, Brier score, confusion matrix metrics
│   ├── model_runners.py        # Benchmark runner wrappers
│   ├── run_benchmark.py        # Benchmark, calibration & ensemble evaluation script
│   ├── benchmark_results.json  # Measured JSON benchmark metrics
│   └── benchmark_report.md     # Markdown summary of benchmark & calibration runs
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Privacy

- All image validation, decoding, and neural network inference execute locally on your machine.
- Uploaded image bytes are processed strictly in memory and closed immediately after each request; MLM does not write uploaded images to disk, maintain a database, or transmit user images to external services.
- Note that the voluntary `SUPPORT VIA UPI` link opens a standard `upi://pay?...` URI handled by your local operating system or mobile UPI app; no payment processing or tracking exists in the application backend.

---

## Known Limitations

- **Probabilistic Estimate Only:** Scores reflect statistical calibration on the evaluation suite and are **not definitive forensic proof** of AI generation or human authorship.
- **Adversarial Edits & Unseen Generators:** Novel generative models, heavy re-compression, screenshots of screenshots, or localized inpainting inside real photographs can degrade accuracy.
- **CPU Inference Latency:** Without CUDA, scanning takes roughly ~10 seconds per image due to `Smaug`'s three `528×528` native-resolution passes (versus ~456 ms/image on an RTX 3050 GPU).
- **Input Limits:** Maximum 3 images per batch, 10 MB per image, and 40 megapixels max resolution.
- **Upstream Model Licenses:** Upstream weights retain their respective licenses (`abacusai/Smaug-AI-Image-Detector`: Apache-2.0; `bendavidsteel/openfake-swinv2-base`: CC-BY-NC-4.0 non-commercial).

---

## Contributing

Contributions are welcome:

1. Fork the repository and create a feature branch from `main`.
2. Keep dependencies minimal and preserve local-first execution (no external cloud inference or heavy frontend build chains).
3. Do not commit local datasets (`eval/data/`), model weights (`*.safetensors`, `*.onnx`), `.env` files, or `__pycache__/` artifacts.
4. Test API startup, `/api/health`, `/api/detect`, and frontend flows locally before opening a pull request.

---

## License

No repository-level `LICENSE` file is currently present in this repository. Before redistributing or using the system commercially, review the upstream model licenses (`abacusai/Smaug-AI-Image-Detector` is licensed under Apache-2.0; `bendavidsteel/openfake-swinv2-base` is licensed under CC-BY-NC-4.0).

---

### Support the Developer

MLM is an independent project. If this project has been useful to you, you can support its continued development.

UPI ID: `aditeyahubhai@fam`

- [Support via UPI](upi://pay?pa=aditeyahubhai%40fam&pn=Support%20MLM%20Developer&cu=INR)

If your desktop browser cannot open `upi://` links directly, copy `aditeyahubhai@fam` into any UPI app.
