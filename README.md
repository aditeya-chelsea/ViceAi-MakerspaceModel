<div align="center">

<h1>MAKERSPACE LANGUAGE MODEL</h1>
<h3>Local-first AI Image Detection Laboratory</h3>

<p>
  An experimental, privacy-focused AI image detection application powered by machine learning.<br>
  Analyze images locally and explore their AI-generated likelihood.
</p>

<p>
  <a href="https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel/actions/workflows/tests.yml">
    <img src="https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel/actions/workflows/tests.yml/badge.svg" alt="TESTED &amp; WORKING">
  </a>
  <a href="https://www.python.org/">
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.10+">
  </a>
  <a href="https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel">
    <img src="https://img.shields.io/badge/Visibility-Public-6E40C9?style=flat&logo=github&logoColor=white" alt="Repository Visibility">
  </a>
  <a href="https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel">
    <img src="https://img.shields.io/badge/Open%20Source-Local--First-FF007F?style=flat" alt="Open Source">
  </a>
  <a href="https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel/commits/main">
    <img src="https://img.shields.io/github/last-commit/aditeya-chelsea/ViceAi-MakerspaceModel?style=flat&color=00B4D8" alt="GitHub Last Commit">
  </a>
</p>

<p>
  <img src="https://img.shields.io/github/languages/top/aditeya-chelsea/ViceAi-MakerspaceModel?style=flat&color=3776AB" alt="Primary Language">
  <img src="https://img.shields.io/github/languages/count/aditeya-chelsea/ViceAi-MakerspaceModel?style=flat&color=FF4DA6" alt="Total Languages">
  <img src="https://img.shields.io/github/repo-size/aditeya-chelsea/ViceAi-MakerspaceModel?style=flat&color=8A2BE2" alt="Repository Size">
  <a href="https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel/stargazers">
    <img src="https://img.shields.io/github/stars/aditeya-chelsea/ViceAi-MakerspaceModel?style=flat&color=FF8C00" alt="GitHub Stars">
  </a>
  <a href="https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel/network/members">
    <img src="https://img.shields.io/github/forks/aditeya-chelsea/ViceAi-MakerspaceModel?style=flat&color=00B4D8" alt="GitHub Forks">
  </a>
  <a href="https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel/issues">
    <img src="https://img.shields.io/github/issues/aditeya-chelsea/ViceAi-MakerspaceModel?style=flat&color=FF007F" alt="GitHub Issues">
  </a>
</p>

</div>

---

## Overview

**MAKERSPACE LANGUAGE MODEL (MLM)** (`mlm-v2.0-cal`) is a self-hosted web application built with FastAPI, PyTorch, and Hugging Face Transformers. Instead of sending images to external detection APIs, MLM runs a calibrated dual-architecture ensemble directly on your machine:

- [`abacusai/Smaug-AI-Image-Detector`](https://huggingface.co/abacusai/Smaug-AI-Image-Detector) — `EmbeddingGemma-2` vision backbone with dense projection head evaluating three native-resolution `528×528` crops.
- [`bendavidsteel/openfake-swinv2-base`](https://huggingface.co/bendavidsteel/openfake-swinv2-base) — `SwinV2-Base` classifier evaluating global spatial and frequency artifacts.

Calibration parameters and evaluation benchmarks across 163 calibration images and 354 held-out evaluation images are recorded in [eval/benchmark_report.md](eval/benchmark_report.md).

---

## Built With

<div align="center">

<a href="https://skillicons.dev">
  <img src="https://skillicons.dev/icons?i=python,fastapi,pytorch,html,css,js,git,github" alt="Python, FastAPI, PyTorch, HTML5, CSS3, JavaScript, Git, GitHub">
</a>

<br><br>

<img src="https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=000000" alt="Hugging Face Transformers">
<img src="https://img.shields.io/badge/Torchvision-Vision%20Ops-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="Torchvision">
<img src="https://img.shields.io/badge/Pillow-Image%20Processing-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Pillow">
<img src="https://img.shields.io/badge/Uvicorn-ASGI%20Server-499848?style=for-the-badge&logo=fastapi&logoColor=white" alt="Uvicorn">

</div>

---

## Features

| Feature | Implementation |
| :--- | :--- |
| **Local-first AI detection** | Runs completely on `127.0.0.1` with zero external inference APIs, databases, or accounts. |
| **Batch analysis (1–3 images)** | Accepts 1 to 3 `PNG`, `JPG`, `JPEG`, or `WEBP` files per scan (max 10 MB per image, 40 MP pixel cap). |
| **Hugging Face integration** | Loads `abacusai/Smaug-AI-Image-Detector` and `bendavidsteel/openfake-swinv2-base` once at startup via FastAPI lifespan. |
| **CUDA with CPU fallback** | Uses CUDA (`bfloat16` + `float32`) with synchronized kernel timing when available and falls back to `float32` CPU execution. |
| **Inter-model reliability** | Outputs calibrated AI likelihood, verdict tier, reliability score, per-model breakdown, and divergence alerts. |
| **Drag-and-drop Vice City UI** | Zero-build single-file `frontend/index.html` with previews, individual removal, loading state, reset, and responsive layout. |

---

## Screenshots

No project screenshots are committed yet. Add captured UI images under `docs/screenshots/` and link them below:

| View | Planned Asset Path | Notes |
| :--- | :--- | :--- |
| **Main Dashboard** | `docs/screenshots/dashboard.png` | Hero header, live `/api/health` telemetry, and Vice City dropzone |
| **Image Upload Interface** | `docs/screenshots/upload-queue.png` | Drag-and-drop zone with 1–3 queued image preview cards |
| **Detection Results** | `docs/screenshots/detection-report.png` | Result cards with probability meters, verdicts, and model breakdown |
| **Mobile Layout** | `docs/screenshots/mobile-view.png` | Responsive single-column layout (`<= 580px`) |

---

## How It Works

```mermaid
flowchart LR
    A["Image Upload (1-3 Files)"] --> B["Validation (Size, MIME, 40 MP Guard)"]
    B --> C["Preprocessing (EXIF Transpose & RGB)"]
    C --> D["Model Inference (Smaug 3-Crop + SwinV2)"]
    D --> E["Probability Extraction (Platt Calibration & Fusion)"]
    E --> F["Detection Result (Verdict, Reliability & Breakdown)"]
```

1. **Image Upload:** Users drop or select 1–3 images in the browser; `FormData` sends them to `POST /api/detect`.
2. **Validation:** The backend streams each upload up to `10 MB`, enforces `.png`/`.jpg`/`.jpeg`/`.webp`, and guards against corrupted streams or decompression bombs (`> 40 MP`).
3. **Preprocessing:** Images are verified, EXIF-transposed, and converted to `RGB` while preserving native resolution.
4. **Model Inference:** Inside `torch.inference_mode()`, `Smaug-AI-Image-Detector` evaluates three `528×528` crops and `OpenFake-SwinV2` evaluates the image sequentially.
5. **Probability Extraction:** Raw logits are combined with calibrated ensemble weights and mapped through a sigmoid function into a `0–100%` AI likelihood alongside per-model calibrated scores.
6. **Detection Result:** Responses classify images into `LIKELY AI-GENERATED` (`>= 75%`), `UNCERTAIN / MIXED` (`40%–74.99%`), or `LIKELY REAL / HUMAN` (`< 40%`), with `HIGH`/`MODERATE`/`LOW` reliability and disagreement flags.

---

## Installation

### Prerequisites

- **Python 3.10+** (tested on Python 3.12)
- Internet access on **first launch** to download ~1.17 GB of Hugging Face weights into your local Hugging Face cache (`~/.cache/huggingface/hub/`)
- Optional: NVIDIA GPU (~1.4 GB VRAM recommended for CUDA inference)

### Linux / macOS

```bash
git clone https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel.git
cd ViceAi-MakerspaceModel

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### Windows (PowerShell)

```powershell
git clone https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel.git
cd ViceAi-MakerspaceModel

python -m venv .venv
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Open your browser to:

```text
http://127.0.0.1:8000
```

> **First-Time Model Download:** On initial startup, `backend/main.py` downloads and caches `abacusai/Smaug-AI-Image-Detector` and `bendavidsteel/openfake-swinv2-base` locally. Subsequent launches reuse the local Hugging Face cache.
>
> **CUDA Note:** Installing `torch` from PyPI may default to CPU wheels on some systems (especially Windows). Verify GPU availability with:
> ```bash
> python -c "import torch; print(torch.cuda.is_available(), torch.__version__)"
> ```
> If `False` on an NVIDIA machine, install a PyTorch build matching your CUDA driver from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## API Documentation

### `GET /`

Serves the self-contained web interface from `frontend/index.html`.

### `GET /api/health`

Returns service status, active ensemble metadata, hardware device (`cuda` or `cpu`), and model load state:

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

Accepts `multipart/form-data` containing **1 to 3** images under field `files` (also accepts `images`, `file`, or `image`).

**Example request:**

```bash
curl -X POST http://127.0.0.1:8000/api/detect \
  -F "files=@sample.png"
```

**Example response (`200 OK`):**

```json
{
  "device_used": "cuda",
  "detector_name": "Smaug-AI-Image-Detector + OpenFake-SwinV2",
  "detector_version": "mlm-v2.0-cal",
  "inference_time_ms": 456.3,
  "results": [
    {
      "filename": "sample.png",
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

Validation errors (empty batch, `> 3` files, unsupported format, or corrupted pixels) return `400 Bad Request`; per-image files over `10 MB` or batches over `32 MB` return `413 Payload Too Large`; uninitialized models return `503 Service Unavailable`.

---

## Project Structure

```text
ViceAi-MakerspaceModel/
├── .github/
│   └── workflows/
│       └── tests.yml           # CI checks (imports, frontend JS syntax, mocked API tests)
├── backend/
│   ├── __init__.py
│   └── main.py                 # FastAPI app, lifespan model loader, validation & inference
├── frontend/
│   └── index.html              # Self-contained Vice City UI (HTML5 + CSS3 + Vanilla JS)
├── eval/
│   ├── build_dataset.py        # Disjoint calibration & evaluation dataset builder
│   ├── metrics.py              # ROC-AUC, ECE, Brier score, confusion matrix helpers
│   ├── model_runners.py        # Evaluation runner classes
│   ├── run_benchmark.py        # Benchmark & calibration script
│   ├── benchmark_results.json  # Measured benchmark output JSON
│   └── benchmark_report.md     # Markdown evaluation summary
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Privacy and Limitations

- **Local Processing:** Uploaded images are processed strictly on your machine with zero external detection APIs or telemetry.
- **No Persistent Storage:** Uploads are decoded in memory (`BytesIO`) and released immediately after inference; nothing is saved to disk or stored in a database.
- **Statistical Estimates Only:** AI likelihood percentages are probabilistic scores calibrated on benchmark data and **not definitive proof** of image origin.
- **False Positives & False Negatives:** Heavy compression, aggressive post-processing, partial AI inpainting, or newly released generators outside the training distribution can cause misclassifications.
- **CPU Latency:** Running without CUDA takes roughly ~10 seconds per image due to `Smaug`'s three `528×528` crop passes (versus ~456 ms/image measured on an RTX 3050 GPU).

---

## Support the Developer

MLM is an independent project. If you find it useful, consider supporting its continued development.

- **UPI ID (copyable plain text):** `aditeyahubhai@fam`
- **Payment Link:** [Support via UPI (`upi://pay`)](upi://pay?pa=aditeyahubhai%40fam&pn=Support%20MLM%20Developer&cu=INR)

```text
aditeyahubhai@fam
```

> Desktop browsers often cannot open `upi://` intents directly; copy `aditeyahubhai@fam` into any UPI app on mobile.

---

## Contributing & Reporting Bugs

Contributions are welcome!

1. Fork [aditeya-chelsea/ViceAi-MakerspaceModel](https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel) and create a branch from `main`.
2. Keep dependencies minimal and preserve local-first execution without adding datasets or model weights to commits.
3. Open a pull request with a clear description of your change and local verification results.

**Reporting Bugs:** Open an issue on [GitHub Issues](https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel/issues) with your OS, Python version, `torch.cuda.is_available()` output, traceback/error text, and reproduction steps.

### License & Attribution

- **License:** No repository-level `LICENSE` file is currently included in this repository. Upstream model weights retain their respective licenses (`abacusai/Smaug-AI-Image-Detector`: Apache-2.0; `bendavidsteel/openfake-swinv2-base`: CC-BY-NC-4.0 non-commercial).
- **Developer:** [Aditeya-Chelsea](https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel)
- **Repository:** [https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel](https://github.com/aditeya-chelsea/ViceAi-MakerspaceModel)

---

<p align="center">
  <em>Built with curiosity, code and a little Vice City energy.</em>
</p>
