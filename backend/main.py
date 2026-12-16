"""FastAPI backend for Makerspace Language Model (MLM) AI image detection."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import io
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from huggingface_hub import snapshot_download
from PIL import Image, ImageOps, UnidentifiedImageError
from safetensors.torch import load_file as load_safetensors
import torch
import torch.nn.functional as F
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForImageClassification,
    AutoProcessor,
)

logger = logging.getLogger("mlm.backend")

DETECTOR_NAME = "Smaug-AI-Image-Detector + OpenFake-SwinV2"
DETECTOR_VERSION = "mlm-v2.0-cal"
SMAUG_MODEL_ID = "abacusai/Smaug-AI-Image-Detector"
SWINV2_MODEL_ID = "bendavidsteel/openfake-swinv2-base"

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_INDEX = BASE_DIR / "frontend" / "index.html"

MAX_BATCH_SIZE = 3
MAX_FILE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB per image
MAX_REQUEST_SIZE_BYTES = MAX_BATCH_SIZE * MAX_FILE_SIZE_BYTES + 2 * 1024 * 1024
MAX_IMAGE_PIXELS = 40_000_000  # Decompression-bomb guard (~40 MP)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
ALLOWED_PIL_FORMATS = {"PNG", "JPEG", "WEBP"}

# Smaug native-resolution crop constants matching training configuration
SMAUG_CROP_SIZE = 528
SMAUG_SIDE_SIZE = 576
SMAUG_SOFT_TOKENS = 140
SMAUG_CROPS = 3

# Calibration and ensemble parameters fitted strictly on the separate 163-image
# calibration dataset (eval/data/calibration/manifest.jsonl) and verified on the
# independent 354-image evaluation dataset (eval/benchmark_report.md).
ENSEMBLE_WEIGHT_SMAUG = 0.2686
ENSEMBLE_WEIGHT_SWINV2 = 0.4694
ENSEMBLE_BIAS = -0.0672

SMAUG_PLATT_A = 0.6284
SMAUG_PLATT_B = 0.3267

SWINV2_PLATT_A = 0.6960
SWINV2_PLATT_B = -0.7550

DISAGREEMENT_DELTA_THRESHOLD = 0.35
DISAGREEMENT_OPPOSITE_DELTA = 0.20

# Prevent Pillow from decoding oversized pixel buffers before our explicit check.
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


@dataclass
class DetectorState:
    """Holds cached dual-detector artifacts and hardware configuration for app lifespan."""

    detector_name: str
    detector_version: str
    device: torch.device
    smaug_processor: Any = None
    smaug_backbone: Any = None
    smaug_dense_weight: torch.Tensor | None = None
    smaug_dense_bias: torch.Tensor | None = None
    swinv2_processor: Any = None
    swinv2_model: Any = None
    model_loaded: bool = False
    load_error: str | None = None
    inference_lock: threading.Lock = field(default_factory=threading.Lock)


def _sigmoid(val: float) -> float:
    clamped = max(-40.0, min(40.0, val))
    return 1.0 / (1.0 + math.exp(-clamped))


def _build_smaug_views(image: Image.Image, crops: int = SMAUG_CROPS) -> list[Image.Image]:
    """Generate native-resolution 528x528 crops after shortest-edge 576px normalization."""
    w, h = image.size
    work = image
    if min(w, h) > SMAUG_SIDE_SIZE:
        scale = SMAUG_SIDE_SIZE / min(w, h)
        work = image.resize((round(w * scale), round(h * scale)), Image.Resampling.LANCZOS)
    elif min(w, h) < SMAUG_CROP_SIZE:
        scale = SMAUG_CROP_SIZE / min(w, h)
        work = image.resize((math.ceil(w * scale), math.ceil(h * scale)), Image.Resampling.BICUBIC)

    ww, wh = work.size
    cx, cy = (ww - SMAUG_CROP_SIZE) // 2, (wh - SMAUG_CROP_SIZE) // 2
    if crops == 1:
        return [work.crop((cx, cy, cx + SMAUG_CROP_SIZE, cy + SMAUG_CROP_SIZE))]
    if ww >= wh:
        return [
            work.crop((x, cy, x + SMAUG_CROP_SIZE, cy + SMAUG_CROP_SIZE))
            for x in (0, cx, ww - SMAUG_CROP_SIZE)
        ]
    return [
        work.crop((cx, y, cx + SMAUG_CROP_SIZE, y + SMAUG_CROP_SIZE))
        for y in (0, cy, wh - SMAUG_CROP_SIZE)
    ]


def load_ensemble_models(state: DetectorState) -> None:
    """Download/load Smaug and OpenFake-SwinV2 once onto the active hardware device."""
    device = state.device
    smaug_dir = Path(snapshot_download(SMAUG_MODEL_ID))
    swinv2_dir = Path(snapshot_download(SWINV2_MODEL_ID))

    # Smaug uses bfloat16 on CUDA (Ampere+ / ~885 MB) and float32 on CPU (unstable in fp16).
    smaug_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    smaug_processor = AutoProcessor.from_pretrained(smaug_dir)
    if hasattr(smaug_processor, "image_processor"):
        smaug_processor.image_processor.max_soft_tokens = SMAUG_SOFT_TOKENS
        smaug_processor.image_processor.image_seq_length = SMAUG_SOFT_TOKENS
    if hasattr(smaug_processor, "image_seq_length"):
        smaug_processor.image_seq_length = SMAUG_SOFT_TOKENS

    smaug_backbone = AutoModel.from_pretrained(
        smaug_dir,
        dtype=smaug_dtype,
        audio_config=None,
    ).to(device)
    smaug_backbone.eval()

    dense_state = load_safetensors(str(smaug_dir / "3_Dense" / "model.safetensors"), device="cpu")
    dense_weight = dense_state["linear.weight"].float().to(device)
    dense_bias = dense_state["linear.bias"].float().to(device)

    swinv2_processor = AutoImageProcessor.from_pretrained(swinv2_dir)
    swinv2_model = AutoModelForImageClassification.from_pretrained(swinv2_dir).to(device)
    swinv2_model.eval()

    # Verify SwinV2 class mapping explicitly rather than assuming label index 1.
    id2label = {int(k): str(v).lower() for k, v in (swinv2_model.config.id2label or {}).items()}
    if id2label.get(0) not in ("real", "human") or id2label.get(1) not in ("fake", "ai", "ai-generated"):
        raise ValueError(f"Unexpected SwinV2 id2label mapping: {swinv2_model.config.id2label}")

    state.smaug_processor = smaug_processor
    state.smaug_backbone = smaug_backbone
    state.smaug_dense_weight = dense_weight
    state.smaug_dense_bias = dense_bias
    state.swinv2_processor = swinv2_processor
    state.swinv2_model = swinv2_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize and cache both calibrated ensemble detectors once at startup."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = DetectorState(
        detector_name=DETECTOR_NAME,
        detector_version=DETECTOR_VERSION,
        device=device,
    )

    try:
        load_ensemble_models(state)
        state.model_loaded = True
        logger.info("Loaded %s (%s) on device=%s", DETECTOR_NAME, DETECTOR_VERSION, device.type)
    except Exception as exc:
        state.load_error = f"Failed to load detection models: {exc}"
        logger.exception(state.load_error)

    app.state.detector = state
    yield

    state.smaug_backbone = None
    state.smaug_processor = None
    state.smaug_dense_weight = None
    state.smaug_dense_bias = None
    state.swinv2_model = None
    state.swinv2_processor = None
    state.model_loaded = False
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


app = FastAPI(
    title="Makerspace Language Model (MLM)",
    description="Local-first Calibrated AI Image Detection System | Vice City Edition",
    lifespan=lifespan,
)


def classify_verdict(ai_percentage: float) -> str:
    """Map calibrated AI percentage to the verdict tier."""
    if ai_percentage >= 75.0:
        return "LIKELY AI-GENERATED"
    if ai_percentage >= 40.0:
        return "UNCERTAIN / MIXED"
    return "LIKELY REAL / HUMAN"


def assess_reliability(
    ai_percentage: float,
    smaug_prob: float,
    swinv2_prob: float,
) -> tuple[str, bool, str | None]:
    """Assess score decisiveness and inter-model agreement between the two architectures."""
    delta = abs(smaug_prob - swinv2_prob)
    opposite_sides = (smaug_prob >= 0.5) != (swinv2_prob >= 0.5)
    disagree = (delta >= DISAGREEMENT_DELTA_THRESHOLD) or (
        opposite_sides and delta >= DISAGREEMENT_OPPOSITE_DELTA
    )

    warning_msg: str | None = None
    if disagree:
        warning_msg = (
            f"Detectors disagree (Smaug: {round(smaug_prob * 100, 1)}% vs "
            f"OpenFake-SwinV2: {round(swinv2_prob * 100, 1)}%)."
        )
        reliability = "LOW" if delta >= 0.45 else "MODERATE"
        return reliability, True, warning_msg

    if ai_percentage >= 85.0 or ai_percentage <= 15.0:
        return "HIGH", False, None
    if ai_percentage >= 65.0 or ai_percentage <= 35.0:
        return "MODERATE", False, None
    return "LOW", False, None


async def _read_upload_bounded(upload: UploadFile, filename: str) -> bytes:
    """Read an uploaded file stream incrementally while enforcing MAX_FILE_SIZE_BYTES."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 256 * 1024

    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_FILE_SIZE_BYTES:
            limit_mb = MAX_FILE_SIZE_BYTES // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"File '{filename}' exceeds the {limit_mb} MB per-image limit.",
            )
        chunks.append(chunk)

    if total == 0:
        raise HTTPException(status_code=400, detail=f"File '{filename}' is empty.")

    return b"".join(chunks)


def _decode_and_prepare_image(raw_bytes: bytes, filename: str) -> Image.Image:
    """Validate, safely decode, normalize EXIF orientation, and preserve native pixels."""
    ext = Path(filename).suffix.lower()
    if ext and ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file extension for '{filename}'. "
                "Accepted formats: PNG, JPG, JPEG, WEBP."
            ),
        )

    buf = io.BytesIO(raw_bytes)
    try:
        with Image.open(buf) as probe:
            if probe.format not in ALLOWED_PIL_FORMATS:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Unsupported image format for '{filename}' ({probe.format}). "
                        "Accepted formats: PNG, JPG, JPEG, WEBP."
                    ),
                )
            width, height = probe.size
            if width <= 0 or height <= 0:
                raise HTTPException(
                    status_code=400,
                    detail=f"Image '{filename}' has invalid dimensions.",
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise HTTPException(
                    status_code=400,
                    detail=f"Image '{filename}' exceeds maximum allowed pixel resolution.",
                )
            probe.verify()

        buf.seek(0)
        with Image.open(buf) as decoded:
            transposed = ImageOps.exif_transpose(decoded)
            try:
                # Preserve native pixels without premature thumbnail double-resampling.
                return transposed.convert("RGB")
            finally:
                if transposed is not decoded:
                    transposed.close()
    except HTTPException:
        raise
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Image '{filename}' rejected by decompression-bomb guard.",
        ) from exc
    except UnidentifiedImageError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Corrupted or unreadable image '{filename}': unrecognized or damaged image file.",
        ) from exc
    except (OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Corrupted or unreadable image '{filename}': {exc}",
        ) from exc
    finally:
        buf.close()


def _infer_single_image(state: DetectorState, image: Image.Image) -> tuple[float, float]:
    """Run Smaug (3-crop) and OpenFake-SwinV2 sequentially on one image, returning raw logits."""
    device = state.device

    # 1. Smaug-AI-Image-Detector (3 native-resolution 528x528 crops)
    views = _build_smaug_views(image, crops=SMAUG_CROPS)
    smaug_inputs = state.smaug_processor(images=views, return_tensors="pt", padding=True)
    smaug_inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in smaug_inputs.items()
    }
    smaug_out = state.smaug_backbone(**smaug_inputs)
    token_embs = smaug_out.last_hidden_state.float()
    attn_mask = smaug_inputs["attention_mask"].unsqueeze(-1).float()
    pooled = (token_embs * attn_mask).sum(dim=1) / attn_mask.sum(dim=1).clamp(min=1e-9)
    normed = F.normalize(pooled, p=2, dim=1)
    smaug_crop_logits = F.linear(
        normed, state.smaug_dense_weight, state.smaug_dense_bias
    ).squeeze(-1)
    smaug_logit = float(smaug_crop_logits.mean().item())

    # 2. OpenFake-SwinV2-base (2-class head -> fake - real logit margin)
    swin_inputs = state.swinv2_processor(images=image, return_tensors="pt")
    swin_inputs = {
        k: v.to(device) if isinstance(v, torch.Tensor) else v
        for k, v in swin_inputs.items()
    }
    swin_logits = state.swinv2_model(**swin_inputs).logits.float().squeeze(0)
    swinv2_margin = float((swin_logits[1] - swin_logits[0]).item())

    return smaug_logit, swinv2_margin


def _run_sequential_inference(
    state: DetectorState,
    items: list[tuple[str, Image.Image]],
) -> tuple[list[dict[str, Any]], float]:
    """Run calibrated dual-model inference sequentially with accurate GPU/CPU timing."""
    results: list[dict[str, Any]] = []
    device = state.device

    with state.inference_lock:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        batch_start = time.perf_counter()

        try:
            with torch.inference_mode():
                for filename, image in items:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    item_start = time.perf_counter()

                    smaug_logit, swinv2_margin = _infer_single_image(state, image)

                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    item_ms = round((time.perf_counter() - item_start) * 1000.0, 1)

                    ens_logit = (
                        ENSEMBLE_WEIGHT_SMAUG * smaug_logit
                        + ENSEMBLE_WEIGHT_SWINV2 * swinv2_margin
                        + ENSEMBLE_BIAS
                    )
                    ai_prob = _sigmoid(ens_logit)
                    ai_pct = round(ai_prob * 100.0, 2)

                    smaug_cal_prob = _sigmoid(SMAUG_PLATT_A * smaug_logit + SMAUG_PLATT_B)
                    swinv2_cal_prob = _sigmoid(SWINV2_PLATT_A * swinv2_margin + SWINV2_PLATT_B)
                    reliability, has_disagreement, disagreement_msg = assess_reliability(
                        ai_pct, smaug_cal_prob, swinv2_cal_prob
                    )

                    results.append(
                        {
                            "filename": filename,
                            "ai_percentage": ai_pct,
                            "verdict": classify_verdict(ai_pct),
                            "confidence": reliability,
                            "reliability": reliability,
                            "inference_time_ms": item_ms,
                            "model_disagreement": has_disagreement,
                            "disagreement_warning": disagreement_msg,
                            "model_breakdown": {
                                "smaug_ai_percentage": round(smaug_cal_prob * 100.0, 2),
                                "swinv2_ai_percentage": round(swinv2_cal_prob * 100.0, 2),
                            },
                        }
                    )
        finally:
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        total_ms = round((time.perf_counter() - batch_start) * 1000.0, 1)

    return results, total_ms


async def _collect_uploaded_files(request: Request) -> tuple[Any, list[UploadFile]]:
    """Extract uploaded files from multipart form data under expected field names."""
    try:
        form = await request.form(max_files=10, max_fields=20)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid multipart form data: {exc}") from exc

    uploads: list[UploadFile] = []
    for field_name in ("files", "images", "file", "image"):
        for value in form.getlist(field_name):
            if hasattr(value, "read") and hasattr(value, "filename"):
                uploads.append(value)  # type: ignore[arg-type]
    if not uploads:
        for _, value in form.multi_items():
            if hasattr(value, "read") and hasattr(value, "filename"):
                uploads.append(value)  # type: ignore[arg-type]
    return form, uploads


def _sanitize_filename(raw_filename: str | None, fallback_index: int) -> str:
    """Return a safe basename without path traversal segments."""
    candidate = Path(raw_filename).name if raw_filename else ""
    if not candidate or candidate in {".", ".."}:
        return f"image_{fallback_index}.png"
    return candidate


@app.get("/")
async def serve_frontend() -> FileResponse:
    """Serve the self-contained Vice City frontend."""
    if not FRONTEND_INDEX.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(FRONTEND_INDEX)


@app.get("/api/health")
async def health_check(request: Request) -> dict[str, Any]:
    """Report model loading status, detector version, and active inference device."""
    state: DetectorState = request.app.state.detector
    payload: dict[str, Any] = {
        "status": "online",
        "model": state.detector_name,
        "detector_version": state.detector_version,
        "models": [SMAUG_MODEL_ID, SWINV2_MODEL_ID],
        "device": state.device.type,
        "model_loaded": state.model_loaded,
    }
    if state.load_error:
        payload["error"] = state.load_error
    return payload


@app.post("/api/detect")
async def detect_images(request: Request) -> dict[str, Any]:
    """Analyze 1-3 uploaded images locally and return calibrated AI probability estimates."""
    state: DetectorState = request.app.state.detector
    if not state.model_loaded or state.smaug_backbone is None or state.swinv2_model is None:
        raise HTTPException(
            status_code=503,
            detail=state.load_error or "Detection models are not loaded.",
        )

    content_length_raw = request.headers.get("content-length")
    if content_length_raw is not None:
        try:
            if int(content_length_raw) > MAX_REQUEST_SIZE_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail="Request payload exceeds maximum allowed batch size (32 MB).",
                )
        except ValueError:
            pass

    form, uploads = await _collect_uploaded_files(request)
    prepared_items: list[tuple[str, Image.Image]] = []
    try:
        if not uploads:
            raise HTTPException(
                status_code=400,
                detail="No images provided. Upload between 1 and 3 PNG, JPG, JPEG, or WEBP files.",
            )
        if len(uploads) > MAX_BATCH_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Batch limit exceeded: maximum {MAX_BATCH_SIZE} images allowed per scan.",
            )

        for idx, upload in enumerate(uploads, start=1):
            safe_name = _sanitize_filename(upload.filename, idx)
            raw_bytes = await _read_upload_bounded(upload, safe_name)
            rgb_image = _decode_and_prepare_image(raw_bytes, safe_name)
            prepared_items.append((safe_name, rgb_image))

        results, inference_time_ms = await asyncio.to_thread(
            _run_sequential_inference, state, prepared_items
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Inference failed")
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc
    finally:
        for _, img in prepared_items:
            img.close()
        for upload in uploads:
            await upload.close()
        await form.close()

    return {
        "device_used": state.device.type,
        "detector_name": state.detector_name,
        "detector_version": state.detector_version,
        "inference_time_ms": inference_time_ms,
        "results": results,
    }
