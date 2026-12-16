"""Local model runners for Phase 1-4 auditing and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
from PIL import Image, ImageOps
from safetensors.torch import load_file as load_safetensors
import torch
import torch.nn.functional as F
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForImageClassification,
    AutoProcessor,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from backend.main import load_detector_model  # noqa: E402


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_detectra_exact(img: Image.Image) -> np.ndarray:
    """Exact Detectra documented preprocessing: shortest edge -> 440 (bilinear, round), center-crop 384."""
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    w, h = rgb.size
    sc = 440.0 / min(w, h)
    nw, nh = max(384, round(w * sc)), max(384, round(h * sc))
    resized = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
    left = (nw - 384) // 2
    top = (nh - 384) // 2
    cropped = resized.crop((left, top, left + 384, top + 384))
    arr = np.asarray(cropped, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr.transpose(2, 0, 1)


@dataclass
class RunnerStats:
    name: str
    repo_id: str
    params: int
    disk_mb: float
    device: str
    peak_vram_mb: float


class DetectraRunner:
    """Runs TensorFold/detectra-v1 under either current thumbnail+ViTImageProcessor or exact spec."""

    def __init__(self, device: torch.device, exact_preproc: bool = False) -> None:
        self.device = device
        self.exact_preproc = exact_preproc
        self.name = "detectra_v1_exact" if exact_preproc else "detectra_v1_current"
        self.repo_id = "TensorFold/detectra-v1"

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        self.processor, self.model = load_detector_model(self.repo_id, device)
        st_path = Path(hf_hub_download(self.repo_id, "model.safetensors", local_files_only=True))
        self.disk_mb = round(st_path.stat().st_size / (1024 * 1024), 2)
        self.params = sum(p.numel() for p in self.model.parameters())
        self.peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )

    def predict_one(self, img: Image.Image) -> tuple[float, float, float]:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        with torch.inference_mode():
            if self.exact_preproc:
                chw = preprocess_detectra_exact(img)
                px = torch.from_numpy(chw).unsqueeze(0).to(self.device)
                logit = float(self.model(pixel_values=px).logits.squeeze().item())
            else:
                work = ImageOps.exif_transpose(img).convert("RGB")
                work.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
                inputs = self.processor(images=work, return_tensors="pt")
                inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
                logit = float(self.model(**inputs).logits.squeeze().item())

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            self.peak_vram_mb = max(
                self.peak_vram_mb,
                round(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024), 1),
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        prob = 1.0 / (1.0 + math.exp(-logit))
        return logit, prob, dt_ms


class OpenFakeSwinV2Runner:
    """Runs bendavidsteel/openfake-swinv2-base with documented temperature T=2.0 softmax."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.name = "openfake_swinv2"
        self.repo_id = "bendavidsteel/openfake-swinv2-base"

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        local_dir = Path(snapshot_download(self.repo_id))
        self.processor = AutoImageProcessor.from_pretrained(local_dir)
        self.model = AutoModelForImageClassification.from_pretrained(local_dir).to(device).eval()
        self.disk_mb = round(sum(f.stat().st_size for f in local_dir.glob("*.safetensors")) / (1024 * 1024), 2)
        self.params = sum(p.numel() for p in self.model.parameters())
        self.peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )

    def predict_one(self, img: Image.Image) -> tuple[float, float, float]:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        rgb = ImageOps.exif_transpose(img).convert("RGB")
        with torch.inference_mode():
            inputs = self.processor(images=rgb, return_tensors="pt")
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            logits = self.model(**inputs).logits.float().squeeze(0)
            # Logit margin (fake - real) matches binary sigmoid when scaled by T=2.0
            raw_margin = float((logits[1] - logits[0]).item())
            prob_fake = float((logits / 2.0).softmax(dim=-1)[1].item())

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            self.peak_vram_mb = max(
                self.peak_vram_mb,
                round(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024), 1),
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return raw_margin, prob_fake, dt_ms


def _smaug_views(img: Image.Image, crops: int = 3) -> list[Image.Image]:
    """Exact native-resolution cropping strategy from Smaug-AI-Image-Detector."""
    crop_sz, side_sz = 528, 576
    rgb = ImageOps.exif_transpose(img).convert("RGB")
    w, h = rgb.size
    if min(w, h) > side_sz:
        sc = side_sz / min(w, h)
        rgb = rgb.resize((round(w * sc), round(h * sc)), Image.Resampling.LANCZOS)
    elif min(w, h) < crop_sz:
        sc = crop_sz / min(w, h)
        rgb = rgb.resize((math.ceil(w * sc), math.ceil(h * sc)), Image.Resampling.BICUBIC)
    w, h = rgb.size
    cx, cy = (w - crop_sz) // 2, (h - crop_sz) // 2
    if crops == 1:
        return [rgb.crop((cx, cy, cx + crop_sz, cy + crop_sz))]
    if w >= h:
        return [rgb.crop((x, cy, x + crop_sz, cy + crop_sz)) for x in (0, cx, w - crop_sz)]
    return [rgb.crop((cx, y, cx + crop_sz, y + crop_sz)) for y in (0, cy, h - crop_sz)]


class SmaugRunner:
    """Pure-transformers runner for abacusai/Smaug-AI-Image-Detector (EmbeddingGemma2 + Dense)."""

    def __init__(self, device: torch.device, crops: int = 3) -> None:
        self.device = device
        self.crops = crops
        self.name = f"smaug_{crops}crop"
        self.repo_id = "abacusai/Smaug-AI-Image-Detector"

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        local_dir = Path(snapshot_download(self.repo_id))
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

        self.processor = AutoProcessor.from_pretrained(local_dir)
        if hasattr(self.processor, "image_processor"):
            self.processor.image_processor.max_soft_tokens = 140
            self.processor.image_processor.image_seq_length = 140
        if hasattr(self.processor, "image_seq_length"):
            self.processor.image_seq_length = 140

        self.backbone = AutoModel.from_pretrained(
            local_dir,
            dtype=dtype,
            audio_config=None,
        ).to(device).eval()

        dense_state = load_safetensors(str(local_dir / "3_Dense" / "model.safetensors"), device="cpu")
        self.dense_weight = dense_state["linear.weight"].float().to(device)
        self.dense_bias = dense_state["linear.bias"].float().to(device)

        total_bytes = sum(f.stat().st_size for f in local_dir.rglob("*.safetensors"))
        self.disk_mb = round(total_bytes / (1024 * 1024), 2)
        self.params = sum(p.numel() for p in self.backbone.parameters()) + self.dense_weight.numel() + self.dense_bias.numel()
        self.peak_vram_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
            if device.type == "cuda"
            else 0.0
        )

    def predict_one(self, img: Image.Image) -> tuple[float, float, float]:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()

        views = _smaug_views(img, crops=self.crops)
        with torch.inference_mode():
            inputs = self.processor(images=views, return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            outputs = self.backbone(**inputs)
            token_embs = outputs.last_hidden_state.float()
            attn_mask = inputs["attention_mask"].unsqueeze(-1).float()
            pooled = (token_embs * attn_mask).sum(dim=1) / attn_mask.sum(dim=1).clamp(min=1e-9)
            normed = F.normalize(pooled, p=2, dim=1)
            crop_logits = F.linear(normed, self.dense_weight, self.dense_bias).squeeze(-1)
            logit = float(crop_logits.mean().item())

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            self.peak_vram_mb = max(
                self.peak_vram_mb,
                round(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024), 1),
            )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        prob = 1.0 / (1.0 + math.exp(-logit))
        return logit, prob, dt_ms


def run_detectra_openfake_onnx(image_paths: list[Path]) -> dict[str, Any]:
    """Benchmark s-gehring/detectra-openfake (ONNX) using system onnxruntime without polluting .venv."""
    onnx_path = Path(hf_hub_download("s-gehring/detectra-openfake", "model.onnx"))
    disk_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)

    helper_code = """
import json, math, sys, time
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

onnx_path = sys.argv[1]
paths_json = sys.argv[2]
paths = json.loads(paths_json)

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
out = []
for p in paths:
    t0 = time.perf_counter()
    with Image.open(p) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        w, h = rgb.size
        sc = 440.0 / min(w, h)
        nw, nh = max(384, round(w * sc)), max(384, round(h * sc))
        resized = rgb.resize((nw, nh), Image.Resampling.BILINEAR)
        left, top = (nw - 384) // 2, (nh - 384) // 2
        cropped = resized.crop((left, top, left + 384, top + 384))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0
        arr = ((arr - mean) / std).transpose(2, 0, 1)[None, ...]
    logit = float(sess.run(None, {in_name: arr})[0].squeeze())
    dt_ms = (time.perf_counter() - t0) * 1000.0
    prob = 1.0 / (1.0 + math.exp(-logit))
    out.append({"logit": logit, "prob": prob, "ms": dt_ms})
print(json.dumps(out))
"""
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf:
        json.dump([str(p) for p in image_paths], tf)
        tf_path = tf.name

    try:
        # Read path list from file inside helper to avoid argv limits
        wrapped_code = helper_code.replace(
            "paths = json.loads(paths_json)",
            "paths = json.loads(open(paths_json).read())",
        )
        proc = subprocess.run(
            ["/usr/bin/python3", "-c", wrapped_code, str(onnx_path), tf_path],
            capture_output=True,
            text=True,
            check=True,
        )
        preds = json.loads(proc.stdout)
    finally:
        Path(tf_path).unlink(missing_ok=True)

    return {
        "name": "detectra_openfake",
        "repo_id": "s-gehring/detectra-openfake",
        "params": 21811969,
        "disk_mb": disk_mb,
        "device": "cpu (onnxruntime)",
        "peak_vram_mb": 0.0,
        "preds": preds,
    }

