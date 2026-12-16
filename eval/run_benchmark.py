#!/usr/bin/env python3
"""Run Phase 1-6 audit, candidate model benchmark, ensemble selection, and calibration."""

from __future__ import annotations

import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics import compute_binary_metrics  # noqa: E402
from eval.model_runners import (  # noqa: E402
    DetectraRunner,
    OpenFakeSwinV2Runner,
    SmaugRunner,
    run_detectra_openfake_onnx,
)

CAL_MANIFEST = ROOT / "eval" / "data" / "calibration" / "manifest.jsonl"
EVAL_MANIFEST = ROOT / "eval" / "data" / "evaluation" / "manifest.jsonl"
CACHE_PATH = ROOT / "eval" / "predictions_cache.json"
RESULTS_JSON = ROOT / "eval" / "benchmark_results.json"
REPORT_MD = ROOT / "eval" / "benchmark_report.md"


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _fit_temperature_scaling(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit positive scalar temperature T minimizing NLL on calibration logits."""
    x = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=100)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(min=0.05, max=20.0)
        loss = F.binary_cross_entropy_with_logits(x / temp, y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(min=0.05, max=20.0).item())


def _fit_platt_scaling(logits: np.ndarray, labels: np.ndarray, l2: float = 1e-3) -> tuple[float, float]:
    """Fit Platt scaling sigmoid(a * logit + b) minimizing regularized NLL on calibration data."""
    x = torch.tensor(logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    a = torch.ones(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=0.25, max_iter=150)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * x + b, y) + l2 * (a.pow(2).sum() + b.pow(2).sum())
        loss.backward()
        return loss

    opt.step(closure)
    return float(a.item()), float(b.item())


def _fit_logistic_ensemble(feature_logits: np.ndarray, labels: np.ndarray, l2: float = 1e-2) -> tuple[list[float], float]:
    """Fit regularized logistic combination over calibration model logits."""
    x = torch.tensor(feature_logits, dtype=torch.float64)
    y = torch.tensor(labels, dtype=torch.float64)
    w = torch.full((x.shape[1],), 1.0 / x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=0.2, max_iter=200)

    def closure():
        opt.zero_grad()
        z = x @ w + b
        loss = F.binary_cross_entropy_with_logits(z, y) + l2 * w.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return [float(v) for v in w.detach().tolist()], float(b.detach().item())


def _sigmoid_arr(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _evaluate_runner(runner: Any, records: list[dict[str, Any]], warmup: int = 2) -> list[dict[str, Any]]:
    preds: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        img_path = ROOT / rec["path"]
        with Image.open(img_path) as im:
            if idx < warmup:
                runner.predict_one(im)
            logit, prob, dt_ms = runner.predict_one(im)
        preds.append({"id": rec["id"], "logit": logit, "prob": prob, "ms": dt_ms})
    return preds


def _measure_cpu_latency(model_kind: str, sample_paths: list[Path]) -> float:
    """Measure per-image CPU inference latency on a representative sample subset."""
    cpu = torch.device("cpu")
    if model_kind == "detectra_v1_exact":
        runner = DetectraRunner(cpu, exact_preproc=True)
    elif model_kind == "openfake_swinv2":
        runner = OpenFakeSwinV2Runner(cpu)
    elif model_kind == "smaug_1crop":
        runner = SmaugRunner(cpu, crops=1)
    elif model_kind == "smaug_3crop":
        runner = SmaugRunner(cpu, crops=3)
    else:
        return float("nan")

    times: list[float] = []
    for idx, p in enumerate(sample_paths):
        with Image.open(p) as im:
            _, _, dt_ms = runner.predict_one(im)
            if idx >= 1:  # skip first warmup call
                times.append(dt_ms)
    del runner
    gc.collect()
    return round(float(np.mean(times)), 1) if times else float("nan")


def main() -> None:
    if not CAL_MANIFEST.is_file() or not EVAL_MANIFEST.is_file():
        raise SystemExit("Run eval/build_dataset.py first to build datasets.")

    cal_recs = _load_manifest(CAL_MANIFEST)
    eval_recs = _load_manifest(EVAL_MANIFEST)
    print(f"Loaded manifests: calibration={len(cal_recs)}, evaluation={len(eval_recs)}", flush=True)

    gpu = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpu_sample_paths = [ROOT / r["path"] for r in eval_recs[:10]]

    if CACHE_PATH.is_file():
        print(f"Loading cached model predictions from {CACHE_PATH}...", flush=True)
        cache = json.loads(CACHE_PATH.read_text())
    else:
        cache = {"models": {}, "cal_preds": {}, "eval_preds": {}}

    def _run_pytorch_model(key: str, factory):
        if key in cache["eval_preds"] and key in cache["cal_preds"]:
            print(f"  [cached] {key}", flush=True)
            return
        print(f"\n>>> Benchmarking {key} on {gpu.type}...", flush=True)
        runner = factory(gpu)
        cal_p = _evaluate_runner(runner, cal_recs)
        eval_p = _evaluate_runner(runner, eval_recs)
        gpu_ms = round(float(np.mean([p["ms"] for p in eval_p])), 1)
        vram_mb = runner.peak_vram_mb
        params = runner.params
        disk_mb = runner.disk_mb
        repo_id = runner.repo_id
        del runner
        gc.collect()
        if gpu.type == "cuda":
            torch.cuda.empty_cache()

        cpu_ms = _measure_cpu_latency(key, cpu_sample_paths[:6] if "smaug" in key else cpu_sample_paths)
        cache["models"][key] = {
            "repo_id": repo_id,
            "params": params,
            "disk_mb": disk_mb,
            "peak_vram_mb": vram_mb,
            "gpu_ms_per_img": gpu_ms,
            "cpu_ms_per_img": cpu_ms,
        }
        cache["cal_preds"][key] = cal_p
        cache["eval_preds"][key] = eval_p
        CACHE_PATH.write_text(json.dumps(cache))
        print(f"    {key}: disk={disk_mb}MB, vram={vram_mb}MB, gpu={gpu_ms}ms, cpu={cpu_ms}ms", flush=True)

    _run_pytorch_model("detectra_v1_current", lambda d: DetectraRunner(d, exact_preproc=False))
    _run_pytorch_model("detectra_v1_exact", lambda d: DetectraRunner(d, exact_preproc=True))
    _run_pytorch_model("openfake_swinv2", lambda d: OpenFakeSwinV2Runner(d))

    if "detectra_openfake" not in cache["eval_preds"]:
        print("\n>>> Benchmarking s-gehring/detectra-openfake (ONNX CPU)...", flush=True)
        cal_onnx = run_detectra_openfake_onnx([ROOT / r["path"] for r in cal_recs])
        eval_onnx = run_detectra_openfake_onnx([ROOT / r["path"] for r in eval_recs])
        cpu_ms = round(float(np.mean([p["ms"] for p in eval_onnx["preds"][2:]])), 1)
        cache["models"]["detectra_openfake"] = {
            "repo_id": eval_onnx["repo_id"],
            "params": eval_onnx["params"],
            "disk_mb": eval_onnx["disk_mb"],
            "peak_vram_mb": 0.0,
            "gpu_ms_per_img": None,
            "cpu_ms_per_img": cpu_ms,
        }
        cache["cal_preds"]["detectra_openfake"] = [
            {"id": cal_recs[i]["id"], **cal_onnx["preds"][i]} for i in range(len(cal_recs))
        ]
        cache["eval_preds"]["detectra_openfake"] = [
            {"id": eval_recs[i]["id"], **eval_onnx["preds"][i]} for i in range(len(eval_recs))
        ]
        CACHE_PATH.write_text(json.dumps(cache))
        print(f"    detectra_openfake: disk={eval_onnx['disk_mb']}MB, cpu={cpu_ms}ms", flush=True)

    _run_pytorch_model("smaug_1crop", lambda d: SmaugRunner(d, crops=1))
    _run_pytorch_model("smaug_3crop", lambda d: SmaugRunner(d, crops=3))

    # --- Evaluation & Calibration Analysis ---
    y_cal = np.array([r["label"] for r in cal_recs], dtype=np.int64)
    y_eval = np.array([r["label"] for r in eval_recs], dtype=np.int64)
    orig_mask = np.array([r["variation"] == "original" for r in eval_recs], dtype=bool)

    results: dict[str, Any] = {
        "dataset_summary": {
            "calibration_n": len(cal_recs),
            "calibration_ai": int(y_cal.sum()),
            "calibration_real": int((1 - y_cal).sum()),
            "evaluation_total_n": len(eval_recs),
            "evaluation_base_n": int(orig_mask.sum()),
            "evaluation_base_ai": int(y_eval[orig_mask].sum()),
            "evaluation_base_real": int((1 - y_eval[orig_mask]).sum()),
        },
        "models": {},
        "calibration_experiments": {},
        "ensemble_experiments": {},
    }

    for key, info in cache["models"].items():
        cal_logits = np.array([p["logit"] for p in cache["cal_preds"][key]], dtype=np.float64)
        cal_probs = np.array([p["prob"] for p in cache["cal_preds"][key]], dtype=np.float64)
        eval_logits = np.array([p["logit"] for p in cache["eval_preds"][key]], dtype=np.float64)
        eval_probs = np.array([p["prob"] for p in cache["eval_preds"][key]], dtype=np.float64)

        m_base = compute_binary_metrics(y_eval[orig_mask], eval_probs[orig_mask], threshold=0.5)
        m_full = compute_binary_metrics(y_eval, eval_probs, threshold=0.5)

        # Category breakdown (on base originals)
        cat_metrics: dict[str, Any] = {}
        categories = sorted({r["category"] for r in eval_recs if r["variation"] == "original"})
        for cat in categories:
            mask = np.array([r["variation"] == "original" and r["category"] == cat for r in eval_recs], dtype=bool)
            yt_c = y_eval[mask]
            yp_c = eval_probs[mask]
            pred_c = (yp_c >= 0.5).astype(np.int64)
            acc_c = float((pred_c == yt_c).mean()) if len(yt_c) else 0.0
            cat_metrics[cat] = {
                "n": int(mask.sum()),
                "ground_truth": "ai" if int(yt_c[0]) == 1 else "real",
                "accuracy": round(acc_c, 4),
                "mean_ai_prob": round(float(yp_c.mean()), 4),
                "fpr_or_fnr": round(1.0 - acc_c, 4),
            }

        # Variation breakdown
        var_metrics: dict[str, Any] = {}
        variations = sorted({r["variation"] for r in eval_recs})
        for var in variations:
            mask = np.array([r["variation"] == var for r in eval_recs], dtype=bool)
            var_metrics[var] = compute_binary_metrics(y_eval[mask], eval_probs[mask], threshold=0.5)

        results["models"][key] = {
            **info,
            "eval_base": m_base,
            "eval_full": m_full,
            "per_category_base": cat_metrics,
            "per_variation": var_metrics,
        }

        # Calibration on calibration set (Temperature Scaling & Platt Scaling)
        temp = _fit_temperature_scaling(cal_logits, y_cal)
        a_platt, b_platt = _fit_platt_scaling(cal_logits, y_cal)

        # Evaluate raw vs temp-scaled vs Platt-scaled on held-out evaluation set
        p_raw = eval_probs
        p_temp = _sigmoid_arr(eval_logits / temp)
        p_platt = _sigmoid_arr(a_platt * eval_logits + b_platt)
        results["calibration_experiments"][key] = {
            "cal_fitted": {"temperature": round(temp, 4), "platt_a": round(a_platt, 4), "platt_b": round(b_platt, 4)},
            "raw_base": compute_binary_metrics(y_eval[orig_mask], p_raw[orig_mask]),
            "temp_scaled_base": compute_binary_metrics(y_eval[orig_mask], p_temp[orig_mask]),
            "platt_scaled_base": compute_binary_metrics(y_eval[orig_mask], p_platt[orig_mask]),
            "raw_full": compute_binary_metrics(y_eval, p_raw),
            "temp_scaled_full": compute_binary_metrics(y_eval, p_temp),
            "platt_scaled_full": compute_binary_metrics(y_eval, p_platt),
        }

    # --- Phase 5: Optional Ensemble Experiments (fitted ONLY on calibration set) ---
    pairs = [
        ("smaug_3crop", "detectra_v1_exact"),
        ("smaug_3crop", "openfake_swinv2"),
        ("smaug_3crop", "detectra_openfake"),
        ("smaug_1crop", "openfake_swinv2"),
        ("smaug_1crop", "detectra_openfake"),
        ("detectra_v1_exact", "openfake_swinv2"),
    ]
    for m1, m2 in pairs:
        x_cal = np.stack(
            [
                np.array([p["logit"] for p in cache["cal_preds"][m1]], dtype=np.float64),
                np.array([p["logit"] for p in cache["cal_preds"][m2]], dtype=np.float64),
            ],
            axis=1,
        )
        x_eval = np.stack(
            [
                np.array([p["logit"] for p in cache["eval_preds"][m1]], dtype=np.float64),
                np.array([p["logit"] for p in cache["eval_preds"][m2]], dtype=np.float64),
            ],
            axis=1,
        )
        w, b = _fit_logistic_ensemble(x_cal, y_cal)
        ens_cal_probs = _sigmoid_arr(x_cal @ np.array(w) + b)
        ens_eval_probs = _sigmoid_arr(x_eval @ np.array(w) + b)
        results["ensemble_experiments"][f"{m1} + {m2}"] = {
            "weights": {m1: round(w[0], 4), m2: round(w[1], 4)},
            "bias": round(b, 4),
            "cal_metrics": compute_binary_metrics(y_cal, ens_cal_probs),
            "eval_base": compute_binary_metrics(y_eval[orig_mask], ens_eval_probs[orig_mask]),
            "eval_full": compute_binary_metrics(y_eval, ens_eval_probs),
        }

    RESULTS_JSON.write_text(json.dumps(results, indent=2))
    _write_markdown_report(results)
    print(f"\nBenchmark complete! Saved {RESULTS_JSON} and {REPORT_MD}", flush=True)


def _write_markdown_report(results: dict[str, Any]) -> None:
    ds = results["dataset_summary"]
    lines = [
        "# MLM AI Image Detection Benchmark & Calibration Report",
        "",
        "## 1. Dataset Separation & Summary",
        f"- **Calibration Split (strictly separate):** {ds['calibration_n']} images ({ds['calibration_ai']} AI, {ds['calibration_real']} Real)",
        f"- **Evaluation Split (Base Originals):** {ds['evaluation_base_n']} images ({ds['evaluation_base_ai']} AI, {ds['evaluation_base_real']} Real)",
        f"- **Evaluation Split (Full w/ Variations):** {ds['evaluation_total_n']} images",
        "",
        "## 2. Model Comparison (Evaluation Set — Base Originals)",
        "",
        "| Model | Disk (MB) | VRAM (MB) | GPU (ms) | CPU (ms) | Acc | Prec | Recall | F1 | FPR | FNR | ROC-AUC | Brier | ECE |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, m in results["models"].items():
        b = m["eval_base"]
        gpu_s = f"{m['gpu_ms_per_img']:.1f}" if m["gpu_ms_per_img"] is not None else "N/A"
        cpu_s = f"{m['cpu_ms_per_img']:.1f}" if m["cpu_ms_per_img"] is not None else "N/A"
        lines.append(
            f"| `{key}` | {m['disk_mb']} | {m['peak_vram_mb']} | {gpu_s} | {cpu_s} | "
            f"{b['accuracy']:.3f} | {b['precision']:.3f} | {b['recall']:.3f} | {b['f1']:.3f} | "
            f"{b['fpr']:.3f} | {b['fnr']:.3f} | {b['roc_auc']:.4f} | {b['brier_score']:.4f} | {b['ece']:.4f} |"
        )

    lines += [
        "",
        "## 3. Model Comparison (Full Evaluation Set Including Variations)",
        "",
        "| Model | Acc | Prec | Recall | F1 | FPR | FNR | ROC-AUC | Brier | ECE | TN / FP / FN / TP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key, m in results["models"].items():
        f = m["eval_full"]
        cm = f["confusion_matrix"]
        lines.append(
            f"| `{key}` | {f['accuracy']:.3f} | {f['precision']:.3f} | {f['recall']:.3f} | {f['f1']:.3f} | "
            f"{f['fpr']:.3f} | {f['fnr']:.3f} | {f['roc_auc']:.4f} | {f['brier_score']:.4f} | {f['ece']:.4f} | "
            f"{cm['tn']} / {cm['fp']} / {cm['fn']} / {cm['tp']} |"
        )

    lines += ["", "## 4. Category Breakdown (Base Originals)", ""]
    all_cats = sorted({cat for m in results["models"].values() for cat in m["per_category_base"]})
    header = "| Category | GT | N | " + " | ".join(f"`{k}`" for k in results["models"]) + " |"
    sep = "|---|---|---:|" + "|".join(["---:"] * len(results["models"])) + "|"
    lines.extend([header, sep])
    for cat in all_cats:
        first_m = next(iter(results["models"].values()))
        meta = first_m["per_category_base"][cat]
        row_cells = [f"{results['models'][k]['per_category_base'][cat]['accuracy']:.2f}" for k in results["models"]]
        lines.append(f"| `{cat}` | {meta['ground_truth']} | {meta['n']} | " + " | ".join(row_cells) + " |")

    lines += ["", "## 5. Transformation Robustness (Accuracy by Variation)", ""]
    all_vars = sorted({v for m in results["models"].values() for v in m["per_variation"]})
    vhead = "| Variation | N | " + " | ".join(f"`{k}`" for k in results["models"]) + " |"
    vsep = "|---|---:|" + "|".join(["---:"] * len(results["models"])) + "|"
    lines.extend([vhead, vsep])
    for var in all_vars:
        n_v = next(iter(results["models"].values()))["per_variation"][var]["n"]
        row_cells = [f"{results['models'][k]['per_variation'][var]['accuracy']:.3f}" for k in results["models"]]
        lines.append(f"| `{var}` | {n_v} | " + " | ".join(row_cells) + " |")

    lines += [
        "",
        "## 6. Calibration Analysis (Fitted on Calibration Split, Tested on Full Evaluation Split)",
        "",
        "| Model | Temp (T) | Platt (a, b) | Raw ECE | Temp ECE | Platt ECE | Raw Brier | Temp Brier | Platt Brier |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, cal in results["calibration_experiments"].items():
        cf = cal["cal_fitted"]
        r, t, p = cal["raw_full"], cal["temp_scaled_full"], cal["platt_scaled_full"]
        lines.append(
            f"| `{key}` | {cf['temperature']:.3f} | ({cf['platt_a']:.3f}, {cf['platt_b']:.3f}) | "
            f"{r['ece']:.4f} | {t['ece']:.4f} | {p['ece']:.4f} | "
            f"{r['brier_score']:.4f} | {t['brier_score']:.4f} | {p['brier_score']:.4f} |"
        )

    lines += [
        "",
        "## 7. Ensemble Experiments (Fitted on Calibration Split, Tested on Evaluation Split)",
        "",
        "| Pair | Weights | Bias | Base Acc | Base AUC | Base FPR | Base FNR | Full Acc | Full AUC | Full ECE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, ens in results["ensemble_experiments"].items():
        eb, ef = ens["eval_base"], ens["eval_full"]
        w_str = ", ".join(f"{k}:{v:.2f}" for k, v in ens["weights"].items())
        lines.append(
            f"| `{name}` | {w_str} | {ens['bias']:.3f} | {eb['accuracy']:.3f} | {eb['roc_auc']:.4f} | "
            f"{eb['fpr']:.3f} | {eb['fnr']:.3f} | {ef['accuracy']:.3f} | {ef['roc_auc']:.4f} | {ef['ece']:.4f} |"
        )

    REPORT_MD.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

