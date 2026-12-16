#!/usr/bin/env python3
"""Build strictly separated calibration and evaluation datasets with verified ground truth.

Calibration data is drawn from OpenFake core/validation (even row_id hash), disjoint
Wikimedia camera/meme categories, ChartQA val, and WikiArt low offsets.
Evaluation data is drawn from OpenFake core/test & reddit/test, odd-hash validation
holdouts for dalle-3/sd-3.5, distinct Wikimedia EXIF-verified camera/meme categories,
ChartQA test, WikiArt high offsets, and deterministic image transformations
(JPEG compression, resizing, cropping, screenshot recapture, color adjustment).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import io
import json
from pathlib import Path
import threading
import time
from typing import Any

import httpx2 as httpx
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "eval" / "data"
CAL_DIR = DATA_DIR / "calibration"
EVAL_DIR = DATA_DIR / "evaluation"

USER_AGENT = "MLM-Benchmark/1.0 (https://127.0.0.1:8000)"
_thread_local = threading.local()
_hf_lock = threading.Lock()
_last_hf_req = 0.0


def _client() -> httpx.Client:
    cli = getattr(_thread_local, "client", None)
    if cli is None:
        cli = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=25.0,
            follow_redirects=True,
            limits=httpx.Limits(max_connections=12, max_keepalive_connections=6),
        )
        _thread_local.client = cli
    return cli


def _http_get(url: str, params: dict[str, Any] | None = None, retries: int = 3) -> bytes:
    cli = _client()
    for attempt in range(retries):
        try:
            resp = cli.get(url, params=params)
            if resp.status_code == 200:
                return resp.content
            if resp.status_code == 429 and attempt < retries - 1:
                wait_s = 15.0 * (attempt + 1)
                print(f"  [rate-limit] 429 on {url}, sleeping {wait_s:.0f}s...", flush=True)
                time.sleep(wait_s)
                continue
            if resp.status_code in (502, 503, 504) and attempt < retries - 1:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise RuntimeError(f"HTTP {resp.status_code} for {url}: {resp.text[:160]}")
        except RuntimeError:
            raise
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))
    return b""


def _get_json(url: str, params: dict[str, Any] | None = None, retries: int = 3) -> dict[str, Any]:
    raw = _http_get(url, params=params, retries=retries)
    return json.loads(raw.decode()) if raw else {}


def _download_image(url: str) -> Image.Image | None:
    try:
        raw = _http_get(url, retries=2)
        buf = io.BytesIO(raw)
        with Image.open(buf) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            if min(rgb.size) < 64:
                return None
            return rgb
    except Exception:
        return None


def _save_image_record(
    img: Image.Image,
    out_dir: Path,
    item_id: str,
    label: int,
    category: str,
    source: str,
    generator_or_origin: str,
    variation: str = "original",
    ext: str = "png",
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{item_id}.{ext}"
    if ext.lower() in ("jpg", "jpeg"):
        img.save(out_path, format="JPEG", quality=92)
    else:
        img.save(out_path, format="PNG")
    return {
        "id": item_id,
        "path": str(out_path.relative_to(ROOT)),
        "label": label,
        "label_name": "ai" if label == 1 else "real",
        "category": category,
        "source": source,
        "origin": generator_or_origin,
        "variation": variation,
        "width": img.width,
        "height": img.height,
    }


def _parallel_download(tasks: list[tuple[Any, str]]) -> list[tuple[Any, Image.Image]]:
    if not tasks:
        return []
    ordered: list[tuple[Any, Image.Image] | None] = [None] * len(tasks)
    with ThreadPoolExecutor(max_workers=6) as pool:
        fut_to_idx = {pool.submit(_download_image, url): i for i, (_, url) in enumerate(tasks)}
        for fut in as_completed(fut_to_idx):
            i = fut_to_idx[fut]
            im = fut.result()
            if im is not None:
                ordered[i] = (tasks[i][0], im)
    return [item for item in ordered if item is not None]


def fetch_hf_rows(
    dataset: str,
    config: str,
    split: str,
    offsets: list[int],
    length: int = 45,
) -> list[dict[str, Any]]:
    """Fetch paced pages from Hugging Face datasets-server, backing off on 429 and falling back on 422."""
    global _last_hf_req
    collected: list[dict[str, Any]] = []
    url = "https://datasets-server.huggingface.co/rows"

    for off in offsets:
        for try_len in (length, min(15, length)):
            with _hf_lock:
                elapsed = time.monotonic() - _last_hf_req
                if elapsed < 1.1:
                    time.sleep(1.1 - elapsed)
                _last_hf_req = time.monotonic()
            try:
                data = _get_json(
                    url,
                    params={"dataset": dataset, "config": config, "split": split, "offset": off, "length": try_len},
                )
                for entry in data.get("rows", []):
                    collected.append(entry["row"])
                break
            except Exception as exc:
                if "HTTP 422" in str(exc) and try_len > 15:
                    continue
                print(f"  [warn] skipping {dataset} {split} offset={off}: {exc}", flush=True)
                break
    return collected


def fetch_wikimedia_category(
    category: str,
    limit: int,
    max_file_bytes: int = 4_000_000,
) -> list[tuple[str, Image.Image]]:
    """Fetch verified JPEG/PNG images from a Wikimedia Commons category."""
    candidates: list[tuple[str, str]] = []
    cmcontinue = None
    seen_titles: set[str] = set()

    while len(candidates) < limit * 2:
        params: dict[str, Any] = {
            "action": "query",
            "generator": "categorymembers",
            "gcmtitle": f"Category:{category}",
            "gcmtype": "file",
            "gcmlimit": min(50, max(25, limit * 2)),
            "prop": "imageinfo",
            "iiprop": "url|mime|size",
            "iiurlwidth": 1280,
            "format": "json",
        }
        if cmcontinue:
            params["gcmcontinue"] = cmcontinue
        data = _get_json("https://commons.wikimedia.org/w/api.php", params=params)
        pages = data.get("query", {}).get("pages", {})
        if not pages:
            break
        for page in pages.values():
            title = page.get("title", "")
            if title in seen_titles:
                continue
            seen_titles.add(title)
            ii_list = page.get("imageinfo") or []
            if not ii_list:
                continue
            ii = ii_list[0]
            if ii.get("mime") not in ("image/jpeg", "image/png", "image/webp"):
                continue
            w, h = int(ii.get("width", 0)), int(ii.get("height", 0))
            if min(w, h) < 220:
                continue
            size = int(ii.get("size", 0))
            url = ii.get("url") if (0 < size <= max_file_bytes) else (ii.get("thumburl") or ii.get("url"))
            if url:
                candidates.append((title, url))
        cmcontinue = data.get("continue", {}).get("gcmcontinue")
        if not cmcontinue:
            break

    return _parallel_download(candidates[: limit * 2])[:limit]


def apply_lightroom_edit(img: Image.Image, idx: int) -> Image.Image:
    """Apply realistic non-AI digital photography edits (exposure, contrast, vibrance, sharpen)."""
    out = img.copy()
    w, h = out.size
    inset_x = max(4, int(w * 0.04))
    inset_y = max(4, int(h * 0.04))
    out = out.crop((inset_x, inset_y, w - inset_x, h - inset_y))
    out = ImageEnhance.Contrast(out).enhance(1.16 if idx % 2 == 0 else 0.92)
    out = ImageEnhance.Color(out).enhance(1.25 if idx % 3 == 0 else 1.12)
    out = ImageEnhance.Brightness(out).enhance(1.08 if idx % 2 == 0 else 0.94)
    out = out.filter(ImageFilter.UnsharpMask(radius=1.2, percent=110, threshold=3))
    return out


def make_variations(img: Image.Image, seed_idx: int) -> dict[str, tuple[Image.Image, str]]:
    """Create the 5 Phase-2 robustness variations from a verified base image."""
    variations: dict[str, tuple[Image.Image, str]] = {}

    jbuf = io.BytesIO()
    img.save(jbuf, format="JPEG", quality=40, subsampling=2)
    jbuf.seek(0)
    with Image.open(jbuf) as jim:
        variations["var_jpeg"] = (jim.convert("RGB"), "jpg")

    w, h = img.size
    sc = 420.0 / min(w, h)
    rw, rh = max(128, round(w * sc)), max(128, round(h * sc))
    variations["var_resize"] = (img.resize((rw, rh), Image.Resampling.BILINEAR), "png")

    cw, ch = max(128, int(w * 0.65)), max(128, int(h * 0.65))
    ox = (w - cw) // (3 if seed_idx % 2 == 0 else 4)
    oy = (h - ch) // (4 if seed_idx % 2 == 0 else 3)
    variations["var_crop"] = (img.crop((ox, oy, ox + cw, oy + ch)), "png")

    canvas_w, canvas_h = 1280, 800
    bg_color = (22, 24, 30) if seed_idx % 2 == 0 else (244, 245, 248)
    bar_color = (36, 39, 48) if seed_idx % 2 == 0 else (228, 231, 236)
    txt_color = (220, 224, 232) if seed_idx % 2 == 0 else (40, 44, 52)
    screen = Image.new("RGB", (canvas_w, canvas_h), bg_color)
    draw = ImageDraw.Draw(screen)
    draw.rectangle([0, 0, canvas_w, 48], fill=bar_color)
    draw.text((20, 16), f"viewer://preview/capture_{seed_idx:03d}  [100%]", fill=txt_color)
    fitted = ImageOps.contain(img, (canvas_w - 160, canvas_h - 110), Image.Resampling.BILINEAR)
    px = (canvas_w - fitted.width) // 2
    py = 48 + (canvas_h - 48 - fitted.height) // 2
    screen.paste(fitted, (px, py))
    variations["var_screenshot"] = (screen, "png")

    col = ImageEnhance.Brightness(img).enhance(1.12 if seed_idx % 2 == 0 else 0.88)
    col = ImageEnhance.Contrast(col).enhance(1.18)
    col = ImageEnhance.Color(col).enhance(1.28 if seed_idx % 3 != 0 else 0.78)
    r_ch, g_ch, b_ch = col.split()
    r_ch = r_ch.point(lambda p: min(255, int(p * (1.06 if seed_idx % 2 == 0 else 0.96))))
    b_ch = b_ch.point(lambda p: min(255, int(p * (0.94 if seed_idx % 2 == 0 else 1.06))))
    variations["var_color"] = (Image.merge("RGB", (r_ch, g_ch, b_ch)), "png")

    return variations


def main() -> None:
    if (CAL_DIR / "manifest.jsonl").is_file() and (EVAL_DIR / "manifest.jsonl").is_file():
        print("Existing calibration and evaluation manifests found; delete eval/data to rebuild.")
        return

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    cal_records: list[dict[str, Any]] = []
    eval_records: list[dict[str, Any]] = []

    print("[1/5] Fetching OpenFake core/validation (paced)...", flush=True)
    val_offsets = list(range(0, 58000, 1650))  # 36 paced pages
    val_rows = fetch_hf_rows("ComplexDataLab/OpenFake", "core", "validation", val_offsets, length=45)
    print(f"  Fetched {len(val_rows)} validation metadata rows.", flush=True)

    cal_targets = {
        "pexels": 25,
        "laion": 15,
        "midjourney-6": 15,
        "flux.1-dev": 10,
        "flux-1.1-pro": 8,
        "dalle-3": 15,
        "sd-3.5": 15,
        "sd-1.5": 8,
        "gpt-image-1": 8,
        "imagen-4.0": 8,
    }
    eval_val_targets = {"dalle-3": 20, "sd-3.5": 14}

    cal_tasks: dict[str, list[tuple[dict[str, Any], str]]] = {m: [] for m in cal_targets}
    eval_val_tasks: dict[str, list[tuple[dict[str, Any], str]]] = {m: [] for m in eval_val_targets}
    seen_ids: set[str] = set()

    for row in val_rows:
        m = row.get("model", "")
        rid = row.get("row_id") or row.get("image_sha256") or ""
        src = (row.get("image") or {}).get("src")
        if not rid or not src or rid in seen_ids:
            continue
        hval = int(hashlib.sha256(rid.encode()).hexdigest()[:8], 16)
        if hval % 2 == 0 and m in cal_tasks and len(cal_tasks[m]) < cal_targets[m]:
            cal_tasks[m].append((row, src))
            seen_ids.add(rid)
        elif hval % 2 == 1 and m in eval_val_tasks and len(eval_val_tasks[m]) < eval_val_targets[m]:
            eval_val_tasks[m].append((row, src))
            seen_ids.add(rid)

    cal_of = {m: _parallel_download([(r, u) for r, u in lst]) for m, lst in cal_tasks.items()}
    eval_val_of = {m: _parallel_download([(r, u) for r, u in lst]) for m, lst in eval_val_tasks.items()}
    print("  Calibration OpenFake downloaded:", {k: len(v) for k, v in cal_of.items()}, flush=True)
    print("  Eval validation-holdout downloaded:", {k: len(v) for k, v in eval_val_of.items()}, flush=True)

    print("[2/5] Fetching OpenFake core/test & reddit/test (paced)...", flush=True)
    test_offsets = list(range(0, 91000, 2250))  # 41 paced pages
    test_rows = fetch_hf_rows("ComplexDataLab/OpenFake", "core", "test", test_offsets, length=45)
    print(f"  Fetched {len(test_rows)} core/test metadata rows.", flush=True)

    eval_test_targets = {
        "docci": 25,
        "imagenet": 10,
        "midjourney-7": 20,
        "flux.2-klein-9b": 20,
        "illustrious": 10,
        "gpt-image-1.5": 6,
        "gpt-image-2": 5,
        "ideogram-2.0": 5,
        "nano-banana-pro": 5,
        "recraft-v3": 5,
        "seedream-v5.0": 5,
        "z-image-turbo": 5,
    }
    eval_test_tasks: dict[str, list[tuple[dict[str, Any], str]]] = {m: [] for m in eval_test_targets}
    for row in test_rows:
        m = row.get("model", "")
        rid = row.get("row_id") or row.get("image_sha256") or ""
        src = (row.get("image") or {}).get("src")
        if not rid or not src or rid in seen_ids:
            continue
        if m in eval_test_tasks and len(eval_test_tasks[m]) < eval_test_targets[m]:
            eval_test_tasks[m].append((row, src))
            seen_ids.add(rid)

    eval_test_of = {m: _parallel_download([(r, u) for r, u in lst]) for m, lst in eval_test_tasks.items()}
    print("  Eval core/test downloaded:", {k: len(v) for k, v in eval_test_of.items()}, flush=True)

    reddit_rows = fetch_hf_rows("ComplexDataLab/OpenFake", "reddit", "test", [0, 400], length=30)
    reddit_ai_tasks = [(r, r["image"]["src"]) for r in reddit_rows if r.get("label") == "fake" and (r.get("image") or {}).get("src")][:8]
    reddit_ai = _parallel_download(reddit_ai_tasks)[:6]
    print(f"  OpenFake reddit/test AI downloaded: {len(reddit_ai)}", flush=True)

    print("[3/5] Fetching Wikimedia EXIF camera, portrait, screenshot, meme, and retouched photos...", flush=True)
    cal_wm_dslr = fetch_wikimedia_category("Taken_with_Canon_EOS_R5", 8)
    cal_wm_phone = fetch_wikimedia_category("Taken_with_iPhone_14_Pro", 8)
    eval_dslr = (fetch_wikimedia_category("Taken_with_Canon_EOS_5D_Mark_IV", 8) + fetch_wikimedia_category("Taken_with_Nikon_D850", 7))[:15]
    eval_phone = (
        fetch_wikimedia_category("Taken_with_iPhone_15", 5)
        + fetch_wikimedia_category("Taken_with_Google_Pixel_7", 5)
        + fetch_wikimedia_category("Taken_with_Samsung_Galaxy_S23_Ultra", 5)
    )[:15]
    eval_portrait = fetch_wikimedia_category("Portrait_photographs", 15)
    eval_retouched = fetch_wikimedia_category("Retouched_pictures", 8)
    eval_screenshots_wm = fetch_wikimedia_category("Screenshots_of_websites", 8) + fetch_wikimedia_category("Screenshots_of_software", 5)
    wm_memes_all = fetch_wikimedia_category("Internet_memes", 15) + fetch_wikimedia_category("Image_macros", 10)
    # Deduplicate by title and partition strictly: first 8 cal, next 15 eval
    seen_meme_titles: set[str] = set()
    wm_memes_dedup: list[tuple[str, Image.Image]] = []
    for title, im in wm_memes_all:
        if title not in seen_meme_titles:
            seen_meme_titles.add(title)
            wm_memes_dedup.append((title, im))
    cal_memes = wm_memes_dedup[:8]
    eval_memes = wm_memes_dedup[8:23]
    print(
        f"  WM counts: dslr={len(eval_dslr)} phone={len(eval_phone)} portrait={len(eval_portrait)} "
        f"retouched={len(eval_retouched)} screens={len(eval_screenshots_wm)} memes={len(eval_memes)}",
        flush=True,
    )

    print("[4/5] Fetching WikiArt and ChartQA...", flush=True)
    wiki_cal = _parallel_download([(r, r["image"]["src"]) for r in fetch_hf_rows("davanstrien/wikiart-resized-sample", "default", "train", [0], length=15) if (r.get("image") or {}).get("src")])[:10]
    wiki_eval = _parallel_download([(r, r["image"]["src"]) for r in fetch_hf_rows("davanstrien/wikiart-resized-sample", "default", "train", [100], length=20) if (r.get("image") or {}).get("src")])[:15]
    chart_cal = _parallel_download([(r, r["image"]["src"]) for r in fetch_hf_rows("HuggingFaceM4/ChartQA", "default", "val", [0], length=12) if (r.get("image") or {}).get("src")])[:8]
    chart_eval = _parallel_download([(r, r["image"]["src"]) for r in fetch_hf_rows("HuggingFaceM4/ChartQA", "default", "test", [0], length=10) if (r.get("image") or {}).get("src")])[:6]

    print("[5/5] Writing Calibration & Evaluation datasets + manifests...", flush=True)
    cal_img_dir = CAL_DIR / "images"
    c_idx = 0
    cal_real_base: list[Image.Image] = []
    cal_ai_base: list[Image.Image] = []

    for mname, items in cal_of.items():
        is_ai = 0 if mname in ("pexels", "laion") else 1
        cat = f"cal_real_{mname}" if is_ai == 0 else f"cal_ai_{mname}"
        for _, im in items:
            c_idx += 1
            cal_records.append(_save_image_record(im, cal_img_dir, f"cal_{c_idx:04d}", is_ai, cat, "OpenFake/validation", mname))
            (cal_real_base if is_ai == 0 else cal_ai_base).append(im)

    for title, im in cal_wm_dslr:
        c_idx += 1
        cal_records.append(_save_image_record(im, cal_img_dir, f"cal_{c_idx:04d}", 0, "cal_real_dslr", "Wikimedia", title))
        cal_real_base.append(im)
    for title, im in cal_wm_phone:
        c_idx += 1
        cal_records.append(_save_image_record(im, cal_img_dir, f"cal_{c_idx:04d}", 0, "cal_real_smartphone", "Wikimedia", title))
        cal_real_base.append(im)
    for r, im in wiki_cal:
        c_idx += 1
        cal_records.append(_save_image_record(im, cal_img_dir, f"cal_{c_idx:04d}", 0, "cal_real_artwork", "WikiArt", r.get("style", "painting")))
    for _, im in chart_cal:
        c_idx += 1
        cal_records.append(_save_image_record(im, cal_img_dir, f"cal_{c_idx:04d}", 0, "cal_real_screenshot", "ChartQA/val", "chart"))
    for title, im in cal_memes:
        c_idx += 1
        cal_records.append(_save_image_record(im, cal_img_dir, f"cal_{c_idx:04d}", 0, "cal_real_meme", "Wikimedia/Memes", title))

    for i in range(min(3, len(cal_real_base))):
        for vname, (vim, vext) in make_variations(cal_real_base[i], i).items():
            c_idx += 1
            cal_records.append(_save_image_record(vim, cal_img_dir, f"cal_{c_idx:04d}", 0, f"cal_{vname}", "CalibrationVar", "real", variation=vname, ext=vext))
    for i in range(min(3, len(cal_ai_base))):
        for vname, (vim, vext) in make_variations(cal_ai_base[i], i + 100).items():
            c_idx += 1
            cal_records.append(_save_image_record(vim, cal_img_dir, f"cal_{c_idx:04d}", 1, f"cal_{vname}", "CalibrationVar", "ai", variation=vname, ext=vext))

    eval_img_dir = EVAL_DIR / "images"
    e_idx = 0
    var_pool_real: list[tuple[str, Image.Image]] = []
    var_pool_ai: list[tuple[str, Image.Image]] = []

    for title, im in eval_dslr[:15]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 0, "real_dslr", "Wikimedia", title))
        if len(var_pool_real) < 4:
            var_pool_real.append(("real_dslr", im))

    for title, im in eval_phone[:15]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 0, "real_smartphone", "Wikimedia", title))
        if len(var_pool_real) < 8:
            var_pool_real.append(("real_smartphone", im))

    docci_rows = eval_test_of["docci"]
    for _, im in docci_rows[:15]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 0, "real_landscape", "OpenFake/test", "docci"))
        if len(var_pool_real) < 11:
            var_pool_real.append(("real_landscape", im))

    for title, im in eval_portrait[:15]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 0, "real_portrait", "Wikimedia", title))
        if len(var_pool_real) < 13:
            var_pool_real.append(("real_portrait", im))

    for r, im in wiki_eval[:15]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 0, "real_artwork", "WikiArt", r.get("style", "painting")))
        if len(var_pool_real) < 14:
            var_pool_real.append(("real_artwork", im))

    eval_screens = [(t, im, "Wikimedia") for t, im in eval_screenshots_wm] + [("chart", im, "ChartQA/test") for _, im in chart_eval]
    for origin, im, src in eval_screens[:15]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 0, "real_screenshot", src, origin))

    for title, im in eval_memes[:15]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 0, "real_meme", "Wikimedia/Memes", title))

    edited_count = 0
    for title, im in eval_retouched[:8]:
        e_idx += 1
        edited_count += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 0, "real_edited", "Wikimedia/Retouched", title))
    for idx_ed, (row, im) in enumerate(docci_rows[15:] + eval_test_of["imagenet"]):
        if edited_count >= 15:
            break
        e_idx += 1
        edited_count += 1
        ed_im = apply_lightroom_edit(im, idx_ed)
        eval_records.append(_save_image_record(ed_im, eval_img_dir, f"eval_{e_idx:04d}", 0, "real_edited", "LightroomEdit", row.get("model", "real")))
        if len(var_pool_real) < 15:
            var_pool_real.append(("real_edited", ed_im))

    for _, im in eval_test_of["midjourney-7"][:20]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 1, "ai_midjourney", "OpenFake/test", "midjourney-7"))
        if len(var_pool_ai) < 3:
            var_pool_ai.append(("ai_midjourney", im))

    for row, im in (eval_test_of["illustrious"][:10] + eval_val_of["sd-3.5"][:14])[:20]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 1, "ai_stable_diffusion", "OpenFake", row.get("model", "sd")))
        if len(var_pool_ai) < 6:
            var_pool_ai.append(("ai_stable_diffusion", im))

    for _, im in eval_test_of["flux.2-klein-9b"][:20]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 1, "ai_flux", "OpenFake/test", "flux.2-klein-9b"))
        if len(var_pool_ai) < 9:
            var_pool_ai.append(("ai_flux", im))

    for _, im in eval_val_of["dalle-3"][:20]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 1, "ai_dalle", "OpenFake/val-holdout", "dalle-3"))
        if len(var_pool_ai) < 12:
            var_pool_ai.append(("ai_dalle", im))

    other_pool: list[tuple[dict[str, Any], Image.Image]] = []
    for gen_key in ("gpt-image-1.5", "gpt-image-2", "ideogram-2.0", "nano-banana-pro", "recraft-v3", "seedream-v5.0", "z-image-turbo"):
        other_pool.extend(eval_test_of[gen_key][:3])
    other_pool.extend(reddit_ai[:5])
    for row, im in other_pool[:20]:
        e_idx += 1
        eval_records.append(_save_image_record(im, eval_img_dir, f"eval_{e_idx:04d}", 1, "ai_other", "OpenFake/test", row.get("model", "other")))
        if len(var_pool_ai) < 15:
            var_pool_ai.append(("ai_other", im))

    for idx_v, (src_cat, base_im) in enumerate(var_pool_real):
        for vname, (vim, vext) in make_variations(base_im, idx_v).items():
            e_idx += 1
            eval_records.append(_save_image_record(vim, eval_img_dir, f"eval_{e_idx:04d}", 0, src_cat, "EvalVariation", src_cat, variation=vname, ext=vext))
    for idx_v, (src_cat, base_im) in enumerate(var_pool_ai):
        for vname, (vim, vext) in make_variations(base_im, idx_v + 50).items():
            e_idx += 1
            eval_records.append(_save_image_record(vim, eval_img_dir, f"eval_{e_idx:04d}", 1, src_cat, "EvalVariation", src_cat, variation=vname, ext=vext))

    CAL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    (CAL_DIR / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in cal_records) + "\n")
    (EVAL_DIR / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in eval_records) + "\n")
    print(f"Done! Calibration={len(cal_records)} images, Evaluation={len(eval_records)} images.", flush=True)


if __name__ == "__main__":
    main()
