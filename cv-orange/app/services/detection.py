"""Tree crown detection service – synchronous, polygon-based output."""

import re
import tempfile
from pathlib import Path
from typing import Any

import requests

from app.core.config import settings

# ── model cache ────────────────────────────────────────────────────

_yolo_model = None
_sam_predictor = None


def _load_models():
    """Lazy-load YOLO + SAM models (called once per process)."""
    from domain.segment_sam_obb import load_sam_predictor
    from ultralytics import YOLO

    yolo = YOLO(settings.yolo_model_path)
    sam = load_sam_predictor(settings.sam_checkpoint_path)
    return yolo, sam


def _get_models():
    global _yolo_model, _sam_predictor
    if _yolo_model is None:
        _yolo_model, _sam_predictor = _load_models()
    return _yolo_model, _sam_predictor


# ── single-image pipeline ──────────────────────────────────────────

def _process_single_image(image_path: str) -> dict[str, Any]:
    """Run detection on one image. Returns structured result dict with polygons."""
    from domain.segment_sam_obb import segment_with_obb_detection_structured

    yolo, sam = _get_models()

    _orig_predict = yolo.predict

    def _predict_with_max_det(*args, **kwargs):
        kwargs.setdefault("max_det", 10000)
        return _orig_predict(*args, **kwargs)

    yolo.predict = _predict_with_max_det

    try:
        result = segment_with_obb_detection_structured(
            yolo_model=yolo,
            sam_predictor=sam,
            image_path=image_path,
            conf=settings.default_conf,
            iou=settings.default_iou,
            max_side=settings.max_image_side,
        )
        result["error"] = None
    except Exception as e:
        result = {
            "image_id": Path(image_path).name,
            "width": 0,
            "height": 0,
            "objects": [],
            "error": f"分割失败: {e}",
        }

    return result


# ── public API ─────────────────────────────────────────────────────

def process_urls(urls: list[str]) -> list[dict[str, Any]]:
    """Download images from URLs and run synchronous detection. Returns results list."""
    local_paths: list[str] = []
    results: list[dict[str, Any]] = []

    ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

    for url in urls:
        try:
            resp = requests.get(url, timeout=30, stream=True)
            resp.raise_for_status()

            ct = resp.headers.get("content-type", "")
            ext = ".jpg"
            for e in ALLOWED_EXTENSIONS:
                if e[1:] in ct:
                    ext = e
                    break

            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=ext)
            for chunk in resp.iter_content(8192):
                tmp.write(chunk)
            tmp.close()
            local_paths.append(tmp.name)
        except Exception:
            results.append({
                "image_id": url.split("/")[-1] or url,
                "width": 0,
                "height": 0,
                "objects": [],
                "error": f"链接无法访问: {url}",
            })

    for p in local_paths:
        try:
            r = _process_single_image(p)
            results.append(r)
        except Exception as e:
            results.append({
                "image_id": Path(p).name,
                "width": 0,
                "height": 0,
                "objects": [],
                "error": str(e),
            })

    return results
