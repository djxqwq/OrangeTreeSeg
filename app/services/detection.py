"""Tree crown detection service – orchestrates domain logic without modifying it."""

import csv
import io
import os
import re
import shutil
import threading
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.core.config import settings

# ── in-memory task store ──────────────────────────────────────────
_tasks: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()
_executor = ThreadPoolExecutor(max_workers=2)


def _load_models():
    """Lazy-load YOLO + SAM models (called once per process)."""
    from domain.segment_sam_obb import load_sam_predictor
    from ultralytics import YOLO

    yolo = YOLO(settings.yolo_model_path)
    sam = load_sam_predictor(settings.sam_checkpoint_path)
    return yolo, sam


# module-level cache
_yolo_model = None
_sam_predictor = None


def _get_models():
    global _yolo_model, _sam_predictor
    if _yolo_model is None:
        _yolo_model, _sam_predictor = _load_models()
    return _yolo_model, _sam_predictor


# ── helpers ────────────────────────────────────────────────────────

def _safe_verify(verify_func, original_path, seg_dir, overview_path) -> bool:
    """Call domain verify_multiple_objects with numpy-2-safe color generation and 1-based labels."""
    import domain.verify_segmentation_multi as vf_mod
    import cv2
    from pathlib import Path

    _orig_generate = vf_mod.generate_distinct_colors
    _orig_verify = vf_mod.verify_multiple_objects

    def _safe_colors(n: int):
        colors = []
        for i in range(n):
            hue = int(179 * i / max(n - 1, 1)) if n > 1 else 0
            hsv = np.array([[[hue, 180, 255]]], dtype=np.uint8)
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
            colors.append(tuple(int(c) for c in bgr))
        return colors

    def _verify_with_1based_labels(
        original_path: str,
        segmentation_dir: str,
        output_path: str,
        alpha: float = 0.5,
        show_labels: bool = True,
    ) -> bool:
        """Re-implemented verify with 1-based labels (1, 2, 3...) instead of 0-based."""
        original = cv2.imread(original_path)
        if original is None:
            return False

        original_stem = Path(original_path).stem
        seg_dir = Path(segmentation_dir)
        candidates = sorted(
            seg_dir.glob(f"{original_stem}_obj*.png"),
            key=lambda x: vf_mod.extract_obj_number(x.name)
        )
        if not candidates:
            candidates = sorted(
                seg_dir.glob("obj*.png"),
                key=lambda x: vf_mod.extract_obj_number(x.name)
            )
        if not candidates:
            return False

        colors = _safe_colors(len(candidates))
        result = original.copy()

        for idx, seg_file in enumerate(candidates):
            mask_img = cv2.imread(str(seg_file), cv2.IMREAD_UNCHANGED)
            if mask_img is None:
                continue
            result, mask_binary = vf_mod.overlay_single_mask(
                result, mask_img, colors[idx], alpha=alpha
            )
            if show_labels:
                # Use 1-based label: idx+1
                vf_mod.draw_label_on_mask(
                    result, mask_binary, str(idx + 1), colors[idx]
                )

        cv2.imwrite(output_path, result)
        return True

    try:
        vf_mod.generate_distinct_colors = _safe_colors
        vf_mod.verify_multiple_objects = _verify_with_1based_labels
        return _verify_with_1based_labels(
            original_path=original_path,
            segmentation_dir=seg_dir,
            output_path=overview_path,
            alpha=0.4,
            show_labels=True,
        )
    except Exception as e:
        print(f"[verify] {e}")
        return False
    finally:
        vf_mod.generate_distinct_colors = _orig_generate
        vf_mod.verify_multiple_objects = _orig_verify


def _parse_obj_info(filename: str) -> tuple[int, float]:
    """Parse object index and confidence from seg output filename."""
    m = re.search(r"_obj(\d+)_conf([\d.]+?)\.png", filename)
    if m:
        return int(m.group(1)), float(m.group(2))
    return 0, 0.0


def _calc_mask_area(mask_path: str) -> int:
    """Count white pixels in alpha channel → relative pixel area."""
    img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if img is None or img.shape[2] < 4:
        return 0
    alpha = img[:, :, 3]
    return int(np.count_nonzero(alpha > 128))


def _get_image_size(path: str) -> tuple[int, int]:
    img = cv2.imread(path)
    if img is None:
        return 0, 0
    return img.shape[1], img.shape[0]


# ── single-image pipeline ──────────────────────────────────────────

def _process_single_image(
    image_path: str,
    work_dir: str,
    conf: float,
    iou: float,
    max_side: int,
) -> dict[str, Any]:
    """
    Run detection + visualisation on one image.
    Returns structured result dict.
    """
    from domain.segment_sam_obb import segment_with_obb_detection
    from domain.verify_segmentation_multi import verify_multiple_objects

    yolo, sam = _get_models()

    # Monkey-patch: YOLO default max_det=300, override to allow more detections
    _orig_predict = yolo.predict

    def _predict_with_max_det(*args, **kwargs):
        kwargs.setdefault("max_det", 10000)
        return _orig_predict(*args, **kwargs)

    yolo.predict = _predict_with_max_det

    stem = Path(image_path).stem
    w, h = _get_image_size(image_path)
    seg_dir = os.path.join(work_dir, "segments")
    os.makedirs(seg_dir, exist_ok=True)

    result: dict[str, Any] = {
        "image_name": Path(image_path).name,
        "stem": stem,
        "width": w,
        "height": h,
        "crowns": [],
        "error": None,
    }

    # 1) segment
    try:
        count = segment_with_obb_detection(
            yolo_model=yolo,
            sam_predictor=sam,
            image_path=image_path,
            output_dir=seg_dir,
            conf=conf,
            iou=iou,
            max_side=max_side,
        )
    except Exception as e:
        result["error"] = f"分割失败: {e}"
        return result

    # 2) find output files
    seg_files = sorted(
        [f for f in os.listdir(seg_dir) if f.startswith(stem) and f.endswith(".png")],
        key=lambda x: _parse_obj_info(x)[0],
    )

    for sf in seg_files:
        idx, conf_val = _parse_obj_info(sf)
        mask_path = os.path.join(seg_dir, sf)
        area = _calc_mask_area(mask_path)

        # approximate center from mask
        mask_img = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask_img is not None:
            alpha = mask_img[:, :, 3] if mask_img.shape[2] == 4 else mask_img
            m = cv2.moments((alpha > 128).astype(np.uint8))
            cx = int(m["m10"] / m["m00"]) if m["m00"] > 0 else 0
            cy = int(m["m01"] / m["m00"]) if m["m00"] > 0 else 0
        else:
            cx, cy = 0, 0

        # build per-crown relative path for the split-out file
        crown_dir = str(idx + 1)
        dst_name = f"{idx + 1}.png"
        rel_seg = f"{crown_dir}/{dst_name}"

        result["crowns"].append({
            "id": idx + 1,  # 1-based display
            "confidence": round(conf_val, 4),
            "center_x": cx,
            "center_y": cy,
            "area": area,
            "seg_filename": sf,
            "rel_path": rel_seg,
        })

    # 3) visualisation overview
    if count > 0:
        overview_path = os.path.join(work_dir, "全景标注图.png")
        _safe_verify(verify_multiple_objects, image_path, seg_dir, overview_path)
        result["has_overview"] = os.path.exists(overview_path)
    else:
        result["has_overview"] = False

    # 4) copy crown seg files into individual dirs + write per-crown csv
    for c in result["crowns"]:
        crown_dir_path = os.path.join(work_dir, str(c["id"]))
        os.makedirs(crown_dir_path, exist_ok=True)
        src = os.path.join(seg_dir, c["seg_filename"])
        dst = os.path.join(crown_dir_path, f"{c['id']}.png")
        if os.path.exists(src):
            shutil.copy2(src, dst)

        # per-crown csv
        _write_csv(os.path.join(crown_dir_path, f"{c['id']}.csv"), [c])

    # 5) all-crowns csv
    if result["crowns"]:
        _write_csv(os.path.join(work_dir, "数据汇总.csv"), result["crowns"])
    else:
        # empty csv with headers
        _write_csv(os.path.join(work_dir, "数据汇总.csv"), [])

    return result


def _write_csv(path: str, crowns: list[dict]):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["树冠编号", "中心X坐标", "中心Y坐标", "相对像素面积", "置信度"])
        for c in crowns:
            w.writerow([c["id"], c["center_x"], c["center_y"], c["area"], c["confidence"]])


# ── task lifecycle ─────────────────────────────────────────────────

def create_task(
    local_paths: list[str],
    conf: float | None = None,
    iou: float | None = None,
    max_side: int | None = None,
) -> str:
    task_id = uuid.uuid4().hex[:12]
    with _lock:
        _tasks[task_id] = {
            "status": "pending",
            "progress": 0,
            "total": len(local_paths),
            "results": [],
            "work_dir": os.path.join(settings.output_base_dir, task_id),
        }
    _executor.submit(
        _run_task,
        task_id,
        local_paths,
        conf or settings.default_conf,
        iou or settings.default_iou,
        max_side or settings.max_image_side,
    )
    return task_id


def _run_task(task_id: str, paths: list[str], conf: float, iou: float, max_side: int):
    with _lock:
        t = _tasks.get(task_id)
        if not t:
            return
        t["status"] = "processing"

    work_dir = os.path.join(settings.output_base_dir, task_id)
    os.makedirs(work_dir, exist_ok=True)

    results = []
    for i, p in enumerate(paths):
        # Create per-image subdirectory named by 1-based index
        img_dir_name = str(i + 1)
        img_work_dir = os.path.join(work_dir, img_dir_name)
        os.makedirs(img_work_dir, exist_ok=True)

        try:
            img_copy = os.path.join(img_work_dir, Path(p).name)
            if p != img_copy:
                shutil.copy2(p, img_copy)
            r = _process_single_image(img_copy, img_work_dir, conf, iou, max_side)
            results.append(r)
        except Exception as e:
            results.append({
                "image_name": Path(p).name,
                "stem": Path(p).stem,
                "width": 0,
                "height": 0,
                "crowns": [],
                "error": str(e),
            })

        with _lock:
            if task_id in _tasks:
                _tasks[task_id]["progress"] = i + 1
                _tasks[task_id]["results"] = results

    with _lock:
        if task_id in _tasks:
            _tasks[task_id]["status"] = "done"
            _tasks[task_id]["results"] = results


def get_task(task_id: str) -> dict | None:
    with _lock:
        return _tasks.get(task_id)


def get_task_image_path(task_id: str, image_name: str) -> str | None:
    d = os.path.join(settings.output_base_dir, task_id)
    if not os.path.isdir(d):
        return None
    # Find the subdir that contains the original image file
    for item in os.listdir(d):
        subdir = os.path.join(d, item)
        if not os.path.isdir(subdir):
            continue
        if os.path.exists(os.path.join(subdir, image_name)):
            overview = os.path.join(subdir, "全景标注图.png")
            if os.path.exists(overview):
                return overview
    return None


def get_crown_image_path(task_id: str, image_name: str, crown_id: int) -> str | None:
    d = os.path.join(settings.output_base_dir, task_id)
    for item in os.listdir(d):
        subdir = os.path.join(d, item)
        if not os.path.isdir(subdir):
            continue
        if os.path.exists(os.path.join(subdir, image_name)):
            p = os.path.join(subdir, str(crown_id), f"{crown_id}.png")
            if os.path.exists(p):
                return p
    return None


def build_zip(task_id: str, selected: list[str] | None = None) -> str | None:
    """Build a zip file for the task.  `selected` is a list of image indices to include."""
    d = os.path.join(settings.output_base_dir, task_id)
    if not os.path.isdir(d):
        return None

    zip_path = os.path.join(d, "result.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, dirs, files in os.walk(d):
            for fn in files:
                if fn == "result.zip":
                    continue
                # skip seg source dir (already split into crown dirs)
                if "segments" in root.split(os.sep):
                    continue
                full = os.path.join(root, fn)
                arcname = os.path.relpath(full, d)

                # filter by selected image indices
                if selected:
                    # arcname like "0/1.png" or "全景标注图.png"
                    parts = Path(arcname).parts
                    if len(parts) >= 2 and parts[0].isdigit():
                        # crown file, check if parent dir (image index) is selected
                        matched = int(parts[0]) in [int(s) for s in selected]
                    else:
                        # overview/summary files - include if any selected
                        matched = True
                    if not matched:
                        continue

                zf.write(full, arcname)

    return zip_path


def cleanup_task(task_id: str):
    d = os.path.join(settings.output_base_dir, task_id)
    if os.path.isdir(d):
        shutil.rmtree(d, ignore_errors=True)
    with _lock:
        _tasks.pop(task_id, None)
