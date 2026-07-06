"""Detection and download endpoints."""

import os
import tempfile
from pathlib import Path

import requests
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from app.core.config import settings
from app.schemas.detection import (
    CrownInfo,
    DetectRequest,
    DownloadRequest,
    ImageResult,
    TaskStatus,
)
from app.services.detection import (
    build_zip,
    cleanup_task,
    create_task,
    get_crown_image_path,
    get_task,
    get_task_image_path,
)

router = APIRouter(tags=["detection"])

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


# ── file upload ────────────────────────────────────────────────────

@router.post("/detect/upload", response_model=dict)
async def detect_upload(
    files: list[UploadFile] = File(...),
    conf: float = Form(settings.default_conf),
    iou: float = Form(settings.default_iou),
    max_side: int = Form(settings.max_image_side),
):
    """Upload local images and start detection."""
    local_paths = []
    failed: list[str] = []

    for f in files:
        ext = Path(f.filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            failed.append(f"{f.filename} (格式不支持)")
            continue

        tmp_dir = tempfile.mkdtemp()
        tmp_path = os.path.join(tmp_dir, f.filename)
        try:
            content = await f.read()
            if len(content) > settings.max_upload_size_mb * 1024 * 1024:
                failed.append(f"{f.filename} (文件过大)")
                shutil.rmtree(tmp_dir, ignore_errors=True)
                continue
            with open(tmp_path, "wb") as tmpf:
                tmpf.write(content)
            local_paths.append(tmp_path)
        except Exception:
            failed.append(f"{f.filename} (读取失败)")
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if not local_paths:
        raise HTTPException(400, f"无有效图片文件。失败: {failed}")

    task_id = create_task(local_paths, conf=conf, iou=iou, max_side=max_side)
    return {"task_id": task_id, "failed": failed}


# ── URL input ──────────────────────────────────────────────────────

@router.post("/detect/urls", response_model=dict)
async def detect_urls(body: DetectRequest):
    """Submit image URLs and start detection."""
    if not body.urls:
        raise HTTPException(400, "请提供至少一个图片链接")

    local_paths = []
    failed: list[str] = []

    for url in body.urls:
        try:
            resp = requests.get(url, timeout=30, stream=True)
            resp.raise_for_status()

            # guess extension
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
            failed.append(url)

    if not local_paths:
        raise HTTPException(400, f"所有链接均无法访问。失败: {failed}")

    task_id = create_task(local_paths, conf=body.conf, iou=body.iou, max_side=body.max_side)
    return {"task_id": task_id, "failed": failed}


# ── status ─────────────────────────────────────────────────────────

@router.get("/task/{task_id}", response_model=TaskStatus)
async def get_task_status(task_id: str):
    t = get_task(task_id)
    if not t:
        raise HTTPException(404, "任务不存在")
    return TaskStatus(
        task_id=task_id,
        status=t["status"],
        progress=t["progress"],
        total=t["total"],
        results=[_to_image_result(r) for r in t.get("results", [])],
    )


def _to_image_result(r: dict) -> ImageResult:
    crowns = [
        CrownInfo(
            id=c["id"],
            confidence=c["confidence"],
            center_x=c["center_x"],
            center_y=c["center_y"],
            area=c["area"],
            rel_path=c["rel_path"],
        )
        for c in r.get("crowns", [])
    ]
    return ImageResult(
        image_name=r["image_name"],
        stem=r["stem"],
        width=r.get("width", 0),
        height=r.get("height", 0),
        crowns=crowns,
        has_overview=r.get("has_overview", False),
        error=r.get("error"),
    )


# ── image serving ──────────────────────────────────────────────────

@router.get("/task/{task_id}/overview/{image_name}")
async def serve_overview(task_id: str, image_name: str):
    path = get_task_image_path(task_id, image_name)
    if not path:
        raise HTTPException(404, "全景图不存在")
    return FileResponse(path, media_type="image/png")


@router.get("/task/{task_id}/crown/{image_name}/{crown_id}")
async def serve_crown(task_id: str, image_name: str, crown_id: int):
    path = get_crown_image_path(task_id, image_name, crown_id)
    if not path:
        raise HTTPException(404, "分割图不存在")
    return FileResponse(path, media_type="image/png")


# ── download ───────────────────────────────────────────────────────

@router.post("/task/{task_id}/download")
async def download_zip(task_id: str, body: DownloadRequest):
    t = get_task(task_id)
    if not t or t["status"] != "done":
        raise HTTPException(400, "任务未完成")
    zp = build_zip(task_id, body.selected_images if body.selected_images else None)
    if not zp:
        raise HTTPException(500, "打包失败")
    return FileResponse(
        zp,
        media_type="application/zip",
        filename="树冠识别结果.zip",
        headers={"Content-Disposition": "attachment; filename*=UTF-8''%E6%A0%91%E5%86%A0%E8%AF%86%E5%88%AB%E7%BB%93%E6%9E%9C.zip"},
    )


@router.delete("/task/{task_id}")
async def delete_task(task_id: str):
    cleanup_task(task_id)
    return {"ok": True}
