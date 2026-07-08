"""Detection endpoint – synchronous URL processing."""

from fastapi import APIRouter, HTTPException

from app.schemas.detection import DetectRequest, DetectResponse, ImageResult, CrownObject
from app.services.detection import process_urls

router = APIRouter(tags=["detection"])


@router.post("/detect/tree", response_model=DetectResponse)
def detect_urls(body: DetectRequest):
    """提交图片链接，同步返回识别结果（树冠编号、轮廓坐标、像素面积）。"""
    if not body.urls:
        raise HTTPException(400, "请提供至少一个图片链接")

    raw_results = process_urls(body.urls)

    results = []
    for r in raw_results:
        objects = [
            CrownObject(
                id=obj["id"],
                class_name=obj.get("class", "tree_crown"),
                confidence=obj.get("confidence", 0.0),
                obb=obj.get("obb", []),
                polygon=obj.get("polygon", []),
                mask_area=obj.get("mask_area", 0),
            )
            for obj in r.get("objects", [])
        ]
        results.append(
            ImageResult(
                image_id=r["image_id"],
                width=r.get("width", 0),
                height=r.get("height", 0),
                objects=objects,
                error=r.get("error"),
            )
        )

    return DetectResponse(results=results)
