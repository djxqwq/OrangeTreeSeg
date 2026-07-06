"""Detection request / response schemas."""

from pydantic import BaseModel, Field


class DetectRequest(BaseModel):
    urls: list[str] = Field(default_factory=list, description="网络图片链接列表")
    conf: float = Field(default=0.5, ge=0.01, le=1.0)
    iou: float = Field(default=0.5, ge=0.01, le=1.0)
    max_side: int = Field(default=1024, ge=256, le=4096)


class CrownInfo(BaseModel):
    id: int
    confidence: float
    center_x: int
    center_y: int
    area: int
    rel_path: str = ""


class ImageResult(BaseModel):
    image_name: str
    stem: str
    width: int
    height: int
    crowns: list[CrownInfo] = []
    has_overview: bool = False
    error: str | None = None


class TaskStatus(BaseModel):
    task_id: str
    status: str  # pending | processing | done
    progress: int
    total: int
    results: list[ImageResult] = []


class DownloadRequest(BaseModel):
    selected_images: list[str] = Field(default_factory=list)
