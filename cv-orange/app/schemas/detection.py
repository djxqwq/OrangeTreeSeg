"""Detection request / response schemas."""

from pydantic import BaseModel, Field


class DetectRequest(BaseModel):
    urls: list[str] = Field(..., min_length=1, description="图片链接列表")


class CrownObject(BaseModel):
    id: int = Field(description="树冠编号，从1开始")
    class_name: str = Field(default="tree_crown", description="类别")
    confidence: float = Field(description="置信度")
    obb: list[list[int]] = Field(description="旋转包围盒4个顶点 [[x1,y1],...]")
    polygon: list[list[int]] = Field(description="树冠轮廓多边形坐标点 [[x1,y1],...]")
    mask_area: int = Field(description="树冠相对像素面积")


class ImageResult(BaseModel):
    image_id: str = Field(description="图片文件名")
    width: int = Field(description="原图原始像素宽度")
    height: int = Field(description="原图原始像素高度")
    objects: list[CrownObject] = Field(default_factory=list)
    error: str | None = Field(default=None, description="错误信息")


class DetectResponse(BaseModel):
    results: list[ImageResult] = Field(default_factory=list)
