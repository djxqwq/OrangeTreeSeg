"""全局配置模块。

使用 pydantic-settings 从 .env 文件和环境变量中读取配置。
"""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    全局配置类。

    从 .env 文件和环境变量中读取配置，支持：
    - 应用基本信息（名称、版本、调试模式）
    - 服务器配置（主机、端口）
    - CORS 配置
    - 模型路径（YOLO、SAM）
    - 检测参数（置信度、IOU、最大边长）
    """
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # 应用基本信息
    app_name: str = "cv-orange"
    app_version: str = "0.1.0"
    debug: bool = False

    # API 路由前缀
    api_v1_prefix: str = "/api/v1"

    # CORS 配置
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    # 服务器配置
    host: str = "0.0.0.0"
    port: int = 8000

    # 模型路径
    yolo_model_path: str = "models/best.pt"
    sam_checkpoint_path: str = "models/sam_vit_h_4b8939.pth"

    # 检测参数
    default_conf: float = 0.5
    default_iou: float = 0.5
    max_image_side: int = 1024


@lru_cache
def get_settings() -> Settings:
    """
    获取配置实例（单例模式）。
    使用 lru_cache 缓存，避免重复创建。
    """
    return Settings()


settings = get_settings()
