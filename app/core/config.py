"""Global configuration via pydantic-settings."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    app_name: str = "cv-orange"
    app_version: str = "0.1.0"
    debug: bool = False

    api_v1_prefix: str = "/api/v1"

    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    host: str = "0.0.0.0"
    port: int = 8000

    # Models
    yolo_model_path: str = "models/best.pt"
    sam_checkpoint_path: str = "models/sam_vit_h_4b8939.pth"

    # Detection
    default_conf: float = 0.5
    default_iou: float = 0.5
    max_image_side: int = 1024

    # Storage
    output_base_dir: str = "./output"
    max_upload_size_mb: int = 50


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
