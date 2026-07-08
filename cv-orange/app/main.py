"""FastAPI 应用入口。

创建 FastAPI 实例，配置 CORS 中间件，注册路由。
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1.router import api_router
from app.core.config import settings


def create_app() -> FastAPI:
    """
    创建并配置 FastAPI 应用实例。

    流程:
      1. 创建 FastAPI 实例，从 settings 读取应用名称、版本、调试模式
      2. 添加 CORS 中间件，允许前端跨域访问
      3. 注册 v1 版本路由，统一前缀 /api/v1
    """
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        debug=settings.debug,
    )

    # CORS 中间件：允许跨域请求
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 注册 API v1 路由
    app.include_router(api_router, prefix=settings.api_v1_prefix)

    return app


app = create_app()
