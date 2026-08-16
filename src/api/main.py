"""
FastAPI application entrypoint.

Run locally with:
    uvicorn src.api.main:app --reload
"""

from fastapi import FastAPI

from src.api.routers import health
from src.core.config import get_settings

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
)

app.include_router(health.router, prefix=settings.api_v1_prefix)
