"""
Health endpoints.

- /health       : liveness probe. Answers "is the process running?".
- /health/ready : readiness probe. Answers "is the app ready to serve traffic?".

In later phases, /health/ready will also check downstream dependencies
(database, vector store, LLM provider reachability, etc.). For Phase 1,
there are no external dependencies yet, so it simply confirms the app
and its configuration loaded correctly.
"""

from fastapi import APIRouter, Depends

from src.core.config import Settings, get_settings

router = APIRouter(tags=["health"])


@router.get("/health")
def health() -> dict:
    """Liveness check. Should always return 200 if the process is up."""
    return {"status": "ok"}


@router.get("/health/ready")
def health_ready(settings: Settings = Depends(get_settings)) -> dict:
    """Readiness check.

    For Phase 1 (no database/vector store/LLM yet), readiness simply
    confirms that application settings loaded successfully. Future phases
    will extend the `checks` dict with real dependency checks.
    """
    checks = {
        "config_loaded": True,
    }
    ready = all(checks.values())

    return {
        "status": "ready" if ready else "not_ready",
        "environment": settings.environment,
        "version": settings.app_version,
        "checks": checks,
    }
