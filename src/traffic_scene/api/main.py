"""FastAPI entry point for the Traffic Scene Understanding web application."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from traffic_scene.api.routes import router as api_router
from traffic_scene.api.services.inference_service import inference_service
from traffic_scene.core.config import WEB_DIR, ensure_directories, settings

ensure_directories()


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize runtime directories and optionally warm up models on startup."""
    ensure_directories()
    if settings.warmup_on_startup:
        inference_service.warmup()
    yield


app = FastAPI(
    title="Traffic Scene Understanding",
    version="0.2.0",
    lifespan=lifespan,
)

app.include_router(api_router, prefix="/api")
app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")
app.mount(
    "/uploads",
    StaticFiles(directory=str(settings.resolved_input_dir)),
    name="uploads",
)
app.mount(
    "/outputs",
    StaticFiles(directory=str(settings.resolved_output_dir)),
    name="outputs",
)


@app.get("/")
async def root() -> FileResponse:
    """Serve the web demo landing page."""
    return FileResponse(str(WEB_DIR / "templates" / "index.html"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "traffic_scene.api.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
