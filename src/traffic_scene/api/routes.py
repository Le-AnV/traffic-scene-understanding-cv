"""REST API routes for health checks, prediction, and result retrieval."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, File, HTTPException, UploadFile

from traffic_scene.api.schemas import HealthResponse, PredictResponse
from traffic_scene.api.services.inference_service import inference_service
from traffic_scene.api.utils.file_utils import save_uploaded_media

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return service liveness status."""
    return HealthResponse(status="ok")


@router.post("/predict", response_model=PredictResponse)
async def predict(file: Annotated[UploadFile, File(...)]) -> dict[str, Any]:
    """Accept an uploaded image and run the scene understanding pipeline."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")

    try:
        media_path, media_type = await save_uploaded_media(file)
        logger.info("Saved uploaded media to %s", media_path)
        logger.info("File exists: %s", Path(media_path).exists())
        return inference_service.process_media(media_path, media_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        logger.exception("Uploaded media could not be read: %s", exc)
        raise HTTPException(
            status_code=400,
            detail="Uploaded media could not be read",
        ) from exc
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        logger.exception("Unhandled error during /predict: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/result/{media_id}", response_model=PredictResponse)
async def get_result(media_id: str) -> dict[str, Any]:
    """Retrieve previously computed inference outputs by media identifier."""
    result = inference_service.get_result(media_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Result not found")
    return result
