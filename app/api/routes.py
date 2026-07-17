import logging
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.inference_service import inference_service
from app.utils.file_utils import save_uploaded_media

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")

    try:
        media_path, media_type = await save_uploaded_media(file)
        logger.info("Saved uploaded media to %s", media_path)
        logger.info("File exists: %s", Path(media_path).exists())
        result = inference_service.process_media(media_path, media_type)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        logger.exception("Uploaded media could not be read: %s", exc)
        raise HTTPException(
            status_code=400, detail="Uploaded media could not be read"
        ) from exc
    except (
        Exception
    ) as exc:  # pragma: no cover - defensive handling for runtime failures
        logger.exception("Unhandled error during /predict: %s", exc)
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/result/{media_id}")
async def get_result(media_id: str) -> dict[str, object]:
    result = inference_service.get_result(media_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Result not found")
    return result
