from fastapi import APIRouter, File, HTTPException, UploadFile

from app.services.inference_service import inference_service
from app.utils.file_utils import save_uploaded_image

router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, object]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file selected")

    try:
        image_path = await save_uploaded_image(file)
        result = inference_service.process_image(image_path)
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=400, detail="Uploaded image could not be read"
        ) from exc
    except (
        Exception
    ) as exc:  # pragma: no cover - defensive handling for runtime failures
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/result/{image_id}")
async def get_result(image_id: str) -> dict[str, object]:
    result = inference_service.get_result(image_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Result not found")
    return result
