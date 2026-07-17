from __future__ import annotations

import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import UploadFile

from app.config import IMAGE_EXTENSIONS, INPUT_DIR


async def save_uploaded_media(upload: UploadFile) -> tuple[str, str]:
    file_name = upload.filename or "upload"
    suffix = Path(file_name).suffix.lower()
    if suffix not in IMAGE_EXTENSIONS:
        raise ValueError("Unsupported image format")

    file_stem = Path(file_name).stem
    target_path = INPUT_DIR / f"{file_stem}_{uuid.uuid4().hex}{suffix}"
    content = await upload.read()

    if not content:
        raise ValueError("Uploaded file is empty")

    # Validate image file
    image_array = np.frombuffer(content, dtype=np.uint8)
    if cv2.imdecode(image_array, cv2.IMREAD_COLOR) is None:
        raise ValueError("Uploaded file is not a valid image")

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("wb") as output_file:
        output_file.write(content)

    return str(target_path), "image"
