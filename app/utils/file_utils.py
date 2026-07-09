from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

from fastapi import UploadFile

from app.config import ALLOWED_EXTENSIONS


async def save_uploaded_image(upload: UploadFile) -> str:
    file_name = upload.filename or "upload"
    suffix = Path(file_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported image format")

    file_stem = Path(file_name).stem
    temp_file = tempfile.NamedTemporaryFile(
        prefix=f"{file_stem}_{uuid.uuid4().hex}_",
        suffix=suffix,
        delete=False,
    )
    temp_path = Path(temp_file.name)
    temp_file.close()

    content = await upload.read()
    with temp_path.open("wb") as output_file:
        output_file.write(content)

    return str(temp_path)
