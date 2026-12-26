"""Manual functional verification script for upload validation and inference service."""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

from PIL import Image

from traffic_scene.api.services.inference_service import inference_service
from traffic_scene.api.utils.file_utils import save_uploaded_media
from traffic_scene.core.config import IMAGE_EXTENSIONS


class MockUploadFile:
    """Minimal UploadFile stand-in for manual upload tests."""

    def __init__(self, file_path: str, filename: str | None = None) -> None:
        self.file_path = file_path
        self.filename = filename or Path(file_path).name

    async def read(self) -> bytes:
        return Path(self.file_path).read_bytes()


def test_supported_image_formats() -> None:
    """Verify configured image extensions exclude video formats."""
    expected_formats = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    assert expected_formats == IMAGE_EXTENSIONS
    video_formats = {".mp4", ".avi", ".mov", ".mkv"}
    assert not IMAGE_EXTENSIONS.intersection(video_formats)


def test_valid_image_upload() -> None:
    """Verify valid JPEG and PNG uploads are accepted and persisted."""
    for fmt in (".jpg", ".png"):
        with tempfile.NamedTemporaryFile(suffix=fmt, delete=False) as tmp:
            image = Image.new("RGB", (200, 200), color="blue")
            save_format = "JPEG" if fmt == ".jpg" else "PNG"
            image.save(tmp.name, save_format)
            tmp_path = Path(tmp.name)

        try:
            upload_file = MockUploadFile(str(tmp_path))
            media_path, media_type = asyncio.run(save_uploaded_media(upload_file))  # type: ignore[arg-type]
            assert media_type == "image"
            assert Path(media_path).exists()
            Path(media_path).unlink(missing_ok=True)
        finally:
            tmp_path.unlink(missing_ok=True)


def test_invalid_file_rejection() -> None:
    """Verify unsupported file extensions raise ValueError."""
    for ext in (".mp4", ".txt", ".doc"):
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(b"fake file content")
            tmp_path = Path(tmp.name)

        try:
            upload_file = MockUploadFile(str(tmp_path))
            try:
                asyncio.run(save_uploaded_media(upload_file))  # type: ignore[arg-type]
                raise AssertionError(f"Expected rejection for {ext}")
            except ValueError:
                pass
        finally:
            tmp_path.unlink(missing_ok=True)


def test_corrupted_image_rejection() -> None:
    """Verify non-image content with an image extension raises ValueError."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(b"This is not a valid image file")
        tmp_path = Path(tmp.name)

    try:
        upload_file = MockUploadFile(str(tmp_path))
        try:
            asyncio.run(save_uploaded_media(upload_file))  # type: ignore[arg-type]
            raise AssertionError("Expected rejection for corrupted image")
        except ValueError:
            pass
    finally:
        tmp_path.unlink(missing_ok=True)


def test_empty_file_rejection() -> None:
    """Verify zero-byte uploads raise ValueError."""
    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        upload_file = MockUploadFile(str(tmp_path))
        try:
            asyncio.run(save_uploaded_media(upload_file))  # type: ignore[arg-type]
            raise AssertionError("Expected rejection for empty file")
        except ValueError:
            pass
    finally:
        tmp_path.unlink(missing_ok=True)


def test_error_handling_missing_file() -> None:
    """Verify processing a missing file raises FileNotFoundError."""
    try:
        inference_service.process_media("/path/that/does/not/exist.jpg", "image")
        raise AssertionError("Expected FileNotFoundError for missing file")
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    try:
        test_supported_image_formats()
        test_valid_image_upload()
        test_invalid_file_rejection()
        test_corrupted_image_rejection()
        test_empty_file_rejection()
        test_error_handling_missing_file()
        print("Manual functional checks passed.")
    except Exception as exc:
        print(f"Manual functional check failed: {exc}")
        sys.exit(1)
