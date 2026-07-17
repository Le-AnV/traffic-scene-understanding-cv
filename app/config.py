import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env", override=False)


def _resolve_path(value: str | None, default: Path) -> Path:
    if not value:
        return default
    path = Path(value)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path


LOCAL_ONLY = os.getenv("LOCAL_ONLY", "true").lower() in {"1", "true", "yes", "on"}
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
DEBUG = os.getenv("DEBUG", "false").lower() in {"1", "true", "yes", "on"}

UPLOAD_ROOT = _resolve_path(os.getenv("UPLOAD_ROOT"), APP_DIR / "storage")
INPUT_DIR = _resolve_path(os.getenv("INPUT_DIR"), UPLOAD_ROOT / "input")
OUTPUT_DIR = _resolve_path(os.getenv("OUTPUT_DIR"), BASE_DIR / "outputs")
MODEL_DIR = _resolve_path(os.getenv("MODEL_DIR"), BASE_DIR / "checkpoints")

SEGMENTATION_MODEL_PATH = str(
    _resolve_path(
        os.getenv("SEGMENTATION_MODEL_PATH"),
        MODEL_DIR / "best_unet_model.pth",
    )
)
DEPTH_MODEL_PATH = str(
    _resolve_path(
        os.getenv("DEPTH_MODEL_PATH"),
        MODEL_DIR / "dpt_hybrid_384.pt",
    )
)

ALLOWED_MEDIA_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def ensure_directories() -> None:
    for directory in (INPUT_DIR, OUTPUT_DIR, MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
