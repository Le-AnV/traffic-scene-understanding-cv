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


UPLOAD_ROOT = _resolve_path(os.getenv("UPLOAD_ROOT"), APP_DIR / "storage")
INPUT_DIR = _resolve_path(os.getenv("INPUT_DIR"), UPLOAD_ROOT / "input")
OUTPUT_DIR = _resolve_path(os.getenv("OUTPUT_DIR"), UPLOAD_ROOT / "output")

SEGMENTATION_MODEL_PATH = str(
    _resolve_path(
        os.getenv("SEGMENTATION_MODEL_PATH"),
        BASE_DIR / "modeling" / "checkpoints" / "best_unet_model.pth",
    )
)
DEPTH_MODEL_PATH = str(
    _resolve_path(
        os.getenv("DEPTH_MODEL_PATH"),
        BASE_DIR / "pretrained_models" / "dpt_hybrid_384.pt",
    )
)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY", "")
AWS_REGION = os.getenv("AWS_REGION", "ap-southeast-1")
AWS_S3_BUCKET = os.getenv("AWS_S3_BUCKET", "scene-understanding")
S3_ROOT_PREFIX = os.getenv("S3_ROOT_PREFIX", "storage").strip("/")
S3_INPUT_PREFIX = os.getenv("S3_INPUT_PREFIX", f"{S3_ROOT_PREFIX}/input").strip("/")
S3_OUTPUT_PREFIX = os.getenv("S3_OUTPUT_PREFIX", f"{S3_ROOT_PREFIX}/output").strip("/")
S3_MODEL_PREFIX = os.getenv("S3_MODEL_PREFIX", f"{S3_ROOT_PREFIX}/models").strip("/")
S3_ENABLED = bool(AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY)

S3_MODEL_FILES = {
    "segmentation": os.getenv("S3_SEGMENTATION_MODEL_FILE", "best_unet_model.pth"),
    "depth": os.getenv("S3_DEPTH_MODEL_FILE", "dpt_hybrid_384.pt"),
}


def ensure_directories() -> None:
    for directory in (INPUT_DIR, OUTPUT_DIR):
        directory.mkdir(parents=True, exist_ok=True)
