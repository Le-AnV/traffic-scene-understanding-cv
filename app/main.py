from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router as api_router
from app.config import APP_DIR, INPUT_DIR, OUTPUT_DIR, ensure_directories

ensure_directories()

app = FastAPI(title="Traffic Scene Understanding", version="1.0.0")

app.include_router(api_router, prefix="/api")
app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")
app.mount("/uploads", StaticFiles(directory=str(INPUT_DIR)), name="uploads")
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")


@app.get("/")
async def root() -> FileResponse:
    return FileResponse(str(APP_DIR / "templates" / "index.html"))
