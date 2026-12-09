"""ResQOne AI service - image incident classifier (decision support, human approval required).
Run:   uvicorn main:app --reload
Docs:  http://127.0.0.1:8000/docs   (Swagger: upload a photo and see the result)
"""
import io, os, secrets
from contextlib import asynccontextmanager
from fastapi import Depends, FastAPI, File, HTTPException, Security, UploadFile
from fastapi.security import APIKeyHeader
from pydantic import BaseModel
from PIL import Image, UnidentifiedImageError
from predict_image import ImagePredictor

MODEL_PATH = os.environ.get("MODEL_PATH", os.path.join("models", "image_clf_clip_lr.joblib"))
MAX_BYTES = 10 * 1024 * 1024                      # reject uploads over 10 MB
ALLOWED = {"image/jpeg", "image/png", "image/webp", "image/bmp"}

# API keys: set the environment variable API_KEYS (comma-separated, so each client can have its own key and keys can be rotated).
API_KEYS = [k.strip() for k in os.environ.get("API_KEYS", os.environ.get("API_KEY", "")).split(",") if k.strip()]
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

def require_key(key: str = Security(api_key_header)):
    if not API_KEYS:
        raise HTTPException(503, "server has no API key configured")          # fail closed, never run open by mistake
    if not key or not any(secrets.compare_digest(key.encode(), k.encode()) for k in API_KEYS):
        raise HTTPException(401, "invalid or missing API key")

class Prediction(BaseModel):
    is_real: bool
    real_confidence: float
    label: str
    confidence: float
    needs_human_review: bool
    probabilities: dict[str, float]
    model_version: str
    timestamp: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = ImagePredictor(MODEL_PATH)     # load CLIP + classifier ONCE at startup
    yield

app = FastAPI(title="ResQOne AI service", version="0.1.0", lifespan=lifespan,
              docs_url=None if os.environ.get("DISABLE_DOCS") else "/docs", redoc_url=None,
              description="Image incident-type classifier. Output is decision support: confidence below 0.5 is flagged for human review.")

@app.get("/health")
def health():
    return {"status": "ok"}                              # open on purpose: used by the host for health checks

@app.post("/predict/image", response_model=Prediction, dependencies=[Depends(require_key)])
def predict_image(file: UploadFile = File(..., description="A photo (jpg, png, webp or bmp, max 10 MB)")):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"unsupported file type {file.content_type}; send jpg, png, webp or bmp")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image too large (max 10 MB)")
    try:
        im = Image.open(io.BytesIO(data)); im.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "could not read this file as an image")
    return app.state.predictor.predict(im)