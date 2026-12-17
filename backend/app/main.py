"""FastAPI application for AgroGuard plant disease detection."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.app.schemas import HealthResponse, ModelInfoResponse, PredictResponse
from backend.app.service import AgroGuardService, ImageValidationError, validate_and_decode_image

_service: Optional[AgroGuardService] = None


def get_service() -> AgroGuardService:
    global _service
    if _service is None:
        _service = AgroGuardService()
    return _service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    get_service()
    yield


app = FastAPI(
    title="AgroGuard API",
    description="Calibrated, Explainable MobileNetV2 Plant Disease Detection API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(ImageValidationError)
async def handle_image_validation_error(_request: Request, exc: ImageValidationError):
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.code, "detail": exc.message},
    )


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    svc = get_service()
    return HealthResponse(
        status="ok",
        model_loaded=svc.model is not None,
        device=str(svc.device),
        source_experiment=svc.source_experiment,
        num_classes=len(svc.classes),
    )


@app.get("/api/model-info", response_model=ModelInfoResponse)
def model_info() -> ModelInfoResponse:
    svc = get_service()
    return ModelInfoResponse(
        name="AgroGuard MobileNetV2",
        backbone="linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification",
        source_experiment=svc.source_experiment,
        norm_mode=svc.norm_mode,
        temperature=round(svc.temperature, 4),
        default_confidence_threshold=svc.confidence_threshold,
        default_entropy_threshold=svc.entropy_threshold,
        num_classes=len(svc.classes),
        classes=svc.classes,
    )


@app.post("/api/predict", response_model=PredictResponse)
async def predict(
    file: UploadFile = File(...),
    confidence_threshold: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    entropy_threshold: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    include_gradcam: bool = Query(default=True),
) -> PredictResponse:
    raw = await file.read()
    image = validate_and_decode_image(raw, filename=file.filename or "upload")
    svc = get_service()
    result = svc.predict(
        image=image,
        filename=file.filename or "upload.jpg",
        confidence_threshold=confidence_threshold,
        entropy_threshold=entropy_threshold,
        include_gradcam=include_gradcam,
    )
    return PredictResponse(**result)


FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def serve_frontend():
        return FileResponse(str(FRONTEND_DIR / "index.html"))
