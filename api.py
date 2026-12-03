"""Простой HTTP API для работы с обученной моделью."""

import hmac
import json
import logging
import math
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import torch
import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel, ConfigDict, Field, field_validator

from model import BeanClassifier, CLASS_NAMES, FEATURE_NAMES, transform_record

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_USERNAME = os.getenv("API_USERNAME", "student")
API_PASSWORD = os.getenv("API_PASSWORD", "change-this-password")
MAX_REQUEST_BYTES = int(os.getenv("MAX_REQUEST_BYTES", "1048576"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(ROOT / "artifacts" / "model.pt")))
if not MODEL_PATH.is_absolute():
    MODEL_PATH = ROOT / MODEL_PATH

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("dry-bean-api")
security = HTTPBasic(auto_error=False)


class BeanFeatures(BaseModel):
    """16 числовых характеристик, которые пользователь отправляет в API."""
    model_config = ConfigDict(extra="forbid")

    Area: float = Field(gt=0)
    Perimeter: float = Field(gt=0)
    MajorAxisLength: float = Field(gt=0)
    MinorAxisLength: float = Field(gt=0)
    AspectRatio: float = Field(gt=0)
    Eccentricity: float = Field(gt=0)
    ConvexArea: float = Field(gt=0)
    EquivDiameter: float = Field(gt=0)
    Extent: float = Field(gt=0)
    Solidity: float = Field(gt=0)
    Roundness: float = Field(gt=0)
    Compactness: float = Field(gt=0)
    ShapeFactor1: float = Field(gt=0)
    ShapeFactor2: float = Field(gt=0)
    ShapeFactor3: float = Field(gt=0)
    ShapeFactor4: float = Field(gt=0)

    @field_validator("*")
    @classmethod
    def check_finite(cls, value):
        if not math.isfinite(value):
            raise ValueError("Значение должно быть конечным числом")
        return value


def error(code, message, details=None):
    return {"error": {"code": code, "message": message, "details": details or []}}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Модель загружается один раз, когда запускается API."""
    app.state.model = None
    app.state.bundle = None
    try:
        bundle = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        if bundle["feature_names"] != FEATURE_NAMES or bundle["class_names"] != CLASS_NAMES:
            raise ValueError("Файл модели относится к другой версии признаков или классов")
        model = BeanClassifier(bundle["input_size"], bundle["num_classes"])
        model.load_state_dict(bundle["state_dict"])
        model.eval()
        app.state.model = model
        app.state.bundle = bundle
        log.info("Модель загружена: %s", MODEL_PATH)
    except Exception as exc:
        log.warning("Модель не загружена: %s", exc)
    yield


app = FastAPI(
    title="Dry Bean Classifier API",
    description="Определение сорта сухой фасоли по 16 числовым характеристикам.",
    version="1.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def check_request_size(request: Request, call_next):
    if request.method == "POST":
        body = await request.body()
        if len(body) > MAX_REQUEST_BYTES:
            return JSONResponse(status_code=413, content=error(413, "Слишком большой запрос"))
    return await call_next(request)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    problems = exc.errors()
    bad_json = any(item.get("type") == "json_invalid" for item in problems)
    if bad_json:
        return JSONResponse(status_code=400, content=error(400, "Неправильный JSON"))
    details = [{"field": ".".join(map(str, item.get("loc", []))),
                "message": item.get("msg", "Некорректное значение")} for item in problems]
    return JSONResponse(status_code=422, content=error(422, "Проверьте входные параметры", details))


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException):
    messages = {
        401: "Неверный логин или пароль",
        413: "Слишком большой запрос",
        422: "Проверьте входные параметры",
        503: "Модель пока не готова к работе",
    }
    return JSONResponse(status_code=exc.status_code,
                        content=error(exc.status_code, messages.get(exc.status_code, str(exc.detail))),
                        headers=exc.headers)


@app.exception_handler(Exception)
async def other_error(request: Request, exc: Exception):
    log.exception("Внутренняя ошибка")
    return JSONResponse(status_code=500, content=error(500, "Внутренняя ошибка сервера"))


def check_password(credentials: HTTPBasicCredentials | None = Depends(security)):
    """Basic Auth: проверяем логин и пароль только для /predict."""
    good = credentials is not None
    if good:
        good = hmac.compare_digest(credentials.username, API_USERNAME)
        good = good and hmac.compare_digest(credentials.password, API_PASSWORD)
    if not good:
        raise HTTPException(status_code=401, detail="Unauthorized",
                            headers={"WWW-Authenticate": "Basic"})
    return credentials.username


@app.get("/info")
def info(request: Request):
    return {
        "service": "Dry Bean Classifier",
        "target": "Class",
        "classes": CLASS_NAMES,
        "input_size": len(FEATURE_NAMES),
        "features": FEATURE_NAMES,
        "model_ready": request.app.state.model is not None,
    }


@app.post("/predict")
def predict(data: BeanFeatures, request: Request, _user: str = Depends(check_password)):
    model = request.app.state.model
    bundle = request.app.state.bundle
    if model is None or bundle is None:
        raise HTTPException(status_code=503, detail="Model not ready")

    values = transform_record(data.model_dump(), bundle["scaler_mean"], bundle["scaler_scale"])
    tensor = torch.tensor(values, dtype=torch.float32)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1).squeeze(0).numpy()
    top = np.argsort(probabilities)[::-1][:3]
    best = int(top[0])
    return {
        "predicted_class": CLASS_NAMES[best],
        "confidence": float(probabilities[best]),
        "top_k": [
            {"class": CLASS_NAMES[int(i)], "probability": float(probabilities[i])}
            for i in top
        ],
    }


if __name__ == "__main__":
    uvicorn.run(app, host=API_HOST, port=API_PORT)
