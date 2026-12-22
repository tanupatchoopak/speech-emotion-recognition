"""HTTP API. Run with: uvicorn --factory service.api:create_app --no-access-log"""
from __future__ import annotations

import logging
import os
import tempfile
import threading
import time
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel

from .audio import MAX_BYTES, AudioError
from .recognizer import Recognizer, recognizer_from_env
from .telemetry import Telemetry, setup_logging
from .text import DISCLAIMER

MULTIPART_OVERHEAD = 64 * 1024
TOO_LARGE = f"The file is larger than {MAX_BYTES // 1024 ** 2} MB."
errors = logging.getLogger("ser.errors")


class PredictionResponse(BaseModel):
    emotion: str
    confidence: float
    low_confidence: bool
    probabilities: dict[str, float]
    speech_seconds: float
    model_version: str


class Model:
    """Loads the recognizer in the background and runs one prediction at a time."""

    def __init__(self, load: Callable[[], Recognizer]):
        self._load, self._lock = load, threading.Lock()
        self.recognizer: Recognizer | None = None
        self.status = "loading"

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        try:
            self.recognizer = self._load()
            self.status = "ok"
        except Exception:
            self.status = "failed"
            errors.exception("the model could not be loaded")

    def predict(self, data: bytes):
        fd, name = tempfile.mkstemp(prefix="ser-", dir=os.environ.get("UPLOAD_DIR"))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            with self._lock:
                return self.recognizer.predict_file(Path(name))
        finally:
            os.unlink(name)


def refuse_body(request: Request) -> JSONResponse | None:
    """Refuse a body that is too large (or of unknown size) before reading it."""
    length = request.headers.get("content-length")
    if length is None or "transfer-encoding" in request.headers:      # chunked: the length would be ignored
        return JSONResponse({"detail": "Content-Length is required, without Transfer-Encoding."}, 411)
    if int(length) > MAX_BYTES + MULTIPART_OVERHEAD:
        return JSONResponse({"detail": TOO_LARGE}, 413)
    return None


def create_app(load: Callable[[], Recognizer] = recognizer_from_env) -> FastAPI:
    setup_logging()
    model, telemetry = Model(load), Telemetry()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        model.start()
        yield

    app = FastAPI(title="Speech emotion recognition", description=DISCLAIMER, lifespan=lifespan)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        if request.url.path != "/predict" or request.method != "POST":
            return await call_next(request)
        start = time.perf_counter()
        request.state.prediction = None
        response = refuse_body(request) or await call_next(request)
        telemetry.record(response.status_code, time.perf_counter() - start, request.state.prediction)
        return response

    @app.post("/predict")
    def predict(request: Request, file: UploadFile) -> PredictionResponse:      # not async: runs in a worker thread
        if model.status != "ok":
            raise HTTPException(503, "The model is not ready.")
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, TOO_LARGE)
        try:
            prediction = model.predict(data)
        except AudioError as e:
            raise HTTPException(422, str(e)) from e
        except Exception as e:
            errors.exception("prediction failed")
            raise HTTPException(500, "The prediction failed.") from e
        request.state.prediction = prediction
        return PredictionResponse(**asdict(prediction), model_version=model.recognizer.model_version)

    @app.get("/health")
    async def health() -> JSONResponse:
        if model.status != "ok":
            return JSONResponse({"status": model.status}, 503)
        return JSONResponse({"status": "ok", "model_version": model.recognizer.model_version})

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(telemetry.export(), media_type=CONTENT_TYPE_LATEST)

    return app
