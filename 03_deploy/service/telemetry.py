"""Metrics and one JSON log line per prediction request. Never audio, file names or client addresses."""
from __future__ import annotations

import json
import logging
import sys
import uuid

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

from .recognizer import Prediction

log = logging.getLogger("ser")


def setup_logging() -> None:
    log.setLevel(logging.INFO)
    if not log.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(handler)


class Telemetry:
    def __init__(self):
        self.registry = CollectorRegistry()
        self.requests = Counter("ser_requests", "Prediction requests by HTTP status", ["status"], registry=self.registry)
        self.seconds = Histogram("ser_request_seconds", "Time to answer a prediction request",
                                 buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2.5, 5, 10, 30), registry=self.registry)
        self.predictions = Counter("ser_predictions", "Predictions by emotion", ["emotion"], registry=self.registry)
        self.confidence = Histogram("ser_confidence", "Probability of the predicted emotion",
                                    buckets=[i / 10 for i in range(1, 11)], registry=self.registry)
        self.low_confidence = Counter("ser_low_confidence", "Predictions below the confidence limit",
                                      registry=self.registry)

    def record(self, status: int, seconds: float, prediction: Prediction | None) -> None:
        self.requests.labels(str(status)).inc()
        self.seconds.observe(seconds)
        if prediction:
            self.predictions.labels(prediction.emotion).inc()
            self.confidence.observe(prediction.confidence)
            if prediction.low_confidence:
                self.low_confidence.inc()
        log.info(json.dumps({
            "request_id": uuid.uuid4().hex, "status": status, "latency_ms": round(seconds * 1000, 1),
            "speech_seconds": prediction and round(prediction.speech_seconds, 2),
            "emotion": prediction and prediction.emotion,
            "confidence": prediction and round(prediction.confidence, 4)}))

    def export(self) -> bytes:
        return generate_latest(self.registry)
