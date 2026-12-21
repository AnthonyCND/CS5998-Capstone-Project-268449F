"""FastAPI scoring service for turbofan RUL.

Run locally with:
    uvicorn src.serving.api:app --reload

Interactive docs are then at http://127.0.0.1:8000/docs. The CNN-BiLSTM is the
default model; XGBoost can be chosen with ``model=xgboost``. Set the
``RUL_MODELS_DIR`` environment variable to read models from another folder.
"""

import os
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, create_model

from src.config import load_config
from src.data.load import OP_SETTINGS, SENSORS
from src.serving.scoring import ALERT_LEVELS, EngineStreams, ModelNotAvailable, Scorer

# One CMAPSS row; sensor values may be null and are then imputed with training medians
Reading = create_model(
    "Reading",
    unit=(int, Field(ge=1, description="Engine id")),
    cycle=(int, Field(ge=1, description="Operating cycle")),
    **{name: (float, ...) for name in OP_SETTINGS},
    **{name: (float | None, None) for name in SENSORS},
)


class BatchRequest(BaseModel):
    readings: list[Reading] = Field(min_length=1, description="Rows for one or more engines")
    every_cycle: bool = Field(False, description="Predict every cycle, not only each engine's last")


class Prediction(BaseModel):
    unit: int
    cycle: int
    predicted_rul: float = Field(description="Predicted remaining useful life in cycles")
    alert: Literal[ALERT_LEVELS]


class PredictionResponse(BaseModel):
    subset: str
    model: str
    predictions: list[Prediction]


def create_app(scorer: Scorer | None = None, window: int | None = None) -> FastAPI:
    """Build the app; tests pass their own scorer."""
    config = load_config()
    scorer = scorer or Scorer.from_config(config, os.environ.get("RUL_MODELS_DIR"))
    streams = EngineStreams(window or config["preprocessing"]["window_size"])

    app = FastAPI(
        title="Turbofan RUL scoring service",
        description="Predicts remaining useful life for NASA CMAPSS engines, in batch or one cycle at a time.",
        version="1.0.0",
    )
    app.state.scorer, app.state.streams = scorer, streams

    def run(readings, subset, model, every_cycle=False) -> PredictionResponse:
        model = model or scorer.default_model
        try:
            out = scorer.score(pd.DataFrame(readings), subset, model, every_cycle=every_cycle)
        except ModelNotAvailable as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return PredictionResponse(subset=subset, model=model, predictions=out.to_dict("records"))

    @app.get("/health")
    def health():
        """Whether the service is up and every served model file is present."""
        models = scorer.available()
        return {"status": "ok" if all(m["available"] for m in models) else "degraded", "models": models}

    @app.get("/models")
    def models():
        """Served models per subset, the default model and the alert thresholds."""
        return {"default_model": scorer.default_model, "alert_thresholds": scorer.alerts, "models": scorer.available()}

    @app.post("/predict/batch", response_model=PredictionResponse)
    def predict_batch(
        request: BatchRequest,
        subset: str = Query("FD001", description="CMAPSS subset the engines come from"),
        model: str | None = Query(None, description="cnn_bilstm (default) or xgboost"),
    ):
        """Score whole engine histories: one prediction per engine, or per cycle."""
        rows = [r.model_dump() for r in request.readings]
        return run(rows, subset, model, request.every_cycle)

    @app.post("/predict/stream", response_model=PredictionResponse)
    def predict_stream(
        reading: Reading,
        subset: str = Query("FD001", description="CMAPSS subset the engine comes from"),
        model: str | None = Query(None, description="cnn_bilstm (default) or xgboost"),
    ):
        """Add one new cycle for an engine and score it with its recent cycles."""
        try:
            scorer.get(model or scorer.default_model, subset)
            history = streams.add(subset, reading.model_dump())
        except ModelNotAvailable as e:
            raise HTTPException(404, str(e)) from e
        except ValueError as e:
            raise HTTPException(409, str(e)) from e
        return run(history, subset, model)

    @app.get("/stream/engines")
    def stream_engines():
        """Engines the streaming endpoint is tracking."""
        return streams.engines()

    @app.delete("/stream/engines/{subset}/{unit}")
    def reset_engine(subset: str, unit: int):
        """Forget an engine's readings, for example after maintenance."""
        if not streams.reset(subset, unit):
            raise HTTPException(404, f"Engine {unit} ({subset}) is not being tracked")
        return {"reset": True, "subset": subset, "unit": unit}

    return app


app = create_app()
