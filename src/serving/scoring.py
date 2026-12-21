"""Scoring shared by the API and the dashboard.

``Scorer`` loads the saved models (model plus fitted pipeline, see
``src.models.artifacts``) on first use and turns raw CMAPSS readings into RUL
predictions with a maintenance alert level. ``EngineStreams`` keeps the recent
readings of each engine so one new cycle at a time can be scored.
"""

import threading
from collections import deque
from pathlib import Path

import pandas as pd

from src.config import load_config, resolve_path
from src.data.load import COLUMNS
from src.models.artifacts import TrainedModel, load

ALERT_LEVELS = ("critical", "warning", "ok")


class ModelNotAvailable(LookupError):
    """The requested model or subset is not served, or its file is missing."""


def alert_level(rul: float, thresholds: dict) -> str:
    """Return ``critical``, ``warning`` or ``ok`` for a predicted RUL in cycles."""
    if rul <= thresholds["critical"]:
        return "critical"
    if rul <= thresholds["warning"]:
        return "warning"
    return "ok"


def check_readings(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` if readings lack CMAPSS columns or repeat a cycle."""
    missing = [c for c in COLUMNS if c not in df]
    if missing:
        raise ValueError(f"Readings are missing columns: {missing}")
    if df.empty:
        raise ValueError("No readings given")
    repeated = df.duplicated(["unit", "cycle"])
    if repeated.any():
        pairs = df.loc[repeated, ["unit", "cycle"]].values.tolist()
        raise ValueError(f"Cycles repeated for (unit, cycle): {pairs[:5]}")


class Scorer:
    """Predict RUL with the served models, loading each file once."""

    def __init__(self, models_dir: str | Path, subsets: list[str], models: list[str], alerts: dict):
        if not models:
            raise ValueError("At least one model must be served")
        if not alerts["critical"] <= alerts["warning"]:
            raise ValueError("The critical alert threshold must not exceed the warning threshold")
        self.models_dir = Path(models_dir)
        self.subsets, self.models, self.alerts = list(subsets), list(models), dict(alerts)
        self._loaded: dict[tuple[str, str], TrainedModel] = {}
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, config: dict | None = None, models_dir: str | Path | None = None) -> "Scorer":
        config = config or load_config()
        serving = config["serving"]
        return cls(
            models_dir or resolve_path(config["models_dir"]),
            config["data"]["subsets"],
            serving["models"],
            serving["alerts"],
        )

    @property
    def default_model(self) -> str:
        return self.models[0]

    def path(self, model: str, subset: str) -> Path:
        return self.models_dir / f"{model}_{subset}.joblib"

    def get(self, model: str, subset: str) -> TrainedModel:
        """Return the saved model for a subset, loading it on first use."""
        if subset not in self.subsets:
            raise ModelNotAvailable(f"Subset {subset!r} is not served; choose from {self.subsets}")
        if model not in self.models:
            raise ModelNotAvailable(f"Model {model!r} is not served; choose from {self.models}")
        key = (model, subset)
        with self._lock:
            if key not in self._loaded:
                path = self.path(model, subset)
                if not path.is_file():
                    raise ModelNotAvailable(f"{path.name} not found in {self.models_dir}; train it first (see README)")
                self._loaded[key] = load(path)
            return self._loaded[key]

    def available(self) -> list[dict]:
        """List each served model and subset, and whether its file exists."""
        return [
            {"model": m, "subset": s, "default": m == self.default_model, "available": self.path(m, s).is_file()}
            for s in self.subsets
            for m in self.models
        ]

    def score(self, readings: pd.DataFrame, subset: str, model: str | None = None, *, every_cycle: bool = False) -> pd.DataFrame:
        """Predict RUL for each engine's last cycle, or for every cycle.

        Returns ``unit``, ``cycle``, ``predicted_rul`` (cycles) and ``alert``.
        """
        check_readings(readings)
        trained = self.get(model or self.default_model, subset)
        out = trained.predict(readings, last_only=not every_cycle)
        out["predicted_rul"] = out["predicted_rul"].astype(float)
        out["alert"] = [alert_level(r, self.alerts) for r in out["predicted_rul"]]
        return out


class EngineStreams:
    """The most recent readings of each engine, for scoring one cycle at a time.

    The models only look at the last ``window`` cycles of an engine, padding
    with its first reading when it has fewer. Keeping the first ``window``
    readings until the buffer is full and then the latest ``window`` therefore
    gives the same prediction as scoring the engine's full history.
    """

    def __init__(self, window: int):
        self.window = window
        self._buffers: dict[tuple[str, int], deque] = {}
        self._lock = threading.Lock()

    def add(self, subset: str, reading: dict) -> pd.DataFrame:
        """Add one reading and return the engine's buffered readings.

        Raises ``ValueError`` if the cycle is not after the engine's last one.
        """
        key = (subset, int(reading["unit"]))
        with self._lock:
            buffer = self._buffers.setdefault(key, deque(maxlen=self.window))
            if buffer and reading["cycle"] <= buffer[-1]["cycle"]:
                raise ValueError(
                    f"Engine {key[1]} ({subset}) is at cycle {buffer[-1]['cycle']}; "
                    f"cycle {reading['cycle']} must come after it (reset the engine to start again)"
                )
            buffer.append(dict(reading))
            return pd.DataFrame(list(buffer), columns=COLUMNS)

    def reset(self, subset: str, unit: int) -> bool:
        """Forget an engine, for example after maintenance; return whether it was tracked."""
        with self._lock:
            return self._buffers.pop((subset, int(unit)), None) is not None

    def engines(self) -> list[dict]:
        """List tracked engines with their latest cycle."""
        with self._lock:
            return [
                {"subset": s, "unit": u, "last_cycle": b[-1]["cycle"], "buffered_cycles": len(b)}
                for (s, u), b in sorted(self._buffers.items())
            ]
