"""Data for the fleet dashboard: where predictions come from, and fleet summaries.

The dashboard gets predictions through a client with one interface:
``ApiClient`` calls the FastAPI service (used with Docker, where the API runs
alongside), and ``LocalClient`` scores in the same process with the shared
``Scorer`` (used when the dashboard runs on its own). Set ``RUL_API_URL`` to use
the API.
"""

import io
import os

import pandas as pd
import requests

from src.data import download
from src.data.load import COLUMNS, load_subset
from src.serving.scoring import ALERT_LEVELS, Scorer


class LocalClient:
    """Score in this process with the saved models."""

    source = "local models"

    def __init__(self, scorer: Scorer):
        self.scorer = scorer

    def models(self) -> dict:
        return {"default_model": self.scorer.default_model, "alert_thresholds": self.scorer.alerts,
                "models": self.scorer.available()}

    def score(self, readings: pd.DataFrame, subset: str, model: str, every_cycle: bool = False) -> pd.DataFrame:
        return self.scorer.score(readings, subset, model, every_cycle=every_cycle)


class ApiClient:
    """Score through the FastAPI service at ``base_url``."""

    def __init__(self, base_url: str, timeout: float = 120):
        self.base_url, self.timeout = base_url.rstrip("/"), timeout
        self.source = f"API at {self.base_url}"

    def models(self) -> dict:
        response = requests.get(f"{self.base_url}/models", timeout=self.timeout)
        response.raise_for_status()
        return response.json()

    def score(self, readings: pd.DataFrame, subset: str, model: str, every_cycle: bool = False) -> pd.DataFrame:
        rows = readings[COLUMNS].astype(object).where(readings[COLUMNS].notna(), None).to_dict("records")
        response = requests.post(
            f"{self.base_url}/predict/batch",
            params={"subset": subset, "model": model},
            json={"readings": rows, "every_cycle": every_cycle},
            timeout=self.timeout,
        )
        if response.status_code != 200:
            raise RuntimeError(f"API error {response.status_code}: {response.json().get('detail', response.text)}")
        return pd.DataFrame(response.json()["predictions"])


def make_client() -> LocalClient | ApiClient:
    """Use the API if ``RUL_API_URL`` is set, otherwise score locally."""
    url = os.environ.get("RUL_API_URL")
    return ApiClient(url) if url else LocalClient(Scorer.from_config(models_dir=os.environ.get("RUL_MODELS_DIR")))


def nasa_test_engines(subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a subset's NASA test readings and true final RUL, downloading CMAPSS first if needed."""
    try:
        _, test, rul = load_subset(subset)
    except FileNotFoundError:
        download.main([])
        _, test, rul = load_subset(subset)
    return test, rul


def read_readings(data: bytes, name: str) -> pd.DataFrame:
    """Read uploaded readings: a CMAPSS text file (26 columns, no header) or a CSV with named columns."""
    if name.lower().endswith(".csv"):
        df = pd.read_csv(io.BytesIO(data))
        missing = [c for c in COLUMNS if c not in df]
        if missing:
            raise ValueError(f"The CSV is missing columns: {missing}")
        df = df[COLUMNS]
    else:
        df = pd.read_csv(io.BytesIO(data), sep=r"\s+", header=None)
        if df.shape[1] != len(COLUMNS):
            raise ValueError(f"Expected {len(COLUMNS)} columns in a CMAPSS text file, found {df.shape[1]}")
        df.columns = COLUMNS
    df[["unit", "cycle"]] = df[["unit", "cycle"]].astype(int)
    return df.sort_values(["unit", "cycle"], ignore_index=True)


def true_rul_by_cycle(readings: pd.DataFrame, final_rul: pd.DataFrame) -> pd.DataFrame:
    """True RUL at every cycle of NASA test engines, from the RUL at their last cycle."""
    last = readings.groupby("unit")["cycle"].transform("max")
    out = readings[["unit", "cycle"]].copy()
    out["true_rul"] = out["unit"].map(final_rul.set_index("unit")["rul"]) + (last - out["cycle"])
    return out


def fleet_table(predictions: pd.DataFrame, final_rul: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per engine, most urgent first; adds true RUL and error when known."""
    table = predictions.copy()
    if final_rul is not None:
        table = table.merge(final_rul.rename(columns={"rul": "true_rul"}), on="unit", how="left")
        table["error"] = table["predicted_rul"] - table["true_rul"]
    order = {level: i for i, level in enumerate(ALERT_LEVELS)}
    return table.sort_values(["alert", "predicted_rul"], key=lambda s: s.map(order) if s.name == "alert" else s,
                             ignore_index=True)


def alert_counts(predictions: pd.DataFrame) -> dict:
    """Number of engines at each alert level, in ``ALERT_LEVELS`` order."""
    counts = predictions["alert"].value_counts()
    return {level: int(counts.get(level, 0)) for level in ALERT_LEVELS}

