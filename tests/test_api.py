import math

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.models.artifacts import save
from src.serving.api import create_app
from src.serving.scoring import EngineStreams, Scorer, alert_level
from tests.test_artifacts import WINDOW, trained_baseline, trained_cnn
from tests.test_baselines import engines

ALERTS = {"critical": 3, "warning": 6}


@pytest.fixture(scope="module")
def models_dir(tmp_path_factory):
    path = tmp_path_factory.mktemp("models")
    train = engines([1, 2, 3])
    save(trained_cnn(train), path / "cnn_bilstm_FD001.joblib")
    save(trained_baseline("xgboost", train), path / "xgboost_FD001.joblib")
    return path


@pytest.fixture
def scorer(models_dir):
    return Scorer(models_dir, ["FD001", "FD002"], ["cnn_bilstm", "xgboost"], ALERTS)


@pytest.fixture
def client(scorer):
    return TestClient(create_app(scorer, window=WINDOW))


def rows(units=(7, 8), cycles=12):
    df = engines(list(units), cycles=cycles).drop(columns="rul")
    return df.to_dict("records")


def expected(scorer, model, readings, every_cycle=False):
    out = scorer.get(model, "FD001").predict(pd.DataFrame(readings), last_only=not every_cycle)
    return out["predicted_rul"].tolist()


def test_alert_levels():
    assert [alert_level(r, ALERTS) for r in (0, 3, 3.5, 6, 6.1, 100)] == [
        "critical", "critical", "warning", "warning", "ok", "ok"
    ]


def test_critical_threshold_above_warning_is_rejected(models_dir):
    with pytest.raises(ValueError, match="critical"):
        Scorer(models_dir, ["FD001"], ["xgboost"], {"critical": 30, "warning": 15})


def test_batch_defaults_to_cnn_and_scores_each_engine_last_cycle(client, scorer):
    readings = rows()
    response = client.post("/predict/batch", json={"readings": readings})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "cnn_bilstm" and body["subset"] == "FD001"
    assert [(p["unit"], p["cycle"]) for p in body["predictions"]] == [(7, 12), (8, 12)]
    got = [p["predicted_rul"] for p in body["predictions"]]
    assert got == pytest.approx(expected(scorer, "cnn_bilstm", readings))
    assert all(p["alert"] == alert_level(p["predicted_rul"], ALERTS) for p in body["predictions"])


def test_batch_with_xgboost(client, scorer):
    readings = rows()
    body = client.post("/predict/batch?model=xgboost", json={"readings": readings}).json()
    assert body["model"] == "xgboost"
    assert [p["predicted_rul"] for p in body["predictions"]] == pytest.approx(expected(scorer, "xgboost", readings))


def test_batch_every_cycle(client):
    readings = rows()
    body = client.post("/predict/batch", json={"readings": readings, "every_cycle": True}).json()
    assert len(body["predictions"]) == len(readings)


def test_missing_sensor_values_are_imputed(client):
    readings = rows(units=[7])
    readings[-1]["sensor_2"] = None
    del readings[-2]["sensor_3"]
    body = client.post("/predict/batch?model=xgboost", json={"readings": readings}).json()
    assert math.isfinite(body["predictions"][0]["predicted_rul"])


@pytest.mark.parametrize("model", ["cnn_bilstm", "xgboost"])
def test_streaming_matches_scoring_the_full_history(client, scorer, model):
    readings = rows(units=[7], cycles=8)
    for i, reading in enumerate(readings):
        response = client.post(f"/predict/stream?model={model}", json=reading)
        assert response.status_code == 200
        (prediction,) = response.json()["predictions"]
        assert prediction["cycle"] == reading["cycle"]
        assert prediction["predicted_rul"] == pytest.approx(expected(scorer, model, readings[: i + 1])[0], abs=1e-4)


def test_stream_rejects_old_cycles_until_reset(client):
    first, second = rows(units=[7], cycles=2)
    assert client.post("/predict/stream", json=second).status_code == 200
    response = client.post("/predict/stream", json=first)
    assert response.status_code == 409 and "reset" in response.json()["detail"]

    assert client.get("/stream/engines").json() == [
        {"subset": "FD001", "unit": 7, "last_cycle": 2, "buffered_cycles": 1}
    ]
    assert client.delete("/stream/engines/FD001/7").status_code == 200
    assert client.post("/predict/stream", json=first).status_code == 200
    assert client.delete("/stream/engines/FD001/99").status_code == 404


def test_stream_keeps_engines_and_subsets_apart():
    streams = EngineStreams(window=2)
    a, b = rows(units=[7], cycles=3), rows(units=[8], cycles=1)
    for reading in a:
        streams.add("FD001", reading)
    streams.add("FD002", a[0])
    assert streams.add("FD001", b[0])["unit"].tolist() == [8]
    assert {(e["subset"], e["unit"], e["buffered_cycles"]) for e in streams.engines()} == {
        ("FD001", 7, 2), ("FD001", 8, 1), ("FD002", 7, 1)
    }


def test_unknown_model_or_subset_is_not_found(client):
    readings = rows()
    assert client.post("/predict/batch?model=random_forest", json={"readings": readings}).status_code == 404
    assert client.post("/predict/batch?subset=FD004", json={"readings": readings}).status_code == 404
    assert client.post("/predict/stream?model=random_forest", json=readings[0]).status_code == 404
    assert client.get("/stream/engines").json() == []


def test_missing_model_file_is_reported(client):
    response = client.post("/predict/batch?subset=FD002", json={"readings": rows()})
    assert response.status_code == 404 and "not found" in response.json()["detail"]
    health = client.get("/health").json()
    assert health["status"] == "degraded"
    assert {(m["model"], m["subset"]) for m in health["models"] if not m["available"]} == {
        ("cnn_bilstm", "FD002"), ("xgboost", "FD002")
    }


def test_models_lists_default_and_thresholds(client):
    body = client.get("/models").json()
    assert body["default_model"] == "cnn_bilstm" and body["alert_thresholds"] == ALERTS


def test_bad_requests_are_rejected(client):
    readings = rows()
    assert client.post("/predict/batch", json={"readings": []}).status_code == 422
    assert client.post("/predict/batch", json={"readings": readings + readings[:1]}).status_code == 422
    no_setting = {k: v for k, v in readings[0].items() if k != "op_setting_1"}
    assert client.post("/predict/stream", json=no_setting).status_code == 422
