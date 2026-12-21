from pathlib import Path

import pandas as pd
import pytest

from src.data.load import COLUMNS
from src.serving import fleet
from src.serving.api import create_app
from src.serving.fleet import ApiClient, LocalClient, alert_counts, fleet_table, read_readings, true_rul_by_cycle
from src.serving.scoring import Scorer
from tests.test_api import ALERTS, rows
from tests.test_api import models_dir  # noqa: F401  (shared fixture)
from tests.test_artifacts import WINDOW


@pytest.fixture
def scorer(models_dir):  # noqa: F811
    return Scorer(models_dir, ["FD001"], ["cnn_bilstm", "xgboost"], ALERTS)


def predictions():
    return pd.DataFrame({"unit": [1, 2, 3, 4], "cycle": [30, 40, 50, 60],
                         "predicted_rul": [50.0, 2.0, 5.0, 1.0], "alert": ["ok", "critical", "warning", "critical"]})


def test_fleet_table_puts_most_urgent_first_and_adds_error():
    final = pd.DataFrame({"unit": [1, 2, 3, 4], "rul": [40, 5, 5, 3]})
    table = fleet_table(predictions(), final)
    assert table["unit"].tolist() == [4, 2, 3, 1]
    assert table.set_index("unit")["error"].to_dict() == {4: -2.0, 2: -3.0, 3: 0.0, 1: 10.0}


def test_alert_counts_include_every_level():
    assert alert_counts(predictions().iloc[:2]) == {"critical": 1, "warning": 0, "ok": 1}


def test_true_rul_counts_down_to_the_final_value():
    readings = pd.DataFrame({"unit": [1, 1, 1, 2], "cycle": [1, 2, 3, 1]})
    out = true_rul_by_cycle(readings, pd.DataFrame({"unit": [1, 2], "rul": [10, 7]}))
    assert out["true_rul"].tolist() == [12, 11, 10, 7]


def test_read_cmapss_text_and_csv():
    df = pd.DataFrame(rows(units=[2, 1], cycles=3))[COLUMNS]
    text = df.to_csv(sep=" ", header=False, index=False).encode()
    from_text = read_readings(text, "test_FD001.txt")
    from_csv = read_readings(df.assign(extra=1).to_csv(index=False).encode(), "fleet.csv")
    assert from_text.columns.tolist() == COLUMNS and from_text["unit"].tolist()[:3] == [1, 1, 1]
    pd.testing.assert_frame_equal(from_text, from_csv, check_dtype=False)


def test_read_rejects_wrong_columns():
    with pytest.raises(ValueError, match="26 columns"):
        read_readings(b"1 2 3\n", "x.txt")
    with pytest.raises(ValueError, match="missing columns"):
        read_readings(b"unit,cycle\n1,1\n", "x.csv")


def test_api_client_matches_local_client(scorer, monkeypatch):
    from fastapi.testclient import TestClient

    http = TestClient(create_app(scorer, window=WINDOW))
    monkeypatch.setattr(fleet.requests, "get", lambda url, **kw: http.get(url.replace("http://api", "")))
    monkeypatch.setattr(fleet.requests, "post",
                        lambda url, params, json, **kw: http.post(url.replace("http://api", ""), params=params, json=json))
    readings = pd.DataFrame(rows())
    readings.loc[3, "sensor_2"] = None  # sent as null and imputed
    local, api = LocalClient(scorer), ApiClient("http://api/")
    assert api.models() == local.models()
    for model in ("cnn_bilstm", "xgboost"):
        pd.testing.assert_frame_equal(api.score(readings, "FD001", model, every_cycle=True),
                                      local.score(readings, "FD001", model, every_cycle=True), check_dtype=False)
    with pytest.raises(RuntimeError, match="404"):
        api.score(readings, "FD001", "random_forest")


def test_make_client_uses_api_url(monkeypatch):
    monkeypatch.setenv("RUL_API_URL", "http://api:8000")
    assert isinstance(fleet.make_client(), ApiClient)
    monkeypatch.delenv("RUL_API_URL")
    assert isinstance(fleet.make_client(), LocalClient)


ROOT = Path(__file__).resolve().parents[1]
REAL_READY = (ROOT / "data/raw/CMAPSSData/test_FD001.txt").exists() and (ROOT / "models/cnn_bilstm_FD001.joblib").exists()


@pytest.mark.skipif(not REAL_READY, reason="CMAPSS data or saved models not available")
def test_dashboard_runs_on_real_models(monkeypatch):
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv("RUL_API_URL", raising=False)
    at = AppTest.from_file(str(ROOT / "src/serving/dashboard.py"), default_timeout=180).run()
    assert not at.exception and not at.error
    assert at.metric[0].label == "Engines" and at.metric[0].value == "100"


def test_nasa_engines_are_downloaded_when_missing(monkeypatch):
    calls = []
    test, rul = pd.DataFrame({"unit": [1]}), pd.DataFrame({"unit": [1], "rul": [5]})

    def fake_load(subset):
        if not calls:
            raise FileNotFoundError("test_FD001.txt")
        return None, test, rul

    monkeypatch.setattr(fleet, "load_subset", fake_load)
    monkeypatch.setattr(fleet.download, "main", lambda argv: calls.append(argv))
    assert fleet.nasa_test_engines("FD001") == (test, rul)
    assert calls == [[]]
