import numpy as np
import pytest

from src.models import cap_search
from src.models.cap_search import score_cap, search, summarise
from tests.test_baselines import SENSORS, SMALL, engines

CONFIG = {
    "seed": 0,
    "preprocessing": {
        "window_size": 3,
        "rolling_stats": ["mean", "std"],
        "drop_sensors": {"FDX": [i for i in range(1, 22) if f"sensor_{i}" not in SENSORS]},
    },
    "validation": {"n_splits": 2},
    "models": SMALL,
    "cnn_bilstm": {
        "architecture": {"conv_channels": [4], "kernel_size": 3, "lstm_hidden": 4, "lstm_layers": 1, "dense": 4, "dropout": 0.0},
        "training": {"batch_size": 16, "learning_rate": 0.01, "max_epochs": 2, "patience": 2},
    },
}


@pytest.fixture(autouse=True)
def small_subset(monkeypatch):
    train = engines([1, 2, 3, 4]).drop(columns="rul")
    # No test data: the search must not need it
    monkeypatch.setattr(cap_search, "load_subset", lambda subset: (train, None, None))


def test_score_cap_separates_near_failure_from_all_cycles():
    out = score_cap([200, 100, 50], [120, 100, 50], near_limit=110)
    assert out["near_rmse"] == 0 and out["near_nasa_mean"] == 0
    assert out["uncapped_rmse"] == pytest.approx(80 / np.sqrt(3))


def test_near_failure_score_is_averaged_over_cycles():
    one, two = score_cap([10], [20], 110), score_cap([10, 10], [20, 20], 110)
    assert one["near_nasa_mean"] == pytest.approx(two["near_nasa_mean"]) == pytest.approx(np.e - 1)


@pytest.mark.parametrize("name", [*SMALL, "cnn_bilstm"])
def test_search_scores_every_cap_in_every_fold(name):
    result = search(name, "FDX", CONFIG, [5, 8])
    assert [(r["fold"], r["cap"]) for r in result["folds"]] == [(1, 5), (1, 8), (2, 5), (2, 8)]
    assert result["near_failure_limit"] == 5


def test_models_train_on_labels_capped_at_each_cap():
    """Uncapped RUL reaches 19, so a model trained at cap 5 must miss it by more than one at 15."""
    folds = search("xgboost", "FDX", {**CONFIG, "models": {"xgboost": {"n_estimators": 100}}}, [5, 15])["folds"]
    assert folds[0]["uncapped_rmse"] > folds[1]["uncapped_rmse"]


def test_summary_counts_folds_better_than_the_reference():
    rows = [
        {"fold": f, "cap": c, "near_rmse": v, "near_nasa_mean": v, "uncapped_rmse": v}
        for f, c, v in [(1, 110, 1.0), (1, 125, 2.0), (2, 110, 4.0), (2, 125, 3.0)]
    ]
    table = summarise({"folds": rows}, reference=125)
    assert table.loc[110, "near_rmse"] == 2.5
    assert table["near_rmse_folds_better"].tolist() == [1, 0]


@pytest.mark.parametrize("caps", [[], [110, 110], [0, 125]])
def test_invalid_caps_are_rejected(caps):
    with pytest.raises(ValueError, match="caps"):
        search("xgboost", "FDX", CONFIG, caps)
