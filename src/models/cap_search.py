"""Grid search over the RUL cap (PDD Section 5: caps from 110 to 140).

Trains each model with each cap on the engine-level validation folds. The test
set is never loaded.

A model cannot be judged against its own capped labels here: a lower cap makes
the labels easier, so it would win by construction. Every cap is scored on the
same two targets instead:

* ``near_failure``: cycles whose true RUL is at or below the lowest cap in the
  grid, where the label is the same for every cap. This is where maintenance
  decisions are made. Low caps have a small advantage here, because they cannot
  predict far above the range.
* ``uncapped_rmse``: all cycles against the true, uncapped RUL. High caps have
  the advantage here, because they can predict further from failure.

Because each target leans a different way, a new cap should replace the
configured one only if it is better near failure in most folds without being
worse on the uncapped target.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data.load import load_subset
from src.data.splits import iter_folds
from src.evaluation.metrics import nasa_score, rmse
from src.features.labels import add_train_rul
from src.features.pipeline import FeaturePipeline, kept_sensors
from src.models.baselines import build_model


def score_cap(true_rul, pred, near_limit: float) -> dict:
    """Score predictions against uncapped RUL, overall and near failure.

    The NASA score is averaged over cycles, as folds differ in length.
    """
    true_rul, pred = np.asarray(true_rul, dtype=float), np.asarray(pred, dtype=float)
    near = true_rul <= near_limit
    return {
        "near_rmse": rmse(true_rul[near], pred[near]),
        "near_nasa_mean": nasa_score(true_rul[near], pred[near]) / int(near.sum()),
        "uncapped_rmse": rmse(true_rul, pred),
    }


def search_tree_fold(name, config, pipeline, train, val, caps, near_limit) -> list[dict]:
    """Score one tree model at every cap on one fold."""
    X_train, index_train = pipeline.transform(train)
    X_val, index_val = pipeline.transform(val)
    out = []
    for cap in caps:
        model = build_model(name, config["models"][name], config["seed"])
        model.fit(X_train, index_train["rul"].clip(upper=cap))
        pred = np.clip(model.predict(X_val), 0, None)
        out.append({"cap": cap, **score_cap(index_val["rul"], pred, near_limit)})
    return out


def search_cnn_fold(config, pipeline, train, val, caps, near_limit) -> list[dict]:
    """Score the CNN-BiLSTM at every cap on one fold, keeping its best epoch as in training."""
    from src.models.cnn_bilstm import predict, train_model  # PyTorch is only needed here

    params, training = config["cnn_bilstm"]["architecture"], config["cnn_bilstm"]["training"]
    X_train, index_train = pipeline.transform_sequences(train)
    X_val, index_val = pipeline.transform_sequences(val)
    y_train, y_val = index_train["rul"].to_numpy(), index_val["rul"].to_numpy()
    out = []
    for cap in caps:
        model, history = train_model(
            X_train, np.minimum(y_train, cap), params, training, cap, config["seed"],
            X_val=X_val, y_val=np.minimum(y_val, cap),
        )
        scored = score_cap(y_val, predict(model, X_val, cap), near_limit)
        out.append({"cap": cap, "best_epoch": history["best_epoch"], **scored})
    return out


def search(name: str, subset: str, config: dict, caps: list[int]) -> dict:
    """Cross-validate one model on one subset at every cap."""
    if len(set(caps)) != len(caps) or not caps or min(caps) <= 0:
        raise ValueError(f"caps must be distinct positive values, got {caps}")
    prep = config["preprocessing"]
    sensors, near_limit = kept_sensors(prep["drop_sensors"][subset]), min(caps)
    train, _, _ = load_subset(subset)
    train = add_train_rul(train, cap=None)

    rows = []
    for fold, (fold_train, fold_val) in enumerate(iter_folds(train, config["validation"]["n_splits"], config["seed"]), 1):
        start = time.time()
        pipeline = FeaturePipeline(sensors, prep["window_size"], prep["rolling_stats"]).fit(fold_train)
        if name == "cnn_bilstm":
            scored = search_cnn_fold(config, pipeline, fold_train, fold_val, caps, near_limit)
        else:
            scored = search_tree_fold(name, config, pipeline, fold_train, fold_val, caps, near_limit)
        rows += [{"fold": fold, **row} for row in scored]
        print(f"{name} {subset} fold {fold} done ({time.time() - start:.0f}s)", flush=True)
    return {"model": name, "subset": subset, "caps": caps, "near_failure_limit": near_limit, "folds": rows}


def summarise(result: dict, reference: int) -> pd.DataFrame:
    """Mean scores per cap, and in how many folds each beats the ``reference`` cap near failure."""
    folds = pd.DataFrame(result["folds"])
    metrics = ["near_rmse", "near_nasa_mean", "uncapped_rmse"]
    table = folds.groupby("cap")[metrics].mean()
    for metric in metrics:
        by_cap = folds.pivot(index="fold", columns="cap", values=metric)
        table[f"{metric}_folds_better"] = by_cap.lt(by_cap[reference], axis=0).sum()
    return table


def main(argv: list[str] | None = None) -> None:
    config = load_config()
    models = [*config["models"], "cnn_bilstm"]
    parser = argparse.ArgumentParser(description="Compare RUL caps on the validation folds.")
    parser.add_argument("--subset", nargs="+", default=config["data"]["subsets"], help="Subsets to run")
    parser.add_argument("--model", nargs="+", choices=models, default=models, help="Models to run")
    args = parser.parse_args(argv)

    reference, caps = config["preprocessing"]["rul_cap"], config["cap_search"]["caps"]
    if reference not in caps:
        raise ValueError(f"cap_search.caps must include the configured rul_cap ({reference})")
    out_dir = resolve_path(config["results_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.model:
        for subset in args.subset:
            result = search(name, subset, config, caps)
            (out_dir / f"cap_search_{name}_{subset}.json").write_text(json.dumps(result, indent=2))
            print(f"\n{name} {subset}: means over folds; folds_better counts wins over cap {reference}")
            print(summarise(result, reference).round(3).to_string(), "\n", flush=True)


if __name__ == "__main__":
    main()
