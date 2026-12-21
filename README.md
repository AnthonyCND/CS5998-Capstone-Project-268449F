# Predictive Maintenance: Remaining Useful Life (RUL) for Turbofan Engines

CS5998 Capstone Project — C.N.D. Anthony (268449F)

An end-to-end predictive maintenance system that estimates the Remaining Useful
Life of turbofan engines from multivariate sensor telemetry (NASA CMAPSS), and
raises maintenance alerts when predicted RUL drops below set thresholds.

**Live dashboard:** https://turbofan-rul-monitor.streamlit.app/

## Scope

| Item | Choice |
|------|--------|
| Problem | Time-series regression of cycle-level RUL (piecewise-linear target, cap = 125) |
| Data | NASA CMAPSS — FD001 (primary), FD002 (six operating conditions) |
| Baselines | Random Forest, XGBoost on 30-cycle rolling-window features |
| Advanced model | Hybrid 1D-CNN + BiLSTM on raw sensor sequences |
| Metrics | RMSE, NASA asymmetric scoring function |
| Serving | FastAPI scoring service; Streamlit fleet dashboard hosted on Streamlit Community Cloud |

See [docs/](docs/) for the Project Definition Document.

## Repository layout

```
configs/      Experiment and pipeline configuration (YAML)
data/         Downloaded CMAPSS files (git-ignored, created by src/data/download.py)
docs/         Project Definition Document
models/       Trained models; the served CNN-BiLSTM and XGBoost files are committed
notebooks/    Exploratory analysis notebooks
results/      Model metrics (JSON) and test predictions (CSV)
src/          Source code only; the data and model files it creates go in data/ and models/
  data/       Data acquisition, loading, quality checks, engine-level splits
  features/   RUL labels, condition normalisation, windowing, fitted pipeline
  models/     Random Forest / XGBoost baselines, the CNN-BiLSTM, saving and loading
  evaluation/ RMSE and NASA score
  serving/    Scoring shared by the API and dashboard, the FastAPI service and the Streamlit dashboard
tests/        Unit tests
```

## Getting started

Requires Python 3.10+.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### Get the data

Download CMAPSS from the NASA Open Data Portal
([CMAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data))
and extract it to `data/raw/CMAPSSData/`:

```bash
python -m src.data.download
```

If you already have `CMAPSSData.zip` locally, extract it without downloading:

```bash
python -m src.data.download --zip path/to/CMAPSSData.zip
```

### Load a subset

```python
from src.data.load import load_subset

train, test, rul = load_subset("FD001")
```

### Train and evaluate the models

Runs 5-fold validation by engine, then scores each test engine against its
true RUL and the capped RUL. Results are written to `results/`, and each final
model is saved with its fitted preprocessing to `models/` (for example
`models/xgboost_FD001.joblib`).

```bash
python -m src.models.baselines            # Random Forest and XGBoost
python -m src.models.cnn_bilstm           # 1D-CNN + BiLSTM (CPU: about 1 hour)
python -m src.models.cnn_bilstm --subset FD001
```

`requirements.txt` installs the CPU build of PyTorch. To train on an NVIDIA
GPU, install a CUDA build from https://pytorch.org instead; GPU results differ
slightly from CPU ones.

The tree models use each sensor's latest reading plus the window statistics in
`preprocessing.rolling_stats` (default: mean and std). To compare other
statistics without changing the config, for example the min and max ablation:

```bash
python -m src.models.baselines --rolling-stats mean std min max
```

This writes `results/baselines_<subset>_mean_std_min_max.json` alongside the
default results.

### Compare RUL caps

Trains every model with each cap in `cap_search.caps` (110 to 140) on the
validation folds only, and scores all caps on the same targets: cycles with
110 or fewer left, and every cycle against the uncapped RUL. Results go to
`results/cap_search_<model>_<subset>.json`.

```bash
python -m src.models.cap_search
python -m src.models.cap_search --model cnn_bilstm --subset FD001
```

The CNN-BiLSTM trains on a GPU when one is available. The committed CNN
results were run on a Colab T4 GPU, so a CPU run gives slightly different
numbers.

### Use a saved model

```python
from src.data.load import load_subset
from src.models.artifacts import load

model = load("models/cnn_bilstm_FD001.joblib")
_, test, _ = load_subset("FD001")
model.predict(test)  # unit, cycle and predicted RUL at each engine's last cycle
```

The CNN-BiLSTM and XGBoost models that the API and dashboard serve are
committed in `models/`. The Random Forest models (about 250 MB) are not; run
the training commands above to create them.

### Run the scoring API

The API serves the CNN-BiLSTM (default) and XGBoost for each subset, from the
saved models in `models/`. It flags engines whose predicted RUL is at or below
30 cycles (`warning`) or 15 cycles (`critical`); both thresholds are set under
`serving` in the config.

```bash
uvicorn src.serving.api:app
```

Open http://127.0.0.1:8000/docs to try it. The endpoints are:

| Endpoint | Purpose |
|---|---|
| `POST /predict/batch?subset=FD001` | Score whole engine histories: one prediction per engine, or per cycle with `"every_cycle": true` |
| `POST /predict/stream?subset=FD001` | Send one new cycle for an engine; it is scored with that engine's recent cycles |
| `GET /stream/engines` | Engines the streaming endpoint is tracking |
| `DELETE /stream/engines/{subset}/{unit}` | Forget an engine, for example after maintenance |
| `GET /models`, `GET /health` | Served models, alert thresholds and whether every model file is present |

Add `&model=xgboost` to use XGBoost instead of the CNN-BiLSTM. Each reading has
`unit`, `cycle`, `op_setting_1` to `op_setting_3` and `sensor_1` to `sensor_21`;
missing sensor values are filled with training medians. For example:

```python
import requests
from src.data.load import load_split

test = load_split("FD001", "test")
readings = test[test["unit"] <= 3].to_dict("records")
r = requests.post("http://127.0.0.1:8000/predict/batch?subset=FD001", json={"readings": readings})
r.json()["predictions"]  # unit, cycle, predicted_rul and alert for engines 1 to 3
```

### Run the fleet dashboard

```bash
streamlit run src/serving/dashboard.py
```

The dashboard is also hosted on Streamlit Community Cloud at
https://turbofan-rul-monitor.streamlit.app/ (Python 3.12). After
each restart it downloads CMAPSS from NASA on first use, which can take a
minute; the app also sleeps when unused and takes a short while to wake.

The dashboard shows predicted RUL and alerts for a fleet of engines: the NASA
test engines of a subset (with their true RUL for comparison) or readings you
upload as a CMAPSS text file or CSV. It has three tabs:

- **Fleet**: every engine's predicted RUL, most urgent first, against the alert thresholds
- **Maintenance alerts**: engines at warning or critical, with the action and a CSV download
- **Engine detail**: one engine's predicted RUL at every cycle, from both models, against its true RUL

By default it scores with the saved models in the same process. To use the
scoring API instead, start the API and set `RUL_API_URL`:

```bash
set RUL_API_URL=http://127.0.0.1:8000        # Windows
# export RUL_API_URL=http://127.0.0.1:8000   # macOS / Linux
streamlit run src/serving/dashboard.py
```

### Run tests

```bash
pytest
```

## Milestones

| Milestone | Week | Deliverables | Status |
|-----------|------|--------------|--------|
| M1 | 4 | Project definition, repository, data acquisition pipeline | Complete |
| M2 | 8 | EDA, sliding-window pipeline, XGBoost + 1D-CNN/BiLSTM models, architecture diagram, demo | Complete |
| M3 | 12 | Final report, reproducibility checklist, FastAPI service, Streamlit dashboard on Streamlit Community Cloud | In progress |

## Data source

A. Saxena, K. Goebel, D. Simon, and N. Eklund, "Damage Propagation Modeling for
Aircraft Engine Run-to-Failure Simulation," *International Conference on
Prognostics and Health Management (PHM08)*, 2008. NASA Ames Prognostics Data
Repository.
