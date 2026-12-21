"""Streamlit fleet dashboard: predicted RUL and maintenance alerts per engine.

Run with:
    streamlit run src/serving/dashboard.py

Predictions come from the saved models in this process, or from the scoring
API when ``RUL_API_URL`` is set (as in Docker). The fleet is the NASA test
engines of a subset, whose true RUL is known, or readings you upload.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # streamlit runs this file directly

import altair as alt
import pandas as pd
import streamlit as st

from src.data.download import main as download_data
from src.data.load import load_subset
from src.serving.fleet import alert_counts, fleet_table, make_client, read_readings, true_rul_by_cycle

MODEL_LABELS = {"cnn_bilstm": "CNN-BiLSTM", "xgboost": "XGBoost"}
ALERT_LABELS = {"critical": "⛔ Critical", "warning": "⚠️ Warning", "ok": "✅ OK"}
ALERT_COLOURS = {"critical": "#C0392B", "warning": "#E0A100", "ok": "#2E8540"}
MODEL_COLOURS = {"CNN-BiLSTM": "#0072B2", "XGBoost": "#CC79A7", "True RUL": "#6B6B6B"}
ACTIONS = {"critical": "Schedule maintenance now", "warning": "Plan maintenance soon", "ok": "No action"}

st.set_page_config(page_title="Turbofan fleet monitor", page_icon="✈️", layout="wide")


@st.cache_resource
def client():
    return make_client()


@st.cache_data(show_spinner="Loading NASA test engines…")
def nasa_fleet(subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    _, test, rul = load_subset(subset)
    return test, rul


@st.cache_data(show_spinner="Scoring engines…")
def score(readings: pd.DataFrame, subset: str, model: str, every_cycle: bool = False) -> pd.DataFrame:
    return client().score(readings, subset, model, every_cycle)


def status_scale() -> alt.Scale:
    return alt.Scale(domain=list(ALERT_COLOURS), range=list(ALERT_COLOURS.values()))


def threshold_rules(thresholds: dict) -> alt.Chart:
    rules = pd.DataFrame({"level": ["critical", "warning"], "rul": [thresholds["critical"], thresholds["warning"]]})
    rules["label"] = rules["level"].map(ALERT_LABELS) + " ≤ " + rules["rul"].astype(str)
    base = alt.Chart(rules).encode(y="rul:Q")
    lines = base.mark_rule(strokeDash=[4, 4], strokeWidth=1).encode(
        color=alt.Color("level:N", scale=status_scale(), legend=None))
    text = base.mark_text(align="left", dx=4, dy=-6, fontSize=11, color="#555").encode(x=alt.value(0), text="label:N")
    return lines + text


def fleet_chart(table: pd.DataFrame, thresholds: dict) -> alt.Chart:
    data = table.assign(status=table["alert"].map(ALERT_LABELS), engine=table["unit"].astype(str))
    bars = alt.Chart(data).mark_bar(cornerRadiusTopLeft=2, cornerRadiusTopRight=2).encode(
        x=alt.X("engine:N", sort=alt.EncodingSortField("predicted_rul", order="ascending"),
                title="Engine (most urgent first)", axis=alt.Axis(labels=len(data) <= 60)),
        y=alt.Y("predicted_rul:Q", title="Predicted RUL (cycles)"),
        color=alt.Color("alert:N", scale=status_scale(),
                        legend=alt.Legend(title="Alert", labelExpr="datum.label == 'critical' ? 'Critical' : "
                                          "datum.label == 'warning' ? 'Warning' : 'OK'", orient="top")),
        tooltip=[alt.Tooltip("unit:Q", title="Engine"), alt.Tooltip("cycle:Q", title="Last cycle"),
                 alt.Tooltip("predicted_rul:Q", title="Predicted RUL", format=".0f"),
                 alt.Tooltip("status:N", title="Alert")]
        + ([alt.Tooltip("true_rul:Q", title="True RUL")] if "true_rul" in data else []),
    )
    return (bars + threshold_rules(thresholds)).properties(height=320)


def engine_chart(history: pd.DataFrame, thresholds: dict) -> alt.Chart:
    lines = alt.Chart(history).mark_line(strokeWidth=2).encode(
        x=alt.X("cycle:Q", title="Cycle"),
        y=alt.Y("rul:Q", title="RUL (cycles)"),
        color=alt.Color("series:N", title=None, legend=alt.Legend(orient="top"),
                        scale=alt.Scale(domain=list(MODEL_COLOURS), range=list(MODEL_COLOURS.values()))),
        strokeDash=alt.condition(alt.datum.series == "True RUL", alt.value([5, 4]), alt.value([1, 0])),
        tooltip=["series:N", "cycle:Q", alt.Tooltip("rul:Q", title="RUL", format=".0f")],
    )
    return (lines + threshold_rules(thresholds)).resolve_scale(color="independent").properties(height=340)


def fleet_data(subset: str) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Return (readings, true final RUL or None) for the chosen fleet."""
    source = st.sidebar.radio("Engines", ["NASA test engines", "Upload readings"],
                              help="NASA test engines have a known true RUL to compare against.")
    if source == "Upload readings":
        upload = st.sidebar.file_uploader("CMAPSS text file or CSV", type=["txt", "csv"],
                                          help="26 columns: unit, cycle, op_setting_1-3, sensor_1-21")
        if upload is None:
            st.info("Upload a CMAPSS text file (such as test_FD001.txt) or a CSV with the CMAPSS column names.")
            return None, None
        try:
            return read_readings(upload.getvalue(), upload.name), None
        except ValueError as e:
            st.error(str(e))
            return None, None
    try:
        return nasa_fleet(subset)
    except FileNotFoundError:
        st.warning("The CMAPSS data is not downloaded yet.")
        if st.button("Download from NASA"):
            with st.spinner("Downloading CMAPSS…"):
                download_data([])
            nasa_fleet.clear()
            st.rerun()
        return None, None


def main() -> None:
    api = client()
    try:
        served = api.models()
    except Exception as e:  # API not reachable
        st.error(f"Cannot reach the scoring service ({api.source}): {e}")
        st.stop()
    thresholds = served["alert_thresholds"]
    subsets = sorted({m["subset"] for m in served["models"]})
    models = list(dict.fromkeys(m["model"] for m in served["models"]))

    st.sidebar.title("✈️ Fleet monitor")
    subset = st.sidebar.selectbox("Subset", subsets, help="FD001: one operating condition. FD002: six.")
    model = st.sidebar.radio("Model", models, format_func=lambda m: MODEL_LABELS.get(m, m),
                             index=models.index(served["default_model"]))
    readings, final_rul = fleet_data(subset)
    st.sidebar.caption(
        f"Alerts: critical at {thresholds['critical']} cycles or fewer, warning at {thresholds['warning']} or fewer. "
        f"Predictions from {api.source}."
    )

    st.title("Turbofan fleet monitor")
    st.caption(f"Remaining useful life (RUL) predicted by {MODEL_LABELS.get(model, model)} for {subset} engines, "
               "at each engine's latest cycle.")
    if readings is None:
        return
    try:
        predictions = score(readings, subset, model)
    except Exception as e:
        st.error(f"Scoring failed: {e}")
        return
    table = fleet_table(predictions, final_rul)

    counts = alert_counts(predictions)
    cols = st.columns(4)
    cols[0].metric("Engines", len(table))
    cols[1].metric(ALERT_LABELS["critical"], counts["critical"], help=f"Predicted RUL ≤ {thresholds['critical']}")
    cols[2].metric(ALERT_LABELS["warning"], counts["warning"], help=f"Predicted RUL ≤ {thresholds['warning']}")
    cols[3].metric(ALERT_LABELS["ok"], counts["ok"])

    fleet_tab, alerts_tab, engine_tab = st.tabs(["Fleet", "Maintenance alerts", "Engine detail"])

    with fleet_tab:
        st.altair_chart(fleet_chart(table, thresholds), width="stretch")
        show = table.assign(alert=table["alert"].map(ALERT_LABELS))
        columns = {"unit": "Engine", "cycle": "Last cycle", "predicted_rul": "Predicted RUL", "alert": "Alert",
                   "true_rul": "True RUL", "error": "Error (pred − true)"}
        st.dataframe(show[[c for c in columns if c in show]].rename(columns=columns), hide_index=True,
                     width="stretch",
                     column_config={"Predicted RUL": st.column_config.NumberColumn(format="%.0f"),
                                    "Error (pred − true)": st.column_config.NumberColumn(format="%+.0f")})
        if final_rul is not None:
            late = (table["error"] > 0).mean()
            st.caption(f"{late:.0%} of engines are predicted to have more life left than they really do (late "
                       "predictions), which the NASA score penalises most.")

    with alerts_tab:
        flagged = table[table["alert"] != "ok"]
        if flagged.empty:
            st.success("No engine is at or below the warning threshold.")
        else:
            st.write(f"{len(flagged)} engines need attention, most urgent first.")
            st.dataframe(
                pd.DataFrame({
                    "Engine": flagged["unit"], "Alert": flagged["alert"].map(ALERT_LABELS),
                    "Predicted RUL": flagged["predicted_rul"].round(0).astype(int),
                    "Last cycle": flagged["cycle"], "Action": flagged["alert"].map(ACTIONS),
                }),
                hide_index=True, width="stretch",
            )
            st.download_button("Download alert list (CSV)", flagged.to_csv(index=False),
                               file_name=f"alerts_{subset}_{model}.csv", mime="text/csv")

    with engine_tab:
        unit = st.selectbox("Engine", table["unit"].tolist(),
                            format_func=lambda u: f"Engine {u} ({ALERT_LABELS[table.set_index('unit').at[u, 'alert']]})")
        compare = st.checkbox("Compare both models", value=len(models) > 1, disabled=len(models) < 2)
        engine = readings[readings["unit"] == unit]
        frames = []
        for m in (models if compare else [model]):
            per_cycle = score(engine, subset, m, every_cycle=True)
            frames.append(per_cycle.assign(series=MODEL_LABELS.get(m, m)).rename(columns={"predicted_rul": "rul"}))
        if final_rul is not None:
            truth = true_rul_by_cycle(engine, final_rul).rename(columns={"true_rul": "rul"})
            frames.append(truth.assign(series="True RUL"))
        history = pd.concat(frames, ignore_index=True)[["series", "cycle", "rul"]]

        row = table.set_index("unit").loc[unit]
        cols = st.columns(4)
        cols[0].metric("Predicted RUL", f"{row['predicted_rul']:.0f} cycles")
        cols[1].metric("Alert", row["alert"].capitalize() if row["alert"] != "ok" else "OK")
        cols[2].metric("Cycles observed", int(row["cycle"]))
        if "true_rul" in row:
            cols[3].metric("True RUL", f"{row['true_rul']:.0f} cycles")
            error = row["error"]
            st.caption("The prediction matches the true RUL." if round(error) == 0 else
                       f"The prediction is {abs(error):.0f} cycle{'s' if round(abs(error)) != 1 else ''} {'late (too much life left)' if error > 0 else 'early (safe side)'}.")
        st.altair_chart(engine_chart(history, thresholds), width="stretch")
        st.caption("The models cap RUL at 125 cycles, so early in an engine's life they predict 125 while the true "
                   "RUL is higher. What matters is how closely they track it near failure.")


main()
