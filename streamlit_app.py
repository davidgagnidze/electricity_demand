from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
FULL_ARTIFACT_DIR = ROOT / "data/modeling"
DEMO_ARTIFACT_DIR = ROOT / "data/demo"

FULL_ARTIFACT_FILES = {
    "errors": "final_xgboost_error_rows.parquet",
    "comparison": "final_xgboost_model_comparison.csv",
    "thresholds": "final_xgboost_alert_thresholds.csv",
    "feature_importance": "final_xgboost_feature_importance.csv",
}

DEMO_ARTIFACT_FILES = {
    **FULL_ARTIFACT_FILES,
}

HORIZON_LABELS = {
    1: "h1 - 1 hour ahead",
    24: "h24 - 24 hours ahead",
}

COLORS = {
    "Actual": "#e2e8f0",
    "XGBoost": "#2dd4bf",
    "Persistence": "#f59e0b",
    "Yesterday same hour": "#a78bfa",
    "Last week same hour": "#60a5fa",
    "p95": "#94a3b8",
    "p99": "#cbd5e1",
}

@dataclass(frozen=True)
class DashboardArtifacts:
    errors: pd.DataFrame
    comparison: pd.DataFrame
    thresholds: pd.DataFrame
    feature_importance: pd.DataFrame
    source_mode: str
    source_dir: Path


CSS = """
<style>
    :root {
        color-scheme: dark;
    }
    [data-testid="stAppViewContainer"] {
        background: #0b1120;
        color: #e5edf6;
    }
    [data-testid="stHeader"] {
        background: transparent;
        height: 0;
    }
    [data-testid="stToolbar"],
    [data-testid="stDecoration"],
    [data-testid="stStatusWidget"],
    #MainMenu {
        visibility: hidden;
        height: 0;
    }
    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2rem;
        max-width: 1120px;
    }
    h1, h2, h3 {
        letter-spacing: 0;
        color: #f8fafc;
    }
    h1 {
        font-size: 2.15rem;
        line-height: 1.15;
        margin-bottom: 0.35rem;
    }
    p, label, span, div {
        letter-spacing: 0;
    }
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"],
    [data-testid="stWidgetLabel"] {
        color: #b8c4d6;
    }
    div[data-testid="stMetric"] {
        background: #101827;
        border: 1px solid #263449;
        border-radius: 8px;
        padding: 14px 16px;
        box-shadow: none;
    }
    div[data-testid="stMetric"] * {
        color: #f8fafc !important;
    }
    div[data-testid="stMetricLabel"] p {
        color: #9fb0c7 !important;
        font-weight: 650;
    }
    div[data-testid="stMetricValue"] {
        font-weight: 760;
    }
    div[data-testid="stTabs"] button {
        font-weight: 650;
        color: #b8c4d6;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #5eead4;
    }
    section[data-testid="stSidebar"] {
        background: #0f172a;
        border-right: 1px solid #263449;
    }
    section[data-testid="stSidebar"] * {
        color: #e5edf6 !important;
    }
    section[data-testid="stSidebar"] [data-baseweb="input"],
    section[data-testid="stSidebar"] [data-baseweb="select"],
    section[data-testid="stSidebar"] [data-baseweb="tag"] {
        background-color: #111827 !important;
        border-color: #334155 !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid #263449;
        border-radius: 8px;
        overflow: hidden;
    }
    .intro-text {
        max-width: 900px;
        margin: 0 0 1rem 0;
    }
    .intro-text p {
        color: #cbd5e1;
        margin-bottom: 0.35rem;
        line-height: 1.48;
    }
    .intro-text strong {
        color: #5eead4;
    }
    .supporting-note {
        color: #9fb0c7;
        font-size: 0.88rem;
        margin-top: -0.35rem;
    }
    .demo-note {
        color: #fbbf24;
        font-size: 0.88rem;
        margin: -0.2rem 0 0.8rem 0;
    }
</style>
"""


@st.cache_data(show_spinner=False)
def load_artifacts() -> DashboardArtifacts:
    source_dir, source_mode, filenames = _artifact_source()
    errors = pd.read_parquet(source_dir / filenames["errors"])
    comparison = pd.read_csv(source_dir / filenames["comparison"])
    thresholds = pd.read_csv(source_dir / filenames["thresholds"])
    feature_importance = pd.read_csv(source_dir / filenames["feature_importance"])
    errors["timestamp_local"] = pd.to_datetime(errors["timestamp_local"])
    errors["target_timestamp"] = pd.to_datetime(errors["target_timestamp"])
    return DashboardArtifacts(
        errors=errors,
        comparison=comparison,
        thresholds=thresholds,
        feature_importance=feature_importance,
        source_mode=source_mode,
        source_dir=source_dir,
    )


def _artifact_source() -> tuple[Path, str, dict[str, str]]:
    full_missing = _missing_artifacts(FULL_ARTIFACT_DIR, FULL_ARTIFACT_FILES)
    if not full_missing:
        return FULL_ARTIFACT_DIR, "full", FULL_ARTIFACT_FILES

    demo_missing = _missing_artifacts(DEMO_ARTIFACT_DIR, DEMO_ARTIFACT_FILES)
    if not demo_missing:
        return DEMO_ARTIFACT_DIR, "demo", DEMO_ARTIFACT_FILES

    missing_text = "\n".join(
        [
            "Full artifacts missing:",
            *[str(path.relative_to(ROOT)) for path in full_missing],
            "Demo artifacts missing:",
            *[str(path.relative_to(ROOT)) for path in demo_missing],
        ]
    )
    raise FileNotFoundError(missing_text)


def _missing_artifacts(directory: Path, filenames: dict[str, str]) -> list[Path]:
    return [
        directory / filename
        for filename in filenames.values()
        if not (directory / filename).exists()
    ]


def main() -> None:
    st.set_page_config(
        page_title="Dayton electricity demand",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    try:
        artifacts = load_artifacts()
    except FileNotFoundError as exc:
        st.error("Dashboard artifacts are missing.")
        st.code(
            "python -m electricity_demand.error_analysis_pipeline run "
            "--config configs/dayton_evaluation.yaml",
            language="bash",
        )
        st.text(str(exc))
        return

    st.title("Dayton electricity demand")
    render_explanation()
    if artifacts.source_mode == "demo":
        st.markdown(
            (
                '<div class="demo-note">Demo mode: using committed '
                "evaluation artifacts from data/demo because full generated artifacts "
                "were not found.</div>"
            ),
            unsafe_allow_html=True,
        )

    horizon = _sidebar_horizon()
    horizon_errors = artifacts.errors.loc[artifacts.errors["horizon"].eq(horizon)].copy()
    selected_dates = _sidebar_date_range(horizon_errors)
    filtered = _filter_dates(horizon_errors, selected_dates)
    if filtered.empty:
        st.warning("No rows in the selected target-date range.")
        return

    p95_load = _threshold_value(artifacts.thresholds, "p95")
    p99_load = _threshold_value(artifacts.thresholds, "p99")

    overview_tab, peak_risk_tab, feature_tab = st.tabs(
        ["Overview", "Peak Risk", "Feature Drivers"]
    )

    with overview_tab:
        render_overview(artifacts.comparison, filtered, horizon)

    with peak_risk_tab:
        render_peak_risk(filtered, horizon, p95_load, p99_load)

    with feature_tab:
        render_feature_drivers(artifacts.feature_importance, horizon)


def render_explanation() -> None:
    st.markdown(
        """
        <div class="intro-text">
            <p>This view summarizes Dayton hourly electricity demand forecasts
            on the holdout period and compares them with simple rules that are
            easy to understand. <strong>MW</strong> means megawatt, the unit
            used here to measure electricity demand.</p>
            <p><strong>Persistence</strong> predicts the future target using the
            load observed at the forecast time. If the trained forecast beats
            persistence, it is adding value beyond "demand stays the same."</p>
            <p><strong>h1</strong> is the exact load one hour ahead.
            <strong>h24</strong> is the exact load 24 hours ahead, not the total
            demand over the next day.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview(
    comparison: pd.DataFrame,
    filtered: pd.DataFrame,
    horizon: int,
) -> None:
    horizon_comparison = _overview_models(comparison, horizon)
    st.subheader("Model comparison")

    chart_col, scatter_col = st.columns([1, 1])
    ordered = horizon_comparison.sort_values("mae", ascending=True)

    with chart_col:
        fig, ax = plt.subplots(figsize=(5.1, 2.65))
        labels = ordered["model_name"].tolist()
        y = np.arange(len(ordered))
        bar_colors = [_model_color(label) for label in labels]
        ax.barh(y, ordered["mae"], color=bar_colors, alpha=0.92)
        ax.set_yticks(y)
        ax.set_yticklabels(labels)
        ax.invert_yaxis()
        ax.set_xlabel("MAE (MW)")
        ax.set_title(f"{HORIZON_LABELS[horizon]}: average error")
        max_mae = float(ordered["mae"].max())
        ax.set_xlim(0, max_mae * 1.18)
        for position, value in enumerate(ordered["mae"]):
            ax.text(
                value + max_mae * 0.025,
                position,
                f"{value:.0f}",
                va="center",
                color="#cbd5e1",
                fontsize=8,
            )
        _polish_axis(ax)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

    with scatter_col:
        scatter_frame = _sample_frame(filtered, max_rows=4500)
        fig, ax = plt.subplots(figsize=(4.6, 3.15))
        ax.scatter(
            scatter_frame["actual"],
            scatter_frame["prediction"],
            s=8,
            alpha=0.24,
            color=COLORS["XGBoost"],
            edgecolors="none",
        )
        low = min(scatter_frame["actual"].min(), scatter_frame["prediction"].min())
        high = max(scatter_frame["actual"].max(), scatter_frame["prediction"].max())
        ax.plot([low, high], [low, high], color="#e2e8f0", linewidth=0.9)
        ax.set_xlabel("Actual MW")
        ax.set_ylabel("Predicted MW")
        ax.set_title("Actual vs predicted")
        _polish_axis(ax)
        fig.tight_layout()
        st.pyplot(fig, clear_figure=True)

    table = horizon_comparison[
        [
            "model_name",
            "mae",
            "rmse",
            "p95_abs_error",
            "p99_abs_error",
        ]
    ].copy()
    table = table.rename(
        columns={
            "model_name": "Model",
            "mae": "MAE",
            "rmse": "RMSE",
            "p95_abs_error": "P95 abs error",
            "p99_abs_error": "P99 abs error",
        }
    )
    st.dataframe(
        table.round(3),
        width="stretch",
        height=178,
        hide_index=True,
    )


def _overview_models(comparison: pd.DataFrame, horizon: int) -> pd.DataFrame:
    frame = comparison.loc[comparison["horizon"].eq(horizon)].sort_values("mae").copy()
    frame["model_name"] = frame["model_name"].replace({"Final XGBoost": "XGBoost"})
    if horizon == 24:
        frame = frame.loc[frame["model_key"].ne("yesterday_same_hour")]
    return frame


def _model_color(model_name: str) -> str:
    return COLORS.get(model_name, "#64748b")


def _risk_confusion_matrix(frame: pd.DataFrame, threshold: float) -> np.ndarray:
    actual_high = frame["actual"].ge(threshold)
    predicted_high = frame["prediction"].ge(threshold)
    true_negative = int((~actual_high & ~predicted_high).sum())
    false_positive = int((~actual_high & predicted_high).sum())
    false_negative = int((actual_high & ~predicted_high).sum())
    true_positive = int((actual_high & predicted_high).sum())
    return np.array([[true_negative, false_positive], [false_negative, true_positive]])


def _risk_confusion_stats(matrix: np.ndarray) -> dict[str, int | float]:
    true_negative, false_positive = matrix[0]
    false_negative, true_positive = matrix[1]
    predicted_high = false_positive + true_positive
    actual_high = false_negative + true_positive
    precision = true_positive / predicted_high if predicted_high else 0.0
    recall = true_positive / actual_high if actual_high else 0.0
    return {
        "tn": int(true_negative),
        "fp": int(false_positive),
        "fn": int(false_negative),
        "tp": int(true_positive),
        "predicted_high": int(predicted_high),
        "actual_high": int(actual_high),
        "precision": precision,
        "recall": recall,
    }


def _plot_confusion_matrix(
    matrix: np.ndarray,
    label: str,
    threshold: float,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(4.65, 3.25))
    fig.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")

    cell_colors = [["#1e293b", "#78350f"], ["#7f1d1d", "#115e59"]]
    cell_labels = [["Correct normal", "False alarm"], ["Missed high", "Correct high"]]
    for row in range(2):
        for column in range(2):
            ax.add_patch(
                plt.Rectangle(
                    (column, row),
                    1,
                    1,
                    facecolor=cell_colors[row][column],
                    edgecolor="#475569",
                    linewidth=1.2,
                )
            )
            ax.text(
                column + 0.5,
                row + 0.43,
                cell_labels[row][column],
                ha="center",
                va="center",
                color="#e5edf6",
                fontsize=9,
                fontweight="semibold",
            )
            ax.text(
                column + 0.5,
                row + 0.67,
                f"{int(matrix[row, column]):,}",
                ha="center",
                va="center",
                color="#f8fafc",
                fontsize=13,
                fontweight="bold",
            )

    ax.set_xlim(0, 2)
    ax.set_ylim(2, 0)
    ax.set_xticks([0.5, 1.5])
    ax.set_xticklabels(["Predicted normal", "Predicted high"])
    ax.set_yticks([0.5, 1.5])
    ax.set_yticklabels(["Actual normal", "Actual high"])
    ax.set_title(f"{label} >= {threshold:,.0f} MW")
    ax.tick_params(colors="#cbd5e1", length=0, labelsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.title.set_color("#f8fafc")
    fig.tight_layout()
    return fig


def render_peak_risk(
    filtered: pd.DataFrame,
    horizon: int,
    p95_load: float,
    p99_load: float,
) -> None:
    st.subheader("Peak risk")
    st.markdown(
        """
        This view treats the forecast as a simple high-demand alert. For each
        threshold, the model either predicts that demand will cross the line or
        it does not. The matrix compares that alert with what actually happened.
        The p95 and p99 demand levels are fixed from the training period only.
        """
    )

    p95_col, p99_col = st.columns(2)
    for column, label, threshold in [
        (p95_col, "p95 high demand", p95_load),
        (p99_col, "p99 extreme demand", p99_load),
    ]:
        matrix = _risk_confusion_matrix(filtered, threshold)
        stats = _risk_confusion_stats(matrix)
        with column:
            fig = _plot_confusion_matrix(matrix, label, threshold)
            st.pyplot(fig, clear_figure=True)
            st.markdown(
                (
                    f"Correct high-demand alerts: **{stats['tp']:,}** of "
                    f"**{stats['actual_high']:,}** actual high-demand hours. "
                    f"False alarms: **{stats['fp']:,}**. "
                    f"Misses: **{stats['fn']:,}**. "
                    f"Precision: **{stats['precision']:.1%}**. "
                    f"Recall: **{stats['recall']:.1%}**."
                )
            )


def render_feature_drivers(feature_importance: pd.DataFrame, horizon: int) -> None:
    st.subheader("Feature drivers")
    st.markdown(
        """
        XGBoost relies mostly on recent observed load. Calendar patterns and
        weather variables add secondary context, especially farther ahead.
        Importance here is XGBoost gain importance: it describes which features
        helped the fitted trees, not a causal effect on electricity demand.
        """
    )
    frame = feature_importance.loc[
        feature_importance["horizon"].eq(horizon)
        & feature_importance["importance"].gt(0)
    ].copy()
    if frame.empty:
        st.warning("No positive feature-importance rows are available for this horizon.")
        return

    top = frame.sort_values("importance", ascending=False).head(12)
    top = top.sort_values("importance", ascending=True)
    labels = [_display_feature_name(feature) for feature in top["feature"]]

    fig, ax = plt.subplots(figsize=(7.2, 3.25))
    y = np.arange(len(top))
    ax.barh(y, top["importance"], color=COLORS["XGBoost"], alpha=0.92)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("XGBoost importance")
    ax.set_title(f"Top feature drivers, {HORIZON_LABELS[horizon]}")
    _polish_axis(ax)
    fig.tight_layout()
    st.pyplot(fig, clear_figure=True)


def _display_feature_name(feature: str) -> str:
    replacements = {
        "load_current": "Current load",
        "calendar_load_lag_1": "Load 1h ago",
        "sequence_load_lag_1": "Previous row load",
        "calendar_load_lag_24": "Load 24h ago",
        "calendar_load_lag_168": "Load 168h ago",
        "apparent_temperature": "Apparent temperature",
    }
    return replacements.get(feature, feature.replace("_", " ").title())


def _sidebar_horizon() -> int:
    with st.sidebar:
        st.header("Controls")
        return st.radio(
            "Forecast horizon",
            [1, 24],
            format_func=lambda value: HORIZON_LABELS[value],
        )


def _sidebar_date_range(frame: pd.DataFrame) -> tuple[object, object]:
    min_date = frame["target_timestamp"].min().date()
    max_date = frame["target_timestamp"].max().date()
    with st.sidebar:
        selected = st.date_input(
            "Target date range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )
    if isinstance(selected, (list, tuple)) and len(selected) == 2:
        return selected[0], selected[1]
    if isinstance(selected, (list, tuple)) and len(selected) == 1:
        return selected[0], selected[0]
    return selected, selected


def _filter_dates(
    frame: pd.DataFrame,
    selected_dates: tuple[object, object],
) -> pd.DataFrame:
    start_date, end_date = selected_dates
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date) + pd.Timedelta(days=1)
    return frame.loc[
        frame["target_timestamp"].ge(start) & frame["target_timestamp"].lt(end)
    ].copy()


def _threshold_value(thresholds: pd.DataFrame, threshold: str) -> float:
    match = thresholds.loc[
        thresholds["scope"].eq("train") & thresholds["threshold"].eq(threshold),
        "load_mw",
    ]
    if match.empty:
        return float("nan")
    return float(match.iloc[0])


def _sample_frame(frame: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if len(frame) <= max_rows:
        return frame
    return frame.sample(max_rows, random_state=42).sort_values("target_timestamp")


def _polish_axis(ax) -> None:
    ax.figure.patch.set_facecolor("#0b1120")
    ax.set_facecolor("#0b1120")
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#475569")
    ax.spines["bottom"].set_color("#475569")
    ax.tick_params(colors="#cbd5e1", labelsize=8)
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("#f8fafc")
    legend = ax.get_legend()
    if legend is not None:
        for text in legend.get_texts():
            text.set_color("#cbd5e1")


if __name__ == "__main__":
    main()
