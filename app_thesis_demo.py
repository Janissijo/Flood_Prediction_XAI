"""
app_thesis_demo.py
------------------
Honest, Model-Backed Thesis Presentation Dashboard for:
"A Feasibility Study and Experimental Evaluation of Multi-Source Machine Learning
for Flood Hazard Classification in Kerala: Data Constraints, Model Behavior, and Event Case Studies"

All predictions, probabilities, and local SHAP explanations are computed directly
from the saved Phase 4B Stage 2 XGBoost models (xgb_stage2_full.json, xgb_stage2_binary.json),
the Stage 1 LSTM forecasts (stage1_lstm_forecasts.parquet), the horizon evaluation outputs
(stage2_horizon_predictions.parquet), and audited datasets in Data/ and outputs/tables/.
"""

import os
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import streamlit as st

st.set_page_config(
    page_title="Kerala Flood Hazard Feasibility Study — Thesis Demo",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FEATURES_C = [
    "rain_1d", "rain_2d_sum", "rain_3d_sum", "rain_3d_to_30d_ratio", "rain_zscore",
    "rainfall_api_k92", "rain_roll_7d", "rain_roll_14d", "rain_roll_30d",
    "elevation", "slope", "hand", "twi",
    "stage1_pred_72h_rain", "stage1_pred_d1", "stage1_pred_d2", "stage1_pred_d3",
    "cwc_rwl_zscore_max", "cwc_rwl_zscore_mean", "cwc_q_zscore_max", "cwc_q_zscore_mean",
    "cwc_rwl_rise_1d_max", "cwc_rwl_rise_3d_max", "cwc_q_rise_1d_max", "cwc_q_rise_3d_max",
]

FEATURE_LABELS = {
    "rain_1d": "1-Day Rain (t)",
    "rain_2d_sum": "2-Day Rain Sum",
    "rain_3d_sum": "3-Day Rain Sum",
    "rain_3d_to_30d_ratio": "Burstiness (3d/30d)",
    "rain_zscore": "District Rain Z-Score",
    "rainfall_api_k92": "API Wetness Proxy (k=0.92)",
    "rain_roll_7d": "7-Day Rolling Rain",
    "rain_roll_14d": "14-Day Rolling Rain",
    "rain_roll_30d": "30-Day Rolling Rain",
    "elevation": "Elevation (m)",
    "slope": "Slope (deg)",
    "hand": "HAND (m)",
    "twi": "TWI",
    "stage1_pred_72h_rain": "LSTM 72h Forecast Rain",
    "stage1_pred_d1": "LSTM 24h Rain (t+1)",
    "stage1_pred_d2": "LSTM 48h Rain (t+2)",
    "stage1_pred_d3": "LSTM 72h Rain (t+3)",
    "cwc_rwl_zscore_max": "CWC River RWL Z-Max",
    "cwc_rwl_zscore_mean": "CWC River RWL Z-Mean",
    "cwc_q_zscore_max": "CWC Discharge Z-Max",
    "cwc_q_zscore_mean": "CWC Discharge Z-Mean",
    "cwc_rwl_rise_1d_max": "CWC RWL 1d Rise",
    "cwc_rwl_rise_3d_max": "CWC RWL 3d Rise",
    "cwc_q_rise_1d_max": "CWC Discharge 1d Rise",
    "cwc_q_rise_3d_max": "CWC Discharge 3d Rise",
}

RISK_NAMES = {
    0: "0 - Normal",
    1: "1 - Moderate Alert",
    2: "2 - Severe Inundation",
    3: "3 - Catastrophic Extreme",
}


@st.cache_resource
def load_models_and_explainer():
    m_full = xgb.XGBClassifier()
    m_full.load_model(os.path.join(BASE_DIR, "outputs", "models", "xgb_stage2_full.json"))
    m_bin = xgb.XGBClassifier()
    m_bin.load_model(os.path.join(BASE_DIR, "outputs", "models", "xgb_stage2_binary.json"))
    explainer = shap.TreeExplainer(m_bin)
    return m_full, m_bin, explainer


@st.cache_data
def load_test_features_and_metadata():
    """Rebuild exact Phase 4B 25-feature table for 2021 test evaluation & live SHAP."""
    df_master = pd.read_parquet(os.path.join(BASE_DIR, "Data", "master_dataset_clean.parquet"))
    df_stage1 = pd.read_parquet(os.path.join(BASE_DIR, "Data", "stage1_lstm_forecasts.parquet"))
    df_st = pd.read_parquet(os.path.join(BASE_DIR, "Data", "cwc_stations_daily_2018_2021.parquet"))
    df_chirps = pd.read_parquet(os.path.join(BASE_DIR, "Data", "chirps_clean_2018_2021.parquet"))
    df_t0_preds = pd.read_parquet(os.path.join(BASE_DIR, "Data", "stage2_test_predictions.parquet"))
    df_hz_preds = pd.read_parquet(os.path.join(BASE_DIR, "Data", "stage2_horizon_predictions.parquet"))

    # 1. Station-level CWC normalizations fit strictly on 2018-2019
    df_train_st = df_st[(df_st["date"] >= "2018-01-01") & (df_st["date"] <= "2019-12-31")]
    st_stats = {}
    for st_name, grp in df_train_st.groupby("Station"):
        rwl_s = grp["rwl_max"].std()
        q_s = grp["discharge_max"].std()
        st_stats[st_name] = {
            "rwl_mean": grp["rwl_max"].mean(),
            "rwl_std": rwl_s if pd.notna(rwl_s) and rwl_s > 1e-4 else 1.0,
            "q_mean": grp["discharge_max"].mean(),
            "q_std": q_s if pd.notna(q_s) and q_s > 1e-4 else 1.0,
        }

    st_dfs = []
    for st_name, grp in df_st.groupby("Station"):
        grp = grp.sort_values("date").copy()
        stats = st_stats[st_name]
        grp["rwl_zscore"] = (grp["rwl_max"] - stats["rwl_mean"]) / stats["rwl_std"]
        grp["q_zscore"] = (grp["discharge_max"] - stats["q_mean"]) / stats["q_std"]
        grp["rwl_rise_1d"] = grp["rwl_zscore"].diff(1)
        grp["rwl_rise_3d"] = grp["rwl_zscore"].diff(3)
        grp["q_rise_1d"] = grp["q_zscore"].diff(1)
        grp["q_rise_3d"] = grp["q_zscore"].diff(3)
        st_dfs.append(grp)

    df_st_norm = pd.concat(st_dfs, ignore_index=True)

    # Duplicate Pathanamthitta inflow stations as Alappuzha proxy (vectorized equivalent)
    proxy_stations = ["MALAKKARA", "KALLOOPPARA", "THUMPAMON"]
    alapp_proxy = df_st_norm[df_st_norm["Station"].isin(proxy_stations)].copy()
    alapp_proxy["district"] = "Alappuzha"
    df_st_all = pd.concat([df_st_norm, alapp_proxy], ignore_index=True)

    df_dist_cwc = (
        df_st_all.groupby(["district", "date"], as_index=False)
        .agg(
            cwc_rwl_zscore_max=("rwl_zscore", "max"),
            cwc_rwl_zscore_mean=("rwl_zscore", "mean"),
            cwc_q_zscore_max=("q_zscore", "max"),
            cwc_q_zscore_mean=("q_zscore", "mean"),
            cwc_rwl_rise_1d_max=("rwl_rise_1d", "max"),
            cwc_rwl_rise_3d_max=("rwl_rise_3d", "max"),
            cwc_q_rise_1d_max=("q_rise_1d", "max"),
            cwc_q_rise_3d_max=("q_rise_3d", "max"),
        )
    )

    # 2. Short-burst CHIRPS features fit strictly on 2018-2019
    df_train_chirps = df_chirps[(df_chirps["date"] >= "2018-01-01") & (df_chirps["date"] <= "2019-12-31")]
    dist_rain_stats = {}
    for d_name, grp in df_train_chirps.groupby("district"):
        s_val = grp["precipitation"].std()
        dist_rain_stats[d_name] = {
            "mean": float(grp["precipitation"].mean()),
            "std": float(s_val) if pd.notna(s_val) and s_val > 1e-4 else 1.0,
        }

    chirps_dfs = []
    for d_name, grp in df_chirps.groupby("district"):
        grp = grp.sort_values("date").copy()
        grp["rain_1d"] = grp["precipitation"]
        grp["rain_2d_sum"] = grp["precipitation"].rolling(2, min_periods=1).sum()
        grp["rain_3d_sum"] = grp["rain_roll_3d"]
        grp["rain_3d_to_30d_ratio"] = grp["rain_3d_sum"] / (grp["rain_roll_30d"] + 1.0)
        grp["rain_zscore"] = (grp["precipitation"] - dist_rain_stats[d_name]["mean"]) / dist_rain_stats[d_name]["std"]
        chirps_dfs.append(grp)

    df_chirps_burst = pd.concat(chirps_dfs, ignore_index=True)
    burst_cols = ["district", "date", "rain_1d", "rain_2d_sum", "rain_3d_sum", "rain_3d_to_30d_ratio", "rain_zscore"]
    forecast_cols = ["district", "date", "stage1_pred_72h_rain", "stage1_pred_d1", "stage1_pred_d2", "stage1_pred_d3"]

    df_test_base = df_master[df_master["split"] == "test"].copy()
    df_test = df_test_base.merge(df_dist_cwc, on=["district", "date"], how="left")
    df_test = df_test.merge(df_chirps_burst[burst_cols], on=["district", "date"], how="left")
    df_test = df_test.merge(df_stage1[forecast_cols], on=["district", "date"], how="left")
    df_test = df_test.merge(
        df_t0_preds[["district", "date", "pred_risk_C", "prob_disaster_4class", "pred_binary_warning", "prob_binary_warning"]],
        on=["district", "date"],
        how="left",
    )

    df_topo = pd.read_csv(os.path.join(BASE_DIR, "Data", "kerala_districts_fixed_topographic_features.csv"))
    df_topo["ADM2_NAME"] = df_topo["ADM2_NAME"].replace({"Pattanamtitta": "Pathanamthitta"})
    return df_test, df_hz_preds, df_topo, dist_rain_stats


@st.cache_data
def load_audit_tables():
    t_gap = pd.read_csv(os.path.join(BASE_DIR, "outputs", "tables", "cwc_gap_audit.csv"))
    t_lstm = pd.read_csv(os.path.join(BASE_DIR, "outputs", "tables", "stage1_lstm_metrics.csv"))
    t_xgb = pd.read_csv(os.path.join(BASE_DIR, "outputs", "tables", "stage2_xgboost_metrics.csv"))
    t_hz = pd.read_csv(os.path.join(BASE_DIR, "outputs", "tables", "stage2_horizon_metrics.csv"))
    t_cm = pd.read_csv(os.path.join(BASE_DIR, "outputs", "tables", "stage2_confusion_matrix.csv"))
    return t_gap, t_lstm, t_xgb, t_hz, t_cm


def plot_local_shap(explainer, x_row: pd.DataFrame, title: str):
    sv = explainer.shap_values(x_row)[0]
    base_val = float(np.ravel(explainer.expected_value)[0])
    df_s = pd.DataFrame({
        "feature": [FEATURE_LABELS.get(f, f) for f in FEATURES_C],
        "value": [x_row.iloc[0][f] for f in FEATURES_C],
        "shap": sv,
    })
    df_s["abs_shap"] = df_s["shap"].abs()
    top = df_s.sort_values("abs_shap", ascending=False).head(10).iloc[::-1]

    fig, ax = plt.subplots(figsize=(7.5, 4.3), dpi=140)
    colors = ["#D32F2F" if v > 0 else "#1976D2" for v in top["shap"]]
    labels = []
    for _, r in top.iterrows():
        val_str = "NaN" if pd.isna(r["value"]) else f"{r['value']:.2f}"
        labels.append(f"{r['feature']} ({val_str})")
    ax.barh(labels, top["shap"].to_numpy(dtype=float), color=colors, edgecolor="black", linewidth=0.5)
    ax.axvline(0.0, color="#333333", linewidth=1.0)
    ax.set_xlabel("SHAP Value (Log-Odds Impact on Binary Warning Head)")
    ax.set_title(f"{title}\n(Base log-odds = {base_val:.2f}, Sum SHAP = {sv.sum():+.2f})", fontsize=10, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    return fig


def main():
    m_full, m_bin, explainer = load_models_and_explainer()
    df_test, df_hz_preds, df_topo, dist_rain_stats = load_test_features_and_metadata()
    t_gap, t_lstm, t_xgb, t_hz, t_cm = load_audit_tables()

    st.title("Kerala Flood Hazard Feasibility Study (2018–2021)")
    st.caption(
        "Model-backed thesis explorer using saved Phase 4B Stage 2 XGBoost models "
        "(same-day target t + forward horizons t+1..t+3), Stage 1 LSTM forecasts, and TreeExplainer SHAP."
    )
    st.info(
        "**Scope Disclosure:** Phase 4B features and tree regularization were tuned after inspecting 2021 errors. "
        "Same-day (`t`) alerts had 0-day advance lead time on Oct 16, 2021; severe Class 3 recall is `0.00%` (0/4); "
        "Kottayam and Wayanad have 0 water-level rows in downloaded Basin-031 files."
    )

    tab1, tab2, tab3 = st.tabs([
        "1. Oct 2021 Case Study Replay",
        "2. Live Model C What-If Explorer",
        "3. Data Audit & Verified Benchmarks",
    ])

    # =========================================================
    # TAB 1: REAL HISTORICAL REPLAY + LIVE SHAP
    # =========================================================
    with tab1:
        districts = sorted(df_test["district"].unique())
        c1, c2, c3 = st.columns([1.2, 1.2, 1.4])
        with c1:
            sel_dist = st.selectbox(
                "District (2021 Out-of-Time Test)",
                districts,
                index=districts.index("Pathanamthitta") if "Pathanamthitta" in districts else 0,
            )
        with c2:
            horizon_choice = st.selectbox(
                "Target Horizon Evaluated",
                ["t+0 (Same-Day Diagnostic)", "t+1 (24h Ahead)", "t+2 (48h Ahead)", "t+3 (72h Ahead)"],
            )
        with c3:
            win_mode = st.radio(
                "Date Window",
                ["Oct 10–20, 2021 (Disaster Focus)", "Full 2021 Monsoon (May–Dec)"],
                horizontal=True,
            )

        sub_feat = df_test[df_test["district"] == sel_dist].sort_values("date").copy()

        if horizon_choice.startswith("t+0"):
            df_view = sub_feat.copy()
            df_view["eval_date"] = df_view["date"]
            df_view["eval_truth"] = df_view["ground_truth_risk"]
            df_view["eval_pred_cls"] = df_view["pred_risk_C"]
            df_view["eval_prob_bin"] = df_view["prob_binary_warning"]
        else:
            hz_tag = horizon_choice.split()[0]
            sub_hz = df_hz_preds[(df_hz_preds["horizon"] == hz_tag) & (df_hz_preds["district"] == sel_dist)].copy()
            df_view = sub_hz.merge(
                sub_feat[["date"] + FEATURES_C],
                on="date",
                how="left",
                suffixes=("", "_feat"),
            )
            df_view["eval_date"] = df_view["target_date"]
            df_view["eval_truth"] = df_view["ground_truth_risk"]
            df_view["eval_pred_cls"] = df_view["pred_risk_C"]
            df_view["eval_prob_bin"] = df_view["prob_binary_warning_C"]

        df_view["eval_dt"] = pd.to_datetime(df_view["eval_date"])
        if win_mode.startswith("Oct"):
            df_plot = df_view[(df_view["eval_dt"] >= "2021-10-10") & (df_view["eval_dt"] <= "2021-10-20")].copy()
        else:
            df_plot = df_view.copy()

        avail_dates = df_plot["date"].tolist()
        default_dt = "2021-10-16" if "2021-10-16" in avail_dates else avail_dates[len(avail_dates) // 2]
        inspect_date = st.select_slider(
            "Select Feature Date (t) for Live Local SHAP Inspection:",
            options=avail_dates,
            value=default_dt,
        )

        row_sel = df_plot[df_plot["date"] == inspect_date].iloc[0]
        feat_row = sub_feat[sub_feat["date"] == inspect_date][FEATURES_C]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Target Date", str(row_sel["eval_date"]))
        k2.metric("Actual KSDMA Risk", RISK_NAMES.get(int(row_sel["eval_truth"]), str(row_sel["eval_truth"])))
        k3.metric("Model C Predicted Class", RISK_NAMES.get(int(row_sel["eval_pred_cls"]), str(row_sel["eval_pred_cls"])))
        k4.metric("Binary Warning Prob", f"{float(row_sel['eval_prob_bin']):.3f}")
        rwl_z = feat_row.iloc[0]["cwc_rwl_zscore_max"]
        k5.metric("CWC RWL Z-Max", "NaN (No RWL)" if pd.isna(rwl_z) else f"{rwl_z:.2f} sigma")

        left_col, right_col = st.columns([1.15, 1.0])
        with left_col:
            fig_tl, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5.2), dpi=130, sharex=True)
            x_py = pd.to_datetime(df_plot["eval_date"]).dt.to_pydatetime()
            x_num = np.asarray(mdates.date2num(x_py), dtype=float)
            y_prob = np.asarray(df_plot["eval_prob_bin"], dtype=float)
            y_rain = np.asarray(df_plot["rain_3d_sum"], dtype=float)

            # Highlight positive ground-truth disaster days
            for x_i, truth_val in zip(x_num, df_plot["eval_truth"].values):
                if truth_val >= 1:
                    ax1.axvspan(float(x_i) - 0.42, float(x_i) + 0.42, color="#FFCDD2", alpha=0.55)

            ax1.plot(x_num, y_prob, marker="o", color="#1E88E5", linewidth=2, label="Model C Binary Prob")
            ax1.axhline(0.5, color="#D32F2F", linestyle="--", linewidth=1, label="Decision Threshold (0.50)")
            sel_x = float(mdates.date2num(pd.to_datetime(row_sel["eval_date"]).to_pydatetime()))
            ax1.axvline(sel_x, color="#111111", linestyle=":", linewidth=1.2)
            ax1.set_ylim(-0.05, 1.05)
            ax1.set_ylabel("Warning Probability")
            ax1.set_title(f"{sel_dist} — {horizon_choice} (Shaded = Actual Risk >= 1)", fontweight="bold")
            ax1.legend(loc="upper left", fontsize=8)
            ax1.grid(alpha=0.3)

            ax2.bar(x_num, y_rain, width=0.6, color="#64B5F6", alpha=0.8, label="3-Day CHIRPS Rain (mm)")
            ax2.set_ylabel("3-Day Rain (mm)", color="#1565C0")
            ax2_r = ax2.twinx()
            if df_plot["cwc_rwl_zscore_max"].notna().any():
                y_rwl = np.asarray(df_plot["cwc_rwl_zscore_max"], dtype=float)
                ax2_r.plot(x_num, y_rwl, color="#E65100", marker="s", linewidth=1.8, label="CWC RWL Z-Max")
                ax2_r.set_ylabel("River Stage Z-Score", color="#E65100")
            else:
                ax2_r.text(0.5, 0.5, "No RWL Telemetry in Downloaded Files", transform=ax2_r.transAxes, ha="center", color="#B71C1C")
                ax2_r.set_yticks([])
            ax2.xaxis_date()
            ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax2.grid(alpha=0.3)
            fig_tl.autofmt_xdate(rotation=30)
            plt.tight_layout()
            st.pyplot(fig_tl)
            plt.close(fig_tl)

        with right_col:
            if horizon_choice.startswith("t+0"):
                fig_sh = plot_local_shap(explainer, feat_row, f"Live Stage 2 SHAP Attribution ({sel_dist}, t={inspect_date})")
                st.pyplot(fig_sh)
                plt.close(fig_sh)
            else:
                st.caption(
                    f"Showing Phase 4B same-day Stage 2 SHAP on feature date t={inspect_date}. "
                    f"(Forward horizon `{horizon_choice.split()[0]}` metrics are tabulated in Tab 3.)"
                )
                fig_sh = plot_local_shap(explainer, feat_row, f"Stage 2 Feature Attribution on Input Date t={inspect_date}")
                st.pyplot(fig_sh)
                plt.close(fig_sh)

    # =========================================================
    # TAB 2: LIVE WHAT-IF SCENARIO EXPLORER (REAL XGBOOST)
    # =========================================================
    with tab2:
        st.subheader("Live Inference on Real Phase 4B Stage 2 XGBoost Models (`t+0`)")
        st.markdown(
            "Seed the inputs from any real 2021 district-day, then adjust rainfall, Stage 1 LSTM forecasts, "
            "or CWC river telemetry (e.g., toggle missing RWL on Kottayam) to see live `predict_proba` and `TreeExplainer` output."
        )

        s1, s2 = st.columns(2)
        with s1:
            w_dist = st.selectbox("District (Terrain Auto-Loaded):", sorted(df_test["district"].unique()), index=sorted(df_test["district"].unique()).index("Kottayam"))
        sub_w = df_test[df_test["district"] == w_dist].sort_values("date")
        w_dates = sub_w["date"].tolist()
        with s2:
            w_date = st.selectbox("Seed Values from Date:", w_dates, index=w_dates.index("2021-10-16") if "2021-10-16" in w_dates else 0)

        seed_row = sub_w[sub_w["date"] == w_date].iloc[0]
        topo_row = df_topo[df_topo["ADM2_NAME"] == w_dist].iloc[0]

        st.markdown(
            f"**Static Terrain ({w_dist}):** Elevation = `{topo_row['elevation']:.1f} m` | "
            f"Slope = `{topo_row['slope']:.2f} deg` | HAND = `{topo_row['hand']:.2f} m` | TWI = `{topo_row['twi']:.2f}`"
        )

        col_in1, col_in2, col_in3 = st.columns(3)
        with col_in1:
            st.markdown("**CHIRPS Rain & Wetness Proxy**")
            in_r1d = st.slider("1-Day Rain (mm)", 0.0, 250.0, float(seed_row["rain_1d"]))
            in_r2d = st.slider("2-Day Rain Sum (mm)", 0.0, 350.0, float(seed_row["rain_2d_sum"]))
            in_r3d = st.slider("3-Day Rain Sum (mm)", 0.0, 450.0, float(seed_row["rain_3d_sum"]))
            in_r7d = st.slider("7-Day Rain Roll (mm)", 0.0, 650.0, float(seed_row["rain_roll_7d"]))
            in_r14d = st.slider("14-Day Rain Roll (mm)", 0.0, 900.0, float(seed_row["rain_roll_14d"]))
            in_r30d = st.slider("30-Day Rain Roll (mm)", 0.0, 1400.0, float(seed_row["rain_roll_30d"]))
            in_api = st.slider("API Wetness Proxy (k=0.92)", 0.0, 450.0, float(seed_row["rainfall_api_k92"]))

        with col_in2:
            st.markdown("**Stage 1 LSTM Rainfall Outlook**")
            in_d1 = st.slider("LSTM Pred Day+1 (mm)", 0.0, 120.0, float(seed_row["stage1_pred_d1"]))
            in_d2 = st.slider("LSTM Pred Day+2 (mm)", 0.0, 120.0, float(seed_row["stage1_pred_d2"]))
            in_d3 = st.slider("LSTM Pred Day+3 (mm)", 0.0, 120.0, float(seed_row["stage1_pred_d3"]))
            in_72h = in_d1 + in_d2 + in_d3
            st.metric("Derived LSTM 72h Sum", f"{in_72h:.2f} mm")

        with col_in3:
            st.markdown("**CWC River Telemetry (2018–19 Z-Scores)**")
            has_rwl_default = pd.notna(seed_row["cwc_rwl_zscore_max"])
            include_rwl = st.checkbox("Include CWC Water-Level (RWL) Sensor Data", value=has_rwl_default)
            if include_rwl:
                in_rwl_zmax = st.slider("RWL Z-Score Max", -2.0, 8.0, float(seed_row["cwc_rwl_zscore_max"]) if has_rwl_default else 2.5)
                in_rwl_zmean = st.slider("RWL Z-Score Mean", -2.0, 8.0, float(seed_row["cwc_rwl_zscore_mean"]) if pd.notna(seed_row["cwc_rwl_zscore_mean"]) else 2.0)
                in_rwl_r1 = st.slider("RWL 1-Day Rise (sigma)", -3.0, 6.0, float(seed_row["cwc_rwl_rise_1d_max"]) if pd.notna(seed_row["cwc_rwl_rise_1d_max"]) else 1.0)
                in_rwl_r3 = st.slider("RWL 3-Day Rise (sigma)", -3.0, 6.0, float(seed_row["cwc_rwl_rise_3d_max"]) if pd.notna(seed_row["cwc_rwl_rise_3d_max"]) else 1.5)
            else:
                in_rwl_zmax = in_rwl_zmean = in_rwl_r1 = in_rwl_r3 = np.nan
                st.warning("RWL inputs set to NaN (simulating gauge absence).")

            has_q_default = pd.notna(seed_row["cwc_q_zscore_max"])
            include_q = st.checkbox("Include CWC Discharge (Q) Data", value=has_q_default)
            if include_q:
                in_q_zmax = st.slider("Discharge Z-Score Max", -2.0, 8.0, float(seed_row["cwc_q_zscore_max"]) if has_q_default else 1.0)
                in_q_zmean = float(in_q_zmax)
                in_q_r1 = float(seed_row["cwc_q_rise_1d_max"]) if pd.notna(seed_row["cwc_q_rise_1d_max"]) else 0.0
                in_q_r3 = float(seed_row["cwc_q_rise_3d_max"]) if pd.notna(seed_row["cwc_q_rise_3d_max"]) else 0.0
            else:
                in_q_zmax = in_q_zmean = in_q_r1 = in_q_r3 = np.nan

        d_stats = dist_rain_stats[w_dist]
        live_row = pd.DataFrame([{
            "rain_1d": in_r1d,
            "rain_2d_sum": in_r2d,
            "rain_3d_sum": in_r3d,
            "rain_3d_to_30d_ratio": in_r3d / (in_r30d + 1.0),
            "rain_zscore": (in_r1d - d_stats["mean"]) / d_stats["std"],
            "rainfall_api_k92": in_api,
            "rain_roll_7d": in_r7d,
            "rain_roll_14d": in_r14d,
            "rain_roll_30d": in_r30d,
            "elevation": float(topo_row["elevation"]),
            "slope": float(topo_row["slope"]),
            "hand": float(topo_row["hand"]),
            "twi": float(topo_row["twi"]),
            "stage1_pred_72h_rain": in_72h,
            "stage1_pred_d1": in_d1,
            "stage1_pred_d2": in_d2,
            "stage1_pred_d3": in_d3,
            "cwc_rwl_zscore_max": in_rwl_zmax,
            "cwc_rwl_zscore_mean": in_rwl_zmean,
            "cwc_q_zscore_max": in_q_zmax,
            "cwc_q_zscore_mean": in_q_zmean,
            "cwc_rwl_rise_1d_max": in_rwl_r1,
            "cwc_rwl_rise_3d_max": in_rwl_r3,
            "cwc_q_rise_1d_max": in_q_r1,
            "cwc_q_rise_3d_max": in_q_r3,
        }])[FEATURES_C]

        probs_4 = m_full.predict_proba(live_row)[0]
        pred_4 = int(np.argmax(probs_4))
        prob_bin = float(m_bin.predict_proba(live_row)[0, 1])

        st.markdown("---")
        res_l, res_r = st.columns([1, 1.3])
        with res_l:
            st.markdown("#### Live Model C Output")
            st.metric("Binary Warning Head Prob (Risk >= 1)", f"{prob_bin:.4f}", delta="ALERT" if prob_bin >= 0.5 else "Below 0.50")
            st.metric("4-Class Argmax Prediction", RISK_NAMES[pred_4])
            prob_df = pd.DataFrame({
                "Risk Class": [RISK_NAMES[i] for i in range(4)],
                "Probability": [round(float(probs_4[i]), 4) for i in range(4)],
            })
            st.dataframe(prob_df, hide_index=True, use_container_width=True)
        with res_r:
            fig_live = plot_local_shap(explainer, live_row, f"Live TreeExplainer Attribution ({w_dist})")
            st.pyplot(fig_live)
            plt.close(fig_live)

    # =========================================================
    # TAB 3: AUDIT & VERIFIED BENCHMARKS
    # =========================================================
    with tab3:
        st.subheader("Stage 1 LSTM Rainfall Skill (2021 Test Set)")
        st.dataframe(t_lstm, hide_index=True, use_container_width=True)
        st.caption(
            "2021 Per-Horizon NSE: 24h = +0.1189 (positive); 48h = +0.0486 (marginal, 95% CI crosses 0); "
            "72h = +0.0433 (marginal, 95% CI crosses 0)."
        )

        st.subheader("Stage 2 Same-Day (`t+0`) vs. Forward Horizons (`t+1..t+3`)")
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Same-Day (`t+0`) Ablation (`stage2_xgboost_metrics.csv`)**")
            st.dataframe(t_xgb[["model", "num_features", "macro_f1", "risk1_recall", "risk2_recall", "risk3_recall", "binary_disaster_pr_auc", "dedicated_head_recall", "dedicated_head_pr_auc"]], hide_index=True, use_container_width=True)
        with col_b:
            st.markdown("**Model C 4x4 Confusion Matrix (`t+0`, N=3,430)**")
            st.dataframe(t_cm, hide_index=True, use_container_width=True)

        st.markdown("**Forward Horizon Evaluation (`t+1` to `t+3`, not re-tuned)**")
        st.dataframe(t_hz[["horizon", "model", "test_rows", "risk1_recall", "risk2_recall", "risk3_recall", "binary_disaster_recall", "binary_disaster_pr_auc", "dedicated_head_recall", "dedicated_head_pr_auc"]], hide_index=True, use_container_width=True)

        st.subheader("CWC 29-Station Disaster-Window Coverage Audit (`cwc_gap_audit.csv`)")
        st.caption(
            "Note: `cwc_gap_audit.csv` counts days with at least one metric (RWL or Q) over 93 disaster-month days. "
            "Seven stations (`KALAMPUR`, `KIDANGOOR`, `KOTTATHARA`, `KUNIYIL`, `MALAKKARA`, `MUTHANKERA`, `RAMAMANGALAM`) "
            "have 0 RWL rows in the downloaded Basin-031 files (`MUTHANKERA` and `KOTTATHARA` exist in NWDP Cauvery Basin-009)."
        )
        st.dataframe(t_gap, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
