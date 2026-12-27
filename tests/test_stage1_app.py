import glob
import json
import math
import os
import sys
import unittest

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from live_helpers import (
    apply_missing_rain_risk_guard,
    build_live_log_snapshot,
    check_headroom_verified,
    compute_dashboard_metrics,
    compute_live_rain_windows,
    find_missing_mapped_dams,
    parse_float_series,
    parse_gate_status,
    select_latest_dam_record,
    validate_open_meteo_payload,
    validate_previous_runs_payload,
    write_live_prediction_log,
)


class TestV01GateRemarks(unittest.TestCase):
    def test_mixed_open_and_closed_remarks(self):
        rem = "All crest gates in fully opened condition and All Sluice gates are in closed condition."
        self.assertEqual(parse_gate_status(0.0, rem), "open")
        self.assertEqual(parse_gate_status(np.nan, rem), "open")

    def test_open_with_legend_and_closed_negation(self):
        rem = "Control shaft gate (Tunnel) opened 50% on 21.12.2026 at 3.45 pm. Tunnel discharge/ day: 0.48 MCM"
        self.assertEqual(parse_gate_status(0.0, rem), "open")
        self.assertEqual(parse_gate_status(0.0, "Sluice gate not open, all gates closed"), "closed")

    def test_unclear_remarks_return_unknown(self):
        self.assertEqual(parse_gate_status(0.0, "All gates are under maintenance work. Water level is at bed level."), "unknown")
        self.assertEqual(parse_gate_status(0.0, "Not updated"), "unknown")
        self.assertEqual(parse_gate_status(np.nan, ""), "unknown")
        self.assertEqual(parse_gate_status(0.0, ""), "closed")
        self.assertEqual(parse_gate_status(5.2, ""), "open")

    def test_real_kseb_cache_remarks(self):
        files = glob.glob(os.path.join(BASE, "Data", "dams_cache", "kseb", "*.json"))
        if not files:
            self.skipTest("KSEB historical cache not present on clean clone")
        rems = set()
        for f in files:
            with open(f, encoding="utf-8") as fh:
                for r in json.load(fh).get("data", []):
                    if r.get("remarks"):
                        rems.add(str(r.get("remarks", "")).strip())
        rems = sorted(rems)
        self.assertGreaterEqual(len(rems), 80)
        for rem in rems:
            status = parse_gate_status(0.0, rem)
            self.assertIn(status, ("open", "closed", "unknown"))
            if "opened" in rem.lower():
                self.assertEqual(status, "open", f"Expected 'open' for remark: {rem}")


class TestV02RainWindows(unittest.TestCase):
    def test_rain_rule_uses_last_3_complete_days_without_cutting_today(self):
        # Days: [d-3=20, d-2=25, d-1=15, today=50 (obs+fc), +1=10, +2=20, +3=30]
        rains = [20.0, 25.0, 15.0, 50.0, 10.0, 20.0, 30.0]
        rw = compute_live_rain_windows(rains, t_idx=3)
        # Model still receives full-day today and 3-day rolling including today
        self.assertEqual(rw["rain_1d"], 50.0)
        self.assertEqual(rw["rain_3d_sum"], 25.0 + 15.0 + 50.0)
        # Rain-rule second check uses strictly the 3 complete days before today: 20 + 25 + 15 = 60 (< 70mm!)
        self.assertEqual(rw["rain_3d_complete"], 60.0)
        self.assertEqual(rw["forecast_rain_72h"], 60.0)


class TestV07OpenMeteoGuards(unittest.TestCase):
    def test_bad_payload_types_and_missing_today(self):
        ok_err, msg_err = validate_open_meteo_payload({"error": True, "reason": "API limit"}, 14, "2026-12-27")
        self.assertFalse(ok_err)
        self.assertIn("API limit", msg_err)

        ok_len, _ = validate_open_meteo_payload([], 14, "2026-12-27")
        self.assertFalse(ok_len)

        bad_date_payload = [{
            "daily": {
                "time": ["2026-12-25", "2026-12-26"],
                "precipitation_sum": [1.0, 2.0],
                "et0_fao_evapotranspiration": [3.0, 3.0],
            }
        }]
        ok_dt, msg_dt = validate_open_meteo_payload(bad_date_payload, 1, "2026-12-27")
        self.assertFalse(ok_dt)
        self.assertIn("2026-12-27", msg_dt)

        good_payload = [{
            "daily": {
                "time": ["2026-12-26", "2026-12-27"],
                "precipitation_sum": [1.0, None],
                "et0_fao_evapotranspiration": [3.0, 3.2],
            }
        }]
        self.assertTrue(validate_open_meteo_payload(good_payload, 1, "2026-12-27")[0])
        self.assertFalse(validate_previous_runs_payload({"error": True}, 14))

    def test_null_rain_remains_nan_never_zero(self):
        rains = parse_float_series([10.0, None, 20.0, 5.0, 1.0, 2.0, 3.0])
        self.assertTrue(math.isnan(rains[1]))
        rw = compute_live_rain_windows(rains, t_idx=3)
        # d-2 (idx 1) is NaN so 3-day sums & 3-complete days must be NaN, never 0.0
        self.assertTrue(math.isnan(rw["rain_3d_sum"]))
        self.assertTrue(math.isnan(rw["rain_3d_complete"]))
        self.assertEqual(rw["rain_1d"], 5.0)
        self.assertEqual(rw["forecast_rain_72h"], 6.0)


class TestV11DamSortingAndMissing(unittest.TestCase):
    def test_select_latest_by_date_not_array_index(self):
        # Chronological (oldest first) + corrupted date ignored cleanly
        rows = [
            {"date": "19.12.2026", "waterLevel": "710.0"},
            {"date": "09.04.2.23", "waterLevel": "999.0"},
            {"date": "26.12.2026", "waterLevel": "720.6"},
            {"date": "22.12.2026", "waterLevel": "715.0"},
        ]
        latest = select_latest_dam_record(rows)
        self.assertEqual(latest["date"], "26.12.2026")
        self.assertEqual(latest["waterLevel"], "720.6")
        self.assertEqual(select_latest_dam_record([{"date": "bad"}]), {})

    def test_find_missing_mapped_dams_against_live_cache(self):
        live_path = os.path.join(BASE, "Data", "dams_cache", "live.json")
        with open(live_path, encoding="utf-8") as fh:
            lj = json.load(fh)
        feed_names = {d["name"] for d in lj.get("dams", [])}
        dam_map = {
            "Idukki": ["Idukki"], "Chenkulam": ["Idukki"], "Anathode": ["Pathanamthitta"]
        }
        missing = find_missing_mapped_dams(feed_names, dam_map)
        self.assertEqual(missing, ["Chenkulam"])


class TestV12DashboardKPIs(unittest.TestCase):
    def test_dynamic_kpis_match_data_files(self):
        import pandas as pd
        df_all = pd.read_parquet(os.path.join(BASE, "Data", "phase2_1_scored_2018_2025.parquet"))
        t_s25 = pd.read_csv(os.path.join(BASE, "outputs", "tables", "phase2_1_sealed_2025.csv"))
        t_on25 = pd.read_csv(os.path.join(BASE, "outputs", "tables", "phase2_1_onset_2025.csv"))
        t_rain = pd.read_csv(os.path.join(BASE, "outputs", "tables", "phase2_2_rain_seasonal_eval_2025.csv"))
        kpi = compute_dashboard_metrics(df_all, t_s25, t_on25, t_rain)
        self.assertAlmostEqual(float(kpi["r24_p"]["pr_auc"]), 0.612, places=3)
        self.assertAlmostEqual(float(kpi["r72_m"]["pr_auc"]), 0.3872, places=4)
        self.assertAlmostEqual(kpi["norm_rate"], 2.9557, places=2)
        self.assertAlmostEqual(kpi["crit_rate"], 71.6418, places=2)


class TestV15AuditLogging(unittest.TestCase):
    def test_log_snapshot_records_data_age_and_calibration(self):
        from datetime import datetime, timedelta, timezone
        import pandas as pd
        df_live = pd.DataFrame([{
            "date": "2026-12-27", "district": "Wayanad",
            "prob_y_surge_24h": 0.02, "prob_y_surge_72h": 0.04,
            "rain_3d_sum": 5.0, "rain_3d_complete": 4.0,
            "forecast_rain_72h": 10.0, "cal_forecast_rain_72h": 12.5,
            "rain_bias_mult": 1.25, "rain_null_days": 0, "dam_storage_pct_max": 69.0,
        }])
        dam_meta = {
            "available": True, "last_update": "26.12.2026",
            "age_hours": 27.5, "is_stale": True, "missing_dams": ["Chenkulam"],
        }
        now_ist = datetime(2026, 12, 27, 11, 30, tzinfo=timezone(timedelta(hours=5, minutes=30)))
        snap = build_live_log_snapshot(
            df_live, dam_meta, now_ist,
            {"coef": 1.18, "intercept": -0.42}, {"coef": 1.26, "intercept": -0.44},
        )
        self.assertEqual(snap.loc[0, "dam_age_hours"], 27.5)
        self.assertTrue(bool(snap.loc[0, "dam_is_stale"]))
        self.assertEqual(snap.loc[0, "cal_forecast_rain_72h"], 12.5)
        self.assertEqual(snap.loc[0, "rain_bias_mult"], 1.25)
        self.assertEqual(snap.loc[0, "platt_72h_coef"], 1.26)
        self.assertEqual(snap.loc[0, "missing_feed_dams"], "Chenkulam")

    def test_old_9col_log_rotated_without_row_loss(self):
        import shutil
        import tempfile
        from datetime import datetime, timedelta, timezone
        import pandas as pd

        tmp_dir = tempfile.mkdtemp(prefix="test_log_rot_")
        try:
            log_path = os.path.join(tmp_dir, "live_predictions_log.csv")
            legacy_cols = [
                "date", "district", "prob_y_surge_24h", "prob_y_surge_72h",
                "rain_3d_sum", "forecast_rain_72h", "dam_storage_pct_max",
                "logged_at_ist", "mode",
            ]
            old_rows = pd.DataFrame([
                ["2026-12-24", "Alappuzha", 0.001, 0.002, 0.0, 8.3, 67.24, "2026-12-24 20:22", "river_missing"],
                ["2026-12-26", "Idukki", 0.003, 0.004, 9.1, 5.6, 85.16, "2026-12-26 13:23", "river_missing"],
            ], columns=legacy_cols)
            old_rows.to_csv(log_path, index=False)

            df_live = pd.DataFrame([{
                "date": "2026-12-27", "district": "Wayanad",
                "prob_y_surge_24h": 0.02, "prob_y_surge_72h": 0.04,
                "rain_3d_sum": 5.0, "rain_3d_complete": 4.0,
                "forecast_rain_72h": 10.0, "cal_forecast_rain_72h": 12.5,
                "rain_bias_mult": 1.25, "rain_null_days": 0, "dam_storage_pct_max": 69.0,
            }])
            dam_meta = {
                "available": True, "last_update": "27.12.2026",
                "age_hours": 6.0, "is_stale": False, "missing_dams": ["Chenkulam"],
            }
            now_ist = datetime(2026, 12, 27, 14, 25, tzinfo=timezone(timedelta(hours=5, minutes=30)))
            snap = build_live_log_snapshot(
                df_live, dam_meta, now_ist,
                {"coef": 1.18, "intercept": -0.42}, {"coef": 1.26, "intercept": -0.44},
            )

            backup_path = write_live_prediction_log(log_path, snap)
            self.assertIsNotNone(backup_path)
            self.assertTrue(os.path.exists(backup_path))

            # Old rows & 9-col schema preserved intact in backup file
            df_old = pd.read_csv(backup_path)
            self.assertEqual(list(df_old.columns), legacy_cols)
            self.assertEqual(len(df_old), 2)
            self.assertEqual(df_old["date"].tolist(), ["2026-12-24", "2026-12-26"])

            # New log file starts fresh with 23-col schema
            df_new = pd.read_csv(log_path)
            self.assertEqual(list(df_new.columns), list(snap.columns))
            self.assertEqual(len(df_new), 1)
            self.assertEqual(df_new.loc[0, "district"], "Wayanad")

            # Subsequent matching write appends/deduplicates cleanly without rotating
            backup2 = write_live_prediction_log(log_path, snap)
            self.assertIsNone(backup2)
            self.assertEqual(len(pd.read_csv(log_path)), 1)
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


class TestV08HeadroomVerification(unittest.TestCase):
    def test_banasura_sagar_flagged_unverified_and_idukki_verified(self):
        live_path = os.path.join(BASE, "Data", "dams_cache", "live.json")
        with open(live_path, encoding="utf-8") as fh:
            lj = json.load(fh)
        by_name = {d["name"]: d for d in lj.get("dams", [])}
        bs = by_name["Banasura Sagar"]
        ok_bs, note_bs = check_headroom_verified(
            float(bs["FRL"]), float(bs["blueLevel"]), float(bs["orangeLevel"]),
            float(bs["redLevel"]), float(bs["ruleLevel"]),
        )
        self.assertFalse(ok_bs)
        self.assertIn("unverified", note_bs.lower())
        self.assertIn("775.600", note_bs)

        idk = by_name["Idukki"]
        ok_idk, note_idk = check_headroom_verified(
            float(idk["FRL"]), float(idk["blueLevel"]), float(idk["orangeLevel"]),
            float(idk["redLevel"]), float(idk["ruleLevel"]),
        )
        self.assertTrue(ok_idk)
        self.assertIsNone(note_idk)

    def test_missing_rain_guard_clears_scores(self):
        import pandas as pd
        df = pd.DataFrame([
            {
                "district": "Idukki",
                "rain_1d": 10.0, "rain_2d_sum": 15.0, "rain_3d_sum": 20.0,
                "rain_7d_sum": 40.0, "rain_14d_sum": 80.0, "rain_30d_sum": 150.0,
                "rain_burst_ratio": 0.13, "rain_zscore": 0.2, "water_balance_1d": 6.5,
                "prob_y_surge_24h": 0.12, "prob_y_surge_72h": 0.24,
            },
            {
                "district": "Wayanad",
                "rain_1d": float("nan"), "rain_2d_sum": float("nan"), "rain_3d_sum": float("nan"),
                "rain_7d_sum": 40.0, "rain_14d_sum": 80.0, "rain_30d_sum": 150.0,
                "rain_burst_ratio": float("nan"), "rain_zscore": float("nan"), "water_balance_1d": float("nan"),
                "prob_y_surge_24h": 0.05, "prob_y_surge_72h": 0.08,
            },
        ])
        out = apply_missing_rain_risk_guard(df)
        self.assertAlmostEqual(out.loc[0, "prob_y_surge_72h"], 0.24)
        self.assertTrue(bool(out.loc[0, "risk_available"]))
        self.assertTrue(math.isnan(out.loc[1, "prob_y_surge_24h"]))
        self.assertTrue(math.isnan(out.loc[1, "prob_y_surge_72h"]))
        self.assertFalse(bool(out.loc[1, "risk_available"]))


if __name__ == "__main__":
    unittest.main()
