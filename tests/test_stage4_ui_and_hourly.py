import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from live_helpers import (
    apply_missing_rain_risk_guard,
    build_district_leaflet_html,
    build_live_log_snapshot,
    build_ticker_html,
    build_ticker_items,
    clean_live_ffs_hhs,
    compute_hourly_gauge_features,
    format_shap_plain_reasons,
)


class TestStage4HourlyAndUIHelpers(unittest.TestCase):
    def test_clean_live_ffs_hhs_drops_sentinel_and_applies_datum_fix(self):
        norm = {"median_18_21": 75.925, "mu_18_21": 75.954, "sd_18_21": 0.329}
        rows = [
            {"id": {"datatypeCode": "HHS", "dataTime": "2027-01-01T08:00:00"}, "dataValue": -9990.0},
            {"id": {"datatypeCode": "RF", "dataTime": "2027-01-01T08:00:00"}, "dataValue": 5.0},
            # Pre-2026 documented MANIKAL <30m datum offset (+75.0m -> 76.2m)
            {"id": {"datatypeCode": "HHS", "dataTime": "2027-01-01T08:15:00"}, "dataValue": 1.2},
            {"id": {"datatypeCode": "HHS", "dataTime": "2027-01-01T13:00:00"}, "dataValue": 77.1},
            # Out-of-bounds spike (> 75.925 + 18) ignored
            {"id": {"datatypeCode": "HHS", "dataTime": "2027-01-01T14:00:00"}, "dataValue": 150.0},
        ]
        s = clean_live_ffs_hhs("MANIKAL", rows, norm)
        self.assertEqual(len(s), 2)
        self.assertAlmostEqual(float(s.loc[pd.Timestamp("2027-01-01 08:00")]), 76.2, places=3)
        self.assertAlmostEqual(float(s.loc[pd.Timestamp("2027-01-01 13:00")]), 77.1, places=3)

    def test_compute_hourly_gauge_features_is_causal_and_computes_upstream(self):
        now_hr = pd.Timestamp("2026-08-05 14:00")
        hrs = pd.date_range(now_hr - pd.Timedelta(days=30), now_hr + pd.Timedelta(hours=12), freq="1h")
        rain_df = pd.DataFrame({"dt": hrs, "precip_mm": 1.0})
        hhs = pd.Series(
            [1.5, 2.0, 2.6, 9.9],
            index=[
                pd.Timestamp("2026-08-05 02:00"),
                pd.Timestamp("2026-08-05 08:00"),
                pd.Timestamp("2026-08-05 13:00"),
                pd.Timestamp("2026-08-05 20:00"),  # Future hour MUST NOT leak!
            ],
        )
        up_hhs = pd.Series([792.2], index=[pd.Timestamp("2026-08-05 12:00")])
        gcfg = {"station_code": "012-SWRDKOCHI", "basin": "Periyar", "district": "Ernakulam"}
        norm = {"mu_18_21": 1.4, "sd_18_21": 1.29, "median_18_21": 0.99}
        up_norm = {"mu_18_21": 791.8, "sd_18_21": 0.57, "median_18_21": 791.75}
        feat = compute_hourly_gauge_features("NEELEESWARAM", gcfg, norm, hhs, rain_df, now_hr, up_hhs, up_norm)
        self.assertTrue(feat["is_gauge_fresh"])
        self.assertAlmostEqual(feat["rwl_latest"], 2.6, places=3)
        self.assertAlmostEqual(feat["obs_age_h"], 1.0, places=3)
        self.assertAlmostEqual(feat["rain_6h"], 6.0, places=3)
        self.assertAlmostEqual(feat["up_rwl_z"], (792.2 - 791.8) / 0.57, places=3)

    def test_ticker_and_shap_plain_reasons_and_leaflet(self):
        reasons = format_shap_plain_reasons(
            np.array([0.05, -0.45, 0.85]),
            ["rain_1d", "dam_headroom_min_m", "river_rwl_z_max"],
            {"rain_1d": "Today rain", "dam_headroom_min_m": "Dam headroom", "river_rwl_z_max": "River peak level"},
            top_k=2,
        )
        self.assertEqual(len(reasons), 2)
        self.assertEqual(reasons[0]["direction"], "up")
        self.assertIn("Raises risk", reasons[0]["text"])
        self.assertEqual(reasons[1]["direction"], "down")

        items = build_ticker_items(
            "Live (2027-01-01)", True, "Pathanamthitta <script>", "ALERT", "42%",
            0, 9, ["MALAKKARA (offline)"],
            {"available": True, "last_update": "01.01.2027", "is_stale": True, "missing_dams": ["Chenkulam"]},
            1, {"status": "unavailable"},
        )
        html_str = build_ticker_html(items)
        self.assertIn("<!DOCTYPE html>", html_str)
        self.assertIn("@keyframes tk-scroll", html_str)
        self.assertNotIn("<script>", html_str)
        self.assertIn("&lt;script&gt;", html_str)
        self.assertIn("Offline/Unavailable", html_str)

        dist_feat = {
            "type": "Feature",
            "properties": {"ADM2_NAME": "Pathanamthitta"},
            "geometry": {"type": "Polygon", "coordinates": [[[76.6, 9.2], [76.9, 9.2], [76.9, 9.4], [76.6, 9.4], [76.6, 9.2]]]},
        }
        l_html = build_district_leaflet_html(
            "Pathanamthitta", dist_feat, [], [], [],
            [{"name": "MALAKKARA", "lat": 9.33, "lon": 76.66, "color": "#15803D", "primary": True, "short": "1.2m", "summary": "OK"}],
            [], "#15803D", "NORMAL", {"median_24h_rain_surge_mm": 32.9, "median_48h_rain_surge_mm": 60.9},
            all_dist_fc={"type": "FeatureCollection", "features": [dist_feat]},
            gdacs_storms=[{
                "name": "TEST_CYCLONE", "alertlevel": "Orange", "severity": "110 km/h",
                "lat": 9.8, "lon": 72.5, "datemodified": "2027-01-01 10:00",
                "report_url": "https://www.gdacs.org/",
                "track_points": [
                    {"seg_id": "s1", "order": 0, "lat": 8.8, "lon": 73.8, "kind": "Observed Track"},
                    {"seg_id": "s1", "order": 1, "lat": 9.8, "lon": 72.5, "kind": "Observed Track"},
                    {"seg_id": "s2", "order": 0, "lat": 9.8, "lon": 72.5, "kind": "Forecast Track"},
                    {"seg_id": "s2", "order": 1, "lat": 10.6, "lon": 71.2, "kind": "Forecast Track"},
                ],
            }],
            radar_frames=[
                {"url": "https://tilecache.rainviewer.com/v2/radar/f1/256/{z}/{x}/{y}/2/1_1.png", "label": "16:40 IST"},
                {"url": "https://tilecache.rainviewer.com/v2/radar/f2/256/{z}/{x}/{y}/2/1_1.png", "label": "16:50 IST"},
            ],
            include_gibs=True,
            wind_note="Cloud 45% · 0.0 mm/h · Wind 12.4 km/h · MSLP 1009 hPa (display only)",
        )
        self.assertNotIn("cartocdn", l_html)
        self.assertIn("arcgisonline.com", l_html)
        self.assertNotIn("maxBounds: regionBounds", l_html)
        self.assertIn("minZoom: 3", l_html)
        self.assertIn("Kerala + Seas", l_html)
        self.assertIn("Cyclone View", l_html)
        self.assertIn("TEST_CYCLONE", l_html)
        self.assertIn("Live Rain Radar Loop (RainViewer)", l_html)
        self.assertIn("Cloud Satellite (NASA VIIRS)", l_html)
        self.assertNotIn("NASA GPM Rain Rate (IMERG)", l_html)
        self.assertIn("Cyclones & Tracks (GDACS)", l_html)
        self.assertIn("16:50 IST", l_html)
        self.assertIn("Wind 12.4 km/h", l_html)
        self.assertIn("L.map", l_html)
        self.assertIn("MALAKKARA", l_html)

    def test_stage4_missing_rain_guard_and_log_snapshot(self):
        df = pd.DataFrame([
            {"date": "2027-01-01", "district": "Idukki", "rain_1d": 5.0, "rain_2d_sum": 10.0, "rain_3d_sum": 15.0, "rain_7d_sum": 20.0, "rain_14d_sum": 30.0, "rain_30d_sum": 60.0, "prob_24h": 0.4, "prob_48h": 0.5, "rain_3d_complete": 12.0, "forecast_rain_48h": 20.0, "cal_forecast_rain_48h": 22.0, "rain_bias_mult": 1.1, "rain_null_days": 0, "dam_storage_pct_max": 70.0, "active_mode": "no_river"},
            {"date": "2027-01-01", "district": "Wayanad", "rain_1d": 5.0, "rain_2d_sum": np.nan, "rain_3d_sum": np.nan, "rain_7d_sum": 20.0, "rain_14d_sum": 30.0, "rain_30d_sum": 60.0, "prob_24h": 0.4, "prob_48h": 0.5, "rain_3d_complete": np.nan, "forecast_rain_48h": 20.0, "cal_forecast_rain_48h": 22.0, "rain_bias_mult": 1.1, "rain_null_days": 1, "dam_storage_pct_max": 70.0, "active_mode": "no_river"},
        ])
        out = apply_missing_rain_risk_guard(df)
        self.assertTrue(bool(out.loc[0, "risk_available"]))
        self.assertFalse(bool(out.loc[1, "risk_available"]))
        self.assertTrue(np.isnan(out.loc[1, "prob_48h"]))

        snap = build_live_log_snapshot(
            out,
            {"available": True, "last_update": "01.01.2027", "age_hours": 5.0, "is_stale": False, "missing_dams": [], "ffs_live_count": 7},
            datetime(2027, 1, 1, 12, 0, tzinfo=timezone(timedelta(hours=5, minutes=30))),
            {"platt_coef": 1.2, "platt_intercept": -1.3},
            platt_48h={"platt_coef": 1.1, "platt_intercept": -1.25},
        )
        self.assertIn("prob_48h", snap.columns)
        self.assertEqual(int(snap.loc[0, "ffs_live_gauges"]), 7)
        self.assertFalse(bool(snap.loc[1, "risk_available"]))


class TestAppStage4AppTest(unittest.TestCase):
    def test_apptest_mocked_live_and_replay_render_without_exception(self):
        from io import BytesIO
        from streamlit.testing.v1 import AppTest

        with open(os.path.join(BASE, "Data", "kerala_district_centroids.json"), encoding="utf-8") as fh:
            cents = json.load(fh)
        dists = sorted(cents.keys())
        now_ist = datetime.now(timezone(timedelta(hours=5, minutes=30)))
        dates = [(now_ist - timedelta(days=30 - i)).strftime("%Y-%m-%d") for i in range(34)]
        om_res = [
            {
                "daily": {
                    "time": dates,
                    "precipitation_sum": [12.0 if i < 31 else 18.0 for i in range(34)],
                    "et0_fao_evapotranspiration": [3.5] * 34,
                },
                "current": {
                    "wind_speed_10m": 12.4,
                    "wind_gusts_10m": 21.0,
                    "wind_direction_10m": 110,
                    "pressure_msl": 1009.0,
                },
            }
            for _ in dists
        ]
        om_res[-1]["daily"]["precipitation_sum"][30] = None

        hr_times = [(now_ist.replace(minute=0, second=0, microsecond=0) - timedelta(hours=31 * 24 - i)).strftime("%Y-%m-%dT%H:00") for i in range(34 * 24)]
        pp_om_res = [{"hourly": {"time": hr_times, "precipitation": [1.5] * len(hr_times)}} for _ in range(9)]

        with open(os.path.join(BASE, "Data", "dams_cache", "live.json"), encoding="utf-8") as fh:
            dam_live = json.load(fh)

        class _MockURLResp:
            def __init__(self, payload):
                self._buf = json.dumps(payload).encode("utf-8")
            def read(self):
                return self._buf
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False

        def mock_urlopen(req, timeout=15):
            u = req.full_url if hasattr(req, "full_url") else str(req)
            if "previous-runs-api" in u:
                return _MockURLResp([{"hourly": {"time": [f"{dates[-2]}T12:00"], "precipitation": [5.0], "precipitation_previous_day1": [4.0]}} for _ in dists])
            if "hourly=precipitation" in u:
                return _MockURLResp(pp_om_res)
            if "api.open-meteo.com" in u:
                return _MockURLResp(om_res)
            if "Kerala-Dam-Water-Levels" in u:
                return _MockURLResp(dam_live)
            raise RuntimeError(f"Unexpected URL {u}")

        class _MockReqResp:
            def __init__(self, code, payload):
                self.status_code = code
                self._payload = payload
                self.text = json.dumps(payload) if payload is not None else ""
            def json(self):
                return self._payload

        def mock_requests_get(url, params=None, headers=None, timeout=12):
            if "api.open-meteo.com" in url and "cloud_cover" in url:
                hrs = [now_ist.strftime("%Y-%m-%dT%H:00")]
                return _MockReqResp(200, {"hourly": {"time": hrs, "cloud_cover": [65.0], "cloud_cover_low": [40.0], "cloud_cover_mid": [20.0], "cloud_cover_high": [10.0], "precipitation": [1.8], "cape": [320.0]}})
            if "rainviewer.com" in url:
                return _MockReqResp(200, {"host": "https://tilecache.rainviewer.com", "radar": {"past": [{"time": 1798801200, "path": "/v2/radar/mock1"}, {"time": 1798801800, "path": "/v2/radar/mock2"}]}})
            if "gdacs.org" in url:
                return _MockReqResp(204, None)
            if "ffs.india-water.gov.in" in url:
                spec = json.loads((params or {}).get("specification", "{}"))
                st_code = spec.get("where", {}).get("expression", {}).get("value", "")
                if st_code == "012-SWRDKOCHI":
                    return _MockReqResp(200, [{"id": {"datatypeCode": "HHS", "dataTime": now_ist.strftime("%Y-%m-%dT%H:00:00")}, "dataValue": 2.4}])
                if st_code == "018-SWRDKOCHI":
                    return _MockReqResp(503, {"error": "down"})
                return _MockReqResp(200, [])
            return _MockReqResp(404, {})

        tmp_log = tempfile.mkdtemp(prefix="test_app_log_")
        with patch.dict(os.environ, {"FLOOD_LOG_DIR": tmp_log}):
            with patch("urllib.request.urlopen", side_effect=mock_urlopen), \
                 patch("requests.get", side_effect=mock_requests_get):
                at = AppTest.from_file(os.path.join(BASE, "app_thesis_demo.py"), default_timeout=45)
                at.run()
                self.assertFalse(at.exception, f"AppTest raised exception in Mock Live mode: {at.exception}")
                # Switch Focus District to Wayanad (missing rain) -> should show Risk unavailable without error
                dist_sb = [s for s in at.selectbox if "Focus District" in str(s.label)]
                self.assertTrue(dist_sb)
                dist_sb[0].set_value("Wayanad").run()
                self.assertFalse(at.exception, f"AppTest raised exception on Wayanad missing-rain view: {at.exception}")
                md_txt = "\n".join(str(m.value) for m in at.markdown)
                self.assertIn("Risk unavailable", md_txt)
                # Switch to Replay mode
                if at.segmented_control:
                    at.segmented_control[0].set_value("Replay 2018-2026 Events").run()
                    self.assertFalse(at.exception, f"AppTest raised exception in Replay mode: {at.exception}")
                elif at.radio:
                    at.radio[0].set_value("Replay 2018-2026 Events").run()
                    self.assertFalse(at.exception, f"AppTest raised exception in Replay mode: {at.exception}")


if __name__ == "__main__":
    unittest.main()
