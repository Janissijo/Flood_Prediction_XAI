import csv
import gzip
import io
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import collect_daily_2027 as col  # noqa: E402


class _FakeResp:
    def __init__(self, status_code=200, json_obj=None, text_body=None, headers=None, raise_midstream=False, truncate_bytes=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._raise_midstream = raise_midstream
        if json_obj is not None:
            raw = json.dumps(json_obj).encode("utf-8")
            self._json = json_obj
            self.content = raw
        else:
            raw = (text_body or "").encode("utf-8")
            self._json = None
            self.content = raw
        self.text = self.content.decode("utf-8", errors="replace")
        self._stream_bytes = self.content[:truncate_bytes] if truncate_bytes is not None else self.content

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def iter_content(self, chunk_size=1024):
        mid = max(1, len(self._stream_bytes) // 2)
        if self._raise_midstream:
            yield self._stream_bytes[:mid]
            raise requests.exceptions.ChunkedEncodingError("Simulated halfway TCP drop")
        for i in range(0, len(self._stream_bytes), chunk_size):
            yield self._stream_bytes[i : i + chunk_size]

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        if self._json is None:
            raise ValueError("No JSON")
        return self._json


def _make_centroids(n=2):
    return {f"District{i}": {"lat": 10.0 + i * 0.1, "lon": 76.0 + i * 0.1} for i in range(n)}


def _forecast_payload(today_iso, n=2, day2_val=5.2, include_null=True, gen_ms=0.5):
    yesterday = (datetime.strptime(today_iso, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
    out = []
    for i in range(n):
        out.append({
            "latitude": 10.0 + i * 0.1,
            "longitude": 76.0 + i * 0.1,
            "generationtime_ms": gen_ms,
            "daily": {
                "time": [yesterday, today_iso],
                "precipitation_sum": [12.4, None if (include_null and i == 0) else day2_val],
                "et0_fao_evapotranspiration": [3.1, 2.9],
            },
            "hourly": {
                "time": [f"{yesterday}T00:00", f"{today_iso}T00:00"],
                "precipitation": [1.0, None],
            },
        })
    return out


def _archive_payload(obs_date, n=2, gen_ms=0.4):
    return [
        {
            "generationtime_ms": gen_ms,
            "daily": {
                "time": [obs_date],
                "precipitation_sum": [4.5 if i == 0 else None],
                "et0_fao_evapotranspiration": [3.0],
            },
        }
        for i in range(n)
    ]


def _kseb_payload(dmy_date):
    return {
        "lastUpdate": dmy_date,
        "dams": [
            {
                "name": "Idukki",
                "data": [{"date": dmy_date, "waterLevel": "725.50", "spillwayRelease": ""}],
            },
            {
                "name": "Banasura Sagar",
                "data": [{"date": dmy_date, "waterLevel": "", "spillwayRelease": "0"}],
            },
        ],
    }


def _read_gzip_csv(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


class TestDailyCollector2027(unittest.TestCase):
    def test_snapshot_saves_verbatim_preserves_nulls_and_dedups_reruns(self):
        # 2027-07-18 is a Sunday (weekly_full_csv on first run)
        fixed_utc = datetime(2027, 7, 18, 0, 30, 0, tzinfo=timezone.utc)
        now_ist = fixed_utc.astimezone(col.IST)
        today_iso = now_ist.strftime("%Y-%m-%d")
        dmy_today = now_ist.strftime("%d.%m.%Y")
        dmy_dt = now_ist.strftime("%d-%m-%Y")
        arch_dt = (now_ist - timedelta(days=2)).strftime("%Y-%m-%d")

        csv_v1 = (
            "Station,State,District,Data Acquisition Time,River Water Level Manual Hourly (meter)\n"
            f"Kidangoor,Kerala,Kottayam,{dmy_dt} 08:00:00,2.45\n"
            f"Madamon,Kerala,Pathanamthitta,{dmy_dt} 08:00:00,\n"
            f"OtherStateStn,Karnataka,Kodagu,{dmy_dt} 08:00:00,10.0\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cent_path = tmp_path / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")
            data_dir = tmp_path / "data_repo"

            fc_raw = _forecast_payload(today_iso, n=2, include_null=True)
            ar_raw = _archive_payload(arch_dt, n=2)
            dm_raw = _kseb_payload(dmy_today)

            def fake_get(url, params=None, headers=None, timeout=None, **kwargs):
                if url.startswith(col.OPEN_METEO_FORECAST_URL):
                    return _FakeResp(200, json_obj=fc_raw)
                if url.startswith(col.OPEN_METEO_ARCHIVE_URL):
                    return _FakeResp(200, json_obj=ar_raw)
                if "live.json" in url:
                    return _FakeResp(200, json_obj=dm_raw)
                return _FakeResp(200, text_body=csv_v1, headers={"Content-Length": str(len(csv_v1.encode("utf-8")))})

            with patch.object(col.requests.Session, "get", side_effect=fake_get), \
                 patch.object(col.requests.Session, "head", return_value=_FakeResp(200, headers={"ETag": '"e1"', "Content-Length": str(len(csv_v1))})), \
                 patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[0]]):
                res1, rc1 = col.run_collection(data_dir, centroids_path=cent_path, include_archive=True, now_utc=fixed_utc, full_nwdp=True)
                self.assertEqual(rc1, 0)

                # Verbatim nulls in Forecast + empty CSV cell kept "" (never 0)
                fc_files = list((data_dir / "snapshots" / "open_meteo_forecast").rglob("*.json.gz"))
                ar_files = list((data_dir / "snapshots" / "open_meteo_archive").rglob("*.json.gz"))
                self.assertEqual(len(fc_files), 1)
                self.assertEqual(len(ar_files), 1)
                with gzip.open(fc_files[0], "rt", encoding="utf-8") as fh:
                    self.assertIsNone(json.load(fh)["raw_response"][0]["daily"]["precipitation_sum"][1])

                nv_files = list((data_dir / "snapshots" / "nwdp_river").rglob("*.csv.gz"))
                self.assertEqual(len(nv_files), 1)
                rows_nv = _read_gzip_csv(nv_files[0])
                self.assertEqual(len(rows_nv), 2)
                madamon = [r for r in rows_nv if r["Station"] == "Madamon"][0]
                self.assertEqual(madamon["River Water Level Manual Hourly (meter)"], "")
                self.assertEqual(madamon["_collector_change_type"], "new")

                # Rerun with identical weather (only generationtime_ms differs) & same ETag -> ZERO duplicates
                fc_raw_t2 = _forecast_payload(today_iso, n=2, include_null=True, gen_ms=9.99)
                ar_raw_t2 = _archive_payload(arch_dt, n=2, gen_ms=8.88)

                def fake_get_rerun(url, **kw):
                    if url.startswith(col.OPEN_METEO_FORECAST_URL):
                        return _FakeResp(200, json_obj=fc_raw_t2)
                    if url.startswith(col.OPEN_METEO_ARCHIVE_URL):
                        return _FakeResp(200, json_obj=ar_raw_t2)
                    return fake_get(url, **kw)

                with patch.object(col.requests.Session, "get", side_effect=fake_get_rerun), \
                     patch.object(col.requests.Session, "head", return_value=_FakeResp(200, headers={"ETag": '"e1"', "Content-Length": str(len(csv_v1))})):
                    res2, rc2 = col.run_collection(
                        data_dir, centroids_path=cent_path, include_archive=True,
                        now_utc=fixed_utc + timedelta(minutes=15), full_nwdp=True,
                    )
                self.assertEqual(rc2, 0)
                self.assertTrue(all(r["new_records"] == 0 for r in res2))
                self.assertEqual(len(list((data_dir / "snapshots" / "open_meteo_forecast").rglob("*.json.gz"))), 1)
                self.assertEqual(len(list((data_dir / "snapshots" / "nwdp_river").rglob("*.csv.gz"))), 1)

    def test_changed_forecast_same_day_saves_second_immutable_snapshot(self):
        t_morning = datetime(2027, 7, 15, 0, 30, 0, tzinfo=timezone.utc)
        t_afternoon = datetime(2027, 7, 15, 12, 30, 0, tzinfo=timezone.utc)
        today_iso = t_morning.astimezone(col.IST).strftime("%Y-%m-%d")
        dmy_today = t_morning.astimezone(col.IST).strftime("%d.%m.%Y")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cent_path = tmp_path / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")
            data_dir = tmp_path / "data_repo"

            fc_1 = _forecast_payload(today_iso, n=2, day2_val=5.2, include_null=False)
            fc_2 = _forecast_payload(today_iso, n=2, day2_val=42.0, include_null=False)

            def get_m(url, **kw):
                if url.startswith(col.OPEN_METEO_FORECAST_URL):
                    return _FakeResp(200, json_obj=fc_1)
                return _FakeResp(200, json_obj=_kseb_payload(dmy_today))

            def get_a(url, **kw):
                if url.startswith(col.OPEN_METEO_FORECAST_URL):
                    return _FakeResp(200, json_obj=fc_2)
                return _FakeResp(200, json_obj=_kseb_payload(dmy_today))

            with patch.object(col.requests.Session, "get", side_effect=get_m):
                r1, rc1 = col.run_collection(data_dir, centroids_path=cent_path, include_archive=False, skip_nwdp=True, now_utc=t_morning)
            with patch.object(col.requests.Session, "get", side_effect=get_a):
                r2, rc2 = col.run_collection(data_dir, centroids_path=cent_path, include_archive=False, skip_nwdp=True, now_utc=t_afternoon)

            self.assertEqual((rc1, rc2), (0, 0))
            fc_files = sorted((data_dir / "snapshots" / "open_meteo_forecast" / today_iso).glob("*.json.gz"))
            self.assertEqual(len(fc_files), 2)
            with gzip.open(fc_files[0], "rt", encoding="utf-8") as fh1, gzip.open(fc_files[1], "rt", encoding="utf-8") as fh2:
                self.assertEqual(json.load(fh1)["raw_response"][0]["daily"]["precipitation_sum"][1], 5.2)
                self.assertEqual(json.load(fh2)["raw_response"][0]["daily"]["precipitation_sum"][1], 42.0)

    def test_weekly_full_nwdp_catches_30d_late_row_and_revised_old_row(self):
        # Day 1 = Sun Jul 18 (full sync). Day 2 = Mon Jul 19 (daily 14d). Day 8 = Sun Jul 25 (weekly full sync).
        t_sun1 = datetime(2027, 7, 18, 0, 30, 0, tzinfo=timezone.utc)
        t_mon = datetime(2027, 7, 19, 0, 30, 0, tzinfo=timezone.utc)
        t_sun2 = datetime(2027, 7, 25, 0, 30, 0, tzinfo=timezone.utc)

        header = "Station,State,District,Data Acquisition Time,River Water Level Manual Hourly (meter)\n"
        # Baseline CSV has June 01 (older than 14 days) and July 18
        csv_sun1 = (
            header
            + "Kidangoor,Kerala,Kottayam,01-06-2027 08:00:00,1.50\n"
            + "Kidangoor,Kerala,Kottayam,18-07-2027 08:00:00,3.10\n"
        )
        # Later CSV revises 01-06-2027 (1.50 -> 2.85) AND inserts a 30-day-late 25-06-2027 row
        csv_sun2 = (
            header
            + "Kidangoor,Kerala,Kottayam,01-06-2027 08:00:00,2.85\n"
            + "Kidangoor,Kerala,Kottayam,25-06-2027 08:00:00,4.10\n"
            + "Kidangoor,Kerala,Kottayam,18-07-2027 08:00:00,3.10\n"
            + "Kidangoor,Kerala,Kottayam,19-07-2027 08:00:00,3.40\n"
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cent_path = tmp_path / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")
            data_dir = tmp_path / "data_repo"

            def run_at(t_utc, csv_body, etag_str, use_full=False):
                ist = t_utc.astimezone(col.IST)
                t_iso = ist.strftime("%Y-%m-%d")
                dmy = ist.strftime("%d.%m.%Y")

                def fake_get(url, params=None, **kw):
                    if url.startswith(col.OPEN_METEO_FORECAST_URL):
                        return _FakeResp(200, json_obj=_forecast_payload(t_iso, n=2, include_null=False))
                    if "live.json" in url:
                        return _FakeResp(200, json_obj=_kseb_payload(dmy))
                    if "datastore_search" in url:
                        # Daily 14d datastore only matches rows within 14d window
                        q_obj = json.loads(params["q"])["Data Acquisition Time"]
                        recs = []
                        for ln in csv_body.strip().splitlines()[1:]:
                            cols = ln.split(",")
                            if q_obj in cols[3]:
                                recs.append({"Station": cols[0], "State": cols[1], "District": cols[2], "Data Acquisition Time": cols[3], "River Water Level Manual Hourly (meter)": cols[4]})
                        return _FakeResp(200, json_obj={"result": {"total": len(recs), "records": recs}})
                    return _FakeResp(200, text_body=csv_body, headers={"Content-Length": str(len(csv_body.encode("utf-8")))})

                with patch.object(col.requests.Session, "get", side_effect=fake_get), \
                     patch.object(col.requests.Session, "head", return_value=_FakeResp(200, headers={"ETag": etag_str})), \
                     patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[0]]):
                    return col.run_collection(data_dir, centroids_path=cent_path, include_archive=False, now_utc=t_utc, full_nwdp=use_full)

            res1, _ = run_at(t_sun1, csv_sun1, '"e_sun1"', use_full=True)
            self.assertEqual([r for r in res1 if r["source"] == "cwc_031_rwl"][0]["sync_mode"], "full_csv")

            # Monday uses 14d datastore lookback -> picks up July 19, does NOT see June rows (>14d old)
            res_mon, _ = run_at(t_mon, csv_sun2, '"e_mon"', use_full=False)
            mon_nwdp = [r for r in res_mon if r["source"] == "cwc_031_rwl"][0]
            self.assertEqual(mon_nwdp["sync_mode"], "daily_14d")
            self.assertEqual(mon_nwdp["new_records"], 1)

            # Manual/local weekly full CSV catches 30-day-late June 25 row AND revised June 01 row
            res_sun2, rc_sun2 = run_at(t_sun2, csv_sun2, '"e_sun2"', use_full=True)
            self.assertEqual(rc_sun2, 0)
            sun2_nwdp = [r for r in res_sun2 if r["source"] == "cwc_031_rwl"][0]
            self.assertEqual(sun2_nwdp["sync_mode"], "full_csv")
            self.assertEqual(sun2_nwdp["new_records"], 2)
            self.assertEqual(sun2_nwdp["revised_records"], 1)

            snap_path = data_dir / sun2_nwdp["snapshot_path"]
            saved = _read_gzip_csv(snap_path)
            by_tm = {r["Data Acquisition Time"]: r for r in saved}
            self.assertEqual(by_tm["01-06-2027 08:00:00"]["River Water Level Manual Hourly (meter)"], "2.85")
            self.assertEqual(by_tm["01-06-2027 08:00:00"]["_collector_change_type"], "revision")
            self.assertEqual(by_tm["25-06-2027 08:00:00"]["River Water Level Manual Hourly (meter)"], "4.10")
            self.assertEqual(by_tm["25-06-2027 08:00:00"]["_collector_change_type"], "new")

    def test_missing_etag_still_fetches_and_dedups_via_index(self):
        fixed_utc = datetime(2027, 7, 18, 0, 30, 0, tzinfo=timezone.utc)
        now_ist = fixed_utc.astimezone(col.IST)
        today_iso = now_ist.strftime("%Y-%m-%d")
        dmy_today = now_ist.strftime("%d.%m.%Y")
        dmy_dt = now_ist.strftime("%d-%m-%Y")
        csv_body = f"Station,State,District,Data Acquisition Time,River Water Level Manual Hourly (meter)\nKidangoor,Kerala,Kottayam,{dmy_dt} 08:00:00,2.10\n"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cent_path = tmp_path / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")
            data_dir = tmp_path / "data_repo"

            def fake_get(url, **kw):
                if url.startswith(col.OPEN_METEO_FORECAST_URL):
                    return _FakeResp(200, json_obj=_forecast_payload(today_iso, n=2, include_null=False))
                if "live.json" in url:
                    return _FakeResp(200, json_obj=_kseb_payload(dmy_today))
                return _FakeResp(200, text_body=csv_body)

            # HEAD returns 200 with NO ETag, NO Last-Modified, NO Content-Length
            with patch.object(col.requests.Session, "get", side_effect=fake_get), \
                 patch.object(col.requests.Session, "head", return_value=_FakeResp(200, headers={})), \
                 patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[0]]):
                res1, rc1 = col.run_collection(data_dir, centroids_path=cent_path, include_archive=False, now_utc=fixed_utc, full_nwdp=True)
                res2, rc2 = col.run_collection(data_dir, centroids_path=cent_path, include_archive=False, now_utc=fixed_utc + timedelta(minutes=10), full_nwdp=True)

            self.assertEqual((rc1, rc2), (0, 0))
            self.assertEqual([r for r in res1 if r["source"] == "cwc_031_rwl"][0]["new_records"], 1)
            self.assertEqual([r for r in res2 if r["source"] == "cwc_031_rwl"][0]["new_records"], 0)
            self.assertEqual(len(list((data_dir / "snapshots" / "nwdp_river").rglob("*.csv.gz"))), 1)

    def test_halfway_download_failure_does_not_update_saved_state(self):
        t1 = datetime(2027, 7, 18, 0, 30, 0, tzinfo=timezone.utc)
        t2 = datetime(2027, 7, 25, 0, 30, 0, tzinfo=timezone.utc)
        today1 = t1.astimezone(col.IST).strftime("%Y-%m-%d")
        dmy1 = t1.astimezone(col.IST).strftime("%d.%m.%Y")
        today2 = t2.astimezone(col.IST).strftime("%Y-%m-%d")
        dmy2 = t2.astimezone(col.IST).strftime("%d.%m.%Y")

        csv_1 = "Station,State,District,Data Acquisition Time,River Water Level Manual Hourly (meter)\nKidangoor,Kerala,Kottayam,18-07-2027 08:00:00,2.10\n"
        csv_2 = csv_1 + "Kidangoor,Kerala,Kottayam,25-07-2027 08:00:00,3.20\n"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cent_path = tmp_path / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")
            data_dir = tmp_path / "data_repo"

            # Run 1 succeeds cleanly
            def get_ok(url, **kw):
                if url.startswith(col.OPEN_METEO_FORECAST_URL):
                    return _FakeResp(200, json_obj=_forecast_payload(today1, n=2, include_null=False))
                if "live.json" in url:
                    return _FakeResp(200, json_obj=_kseb_payload(dmy1))
                return _FakeResp(200, text_body=csv_1, headers={"Content-Length": str(len(csv_1))})

            with patch.object(col.requests.Session, "get", side_effect=get_ok), \
                 patch.object(col.requests.Session, "head", return_value=_FakeResp(200, headers={"ETag": '"e1"'})), \
                 patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[0]]):
                _, rc1 = col.run_collection(data_dir, centroids_path=cent_path, include_archive=False, now_utc=t1, full_nwdp=True)
            self.assertEqual(rc1, 0)

            idx_path = data_dir / "state" / "nwdp_index_cwc_031_rwl.tsv.gz"
            hashes_path = data_dir / "state" / "latest_payload_hashes.json"
            idx_before = idx_path.read_bytes()
            hashes_before = json.loads(hashes_path.read_text(encoding="utf-8"))

            # Run 2a: truncated Content-Length mid-stream; Run 2b: ChunkedEncodingError mid-stream
            for mode in ("truncate", "exception"):
                def get_halfway(url, **kw):
                    if url.startswith(col.OPEN_METEO_FORECAST_URL):
                        return _FakeResp(200, json_obj=_forecast_payload(today2, n=2, include_null=False))
                    if "live.json" in url:
                        return _FakeResp(200, json_obj=_kseb_payload(dmy2))
                    if mode == "truncate":
                        return _FakeResp(200, text_body=csv_2, headers={"Content-Length": str(len(csv_2))}, truncate_bytes=40)
                    return _FakeResp(200, text_body=csv_2, raise_midstream=True)

                with patch.object(col.requests.Session, "get", side_effect=get_halfway), \
                     patch.object(col.requests.Session, "head", return_value=_FakeResp(200, headers={"ETag": '"e2"'})), \
                     patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[0]]), \
                     patch("time.sleep", return_value=None):
                    res_fail, rc_fail = col.run_collection(data_dir, centroids_path=cent_path, include_archive=False, now_utc=t2, full_nwdp=True)

                self.assertEqual(rc_fail, 1)
                nwdp_rec = [r for r in res_fail if r["source"] == "cwc_031_rwl"][0]
                self.assertEqual(nwdp_rec["status"], "FAILED")
                self.assertEqual(idx_path.read_bytes(), idx_before)
                hashes_after = json.loads(hashes_path.read_text(encoding="utf-8"))
                self.assertEqual(hashes_after["head:cwc_031_rwl"], hashes_before["head:cwc_031_rwl"])
                self.assertEqual(hashes_after["last_full_nwdp:cwc_031_rwl"], hashes_before["last_full_nwdp:cwc_031_rwl"])
                self.assertEqual(len(list((data_dir / "snapshots" / "nwdp_river").rglob("*.csv.gz"))), 1)

    def test_forecast_failure_logs_failed_and_never_substitutes_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cent_path = tmp_path / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")
            data_dir = tmp_path / "data_repo"
            stale_dmy = "01.01.2026"
            arch_dt = (datetime.now(col.IST) - timedelta(days=2)).strftime("%Y-%m-%d")

            def fake_fail_fc(url, params=None, headers=None, timeout=None, **kw):
                if url.startswith(col.OPEN_METEO_FORECAST_URL):
                    return _FakeResp(503)
                if url.startswith(col.OPEN_METEO_ARCHIVE_URL):
                    return _FakeResp(200, json_obj=_archive_payload(arch_dt, n=2))
                return _FakeResp(200, json_obj=_kseb_payload(stale_dmy))

            def fake_retry(session, url, params=None, timeout=None, retries=1, backoff_sec=0.0):
                r = fake_fail_fc(url, params=params)
                r.raise_for_status()
                return r

            with patch.object(col.requests.Session, "get", side_effect=fake_fail_fc), \
                 patch.object(col, "http_get_with_retry", side_effect=fake_retry):
                res, rc = col.run_collection(data_dir, centroids_path=cent_path, include_archive=True, skip_nwdp=True)

            self.assertEqual(rc, 1)
            by_src = {r["source"]: r for r in res}
            self.assertEqual(by_src["open_meteo_forecast"]["status"], "FAILED")
            self.assertEqual(len(list((data_dir / "snapshots" / "open_meteo_forecast").rglob("*"))), 0)
            self.assertEqual(by_src["open_meteo_archive"]["status"], "OK")
            self.assertTrue(by_src["kseb_live"]["is_stale"])
            self.assertEqual(by_src["kseb_live"]["status"], "STALE")
            log_lines = (data_dir / "logs" / "collection_runs.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(log_lines), 3)

    def test_split_phases_and_nwdp_timeout_preserves_completed_source(self):
        import time as _time
        t_sun = datetime(2027, 7, 18, 0, 30, 0, tzinfo=timezone.utc)
        today_iso = t_sun.astimezone(col.IST).strftime("%Y-%m-%d")
        dmy_today = t_sun.astimezone(col.IST).strftime("%d.%m.%Y")
        arch_dt = (t_sun.astimezone(col.IST) - timedelta(days=2)).strftime("%Y-%m-%d")

        csv_031 = "Station,State,District,Data Acquisition Time,River Water Level Manual Hourly (meter)\nKidangoor,Kerala,Kottayam,18-07-2027 08:00:00,2.40\n"
        csv_009 = "Station,State,District,Data Acquisition Time,River Water Level Manual Hourly (meter)\nMuthankera,Kerala,Wayanad,18-07-2027 08:00:00,708.10\n"
        csv_015 = "Station,State,District,Data Acquisition Time,River Water Level Manual Hourly (meter)\nMalakkara,Kerala,Pathanamthitta,18-07-2027 08:00:00,1.90\n"

        class _SlowResp(_FakeResp):
            def iter_content(self, chunk_size=1024):
                yield self.content[:10]
                _time.sleep(0.08)
                yield self.content[10:]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cent_path = tmp_path / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")
            data_dir = tmp_path / "data_repo"

            # Phase 1: fast feeds only (no NWDP requests made)
            def get_fast(url, **kw):
                if url.startswith(col.OPEN_METEO_FORECAST_URL):
                    return _FakeResp(200, json_obj=_forecast_payload(today_iso, n=2, include_null=False))
                if url.startswith(col.OPEN_METEO_ARCHIVE_URL):
                    return _FakeResp(200, json_obj=_archive_payload(arch_dt, n=2))
                if "live.json" in url:
                    return _FakeResp(200, json_obj=_kseb_payload(dmy_today))
                raise AssertionError(f"NWDP should not be called in --skip-nwdp fast phase: {url}")

            with patch.object(col.requests.Session, "get", side_effect=get_fast):
                res_fast, rc_fast = col.run_collection(
                    data_dir, centroids_path=cent_path, include_archive=True, skip_nwdp=True, now_utc=t_sun
                )
            self.assertEqual(rc_fast, 0)
            self.assertEqual({r["source"] for r in res_fast}, {"open_meteo_forecast", "open_meteo_archive", "kseb_live"})
            self.assertEqual(len(list((data_dir / "snapshots" / "open_meteo_forecast").rglob("*.json.gz"))), 1)

            # Phase 2: 031 succeeds, 009 exceeds per-source wall-clock timeout, 015 still runs & succeeds
            def get_nwdp(url, **kw):
                if "_031_" in url:
                    return _FakeResp(200, text_body=csv_031, headers={"Content-Length": str(len(csv_031))})
                if "_009_" in url:
                    return _SlowResp(200, text_body=csv_009, headers={"Content-Length": str(len(csv_009))})
                if "_015_" in url:
                    return _FakeResp(200, text_body=csv_015, headers={"Content-Length": str(len(csv_015))})
                raise AssertionError(f"Fast feeds should not be called in --only-nwdp phase: {url}")

            def head_nwdp(url, **kw):
                if "_031_" in url:
                    return _FakeResp(200, headers={"ETag": '"h031"'})
                if "_009_" in url:
                    return _FakeResp(200, headers={"ETag": '"h009"'})
                return _FakeResp(200, headers={"ETag": '"h015"'})

            with patch.object(col.requests.Session, "get", side_effect=get_nwdp), \
                 patch.object(col.requests.Session, "head", side_effect=head_nwdp), \
                 patch.object(col, "NWDP_CWC_SOURCES", col.NWDP_CWC_SOURCES[:3]):
                res_nw, rc_nw = col.run_collection(
                    data_dir, centroids_path=cent_path, only_nwdp=True, full_nwdp=True,
                    now_utc=t_sun, nwdp_budget_sec=5.0, nwdp_source_timeout_sec=0.04,
                )

            self.assertEqual(rc_nw, 1)
            by_src = {r["source"]: r for r in res_nw}
            self.assertEqual(by_src["cwc_031_rwl"]["status"], "OK")
            self.assertEqual(by_src["cwc_009_rwl"]["status"], "FAILED")
            self.assertIn("TimeoutError", by_src["cwc_009_rwl"]["error"])
            self.assertEqual(by_src["cwc_015_rwl"]["status"], "OK")

            # Completed sources (031 & 015) persisted snapshots + index + hashes; timed-out 009 did NOT
            self.assertEqual(len(list((data_dir / "snapshots" / "nwdp_river" / "cwc_031_rwl").rglob("*.csv.gz"))), 1)
            self.assertEqual(len(list((data_dir / "snapshots" / "nwdp_river" / "cwc_015_rwl").rglob("*.csv.gz"))), 1)
            self.assertEqual(len(list((data_dir / "snapshots" / "nwdp_river" / "cwc_009_rwl").rglob("*"))), 0)
            self.assertTrue((data_dir / "state" / "nwdp_index_cwc_031_rwl.tsv.gz").exists())
            self.assertTrue((data_dir / "state" / "nwdp_index_cwc_015_rwl.tsv.gz").exists())
            self.assertFalse((data_dir / "state" / "nwdp_index_cwc_009_rwl.tsv.gz").exists())

            hashes = json.loads((data_dir / "state" / "latest_payload_hashes.json").read_text(encoding="utf-8"))
            self.assertEqual(hashes["head:cwc_031_rwl"], '"h031"||')
            self.assertEqual(hashes["head:cwc_015_rwl"], '"h015"||')
            self.assertNotIn("head:cwc_009_rwl", hashes)
            self.assertNotIn("last_full_nwdp:cwc_009_rwl", hashes)

            # Exhausted NWDP budget test: once nwdp_budget_sec <= 0, remaining source logs FAILED without modifying state
            with patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[1]]):
                res_bd, rc_bd = col.run_collection(
                    data_dir, centroids_path=cent_path, only_nwdp=True,
                    now_utc=t_sun + timedelta(hours=1), nwdp_budget_sec=0.0,
                )
            self.assertEqual(rc_bd, 1)
            self.assertEqual(res_bd[0]["status"], "FAILED")
            self.assertIn("budget", res_bd[0]["error"])
            self.assertFalse((data_dir / "state" / "nwdp_index_cwc_009_rwl.tsv.gz").exists())

    def test_daily_mode_never_falls_back_to_full_csv_and_logs_baseline_warnings(self):
        # Sunday first run with NO baseline and full_nwdp=False -> must stay in daily_14d, never hit full CSV
        t_sun = datetime(2027, 7, 18, 0, 30, 0, tzinfo=timezone.utc)
        now_ist = t_sun.astimezone(col.IST)
        today_dmy_time = f"{now_ist.strftime('%d-%m-%Y')} 08:00:00"
        stale_20d_time = f"{(now_ist - timedelta(days=20)).strftime('%d-%m-%Y')} 08:00:00"

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cent_path = tmp_path / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")
            data_dir = tmp_path / "data_repo"

            ds_calls = []

            def fake_ds(url, params=None, **kw):
                if not url.startswith(col.NWDP_CKAN_DATASTORE_URL):
                    raise AssertionError(f"Full CSV download must NEVER run when full_nwdp=False: {url}")
                ds_calls.append(json.loads(params["q"])["Data Acquisition Time"])
                # Return one current row + one 20-day-old row (simulating swapped FTS match) to verify strict 14d filter
                if ds_calls[-1] == now_ist.strftime("%d-%m-%Y"):
                    recs = [
                        {"_id": 1, "Station": "Kidangoor", "State": "Kerala", "District": "Kottayam", "Data Acquisition Time": today_dmy_time, "River Water Level Manual Hourly (meter)": "2.5"},
                        {"_id": 2, "Station": "Kidangoor", "State": "Kerala", "District": "Kottayam", "Data Acquisition Time": stale_20d_time, "River Water Level Manual Hourly (meter)": "1.1"},
                    ]
                else:
                    recs = []
                return _FakeResp(200, json_obj={"result": {"total": len(recs), "records": recs}})

            with patch.object(col.requests.Session, "get", side_effect=fake_ds), \
                 patch.object(col.requests.Session, "head", return_value=_FakeResp(200, headers={"ETag": '"e1"'})), \
                 patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[0]]):
                res1, rc1 = col.run_collection(
                    data_dir, centroids_path=cent_path, only_nwdp=True, now_utc=t_sun, full_nwdp=False
                )

            self.assertEqual(rc1, 0)
            self.assertEqual(len(ds_calls), 14)  # exactly 14 days queried
            r1 = res1[0]
            self.assertEqual(r1["sync_mode"], "daily_14d")
            self.assertEqual(r1["baseline_status"], "MISSING_BASELINE")
            self.assertIn("NO_FULL_BASELINE", r1["stale_reason"])
            self.assertTrue(r1["is_stale"])
            self.assertEqual(r1["new_records"], 1)  # 20-day-old row filtered out strictly!

            # 0-row datastore result in daily_14d must NOT fall back to full CSV download
            def fake_ds_empty(url, params=None, **kw):
                if not url.startswith(col.NWDP_CKAN_DATASTORE_URL):
                    raise AssertionError(f"0-row datastore result must NOT fall back to full CSV: {url}")
                return _FakeResp(200, json_obj={"result": {"total": 0, "records": []}})

            with patch.object(col.requests.Session, "get", side_effect=fake_ds_empty), \
                 patch.object(col.requests.Session, "head", return_value=_FakeResp(200, headers={"ETag": '"e2"'})), \
                 patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[0]]):
                res_emp, rc_emp = col.run_collection(
                    data_dir, centroids_path=cent_path, only_nwdp=True, now_utc=t_sun + timedelta(days=1), full_nwdp=False
                )
            self.assertEqual(rc_emp, 0)
            self.assertEqual(res_emp[0]["status"], "STALE")
            self.assertIn("full CSV download disabled in daily_14d mode", res_emp[0]["stale_reason"])

            # Datastore HTTP 503 error in daily_14d must fail cleanly and NOT fall back to full CSV download
            def fake_ds_err(url, **kw):
                if not url.startswith(col.NWDP_CKAN_DATASTORE_URL):
                    raise AssertionError(f"Datastore error must NOT fall back to full CSV: {url}")
                return _FakeResp(503)

            with patch.object(col.requests.Session, "get", side_effect=fake_ds_err), \
                 patch.object(col.requests.Session, "head", return_value=_FakeResp(200, headers={"ETag": '"e3"'})), \
                 patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[0]]), \
                 patch("time.sleep", return_value=None):
                res_err, rc_err = col.run_collection(
                    data_dir, centroids_path=cent_path, only_nwdp=True, now_utc=t_sun + timedelta(days=2), full_nwdp=False
                )
            self.assertEqual(rc_err, 1)
            self.assertEqual(res_err[0]["status"], "FAILED")

            # Seed an 11-day-old full baseline -> daily_14d logs FULL_SYNC_OVERDUE (>10d)
            hashes_path = data_dir / "state" / "latest_payload_hashes.json"
            h_obj = json.loads(hashes_path.read_text(encoding="utf-8"))
            h_obj["last_full_nwdp:cwc_031_rwl"] = (now_ist + timedelta(days=11) - timedelta(days=11)).isoformat()
            # Test at +11 days from t_sun while setting last_full_nwdp = t_sun
            h_obj["last_full_nwdp:cwc_031_rwl"] = now_ist.isoformat()
            hashes_path.write_text(json.dumps(h_obj), encoding="utf-8")

            with patch.object(col.requests.Session, "get", side_effect=fake_ds_empty), \
                 patch.object(col.requests.Session, "head", return_value=_FakeResp(200, headers={"ETag": '"e1"'})), \
                 patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[0]]):
                res_ov, rc_ov = col.run_collection(
                    data_dir, centroids_path=cent_path, only_nwdp=True,
                    now_utc=t_sun + timedelta(days=11), full_nwdp=False,
                )
            self.assertEqual(rc_ov, 0)
            self.assertEqual(res_ov[0]["baseline_status"], "OVERDUE")
            self.assertIn("FULL_SYNC_OVERDUE", res_ov[0]["stale_reason"])
            self.assertIn(">10d", res_ov[0]["stale_reason"])

    def test_imd_warnings_preserves_raw_colors_handles_missing_and_intraday_revisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            cent_path = Path(tmp) / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")

            # Use 13 districts (Wayanad omitted) on run 1 -> must NOT fabricate No Warning; flags missing_districts
            partial_feats = [
                {
                    "type": "Feature",
                    "properties": {
                        "Obj_id": i + 1,
                        "District": d.upper(),
                        "Date": "2026-12-27",
                        "UTC": 0,
                        "Day_1": "2",
                        "Day_2": "1",
                        "Day_3": "1",
                        "Day_4": "1",
                        "Day_5": "1",
                        "Day1_Color": 3,
                        "Day2_Color": 4,
                        "Day3_Color": 4,
                        "Day4_Color": 4,
                        "Day5_Color": 4,
                        "Day1_text": "Heavy Rain",
                        "Day2_text": "",
                        "Day3_text": "",
                        "Day4_text": "",
                        "Day5_text": "",
                        "updated_at": "2026-12-27T02:50:00Z",
                    },
                }
                for i, d in enumerate(col.KERALA_DISTRICTS_14[:-1])  # omits Wayanad
            ]

            t1 = datetime(2026, 12, 27, 3, 40, tzinfo=timezone.utc)  # 09:10 IST
            with patch.object(col.requests.Session, "get") as mock_get:
                def fake_get(url, **kw):
                    if url == col.IMD_WFS_URL:
                        return _FakeResp(200, json_obj={"type": "FeatureCollection", "features": partial_feats})
                    # Simulate SACHET failing cleanly without blocking IMD!
                    return _FakeResp(503)

                mock_get.side_effect = fake_get
                with patch("time.sleep", return_value=None):
                    res1, rc1 = col.run_collection(data_dir, centroids_path=cent_path, only_warnings=True, now_utc=t1)

            self.assertEqual(rc1, 1)  # SACHET failed -> non-zero exit
            r_imd1 = [r for r in res1 if r["source"] == "imd_district_warnings"][0]
            r_sach1 = [r for r in res1 if r["source"] == "sachet_kerala"][0]
            self.assertEqual(r_sach1["status"], "FAILED")
            self.assertEqual(r_imd1["status"], "STALE")
            self.assertEqual(r_imd1["missing_districts"], ["Wayanad"])
            self.assertIn("never filled as No Warning", r_imd1["stale_reason"])
            self.assertIsNotNone(r_imd1["snapshot_path"])

            # Verify raw color numbers preserved untouched in saved envelope
            with gzip.open(data_dir / r_imd1["snapshot_path"], "rt", encoding="utf-8") as fh:
                env1 = json.load(fh)
            self.assertEqual(len(env1["raw_response"]["features"]), 13)
            self.assertEqual(env1["raw_response"]["features"][0]["properties"]["Day1_Color"], 3)
            self.assertEqual(env1["missing_districts"], ["Wayanad"])

            # Complete 14-district midday run + working SACHET CAP feed
            full_feats = list(partial_feats) + [{
                "type": "Feature",
                "properties": {
                    "Obj_id": 65,
                    "District": "WAYANAD",
                    "Date": "2026-12-27",
                    "UTC": 6,
                    "Day_1": "2",
                    "Day_2": "1", "Day_3": "1", "Day_4": "1", "Day_5": "1",
                    "Day1_Color": 2,
                    "Day2_Color": 4, "Day3_Color": 4, "Day4_Color": 4, "Day5_Color": 4,
                    "Day1_text": "Heavy Rain",
                    "Day2_text": "", "Day3_text": "", "Day4_text": "", "Day5_text": "",
                    "updated_at": "2026-12-27T08:40:00Z",
                },
            }]
            cap_xml = (
                b'<cap:alert xmlns:cap="urn:oasis:names:tc:emergency:cap:1.2">'
                b"<cap:identifier>IN-999_6</cap:identifier><cap:sender>Kerala-SDMA</cap:sender>"
                b"<cap:sent>2026-12-27T14:05:00+05:30</cap:sent>"
                b"<cap:info><cap:event>Heavy Rain</cap:event></cap:info></cap:alert>"
            )
            sachet_all = [{
                "identifier": 999,
                "alert_source": "IMD Thiruvananthapuram",
                "area_description": "Wayanad, Kozhikode in Kerala",
                "severity_color": "orange",
                "warning_message": "Heavy rain likely in Wayanad.",
            }, {
                "identifier": 111,
                "alert_source": "IMD Chandigarh",
                "area_description": "Punjab",
                "severity_color": "yellow",
                "warning_message": "Thunderstorm likely in Punjab.",
            }]
            rss_body = '<a href="https://sachet.ndma.gov.in/cap_public_website/FetchXMLFile?identifier=999">Alert</a>'

            t2 = datetime(2026, 12, 27, 8, 40, tzinfo=timezone.utc)  # 14:10 IST
            with patch.object(col.requests.Session, "get") as mock_get2:
                def fake_get2(url, params=None, **kw):
                    if url == col.IMD_WFS_URL:
                        return _FakeResp(200, json_obj={"type": "FeatureCollection", "features": full_feats})
                    if url == col.SACHET_ALL_ALERTS_URL:
                        return _FakeResp(200, json_obj=sachet_all)
                    if url == col.SACHET_KERALA_RSS_URL:
                        return _FakeResp(200, text_body=rss_body)
                    if url == col.SACHET_CAP_XML_URL:
                        return _FakeResp(200, text_body=cap_xml.decode("utf-8"))
                    raise AssertionError(f"Unexpected URL {url}")

                mock_get2.side_effect = fake_get2
                res2, rc2 = col.run_collection(data_dir, centroids_path=cent_path, only_warnings=True, now_utc=t2)

                self.assertEqual(rc2, 0)
                r_imd2 = [r for r in res2 if r["source"] == "imd_district_warnings"][0]
                r_sach2 = [r for r in res2 if r["source"] == "sachet_kerala"][0]
                self.assertEqual(r_imd2["status"], "OK")
                self.assertEqual(r_imd2["missing_districts"], [])
                self.assertEqual(r_imd2["imd_utc_codes"], [0, 6])
                self.assertEqual(r_sach2["status"], "OK")
                self.assertEqual(r_sach2["cap_xml_saved"], 1)

                # Rerun unchanged -> no duplicate files written
                res3, rc3 = col.run_collection(
                    data_dir, centroids_path=cent_path, only_warnings=True, now_utc=t2 + timedelta(minutes=10),
                )
                self.assertEqual(rc3, 0)
                self.assertEqual([r["status"] for r in res3], ["UNCHANGED_SKIPPED", "UNCHANGED_SKIPPED"])
                self.assertEqual(res3[1]["cap_xml_saved"], 0)

    def test_cwc_ffs_periyar_pamba_collects_dedups_preserves_nulls_and_flags_stale_or_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            cent_path = Path(tmp) / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")

            now1 = datetime(2027, 1, 1, 17, 30, tzinfo=timezone.utc)  # 23:00 IST
            fresh_ts = "2027-01-01T21:00:00"  # 2h old -> OK
            stale_ts = "2027-01-01T11:00:00"  # 12h old -> STALE (>6h)

            def make_ffs_payload(st_code, val_hhs=1.25, make_stale=False, include_null=False):
                ts = stale_ts if make_stale else fresh_ts
                rows = [
                    {"id": {"stationCode": st_code, "datatypeCode": "HHS", "dataTime": ts}, "dataValue": None if include_null else val_hhs},
                    {"id": {"stationCode": st_code, "datatypeCode": "HZS", "dataTime": ts}, "dataValue": 99.9},  # filtered out
                    # Sentinel at older 19:00 time, or fresh sentinel on stale stations (must NEVER mask staleness!)
                    {
                        "id": {"stationCode": st_code, "datatypeCode": "HHS", "dataTime": fresh_ts if make_stale else "2027-01-01T19:00:00"},
                        "dataValue": -9990.0,
                    },
                ]
                if include_null:
                    rows.append({"id": {"stationCode": st_code, "datatypeCode": "HHS", "dataTime": "2027-01-01T20:00:00"}, "dataValue": 1.15})
                if st_code in ("0024-SWRDKOCHI", "0025-SWRDKOCHI"):
                    rows.extend([
                        {"id": {"stationCode": st_code, "datatypeCode": "FIN", "dataTime": ts}, "dataValue": 14.2},
                        {"id": {"stationCode": st_code, "datatypeCode": "FOU", "dataTime": ts}, "dataValue": 10.5},
                        {"id": {"stationCode": st_code, "datatypeCode": "STR", "dataTime": ts}, "dataValue": 850.0},
                    ])
                return rows

            # Run 1: Vandiperiyar (016) has only a 12h-old valid row + fresh -9990 sentinel -> MUST flag STALE;
            # Madamon (038) has None at fresh_ts + valid 20:00 row; Idamalayar/Idukki have FIN/FOU/STR
            def fake_ffs_1(url, params=None, headers=None, **kw):
                spec = json.loads(params["specification"])
                st_code = spec["where"]["expression"]["value"]
                return _FakeResp(
                    200,
                    json_obj=make_ffs_payload(
                        st_code,
                        val_hhs=2.5,
                        make_stale=(st_code == "016-SWRDKOCHI"),
                        include_null=(st_code == "038-SWRDKOCHI"),
                    ),
                )

            with patch.object(col.requests.Session, "get", side_effect=fake_ffs_1):
                res1, rc1 = col.run_collection(data_dir, centroids_path=cent_path, only_ffs=True, now_utc=now1)

            self.assertEqual(rc1, 0)
            r1 = res1[0]
            self.assertEqual(r1["source"], "cwc_ffs_periyar_pamba")
            self.assertEqual(r1["status"], "STALE")
            self.assertTrue(r1["is_stale"])
            self.assertEqual(r1["stations_succeeded"], len(col.CWC_FFS_PERIYAR_PAMBA_STATIONS))
            self.assertEqual(len(r1["stale_stations"]), 1)
            self.assertIn("016-SWRDKOCHI", r1["stale_stations"][0])
            snap1 = data_dir / r1["snapshot_path"]
            rows1 = _read_gzip_csv(snap1)
            # HZS filtered out; Null on Madamon preserved as "" (never "0"); -9990 sentinel preserved verbatim
            self.assertTrue(all(r["datatype_code"] != "HZS" for r in rows1))
            mad_fresh = [r for r in rows1 if r["station_code"] == "038-SWRDKOCHI" and r["data_time_ist"] == fresh_ts][0]
            self.assertEqual(mad_fresh["value_raw"], "")
            self.assertTrue(any(r["value_raw"] == "-9990.0" for r in rows1))
            self.assertTrue(any(r["station_code"] == "0024-SWRDKOCHI" and r["datatype_code"] == "FIN" for r in rows1))

            # Run 2: Identical payload -> STALE_UNCHANGED, 0 new records (no duplicates)
            with patch.object(col.requests.Session, "get", side_effect=fake_ffs_1):
                res2, rc2 = col.run_collection(data_dir, centroids_path=cent_path, only_ffs=True, now_utc=now1 + timedelta(minutes=10))
            self.assertEqual(rc2, 0)
            self.assertEqual(res2[0]["status"], "STALE_UNCHANGED")
            self.assertEqual(res2[0]["new_records"], 0)
            self.assertEqual(res2[0]["revised_records"], 0)

            # Run 3: All stations fresh AND Neeleeswaram revises 2.5 -> 2.75 while Madamon fills None->1.80 -> OK with revisions!
            def fake_ffs_rev(url, params=None, **kw):
                st_code = json.loads(params["specification"])["where"]["expression"]["value"]
                val = 2.75 if st_code == "012-SWRDKOCHI" else (1.80 if st_code == "038-SWRDKOCHI" else 2.5)
                return _FakeResp(200, json_obj=make_ffs_payload(st_code, val_hhs=val, make_stale=False, include_null=False))

            with patch.object(col.requests.Session, "get", side_effect=fake_ffs_rev):
                res3, rc3 = col.run_collection(data_dir, centroids_path=cent_path, only_ffs=True, now_utc=now1 + timedelta(minutes=20))
            self.assertEqual(rc3, 0)
            self.assertEqual(res3[0]["status"], "OK")
            self.assertFalse(res3[0]["is_stale"])
            self.assertGreaterEqual(res3[0]["revised_records"], 2)

            # Run 4: Partial failure -> 012-SWRDKOCHI returns 503 while 018-SWRDKOCHI gets a new reading -> FAILED rc=1, but 018 still saved!
            newer_ts = "2027-01-01T22:00:00"

            def fake_ffs_partial_fail(url, params=None, **kw):
                st_code = json.loads(params["specification"])["where"]["expression"]["value"]
                if st_code == "012-SWRDKOCHI":
                    return _FakeResp(503)
                payload = make_ffs_payload(st_code, val_hhs=(1.80 if st_code == "038-SWRDKOCHI" else 2.5))
                if st_code == "018-SWRDKOCHI":
                    payload.append({"id": {"stationCode": st_code, "datatypeCode": "HHS", "dataTime": newer_ts}, "dataValue": 0.44})
                return _FakeResp(200, json_obj=payload)

            with patch.object(col.requests.Session, "get", side_effect=fake_ffs_partial_fail), \
                 patch("time.sleep", return_value=None):
                res4, rc4 = col.run_collection(data_dir, centroids_path=cent_path, only_ffs=True, now_utc=now1 + timedelta(minutes=30))
            self.assertEqual(rc4, 1)
            r4 = res4[0]
            self.assertEqual(r4["status"], "FAILED")
            self.assertIn("012-SWRDKOCHI", r4["station_errors"])
            self.assertEqual(r4["stations_succeeded"], len(col.CWC_FFS_PERIYAR_PAMBA_STATIONS) - 1)
            self.assertEqual(r4["new_records"], 1)
            self.assertIsNotNone(r4["snapshot_path"])
            rows4 = _read_gzip_csv(data_dir / r4["snapshot_path"])
            self.assertEqual(rows4[0]["station_code"], "018-SWRDKOCHI")
            self.assertEqual(rows4[0]["data_time_ist"], newer_ts)
            self.assertEqual(rows4[0]["value_raw"], "0.44")


if __name__ == "__main__":
    unittest.main()
