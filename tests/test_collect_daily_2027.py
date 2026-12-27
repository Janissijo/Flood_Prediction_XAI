import gzip
import json
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import collect_daily_2027 as col  # noqa: E402


class _FakeResp:
    def __init__(self, status_code=200, json_obj=None, text_body=None):
        self.status_code = status_code
        if json_obj is not None:
            raw = json.dumps(json_obj).encode("utf-8")
            self._json = json_obj
            self.content = raw
        else:
            raw = (text_body or "").encode("utf-8")
            self._json = None
            self.content = raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def iter_content(self, chunk_size=1024):
        for i in range(0, len(self.content), chunk_size):
            yield self.content[i : i + chunk_size]

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        if self._json is None:
            raise ValueError("No JSON")
        return self._json


def _make_centroids(n=2):
    return {f"District{i}": {"lat": 10.0 + i * 0.1, "lon": 76.0 + i * 0.1} for i in range(n)}


def _forecast_payload(today_iso, n=2, include_null=True):
    yesterday = (datetime.strptime(today_iso, "%Y-%m-%d") - timedelta(days=1)).strftime("%Y-%m-%d")
    out = []
    for i in range(n):
        out.append({
            "latitude": 10.0 + i * 0.1,
            "longitude": 76.0 + i * 0.1,
            "daily": {
                "time": [yesterday, today_iso],
                "precipitation_sum": [12.4, None if (include_null and i == 0) else 5.2],
                "et0_fao_evapotranspiration": [3.1, 2.9],
            },
            "hourly": {
                "time": [f"{yesterday}T00:00", f"{today_iso}T00:00"],
                "precipitation": [1.0, None],
            },
        })
    return out


def _archive_payload(obs_date, n=2):
    return [
        {
            "daily": {
                "time": [obs_date],
                "precipitation_sum": [4.5 if i == 0 else None],
                "et0_fao_evapotranspiration": [3.0],
            }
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


def _nwdp_csv(dmy_dt_str):
    return (
        "Station,State,District,Data Acquisition Time,River Water Level Manual Hourly (meter)\n"
        f"Kidangoor,Kerala,Kottayam,{dmy_dt_str} 08:00:00,2.45\n"
        f"Madamon,Kerala,Pathanamthitta,{dmy_dt_str} 08:00:00,\n"
        f"OtherStateStn,Karnataka,Kodagu,{dmy_dt_str} 08:00:00,10.0\n"
    )


class TestDailyCollector2027(unittest.TestCase):
    def test_snapshot_saves_verbatim_preserves_nulls_and_dedups_reruns(self):
        fixed_utc = datetime(2027, 7, 15, 0, 30, 0, tzinfo=timezone.utc)
        now_ist = fixed_utc.astimezone(col.IST)
        today_iso = now_ist.strftime("%Y-%m-%d")
        dmy_today = now_ist.strftime("%d.%m.%Y")
        dmy_dt = now_ist.strftime("%d-%m-%Y")
        arch_dt = (now_ist - timedelta(days=2)).strftime("%Y-%m-%d")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cent_path = tmp_path / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")
            data_dir = tmp_path / "data_repo"

            fc_raw = _forecast_payload(today_iso, n=2, include_null=True)
            ar_raw = _archive_payload(arch_dt, n=2)
            dm_raw = _kseb_payload(dmy_today)
            csv_raw = _nwdp_csv(dmy_dt)

            def fake_get(url, params=None, headers=None, timeout=None, **kwargs):
                if url.startswith(col.OPEN_METEO_FORECAST_URL):
                    return _FakeResp(200, json_obj=fc_raw)
                if url.startswith(col.OPEN_METEO_ARCHIVE_URL):
                    return _FakeResp(200, json_obj=ar_raw)
                if "live.json" in url:
                    return _FakeResp(200, json_obj=dm_raw)
                return _FakeResp(200, text_body=csv_raw)

            with patch.object(col.requests.Session, "get", side_effect=fake_get), \
                 patch.object(col.requests.Session, "head", return_value=_FakeResp(405)), \
                 patch.object(col, "NWDP_CWC_SOURCES", [col.NWDP_CWC_SOURCES[0]]):
                res1, rc1 = col.run_collection(data_dir, centroids_path=cent_path, include_archive=True, now_utc=fixed_utc)
                self.assertEqual(rc1, 0)

                # Forecast preserves null unchanged & is stored separately from Archive
                fc_files = list((data_dir / "snapshots" / "open_meteo_forecast").rglob("*.json.gz"))
                ar_files = list((data_dir / "snapshots" / "open_meteo_archive").rglob("*.json.gz"))
                self.assertEqual(len(fc_files), 1)
                self.assertEqual(len(ar_files), 1)
                with gzip.open(fc_files[0], "rt", encoding="utf-8") as fh:
                    fc_env = json.load(fh)
                self.assertIsNone(fc_env["raw_response"][0]["daily"]["precipitation_sum"][1])

                # NWDP delta filters Kerala only (2 rows, not 3) and preserves empty cell "" (never 0)
                nv_files = list((data_dir / "snapshots" / "nwdp_river").rglob("*.csv.gz"))
                self.assertEqual(len(nv_files), 1)
                with gzip.open(nv_files[0], "rt", encoding="utf-8") as fh:
                    lines = fh.read().strip().splitlines()
                self.assertEqual(len(lines), 3)  # header + 2 Kerala rows
                madamon_row = [ln for ln in lines if ln.startswith("Madamon")][0].split(",")
                self.assertEqual(madamon_row[4], "")  # blank value stayed blank, NOT "0"

                # Rerun with identical upstream payloads -> ZERO new snapshots / ZERO duplicate records
                res2, rc2 = col.run_collection(data_dir, centroids_path=cent_path, include_archive=True, now_utc=fixed_utc)
                self.assertEqual(rc2, 0)
                self.assertTrue(all(r["new_records"] == 0 for r in res2))
                self.assertEqual(len(list((data_dir / "snapshots" / "open_meteo_forecast").rglob("*.json.gz"))), 1)
                self.assertEqual(len(list((data_dir / "snapshots" / "nwdp_river").rglob("*.csv.gz"))), 1)
                self.assertEqual(len(list((data_dir / "snapshots" / "kseb_live").rglob("*.json"))), 1)

                # Mutate NWDP upstream -> new delta written without overwriting original snapshot
                csv_raw_2 = csv_raw + f"Kidangoor,Kerala,Kottayam,{dmy_dt} 09:00:00,2.55\n"
                def fake_get_v2(url, params=None, headers=None, timeout=None, **kwargs):
                    if "nwdp.nwic.gov.in" in url:
                        return _FakeResp(200, text_body=csv_raw_2)
                    return fake_get(url, params=params, headers=headers, timeout=timeout)

                with patch.object(col.requests.Session, "get", side_effect=fake_get_v2):
                    res3, rc3 = col.run_collection(data_dir, centroids_path=cent_path, include_archive=True, now_utc=fixed_utc)
                self.assertEqual(rc3, 0)
                nv_files_after = list((data_dir / "snapshots" / "nwdp_river").rglob("*.csv.gz"))
                self.assertEqual(len(nv_files_after), 2)
                nv_rec = [r for r in res3 if r["source"] == "cwc_031_rwl"][0]
                self.assertEqual(nv_rec["new_records"], 1)  # ONLY the 09:00 row

    def test_forecast_failure_logs_failed_and_never_substitutes_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cent_path = tmp_path / "centroids.json"
            cent_path.write_text(json.dumps(_make_centroids(2)), encoding="utf-8")
            data_dir = tmp_path / "data_repo"
            stale_dmy = "01.01.2026"

            arch_dt = (datetime.now(col.IST) - timedelta(days=2)).strftime("%Y-%m-%d")

            def fake_fail_fc(url, params=None, headers=None, timeout=None):
                if url.startswith(col.OPEN_METEO_FORECAST_URL):
                    return _FakeResp(503)
                if url.startswith(col.OPEN_METEO_ARCHIVE_URL):
                    return _FakeResp(200, json_obj=_archive_payload(arch_dt, n=2))
                return _FakeResp(200, json_obj=_kseb_payload(stale_dmy))

            with patch.object(col.requests.Session, "get", side_effect=fake_fail_fc), \
                 patch.object(col, "http_get_with_retry", side_effect=lambda s, u, **kw: fake_fail_fc(u)):
                # Force raise on 503 inside test cleanly
                def fake_retry(session, url, params=None, timeout=None, retries=1, backoff_sec=0.0):
                    r = fake_fail_fc(url, params=params)
                    r.raise_for_status()
                    return r

                with patch.object(col, "http_get_with_retry", side_effect=fake_retry):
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


if __name__ == "__main__":
    unittest.main()
