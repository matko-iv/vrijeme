"""Deterministic unit tests for coast_rain/run_coast.py (no network required)."""
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_coast as rc


def test_grid_metadata():
    grid = json.loads(rc.GRID_PATH.read_text(encoding="utf-8"))
    assert grid["box"] == 32
    assert len(grid["query_3x3_lat"]) == 9
    assert len(grid["query_3x3_lon"]) == 9
    assert sum(sum(r) for r in grid["seen"]) == 732
    assert sum(sum(r) for r in grid["coast"]) == 50
    names = [t["name"] for t in grid["towns"]]
    assert names[:4] == ["Herceg Novi", "Tivat", "Kotor", "Budva"]


def test_model_feats_fractional_interpolation():
    base = dt.datetime(2026, 12, 31, 10, 0, tzinfo=dt.timezone.utc)
    times = [(base + dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(12)]
    # Model 0 has linear ramp 0, 1, 2, ..., 11 mm; other models missing -> NaN filled by mean
    grid_3x3 = [{"hourly": {"time": times, "precipitation_ecmwf_ifs025": [float(h) for h in range(12)]}} for _ in range(9)]

    # Exact full hour 12:00 UTC -> hour k=0 covers [12:00, 13:00) = label 13:00 (index 3 -> 3.0 mm)
    mf0, present, mean0 = rc.build_model_feats(grid_3x3, dt.datetime(2026, 12, 31, 12, 0, tzinfo=dt.timezone.utc))
    assert mf0.shape == (1, 6, 13, 3, 3)
    assert present == ["ecmwf_ifs025"]
    assert np.allclose(mean0[0], 3.0, atol=1e-5)
    assert np.allclose(mean0[5], 8.0, atol=1e-5)

    # Half hour 12:30 UTC -> hour k=0 covers [12:30, 13:30) = 0.5*3.0 + 0.5*4.0 = 3.5 mm
    mf_half, _, mean_half = rc.build_model_feats(grid_3x3, dt.datetime(2026, 12, 31, 12, 30, tzinfo=dt.timezone.utc))
    assert mf_half.shape == (1, 6, 13, 3, 3)
    assert np.allclose(mean_half[0], 3.5, atol=1e-5)


def test_scalars_shape_and_wind_sign():
    t_issue = dt.datetime(2026, 12, 31, 12, 0, tzinfo=dt.timezone.utc)
    aux = {
        "hourly": {
            "time": ["2026-12-31T13:00"],
            "wind_speed_700hPa_gfs_seamless": [14.0],
            "wind_direction_700hPa_gfs_seamless": [180.0],  # southerly -> blows north (+v = +1)
            "cape_gfs_seamless": [900.0],
            "wind_speed_700hPa_icon_seamless": [14.0],
            "wind_direction_700hPa_icon_seamless": [270.0],  # westerly -> blows east (+u = +1)
            "cape_icon_seamless": [0.0],
        }
    }
    sc = rc.build_scalars(aux, t_issue)
    assert sc.shape == (1, 10)
    assert abs(sc[0, 0] - 0.0) < 1e-5
    assert abs(sc[0, 1] - 1.0) < 1e-5
    assert abs(sc[0, 2] - 1.0) < 1e-5  # sqrt(900)/30
    assert abs(sc[0, 3] - 1.0) < 1e-5
    assert abs(sc[0, 4] - 0.0) < 1e-5


def test_log_dedup():
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "log.jsonl"
        r1 = {"issue_utc": "2026-12-31T12:00:00Z", "generated_utc": "2026-12-31T11:55:00Z", "val": 1}
        r2 = {"issue_utc": "2026-12-31T12:30:00Z", "generated_utc": "2026-12-31T12:25:00Z", "val": 2}
        assert rc.append_log(p, r1) is True
        assert rc.append_log(p, r1) is False
        assert rc.append_log(p, r2) is True
        lines = p.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 2


def test_merge_remote_log_preserves_intermediate_runs():
    local = (
        json.dumps({"issue_utc": "2026-12-31T12:00:00Z", "generated_utc": "2026-12-31T11:55:00Z", "v": 1})
        + "\n"
    )
    remote = "\n".join([
        json.dumps({"issue_utc": "2026-12-31T12:00:00Z", "generated_utc": "2026-12-31T11:55:00Z", "v": 1}),
        json.dumps({"issue_utc": "2026-12-31T12:10:00Z", "generated_utc": "2026-12-31T12:05:00Z", "v": 2}),
        json.dumps({"issue_utc": "2026-12-31T12:20:00Z", "generated_utc": "2026-12-31T12:15:00Z", "v": 3}),
    ])
    new_rec = {"issue_utc": "2026-12-31T12:30:00Z", "generated_utc": "2026-12-31T12:25:00Z", "v": 4}
    lines, appended = rc.merge_log_records(local, remote, new_rec)
    assert appended is True
    issues = [json.loads(ln)["issue_utc"] for ln in lines]
    assert issues == [
        "2026-12-31T12:00:00Z",
        "2026-12-31T12:10:00Z",
        "2026-12-31T12:20:00Z",
        "2026-12-31T12:30:00Z",
    ]
    # Re-running with an issue already present in remote must not duplicate
    lines2, appended2 = rc.merge_log_records(local, remote, {"issue_utc": "2026-12-31T12:20:00Z", "v": 99})
    assert appended2 is False
    assert len(lines2) == 3


def test_prev_generated_age_min():
    now = dt.datetime(2026, 12, 31, 12, 30, tzinfo=dt.timezone.utc)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "coast_rain.json"
        assert rc.prev_generated_age_min(p, now) is None
        p.write_text(json.dumps({"generated_utc": "2026-12-31T12:20:00Z"}), encoding="utf-8")
        assert abs(rc.prev_generated_age_min(p, now) - 10.0) < 1e-6
        p.write_text(json.dumps({"generated_utc": "2026-12-31T12:00:00Z"}), encoding="utf-8")
        assert abs(rc.prev_generated_age_min(p, now) - 30.0) < 1e-6


if __name__ == "__main__":
    test_grid_metadata()
    test_model_feats_fractional_interpolation()
    test_scalars_shape_and_wind_sign()
    test_log_dedup()
    test_merge_remote_log_preserves_intermediate_runs()
    test_prev_generated_age_min()
    print("All coast_rain live tests passed.")
