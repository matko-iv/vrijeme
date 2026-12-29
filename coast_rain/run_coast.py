"""Live 0-6 h coastal rain map forecast (coast_net_2026) + 48 h coast baseline
+ prospective verification logger.

Usage:
    python coast_rain/run_coast.py
    python coast_rain/run_coast.py --model coast_rain/coast_net_2026_fp16.onnx --no-log

Fetches:
  1. The last 2 hours of DHMZ Uljenje (HR/hrulj) ODIM PVOL scans from EUMETSAT's
     anonymous openradar-24h S3 bucket, projecting all sweeps to the exact
     120x120 4 km AEQD MAX grid used in training.
  2. Live hourly precipitation from 8 Open-Meteo NWP models on the exact 3x3
     coast-box grid + 700 hPa wind and CAPE at Budva.
  3. Live 48 h 8-model precipitation at the 6 coastal towns for the logistic
     3-hour baseline (same calibration as preview_48h.html).
  4. Current Budva v8 forecast from docs/forecast_data/forecast_48h.json (if
     present) so Budva can be compared head-to-head in the UI and log.

Writes:
  - docs/forecast_data/coast_rain.json       (latest forecast for docs/primorje.html)
  - docs/forecast_data/coast_rain_log.jsonl  (append-only log for post-storm scoring)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import math
import os
import re
import sys
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import h5py
import numpy as np
import requests

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
GRID_PATH = HERE / "grid.json"
DEFAULT_MODEL_PATH = HERE / "coast_net_2026_fp16.onnx"
DEFAULT_MODEL_URL = (
    "https://github.com/matko-iv/vrijeme/releases/download/"
    "coast-net-2026-v1/coast_net_2026_fp16.onnx"
)
OUT_JSON = REPO / "docs" / "forecast_data" / "coast_rain.json"
OUT_LOG = REPO / "docs" / "forecast_data" / "coast_rain_log.jsonl"
BUDVA_V8_JSON = REPO / "docs" / "forecast_data" / "forecast_48h.json"

# Mirror live JSON + log to Cloudflare R2 (same bucket as budva-radar) for
# instant updates without waiting on GitHub Pages rebuilds / 10-min CDN cache.
R2_BUCKET = os.environ.get("R2_BUCKET", "skala-data")
R2_PUBLIC_BASE = os.environ.get(
    "R2_PUBLIC_BASE", "https://pub-3d539da10a4c4aa8a3f0048f8dcb067c.r2.dev"
)
R2_CACHE_CONTROL = "public, max-age=15"
R2_JSON_KEY = "coast_rain.json"
R2_LOG_KEY = "coast_rain_log.jsonl"
GIT_SYNC_INTERVAL_MIN = 25.0

LAGS = [1, 2, 3, 4, 6, 9, 12]  # 10-minute slots before issue_utc
LEADS = 6
G = 120
BOX = 32
R0, C0 = 58, 70
WET = 0.2
MAX_RADAR_AGE_MIN = 40
MAX_LOG_LINES = 2500

OPENMETEO_URL = "https://api.open-meteo.com/v1/forecast"
MODELS = [
    "ecmwf_ifs025",
    "gfs_seamless",
    "icon_seamless",
    "ukmo_seamless",
    "meteofrance_seamless",
    "dmi_seamless",
    "knmi_seamless",
    "italia_meteo_arpae_icon_2i",
]
AUX_VARS = [
    f"{v}_{m}"
    for m in ("gfs_seamless", "icon_seamless")
    for v in ("wind_speed_700hPa", "wind_direction_700hPa", "cape")
]

# Same logistic calibration as preview_48h.html (fitted to 2025-2026 radar, 3h blocks)
FIT_3H = [
    [-3.7202, 5.0801, -0.8543, 0.5719],
    [-3.6221, 4.9641, -1.2387, 0.7014],
    [-3.6110, 4.7047, -1.5787, 0.7795],
]
FIT_3H_AT = [3.0, 27.0, 51.0]

S3_LIVE = "https://s3.r1.cloud.eumetsat.int/openradar-24h"
S3_ARCHIVE_FMT = "https://s3.r1.cloud.eumetsat.int/openradar-archive-{ym}"
USER_AGENT = "vrijeme-coast-rain/1.0 (https://github.com/matko-iv/vrijeme)"
D0_UTC = dt.datetime(2023, 5, 23, 0, 0, tzinfo=dt.timezone.utc)
TZ_LOCAL = ZoneInfo("Europe/Podgorica")
_TS_RE = re.compile(r"@(\d{8}T\d{4})@")

# Precomputed subgrid geometry for PVOL -> 120x120 4 km MAX projection
_PVOL_GEOM: tuple | None = None


def _pvol_geom(sub: int = 4):
    global _PVOL_GEOM
    if _PVOL_GEOM is None:
        S = G * sub
        step = 4000.0 / sub
        xs = (np.arange(S, dtype=np.float32) + 0.5 - S / 2.0) * step
        ys = (S / 2.0 - np.arange(S, dtype=np.float32) - 0.5) * step
        xx, yy = np.meshgrid(xs, ys)
        s_ground = np.hypot(xx, yy)
        # +0.5 deg matches ODIM ray centers (validated r=0.968 against DHMZ MAX)
        az_deg = (np.degrees(np.arctan2(xx, yy)) + 0.5 + 360.0) % 360.0
        ka = np.float32(8494700.0)
        tan_phi = np.tan(s_ground / ka)
        _PVOL_GEOM = (sub, S, s_ground, az_deg, ka, tan_phi)
    return _PVOL_GEOM


def pvol_to_frame(raw_bytes: bytes, rhohv_min: float = 0.75, min_gate_dbz: float = 5.0) -> np.ndarray:
    """Project an ODIM hrulj PVOL HDF5 volume to the 120x120 uint8 MAX grid."""
    sub, S, s_ground, az_deg, ka, tan_phi = _pvol_geom(4)
    col_max = np.full((S, S), -999.0, dtype=np.float32)

    with h5py.File(io.BytesIO(raw_bytes), "r") as f:
        for k in sorted(k for k in f.keys() if k.startswith("dataset")):
            ds = f[k]
            dw = ds["where"].attrs
            el = float(np.radians(float(dw["elangle"])))
            nbins = int(dw["nbins"])
            nrays = int(dw["nrays"])
            rscale = float(dw["rscale"])
            rstart = float(dw.get("rstart", 0.0)) * 1000.0

            dbz = None
            rhohv = None
            for dk in ds.keys():
                if not dk.startswith("data"):
                    continue
                q = ds[dk]["what"].attrs["quantity"]
                q = q.decode() if isinstance(q, bytes) else str(q)
                if q in ("DBZH", "RHOHV"):
                    a = ds[dk]["what"].attrs
                    arr = ds[dk]["data"][:].astype(np.float32)
                    bad = (arr == float(a["nodata"])) | (arr == float(a["undetect"]))
                    val = arr * float(a["gain"]) + float(a["offset"])
                    val[bad] = np.nan
                    if q == "DBZH":
                        dbz = val
                    else:
                        rhohv = val
            if dbz is None:
                continue
            if rhohv_min > 0 and rhohv is not None and rhohv.shape == dbz.shape:
                dbz = np.where((~np.isnan(rhohv)) & (rhohv < rhohv_min), np.nan, dbz)

            slant = ka * tan_phi / (math.cos(el) - tan_phi * math.sin(el))
            bin_idx = np.floor((slant - rstart) / rscale).astype(np.int32)
            ray_idx = np.floor(az_deg / (360.0 / nrays)).astype(np.int32) % nrays
            ok = (bin_idx >= 0) & (bin_idx < nbins) & (s_ground <= 240000.0)
            sampled = np.full((S, S), np.nan, dtype=np.float32)
            sampled[ok] = dbz[ray_idx[ok], bin_idx[ok]]
            if min_gate_dbz > -90.0:
                sampled = np.where(sampled >= min_gate_dbz, sampled, np.nan)
            valid = np.isfinite(sampled)
            col_max = np.where(valid & (sampled > col_max), sampled, col_max)

    z_sub = np.where(
        col_max > -900.0, 10.0 ** (np.minimum(col_max, 55.0) / 10.0), 0.0
    ).astype(np.float32)
    z_cell = z_sub.reshape(G, sub, G, sub).mean(axis=(1, 3))
    v = 10.0 * np.log10(np.maximum(z_cell, 1e-4))
    return np.where(v < 5.0, 0, np.clip(np.round((v + 32.0) * 2.0), 1, 254)).astype(np.uint8)


def _http_get(session: requests.Session, url: str, params=None, timeout: int = 30, attempts: int = 4) -> requests.Response:
    last_err = None
    for i in range(attempts):
        try:
            r = session.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
            if r.status_code == 429 or r.status_code >= 500:
                wait = min(30, 3 * (2 ** i))
                print(f"  HTTP {r.status_code} on {url[:70]}, retry in {wait}s", file=sys.stderr, flush=True)
                time.sleep(wait)
                last_err = RuntimeError(f"HTTP {r.status_code}")
                continue
            r.raise_for_status()
            return r
        except Exception as e:
            last_err = e
            if i + 1 < attempts:
                time.sleep(min(20, 2 * (i + 1)))
    raise RuntimeError(f"GET failed for {url}: {last_err}")


def _parse_key_time(key: str) -> dt.datetime | None:
    m = _TS_RE.search(key)
    if not m:
        return None
    return dt.datetime.strptime(m.group(1), "%Y%m%dT%H%M").replace(tzinfo=dt.timezone.utc)


def _list_hrulj_keys(session: requests.Session, now_utc: dt.datetime) -> list[tuple[dt.datetime, str]]:
    """List recent hrulj PVOL (timestamp, full_url) from EUMETSAT openradar-24h."""
    found: dict[dt.datetime, str] = {}
    dates = sorted({(now_utc - dt.timedelta(hours=4)).date(), now_utc.date()})
    for d in dates:
        prefix = f"{d:%Y/%m/%d}/HR/hrulj/PVOL/"
        buckets = [S3_LIVE, S3_ARCHIVE_FMT.format(ym=f"{d:%Y%m}")]
        for base in buckets:
            try:
                r = _http_get(
                    session,
                    base,
                    params={"list-type": 2, "prefix": prefix, "max-keys": 1000},
                    timeout=20,
                    attempts=2,
                )
                root = ET.fromstring(r.content)
                ns = root.tag.split("}")[0] + "}" if root.tag.startswith("{") else ""
                keys = [el.text for el in root.iter(f"{ns}Key") if el.text and el.text.endswith(".h5")]
                for k in keys:
                    ts = _parse_key_time(k)
                    if ts is not None and ts not in found:
                        found[ts] = f"{base}/{urllib.parse.quote(k)}"
                if keys:
                    break
            except Exception as e:
                print(f"  S3 list failed ({base} {prefix}): {e}", file=sys.stderr, flush=True)
    return sorted(found.items(), key=lambda item: item[0])


def fetch_radar_lags(now_utc: dt.datetime) -> dict:
    """Fetch the 7 lag frames for coast_net_2026.

    Returns dict with keys: frames (7,120,120) uint8, have (7,) float32,
    issue_utc, latest_radar_utc, radar_ok, lags_present, lag_times_utc.
    """
    session = requests.Session()
    frames = np.zeros((len(LAGS), G, G), dtype=np.uint8)
    have = np.zeros(len(LAGS), dtype=np.float32)
    lag_times: list[str | None] = [None] * len(LAGS)

    # Default issue_utc rounded to nearest 10 min when radar is unavailable
    fallback_issue = now_utc.replace(minute=(now_utc.minute // 10) * 10, second=0, microsecond=0)
    items = _list_hrulj_keys(session, now_utc)
    if not items:
        return {
            "frames": frames,
            "have": have,
            "issue_utc": fallback_issue,
            "latest_radar_utc": None,
            "radar_ok": False,
            "lags_present": 0,
            "lag_times_utc": lag_times,
        }

    latest_ts, _ = items[-1]
    age_min = (now_utc - latest_ts).total_seconds() / 60.0
    if age_min > MAX_RADAR_AGE_MIN:
        print(f"  Warning: latest Uljenje scan is {age_min:.1f} min old ({latest_ts.isoformat()})", file=sys.stderr)
        return {
            "frames": frames,
            "have": have,
            "issue_utc": fallback_issue,
            "latest_radar_utc": latest_ts,
            "radar_ok": False,
            "lags_present": 0,
            "lag_times_utc": lag_times,
        }

    # Issue time is 10 minutes after the newest scan (matching training LAGS[0] == 1)
    issue_utc = latest_ts + dt.timedelta(minutes=10)

    # Match each lag slot to the closest available scan within +-5 minutes
    selected: list[tuple[int, dt.datetime, str]] = []
    for idx, lag in enumerate(LAGS):
        target = issue_utc - dt.timedelta(minutes=10 * lag)
        best = min(items, key=lambda it: abs((it[0] - target).total_seconds()))
        if abs((best[0] - target).total_seconds()) <= 5 * 60:
            selected.append((idx, best[0], best[1]))

    def _download_one(task: tuple[int, dt.datetime, str]):
        idx, ts, url = task
        s = requests.Session()
        raw = _http_get(s, url, timeout=30, attempts=3).content
        if len(raw) < 10000 or raw[:4] != b"\x89HDF":
            raise ValueError(f"Invalid HDF5 ({len(raw)} B) at {ts}")
        return idx, ts, pvol_to_frame(raw)

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_download_one, t) for t in selected]
        for fut in futs:
            try:
                idx, ts, arr = fut.result()
                frames[idx] = arr
                have[idx] = 1.0
                lag_times[idx] = ts.strftime("%Y-%m-%dT%H:%M:%SZ")
            except Exception as e:
                print(f"  Radar lag fetch failed: {e}", file=sys.stderr, flush=True)

    lags_present = int(have.sum())
    radar_ok = bool(have[0] > 0.5 and lags_present >= 3)
    if not radar_ok:
        frames[:] = 0
        have[:] = 0.0
    return {
        "frames": frames,
        "have": have,
        "issue_utc": issue_utc,
        "latest_radar_utc": latest_ts,
        "radar_ok": radar_ok,
        "lags_present": lags_present,
        "lag_times_utc": lag_times,
    }


def _parse_om_times(times: list[str]) -> dict[dt.datetime, int]:
    return {
        dt.datetime.strptime(s, "%Y-%m-%dT%H:%M").replace(tzinfo=dt.timezone.utc): i
        for i, s in enumerate(times)
    }


def fetch_nwp(grid: dict) -> dict:
    """Fetch 3x3 coast-box precipitation, Budva 700 hPa aux, and 6-town 48 h precipitation."""
    session = requests.Session()

    # 1. 3x3 grid for coast_net_2026
    r_3x3 = _http_get(
        session,
        OPENMETEO_URL,
        params={
            "latitude": ",".join(f"{x:.4f}" for x in grid["query_3x3_lat"]),
            "longitude": ",".join(f"{x:.4f}" for x in grid["query_3x3_lon"]),
            "hourly": "precipitation",
            "models": ",".join(MODELS),
            "timezone": "UTC",
            "past_days": 1,
            "forecast_days": 2,
        },
        timeout=30,
    ).json()
    if isinstance(r_3x3, dict):
        r_3x3 = [r_3x3]

    # 2. Budva 700 hPa wind + CAPE
    r_aux = _http_get(
        session,
        OPENMETEO_URL,
        params={
            "latitude": 42.286,
            "longitude": 18.84,
            "hourly": "wind_speed_700hPa,wind_direction_700hPa,cape",
            "models": "gfs_seamless,icon_seamless",
            "wind_speed_unit": "ms",
            "timezone": "UTC",
            "past_days": 1,
            "forecast_days": 2,
        },
        timeout=30,
    ).json()

    # 3. 6 towns for 48 h 3-hour logistic baseline + per-town NWP reference
    towns = grid["towns"]
    r_towns = _http_get(
        session,
        OPENMETEO_URL,
        params={
            "latitude": ",".join(f"{t['lat']:.4f}" for t in towns),
            "longitude": ",".join(f"{t['lon']:.4f}" for t in towns),
            "hourly": "precipitation",
            "models": ",".join(MODELS),
            "timezone": "UTC",
            "past_days": 1,
            "forecast_days": 4,
        },
        timeout=30,
    ).json()
    if isinstance(r_towns, dict):
        r_towns = [r_towns]

    return {"grid_3x3": r_3x3, "aux": r_aux, "towns": r_towns}


def build_model_feats(grid_3x3: list[dict], issue_utc: dt.datetime) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build exact (1, 6, 13, 3, 3) model_feats tensor matching train_coast.py.

    Open-Meteo hourly timestamp T covers [T-1h, T). So rain during [t, t+1h) for
    t = H + f (0 <= f < 1) is (1 - f) * val(H+1) + f * val(H+2).
    """
    h0 = issue_utc.replace(minute=0, second=0, microsecond=0)
    frac = (issue_utc - h0).total_seconds() / 3600.0

    # x shape: (8 hours k=-1..6, 8 models, 9 points)
    x = np.full((LEADS + 2, len(MODELS), 9), np.nan, dtype=np.float32)
    present_models = set()

    for p_idx, loc in enumerate(grid_3x3):
        hourly = loc["hourly"]
        tmap = _parse_om_times(hourly["time"])
        for m_idx, name in enumerate(MODELS):
            arr = hourly.get(f"precipitation_{name}")
            if not arr:
                continue
            for ki, k in enumerate(range(-1, LEADS + 1)):
                t1 = h0 + dt.timedelta(hours=k + 1)
                t2 = h0 + dt.timedelta(hours=k + 2)
                i1, i2 = tmap.get(t1), tmap.get(t2)
                v1 = arr[i1] if i1 is not None else None
                v2 = arr[i2] if i2 is not None else None
                if v1 is not None and v2 is not None:
                    val = (1.0 - frac) * float(v1) + frac * float(v2)
                elif v1 is not None:
                    val = float(v1)
                elif v2 is not None:
                    val = float(v2)
                else:
                    continue
                x[ki, m_idx, p_idx] = max(0.0, val)
                present_models.add(name)

    x = x.reshape(1, LEADS + 2, len(MODELS), 3, 3)
    with np.errstate(all="ignore"):
        mean = np.nanmean(x, axis=2, keepdims=True)
        mx = np.nanmax(x, axis=2, keepdims=True)
        fw = np.nanmean(np.where(np.isfinite(x), x >= WET, np.nan), axis=2, keepdims=True)
    y = np.where(np.isfinite(x), x, mean)
    z0 = lambda a: np.nan_to_num(a, nan=0.0)
    mf = np.concatenate(
        [
            np.log1p(z0(y[:, 1:-1])),
            np.log1p(z0(mean[:, 1:-1])),
            np.log1p(z0(mx[:, 1:-1])),
            z0(fw[:, 1:-1]),
            np.log1p(z0(mean[:, :-2])),
            np.log1p(z0(mean[:, 2:])),
        ],
        axis=2,
    ).astype(np.float32)
    mean_6h = np.nan_to_num(mean[0, 1:-1, 0], nan=0.0)  # (6, 3, 3)
    return mf, sorted(present_models), mean_6h


def build_scalars(aux_json: dict, issue_utc: dt.datetime) -> np.ndarray:
    """Build exact (1, 10) scalars tensor matching train_coast.py."""
    hourly = aux_json["hourly"]
    tmap = _parse_om_times(hourly["time"])
    # Training uses aux[t // 2 + 1], which is floor(issue_utc, 1h) + 1h
    t_aux = issue_utc.replace(minute=0, second=0, microsecond=0) + dt.timedelta(hours=1)
    idx = tmap.get(t_aux)
    a = np.full(len(AUX_VARS), np.nan, dtype=np.float32)
    if idx is not None:
        for i, name in enumerate(AUX_VARS):
            vals = hourly.get(name)
            if vals and idx < len(vals) and vals[idx] is not None:
                a[i] = float(vals[idx])

    out = []
    for g in (0, 3):
        s, d, c = a[g], np.radians(a[g + 1]), a[g + 2]
        out += [
            -s * np.sin(d) / 14.0,
            -s * np.cos(d) / 14.0,
            np.sqrt(max(float(c), 0.0)) / 30.0 if np.isfinite(c) else np.nan,
        ]

    sec_of_day = issue_utc.hour * 3600 + issue_utc.minute * 60 + issue_utc.second
    h_ang = (sec_of_day / 86400.0) * 2.0 * math.pi
    days_since_d0 = (issue_utc - D0_UTC).total_seconds() / 86400.0
    y_ang = ((days_since_d0 + 142.0) / 365.25) * 2.0 * math.pi
    out += [math.sin(h_ang), math.cos(h_ang), math.sin(y_ang), math.cos(y_ang)]
    return np.nan_to_num(np.array([out], dtype=np.float32), nan=0.0)


def _chance_3h(share: float, mm: float, lead_h: float) -> float:
    ps = [
        1.0 / (1.0 + math.exp(-(w[0] + w[1] * share + w[2] * share * share + w[3] * math.log1p(mm))))
        for w in FIT_3H
    ]
    if lead_h <= FIT_3H_AT[0]:
        return ps[0]
    if lead_h >= FIT_3H_AT[2]:
        return ps[2]
    i = 0 if lead_h < FIT_3H_AT[1] else 1
    f = (lead_h - FIT_3H_AT[i]) / (FIT_3H_AT[i + 1] - FIT_3H_AT[i])
    return ps[i] * (1.0 - f) + ps[i + 1] * f


def build_town_summaries(
    grid: dict,
    prob: np.ndarray,
    nwp_towns: list[dict],
    issue_utc: dt.datetime,
    budva_v8: dict | None,
) -> tuple[list[dict], list[dict]]:
    """Build 0-6 h per-town metrics and 48 h 3-hour logistic baseline blocks."""
    h0 = issue_utc.replace(minute=0, second=0, microsecond=0)
    frac = (issue_utc - h0).total_seconds() / 3600.0

    # Index Budva v8 hourly forecast by UTC hour start
    v8_by_utc: dict[dt.datetime, dict] = {}
    if budva_v8 and "hourly_forecast" in budva_v8:
        for row in budva_v8["hourly_forecast"]:
            try:
                loc_dt = dt.datetime.fromisoformat(row["datetime"]).replace(tzinfo=TZ_LOCAL)
                utc_dt = loc_dt.astimezone(dt.timezone.utc)
                v8_by_utc[utc_dt] = row
            except Exception:
                continue

    towns_out = []
    for idx, t in enumerate(grid["towns"]):
        hourly = nwp_towns[idx]["hourly"]
        tmap = _parse_om_times(hourly["time"])
        r, c = t["row"], t["col"]
        rows_6h = []
        for k in range(LEADS):
            start_utc = issue_utc + dt.timedelta(hours=k)
            end_utc = start_utc + dt.timedelta(hours=1)
            # NWP raw values at this town for hour [start_utc, end_utc)
            vals = []
            for m_name in MODELS:
                arr = hourly.get(f"precipitation_{m_name}")
                if not arr:
                    continue
                i1 = tmap.get(h0 + dt.timedelta(hours=k + 1))
                i2 = tmap.get(h0 + dt.timedelta(hours=k + 2))
                v1 = arr[i1] if i1 is not None else None
                v2 = arr[i2] if i2 is not None else None
                if v1 is not None and v2 is not None:
                    vals.append(max(0.0, (1.0 - frac) * float(v1) + frac * float(v2)))
                elif v1 is not None:
                    vals.append(max(0.0, float(v1)))

            entry = {
                "lead_h": k + 1,
                "start_utc": start_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end_utc": end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "wet_pct": int(round(float(prob[0, k, 0, r, c]) * 100)),
                "heavy_pct": int(round(float(prob[0, k, 1, r, c]) * 100)),
                "nwp_mean_mm": round(float(np.mean(vals)), 2) if vals else None,
                "nwp_models_wet": sum(1 for v in vals if v >= WET),
                "nwp_models_total": len(vals),
            }
            if t["name"] == "Budva":
                # Match closest clock-hour in Budva v8
                nearest_h = (start_utc + dt.timedelta(minutes=30)).replace(minute=0, second=0, microsecond=0)
                v8 = v8_by_utc.get(nearest_h)
                if v8 is not None:
                    pop = v8.get("precipitation_pop")
                    entry["budva_v8_pop_pct"] = int(round(float(pop) * 100)) if pop is not None else None
                    entry["budva_v8_mm"] = round(float(v8["precipitation"]), 2) if v8.get("precipitation") is not None else None
                    entry["budva_v8_rain_signal"] = bool(v8.get("rain_signal"))
            rows_6h.append(entry)

        towns_out.append({
            "name": t["name"],
            "lat": t["lat"],
            "lon": t["lon"],
            "row": r,
            "col": c,
            "hourly_6h": rows_6h,
        })

    # 48 h 3-hour blocks aligned to Europe/Podgorica local 3-hour boundaries (same as preview_48h.html)
    now_local = issue_utc.astimezone(TZ_LOCAL).replace(minute=0, second=0, microsecond=0)
    first_local = now_local - dt.timedelta(hours=now_local.hour % 3)
    blocks_48h = []
    cur = first_local
    end_limit = issue_utc + dt.timedelta(hours=48)
    while cur.astimezone(dt.timezone.utc) < end_limit:
        nxt = cur + dt.timedelta(hours=1)
        while nxt.hour % 3 != 0:
            nxt += dt.timedelta(hours=1)
        s_utc = cur.astimezone(dt.timezone.utc)
        e_utc = nxt.astimezone(dt.timezone.utc)
        mid_lead = max(0.0, ((s_utc + (e_utc - s_utc) / 2) - issue_utc).total_seconds() / 3600.0)

        town_cells = []
        for idx, t in enumerate(grid["towns"]):
            hourly = nwp_towns[idx]["hourly"]
            tmap = _parse_om_times(hourly["time"])
            sums = []
            for m_name in MODELS:
                arr = hourly.get(f"precipitation_{m_name}")
                if not arr:
                    continue
                total = 0.0
                ok = True
                tt = s_utc + dt.timedelta(hours=1)
                while tt <= e_utc:
                    ii = tmap.get(tt)
                    val = arr[ii] if ii is not None else None
                    if val is None:
                        ok = False
                        break
                    total += max(0.0, float(val))
                    tt += dt.timedelta(hours=1)
                if ok:
                    sums.append(total)
            if len(sums) < 3:
                town_cells.append(None)
            else:
                mm = float(np.mean(sums))
                share = sum(1 for v in sums if v >= WET - 1e-6) / len(sums)
                town_cells.append({
                    "pct": int(round(_chance_3h(share, mm, mid_lead) * 100)),
                    "mm": round(mm, 1),
                    "models_wet": sum(1 for v in sums if v >= WET - 1e-6),
                    "models_total": len(sums),
                })

        blocks_48h.append({
            "start_utc": s_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_utc": e_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "start_local": cur.strftime("%Y-%m-%dT%H:%M"),
            "end_local": nxt.strftime("%Y-%m-%dT%H:%M"),
            "towns": town_cells,
        })
        cur = nxt

    return towns_out, blocks_48h


def ensure_model(path: Path, url: str) -> Path:
    if path.is_file() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading model from {url} ...", flush=True)
    r = _http_get(requests.Session(), url, timeout=120, attempts=3)
    tmp = path.with_suffix(".onnx.tmp")
    tmp.write_bytes(r.content)
    os.replace(tmp, path)
    print(f"Saved {path} ({path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return path


def r2_configured() -> bool:
    return bool(
        os.environ.get("R2_ACCOUNT_ID")
        and os.environ.get("R2_ACCESS_KEY_ID")
        and os.environ.get("R2_SECRET_ACCESS_KEY")
    )


def _r2_client():
    import boto3  # lazy: only needed when R2 credentials are set

    acct = os.environ["R2_ACCOUNT_ID"]
    return boto3.client(
        "s3",
        endpoint_url=f"https://{acct}.r2.cloudflarestorage.com",
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        region_name="auto",
    )


def r2_download_text(s3, key: str) -> str:
    try:
        obj = s3.get_object(Bucket=R2_BUCKET, Key=key)
        return obj["Body"].read().decode("utf-8")
    except Exception as e:
        code = getattr(e, "response", {}).get("Error", {}).get("Code")
        if code not in ("NoSuchKey", "404"):
            print(f"[coast_rain] R2 download {key} skipped ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
        return ""


def r2_upload_file(s3, path: Path, key: str, content_type: str) -> bool:
    try:
        s3.upload_file(
            str(path),
            R2_BUCKET,
            key,
            ExtraArgs={"ContentType": content_type, "CacheControl": R2_CACHE_CONTROL},
        )
        return True
    except Exception as e:
        print(f"[coast_rain] R2 upload {key} failed ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
        return False


def prev_generated_age_min(out_path: Path, now_utc: dt.datetime) -> float | None:
    """Age in minutes of the existing output JSON's generated_utc (None if missing/unparseable)."""
    if not out_path.is_file():
        return None
    try:
        data = json.loads(out_path.read_text(encoding="utf-8"))
        gen = data.get("generated_utc")
        if not gen:
            return None
        prev_dt = dt.datetime.fromisoformat(gen.replace("Z", "+00:00"))
        if prev_dt.tzinfo is None:
            prev_dt = prev_dt.replace(tzinfo=dt.timezone.utc)
        return (now_utc - prev_dt).total_seconds() / 60.0
    except Exception:
        return None


def merge_log_records(
    local_text: str,
    remote_text: str,
    new_record: dict | None,
    max_lines: int = MAX_LOG_LINES,
) -> tuple[list[str], bool]:
    """Merge local and remote JSONL logs by issue_utc, appending new_record if unseen."""
    by_issue: dict[str, dict] = {}
    extras: list[str] = []
    for blob in (local_text, remote_text):
        if not blob:
            continue
        for ln in blob.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                rec = json.loads(ln)
                issue = rec.get("issue_utc")
                if issue:
                    prev = by_issue.get(issue)
                    if prev is None or str(rec.get("generated_utc", "")) > str(prev.get("generated_utc", "")):
                        by_issue[issue] = rec
                else:
                    extras.append(ln)
            except Exception:
                extras.append(ln)

    appended = False
    if new_record is not None:
        issue = new_record.get("issue_utc")
        if issue:
            if issue not in by_issue:
                by_issue[issue] = new_record
                appended = True
        else:
            extras.append(json.dumps(new_record, separators=(",", ":")))
            appended = True

    ordered = [
        json.dumps(rec, separators=(",", ":"))
        for _, rec in sorted(by_issue.items(), key=lambda kv: (kv[0], str(kv[1].get("generated_utc", ""))))
    ]
    lines = extras + ordered
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    return lines, appended


def append_log(log_path: Path, record: dict, remote_text: str = "") -> bool:
    """Append one verification record (merging any remote log) if its issue_utc is not yet present."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    local_text = log_path.read_text(encoding="utf-8") if log_path.is_file() else ""
    lines, appended = merge_log_records(local_text, remote_text, record, max_lines=MAX_LOG_LINES)
    log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return appended


def main() -> int:
    ap = argparse.ArgumentParser(description="Run live coast_net_2026 forecast and log for verification.")
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    ap.add_argument("--model-url", default=os.environ.get("COAST_MODEL_URL", DEFAULT_MODEL_URL))
    ap.add_argument("--out", type=Path, default=OUT_JSON)
    ap.add_argument("--log", type=Path, default=OUT_LOG)
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--no-r2", action="store_true")
    ap.add_argument("--r2-flag", type=Path, default=None, help="Write file when R2 publish succeeds")
    ap.add_argument("--git-sync-flag", type=Path, default=None, help="Write file when git commit/push is needed")
    args = ap.parse_args()

    t0 = time.time()
    grid = json.loads(GRID_PATH.read_text(encoding="utf-8"))
    model_path = ensure_model(args.model, args.model_url)
    model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]

    now_utc = dt.datetime.now(dt.timezone.utc)
    prev_age_min = prev_generated_age_min(args.out, now_utc)
    print(f"[coast_rain] Starting run at {now_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}", flush=True)

    radar = fetch_radar_lags(now_utc)
    issue_utc = radar["issue_utc"]
    print(
        f"[coast_rain] Radar ok={radar['radar_ok']} lags={radar['lags_present']}/7 "
        f"latest={radar['latest_radar_utc']} issue={issue_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}",
        flush=True,
    )

    nwp = fetch_nwp(grid)
    mf, present_models, mean_3x3 = build_model_feats(nwp["grid_3x3"], issue_utc)
    sc = build_scalars(nwp["aux"], issue_utc)
    print(f"[coast_rain] NWP models present: {len(present_models)}/8 ({', '.join(present_models)})", flush=True)

    import onnxruntime as ort

    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    prob = sess.run(
        None,
        {
            "x": radar["frames"][None],
            "h": radar["have"][None],
            "mf": mf,
            "sc": sc,
        },
    )[0]  # (1, 6, 2, 32, 32)
    print(f"[coast_rain] ONNX inference complete in {time.time() - t0:.1f}s total", flush=True)

    budva_v8 = None
    if BUDVA_V8_JSON.is_file():
        try:
            budva_v8 = json.loads(BUDVA_V8_JSON.read_text(encoding="utf-8"))
        except Exception:
            budva_v8 = None

    towns_out, blocks_48h = build_town_summaries(grid, prob, nwp["towns"], issue_utc, budva_v8)

    # Current radar box in integer dBZ (0 = below 5 dBZ / dry)
    now_box_u8 = radar["frames"][0, R0:R0 + BOX, C0:C0 + BOX]
    now_box_dbz = np.where(now_box_u8 > 0, np.round(now_box_u8.astype(np.float32) / 2.0 - 32.0), 0).astype(int)

    hours_out = []
    for k in range(LEADS):
        s_utc = issue_utc + dt.timedelta(hours=k)
        e_utc = s_utc + dt.timedelta(hours=1)
        hours_out.append({
            "lead_h": k + 1,
            "start_utc": s_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "end_utc": e_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "wet_pct": np.round(prob[0, k, 0] * 100).astype(int).tolist(),
            "heavy_pct": np.round(prob[0, k, 1] * 100).astype(int).tolist(),
        })

    payload = {
        "schema_version": 1,
        "model": "coast_net_2026",
        "model_sha256": model_sha,
        "generated_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "issue_utc": issue_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "latest_radar_utc": (
            radar["latest_radar_utc"].strftime("%Y-%m-%dT%H:%M:%SZ")
            if radar["latest_radar_utc"] else None
        ),
        "radar_ok": radar["radar_ok"],
        "radar_lags_present": radar["lags_present"],
        "nwp_models_present": present_models,
        "budva_v8_generated": budva_v8.get("generated") if budva_v8 else None,
        "grid": {
            "box": BOX,
            "corners": grid["corners"],
            "seen": "".join(str(x) for row in grid["seen"] for x in row),
            "coast": "".join(str(x) for row in grid["coast"] for x in row),
            "radar_now_dbz": now_box_dbz.tolist() if radar["radar_ok"] else None,
        },
        "hours": hours_out,
        "towns": towns_out,
        "outlook_48h": blocks_48h,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(".json.tmp")
    tmp_out.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp_out, args.out)
    print(f"[coast_rain] Wrote {args.out} ({args.out.stat().st_size / 1024:.1f} KB)", flush=True)

    s3 = None
    if not args.no_r2 and r2_configured():
        try:
            s3 = _r2_client()
        except Exception as e:
            print(f"[coast_rain] R2 client init failed ({type(e).__name__}: {e})", file=sys.stderr, flush=True)

    if not args.no_log:
        remote_log = r2_download_text(s3, R2_LOG_KEY) if s3 is not None else ""
        coast_mask = np.array(grid["coast"], dtype=bool)
        log_record = {
            "issue_utc": payload["issue_utc"],
            "generated_utc": payload["generated_utc"],
            "latest_radar_utc": payload["latest_radar_utc"],
            "radar_ok": payload["radar_ok"],
            "lags": payload["radar_lags_present"],
            "nwp_n": len(present_models),
            "coast_mean_wet_pct": [int(round(float(prob[0, k, 0, coast_mask].mean()) * 100)) for k in range(LEADS)],
            "coast_max_wet_pct": [int(round(float(prob[0, k, 0, coast_mask].max()) * 100)) for k in range(LEADS)],
            "radar_now_towns_dbz": {t["name"]: int(now_box_dbz[t["row"], t["col"]]) for t in grid["towns"]} if radar["radar_ok"] else None,
            "towns": {
                t["name"]: {
                    "wet_pct": [h["wet_pct"] for h in t["hourly_6h"]],
                    "heavy_pct": [h["heavy_pct"] for h in t["hourly_6h"]],
                    "nwp_mm": [h["nwp_mean_mm"] for h in t["hourly_6h"]],
                    "nwp_wet": [h["nwp_models_wet"] for h in t["hourly_6h"]],
                    **(
                        {
                            "v8_pop": [h.get("budva_v8_pop_pct") for h in t["hourly_6h"]],
                            "v8_mm": [h.get("budva_v8_mm") for h in t["hourly_6h"]],
                        }
                        if t["name"] == "Budva" else {}
                    ),
                }
                for t in towns_out
            },
            "nwp_3x3_mean_mm": [round(float(mean_3x3[k].mean()), 2) for k in range(LEADS)],
        }
        appended = append_log(args.log, log_record, remote_text=remote_log)
        print(f"[coast_rain] Log {'appended' if appended else 'unchanged (same issue_utc)'}: {args.log}", flush=True)

    r2_json_ok = False
    r2_log_ok = args.no_log
    if s3 is not None:
        r2_json_ok = r2_upload_file(s3, args.out, R2_JSON_KEY, "application/json")
        if not args.no_log and args.log.is_file():
            r2_log_ok = r2_upload_file(s3, args.log, R2_LOG_KEY, "application/x-ndjson")
        if r2_json_ok:
            print(f"[coast_rain] R2 published -> {R2_PUBLIC_BASE}/{R2_JSON_KEY}", flush=True)

    r2_all_ok = r2_json_ok and r2_log_ok
    if args.r2_flag and r2_all_ok:
        args.r2_flag.write_text("ok\n", encoding="utf-8")

    need_git_sync = (not r2_all_ok) or (prev_age_min is None) or (prev_age_min >= GIT_SYNC_INTERVAL_MIN)
    if args.git_sync_flag and need_git_sync:
        args.git_sync_flag.write_text(f"r2_ok={r2_all_ok} prev_age_min={prev_age_min}\n", encoding="utf-8")
    age_str = f"{prev_age_min:.1f}m" if prev_age_min is not None else "none"
    print(f"[coast_rain] Git sync needed={need_git_sync} (prev_git_age={age_str}, r2_ok={r2_all_ok})", flush=True)

    for t in towns_out[:4]:
        pcs = ", ".join(f"+{h['lead_h']}h:{h['wet_pct']}%" for h in t["hourly_6h"])
        print(f"  {t['name']:12s}: {pcs}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
