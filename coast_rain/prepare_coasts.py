"""Fetch the weather models, 700 hPa wind, CAPE and terrain for seven other coasts
with mountains behind the sea.  Usage: python coast_rain/prepare_coasts.py coast_rain/coasts.npz

Same layout as models.npz, with one more axis for the coast. The radar for these
coasts comes from the European map and is downloaded on Colab (train_coasts.py).
The data stop on 31 Aug 2025, so nothing from the tuning or test period is used.
Each finished coast is kept in a .part file, so a stopped run continues from there.
All seven use about 3,500 of Open-Meteo's 5,000 free calls per hour (10,000 per day).
"""
import io, os, sys
from functools import lru_cache

import numpy as np
import pandas as pd
import requests
from PIL import Image
from pyproj import Proj

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.dirname(HERE)]
from openmeteo_client import call_weight, get_json, periods
from prepare_models import AUX, MODELS, URL

BOX = 32
# Genoa was tried and dropped: the European radar shows only 15-32 % of the rain there.
COASTS = {"Makarska": (43.35, 16.95), "Velebit": (44.50, 15.10), "Corsica": (42.20, 9.00),
          "Rijeka": (45.35, 14.40), "Friuli": (46.00, 13.20), "Cevennes": (43.80, 4.00), "Nice": (43.85, 7.10)}   # centre of each 128 km box
START, END = "2023-10-01", "2025-08-31"


def lonlat(name, row, col):                # box cell -> lon, lat
    la, lo = COASTS[name]; p = Proj(f"+proj=aeqd +lat_0={la} +lon_0={lo} +ellps=WGS84")
    return p((col + .5 - BOX / 2) * 4000, (BOX / 2 - row - .5) * 4000, inverse=True)


@lru_cache(None)
def tile(x, y, z=10):                      # public terrain tiles, about 110 m per pixel here
    r = requests.get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png", timeout=60); r.raise_for_status()
    a = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB")).astype("f4"); return a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768


def terrain(lat, lon, z=10):               # height at points, sea = 0
    n = 256 * 2 ** z; x = ((np.asarray(lon) + 180) / 360 * n).astype(int); y = ((1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n).astype(int)
    return np.maximum([tile(a // 256, b // 256)[b % 256, a % 256] for a, b in zip(x.tolist(), y.tolist())], 0).astype("f4")


def ask(params, weight):
    j = get_json(URL, dict(params, timezone="UTC"), weight, attempts=70)
    if j is None:
        sys.exit("Open-Meteo gave no answer. Run this again later, the finished coasts are kept.")
    return j


def coast(name, t):
    at = pd.Index(t); rain = np.full((len(t), len(MODELS), 9), np.nan, "f4"); aux = np.full((len(t), len(AUX)), np.nan, "f4")
    q = np.array([1, 3, 5]) * BOX / 6 - .5; R, C = np.meshgrid(q, q, indexing="ij"); r, c = np.meshgrid(np.arange(BOX), np.arange(BOX), indexing="ij")
    lo, la = lonlat(name, R.ravel(), C.ravel()); glo, gla = lonlat(name, r.ravel(), c.ravel()); elev = terrain(gla, glo).reshape(BOX, BOX)
    for a, b in periods(START, END, 6):
        js = ask(dict(latitude=",".join(f"{v:.3f}" for v in la), longitude=",".join(f"{v:.3f}" for v in lo), start_date=a, end_date=b, hourly="precipitation", models=",".join(MODELS)), 9 * call_weight(len(MODELS), a, b))
        for k, j in enumerate(js):
            i = at.get_indexer(pd.to_datetime(j["hourly"]["time"]))
            for m, w in enumerate(MODELS):
                v = j["hourly"].get(f"precipitation_{w}")
                if v:
                    rain[i, m, k] = np.array(v, "f4")
        j = ask(dict(latitude=COASTS[name][0], longitude=COASTS[name][1], start_date=a, end_date=b, hourly="wind_speed_700hPa,wind_direction_700hPa,cape", models="gfs_seamless,icon_seamless", wind_speed_unit="ms"), call_weight(6, a, b))
        i = at.get_indexer(pd.to_datetime(j["hourly"]["time"]))
        for m, w in enumerate(AUX):
            aux[i, m] = np.array(j["hourly"][w], "f4")
    print(name, "mm/year", round(float(np.nanmean(rain) * 8766)), "| models present", np.isfinite(rain).mean((0, 2)).round(2).tolist(), "| wind", np.isfinite(aux).mean().round(2),
          "| highest", int(elev.max()), "m, sea share", round(float((elev <= 0).mean()), 2), flush=True)
    return rain.reshape(len(t), len(MODELS), 3, 3).astype("f2"), aux, elev


if __name__ == "__main__":
    t = pd.date_range(START, END + " 23:00", freq="h"); out = sys.argv[1]; part = {n: f"{os.path.dirname(os.path.abspath(out))}/coast_{n}.part" for n in COASTS}
    for n, f in part.items():
        if not os.path.exists(f):
            r, a, e = coast(n, t)
            with open(f + ".tmp", "wb") as h:
                np.savez_compressed(h, rain=r, aux=a, elev=e)
            os.replace(f + ".tmp", f)
    d = [np.load(f) for f in part.values()]; s = lambda k, x: np.stack([i[k] for i in d], x)
    np.savez_compressed(out, time=t.values.astype("datetime64[h]"), rain=s("rain", 1), aux=s("aux", 1), elev=s("elev", 0), models=MODELS, coasts=list(COASTS), centre=np.array(list(COASTS.values())))
    [i.close() for i in d]; [os.remove(f) for f in part.values()]; print("saved", out)
