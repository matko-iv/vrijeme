"""Fetch hourly model rain, 700 hPa wind, CAPE and terrain for the coast box, plus
the Budva gauge in UTC.  Usage: python coast_rain/prepare_models.py coast_rain/models.npz

The historical-forecast archive joins the first hours of successive runs, so the
models are scored here at their best. All times are UTC.
"""
import os, sys

import numpy as np
import pandas as pd
from pyproj import Proj

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.dirname(HERE)]
from openmeteo_client import call_weight, get_json, periods
from prepare_radar import BOX, COL0, ROW0

URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
MODELS = ["ecmwf_ifs025", "gfs_seamless", "icon_seamless", "ukmo_seamless", "meteofrance_seamless",
          "dmi_seamless", "knmi_seamless", "italia_meteo_arpae_icon_2i"]
AUX = [f"{v}_{m}" for m in ("gfs_seamless", "icon_seamless") for v in ("wind_speed_700hPa", "wind_direction_700hPa", "cape")]
START, END = "2023-05-23", "2026-12-23"
P = Proj("+proj=aeqd +a=6378137 +lat_0=42.89439 +lon_0=17.47829 +rf=298.257224")


def lonlat(row, col):                      # box cell -> lon, lat
    return P((col + COL0 + .5 - 60) * 4000, (60 - row - ROW0 - .5) * 4000, inverse=True)


if __name__ == "__main__":
    t = pd.date_range(START, END + " 23:00", freq="h"); at = pd.Index(t)
    q = (np.array([1, 3, 5]) * BOX / 6 - .5); R, C = np.meshgrid(q, q, indexing="ij"); lo, la = lonlat(R.ravel(), C.ravel())
    rain = np.full((len(t), len(MODELS), 9), np.nan, "f4"); aux = np.full((len(t), len(AUX)), np.nan, "f4")
    for a, b in periods(START, END, 6):
        js = get_json(URL, dict(latitude=",".join(f"{x:.3f}" for x in la), longitude=",".join(f"{x:.3f}" for x in lo), start_date=a, end_date=b,
                                hourly="precipitation", models=",".join(MODELS), timezone="UTC"), 9 * call_weight(len(MODELS), a, b))
        for k, j in enumerate(js):
            i = at.get_indexer(pd.to_datetime(j["hourly"]["time"]))
            for m, name in enumerate(MODELS):
                rain[i, m, k] = np.array(j["hourly"][f"precipitation_{name}"], "f4")
        j = get_json(URL, dict(latitude=42.286, longitude=18.84, start_date=a, end_date=b, hourly="wind_speed_700hPa,wind_direction_700hPa,cape",
                               models="gfs_seamless,icon_seamless", wind_speed_unit="ms", timezone="UTC"), call_weight(6, a, b))
        i = at.get_indexer(pd.to_datetime(j["hourly"]["time"]))
        for m, name in enumerate(AUX):
            aux[i, m] = np.array(j["hourly"][name], "f4")
        print(a, b, "rain present", np.isfinite(rain[i]).mean((0, 2)).round(2).tolist(), flush=True)
    r, c = np.meshgrid(np.arange(BOX), np.arange(BOX), indexing="ij"); glo, gla = lonlat(r.ravel(), c.ravel()); el = []
    for i in range(0, BOX * BOX, 100):
        el += get_json("https://api.open-meteo.com/v1/elevation", dict(latitude=",".join(f"{x:.4f}" for x in gla[i:i + 100]), longitude=",".join(f"{x:.4f}" for x in glo[i:i + 100])), 1)["elevation"]
    o = pd.read_csv(os.path.join(HERE, "..", "wu_data", "merged_observations.csv"), usecols=["datetime", "precip_mm"], parse_dates=["datetime"]).dropna()
    o["u"] = o.datetime.dt.tz_localize("Europe/Podgorica", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC").dt.tz_localize(None)
    g = o.dropna().drop_duplicates("u").set_index("u").precip_mm.reindex(t).values.astype("f4")   # rain in [t, t+1)
    np.savez_compressed(sys.argv[1], time=t.values.astype("datetime64[h]"), rain=rain.reshape(len(t), len(MODELS), 3, 3), aux=aux, models=MODELS, aux_names=AUX,
                        elev=np.array(el, "f4").reshape(BOX, BOX), lat=gla.reshape(BOX, BOX).astype("f4"), lon=glo.reshape(BOX, BOX).astype("f4"), gauge=g)
    print("saved", rain.shape, "gauge hours", int(np.isfinite(g).sum()), "elev", min(el), max(el))
