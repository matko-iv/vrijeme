"""Shrink the Uljenje 5-minute MAX frames to what the coast rain test needs.

Usage: python coast_rain/prepare_radar.py E:/uljenje/HDF5 coast_rain/radar.zip [--days FROM TO]

Per UTC day the zip holds
  f/YYYYMMDD.npy  uint8 (144,120,120)  one frame every 10 min, 4 km cells over
                  the radar's 480 x 480 km, dBZ of the mean Z coded (dBZ+32)*2,
                  0 = below 5 dBZ
  h/YYYYMMDD.npy  bool (144,)          frame present
  a/YYYYMMDD.npy  float16 (48,32,32)   rain in each half hour (mm) over the
                  coast box; NaN when fewer than 4 of its 6 frames exist
Rain rate is Marshall-Palmer (Z = 200 R^1.6) of pixels above 7 dBZ.
"""
import io, os, re, sys, zipfile
from concurrent.futures import ProcessPoolExecutor

import h5py
import numpy as np

N, G, BOX = 940, 120, 32
ROW0, COL0 = 58, 70          # coast box in the 120 grid: x +40..+168 km, y +8..-120 km from the radar
SCALE = 510.62
_i = np.clip(((np.arange(N) + .5 - N / 2) * SCALE / 4000 + G / 2).astype(int), 0, G - 1)
CELL = (_i[:, None] * G + _i[None, :]).ravel()
CNT = np.bincount(CELL, minlength=G * G)
_d = np.minimum(np.arange(256) / 2 - 32, 55)          # cap clutter and hail at 55 dBZ
ZLUT = np.where((np.arange(256) == 0) | (np.arange(256) == 255), 0, 10 ** (_d / 10)).astype("f4")
RLUT = np.where((_d < 7) | (np.arange(256) == 255), 0, (10 ** (_d / 10) / 200) ** (1 / 1.6)).astype("f4")
_r = _i[(_i >= COL0) & (_i < COL0 + BOX)]
CS, CE = np.flatnonzero(_i == COL0)[0], np.flatnonzero(_i == COL0 + BOX - 1)[-1] + 1
RS, RE_ = np.flatnonzero(_i == ROW0)[0], np.flatnonzero(_i == ROW0 + BOX - 1)[-1] + 1
BCELL = ((_i[RS:RE_, None] - ROW0) * BOX + (_i[None, CS:CE] - COL0)).ravel()
BCNT = np.bincount(BCELL, minlength=BOX * BOX)


def day(args):
    root, d = args
    F = np.zeros((144, G, G), np.uint8); H = np.zeros(144, bool); off = np.full(144, 99)
    S = np.zeros((48, BOX * BOX), "f4"); C = np.zeros(48, int); seen = set(); bad = 0
    for f in sorted(os.listdir(f"{root}/{d}")):
        m = re.search(r"\.(\d{8})(\d\d)(\d\d)\d\d\.MAX\.", f)
        if not m or m[1] != d or not f.endswith(".h5"):
            continue
        mi = int(m[2]) * 60 + int(m[3]); slot5 = mi // 5
        if slot5 in seen:
            continue
        try:
            with open(f"{root}/{d}/{f}", "rb") as fh:
                raw = fh.read()
            with h5py.File(io.BytesIO(raw), "r") as h:
                a = h["dataset1/data1/data"][:]
            if a.shape != (N, N):
                raise ValueError(a.shape)
        except OSError as e:
            if not os.path.isdir(f"{root}/{d}"):
                raise                      # the drive is gone: stop
            bad += 1; continue
        except Exception:
            bad += 1; continue
        seen.add(slot5)
        k = mi // 10
        if mi % 10 < off[k]:
            z = np.bincount(CELL, ZLUT[a].ravel(), G * G) / CNT
            v = 10 * np.log10(np.maximum(z, 1e-4)); F[k] = np.where(v < 5, 0, np.clip(np.round((v + 32) * 2), 1, 254)).reshape(G, G)
            H[k] = True; off[k] = mi % 10
        S[mi // 30] += np.bincount(BCELL, RLUT[a[RS:RE_, CS:CE]].ravel(), BOX * BOX) / BCNT; C[mi // 30] += 1
    A = np.where(C[:, None] >= 4, S / np.maximum(C, 1)[:, None] * .5, np.nan).astype("f2").reshape(48, BOX, BOX)
    return d, F, H, A, bad


def npy(a):
    b = io.BytesIO(); np.save(b, a); return b.getvalue()


if __name__ == "__main__":
    root, out = sys.argv[1:3]
    ds = sorted(d for d in os.listdir(root) if re.fullmatch(r"\d{8}", d))
    if "--days" in sys.argv:
        i = sys.argv.index("--days"); ds = [d for d in ds if sys.argv[i + 1] <= d <= sys.argv[i + 2]]
    nb = nf = 0
    with ProcessPoolExecutor(6) as ex, zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for i, (d, F, H, A, bad) in enumerate(ex.map(day, [(root, d) for d in ds]), 1):
            z.writestr(f"f/{d}.npy", npy(F)); z.writestr(f"h/{d}.npy", npy(H)); z.writestr(f"a/{d}.npy", npy(A)); nb += bad; nf += int(H.sum())
            if i % 100 == 0 or i == len(ds):
                print(f"{i}/{len(ds)} days, {nf} frames, {nb} unreadable, {os.path.getsize(out + '.part') / 1e6:.0f} MB", flush=True)
    os.replace(out + ".part", out)
