"""Learn rain from seven other coasts first, then finish on ours.

    python train_coasts.py            full run (Colab GPU)
    python train_coasts.py --smoke    a few days and steps, only checks the code

1. Download the European radar map (15-minute rain rate) for the rainiest days
   from October 2023 to August 2025 and cut out seven coasts (prepare_coasts.py).
2. Train the network from train_coast.py on those coasts only.
3. Continue the training on our coast with the Uljenje radar.
4. Score everything on the same 2026 test as the current model (coast_net.pt).

Needs coast_rain.zip, models.npz, coasts.npz, coast_net.pt and train_coast.py next to it.
"""
import datetime as dt, io, json, os, re, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

warnings.simplefilter("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); SMOKE = "--smoke" in sys.argv
DAYS, MINUTES = (3, 5) if SMOKE else (420, 25)         # how much radar to fetch, and the longest it may take
SAMPLES, ROUNDS = (320, 2) if SMOKE else (40000, 5)    # per round, on the other coasts
G, BOX, R0, C0 = 120, 32, 58, 70                       # as in train_coast.py: window, box and its place in the window
BASE = dt.date(2023, 10, 1); STORE = os.environ.get("COAST_RADAR", f"{HERE}/europe")
HOSTS = ("https://s3.waw3-1.cloudferro.com/openradar-archive", "https://s3.r1.cloud.eumetsat.int/openradar-archive-{ym}")


# ---------------------------------------------------------------- European radar map
_grid = {}


def cells(where, centres):
    """Upper-left of the 2 x 2 map pixels around each 4 km cell: (coast, 120, 120) rows and columns."""
    import pyproj
    key = (int(where["ysize"]), int(where["xsize"]))
    if key not in _grid:
        s = where["projdef"]; p = pyproj.Proj(s.decode() if isinstance(s, bytes) else str(s)); ux, uy = p(float(where["UL_lon"]), float(where["UL_lat"])); I, J = [], []
        y, x = np.meshgrid((R0 + BOX / 2 - np.arange(G) - .5) * 4000, (np.arange(G) + .5 - C0 - BOX / 2) * 4000, indexing="ij")
        for la, lo in centres:
            X, Y = p(*pyproj.Proj(f"+proj=aeqd +lat_0={la} +lon_0={lo} +ellps=WGS84")(x, y, inverse=True))
            I.append(np.floor((uy - Y) / float(where["yscale"]) - .5)); J.append(np.floor((X - ux) / float(where["xscale"]) - .5))
        _grid[key] = np.clip(np.array(I), 0, key[0] - 2).astype(int), np.clip(np.array(J), 0, key[1] - 2).astype(int)
    return _grid[key]


def code(raw, centres):
    """One map -> (coast, 120, 120) uint8 like the Uljenje frames: (dBZ + 32) * 2, 0 = no rain, 255 = not covered."""
    import h5py
    with h5py.File(io.BytesIO(raw), "r") as f:
        a = {k: v for g in ("what", "dataset1/what", "dataset1/data1/what") if g in f for k, v in f[g].attrs.items()}
        assert a["quantity"] in (b"RATE", "RATE"), a["quantity"]
        d = f["dataset1/data1/data"][()]; i, j = cells(f["where"].attrs, centres)
    r = np.stack([d[i + a_, j + b_] for a_ in (0, 1) for b_ in (0, 1)]); no, dry = r == float(a["nodata"]), r == float(a["undetect"])
    r = r * float(a["gain"]) + float(a["offset"]); no |= ~np.isfinite(r) | ((r > 200) & ~dry)          # inf and huge values are faults
    r = np.where(no | dry, 0, r); n = 4 - no.sum(0); m = r.sum(0) / np.maximum(n, 1)
    z = 10 * np.log10(np.maximum(200 * np.maximum(m, 1e-6) ** 1.6, 1e-6))
    return np.where(n < 2, 255, np.where(z < 5, 0, np.clip(np.round((np.minimum(z, 55) + 32) * 2), 1, 254))).astype(np.uint8)


def fetch_day(d, centres, stop):
    """Save one day as (96, coast, 120, 120); returns the number of maps and MB, or None when out of time."""
    import requests
    out = f"{STORE}/{d:%Y%m%d}.npz"
    if os.path.exists(out):
        return int(np.load(out)["have"].sum()), 0.
    if time.time() > stop:
        return None
    s = requests.Session(); ks = []
    for h in HOSTS:
        h = h.format(ym=f"{d:%Y%m}")
        try:
            x = s.get(h, params={"list-type": 2, "prefix": f"{d:%Y/%m/%d}/OPERA/", "max-keys": 1000}, timeout=30).text
            ks = [(h, k) for k in re.findall(r"<Key>([^<]+)", x) if re.search(r"T\d\d(00|15|30|45)@.*RATE\.h5$", k)]
        except requests.RequestException:
            continue
        if ks:
            break
    fr = np.zeros((96, len(centres), G, G), np.uint8); have = np.zeros(96, bool)

    def one(hk):
        for w in (1, 4, 10):
            try:
                r = s.get(hk[0] + "/" + hk[1], timeout=40)
                if r.status_code == 200:
                    return r.content
            except requests.RequestException:
                pass
            time.sleep(w)
    mb = 0.
    with ThreadPoolExecutor(4) as t:
        for (h, k), raw in zip(ks, t.map(one, ks)):
            if raw:
                q = re.search(r"T(\d\d)(\d\d)@", k); q = int(q[1]) * 4 + int(q[2]) // 15; mb += len(raw) / 1e6
                try:
                    fr[q] = code(raw, centres); have[q] = True
                except Exception as e:
                    print(k, type(e).__name__, str(e)[:80], flush=True)
    np.savez_compressed(out + ".part.npz", fr=fr, have=have); os.replace(out + ".part.npz", out)
    return int(have.sum()), mb


def rainy_days(rain):
    """Blocks of three days, the rainiest first (hours and points with rain in the average model)."""
    m = np.nan_to_num(np.nanmean(rain.astype("f4"), 2)) >= .1; n = len(m) // 72; s = m[:n * 72].reshape(n, 72, -1).mean((1, 2)); order = np.argsort(-s)
    if not SMOKE:                                       # one block in ten is a random one, so dry weather is there too
        k = DAYS // 3; r = np.random.default_rng(0); order = np.concatenate([order[:k - k // 10], r.choice(order[k - k // 10:], k // 10, replace=False)])
        order = np.concatenate([order[i::7] for i in range(7)])          # mixed, so stopping early keeps all kinds
    return [BASE + dt.timedelta(int(b) * 3 + i) for b in order[:DAYS // 3] for i in range(3)]


def download(rain, centres):
    os.makedirs(STORE, exist_ok=True); days = rainy_days(rain); t0 = time.time(); stop = t0 + MINUTES * 60; got = []; mb = 0.; late = 0
    with ProcessPoolExecutor(6 if SMOKE else max(12, 3 * (os.cpu_count() or 4))) as ex:
        job = {ex.submit(fetch_day, d, centres, stop): d for d in days}
        for n, f in enumerate(as_completed(job), 1):
            r = f.result()
            if r is None:
                late += 1; continue
            mb += r[1]
            if r[0] >= 80:
                got.append(job[f])
            if n % 40 == 0 or n == len(days):
                print(f"[radar {(time.time() - t0) / 60:4.1f} min] {n}/{len(days)} days, {mb / 1000:.1f} GB", flush=True)
    print(f"radar days ready: {len(got)}" + (f", {late} skipped because time ran out" if late else ""), flush=True)
    assert len(got) >= DAYS / 4, "Too little radar data arrived. Run the cell again, it continues where it stopped."
    return sorted(got)


# ---------------------------------------------------------------- samples from the other coasts
class Coasts:
    """Issue time t = 15 q + 10 minutes, so the newest map is 10 minutes old, as in live use."""
    def __init__(s, m, days):
        n = len(m["coasts"]); s.names = [str(x) for x in m["coasts"]]; s.rain = np.maximum(m["rain"].astype("f4"), 0); s.aux = m["aux"]; nd = len(s.rain) // 24
        s.row = np.full(nd + 2, len(days)); s.fr = np.zeros((len(days) + 1, 96, n, G, G), np.uint8); s.have = np.zeros((len(days) + 1, 96), bool)
        for i, d in enumerate(days):
            z = np.load(f"{STORE}/{d:%Y%m%d}.npz"); s.fr[i], s.have[i], s.row[(d - BASE).days] = z["fr"], z["have"], i
        c = np.arange(256); s.rate = np.where(c < 78, 0, (10 ** ((c / 2 - 32) / 10) / 200) ** .625).astype("f4"); s.rate[255] = np.nan       # rain from 7 dBZ, as for Uljenje
        s.lag = np.array([round((10 * l - 10) / 15) for l in T.LAGS]); q = np.arange(8, nd * 96 - 26); H = s.at_have
        ok = H(q) & (np.stack([H(q - l) for l in s.lag]).sum(0) >= 5) & (np.stack([H(q + j) for j in range(1, 25)]).sum(0) >= 22); q = q[ok]
        box = s.fr[:, :, :, R0:R0 + BOX, C0:C0 + BOX]; wet = (((box >= 104) & (box < 255)).sum((3, 4)) >= 2)                                    # 104: about 0.5 mm/h
        near = np.zeros((len(q), n), bool); w = np.nan_to_num(np.nanmean(s.rain, (2, 3, 4))) >= .05
        for j in range(-6, 25, 2):
            near |= wet[s.row[(q + j) // 96], (q + j) % 96]
        for h in range(-1, 7):
            near |= w[np.clip(q // 4 + 1 + h, 0, len(w) - 1)]
        keep = near | (np.random.default_rng(0).random(near.shape) < .1); a, s.r = np.nonzero(keep); s.q = q[a]; s.w = np.where(near[a, s.r], 1., 10.).astype("f4")
        el = np.log1p(np.maximum(m["elev"], 0)) / 7; s.el = torch.tensor(el, dtype=torch.float32, device=T.DEV)[:, None]
        s.good = s.seen(days)
        T.log("other coasts:", len(days), "days,", len(s.q), "samples", dict(zip(s.names, np.bincount(s.r, minlength=n).tolist())))

    def seen(s, days):
        """Cells where the radar shows at least 35 % of the models' rain, per half year: (half year, coast, 32, 32)."""
        n = len(s.names); s.half = np.minimum(np.arange(len(s.row)) // 183, 3); a = np.zeros((4, n, BOX, BOX)); b = np.zeros_like(a); M = np.nan_to_num(np.nanmean(s.rain, 2))
        for i, d in enumerate(days):
            k = (d - BASE).days; v = s.rate[s.fr[i, :, :, R0:R0 + BOX, C0:C0 + BOX]]; v[~s.have[i]] = np.nan; v = v.reshape(24, 4, n, BOX, BOX).mean(1); h = np.minimum(k * 24 + 1 + np.arange(24), len(M) - 1)
            w = F.interpolate(torch.from_numpy(M[h]).reshape(-1, 1, 3, 3), size=(BOX, BOX), mode="bilinear", align_corners=False).numpy().reshape(24, n, BOX, BOX); ok = np.isfinite(v); a[s.half[k]] += np.where(ok, v, 0).sum(0); b[s.half[k]] += np.where(ok, w, 0).sum(0)
        g = a >= .35 * np.maximum(b, 1.)
        T.log("share of each box the radar sees well, by half year:", {x: g[:, j].mean((1, 2)).round(2).tolist() for j, x in enumerate(s.names)})
        return g

    def at_have(s, q):
        return s.have[s.row[q // 96], q % 96]

    def frames(s, q, r):
        return np.stack([s.fr[s.row[(q - l) // 96], (q - l) % 96, r] for l in s.lag], 1), np.stack([s.at_have(q - l) for l in s.lag], 1)

    def target(s, q, r):                               # (B,6,32,32) mm, NaN where not covered
        f = q[:, None] + np.arange(1, 25); v = s.rate[s.fr[s.row[f // 96], f % 96, r[:, None], R0:R0 + BOX, C0:C0 + BOX]]
        v[~s.at_have(f)] = np.nan; v = v.reshape(len(q), T.LEADS, 4, BOX, BOX); n = np.isfinite(v).sum(2)
        return np.where((n >= 3) & s.good[s.half[q // 96], r][:, None], np.nansum(v, 2) / np.maximum(n, 1), np.nan)

    def model_hours(s, q, r):                          # hours k = -1..6 from t; label T covers [T-1, T)
        t = 15 * q + 10; h, f = t // 60, ((t % 60) / 60).astype("f4")[:, None, None, None]; g = lambda i: s.rain[np.clip(i, 0, len(s.rain) - 1), r]
        return np.stack([(1 - f) * g(h + 1 + k) + f * g(h + 2 + k) for k in range(-1, T.LEADS + 1)], 1)

    def scalars(s, q, r):                              # same ten numbers as scalars() in train_coast.py
        t = 15 * q + 10; a = s.aux[np.clip(t // 60 + 1, 0, len(s.aux) - 1), r]; o = []
        for g in (0, 3):
            v, d, c = a[:, g], np.radians(a[:, g + 1]), a[:, g + 2]; o += [-v * np.sin(d) / 14, -v * np.cos(d) / 14, np.sqrt(np.maximum(c, 0)) / 30]
        h, y = (t % 1440) / 1440 * 2 * np.pi, (t / 1440 + BASE.timetuple().tm_yday - 1) / 365.25 * 2 * np.pi
        return np.nan_to_num(np.stack(o + [np.sin(h), np.cos(h), np.sin(y), np.cos(y)], 1)).astype("f4")

    def batch(s, i):
        q, r = s.q[i], s.r[i]; x, h = s.frames(q, r); old = T.model_hours; T.model_hours = lambda t: s.model_hours(q, r)
        try:
            mf = T.model_feats(None)                   # the features themselves are computed by the same code as for our coast
        finally:
            T.model_hours = old
        x = torch.from_numpy(np.where(x == 255, 0, x).astype("f4")); x = torch.where(x > 0, (x + (torch.rand(len(q), 1, 1, 1) - .5) * 12).clamp(1, 254), x)       # +-3 dB, radars differ
        return [v.to(T.DEV, non_blocking=True) for v in (x, torch.from_numpy(h.astype("f4")), torch.from_numpy(mf), torch.from_numpy(s.scalars(q, r)), torch.from_numpy(s.target(q, r).astype("f4")), torch.from_numpy(s.w[i]))]


# ---------------------------------------------------------------- training
def loss_of(p, y, w):
    p = p.float(); l = F.binary_cross_entropy_with_logits(p[:, :, 0], (y >= T.WET).float(), reduction="none") + .5 * F.binary_cross_entropy_with_logits(p[:, :, 1], (y >= T.HEAVY).float(), reduction="none")
    return (l * w).sum() / w.sum().clamp(min=1e-6)


def tune(net):
    vi = T.va[::4] if SMOKE else T.va[::8]; q = torch.tensor(T.predict(net, vi)).float().clamp(1e-4, 1 - 1e-4)
    return float(F.binary_cross_entropy(q, torch.tensor(T.target(T.ti[vi]) >= T.WET).float(), reduction="none").numpy()[:, :, T.COAST].mean())


class Fit:
    def __init__(s, net, lr, steps, warm):
        s.net = net; s.opt = torch.optim.AdamW(net.parameters(), lr / 2, weight_decay=2e-2); s.sch = torch.optim.lr_scheduler.OneCycleLR(s.opt, lr, total_steps=steps, pct_start=warm)
        s.sca = torch.amp.GradScaler("cuda", enabled=T.DEV == "cuda")

    def step(s, x, h, mf, sc, y, w):
        drop = (torch.rand_like(h) < .08).float(); drop[:, 0] = 0
        with torch.autocast(T.DEV, enabled=T.DEV == "cuda"):
            p = s.net(x, h * (1 - drop), mf, sc)
        l = loss_of(p, y, w); s.opt.zero_grad(set_to_none=True); s.sca.scale(l).backward(); s.sca.unscale_(s.opt)
        nn.utils.clip_grad_norm_(s.net.parameters(), 1.); s.sca.step(s.opt); s.sca.update(); s.sch.step()
        return l.item()


BS = 64


def learn_elsewhere(D, seed):
    torch.manual_seed(seed); np.random.seed(seed); r = np.random.default_rng(seed); net = T.Net().to(T.DEV); home = net.el.clone(); bs = 16 if SMOKE else BS
    n = min(SAMPLES, len(D.q)) // bs; fit = Fit(net, 2e-3, n * ROUNDS, .1)
    for e in range(ROUNDS):
        net.train(); tot = 0.; perm = r.permutation(len(D.q))[:n * bs]
        for j in range(0, n * bs, bs):
            i = np.sort(perm[j:j + bs]); x, h, mf, sc, y, w = D.batch(i); net.el = D.el[D.r[i]].repeat_interleave(T.LEADS, 0)
            tot += fit.step(x, h, mf, sc, torch.nan_to_num(y), torch.isfinite(y).float() * w[:, None, None, None])
        net.el = home; T.log(f"other coasts seed {seed} round {e + 1}/{ROUNDS} loss {tot / n:.4f} | on our coast, never seen: tune {tune(net):.4f}")
    return net


def finish_here(net, seed):
    torch.manual_seed(100 + seed); r = np.random.default_rng(100 + seed); bs, ep = (16, 1) if SMOKE else (BS, 8); idx = T.tr[::10] if SMOKE else T.tr; n = len(idx) // bs; fit = Fit(net, 6e-4, n * ep, .1)
    copy = lambda: {k: a.detach().cpu().clone() for k, a in net.state_dict().items()}; best = (tune(net), copy()); bad = 0
    for e in range(ep):
        net.train(); tot = 0.; perm = r.permutation(idx)
        for j in range(0, n * bs, bs):
            i = np.sort(perm[j:j + bs]); y = torch.from_numpy(T.target(T.ti[i])).to(T.DEV).float(); w = torch.from_numpy(T.w_all[i]).to(T.DEV)[:, None, None, None] * (T.seen_t + 3 * T.coast_t) * torch.isfinite(y).float()
            tot += fit.step(*T.batch(i), torch.nan_to_num(y), w)
        v = tune(net); bad = 0 if v < best[0] else bad + 1
        if not bad:
            best = (v, copy())
        T.log(f"our coast seed {seed} round {e + 1}/{ep} loss {tot / n:.4f} tune {v:.4f}{' *' if not bad else ''}")
        if bad >= 4:
            break
    net.load_state_dict(best[1]); return net


# ---------------------------------------------------------------- scores, same rules as train_coast.py
LAST = [.685, .559, .516, .490, .477, .473]            # the current model on the coast, 23 Dec 2026
NOW, ELSE, NEW, BOTH = "current model", "other coasts only", "other coasts, then ours", "current + new together"


def score(pv, pt):
    va, te = T.va, T.te; Yv, Yt = T.target(T.ti[va])[:, :, T.COAST] >= T.WET, T.target(T.ti[te])[:, :, T.COAST] >= T.WET; gr = np.arange(.1, .7, .025); K = range(T.LEADS)
    bc = int(np.flatnonzero(np.flatnonzero(T.COAST.ravel()) == T.BUDVA[0] * BOX + T.BUDVA[1])[0]); full = lambda i: T.ti[i] % 2 == 0; gauge = lambda i, k: T.gauge[T.ti[i] // 2 + k]
    res = {"coast": {}, "budva": {}, "error": {}, "test": [str(T.when[te][0]), str(T.when[te][-1])]}; dec = {}; hd = {}
    for n in pt:
        a, b = [], []
        for k in K:
            c = T.cut_for(pv[n][:, k], Yv[:, k], gr); dec[n, k] = pt[n][:, k] >= c; a.append([round(float(x), 3) for x in T.csi(dec[n, k], Yt[:, k])])
            u, v = gauge(va, k), gauge(te, k); gu, gv = full(va) & np.isfinite(u), full(te) & np.isfinite(v)
            c = T.cut_for(pv[n][gu, k, bc], u[gu] >= T.WET, gr); hd[n, k] = (pt[n][:, k, bc] >= c) & gv; b.append([round(float(x), 3) for x in T.csi(hd[n, k][gv], v[gv] >= T.WET)])
        res["coast"][n], res["budva"][n] = a, b; res["error"][n] = [round(float(((pt[n][:, k] - Yt[:, k]) ** 2).mean()), 4) for k in K]
    day = T.ti[te] // 48; days = np.unique(day); di = np.searchsorted(days, day); B = np.random.default_rng(1).integers(0, len(days), (1000, len(days)))

    def boot(p, q, y):                                 # 90 % range of the gain, resampling whole days
        s = [np.bincount(di, a.reshape(len(di), -1).sum(1), len(days))[B].sum(1) for a in (p & y, p | y, q & y, q | y)]
        return np.round(np.percentile(s[0] / np.maximum(s[1], 1) - s[2] / np.maximum(s[3], 1), [5, 95]), 3).tolist()
    for n in (ELSE, NEW, BOTH):
        res[f"gain_coast {n}"] = [boot(dec[n, k], dec[NOW, k], Yt[:, k]) for k in K]
        res[f"gain_budva {n}"] = [boot(hd[n, k], hd[NOW, k], (np.nan_to_num(gauge(te, k)) >= T.WET) & full(te)) for k in K]
    print("\nShare of rainy or forecast-rainy hours that were right (CSI), test", res["test"][0][:10], "to", res["test"][1][:10])
    for part, head in (("coast", "Coast, against the radar"), ("budva", "Budva, against your station")):
        print(f"\n{head:34s}" + "".join(f"  +{k + 1} h " for k in K))
        for n in pt:
            print(f"{n:34s}" + "".join(f" {x[0]:.3f} " for x in res[part][n]))
        for n in (NEW, BOTH):
            print(f"  gain of '{n}' over the current model (90 % range):", res[f"gain_{part} {n}"])
    off = max(abs(res["coast"][NOW][k][0] - LAST[k]) for k in K)
    if not SMOKE:
        print("\nCheck: the current model", "scores the same as on 23 December" if off <= .004 else f"scores differently than on 23 December (by up to {off:.3f}), so something in the data or test changed")
    g = res[f"gain_coast {NEW}"]; up, down = [k + 1 for k in K if g[k][0] > 0], [k + 1 for k in K if g[k][1] < 0]; mean = lambda n: np.mean([x[0] for x in res["budva"][n]])
    res["better_hours"], res["worse_hours"] = up, down; res["verdict"] = "BETTER" if len(up) >= 2 and not down and mean(NEW) >= mean(NOW) - .003 else "WORSE" if down and not up else "NO CLEAR GAIN"
    print("\nVERDICT:", res["verdict"], "| hours surely better on the coast:", up, "| surely worse:", down)
    json.dump(res, open(f"{HERE}/coasts_result.json", "w"), indent=1)


def main():
    m = np.load(f"{HERE}/coasts.npz"); assert [str(x) for x in m["models"]] == T.names and str(m["time"][0])[:10] == str(BASE)
    D = Coasts(m, DAYLIST); old = []
    for sd in torch.load(f"{HERE}/coast_net.pt", map_location="cpu"):
        n = T.Net().to(T.DEV); n.load_state_dict(sd); old.append(n)
    T.log("current model: tune", [round(tune(n), 4) for n in old])
    f = lambda nets, i: np.mean([T.predict(n, i) for n in nets], 0)[:, :, T.COAST].astype("f4"); seeds = [0] if SMOKE else [0, 1, 2]; first, new = [], []
    for s in seeds:
        n = learn_elsewhere(D, s); first.append({k: a.detach().cpu().clone() for k, a in n.state_dict().items()}); new.append(finish_here(n, s))
        torch.save([x.state_dict() for x in new], f"{HERE}/coasts_net.pt")
    pv, pt = {NOW: f(old, T.va)}, {NOW: f(old, T.te)}; z = [T.Net().to(T.DEV) for _ in first]
    for a, b in zip(z, first):
        a.load_state_dict(b)
    for n, k in ((ELSE, z), (NEW, new)):
        pv[n], pt[n] = f(k, T.va), f(k, T.te)
    pv[BOTH], pt[BOTH] = (pv[NOW] + pv[NEW]) / 2, (pt[NOW] + pt[NEW]) / 2
    score(pv, pt); T.log("saved coasts_result.json and coasts_net.pt")


if __name__ == "__main__":
    with np.load(f"{HERE}/coasts.npz") as z_:          # radar first: the worker processes must not load the training data
        DAYLIST = download(z_["rain"], z_["centre"].tolist())
    if "--big" not in sys.argv:
        sys.argv.append("--big")                       # the same network size as coast_net.pt
    import torch, torch.nn as nn, torch.nn.functional as F
    import train_coast as T
    main()
