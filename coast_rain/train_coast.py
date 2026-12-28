"""Coast rain test: does radar + weather models beat the models alone for the
next 6 hours between Herceg Novi and Budva?

    python train_coast.py            full test (Colab GPU)
    python train_coast.py --smoke    a few days and steps, only checks the code

Needs models.npz and coast_rain.zip next to it (prepare_models.py, prepare_radar.py).
Issue time t is every half hour. The newest radar frame used is from t-10 min.
Target: radar rain of at least 0.2 mm in hour k = [t+k, t+k+1), k = 0..5.
Train to Aug 2025, tune on Sep-Dec 2025, test on 2026.
"""
import io, json, os, sys, time, zipfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__)); SMOKE = "--smoke" in sys.argv
DEV = "cuda" if torch.cuda.is_available() else "cpu"
LAGS = [1, 2, 3, 4, 6, 9, 12]; LEADS = 6; WET = .2; HEAVY = 1.0; G = 120; BOX = 32; R0, C0 = 58, 70
D0 = np.datetime64("2023-05-23"); VAL0, TEST0 = np.datetime64("2025-09-01T00:00"), np.datetime64("2026-01-01T00:00")
T0 = time.time()
# L4, A100 and other GPUs with over 20 GB get a wider network and three seeds instead of two
BIG = "--big" in sys.argv or (DEV == "cuda" and torch.cuda.get_device_properties(0).total_memory > 20e9)


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


# ---------------------------------------------------------------- data
def load():
    z = zipfile.ZipFile(next(p for p in (f"{HERE}/coast_rain.zip", f"{HERE}/radar.zip") if os.path.exists(p))); days = sorted(n[2:10] for n in z.namelist() if n.startswith("f/"))
    if SMOKE:                              # some rainy days from each period
        size = {d: z.getinfo(f"f/{d}.npy").compress_size for d in days}
        pick = lambda a, b, n: sorted(sorted((d for d in days if a <= d < b), key=size.get)[-n:])
        days = pick("20230101", "20250831", 8) + pick("20250903", "20251231", 4) + pick("20260103", "20270101", 5)
    nd = int((np.datetime64(f"{days[-1][:4]}-{days[-1][4:6]}-{days[-1][6:]}") - D0).astype(int)) + 1
    at = {d: int((np.datetime64(f"{d[:4]}-{d[4:6]}-{d[6:]}") - D0).astype(int)) for d in days}
    row = np.full(nd, -1); row[[at[d] for d in days]] = np.arange(len(days))
    fr = np.zeros((len(days) + 1, 144, G, G), np.uint8); have = np.zeros((len(days) + 1, 144), bool); acc = np.full((nd, 48, BOX, BOX), np.nan, "f2")
    for i, d in enumerate(days):
        g = lambda p: np.load(io.BytesIO(z.read(f"{p}/{d}.npy")))
        fr[i], have[i], acc[at[d]] = g("f"), g("h"), g("a")
    return fr, have, row, acc.reshape(-1, BOX, BOX), nd


fr, have, row, acc, nd = load(); row = np.where(row < 0, len(fr) - 1, row)
m = np.load(f"{HERE}/models.npz", allow_pickle=False); names = [str(x) for x in m["models"]]
assert m["time"][0] == D0.astype("datetime64[h]")
nh = nd * 24
fit = lambda a: np.concatenate([a, np.full((max(0, nh + 12 - len(a)),) + a.shape[1:], np.nan, a.dtype)])[:nh + 12]
nwp = fit(m["rain"]); aux = fit(m["aux"]); gauge = fit(m["gauge"]); elev = m["elev"]; lat, lon = m["lat"], m["lon"]
log("days", len(fr) - 1, "frames", int(have.sum()), "device", torch.cuda.get_device_name(0) if DEV == "cuda" else DEV, "| network", "large" if BIG else "small")

km = lambda la, lo, a, o: np.hypot((lat - la) * 111.2, (lon - lo) * 111.2 * np.cos(np.radians(la)))
TOWNS = {"Herceg Novi": (42.453, 18.531), "Tivat": (42.43, 18.70), "Kotor": (42.425, 18.771), "Budva": (42.2864, 18.84)}
line = [TOWNS["Herceg Novi"], TOWNS["Tivat"], TOWNS["Kotor"], TOWNS["Budva"]]
pts = [(a[0] + (b[0] - a[0]) * s, a[1] + (b[1] - a[1]) * s) for a, b in zip(line, line[1:]) for s in np.linspace(0, 1, 9)]
COAST = np.min([km(a, b, 0, 0) for a, b in pts], 0) <= 8
BUDVA = np.unravel_index(np.argmin(km(*TOWNS["Budva"], 0, 0)), lat.shape)
total = np.nanmean(acc[: int((VAL0 - D0) / np.timedelta64(30, "m"))].astype("f4"), 0) * 48 * 365.25
SEEN = total > .35 * np.median(total[COAST])          # cells the radar really sees
log("coast cells", int(COAST.sum()), "| cells the radar sees", int(SEEN.sum()), "of", BOX * BOX, "| radar mm/year on the coast", round(float(total[COAST].mean())))
COAST &= SEEN

# issue times in half hours since D0; hour k uses half hours t+2k and t+2k+1
nt = nd * 48; ti = np.arange(24, nt - 2 * LEADS); ok = np.ones(len(ti), bool)
valid = np.isfinite(acc[:, BUDVA[0], BUDVA[1]])
for s in range(2 * LEADS):
    ok &= valid[ti + s]
slot = lambda t, lag: t * 3 - lag                      # 10-minute slots
hv = np.stack([have[row[slot(ti, l) // 144], slot(ti, l) % 144] for l in LAGS], 1); ok &= hv[:, 0] & (hv.sum(1) >= 5)
hm = lambda t: nwp[t // 2 + 1]                         # label T covers [T-1, T)
for s in (0, 2 * LEADS - 1):
    ok &= np.isfinite(hm(ti + s)).any((1, 2, 3))
ti = ti[ok]; when = D0.astype("datetime64[m]") + ti * np.timedelta64(30, "m")


def target(t):                                         # (B,6,32,32) mm
    return np.stack([np.float32(acc[t + 2 * k]) + acc[t + 2 * k + 1] for k in range(LEADS)], 1)


def frames(t):                                         # (B,7,120,120) uint8
    return np.stack([fr[row[slot(t, l) // 144], slot(t, l) % 144] for l in LAGS], 1)


def model_hours(t):                                    # (B,8,8 models,3,3) mm for hours k = -1..6
    return np.stack([.5 * (hm(t + 2 * k) + hm(t + 2 * k + 1)) for k in range(-1, LEADS + 1)], 1)


def model_feats(t):                                    # (B,6,NF,3,3)
    x = model_hours(t)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        mean = np.nanmean(x, 2, keepdims=True); mx = np.nanmax(x, 2, keepdims=True); fw = np.nanmean(np.where(np.isfinite(x), x >= WET, np.nan), 2, keepdims=True)
    y = np.where(np.isfinite(x), x, mean); n = lambda a: np.nan_to_num(a, nan=0.)
    return np.concatenate([np.log1p(n(y[:, 1:-1])), np.log1p(n(mean[:, 1:-1])), np.log1p(n(mx[:, 1:-1])), n(fw[:, 1:-1]),
                           np.log1p(n(mean[:, :-2])), np.log1p(n(mean[:, 2:]))], 2).astype("f4")


def scalars(t):                                        # wind towards (m/s / 14), CAPE, clock, season
    a = aux[t // 2 + 1]; o = []
    for g in (0, 3):
        s, d, c = a[:, g], np.radians(a[:, g + 1]), a[:, g + 2]; o += [-s * np.sin(d) / 14, -s * np.cos(d) / 14, np.sqrt(np.maximum(c, 0)) / 30]
    h, y = (t % 48) / 48 * 2 * np.pi, (t / 48 + 142) / 365.25 * 2 * np.pi
    return np.nan_to_num(np.stack(o + [np.sin(h), np.cos(h), np.sin(y), np.cos(y)], 1)).astype("f4")


NF = len(names) + 5; NS = 10
wetf = np.nan_to_num(np.nanmean(nwp, (1, 2, 3))); boxw = np.nan_to_num(acc[:, SEEN].astype("f4")).max(1) >= WET
interesting = np.zeros(len(ti), bool)
for s in range(-3, 2 * LEADS):
    interesting |= boxw[ti + s] | (wetf[(ti + s) // 2 + 1] >= .05)
rng = np.random.default_rng(0); keep = interesting | (rng.random(len(ti)) < .1); w_all = np.where(interesting, 1., 10.).astype("f4")
tr = np.flatnonzero((when < VAL0 - np.timedelta64(1, "D")) & keep)
va = np.flatnonzero((when >= VAL0) & (when < TEST0 - np.timedelta64(1, "D"))); te = np.flatnonzero(when >= TEST0)
log("samples: train", len(tr), "tune", len(va), "test", len(te))


# ---------------------------------------------------------------- network
def block(a, b, s=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, s, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU(), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())


class Net(nn.Module):
    """U-Net over the radar; one shared head per hour adds the models for that hour."""
    def __init__(s):
        super().__init__(); w, u, v = ((48, 96, 160, 224), 64, 80) if BIG else ((24, 48, 96, 128), 32, 48)
        s.e = nn.ModuleList([block(len(LAGS) * 2 + 2, w[0]), block(w[0], w[1], 2), block(w[1], w[2], 2), block(w[2], w[3], 2)])
        s.film = nn.Linear(NS, 2 * w[3]); s.drop = nn.Dropout2d(.15)
        s.d = nn.ModuleList([block(w[3] + w[2], w[2]), block(w[2] + w[1], w[1]), block(w[1] + w[0], u)])
        s.lead = nn.Embedding(LEADS, 16); s.head = nn.Sequential(block(u + 16 + NF + NS + 1, v), nn.Dropout2d(.1), nn.Conv2d(v, 2, 1))
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, G), torch.linspace(-1, 1, G), indexing="ij"); s.register_buffer("xy", torch.stack([xx, yy])[None])
        s.register_buffer("el", torch.tensor(np.log1p(np.maximum(elev, 0)) / 7)[None, None])

    def forward(s, x, h, mf, sc):
        B = len(x); x = x.float(); x = torch.where(x > 0, (x / 2 - 32 - 5) / 25, torch.zeros_like(x)) * h[..., None, None]
        z = torch.cat([x, h[..., None, None].expand(-1, -1, G, G), s.xy.expand(B, -1, -1, -1)], 1); k = []
        for i, e in enumerate(s.e):
            z = e(z); k.append(z)
        a, b = s.film(sc)[..., None, None].chunk(2, 1); z = s.drop(z * (1 + a) + b)
        for i, d in enumerate(s.d):
            z = torch.cat([F.interpolate(z, size=k[2 - i].shape[-2:], mode="bilinear", align_corners=False), k[2 - i]], 1)
            if i == 2:                                 # full detail only over the coast box
                z = z[:, :, R0 - 2:R0 + BOX + 2, C0 - 2:C0 + BOX + 2]
            z = d(z)
        z = z[:, :, 2:-2, 2:-2]
        L = s.lead.weight[None].expand(B, -1, -1).reshape(B * LEADS, 16, 1, 1).expand(-1, -1, BOX, BOX)
        n = F.interpolate(mf.reshape(B * LEADS, NF, 3, 3), size=(BOX, BOX), mode="bilinear", align_corners=False)
        c = sc[:, None].expand(-1, LEADS, -1).reshape(B * LEADS, NS, 1, 1).expand(-1, -1, BOX, BOX)
        z = z[:, None].expand(-1, LEADS, -1, -1, -1).reshape(B * LEADS, -1, BOX, BOX)
        return s.head(torch.cat([z, L, n, c, s.el.expand(B * LEADS, -1, -1, -1)], 1)).reshape(B, LEADS, 2, BOX, BOX)


hvok = hv[ok]; seen_t = torch.tensor(SEEN, device=DEV).float(); coast_t = torch.tensor(COAST, device=DEV).float()


def batch(i, radar=True):
    t = ti[i]; x = torch.from_numpy(frames(t)); h = torch.from_numpy(hvok[i].astype("f4"))
    if not radar:
        x = torch.zeros_like(x); h = torch.zeros_like(h)
    return [v.to(DEV, non_blocking=True) for v in (x, h, torch.from_numpy(model_feats(t)), torch.from_numpy(scalars(t)))]


@torch.no_grad()
def predict(net, idx, radar=True):
    net.eval(); o = []
    for j in range(0, len(idx), 128):
        with torch.autocast(DEV, enabled=DEV == "cuda"):
            p = net(*batch(idx[j:j + 128], radar))
        o.append(torch.sigmoid(p.float()[:, :, 0]).half().cpu().numpy())
    return np.concatenate(o)


def train(seed, radar=True):
    torch.manual_seed(seed); np.random.seed(seed); r = np.random.default_rng(seed); net = Net().to(DEV)
    bs, ep = (16, 2) if SMOKE else (64, 16); idx_all = tr[:: 5] if SMOKE else tr; steps = ep * (len(idx_all) // bs)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=2e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=.15)
    sca = torch.amp.GradScaler("cuda", enabled=DEV == "cuda"); best = (9, None, -1); vi = va[::8] if not SMOKE else va[::4]; vy = target(ti[vi])
    vyt = torch.tensor(vy >= WET).float(); from_best = 0
    for e in range(ep):
        net.train(); tot = 0.; perm = r.permutation(idx_all)
        for j in range(0, len(perm) - bs + 1, bs):
            i = np.sort(perm[j:j + bs]); x, h, mf, sc = batch(i, radar)
            if radar:                                  # sometimes lose older frames, as in live use
                drop = (torch.rand_like(h) < .08).float(); drop[:, 0] = 0; h = h * (1 - drop)
            y = torch.from_numpy(target(ti[i])).to(DEV); w = torch.from_numpy(w_all[i]).to(DEV)[:, None, None, None] * (seen_t + 3 * coast_t)
            with torch.autocast(DEV, enabled=DEV == "cuda"):
                p = net(x, h, mf, sc)
            p = p.float(); l = F.binary_cross_entropy_with_logits(p[:, :, 0], (y >= WET).float(), reduction="none") + .5 * F.binary_cross_entropy_with_logits(p[:, :, 1], (y >= HEAVY).float(), reduction="none")
            l = (l * w).sum() / (w.expand_as(l)).sum(); opt.zero_grad(set_to_none=True); sca.scale(l).backward(); sca.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.); sca.step(opt); sca.update(); sch.step(); tot += l.item()
        q = torch.tensor(predict(net, vi, radar)).float().clamp(1e-4, 1 - 1e-4); v = F.binary_cross_entropy(q, vyt, reduction="none").numpy()[:, :, COAST].mean()
        if v < best[0]:
            best = (v, {k: a.detach().cpu().clone() for k, a in net.state_dict().items()}, e); from_best = 0
        else:
            from_best += 1
        log(f"{'radar+models' if radar else 'models only'} seed {seed} epoch {e + 1}/{ep} loss {tot / max(1, len(perm) // bs):.4f} tune {v:.4f}{' *' if not from_best else ''}")
        if from_best >= 5:
            break
    net.load_state_dict(best[1]); return net


# ---------------------------------------------------------------- simple methods
def up(a):                                             # (..,3,3) -> coast cells
    s = a.shape[:-2]; x = torch.from_numpy(np.ascontiguousarray(a)).reshape(-1, 1, 3, 3)
    f = lambda v: F.interpolate(v, size=(BOX, BOX), mode="bilinear", align_corners=False)[:, 0].numpy()[:, COAST]
    return np.concatenate([f(x[j:j + 50000]) for j in range(0, len(x), 50000)]).reshape(*s, -1)      # in parts, to save memory


def moved_radar(i):
    """Shift the last frame by its motion over the last 30 minutes."""
    out = np.zeros((len(i), LEADS, int(COAST.sum())), "f4"); big = 64
    yy, xx = torch.meshgrid(torch.arange(R0, R0 + BOX, device=DEV).float(), torch.arange(C0, C0 + BOX, device=DEV).float(), indexing="ij")
    for j in range(0, len(i), big):
        x = torch.from_numpy(frames(ti[i[j:j + big]])).to(DEV).float(); d = torch.where(x > 0, x / 2 - 32, torch.zeros_like(x)); a, b = d[:, 3], d[:, 0]
        c = torch.fft.irfft2(torch.fft.rfft2(b) * torch.fft.rfft2(a).conj(), s=(G, G)); c = torch.roll(c, (12, 12), (1, 2))[:, :25, :25]
        k = c.flatten(1).argmax(1); vy, vx = (k // 25 - 12).float(), (k % 25 - 12).float()
        w = torch.from_numpy(scalars(ti[i[j:j + big]])).to(DEV); few = torch.minimum((a > 0).float().mean((1, 2)), (b > 0).float().mean((1, 2))) < .003   # little echo or no older frame: use the 700 hPa wind
        vx = torch.where(few, w[:, 0] * 14 * 1.8 / 4, vx); vy = torch.where(few, -w[:, 1] * 14 * 1.8 / 4, vy)
        rr = torch.where(d[:, :1] > 7, (10 ** (d[:, :1] / 10) / 200) ** .625, torch.zeros_like(d[:, :1]))
        for L in range(LEADS):
            s = 0.
            for h in (.35, .65, .95):                  # from t-10 min to inside the hour
                n = 2 * (L + h); g = torch.stack([(xx[None] - vx[:, None, None] * n) / (G - 1) * 2 - 1, (yy[None] - vy[:, None, None] * n) / (G - 1) * 2 - 1], -1)
                s = s + F.grid_sample(rr, g, align_corners=True) / 3
            q = 1 + 2 * (L // 2); s = F.avg_pool2d(s, q, 1, q // 2, count_include_pad=False)
            out[j:j + big, L] = s[:, 0].cpu().numpy()[:, COAST]
    return out


def lgb_models():
    try:
        import lightgbm as lgb
    except ImportError:
        return None
    ce = elev[COAST]; cl, cn = lat[COAST], lon[COAST]; nc = len(ce)

    def X(i, cells=None):
        f = up(model_feats(ti[i])); sc = scalars(ti[i]); B = len(i); c = np.arange(nc) if cells is None else cells; f = f[..., c]
        f = f.transpose(0, 1, 3, 2).reshape(-1, NF); n = len(c)
        return np.concatenate([f, np.repeat(sc, LEADS * n, 0), np.tile(np.repeat(np.arange(LEADS), n), B)[:, None],
                               np.tile(np.stack([ce[c], cl[c], cn[c]], 1), (B * LEADS, 1))], 1).astype("f4")
    ci = rng.choice(nc, min(5, nc), replace=False); y = target(ti[tr])[:, :, COAST][..., ci] >= WET
    cut = np.quantile(ti[tr], .85); gap = 0 if SMOKE else 48; a, b = tr[ti[tr] < cut], tr[ti[tr] >= cut + gap]; ya, yb = y[ti[tr] < cut], y[ti[tr] >= cut + gap]
    d = lgb.Dataset(X(a, ci), ya.ravel(), weight=np.repeat(w_all[a], LEADS * len(ci))); e = lgb.Dataset(X(b, ci), yb.ravel(), weight=np.repeat(w_all[b], LEADS * len(ci)))
    g = lgb.train(dict(objective="binary", learning_rate=.05, num_leaves=31, min_data_in_leaf=400, feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, lambda_l2=5, verbose=-1),
                  d, 20 if SMOKE else 800, e, callbacks=[lgb.early_stopping(40, verbose=False)])
    log("LightGBM trees", g.best_iteration)
    return lambda i: np.concatenate([g.predict(X(i[j:j + 1000])).reshape(-1, LEADS, nc) for j in range(0, len(i), 1000)]).astype("f4")


# ---------------------------------------------------------------- scores
def csi(p, y):
    h = (p & y).sum(); return h / max((p | y).sum(), 1), h / max(y.sum(), 1), 1 - h / max(p.sum(), 1)


def cut_for(p, y, grid):
    return max(grid, key=lambda c: csi(p >= c, y)[0])


def main():
    pv, pt = {}, {}
    seeds = [0] if SMOKE else [0, 1, 2] if BIG else [0, 1]                   # the same number for both, so averaging helps neither
    nets = [train(s) for s in seeds]; torch.save([n.state_dict() for n in nets], f"{HERE}/coast_net.pt")
    f = lambda i: np.mean([predict(n, i) for n in nets], 0)[:, :, COAST].astype("f4"); pv["radar + models"], pt["radar + models"] = f(va), f(te)
    plain = [train(s, radar=False) for s in seeds]; f = lambda i: np.mean([predict(n, i, False) for n in plain], 0)[:, :, COAST].astype("f4"); pv["models, network"], pt["models, network"] = f(va), f(te)
    g = lgb_models()
    if g:
        pv["models, LightGBM"], pt["models, LightGBM"] = g(va), g(te)
    pv["moved radar"], pt["moved radar"] = moved_radar(va), moved_radar(te)
    last = lambda i: np.repeat(np.nan_to_num(np.float32(acc[ti[i] - 1]) + acc[ti[i] - 2])[:, None][..., COAST], LEADS, 1)
    pv["last hour again"], pt["last hour again"] = last(va), last(te)
    raw = lambda i, k: up(np.nan_to_num(model_hours(ti[i])[:, 1:-1, k]).astype("f4"))
    for k, n in enumerate(names):
        pv[n], pt[n] = raw(va, k), raw(te, k)
    Yv, Yt = target(ti[va])[:, :, COAST] >= WET, target(ti[te])[:, :, COAST] >= WET; prob = {"radar + models", "models, network", "models, LightGBM"}
    res = {"coast": {}, "budva": {}, "test_from": str(when[te][0]), "test_to": str(when[te][-1]), "samples": [len(tr), len(va), len(te)], "coast_cells": int(COAST.sum())}
    dec = {}; gr = lambda n: np.arange(.1, .7, .025) if n in prob else np.array([.05, .1, .15, .2, .3, .4, .5, .7, 1.])
    for n in pt:
        r = []
        for k in range(LEADS):
            c = cut_for(pv[n][:, k], Yv[:, k], gr(n)); d = pt[n][:, k] >= c; dec[n, k] = d; a, b, e = csi(d, Yt[:, k])
            r.append([round(float(x), 3) for x in (a, b, e, c, ((pt[n][:, k] - Yt[:, k]) ** 2).mean() if n in prob else np.nan)])
        res["coast"][n] = r
    base = max((n for n in pt if n in prob and n != "radar + models"), key=lambda n: np.mean([res["coast"][n][k][0] for k in range(3)])); res["best_models_only"] = base
    # Budva gauge, issue times on the full hour, cut tuned on the gauge too
    ce = np.flatnonzero(COAST.ravel()); bc = int(np.flatnonzero(ce == BUDVA[0] * BOX + BUDVA[1])[0]); hd = {}
    gv, gt = [(i % 2 == 0) for i in (ti[va], ti[te])]; gy = lambda i, k: gauge[ti[i] // 2 + k]
    for n in pt:
        r = []
        for k in range(LEADS):
            a, b = gy(va, k), gy(te, k); u, v = gv & np.isfinite(a), gt & np.isfinite(b)
            c = cut_for(pv[n][u, k, bc], a[u] >= WET, gr(n)); d = pt[n][:, k, bc] >= c; hd[n, k] = (d, v, b >= WET); r.append([round(float(x), 3) for x in csi(d[v], b[v] >= WET)])
        res["budva"][n] = r
    day = (ti[te] // 48); days = np.unique(day); di = np.searchsorted(days, day); B = np.random.default_rng(1).integers(0, len(days), (1000, len(days)))

    def boot(p, q, y):                                 # 90 % range of CSI(p) - CSI(q), resampling whole days
        s = [np.bincount(di, a.reshape(len(di), -1).sum(1), len(days)) for a in (p & y, p | y, q & y, q | y)]; s = [a[B].sum(1) for a in s]
        return np.round(np.percentile(s[0] / np.maximum(s[1], 1) - s[2] / np.maximum(s[3], 1), [5, 95]), 3).tolist()
    res["gain_coast"] = [boot(dec["radar + models", k], dec[base, k], Yt[:, k]) for k in range(LEADS)]
    res["gain_budva"] = [boot(*[x & hd["radar + models", k][1] for x in (hd["radar + models", k][0], hd[base, k][0], hd["radar + models", k][2])]) for k in range(LEADS)]
    single = max(names, key=lambda n: np.mean([x[0] for x in res["coast"][n]])); res["best_single_model"] = single
    print("\nShare of rainy or forecast-rainy hours that were right (CSI), test", res["test_from"][:10], "to", res["test_to"][:10])
    for part in ("coast", "budva"):
        print(f"\n{'Coast, against the radar' if part == 'coast' else 'Budva, against your station':34s}" + "".join(f"  +{k + 1} h " for k in range(LEADS)))
        for n in sorted(pt, key=lambda n: -np.mean([x[0] for x in res[part][n]])):
            print(f"{n:34s}" + "".join(f" {x[0]:.3f} " for x in res[part][n]))
        print("gain over", base, "(90 % range)", res[f"gain_{part}"])
    good = [k + 1 for k in range(LEADS) if res["gain_coast"][k][0] > 0]; res["hours_with_sure_gain"] = good
    res["verdict"] = "PASS" if {1, 2, 3} <= set(good) and all(res["budva"]["radar + models"][k][0] >= res["budva"][base][k][0] for k in range(3)) else "NO CLEAR GAIN"
    print("\nVERDICT:", res["verdict"], "| hours with a sure gain on the coast:", good)
    json.dump(res, open(f"{HERE}/coast_result.json", "w"), indent=1); log("saved coast_result.json and coast_net.pt")


if __name__ == "__main__":
    main()
