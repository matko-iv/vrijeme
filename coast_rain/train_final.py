"""Train the coast rain model on the newest data.

    python train_final.py            full run (Colab GPU)
    python train_final.py --smoke    a few days and steps, only checks the code

1. Check: train on data up to June 2026 and compare with the current model
   (coast_net.pt, data up to Aug 2025) on July to December 2026.
2. Final: train on everything up to the last day. Saved as coast_net_2026.pt.

Each of the three networks keeps other days aside (4 days of every 32) to know
when to stop. Together they still learn from every day. The days kept aside also
set the cut-offs for a yes or no and show how often it rained at each chance.

Needs coast_rain.zip, models.npz, coast_net.pt and train_coast.py next to it.
"""
import json, os, sys, warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); SMOKE = "--smoke" in sys.argv
if "--big" not in sys.argv:
    sys.argv.append("--big")                           # the same network size as coast_net.pt
import torch
import torch.nn as nn
import torch.nn.functional as F

import train_coast as T

warnings.simplefilter("ignore")
SEEDS, ROUNDS, PATIENCE, BS = ([0, 1], 2, 2, 8) if SMOKE else ([0, 1, 2], 8, 3, 64)
K = range(T.LEADS); OLD, NEW = "current model", "with newer data"
day = T.ti // 48; have = np.unique(day); rank = np.searchsorted(have, day)      # days that have data, counted without gaps
CHECK0 = T.D0 + np.timedelta64(int(have[-2]), "D") if SMOKE else np.datetime64("2026-07-01")
part = rank % 4 if SMOKE else rank // 4 % 8


def split(until, seed):
    """Samples to learn from and samples kept aside, with 12 hours between them."""
    old = T.when < until; held = old & (part == (seed if SMOKE else (1, 4, 6)[seed])); near = np.zeros(T.nt + 48, bool); near[T.ti[held]] = True
    c = np.concatenate([[0], np.cumsum(near)]); lo, hi = np.maximum(T.ti - 24, 0), np.minimum(T.ti + 25, len(near)); near = c[hi] - c[lo] > 0
    learn = np.flatnonzero(old & T.keep & ~near & (T.when < until - np.timedelta64(12, "h")))
    return (learn[::12], np.flatnonzero(held)[::4]) if SMOKE else (learn, np.flatnonzero(held))


def wet(i):
    return T.target(T.ti[i])[:, :, T.COAST] >= T.WET


def logloss(p, y):
    p = np.clip(p.astype("f4"), 1e-4, 1 - 1e-4); return -np.where(y, np.log(p), np.log(1 - p))


def coast(nets, i):
    return np.mean([T.predict(n, i)[:, :, T.COAST].astype("f4") for n in nets], 0)


def train(until, seed, label):
    torch.manual_seed(seed); np.random.seed(seed); r = np.random.default_rng(seed); net = T.Net().to(T.DEV); learn, held = split(until, seed); n = len(learn) // BS
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=2e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ROUNDS * n, pct_start=.15); sca = torch.amp.GradScaler("cuda", enabled=T.DEV == "cuda")
    vi = held[::max(1, len(held) // (200 if SMOKE else 2400))]; vy = wet(vi); best = (9., None); bad = 0
    T.log(f"{label} seed {seed}: learns from {len(learn)} samples up to {T.when[learn[-1]]}, {len(held)} kept aside")
    for e in range(ROUNDS):
        net.train(); tot = 0.; perm = r.permutation(learn)
        for j in range(0, n * BS, BS):
            i = np.sort(perm[j:j + BS]); x, h, mf, sc = T.batch(i); drop = (torch.rand_like(h) < .08).float(); drop[:, 0] = 0      # sometimes lose older frames, as in live use
            y = torch.from_numpy(T.target(T.ti[i])).to(T.DEV); w = torch.from_numpy(T.w_all[i]).to(T.DEV)[:, None, None, None] * (T.seen_t + 3 * T.coast_t)
            with torch.autocast(T.DEV, enabled=T.DEV == "cuda"):
                p = net(x, h * (1 - drop), mf, sc)
            p = p.float(); l = F.binary_cross_entropy_with_logits(p[:, :, 0], (y >= T.WET).float(), reduction="none") + .5 * F.binary_cross_entropy_with_logits(p[:, :, 1], (y >= T.HEAVY).float(), reduction="none")
            l = (l * w).sum() / w.expand_as(l).sum(); opt.zero_grad(set_to_none=True); sca.scale(l).backward(); sca.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 1.); sca.step(opt); sca.update(); sch.step(); tot += l.item()
        v = float(logloss(coast([net], vi), vy).mean()); bad = 0 if v < best[0] else bad + 1
        if not bad:
            best = (v, {k: a.detach().cpu().clone() for k, a in net.state_dict().items()})
        T.log(f"{label} seed {seed} round {e + 1}/{ROUNDS} loss {tot / n:.4f} kept aside {v:.4f}{' *' if not bad else ''}")
        if bad >= PATIENCE:
            break
    net.load_state_dict(best[1]); return net, held


def cuts(p, y):                                        # best yes/no limit for each hour
    return [float(T.cut_for(p[:, k], y[:, k], np.arange(.1, .7, .025))) for k in K]


def check(old, res):
    """Both models on July to December 2026, which neither has seen."""
    pairs = [train(CHECK0, s, "check") for s in SEEDS]; te = np.flatnonzero(T.when >= CHECK0); new = [n for n, _ in pairs]
    sel = [h[T.when[h] >= T.VAL0] for _, h in pairs]; ys = np.concatenate([wet(i) for i in sel]); y = wet(te)
    cut = {OLD: cuts(np.concatenate([coast(old, i) for i in sel]), ys), NEW: cuts(np.concatenate([coast([n], i) for n, i in zip(new, sel)]), ys)}      # both on the same days, unseen by both
    p = {OLD: coast(old, te), NEW: coast(new, te)}; dec = {m: p[m] >= np.array(cut[m])[None, :, None] for m in p}; L = {m: logloss(p[m], y) for m in p}
    bc = int(np.flatnonzero(np.flatnonzero(T.COAST.ravel()) == T.BUDVA[0] * T.BOX + T.BUDVA[1])[0]); g = np.stack([T.gauge[T.ti[te] // 2 + k] for k in K], 1); ok = np.isfinite(g) & (T.ti[te] % 2 == 0)[:, None]; gy = g >= T.WET
    d = T.ti[te] // 48; days, di = np.unique(d, return_inverse=True); B = np.random.default_rng(1).integers(0, len(days), (2000, len(days)))
    by = lambda a: np.bincount(di, a.reshape(len(di), -1).sum(1), len(days)); rng = lambda s: np.round(np.nanpercentile(s, [5, 95]), 1).tolist()

    def less(a, b):                                    # by how many % the error fell, and its 90 % range over whole days
        a, b = by(a), by(b); return [round(float(100 * (1 - b.sum() / a.sum())), 1)] + rng(100 * (1 - b[B].sum(1) / a[B].sum(1)))

    def score(a, b):
        return round(float(T.csi(a, b)[0]), 3)
    res["check"] = {"from": str(T.when[te][0]), "to": str(T.when[te][-1]), "days": len(days),
                    "coast": {m: [score(dec[m][:, k], y[:, k]) for k in K] for m in p}, "budva": {m: [score(dec[m][ok[:, k], k, bc], gy[ok[:, k], k]) for k in K] for m in p},
                    "error": {m: [round(float(L[m][:, k].mean()), 4) for k in K] for m in p}, "error_fell_percent": [less(L[OLD][:, k], L[NEW][:, k]) for k in K], "error_fell_all": less(L[OLD], L[NEW]),
                    "error_fell_budva": less(*[np.where(ok, logloss(p[m][:, :, bc], gy), 0) for m in (OLD, NEW)])}
    c = res["check"]; a = c["error_fell_all"]; res["verdict"] = "NEWER DATA HELPS" if a[1] > 0 else "NEWER DATA HURTS" if a[2] < 0 else "NO CLEAR DIFFERENCE"
    print(f"\nCheck on {c['from'][:10]} to {c['to'][:10]}, unseen by both\n")
    for k_, head in (("coast", "Rain hours right, coast (CSI)"), ("budva", "Rain hours right, your station"), ("error", "Error on the coast, lower = better")):
        print(f"{head:36s}" + "".join(f"  +{k + 1} h  " for k in K))
        for m in p:
            print(f"  {m:34s}" + "".join(f" {x:.4f}" if k_ == "error" else f" {x:.3f} " for x in c[k_][m]))
    print("\nError fell by (%, 90 % range), hour by hour:", c["error_fell_percent"]); print("all hours, coast:", a, "| your station:", c["error_fell_budva"]); print("\nVERDICT:", res["verdict"], flush=True)


def final(res):
    """Everything up to the last day. Its own test is the rain that comes next."""
    end = T.when[-1] + np.timedelta64(1, "D"); nets, P, Y = [], [], []
    for s in SEEDS:
        n, h = train(end, s, "final"); nets.append(n); P.append(coast([n], h)); Y.append(wet(h)); torch.save([x.state_dict() for x in nets], f"{HERE}/coast_net_2026.pt")
    P, Y = np.concatenate(P), np.concatenate(Y); e = [0, .05, .2, .4, .6, .8, 1.01]
    res["final"] = {"data_to": str(T.when[-1]), "cuts": cuts(P, Y), "error_kept_aside": [round(float(logloss(P[:, k], Y[:, k]).mean()), 4) for k in K],
                    "said_and_happened": [[round(float(P[b].mean()), 2), round(float(Y[b].mean()), 2), int(b.sum())] for b in ((P >= u) & (P < v) for u, v in zip(e, e[1:])) if b.any()]}
    print("\nFinal model, on the days each network kept aside\nchance it gave -> how often it rained:", ", ".join(f"{100 * a:.0f} % -> {100 * b:.0f} %" for a, b, _ in res["final"]["said_and_happened"]), flush=True)


def main():
    old, res = [], {}
    for sd in torch.load(f"{HERE}/coast_net.pt", map_location="cpu"):
        n = T.Net().to(T.DEV); n.load_state_dict(sd); old.append(n)
    if not SMOKE:                                      # the current model must give the same numbers as when it was trained
        vi = T.va[::8]; v = [round(float(logloss(T.predict(n, vi)[:, :, T.COAST], wet(vi)).mean()), 4) for n in old]; T.log("current model:", v, "(expected 0.1296, 0.1321, 0.1301)")
        assert np.abs(np.array(v) - [.1296, .1321, .1301]).max() < .002, "The current model gives other numbers than on 23 December"
    save = lambda: json.dump(res, open(f"{HERE}/final_result.json", "w"), indent=1)
    check(old, res); save(); final(res); save(); T.log("saved final_result.json and coast_net_2026.pt")


if __name__ == "__main__":
    main()
