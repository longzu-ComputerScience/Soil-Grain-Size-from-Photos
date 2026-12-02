# EXP-027 kernel 2: ablation chain on extraction v2 (see experiments/EXP027_PREREGISTRATION_2026-11-10.md).
# Gated-attention MIL over multi-scale DINOv2 tiles, softmax-cumsum CDF head, interval-censored EMD loss.
import os, json, gzip, base64, time, hashlib
import numpy as np, pandas as pd, torch, torch.nn as nn

PAY = json.loads(gzip.decompress(base64.b64decode(META_B64)).decode())
OUT = "/kaggle/working"; dev = "cuda"
CUTS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
LW = np.diff(np.log10(np.array([float(c) for c in CUTS])))
W11 = torch.tensor(np.r_[LW, 0.0], dtype=torch.float32, device=dev)


def find(name):
    for r, ds, fs in os.walk("/kaggle/input"):
        if name in fs:
            return os.path.join(r, name)
    raise FileNotFoundError(name)


IMG = pd.DataFrame(json.load(open(find("emb_meta.json")))["images"])
labels = pd.read_csv(find("Training_labels_updated.csv"), dtype={"sample_id": str}).set_index("sample_id")
KIDS = list(labels.index); YK = labels.loc[KIDS, CUTS].to_numpy(float) / 100.0
FB = pd.DataFrame(PAY["frdr_bounds"]).set_index("sample_id")
UCL = {d["sample_id"]: (np.array(d["lo"]) / 100, np.array(d["hi"]) / 100) for d in PAY["ucl_dev_labels"]}
TEST_IDS = sorted(IMG[IMG.source == "kaggle_test"].sample_id.unique())
SCALE_IDX = {2: 0, 4: 1, 10: 2}


def bag_key(row):
    if row.source == "frdr":
        return ("frdr_moist" if row.moisture == "moist" else "frdr", row.sample_id)
    return (row.source, row.sample_id)


def build_bags(enc, scales, cam=False):
    B = {}
    meta = IMG.set_index("img_id")
    for s in scales:
        z = np.load(find(f"emb_{enc}_s{s}.npz")); emb, img = z["emb"], z["img"]
        rows = meta.loc[img]
        flag = np.zeros((len(emb), 3), np.float32); flag[:, SCALE_IDX[s]] = 1.0
        x = np.concatenate([emb.astype(np.float32), flag], 1)
        keys = [bag_key(r) for r in rows.itertuples()]
        if cam:
            keys = [(k[0] + "|" + c, k[1]) for k, c in zip(keys, rows.camera.values)]
        df = pd.DataFrame({"k": keys})
        for k, idx in df.groupby("k").indices.items():
            B.setdefault(k, []).append(x[idx])
    return {k: np.concatenate(v) for k, v in B.items()}


def soil_folds(ids, k=5, seed=20261110):
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(f"{seed}:{ids[i]}".encode()).hexdigest())
    return [np.array(sorted(order[j::k])) for j in range(k)]


class MIL(nn.Module):
    def __init__(s, d_in, d=256, p=0.25):
        super().__init__()
        s.norm = nn.LayerNorm(d_in); s.enc = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(p))
        s.V = nn.Linear(d, 128); s.U = nn.Linear(d, 128); s.w = nn.Linear(128, 1); s.head = nn.Linear(d, 11)

    def forward(s, x, m):
        h = s.enc(s.norm(x))
        a = s.w(torch.tanh(s.V(h)) * torch.sigmoid(s.U(h))).squeeze(-1).masked_fill(~m, -1e4)
        z = (torch.softmax(a, 1).unsqueeze(-1) * h).sum(1)
        return torch.cumsum(torch.softmax(s.head(z), -1), -1)


def loss_fn(F, lo, hi, wt, eps=0.005):
    d = torch.relu(lo - F) + torch.relu(F - hi)
    return (((torch.sqrt(d * d + eps * eps) - eps) * W11).sum(1) * wt).sum() / wt.sum()


def pad(xs, T, rng, train):
    X = np.zeros((len(xs), T, xs[0].shape[1]), np.float32); M = np.zeros((len(xs), T), bool)
    for i, x in enumerate(xs):
        if len(x) > T:
            x = x[rng.choice(len(x), T, replace=False)] if train else x[np.linspace(0, len(x) - 1, T).astype(int)]
        X[i, :len(x)] = x; M[i, :len(x)] = True
    return torch.from_numpy(X).to(dev), torch.from_numpy(M).to(dev)


def train_predict(Xtr, lo, hi, Xev, seed, epochs=60, T=48, bs=16):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = MIL(Xtr[0].shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * ((len(Xtr) + bs - 1) // bs))
    lo_t = torch.tensor(lo, dtype=torch.float32, device=dev); hi_t = torch.tensor(hi, dtype=torch.float32, device=dev)
    w_t = torch.ones(len(Xtr), device=dev)
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; x, m = pad([Xtr[j] for j in b], T, rng, True)
            l = loss_fn(net(x, m), lo_t[b], hi_t[b], w_t[b]); opt.zero_grad(); l.backward(); opt.step(); sched.step()
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Xev), 32):
            x, m = pad(Xev[i:i + 32], 384, rng, False); out.append(net(x, m).cpu().numpy())
    F = np.maximum.accumulate(np.clip(np.concatenate(out), 0, 1), 1); F[:, -1] = 1.0
    return F


def ens(Xtr, lo, hi, Xev, seeds=(0, 1, 2)):
    return np.mean([train_predict(Xtr, lo, hi, Xev, s) for s in seeds], 0)


def emd(Y, P): return (np.abs(Y - P)[:, :-1] * LW).sum(1) * 100
def iemd(P, lo, hi): return ((np.maximum(lo - P, 0) + np.maximum(P - hi, 0))[:, :-1] * LW).sum(1) * 100


def frdr_parts(B, moist):
    fids = sorted(s for (src, s) in B if src == "frdr" and s in FB.index)
    lo = FB.loc[fids, [f"lo_{c}" for c in CUTS]].to_numpy(float) / 100; hi = FB.loc[fids, [f"hi_{c}" for c in CUTS]].to_numpy(float) / 100
    Xm = {s: B[("frdr_moist", s)] for s in fids if moist and ("frdr_moist", s) in B}
    return fids, [B[("frdr", s)] for s in fids], lo, hi, Xm


def frdr_train_rows(fids, Xf, lo, hi, Xm, idx):
    X = [Xf[i] for i in idx]; L = [lo[i] for i in idx]; H = [hi[i] for i in idx]
    for i in idx:
        if fids[i] in Xm:
            X.append(Xm[fids[i]]); L.append(lo[i]); H.append(hi[i])
    return X, np.array(L), np.array(H)


def evaluate(name, enc, scales, moist, seeds=(0, 1, 2), camera=False):
    t0 = time.time(); r = {"enc": enc, "scales": scales, "moist": moist}
    B = build_bags(enc, scales)
    fids, Xf, lof, hif, Xm = frdr_parts(B, moist)
    # A: FRDR 5-fold CV on dry bags
    P = np.zeros_like(lof)
    for va in soil_folds(fids):
        tr = np.setdiff1d(np.arange(len(fids)), va)
        X, L, H = frdr_train_rows(fids, Xf, lof, hif, Xm, tr)
        P[va] = ens(X, L, H, [Xf[i] for i in va], seeds)
    lb = iemd(P, lof, hif); sandy = (lof[:, 6] >= 0.80) & (hif[:, 3] <= 0.35)
    r["A_frdr_cv"] = {"interval_emd_lb": float(lb.mean()), "sandy": float(lb[sandy].mean()), "n": len(fids)}
    # C: FRDR -> Kaggle (no Kaggle soil in training)
    Xk = [B[("kaggle_train", s)] for s in KIDS]
    X, L, H = frdr_train_rows(fids, Xf, lof, hif, Xm, np.arange(len(fids)))
    Pc = ens(X, L, H, Xk, seeds); ec = emd(YK, Pc)
    r["C_frdr_to_kaggle"] = float(ec.mean()); r["C_per_sample"] = dict(zip(KIDS, ec.round(2).tolist()))
    # D: Kaggle LOSO with all FRDR rows
    oof = np.zeros_like(YK)
    for i in range(len(KIDS)):
        tr = [j for j in range(len(KIDS)) if j != i]
        oof[i] = ens([Xk[j] for j in tr] + X, np.vstack([YK[tr], L]), np.vstack([YK[tr], H]), [Xk[i]], seeds)[0]
    e = emd(YK, oof)
    r["D_loso"] = {"mean": float(e.mean()), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)),
                   "max": float(e.max()), "per_sample": dict(zip(KIDS, e.round(2).tolist()))}
    r["composite"] = (r["D_loso"]["mean"] + r["C_frdr_to_kaggle"]) / 2
    pd.DataFrame(oof * 100, index=KIDS, columns=CUTS).assign(sample_emd=e).to_csv(f"{OUT}/oof_{name}.csv")
    # full model: all Kaggle + all FRDR -> UCL dev + test
    Xall = Xk + X; Lall = np.vstack([YK, L]); Hall = np.vstack([YK, H])
    uids = sorted(s for (src, s) in B if src == "ucl_dev" and s in UCL)
    Pu = ens(Xall, Lall, Hall, [B[("ucl_dev", s)] for s in uids], seeds)
    ulo = np.array([UCL[s][0] for s in uids]); uhi = np.array([UCL[s][1] for s in uids])
    r["UCL_dev"] = {"n": len(uids), "mae_0.063": float(np.abs(Pu[:, 3] - ulo[:, 3]).mean() * 100),
                    "mae_2mm": float(np.abs(Pu[:, 6] - ulo[:, 6]).mean() * 100),
                    "bias_2mm": float((Pu[:, 6] - ulo[:, 6]).mean() * 100), "interval_emd_lb": float(iemd(Pu, ulo, uhi).mean())}
    r["UCL_dev"]["sum_mae"] = r["UCL_dev"]["mae_0.063"] + r["UCL_dev"]["mae_2mm"]
    Pt = ens(Xall, Lall, Hall, [B[("kaggle_test", s)] for s in TEST_IDS], seeds)
    pd.DataFrame(Pt * 100, index=TEST_IDS, columns=CUTS).to_csv(f"{OUT}/test_{name}.csv")
    if camera:
        BC = build_bags(enc, scales, cam=True); cam = {}
        paired = [s for s in KIDS if ("kaggle_train|Motorola Edge", s) in BC and ("kaggle_train|Samsung A52", s) in BC]
        Yp = labels.loc[paired, CUTS].to_numpy(float) / 100
        for a, b in (("Motorola Edge", "Samsung A52"), ("Samsung A52", "Motorola Edge")):
            Pp = np.zeros_like(Yp)
            for i, s in enumerate(paired):
                tr = [j for j in range(len(paired)) if j != i]
                Pp[i] = ens([BC[("kaggle_train|" + a, paired[j])] for j in tr] + X, np.vstack([Yp[tr], L]), np.vstack([Yp[tr], H]),
                            [BC[("kaggle_train|" + b, s)]], seeds)[0]
            cam[f"{a}->{b}"] = float(emd(Yp, Pp).mean())
        r["camera"] = cam; r["camera_mean"] = float(np.mean(list(cam.values())))
    r["seconds"] = round(time.time() - t0)
    print(name, json.dumps({k: v for k, v in r.items() if k not in ("C_per_sample",) and not isinstance(v, dict) or k in ("A_frdr_cv", "UCL_dev")}),
          "LOSO", round(r["D_loso"]["mean"], 2), flush=True)
    return r


RES = {}
def save():
    json.dump(RES, open(f"{OUT}/exp027_results.json", "w"), indent=1)


VARIANTS = {"B0": ("base", [2, 4], False), "B1_moist": ("base", [2, 4], True),
            "B2_s10": ("base", [2, 4, 10], False), "B3_large": ("large", [2, 4], False)}
for name, (enc, sc, moist) in VARIANTS.items():
    RES[name] = evaluate(name, enc, sc, moist); save()

b0 = RES["B0"]; accepted = []
for name in ("B1_moist", "B2_s10", "B3_large"):
    v = RES[name]
    not_worse = v["composite"] <= b0["composite"] + 1.0
    gain = (v["composite"] <= b0["composite"] - 1.0 or v["A_frdr_cv"]["interval_emd_lb"] <= 0.95 * b0["A_frdr_cv"]["interval_emd_lb"]
            or v["UCL_dev"]["sum_mae"] <= 0.90 * b0["UCL_dev"]["sum_mae"])
    v["accepted"] = bool(not_worse and gain)
    if v["accepted"]:
        accepted.append(name)
RES["accepted"] = accepted; save()
enc = "large" if "B3_large" in accepted else "base"
sc = [2, 4, 10] if "B2_s10" in accepted else [2, 4]
moist = "B1_moist" in accepted
RES["B4_combo"] = evaluate("B4_combo", enc, sc, moist, seeds=(0, 1, 2, 3, 4), camera=True); save()
print("accepted", accepted, "done")
