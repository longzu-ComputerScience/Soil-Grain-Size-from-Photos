# EXP-025 kernel 2: tile-MIL (gated-attention ABMIL vs mean pooling) on frozen DINOv2 tiles.
# Interval-censored official-EMD loss; soil-level bags; fixed a-priori hyperparameters.
import os, json, gzip, base64, time, hashlib
import numpy as np, pandas as pd, torch, torch.nn as nn

PAY = json.loads(gzip.decompress(base64.b64decode(META_B64)).decode())
OUT = "/kaggle/working"; dev = "cuda"
CUTS = ["0.002", "0.0063", "0.02", "0.063", "0.2", "0.63", "2", "6.3", "20", "63", "200"]
LW = np.diff(np.log10(np.array([float(c) for c in CUTS])))
W11 = torch.tensor(np.r_[LW, 0.0], dtype=torch.float32, device=dev)

def find(name):
    for r, ds, fs in os.walk("/kaggle/input"):
        if name in fs: return os.path.join(r, name)
    raise FileNotFoundError(name)

meta = json.load(open(find("emb_meta.json")))
IMG = pd.DataFrame(meta["images"])
labels = pd.read_csv(find("Training_labels_updated.csv"), dtype={"sample_id": str}).set_index("sample_id")
KIDS = list(labels.index); YK = labels.loc[KIDS, CUTS].to_numpy(float) / 100.0
FB = pd.DataFrame(PAY["frdr_bounds"]).set_index("sample_id")
TEST_IDS = sorted(IMG[IMG.source == "kaggle_test"].sample_id.unique())

def load(key):
    z = np.load(find(f"emb_{key}.npz")); return z["emb"], z["img"]

def bags(key):
    emb, img = load(key)
    src = IMG.set_index("img_id").loc[img]
    B = {}
    for (s, sid), idx in pd.DataFrame({"s": src.source.values, "sid": src.sample_id.values}).groupby(["s", "sid"]).indices.items():
        B[(s, sid)] = emb[idx].astype(np.float32)
    return B

def soil_folds(ids, k=5, seed=20261110):
    order = sorted(range(len(ids)), key=lambda i: hashlib.sha256(f"{seed}:{ids[i]}".encode()).hexdigest())
    return [np.array(sorted(order[j::k])) for j in range(k)]

class MIL(nn.Module):
    def __init__(s, d_in, attn, d=256, p=0.25):
        super().__init__()
        s.attn = attn; s.norm = nn.LayerNorm(d_in)
        s.enc = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Dropout(p))
        s.V = nn.Linear(d, 128); s.U = nn.Linear(d, 128); s.w = nn.Linear(128, 1)
        s.head = nn.Linear(d, 11)
    def forward(s, x, m):
        h = s.enc(s.norm(x))
        if s.attn:
            a = s.w(torch.tanh(s.V(h)) * torch.sigmoid(s.U(h))).squeeze(-1).masked_fill(~m, -1e4)
            a = torch.softmax(a, 1)
        else:
            a = m.float() / m.float().sum(1, keepdim=True)
        z = (a.unsqueeze(-1) * h).sum(1)
        return torch.cumsum(torch.softmax(s.head(z), -1), -1)

def loss_fn(F, lo, hi, wt, eps=0.005):
    d = torch.relu(lo - F) + torch.relu(F - hi)
    s = torch.sqrt(d * d + eps * eps) - eps
    return ((s * W11).sum(1) * wt).sum() / wt.sum()

def pad(list_x, T, rng, train):
    D = list_x[0].shape[1]; X = np.zeros((len(list_x), T, D), np.float32); M = np.zeros((len(list_x), T), bool)
    for i, x in enumerate(list_x):
        if len(x) > T:
            x = x[rng.choice(len(x), T, replace=False)] if train else x[np.linspace(0, len(x) - 1, T).astype(int)]
        X[i, :len(x)] = x; M[i, :len(x)] = True
    return torch.from_numpy(X).to(dev), torch.from_numpy(M).to(dev)

def train_predict(Xtr, lo, hi, wt, Xev, attn, seed, epochs=60, T=48, bs=16):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = MIL(Xtr[0].shape[1], attn).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * ((len(Xtr) + bs - 1) // bs))
    lo_t = torch.tensor(lo, dtype=torch.float32, device=dev); hi_t = torch.tensor(hi, dtype=torch.float32, device=dev)
    w_t = torch.tensor(wt, dtype=torch.float32, device=dev)
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; x, m = pad([Xtr[j] for j in b], T, rng, True)
            l = loss_fn(net(x, m), lo_t[b], hi_t[b], w_t[b]); opt.zero_grad(); l.backward(); opt.step(); sched.step()
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(Xev), 32):
            x, m = pad(Xev[i:i + 32], 256, rng, False); out.append(net(x, m).cpu().numpy())
    F = np.concatenate(out); F = np.maximum.accumulate(np.clip(F, 0, 1), 1); F[:, -1] = 1.0
    return F

def ens(Xtr, lo, hi, wt, Xev, attn, seeds=(0, 1, 2)):
    return np.mean([train_predict(Xtr, lo, hi, wt, Xev, attn, s) for s in seeds], 0)

def emd(Y, P): return (np.abs(Y - P)[:, :-1] * LW).sum(1) * 100
def iemd(P, lo, hi): return ((np.maximum(lo - P, 0) + np.maximum(P - hi, 0))[:, :-1] * LW).sum(1) * 100
def fmet(P, lo, hi):
    r = {"interval_emd_lb": float(iemd(P, lo, hi).mean())}
    for j in (5, 6, 8):
        e = (P[:, j] - lo[:, j]) * 100; r[f"mae_{CUTS[j]}"] = float(np.abs(e).mean()); r[f"bias_{CUTS[j]}"] = float(e.mean())
    return r


# ======================= EXP-026 =======================
RES = {}; t0 = time.time()
KW = len(KIDS) - 1  # Kaggle training soils per LOSO fold

def bags_cam(key):
    """Per-camera Kaggle-train bags (Motorola Edge / Samsung A52) for the paired proxy."""
    emb, img = load(key)
    src = IMG.set_index("img_id").loc[img]
    out = {}
    for (s, cam, sid), idx in pd.DataFrame({"s": src.source.values, "c": src.camera.values, "sid": src.sample_id.values}).groupby(["s", "c", "sid"]).indices.items():
        if s == "kaggle_train":
            out[(cam, sid)] = emb[idx].astype(np.float32)
    return out

def multiscale_bags():
    B2, B4 = bags("gray_s2"), bags("gray_s4")
    out = {}
    for k in set(B2) | set(B4):
        parts = []
        for B, flag in ((B2, 0.0), (B4, 1.0)):
            if k in B:
                x = B[k]; parts.append(np.c_[x, np.full((len(x), 1), flag, np.float32), np.full((len(x), 1), 1 - flag, np.float32)])
        out[k] = np.concatenate(parts)
    return out

def frdr_parts(B):
    fids = sorted(s for (src, s) in B if src == "frdr" and s in FB.index)
    Xf = [B[("frdr", s)] for s in fids]
    lof = FB.loc[fids, [f"lo_{c}" for c in CUTS]].to_numpy(float) / 100; hif = FB.loc[fids, [f"hi_{c}" for c in CUTS]].to_numpy(float) / 100
    return fids, Xf, lof, hif

def run_loso(Xk, Xf, lof, hif, wf, attn=True):
    oof = np.zeros_like(YK)
    for i in range(len(KIDS)):
        tr = [j for j in range(len(KIDS)) if j != i]
        Xt = [Xk[j] for j in tr] + Xf; lo = np.vstack([YK[tr], lof]); hi = np.vstack([YK[tr], hif])
        wt = np.r_[np.ones(len(tr)), np.full(len(Xf), wf)]
        oof[i] = ens(Xt, lo, hi, wt, [Xk[i]], attn)[0]
    return oof

VARIANTS = [("gray_s4", "balanced"), ("gray_s2", "balanced"), ("multiscale_s2s4", "balanced"), ("multiscale_s2s4", "w1")]
for key, wmode in VARIANTS:
    name = f"{key}_attn_{wmode}"; r = {}
    B = multiscale_bags() if key == "multiscale_s2s4" else bags(key)
    fids, Xf, lof, hif = frdr_parts(B)
    wf = KW / len(fids) if wmode == "balanced" else 1.0
    Xk = [B[("kaggle_train", s)] for s in KIDS]
    if key == "multiscale_s2s4" and wmode == "w1":
        Pc = ens(Xf, lof, hif, np.ones(len(Xf)), Xk, True); ec = emd(YK, Pc)
        r["C_frdr_to_kaggle"] = {"mean": float(ec.mean()), "median": float(np.median(ec)), "per_sample": dict(zip(KIDS, ec.round(2).tolist()))}
        print(name, "C", round(float(ec.mean()), 2), flush=True)
    oof = run_loso(Xk, Xf, lof, hif, wf)
    e = emd(YK, oof)
    r["D_loso"] = {"mean": float(e.mean()), "median": float(np.median(e)), "p90": float(np.percentile(e, 90)), "per_sample": dict(zip(KIDS, e.round(2).tolist()))}
    pd.DataFrame(oof * 100, index=KIDS, columns=CUTS).assign(sample_emd=e).to_csv(f"{OUT}/oof_{name}.csv")
    print(name, "LOSO", round(float(e.mean()), 3), round(time.time() - t0), flush=True)
    Xte = [B[("kaggle_test", s)] for s in TEST_IDS]
    Pt = ens(Xk + Xf, np.vstack([YK, lof]), np.vstack([YK, hif]), np.r_[np.ones(len(Xk)), np.full(len(Xf), KW / len(fids) if wmode == "balanced" else 1.0)], Xte, True)
    pd.DataFrame(Pt * 100, index=TEST_IDS, columns=CUTS).to_csv(f"{OUT}/test_{name}.csv")
    RES[name] = r
    json.dump(RES, open(f"{OUT}/exp026_results.json", "w"), indent=1)

# paired camera proxy (21 soils with both Motorola Edge and Samsung A52 photos), FRDR in training
for key, wmode in (("gray_s4", "w1"), ("gray_s4", "balanced"), ("gray_s2", "balanced")):
    name = f"{key}_attn_{wmode}"
    B = bags(key); BC = bags_cam(key); fids, Xf, lof, hif = frdr_parts(B)
    wf = KW / len(fids) if wmode == "balanced" else 1.0
    paired = [s for s in KIDS if ("Motorola Edge", s) in BC and ("Samsung A52", s) in BC]
    Yp = labels.loc[paired, CUTS].to_numpy(float) / 100
    cam = {}
    for a, b in (("Motorola Edge", "Samsung A52"), ("Samsung A52", "Motorola Edge")):
        P = np.zeros_like(Yp)
        for i, s in enumerate(paired):
            tr = [j for j in range(len(paired)) if j != i]
            Xt = [BC[(a, paired[j])] for j in tr] + Xf
            lo = np.vstack([Yp[tr], lof]); hi = np.vstack([Yp[tr], hif]); wt = np.r_[np.ones(len(tr)), np.full(len(Xf), (len(paired) - 1) / len(fids) if wmode == "balanced" else 1.0)]
            P[i] = ens(Xt, lo, hi, wt, [BC[(b, s)]], True)[0]
        cam[f"{a}->{b}"] = float(emd(Yp, P).mean())
    RES.setdefault(f"camera_{name}", {})["paired"] = cam; RES[f"camera_{name}"]["mean"] = float(np.mean(list(cam.values())))
    RES[f"camera_{name}"]["n_paired"] = len(paired)
    print("camera", name, cam, round(time.time() - t0), flush=True)
    json.dump(RES, open(f"{OUT}/exp026_results.json", "w"), indent=1)
print("done", round(time.time() - t0))
