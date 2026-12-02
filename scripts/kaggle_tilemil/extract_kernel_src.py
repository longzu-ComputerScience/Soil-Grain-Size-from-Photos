# EXP-025 kernel 1: frozen DINOv2-base tile embeddings at fixed physical scales.
# Runs on Kaggle GPU. No labels are read here. FRDR originals are streamed and
# never written to disk; only tile embeddings are saved.
import os, io, json, gzip, base64, time, unicodedata, threading, queue, hashlib
import numpy as np, cv2, requests, torch
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor

Image.MAX_IMAGE_PIXELS = 200_000_000
META = json.loads(gzip.decompress(base64.b64decode(META_B64)).decode())
OUT = "/kaggle/working"
FRDR_PPMM = 1000.0 / 39.4
SCALES = {2: 0.70, 4: 0.35, 10: 0.14}          # px/mm -> target PSF (mm)
SRC_PSF = {"kaggle_android": 0.22, "iphone": 0.09, "frdr": 0.06}
TILE = 224
STRIDE = {2: 112, 4: 112, 10: 224}
MAX_TILES = {2: 64, 4: 96, 10: 128}
dev = "cuda"

# ---------------- image helpers (same logic as src/physcale_features.py) ----------
def tray_mask_core(rgb, ppmm, source):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    k = max(3, int(round(2.0 * ppmm)) | 1)
    hsv = cv2.blur(hsv, (k, k))
    H = hsv[..., 0].astype(np.int16); S = hsv[..., 1] / 255.0; V = hsv[..., 2] / 255.0
    blue = (H >= 85) & (H <= 135) & (S > 0.18); black = V < 0.13; white = (V > 0.80) & (S < 0.09)
    cand = (white | black) if source == "frdr" else (blue | black | white)
    cand = cand.astype(np.uint8)
    r = max(1, int(round(3.0 * ppmm)))
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1)))
    n, lab = cv2.connectedComponents(cand, connectivity=8)
    if n <= 1:
        mask = np.zeros(cand.shape, bool)
    else:
        border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])); border = border[border > 0]
        mask = np.isin(lab, border)
        g = max(1, int(round(3.0 * ppmm)))
        mask = cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*g+1, 2*g+1))) > 0
    m = int(round(0.04 * min(mask.shape)))
    mask[:m] = True; mask[-m:] = True; mask[:, :m] = True; mask[:, -m:] = True
    return mask

def tray_mask(rgb, ppmm, source):
    f = 2.0 / ppmm
    small = cv2.resize(rgb, (max(8, round(rgb.shape[1]*f)), max(8, round(rgb.shape[0]*f))), interpolation=cv2.INTER_AREA)
    m = tray_mask_core(small, 2.0, source)
    return cv2.resize(m.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0

def harmonize(img, valid, s, psf, src_psf, gray=True):
    """PSF-harmonized; gray -> flat-field contrast-normalized uint8; rgb -> blurred only."""
    add = np.sqrt(max(psf**2 - src_psf**2, 0.0)) * s
    x = img.astype(np.float32) / 255.0
    if add > 0.3:
        x = cv2.GaussianBlur(x, (0, 0), add)
    if not gray:
        return np.clip(x * 255, 0, 255).astype(np.uint8)
    g = x[..., 0] * 0.299 + x[..., 1] * 0.587 + x[..., 2] * 0.114
    w = valid.astype(np.float32); f = 1.0 / s
    sz = (max(8, round(g.shape[1]*f)), max(8, round(g.shape[0]*f)))
    gs = cv2.resize(g, sz, interpolation=cv2.INTER_AREA); ws = cv2.resize(w, sz, interpolation=cv2.INTER_AREA)
    num = cv2.GaussianBlur(gs*ws, (0, 0), 12.5); den = cv2.GaussianBlur(ws, (0, 0), 12.5)
    local = cv2.resize(num/np.maximum(den, 1e-3), (g.shape[1], g.shape[0]), interpolation=cv2.INTER_LINEAR)
    rel = g / np.maximum(local, 0.02) - 1.0
    v = rel[valid]; med = np.median(v); mad = np.median(np.abs(v-med))*1.4826 + 1e-4
    z = np.clip((rel - med) / mad, -3.2, 3.2)
    g8 = np.clip(128 + 40 * z, 0, 255).astype(np.uint8)
    return np.repeat(g8[..., None], 3, axis=2)

def tiles_of(img, mask, s, seed):
    H, W = mask.shape; st = STRIDE[s]; out = []; pos = []
    for y in range(0, H - TILE + 1, st):
        for x in range(0, W - TILE + 1, st):
            if mask[y:y+TILE, x:x+TILE].mean() < 0.10:
                out.append(img[y:y+TILE, x:x+TILE]); pos.append((y / s, x / s))
    if len(out) > MAX_TILES[s]:
        rng = np.random.default_rng(seed); keep = np.sort(rng.choice(len(out), MAX_TILES[s], replace=False))
        out = [out[i] for i in keep]; pos = [pos[i] for i in keep]
    return out, pos

# ---------------- encoder ----------------
from transformers import AutoModel
model = AutoModel.from_pretrained("facebook/dinov2-base", torch_dtype=torch.float16).to(dev).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

@torch.inference_mode()
def embed(tiles):
    res = []
    for i in range(0, len(tiles), 128):
        b = torch.from_numpy(np.stack(tiles[i:i+128])).to(dev).permute(0, 3, 1, 2).float() / 255.0
        b = ((b - MEAN) / STD).half()
        h = model(pixel_values=b).last_hidden_state
        res.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy().astype(np.float16))
    return np.concatenate(res) if res else np.zeros((0, 1536), np.float16)

STORE = {}   # (variant, scale) -> lists
def add(variant, s, emb, img_id, pos):
    d = STORE.setdefault(f"{variant}_s{s}", {"emb": [], "img": [], "pos": []})
    d["emb"].append(emb); d["img"] += [img_id] * len(emb); d["pos"] += pos

IMAGES = []
def process(rgb, ppm_now, native_ppm, source, img_id):
    for s, psf in SCALES.items():
        if native_ppm < s * 0.95:
            continue
        f = s / ppm_now
        img = cv2.resize(rgb, (round(rgb.shape[1]*f), round(rgb.shape[0]*f)), interpolation=cv2.INTER_AREA)
        mask = tray_mask(img, s, source)
        src_psf = max(SRC_PSF[source], 0.5 / native_ppm)
        seed = int(hashlib.sha256(f"{img_id}:{s}".encode()).hexdigest()[:8], 16)
        g = harmonize(img, ~mask, s, psf, src_psf, gray=True)
        t, pos = tiles_of(g, mask, s, seed)
        add("gray", s, embed(t), img_id, pos)
        if s == 4:
            c = harmonize(img, ~mask, s, psf, src_psf, gray=False)
            t, pos = tiles_of(c, mask, s, seed)
            add("rgb", s, embed(t), img_id, pos)

t0 = time.time()
# ---------------- Kaggle images ----------------
roots = {}
for root, dirs, files in os.walk("/kaggle/input"):
    for fn in files:
        roots[unicodedata.normalize("NFC", fn)] = os.path.join(root, fn)
for r in META["kaggle_images"]:
    p = roots[r["name"]]
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB"); rgb = np.asarray(im)
    src = "iphone" if r["split"] == "test" else "kaggle_android"
    img_id = len(IMAGES)
    IMAGES.append({"img_id": img_id, "source": "kaggle_" + r["split"], "sample_id": r["sample_id"], "name": r["name"],
                   "camera": r["camera"], "native_ppm": r["ppm"]})
    process(rgb, r["ppm"], r["ppm"], src, img_id)
print("kaggle done", time.time() - t0, flush=True)

# ---------------- FRDR images (streamed) ----------------
sess = requests.Session(); sess.headers["User-Agent"] = "soil-gsd-research/1.0 (CC-BY-4.0 dataset reuse)"
def fetch(e):
    for attempt in range(4):
        try:
            r = sess.get(e["url"], timeout=(20, 180)); r.raise_for_status(); blob = r.content
            sha = hashlib.sha256(blob).hexdigest()
            with Image.open(io.BytesIO(blob)) as im:
                w, h = im.size; im.draft("RGB", (w // 2, h // 2)); sc = im.size[0] / w
                rgb = np.asarray(im.convert("RGB"))
            return e, rgb, FRDR_PPMM * sc, sha, None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"; time.sleep(5 * (attempt + 1))
    return e, None, None, None, err

fails = []
with ThreadPoolExecutor(8) as ex:
    for i, (e, rgb, ppm_now, sha, err) in enumerate(ex.map(fetch, META["frdr_entries"])):
        if rgb is None:
            fails.append({"name": e["source_name"], "error": err}); continue
        img_id = len(IMAGES)
        IMAGES.append({"img_id": img_id, "source": "frdr", "sample_id": e["sample_id"], "name": e["source_name"],
                       "camera": "Canon_EOS_R5", "native_ppm": FRDR_PPMM, "tray_rank": e["tray_rank"],
                       "moisture": e["moisture"], "source_sha256": sha})
        process(rgb, ppm_now, FRDR_PPMM, "frdr", img_id)
        if i % 40 == 0:
            print("frdr", i, round(time.time() - t0), flush=True)

for k, d in STORE.items():
    np.savez_compressed(f"{OUT}/emb_{k}.npz", emb=np.concatenate(d["emb"]), img=np.array(d["img"], np.int32),
                        pos=np.array(d["pos"], np.float32))
    print(k, sum(len(e) for e in d["emb"]), "tiles")
json.dump({"images": IMAGES, "fails": fails, "seconds": time.time() - t0,
           "scales_psf": SCALES, "stride": STRIDE, "max_tiles": MAX_TILES, "encoder": "facebook/dinov2-base fp16 CLS+meanpatch"},
          open(f"{OUT}/emb_meta.json", "w"))
print("done", time.time() - t0, "fails", len(fails))
