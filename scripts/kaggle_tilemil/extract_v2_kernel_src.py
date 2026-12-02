# EXP-027 kernel 1: frozen DINOv2-base AND -large tile embeddings at 2/4/10 px/mm (grayscale,
# PSF-harmonized, tray-masked). Sources: Kaggle train/test, FRDR (all dry trays + 1 moist tray per
# soil, streamed, never stored), UCL non-sealed dev photos (HTTP Range per ZIP member, golf-ball PPM).
# No labels are read here. The 12 sealed UCL holdout samples are excluded from META.
import os, io, json, gzip, base64, time, unicodedata, hashlib, zlib, struct
import numpy as np, cv2, requests, torch
from PIL import Image, ImageOps
from concurrent.futures import ThreadPoolExecutor

Image.MAX_IMAGE_PIXELS = 200_000_000
META = json.loads(gzip.decompress(base64.b64decode(META_B64)).decode())
OUT = "/kaggle/working"
FRDR_PPMM = 1000.0 / 39.4
SCALES = {2: 0.70, 4: 0.35, 10: 0.14}          # px/mm -> target PSF (mm)
SRC_PSF = {"kaggle_android": 0.22, "iphone": 0.09, "frdr": 0.06, "ucl": 0.09}
TILE = 224
STRIDE = {2: 112, 4: 112, 10: 224}
MAX_TILES = {2: 64, 4: 96, 10: 96}
GOLF_MM = 42.67
dev = "cuda"
cv2.setNumThreads(1)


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


def ucl_mask(rgb, ppmm):
    """UCL: sediment spread on a white tray over wooden boards; keep only non-white pixels inside the tray."""
    f = 2.0 / ppmm
    sm = cv2.resize(rgb, (round(rgb.shape[1]*f), round(rgb.shape[0]*f)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV); H = hsv[..., 0]; S = hsv[..., 1] / 255.0; V = hsv[..., 2] / 255.0
    white = (S < 0.18) & (V > 0.62)
    wc = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(wc)
    tray = np.zeros_like(wc)
    if n > 1:
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(tray, cs, -1, 1, -1)
        tray = cv2.erode(tray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    ball = cv2.dilate(((H >= 20) & (H <= 40) & (S > 0.43) & (V > 0.47)).astype(np.uint8), np.ones((9, 9), np.uint8))
    bg = (tray == 0) | white | (ball > 0)
    return cv2.resize(bg.astype(np.uint8), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST) > 0


def golf_ppm(rgb):
    f = 0.25
    sm = cv2.resize(rgb, (round(rgb.shape[1]*f), round(rgb.shape[0]*f)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV)
    m = ((hsv[..., 0] >= 20) & (hsv[..., 0] <= 40) & (hsv[..., 1] > 110) & (hsv[..., 2] > 120)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    (_, _), r = cv2.minEnclosingCircle(max(cs, key=cv2.contourArea))
    if r < 10 or st[i, cv2.CC_STAT_AREA] < 0.6 * np.pi * r * r:
        return None
    return (2 * r / f) / GOLF_MM


def harmonize(img, valid, s, psf, src_psf):
    add = np.sqrt(max(psf**2 - src_psf**2, 0.0)) * s
    x = img.astype(np.float32) / 255.0
    if add > 0.3:
        x = cv2.GaussianBlur(x, (0, 0), add)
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


def prepare(rgb, ppm_now, native_ppm, source, key):
    """CPU part (runs in worker threads): per scale -> (uint8 tiles, positions)."""
    out = {}
    for s, psf in SCALES.items():
        if native_ppm < s * 0.95:
            continue
        f = s / ppm_now
        img = cv2.resize(rgb, (round(rgb.shape[1]*f), round(rgb.shape[0]*f)), interpolation=cv2.INTER_AREA)
        mask = ucl_mask(img, s) if source == "ucl" else tray_mask(img, s, source)
        if mask.mean() > 0.97:
            continue
        src_psf = max(SRC_PSF[source], 0.5 / native_ppm)
        seed = int(hashlib.sha256(f"{key}:{s}".encode()).hexdigest()[:8], 16)
        t, pos = tiles_of(harmonize(img, ~mask, s, psf, src_psf), mask, s, seed)
        if t:
            out[s] = (np.stack(t), pos)
    return out


from transformers import AutoModel
ENC = {name: AutoModel.from_pretrained(hf, dtype=torch.float16).to(dev).eval()
       for name, hf in (("base", "facebook/dinov2-base"), ("large", "facebook/dinov2-large"))}
MEAN = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)


@torch.inference_mode()
def embed(model, tiles):
    res = []
    for i in range(0, len(tiles), 96):
        b = torch.from_numpy(tiles[i:i+96]).to(dev).permute(0, 3, 1, 2).float() / 255.0
        h = model(pixel_values=((b - MEAN) / STD).half()).last_hidden_state
        res.append(torch.cat([h[:, 0], h[:, 1:].mean(1)], 1).float().cpu().numpy().astype(np.float16))
    return np.concatenate(res)


STORE = {}; IMAGES = []
def store(prep, img_id):
    for s, (t, pos) in prep.items():
        for name, model in ENC.items():
            d = STORE.setdefault(f"{name}_s{s}", {"emb": [], "img": [], "pos": []})
            e = embed(model, t); d["emb"].append(e); d["img"] += [img_id] * len(e); d["pos"] += pos


t0 = time.time()
roots = {}
for root, dirs, files in os.walk("/kaggle/input"):
    for fn in files:
        roots[unicodedata.normalize("NFC", fn)] = os.path.join(root, fn)


def kaggle_job(r):
    with Image.open(roots[r["name"]]) as im:
        rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
    return r, prepare(rgb, r["ppm"], r["ppm"], "iphone" if r["split"] == "test" else "kaggle_android", r["name"])


with ThreadPoolExecutor(4) as ex:
    for r, prep in ex.map(kaggle_job, META["kaggle_images"]):
        img_id = len(IMAGES)
        IMAGES.append({"img_id": img_id, "source": "kaggle_" + r["split"], "sample_id": r["sample_id"], "name": r["name"],
                       "camera": r["camera"], "native_ppm": r["ppm"], "moisture": "na"})
        store(prep, img_id)
print("kaggle done", round(time.time() - t0), flush=True)

sess = requests.Session(); sess.headers["User-Agent"] = "soil-gsd-research/1.0 (CC-BY-4.0 dataset reuse)"


def get_range(url, a, b):
    r = sess.get(url, headers={"Range": f"bytes={a}-{b}"}, timeout=(20, 180)); r.raise_for_status()
    if r.status_code != 206:
        raise ValueError("server ignored Range")
    return r.content


def ucl_job(e):
    try:
        h = get_range(META["ucl_zip_url"], e["local_header_offset"], e["local_header_offset"] + 29)
        if h[:4] != b"PK\x03\x04":
            raise ValueError("bad local header")
        n, m = struct.unpack("<HH", h[26:30]); a = e["local_header_offset"] + 30 + n + m
        data = get_range(META["ucl_zip_url"], a, a + e["compressed_bytes"] - 1)
        raw = zlib.decompress(data, -15) if e["compression_method"] == 8 else data
        if (zlib.crc32(raw) & 0xFFFFFFFF) != e["crc32"]:
            raise ValueError("crc mismatch")
        with Image.open(io.BytesIO(raw)) as im:
            rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"))
        ppm = golf_ppm(rgb)
        if ppm is None:
            return e, None, None, "golf ball not found"
        if e["sample_id"] in QA_IDS:
            sm = cv2.resize(rgb, (round(rgb.shape[1] / ppm), round(rgb.shape[0] / ppm)), interpolation=cv2.INTER_AREA)
            mk = ucl_mask(sm, 1.0); ov = sm.copy(); ov[mk] = (ov[mk] * 0.35 + np.array([255, 0, 0]) * 0.65).astype(np.uint8)
            Image.fromarray(ov).save(f"{OUT}/qa_{e['name'][:-4]}_ppm{ppm:.2f}.jpg", quality=80)
        return e, ppm, prepare(rgb, ppm, ppm, "ucl", e["name"]), None
    except Exception as exc:
        return e, None, None, f"{type(exc).__name__}: {exc}"


QA_IDS = {u["sample_id"] for u in META["ucl_entries"][:4]}
fails = []
with ThreadPoolExecutor(4) as ex:
    for e, ppm, prep, err in ex.map(ucl_job, META["ucl_entries"]):
        if err:
            fails.append({"name": e["name"], "error": err}); continue
        img_id = len(IMAGES)
        IMAGES.append({"img_id": img_id, "source": "ucl_dev", "sample_id": e["sample_id"], "name": e["name"],
                       "camera": "iPhone 14 Pro", "native_ppm": ppm, "moisture": "na", "scales": sorted(prep)})
        store(prep, img_id)
print("ucl done", round(time.time() - t0), "fails", fails, flush=True)


def frdr_job(e):
    err = None
    for attempt in range(4):
        try:
            r = sess.get(e["url"], timeout=(20, 180)); r.raise_for_status(); blob = r.content
            sha = hashlib.sha256(blob).hexdigest()
            with Image.open(io.BytesIO(blob)) as im:
                w, h = im.size; im.draft("RGB", (w // 2, h // 2)); sc = im.size[0] / w
                rgb = np.asarray(im.convert("RGB"))
            del blob
            return e, sha, prepare(rgb, FRDR_PPMM * sc, FRDR_PPMM, "frdr", e["source_name"]), None
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"; time.sleep(5 * (attempt + 1))
    return e, None, None, err


with ThreadPoolExecutor(8) as ex:
    for i, (e, sha, prep, err) in enumerate(ex.map(frdr_job, META["frdr_entries"])):
        if err:
            fails.append({"name": e["source_name"], "error": err}); continue
        img_id = len(IMAGES)
        IMAGES.append({"img_id": img_id, "source": "frdr", "sample_id": e["sample_id"], "name": e["source_name"],
                       "camera": "Canon_EOS_R5", "native_ppm": FRDR_PPMM, "moisture": e["moisture"], "tray": e["tray"],
                       "source_sha256": sha})
        store(prep, img_id)
        if i % 100 == 0:
            print("frdr", i, round(time.time() - t0), flush=True)

for k, d in STORE.items():
    np.savez(f"{OUT}/emb_{k}.npz", emb=np.concatenate(d["emb"]), img=np.array(d["img"], np.int32),
             pos=np.array(d["pos"], np.float32))
    print(k, sum(len(e) for e in d["emb"]), "tiles", flush=True)
json.dump({"images": IMAGES, "fails": fails, "seconds": time.time() - t0, "scales_psf": SCALES, "stride": STRIDE,
           "max_tiles": MAX_TILES, "encoders": ["facebook/dinov2-base", "facebook/dinov2-large"], "tokens": "CLS+meanpatch fp16"},
          open(f"{OUT}/emb_meta.json", "w"))
print("done", round(time.time() - t0), "fails", len(fails))
