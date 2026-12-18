"""Shoreline extraction, MADRID fine-tuning and change measurement.

Used by notebooks 05, 06 and 07. Builds on coastlib.py.
"""
from pathlib import Path
import json, random, time, gc, re
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import segmentation_models_pytorch as smp
import coastlib as cl

WATER, SEDIMENT, VEGETATION, OTHER = 0, 1, 2, 3
IGNORE = 255


# ============================================================ prediction
def load_model(run_dir, device):
    cfg = json.load(open(Path(run_dir) / "config.json"))
    model = cl.build_model(cfg["model"], cfg.get("n_classes", 4), pretrained=False).to(device)
    model.load_state_dict(torch.load(Path(run_dir) / "best.pt", map_location=device))
    model.eval()
    return model


@torch.no_grad()
def predict_large(model, img, device, tile=512, margin=64, batch=4, return_prob=False):
    """Classify an image of any size by sliding overlapping tiles.

    Each tile is predicted with a margin of context around it and only its
    centre is kept, which avoids visible seams between tiles.
    img: HxWx3 uint8. Returns an HxW uint8 class map (and optionally the
    water probability as float16).
    """
    h, w = img.shape[:2]
    step = tile - 2 * margin
    pad = margin
    H = -(-(h + 2 * pad - tile) // step) * step + tile
    W = -(-(w + 2 * pad - tile) // step) * step + tile
    canvas = np.zeros((H, W, 3), np.uint8)
    canvas[pad:pad + h, pad:pad + w] = img
    out = np.zeros((H, W), np.uint8)
    prob = np.zeros((H, W), np.float16) if return_prob else None
    coords = [(y, x) for y in range(0, H - tile + 1, step) for x in range(0, W - tile + 1, step)]
    amp = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    for i in range(0, len(coords), batch):
        cs = coords[i:i + batch]
        x = np.stack([canvas[y:y + tile, x:x + tile] for y, x in cs]).astype(np.float32) / 255.0
        x = (x - cl.IMAGENET_MEAN) / cl.IMAGENET_STD
        x = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(device)
        with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
            logits = cl.forward(model, x).float()
        cls = logits.argmax(1).cpu().numpy().astype(np.uint8)
        pw = torch.softmax(logits, 1)[:, WATER].cpu().numpy() if return_prob else None
        for k, (y, x0) in enumerate(cs):
            sl = (slice(y + margin, y + tile - margin), slice(x0 + margin, x0 + tile - margin))
            out[sl] = cls[k, margin:tile - margin, margin:tile - margin]
            if return_prob:
                prob[sl] = pw[k, margin:tile - margin, margin:tile - margin]
    out = out[pad:pad + h, pad:pad + w]
    return (out, prob[pad:pad + h, pad:pad + w]) if return_prob else out


# ====================================================== MADRID: line -> mask
def line_position(line):
    """From a thin line mask, find the line position along its main axis.

    Returns (orientation, pos, known, ambiguous_share) where orientation is
    "vertical" (one x per row) or "horizontal" (one y per column), pos is the
    interpolated position for every row/column, and known marks rows/columns
    that contain annotated line pixels.
    """
    ys, xs = np.nonzero(line)
    if len(ys) < 20:
        return None, None, None, 1.0
    vertical = (ys.max() - ys.min()) >= (xs.max() - xs.min())
    along, across, n = (ys, xs, line.shape[0]) if vertical else (xs, ys, line.shape[1])
    df = pd.DataFrame({"a": along, "c": across}).groupby("a").c
    med, spread = df.median(), df.max() - df.min()
    ambiguous = float((spread > 30).mean())
    pos = np.full(n, np.nan)
    pos[med.index.values] = med.values
    known = ~np.isnan(pos)
    idx = np.arange(n)
    pos = np.interp(idx, idx[known], pos[known])        # fill gaps, hold ends
    return ("vertical" if vertical else "horizontal"), pos, known, ambiguous


def side_masks(shape, orientation, pos):
    """Boolean masks for the two sides of the line (before / after it)."""
    h, w = shape
    if orientation == "vertical":
        before = np.arange(w)[None, :] < pos[:, None]
    else:
        before = np.arange(h)[:, None] < pos[None, :]
    return before, ~before


def line_to_mask(line, img, pred=None, band=4, min_coverage=0.6, max_ambiguous=0.05):
    """Turn a hand-drawn coastline into a water/land label image.

    The sea side is chosen from the model's own water prediction near the
    line (pred, a class map) and, if that is unclear, from brightness
    (the sea is darker than the beach next to it).
    Returns (mask, info). mask: 0 = water, 1 = land, 255 = ignore (a thin
    band along the line, where the exact boundary is uncertain).
    """
    info = {"status": "ok"}
    orientation, pos, known, amb = line_position(line)
    if orientation is None:
        return None, {"status": "no line"}
    coverage = float(known.mean())
    info.update(orientation=orientation, coverage=round(coverage, 3), ambiguous=round(amb, 3))
    if coverage < min_coverage:
        return None, info | {"status": "line too short"}
    if amb > max_ambiguous:
        return None, info | {"status": "line curls back"}

    before, after = side_masks(line.shape, orientation, pos)
    near = ndi.distance_transform_edt(~line) < 300           # compare only near the line
    gray = img.mean(-1)
    bright_b, bright_a = gray[before & near].mean(), gray[after & near].mean()
    sea_before_bright = bright_b < bright_a
    method = "brightness"
    sea_before = sea_before_bright
    if pred is not None:
        wb = (pred[before & near] == WATER).mean()
        wa = (pred[after & near] == WATER).mean()
        if abs(wb - wa) > 0.2:
            sea_before, method = wb > wa, "model"
    info.update(sea_side=("left" if orientation == "vertical" else "top") if sea_before
                else ("right" if orientation == "vertical" else "bottom"),
                side_method=method, methods_agree=bool(sea_before == sea_before_bright))

    mask = np.where(before == sea_before, WATER, 1).astype(np.uint8)
    mask[ndi.binary_dilation(line, iterations=band)] = IGNORE
    info["pos"] = pos
    return mask, info


def capture_date(name):
    m = re.search(r"DJI_(\d{8})", name)
    return m.group(1) if m else "unknown"


# ======================================================= shoreline scoring
def shoreline_from_pred(pred, orientation, sea_side):
    """Shoreline position per row (or column): the landward end of the
    continuous run of water starting at the sea-side edge of the image."""
    water = pred == WATER
    if orientation == "horizontal":
        water = water.T
    if sea_side in ("right", "bottom"):
        water = water[:, ::-1]
    n = water.shape[1]
    first_land = np.where(water.all(1), n, (~water).argmax(1))
    if sea_side in ("right", "bottom"):
        return n - first_land
    return first_land.astype(float)


def score_image(pred, line, mask, info):
    """Shoreline error (pixels) on annotated rows, and water/land IoU."""
    orientation, sea = info["orientation"], info["sea_side"]
    pos_pred = shoreline_from_pred(pred, orientation, sea)
    _, pos_true, known, _ = line_position(line)
    err = np.abs(pos_pred - pos_true)[known]
    keep = mask != IGNORE
    pw, tw = (pred == WATER)[keep], (mask == WATER)[keep]
    iou_w = (pw & tw).sum() / max((pw | tw).sum(), 1)
    iou_l = (~pw & ~tw).sum() / max((~pw | ~tw).sum(), 1)
    return err, float(iou_w), float(iou_l)


def summarise_errors(errors):
    e = np.concatenate(errors) if len(errors) else np.array([np.nan])
    return {"mean_px": float(np.mean(e)), "median_px": float(np.median(e)),
            "within_10px": float((e <= 10).mean()), "within_25px": float((e <= 25).mean()),
            "within_50px": float((e <= 50).mean())}


# ========================================================= fine-tuning data
class MadridCrops(Dataset):
    """Random 512x512 crops from MADRID images, centred near the coastline."""

    def __init__(self, pairs, crops_per_image=1, tile=512, augment=True):
        self.pairs, self.k, self.tile, self.augment = list(pairs), crops_per_image, tile, augment
        self.colour = T.ColorJitter(0.3, 0.3, 0.3, 0.05)

    def __len__(self):
        return len(self.pairs) * self.k

    def __getitem__(self, i):
        ip, mp = self.pairs[i % len(self.pairs)]
        img = np.array(Image.open(ip).convert("RGB"))
        mask = np.array(Image.open(mp))
        h, w = mask.shape
        t = self.tile
        y = random.randint(0, h - t)
        ign = np.nonzero(mask[y + t // 2] == IGNORE)[0]          # boundary in this row
        cx = int(ign.mean()) if len(ign) else random.randint(t // 2, w - t // 2)
        cx += random.randint(-t // 3, t // 3)
        x = int(np.clip(cx - t // 2, 0, w - t))
        img, mask = img[y:y + t, x:x + t], mask[y:y + t, x:x + t]
        if self.augment:
            k = random.randint(0, 3)
            img, mask = np.rot90(img, k), np.rot90(mask, k)
            if random.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            img = np.array(self.colour(Image.fromarray(np.ascontiguousarray(img))))
        img = (img.astype(np.float32) / 255.0 - cl.IMAGENET_MEAN) / cl.IMAGENET_STD
        return (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))),
                torch.from_numpy(np.ascontiguousarray(mask).astype(np.int64)))


def water_land_loss(logits, target):
    """Water-vs-land loss for a 4-class model: land = sediment, vegetation or other."""
    lsm = F.log_softmax(logits.float(), 1)
    logp = torch.stack([lsm[:, WATER], torch.logsumexp(lsm[:, 1:], 1)], 1)
    return F.nll_loss(logp, target, ignore_index=IGNORE)


def evaluate_madrid(model, items, device, max_images=None):
    """items: list of dicts with image, line, mask paths and info."""
    errs, iw, il = [], [], []
    for it in items[:max_images]:
        img = np.array(Image.open(it["image"]).convert("RGB"))
        line = np.array(Image.open(it["line"]).convert("L")) > 127
        mask = np.array(Image.open(it["mask"]))
        pred = predict_large(model, img, device)
        e, a, b = score_image(pred, line, mask, it)
        errs.append(e); iw.append(a); il.append(b)
    return summarise_errors(errs) | {"IoU_water": float(np.mean(iw)), "IoU_land": float(np.mean(il)),
                                     "mIoU_water_land": float((np.mean(iw) + np.mean(il)) / 2)}


def finetune(base_run, out_dir, tiles_dir, madrid_train, madrid_val, device,
             epochs=10, steps=150, batch=8, lr=2e-5, workers=2, seed=0, verbose=True):
    """Continue training a Coast Train model on mixed batches: one batch of
    Coast Train tiles (all four classes) and one batch of MADRID crops
    (water vs land) at every step, so the model learns the recent imagery
    without forgetting the four classes."""
    cl.set_seed(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    info = cl.load_info(tiles_dir)
    model = load_model(base_run, device); model.train()

    ct_train, _, _ = cl.select_tiles(tiles_dir, True, "mixed")
    ct_dl = DataLoader(cl.TileDataset(ct_train, True), batch, shuffle=True, drop_last=True,
                       num_workers=workers, persistent_workers=workers > 0)
    md_dl = DataLoader(MadridCrops([(m["image"], m["mask"]) for m in madrid_train]), batch,
                       shuffle=True, drop_last=True, num_workers=workers,
                       persistent_workers=workers > 0)
    w = torch.tensor(info["class_weights"], dtype=torch.float32, device=device)
    ce = nn.CrossEntropyLoss(weight=w, ignore_index=IGNORE)
    dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    amp = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None

    def cycle(dl):
        while True:
            for b in dl:
                yield b
    ct_it, md_it = cycle(ct_dl), cycle(md_dl)
    history, best = [], np.inf
    for ep in range(1, epochs + 1):
        model.train(); t0 = time.time(); losses = []
        for _ in range(steps):
            (xa, ya), (xb, yb) = next(ct_it), next(md_it)
            xa, ya, xb, yb = [t.to(device, non_blocking=True) for t in (xa, ya, xb, yb)]
            with torch.autocast(device.type, dtype=amp, enabled=amp is not None):
                oa, ob = cl.forward(model, xa), cl.forward(model, xb)
                loss = ce(oa.float(), ya) + dice(oa.float(), ya) + water_land_loss(ob, yb)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            losses.append(loss.item())
        model.eval()
        v = evaluate_madrid(model, madrid_val, device)
        row = {"epoch": ep, "loss": float(np.mean(losses)), "seconds": time.time() - t0,
               **{f"val_{k}": x for k, x in v.items()}}
        history.append(row); pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
        if verbose:
            print(f"epoch {ep:2d}  loss {row['loss']:.3f}  MADRID val shoreline error "
                  f"{v['mean_px']:.1f} px (median {v['median_px']:.1f})  ({row['seconds']:.0f}s)")
        score = v["mean_px"] if np.isfinite(v["mean_px"]) else np.inf
        if score < best or not (out_dir / "best.pt").exists():
            best = score
            torch.save(model.state_dict(), out_dir / "best.pt")
    cfg = json.load(open(Path(base_run) / "config.json"))
    json.dump(cfg | {"name": out_dir.name, "finetuned_from": str(base_run), "ft_lr": lr,
                     "ft_epochs": epochs}, open(out_dir / "config.json", "w"), indent=2)
    del ct_dl, md_dl, model, opt; gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return best


# ================================================== orthomosaic prediction
def ortho_to_uint8(rgb16):
    """The orthomosaics store 8-bit colours scaled to 16 bits (x257)."""
    return np.clip(np.round(rgb16 / 257.0), 0, 255).astype(np.uint8)


def predict_ortho(model, path, device, chunk=2048, margin=64, verbose=True):
    """Classify a whole orthomosaic, chunk by chunk.

    Returns (class_map, transform, crs). Pixels outside the survey are 255.
    """
    import rasterio
    from rasterio.windows import Window
    with rasterio.open(path) as src:
        H, W = src.height, src.width
        out = np.full((H, W), IGNORE, np.uint8)
        jobs = [(r, c) for r in range(0, H, chunk) for c in range(0, W, chunk)]
        t0 = time.time()
        for k, (r, c) in enumerate(jobs):
            r0, c0 = max(r - margin, 0), max(c - margin, 0)
            r1, c1 = min(r + chunk + margin, H), min(c + chunk + margin, W)
            a = src.read(window=Window(c0, r0, c1 - c0, r1 - r0))
            valid = a[3] > 0 if a.shape[0] > 3 else np.ones(a.shape[1:], bool)
            if not valid.any():
                continue
            img = ortho_to_uint8(np.moveaxis(a[:3], 0, -1))
            img[~valid] = 0
            pred = predict_large(model, img, device)
            pred[~valid] = IGNORE
            rr, cc = r - r0, c - c0
            h, w = min(chunk, H - r), min(chunk, W - c)
            out[r:r + h, c:c + w] = pred[rr:rr + h, cc:cc + w]
            if verbose:
                print(f"\r  chunk {k + 1}/{len(jobs)}  ({time.time() - t0:.0f}s)", end="")
        if verbose:
            print()
        return out, src.transform, src.crs


def ortho_preview(path, factor=10):
    """Small RGB preview of an orthomosaic for figures, plus its transform."""
    import rasterio
    from rasterio.enums import Resampling
    with rasterio.open(path) as src:
        a = src.read(out_shape=(src.count, src.height // factor, src.width // factor),
                     resampling=Resampling.average)
        tr = src.transform * src.transform.scale(src.width / a.shape[2], src.height / a.shape[1])
    img = ortho_to_uint8(np.moveaxis(a[:3], 0, -1)).astype(float) / 255
    if a.shape[0] > 3:
        img[a[3] == 0] = 1.0
    return img, tr


def check_against_coast_train(class_map, transform, ct_dir, survey_date, class_map_lut):
    """Compare the full-map prediction with the Coast Train labels for the
    tiles cut from the same survey. Returns a table of IoU per tile."""
    import rasterio
    from rasterio.windows import from_bounds
    rows = []
    csv_path = next(Path(ct_dir).glob("*.csv"))
    meta = pd.read_csv(csv_path)
    for r in meta.itertuples():
        name = Path(r.annotation_image_filename).name
        if not name.startswith(survey_date):
            continue
        if not (Path(ct_dir) / name).exists():
            continue
        d = np.load(Path(ct_dir) / name, allow_pickle=True)
        lut = np.array([class_map_lut.get(str(c), IGNORE) for c in d["classes"]], np.uint8)
        truth = lut[d["label"].argmax(-1)]
        win = from_bounds(r.XMin, r.YMin, r.XMax, r.YMax, transform)
        r0, c0 = int(round(win.row_off)), int(round(win.col_off))
        h, w = truth.shape
        if r0 < 0 or c0 < 0 or r0 + h > class_map.shape[0] or c0 + w > class_map.shape[1]:
            continue
        pred = class_map[r0:r0 + h, c0:c0 + w]
        keep = (truth != IGNORE) & (pred != IGNORE)
        cm = np.bincount(truth[keep].astype(int) * 4 + pred[keep], minlength=16).reshape(4, 4)
        tp = np.diag(cm); denom = cm.sum(0) + cm.sum(1) - tp
        present = cm.sum(1) > 0
        rows.append({"tile": name, "pixels": int(keep.sum()),
                     "mIoU": float((tp[present] / np.maximum(denom[present], 1)).mean()),
                     "accuracy": float(tp.sum() / max(cm.sum(), 1))})
    return pd.DataFrame(rows)


# ====================================================== baseline, transects
def shoreline_pixels(class_map):
    """Pixels on the boundary between the sea and the land."""
    water = class_map == WATER
    lab, n = ndi.label(water)
    if n == 0:
        return np.zeros_like(water)
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    sea = lab == sizes.argmax()                              # the main water body
    land = (class_map != WATER) & (class_map != IGNORE)
    return sea & ndi.binary_dilation(land, iterations=1)


def vegetation_edge_pixels(class_map):
    veg = class_map == VEGETATION
    return veg & ndi.binary_dilation(class_map == SEDIMENT, iterations=1)


def make_transects(class_map, transform, spacing=10.0, landward=60.0, length=160.0, trim=20.0):
    """Build a straight baseline parallel to the coast and transects across it.

    The coast direction is found from the shoreline in class_map (a principal
    axis fit). The baseline sits `landward` metres inland of the mean
    shoreline, and each transect runs `length` metres seaward from it.
    Returns a DataFrame with one row per transect (start and end in map
    coordinates) and a dict describing the baseline.
    """
    rr, cc = np.nonzero(shoreline_pixels(class_map))
    xs, ys = transform * (cc + 0.5, rr + 0.5)
    pts = np.c_[xs, ys]
    centre = pts.mean(0)
    u, s, vt = np.linalg.svd(pts - centre, full_matrices=False)
    along = vt[0]                                             # direction of the coast
    normal = np.array([-along[1], along[0]])
    # make the normal point landward: from the sea towards the land
    wr, wc = np.nonzero(class_map[::10, ::10] == WATER)
    lr, lc = np.nonzero(np.isin(class_map[::10, ::10], [SEDIMENT, VEGETATION, OTHER]))
    wx, wy = transform * (wc * 10, wr * 10)
    lx, ly = transform * (lc * 10, lr * 10)
    if np.dot(np.c_[lx, ly].mean(0) - np.c_[wx, wy].mean(0), normal) < 0:
        normal = -normal
    t = (pts - centre) @ along
    t0, t1 = t.min() + trim, t.max() - trim
    base0 = centre + normal * landward
    rows = []
    for i, ti in enumerate(np.arange(t0, t1 + 1e-9, spacing)):
        start = base0 + along * ti
        end = start - normal * length
        rows.append({"transect": i, "along_m": ti - t0, "x0": start[0], "y0": start[1],
                     "x1": end[0], "y1": end[1]})
    baseline = {"start": (base0 + along * t0).tolist(), "end": (base0 + along * t1).tolist(),
                "along": along.tolist(), "landward_normal": normal.tolist()}
    return pd.DataFrame(rows), baseline


def sample_transect(class_map, transform, tr, step=0.05):
    inv = ~transform
    n = int(np.hypot(tr.x1 - tr.x0, tr.y1 - tr.y0) / step)
    d = np.arange(n) * step
    fx = tr.x0 + (tr.x1 - tr.x0) * d / d[-1]
    fy = tr.y0 + (tr.y1 - tr.y0) * d / d[-1]
    cols, rows = inv * (fx, fy)
    rows, cols = np.floor(rows).astype(int), np.floor(cols).astype(int)
    ok = (rows >= 0) & (rows < class_map.shape[0]) & (cols >= 0) & (cols < class_map.shape[1])
    vals = np.full(n, IGNORE, np.uint8)
    vals[ok] = class_map[rows[ok], cols[ok]]
    return d, vals


def first_run(vals, cls, min_len):
    """Index where the first run of at least min_len samples of cls starts."""
    hit = (vals == cls).astype(np.int8)
    if hit.sum() < min_len:
        return None
    run = np.convolve(hit, np.ones(min_len, np.int8), "valid")
    idx = np.nonzero(run == min_len)[0]
    return int(idx[0]) if len(idx) else None


def sea_start(vals, min_len, sea_share=0.8):
    """Start of the first water run (>= min_len samples) after which the
    rest of the transect (ignoring no-data) is mostly water."""
    water = (vals == WATER).astype(np.int32)
    valid = (vals != IGNORE).astype(np.int32)
    if water.sum() < min_len:
        return None
    run = np.convolve(water, np.ones(min_len, np.int32), "valid") == min_len
    starts = np.nonzero(run & np.r_[True, ~run[:-1]])[0]
    w_after = np.cumsum(water[::-1])[::-1]
    v_after = np.cumsum(valid[::-1])[::-1]
    for i in starts:
        if w_after[i] >= sea_share * max(v_after[i], 1):
            return int(i)
    return None


def measure_lines(class_map, transform, transects, step=0.05, water_run=1.0, veg_run=0.5,
                  sea_share=0.8):
    """Distance from the baseline (metres, measured seaward) to the shoreline
    and to the vegetation line on every transect.

    shoreline: start of the first run of water at least `water_run` metres long
    that is followed by open water, i.e. at least `sea_share` of the rest of
    the transect is water. This skips pools and small inland water.  vegetation line: seaward end of the last run of vegetation
    at least `veg_run` metres long before the shoreline.
    NaN where the survey has no data or the line is not found.
    """
    out = []
    nw, nv = int(water_run / step), int(veg_run / step)
    for tr in transects.itertuples():
        d, v = sample_transect(class_map, transform, tr, step)
        i_w = sea_start(v, nw, sea_share)
        shore = d[i_w] if i_w is not None and not (v[:i_w] == IGNORE).all() else np.nan
        veg = np.nan
        limit = i_w if i_w is not None else len(v)
        vv = v[:limit]
        hit = np.convolve((vv == VEGETATION).astype(np.int8), np.ones(nv, np.int8), "valid") == nv
        if hit.any():
            veg = d[np.nonzero(hit)[0][-1] + nv - 1]
        gap = (v[:limit] == IGNORE).mean() if limit else 1.0
        out.append({"transect": tr.transect, "shoreline_m": shore, "vegline_m": veg,
                    "nodata_share": float(gap)})
    return pd.DataFrame(out)


# ================================================= saving and change tables
# Coast Train class names -> the four classes (same as notebook 01)
CLASS_MAP = {
    "water": WATER, "whitewater": WATER,
    "sand": SEDIMENT, "sediment": SEDIMENT, "gravel": SEDIMENT,
    "gravel_shell": SEDIMENT, "mud_silt": SEDIMENT,
    "vegetated": VEGETATION, "terrestrial_vegetation": VEGETATION,
    "marsh_vegetation": VEGETATION,
    "cobble_boulder": OTHER, "bedrock": OTHER, "development": OTHER,
    "buildings": OTHER, "pavement_road": OTHER, "vehicles": OTHER,
    "people": OTHER, "other_anthro": OTHER, "coastal_defense": OTHER, "other": OTHER,
}

CLASS_COLOURS = {WATER: (31, 120, 180), SEDIMENT: (240, 210, 140),
                 VEGETATION: (51, 160, 44), OTHER: (150, 150, 150)}


def save_class_tif(class_map, transform, crs, path, colours=None):
    """Save a class map as a compressed GeoTIFF with a colour table (opens in QGIS).
    colours: optional {class: (r, g, b)}; default is the four-class colours."""
    import rasterio
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=class_map.shape[0],
                       width=class_map.shape[1], count=1, dtype="uint8", crs=crs,
                       transform=transform, nodata=IGNORE, compress="deflate",
                       tiled=True) as dst:
        dst.write(class_map, 1)
        dst.write_colormap(1, {k: tuple(v) + (255,) for k, v in (colours or CLASS_COLOURS).items()})


def load_class_tif(path):
    import rasterio
    with rasterio.open(path) as src:
        return src.read(1), src.transform, src.crs


def survey_date(path):
    m = re.search(r"(20\d{6})", Path(path).name)
    return m.group(1) if m else Path(path).stem


def transects_geojson(transects, baseline, crs, path, values=None):
    """Write the baseline and transects (with any measured values) as a
    GeoJSON file that QGIS can open."""
    t = transects.copy()
    if values is not None:
        t = t.merge(values, on="transect", how="left")
    def clean(v):
        v = v.item() if hasattr(v, "item") else v
        return None if isinstance(v, float) and not np.isfinite(v) else v
    feats = [{"type": "Feature", "properties": {"kind": "baseline"},
              "geometry": {"type": "LineString", "coordinates": [baseline["start"], baseline["end"]]}}]
    for r in t.to_dict("records"):
        props = {k: clean(v) for k, v in r.items() if k not in ("x0", "y0", "x1", "y1")}
        feats.append({"type": "Feature", "properties": {"kind": "transect", **props},
                      "geometry": {"type": "LineString",
                                   "coordinates": [[r["x0"], r["y0"]], [r["x1"], r["y1"]]]}})
    epsg = crs.to_epsg() if hasattr(crs, "to_epsg") else None
    gj = {"type": "FeatureCollection", "features": feats}
    if epsg:
        gj["crs"] = {"type": "name", "properties": {"name": f"urn:ogc:def:crs:EPSG::{epsg}"}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(gj, open(path, "w"))
    return gj


def line_points(transects, dist, baseline):
    """Map coordinates of a line (shoreline or vegetation line) from its
    distance along each transect."""
    n = np.array(baseline["landward_normal"])
    x = transects.x0.values - n[0] * dist
    y = transects.y0.values - n[1] * dist
    return x, y


def change_table(measures):
    """measures: dict {date: DataFrame from measure_lines}, in date order.
    Returns per-transect net movement (last minus first) and the spread
    (standard deviation) over all surveys, for the shoreline and vegetation line."""
    dates = sorted(measures)
    shore = pd.concat({d: measures[d].set_index("transect").shoreline_m for d in dates}, axis=1)
    veg = pd.concat({d: measures[d].set_index("transect").vegline_m for d in dates}, axis=1)
    out = pd.DataFrame({
        "shoreline_change_m": shore[dates[-1]] - shore[dates[0]],
        "vegline_change_m": veg[dates[-1]] - veg[dates[0]],
        "shoreline_std_m": shore.std(axis=1) if len(dates) > 2 else np.nan,
        "vegline_std_m": veg.std(axis=1) if len(dates) > 2 else np.nan,
        "shoreline_found": shore.notna().sum(axis=1), "vegline_found": veg.notna().sum(axis=1)})
    return out.reset_index(), shore, veg


def remove_small_vegetation(class_map, transform, min_area_m2=2.0):
    """Copy of class_map where vegetation patches smaller than min_area_m2
    are no longer counted as vegetation (set to OTHER). Isolated plants on
    the beach otherwise make the vegetation line jump between surveys."""
    veg = class_map == VEGETATION
    lab, n = ndi.label(veg)
    if n == 0:
        return class_map
    px_area = abs(transform.a * transform.e)
    sizes = np.bincount(lab.ravel())
    small = sizes * px_area < min_area_m2
    small[0] = False
    out = class_map.copy()
    out[small[lab]] = OTHER
    return out


def to_four_classes(class_map):
    """Seven-class map -> four classes (water, sediment, vegetation, other):
    buildings, roads, vehicles and other (3-6) all become other (3). Used for the
    line measurements and the Coast Train check, which work with four classes."""
    out = class_map.copy()
    out[(class_map >= 3) & (class_map != IGNORE)] = OTHER
    return out
