"""Shared code for the coastal segmentation notebooks.

Kept in a separate file because, on Windows, data-loading worker processes
can only use code that lives in an importable module, not code defined
inside a notebook.
"""
from pathlib import Path
import json, time, random, csv, gc
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import segmentation_models_pytorch as smp

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


# --------------------------------------------------------------------- data
def load_info(tiles_dir):
    return json.load(open(Path(tiles_dir) / "dataset_info.json"))


SITES = ["Sandwich", "Pelican", "LittleDauphin", "Madeira", "RescueNet"]


def site_of(source):
    for s in SITES:
        if s.lower() in source.lower():
            return s
    return "other"


def extra_test_tiles(tiles_dir):
    """RescueNet test tiles (split "rtest") of the detailed dataset, if any."""
    tiles_dir = Path(tiles_dir)
    m = pd.read_csv(tiles_dir / "manifest.csv")
    return [(tiles_dir / r.split / "images" / r.tile, tiles_dir / r.split / "masks" / r.tile)
            for r in m[m.split == "rtest"].itertuples()]


def select_tiles(tiles_dir, use_islands=True, val_mode="mixed",
                 val_fraction=0.15, split_seed=42, seed=None):
    """Return lists of (image_path, mask_path) for train, val and test.

    val_mode="mixed" (default): the validation set is a share of the source
    images from every training site (Sandwich, Pelican, Little Dauphin), held
    out as whole source images so no image is split between train and val.
    The split uses a fixed split_seed, so every run uses the same validation set.

    val_mode="site": the original setup, with Little Dauphin Island as the
    whole validation set.

    use_islands=False leaves out both island sites.
    Madeira Beach is always the test set and never used for training.
    """
    tiles_dir = Path(tiles_dir)
    m = pd.read_csv(tiles_dir / "manifest.csv")
    m["site"] = m.source.map(site_of)
    pair = lambda r: (tiles_dir / r.split / "images" / r.tile,
                      tiles_dir / r.split / "masks" / r.tile)
    test = [pair(r) for r in m[m.split == "test"].itertuples()]
    pool = m[m.split.isin(["train", "val"])]      # "rtest" (RescueNet test) is kept apart
    if not use_islands:
        pool = pool[pool.site == "Sandwich"]

    if val_mode == "site" and use_islands:
        train = [pair(r) for r in pool[pool.split == "train"].itertuples()]
        val = [pair(r) for r in pool[pool.split == "val"].itertuples()]
        return train, val, test

    rng = random.Random(split_seed)
    val_sources = set()
    for site, grp in pool.groupby("site"):
        sources = sorted(grp.source.unique())
        rng.shuffle(sources)
        n_val = max(1, round(len(sources) * val_fraction))
        val_sources.update(sources[:n_val])
    train = [pair(r) for r in pool[~pool.source.isin(val_sources)].itertuples()]
    val = [pair(r) for r in pool[pool.source.isin(val_sources)].itertuples()]
    return train, val, test


def split_summary(tiles_dir, use_islands=True, val_mode="mixed"):
    """Table of tiles per site in each split, for checking."""
    train, val, test = select_tiles(tiles_dir, use_islands, val_mode)
    rows = []
    for name, pairs in [("train", train), ("val", val), ("test", test)]:
        for ip, _ in pairs:
            rows.append({"split": name, "site": site_of(Path(ip).name)})
    return pd.DataFrame(rows).value_counts().unstack(fill_value=0)


class TileDataset(Dataset):
    def __init__(self, pairs, augment=False):
        self.pairs = list(pairs)
        self.augment = augment
        self.colour = T.ColorJitter(brightness=0.3, contrast=0.3,
                                    saturation=0.3, hue=0.05)

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        ip, mp = self.pairs[i]
        img = np.array(Image.open(ip).convert("RGB"))
        mask = np.array(Image.open(mp)).astype(np.int64)
        if self.augment:
            k = random.randint(0, 3)                      # 0/90/180/270 degrees
            img, mask = np.rot90(img, k), np.rot90(mask, k)
            if random.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            img = np.array(self.colour(Image.fromarray(np.ascontiguousarray(img))))
        img = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
        img = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        mask = torch.from_numpy(np.ascontiguousarray(mask))
        return img, mask


def make_loaders(train, val, test, batch_size=8, augment=True, workers=2):
    """Only the training loader uses worker processes.

    On Windows every worker is a full extra copy of Python and PyTorch
    (roughly 2-3 GB of committed memory each), so validation and test,
    which are small and run once per epoch, load images in the main process.
    """
    pin = torch.cuda.is_available()
    train_dl = DataLoader(TileDataset(train, augment), batch_size, shuffle=True,
                          drop_last=True, num_workers=workers, pin_memory=pin,
                          persistent_workers=workers > 0)
    val_dl = DataLoader(TileDataset(val), batch_size, num_workers=0, pin_memory=pin)
    test_dl = DataLoader(TileDataset(test), batch_size, num_workers=0, pin_memory=pin)
    return train_dl, val_dl, test_dl


# ------------------------------------------------------------------- models
DEFAULT_ENCODERS = {"unet": "resnet34", "deeplabv3plus": "resnet34",
                    "segformer": "mit_b1"}


def build_model(name, n_classes=4, encoder=None, pretrained=True):
    encoder = encoder or DEFAULT_ENCODERS[name]
    weights = "imagenet" if pretrained else None
    cls = {"unet": smp.Unet, "deeplabv3plus": smp.DeepLabV3Plus,
           "segformer": smp.Segformer}[name]
    return cls(encoder_name=encoder, encoder_weights=weights, classes=n_classes)


def forward(model, x):
    out = model(x)
    if out.shape[-2:] != x.shape[-2:]:                  # safety for any model
        out = F.interpolate(out, size=x.shape[-2:], mode="bilinear",
                            align_corners=False)
    return out


# ------------------------------------------------------------------ metrics
def update_confusion(cm, pred, target, n_classes, ignore):
    keep = target != ignore
    idx = target[keep] * n_classes + pred[keep]
    cm += torch.bincount(idx, minlength=n_classes ** 2).reshape(n_classes, n_classes).cpu()
    return cm


def scores(cm, class_names):
    cm = cm.double()
    tp = cm.diag()
    fp, fn = cm.sum(0) - tp, cm.sum(1) - tp
    iou = tp / (tp + fp + fn).clamp(min=1)
    f1 = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
    present = cm.sum(1) > 0                              # classes that occur
    out = {"mIoU": iou[present].mean().item(), "mF1": f1[present].mean().item(),
           "pixel_acc": (tp.sum() / cm.sum().clamp(min=1)).item()}
    for i, c in enumerate(class_names):
        out[f"IoU_{c}"] = iou[i].item() if present[i] else float("nan")
    return out


@torch.no_grad()
def evaluate(model, loader, device, n_classes, ignore, class_names, amp_dtype=None):
    model.eval()
    cm = torch.zeros(n_classes, n_classes, dtype=torch.long)
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            p = forward(model, x).argmax(1)
        cm = update_confusion(cm, p, y, n_classes, ignore)
    return scores(cm, class_names), cm


# ----------------------------------------------------------------- training
def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_run(cfg, tiles_dir, runs_dir, device=None, max_batches=None, verbose=True):
    """Train one model with the settings in cfg; return a dict of results.

    cfg keys: name, model, seed, augment, use_islands, epochs, batch_size,
    lr, patience, workers, pretrained.
    max_batches limits batches per epoch (used only for the quick test).
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info = load_info(tiles_dir)
    names, ignore, n_cls = info["class_names"], info["ignore_index"], len(info["class_names"])
    set_seed(cfg["seed"])

    train, val, test = select_tiles(tiles_dir, cfg["use_islands"],
                                    cfg.get("val_mode", "mixed"))
    tl, vl, sl = make_loaders(train, val, test, cfg["batch_size"], cfg["augment"], cfg["workers"])

    model = build_model(cfg["model"], n_cls, pretrained=cfg.get("pretrained", True)).to(device)
    weights = torch.tensor(info["class_weights"], dtype=torch.float32, device=device)
    ce = nn.CrossEntropyLoss(weight=weights, ignore_index=ignore)
    dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=ignore)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    amp_dtype = (torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported()
                 else None)

    run_dir = Path(runs_dir) / cfg["name"]; run_dir.mkdir(parents=True, exist_ok=True)
    cfg = {**cfg, "n_classes": n_cls, "class_names": names, "tiles_dir": str(tiles_dir)}
    json.dump(cfg, open(run_dir / "config.json", "w"), indent=2)
    history, best, best_epoch, wait = [], -1.0, 0, 0
    t_start = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        model.train(); t0 = time.time(); losses = []
        for b, (x, y) in enumerate(tl):
            if max_batches and b >= max_batches: break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = forward(model, x)
                loss = ce(out.float(), y) + dice(out.float(), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            losses.append(loss.item())
        sched.step()
        val_scores, _ = evaluate(model, vl, device, n_cls, ignore, names, amp_dtype)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
               "epoch_seconds": time.time() - t0, **{f"val_{k}": v for k, v in val_scores.items()}}
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if verbose:
            print(f"epoch {epoch:3d}  loss {row['train_loss']:.3f}  "
                  f"val mIoU {val_scores['mIoU']:.3f}  ({row['epoch_seconds']:.0f}s)")
        if val_scores["mIoU"] > best:
            best, best_epoch, wait = val_scores["mIoU"], epoch, 0
            torch.save(model.state_dict(), run_dir / "best.pt")
        else:
            wait += 1
            if wait >= cfg["patience"]:
                if verbose: print(f"stopping early: no improvement for {wait} epochs")
                break

    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    test_scores, test_cm = evaluate(model, sl, device, n_cls, ignore, names, amp_dtype)
    np.save(run_dir / "test_confusion.npy", test_cm.numpy())
    extra = {}
    rtest = extra_test_tiles(tiles_dir)
    if rtest:                                   # RescueNet test tiles (detailed dataset only)
        rl = DataLoader(TileDataset(rtest), cfg["batch_size"])
        r_scores, r_cm = evaluate(model, rl, device, n_cls, ignore, names, amp_dtype)
        np.save(run_dir / "rtest_confusion.npy", r_cm.numpy())
        extra = {f"rtest_{k}": v for k, v in r_scores.items()}
    result = {"name": cfg["name"], "model": cfg["model"], "seed": cfg["seed"],
              "augment": cfg["augment"], "use_islands": cfg["use_islands"],
              "val_mode": cfg.get("val_mode", "mixed"),
              "best_epoch": best_epoch, "epochs_run": len(history),
              "minutes": (time.time() - t_start) / 60, "val_mIoU": best,
              **{f"test_{k}": v for k, v in test_scores.items()}, **extra}
    json.dump(result, open(run_dir / "result.json", "w"), indent=2)

    # shut down the worker processes and free memory before the next run
    del tl, vl, sl, model, opt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def append_result(result, results_csv):
    results_csv = Path(results_csv)
    df = pd.DataFrame([result])
    df.to_csv(results_csv, mode="a", header=not results_csv.exists(), index=False)


def completed_runs(results_csv):
    p = Path(results_csv)
    return set(pd.read_csv(p).name) if p.exists() else set()


@torch.no_grad()
def predict_tile(model, image_path, device):
    img = np.array(Image.open(image_path).convert("RGB"))
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    x = torch.from_numpy(x.transpose(2, 0, 1))[None].to(device)
    model.eval()
    return img, forward(model, x).argmax(1)[0].cpu().numpy()
