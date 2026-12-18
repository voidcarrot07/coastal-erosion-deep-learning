"""
detaillib.py - helpers for the detailed (7-class) version of the dataset.

Classes
  0 water       1 sediment (sand, gravel, mud)   2 vegetation
  3 buildings   4 roads / pavement / parking     5 vehicles
  6 other       (rock, seawalls, people, pools, other structures)
  255 ignore    (no data, unknown, unlabelled)

Sources
  Coast Train  - drone/aerial orthophotos with hand labels (Sandwich, Pelican
                 Island, Little Dauphin Island = training; Madeira = test).
                 The training beaches only have a generic "development" label;
                 it is split into buildings / roads / other with OpenStreetMap.
  RescueNet    - drone photos of Florida Gulf coast towns (Hurricane Michael)
                 with buildings, roads, vehicles, water and trees labelled.
                 Its "background" class (sand, grass, debris mixed) is ignored.
"""
from pathlib import Path
import json, csv, random
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None

CLASS_NAMES = ["water", "sediment", "vegetation", "buildings", "roads", "vehicles", "other"]
COLOURS = ["#2f6fb0", "#e3c98f", "#4f9a46", "#c0392b", "#555555", "#f1c40f", "#a6a6a6"]
WATER, SEDIMENT, VEGETATION, BUILDINGS, ROADS, VEHICLES, OTHER = range(7)
IGNORE = 255
DEV = 250            # temporary value: Coast Train "development", to be split

CT_MAP = {
    "water": WATER, "whitewater": WATER,
    "sand": SEDIMENT, "sediment": SEDIMENT, "gravel": SEDIMENT,
    "gravel_shell": SEDIMENT, "mud_silt": SEDIMENT,
    "vegetated": VEGETATION, "terrestrial_vegetation": VEGETATION,
    "marsh_vegetation": VEGETATION,
    "buildings": BUILDINGS,
    "pavement_road": ROADS,
    "vehicles": VEHICLES,
    "development": DEV,
    "cobble_boulder": OTHER, "bedrock": OTHER, "people": OTHER,
    "other_anthro": OTHER, "coastal_defense": OTHER, "other": OTHER,
    "nodata": IGNORE, "unusual": IGNORE, "unknown": IGNORE, "ice_snow": IGNORE,
}

# RescueNet label values -> our classes
RESCUENET_LUT = np.full(256, IGNORE, np.uint8)
RESCUENET_LUT[[1]] = WATER
RESCUENET_LUT[[2, 3, 4, 5]] = BUILDINGS     # buildings, all damage levels
RESCUENET_LUT[[6]] = VEHICLES
RESCUENET_LUT[[7, 8]] = ROADS               # road clear / blocked
RESCUENET_LUT[[9]] = VEGETATION             # trees
RESCUENET_LUT[[10]] = OTHER                 # swimming pools (not open water)
# 0 background (sand, grass, debris mixed together) stays IGNORE

# approximate full widths (m) used to turn OSM road centre lines into areas
ROAD_WIDTH = {"motorway": 12, "trunk": 10, "primary": 9, "secondary": 8, "tertiary": 7,
              "residential": 6, "unclassified": 6, "living_street": 5, "service": 4,
              "track": 3, "footway": 1.5, "path": 1.5, "cycleway": 2, "steps": 1.5,
              "pedestrian": 4, "bridleway": 2}


# ----------------------------------------------------------------- Coast Train
def load_coast_train(npz_path):
    """Image (uint8 RGB) and 7-class mask; development pixels = DEV."""
    d = np.load(npz_path, allow_pickle=True)
    key = "orig_image" if "orig_image" in d.files else "image"
    img = d[key][..., :3].astype(np.uint8)
    classes = [str(c) for c in d["classes"]]
    lab = d["label"]
    idx = lab.argmax(-1) if lab.ndim == 3 else lab
    missing = [c for c in classes if c not in CT_MAP]
    if missing:
        raise ValueError(f"{Path(npz_path).name}: unknown classes {missing}")
    mask = np.array([CT_MAP[c] for c in classes], np.uint8)[idx]
    mask[img.max(-1) == 0] = IGNORE          # black areas outside the survey
    return img, mask


def read_georef(set_dir):
    """npz file name -> georeference row from the Coast Train CSV."""
    set_dir = Path(set_dir)
    rows = {}
    for f in set_dir.glob("*.csv"):
        for r in csv.DictReader(open(f, newline="")):
            rows[r["annotation_image_filename"].split("/")[-1]] = r
    return rows


# ----------------------------------------------------------------- OpenStreetMap
def load_osm(path):
    """Buildings, parking areas and roads (with width) from an Overpass GeoJSON."""
    g = json.load(open(path, encoding="utf-8"))
    buildings, parking, roads = [], [], []
    for f in g["features"]:
        p, geom = f.get("properties", {}), f.get("geometry") or {}
        t, c = geom.get("type"), geom.get("coordinates")
        if not c:
            continue
        if "building" in p and t in ("Polygon", "MultiPolygon"):
            buildings.append(geom)
        elif p.get("amenity") == "parking" and t in ("Polygon", "MultiPolygon"):
            parking.append(geom)
        elif "highway" in p and t in ("LineString", "MultiLineString"):
            roads.append((geom, ROAD_WIDTH.get(p["highway"], 4)))
        elif "highway" in p and t in ("Polygon", "MultiPolygon"):
            parking.append(geom)        # pedestrian squares etc.
    return {"buildings": buildings, "parking": parking, "roads": roads}


def _project(geom, epsg):
    """Reproject a GeoJSON geometry from WGS84 lon/lat to epsg."""
    from rasterio.warp import transform_geom
    return transform_geom("EPSG:4326", f"EPSG:{epsg}", geom)


def osm_masks(osm, georef, shape):
    """Rasterise OSM buildings and roads onto one Coast Train image grid.
    Returns (building_mask, road_mask) as boolean arrays."""
    from rasterio.features import rasterize
    from rasterio.transform import from_bounds
    from scipy import ndimage as ndi
    h, w = shape
    xmin, xmax = float(georef["XMin"]), float(georef["XMax"])
    ymin, ymax = float(georef["YMin"]), float(georef["YMax"])
    epsg = int(float(georef["epsg"]))
    tr = from_bounds(xmin, ymin, xmax, ymax, w, h)
    px = (xmax - xmin) / w
    pad = 50.0                                   # metres around the tile
    def near(geom):
        c = np.array(_flat(geom["coordinates"]))
        return (c[:, 0].min() < xmax + pad and c[:, 0].max() > xmin - pad and
                c[:, 1].min() < ymax + pad and c[:, 1].max() > ymin - pad)
    proj = lambda gs: [g for g in (_project(g, epsg) for g in gs) if near(g)]

    b = proj(osm["buildings"])
    bmask = (rasterize([(g, 1) for g in b], (h, w), transform=tr, fill=0, dtype="uint8") > 0
             if b else np.zeros((h, w), bool))
    pk = proj(osm["parking"])
    rmask = (rasterize([(g, 1) for g in pk], (h, w), transform=tr, fill=0, dtype="uint8") > 0
             if pk else np.zeros((h, w), bool))
    by_width = {}
    for geom, width in osm["roads"]:
        gp = _project(geom, epsg)
        if near(gp):
            by_width.setdefault(width, []).append(gp)
    for width, gs in by_width.items():
        line = rasterize([(g, 1) for g in gs], (h, w), transform=tr, fill=0,
                         dtype="uint8", all_touched=True) > 0
        r = max(1.0, width / 2 / px)                   # half width in pixels
        rmask |= ndi.distance_transform_edt(~line) <= r
    return bmask, rmask


def _flat(c):
    while isinstance(c[0][0], (list, tuple)):
        c = [p for part in c for p in part]
    return c


def split_development(mask, bmask, rmask):
    """Development pixels -> buildings (inside an OSM outline), roads (on an
    OSM road or car park), other (the rest). Other labels are not changed."""
    out = mask.copy()
    dev = mask == DEV
    out[dev] = OTHER
    out[dev & rmask] = ROADS
    out[dev & bmask] = BUILDINGS
    return out


# ----------------------------------------------------------------- RescueNet
def load_rescuenet(img_path, lab_path, scale=1 / 3):
    """Image and 7-class mask, resized by `scale` (RescueNet is ~1.7 cm/px;
    1/3 gives ~5 cm/px, the same as the Coast Train drone orthophotos)."""
    img = Image.open(img_path).convert("RGB")
    lab = Image.open(lab_path)
    w, h = img.size
    size = (int(round(w * scale)), int(round(h * scale)))
    img = np.array(img.resize(size, Image.BILINEAR))
    lab = np.array(lab.resize(size, Image.NEAREST))
    return img, RESCUENET_LUT[lab]


# ----------------------------------------------------------------- tiling
def grid_tiles(img, mask, size=512, max_ignore=0.5, overlap=False):
    """Yield (y, x, image_tile, mask_tile). Without overlap the image is padded
    to a multiple of size; with overlap, tiles are spread evenly to cover it."""
    h, w = mask.shape
    if overlap and h >= size and w >= size:
        ys = np.linspace(0, h - size, max(1, int(np.ceil(h / size)))).astype(int)
        xs = np.linspace(0, w - size, max(1, int(np.ceil(w / size)))).astype(int)
        for y in ys:
            for x in xs:
                m = mask[y:y + size, x:x + size]
                if (m == IGNORE).mean() <= max_ignore:
                    yield int(y), int(x), img[y:y + size, x:x + size], m
        return
    H, W = -(-h // size) * size, -(-w // size) * size
    ip = np.zeros((H, W, 3), np.uint8); ip[:h, :w] = img
    mp = np.full((H, W), IGNORE, np.uint8); mp[:h, :w] = mask
    for y in range(0, H, size):
        for x in range(0, W, size):
            m = mp[y:y + size, x:x + size]
            if (m == IGNORE).mean() <= max_ignore:
                yield y, x, ip[y:y + size, x:x + size], m


def class_counts(m):
    n = np.bincount(m.ravel(), minlength=256)
    return {c: float(n[i]) for i, c in enumerate(CLASS_NAMES)} | {"ignore": float(n[IGNORE])}


def colourise(mask):
    """Mask -> RGB picture using COLOURS (ignore = white)."""
    lut = np.full((256, 3), 255, np.uint8)
    for i, c in enumerate(COLOURS):
        lut[i] = [int(c[k:k + 2], 16) for k in (1, 3, 5)]
    lut[DEV] = (255, 0, 255)
    return lut[mask]
