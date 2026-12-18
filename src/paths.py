"""Folder locations used by every notebook.

Project layout (everything lives in one folder):
    data/raw/          downloaded datasets (see notebooks/00_preparation.ipynb)
        coast_train/       Orthophoto_8_001, Orthophoto_9_001, Orthophoto_12_001 (Coast Train .npz files)
        madeira_surveys/   <date>_MadeiraBeachFL_SfMproducts/ (orthomosaic + DEM per survey)
        madrid/            Madrid_v0.1_Data/{Train,Test}/
        rescuenet/         segmentation-{train,validation,test}set/
        openstreetmap/     osm_sites.geojson
    data/processed/    files the notebooks create (tiles, MADRID labels, survey class maps)
    data/downloads/    downloaded zip files before extraction
    models/            trained models and their scores
    figures/           figures the notebooks save
    notebooks/         the notebooks, run in order 00 to 09
    src/               this code
"""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RAW = PROJECT / "data" / "raw"
DOWNLOADS = PROJECT / "data" / "downloads"
DATA = PROJECT / "data" / "processed"
MODELS = PROJECT / "models"
FIGS = PROJECT / "figures"

COAST_TRAIN = RAW / "coast_train"
MADEIRA = RAW / "madeira_surveys"
MADRID = RAW / "madrid" / "Madrid_v0.1_Data"
RESCUENET = RAW / "rescuenet"
OSM_FILE = RAW / "openstreetmap" / "osm_sites.geojson"

CODE = PROJECT   # older name for the project folder, kept so existing code still works

for _d in (RAW, DOWNLOADS, DATA, MODELS, FIGS):
    _d.mkdir(parents=True, exist_ok=True)
