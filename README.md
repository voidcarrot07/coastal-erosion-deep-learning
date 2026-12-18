# Coastal Erosion Assessment Using Drone Surveillance Systems

U-Net, DeepLabV3+ and SegFormer label every pixel of drone images of beaches (water, sand, vegetation, buildings, roads, vehicles, other). The labels are used to find the waterline and the vegetation line, measure how they move between surveys, and measure sand volume change from the survey height maps.

Start with `notebooks/00_preparation.ipynb`: it covers the environment setup, the dataset links, extracting the downloads and a check that every file is in place.

## Folder layout

```
notebooks/      00_preparation to 09_paper_figures, run in order
src/            shared code imported by the notebooks; src/paths.py holds every folder path
tools/          label_tool.html, a browser tool for correcting label masks by hand
data/raw/       downloaded datasets (not in the repository, except OpenStreetMap)
data/processed/ files the notebooks create (tiles, MADRID labels, survey class maps)
data/downloads/ downloaded zip files before extraction
models/         scores and settings of every training run, and the weights of the two models used for the change analysis
figures/        figures the notebooks save (created on the first run, not in the repository)
```

## Run order

The order follows the system architecture in the paper: prepare the data, train the models, fine-tune, then map the surveys.

| Notebook | What it does | Time (GPU) |
|---|---|---|
| 00_preparation | Environment setup, dataset links, extraction and data check | a few min |
| 01_prepare_coast_train | Coast Train to four classes, 512 × 512 tiles, splits by site | ~10 min |
| 02_prepare_seven_classes | Coast Train, RescueNet and OpenStreetMap to seven classes; applies the hand-corrected masks | ~40 min |
| 03_train_and_compare_models | U-Net, DeepLabV3+ and SegFormer, three runs each, tested on Madeira Beach | ~3 h |
| 04_train_seven_classes | SegFormer with seven classes, three runs; precision, recall, F1 and kappa for all models (Table 5) | ~3.5 h |
| 05_madrid_finetune | MADRID coastlines to labels, SegFormer fine-tuning, shoreline error | ~2.5 h |
| 06_shoreline_change | Classifies the seven Madeira surveys; waterline and vegetation line along transects | ~20 min |
| 07_seven_class_change | Seven-class survey maps and line change, compared with four classes | ~25 min |
| 08_sand_volume | Sand volume change from the height maps | ~2 min |
| 09_paper_figures | Diagrams and the score chart used in the paper | <1 min |

Training notebooks skip runs that are already finished, so they can be stopped and run again. Each notebook ends with the name of the next one.

## Trained models

Every run's scores, settings and training history are in `models/`. Model weights (`best.pt`) are only included for the two models used by notebooks 06 to 08: `models/four_class/segformer_ft_madrid_s2` and `models/seven_class/segformer_7c_s1`. The others (about 1 GB) are recreated by notebooks 03 to 05.
