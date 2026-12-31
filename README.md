# Longitudinal Cell Analysis

Python notebooks for longitudinal tracking and analysis of neuronal responses in layer 2/3 of mouse primary visual cortex during habituation and reward association.

The pipeline combines image registration, automated ROI matching, extraction of neuronal response properties and statistical analysis using linear mixed models (LMMs).

## Repository contents

| Folder | Description |
| --- | --- |
| `Habituation` | Longitudinal analysis of PCs, PV, SST and VIP interneurons during habituation. |
| `Reward` | Corresponding analyses during reward association. |
| `Control` | Analysis of control experiments. |
| `Sess7` | Pairwise comparisons with responses to an orthogonal stimulus in session 7. |
| `Opto` | Analysis of optogenetic silencing and activation across sessions. |
| `RevOpto` | Quantification of optogenetic suppression within the targeted interneuron populations. |
| `Population_Analysis` | Population-level statistical analyses of responsivity, response amplitude, adaptive index and optogenetic effects. |

## Analysis workflow

1. Load experimental data from an Igor Pro packed experiment (`.pxp`).
2. Align ROI masks using global translation and non-rigid Coherent Point Drift (CPD) registration.
3. Identify corresponding ROIs across sessions using one-to-one matching based on spatial overlap, centroid distance and neighbourhood similarity.
4. Extract stimulus responsivity, response amplitude, adaptive index (AI) and optogenetic effects, as appropriate.
5. Perform statistical analyses and export matching tables, quality-control images and results as CSV or Excel files.

Calcium-based and MLSpike-based analyses are identified by `Ca` and `MLSpike` in the notebook filenames, respectively.

The auxiliary script `make_roi_sd_overlays.py` generates standard-deviation images with coloured ROI masks for visual inspection.

## Installation and usage

The main Python dependencies can be installed using:

```bash
pip install notebook igor2 numpy pandas scipy matplotlib pycpd statsmodels openpyxl tifffile
```

Open the relevant Jupyter notebook, update the experimental file paths and configuration parameters, and run the cells sequentially.

The output CSV files can also be imported into Igor Pro using the procedures in [IgorPro_BatchProcessingMice](https://github.com/antoniojhinojosa/IgorPro_BatchProcessingMice).


## Licence

Apache License 2.0.
