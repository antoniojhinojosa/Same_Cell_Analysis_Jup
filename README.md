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

## Population-level analysis

The `Population_Analysis/` folder contains standalone Python scripts for analysing pooled data from Igor Pro without requiring individual neurons to be matched across sessions.

| Script | Purpose |
| --- | --- |
| `Responsivity_FOV_LMM_Population.py` | LMM comparisons of responsive-cell counts per field of view across sessions. |
| `Responsivity_FOV_LMM_Interactions.py` | Analysis of session effects and session × condition interactions. |
| `Population_Opto_S1S6S7_LMM.py` | LMM analysis of optogenetic effects on response amplitude and adaptive index across sessions. |
| `Relative_Change.py` | Calculation of percentage changes and propagation of the associated SEM. |

Configure the input file paths and analysis settings before running each script.

## Example dataset and runtime

Extract `20260923_SST_Hab_MLSpike_SameCell.zip` from the `Example_Data/` folder, open `Habituation/ROI_matching_S1S6_SST_Hab_MLSpike.ipynb`, update `PXP_PATH` to point to the extracted file and run all cells.

The complete analysis takes approximately 30 minutes on a standard desktop computer. Runtime varies with the number of fields of view, ROIs and sessions included.

## Licence

Apache License 2.0.
