# MarkerRank

Code and data for "Evaluating multi-omics drug response prediction models against known pharmacogenomic associations on held-out cell lines" (under review).

A drug-response model is normally judged by how closely its predictions match a
screen. This repository holds the code for a different measurement: given a
marker-drug association the literature already establishes, does a model place
marker-positive cell lines on the side the marker implies? Twelve predictors are
scored on identical held-out rows under four splitting protocols, and each is set
against a ceiling estimated from assay spread.

## What the paper found

| | |
|---|---|
| Panel | 87 marker-drug associations, 79 of them scored |
| Predictors | 12, scored on identical held-out rows |
| Protocols | random pairs, cell-blind, drug-disjoint, tissue-disjoint |
| Attainable correlation | a band, not a point, because assay spread is estimated at 1.17 to 1.33 in log units |

Under the cell-blind protocol, a predictor reading nothing but a compound and a
tissue label ranks above DeepFusionCDR on four separate measurements.

## Layout

| Folder | |
|---|---|
| panel/ | building the panel and deciding which rows are testable |
| data_prep/ | omics layers, feature assembly, the four protocols' folds |
| predictors/ | CDR-Lite, the structure-free baselines, the learner ladder |
| recovery/ | the measurement itself, its intervals, and the ceiling |
| figures/ | one script per figure |
| data/ | the panel and the estimates of assay spread |

recovery/main_recovery.py is where to start reading.

## Setup

Tested on Python 3.13.

    pip install -r requirements.txt
    export PYTHONPATH=$PWD/data_prep:$PWD/lib:$PWD/predictors:$PWD/figures

The PYTHONPATH line is needed because the pipeline is split by stage, and the
predictor scripts read features, splits and omics from data_prep/.

## Full reproduction

The screens are not redistributed here. Download them from their own sources,
with the release versions listed in data/README.md:

- GDSC2 IC50 values and the mutation, copy number and expression profiles, from
  the GDSC portal at Sanger
- Methylation, from CCLE

The two are joined on the Sanger model identifier.

Then point the scripts at your own copy:

    export MARKERRANK_HOME=/path/to/your/data
    python recovery/main_recovery.py --pred <predictions.csv.gz> --out <output-dir>

Every script takes --root or --out. The defaults point at the authors' own
layout and are meant to be overridden.

Training used one NVIDIA GeForce RTX 3080 Ti with 12 GB of memory.

## Reproducibility

Intervals come from 2,000 bootstrap resamples at seed 12345, with the resampling
unit matched to the held-out unit: a cell-blind interval resamples cell lines,
not rows.

## What is deliberately absent

- The screens themselves. Download them; data/README.md names each release.
- Model checkpoints.
- The run logs and failed runs from the working directory.

## Naming

The code predates the panel being renamed. Where an older comment says
"biomarker", the paper says "pharmacogenomic association".

## Licence

Code under MIT, see LICENSE. The panel in data/ and the per-pair predictions
under CC0 1.0, matching the Zenodo deposit.

## Citing

Cite the paper. Data archived at Zenodo: https://doi.org/10.5281/zenodo.25571805
