[README_reference.md](https://github.com/user-attachments/files/35781307/README_reference.md)
# SFRC Fatigue-Life Prediction — Methodological Reference

## Purpose

This repository provides a concise reference to the principal modeling ideas
used in the study of steel fiber-reinforced concrete (SFRC) fatigue-life
prediction. It is intended to help readers understand the model structure and
the proposed physical-consistency correction. It is **not** the original
research program and is **not intended to reproduce the paper's complete
numerical results**.

The code is deliberately presented as a methodological reference rather than
a turnkey analysis package. In particular, providing a database alongside
this repository is not intended to be sufficient to regenerate all reported
results.

## Repository contents

- `core_modeling.py` — reference implementation of the baseline predictor and
  the central T1-M1 correction workflow.
- `requirements.txt` — principal software dependencies.

## Modeling workflow

### 1. Input variables and target

The model uses seven input variables:

- Stress level (`S`)
- Fiber volume fraction (`Vf`)
- Fiber aspect ratio (`L/d`)
- Compressive strength (`fc`)
- Water-to-cement ratio (`W/C`)
- Stress ratio (`R`)
- Loading frequency (`Frequency`)

Fatigue life is modeled on the logarithmic scale, `log10(Nf)`.

### 2. Preprocessing and baseline prediction

The reference code outlines a training-set-fitted preprocessing pipeline
combining feature standardization and K-nearest-neighbor imputation. The
processed inputs are then used by TabICLv2 to obtain baseline fatigue-life
predictions.

Preprocessing is fitted within the training partition rather than on the
entire dataset, so held-out observations are not used to estimate the
preprocessing transformations.

### 3. T1-M1 physical-consistency correction

T1-M1 is the central methodological component represented in this repository.
For a query sample, the stress level is varied over a discrete grid while the
other input variables are held fixed. The baseline model is used to obtain a
stress-response profile. The prediction at the query's observed stress level
is retained as an anchor, and a non-increasing isotonic regression is applied
to the assembled response. The corrected prediction is read at the anchor
location.

The reference code retains the main sequence of this procedure, including the
31-node stress grid, virtual stress queries, the observed-stress anchor, and
the decreasing isotonic constraint. It does not include the complete
study-level experiment orchestration or all numerical and reporting routines.

### 4. Evaluation and interpretation

The manuscript reports several complementary analyses:

- Predictive performance using regression metrics over repeated
  train/test partitions.
- Physical-consistency assessment based on stress-response behavior.
- Split-conformal prediction for uncertainty assessment.
- SHAP-based feature-contribution analysis.

The reference code describes these branches but does not distribute the full
experiment schedules, result aggregation, calibration bookkeeping, or
interpretation workflow required to regenerate the reported tables and
figures.

## Scope and limitations

The following components are intentionally not included:

- The complete curated dataset and the full data-preparation pipeline.
- All record-level screening, exclusion, and validation decisions.
- The complete study-specific split schedule and experiment configuration.
- The full physical-consistency evaluation and result aggregation routines.
- The complete conformal calibration and test workflow.
- The complete SHAP computation, cross-run aggregation, and exports.
- CSV/Excel result-generation, paper-reporting, logging, and publication
  figure-generation scripts.

Accordingly:

1. This repository should be used to understand the methodological structure,
   not as a complete reproduction package.
2. A database supplied separately should not be assumed to be directly
   compatible with this reference code. The study-specific data preparation
   and loading adapter are not included.
3. The reference does not provide the complete experimental protocol needed
   to regenerate all reported metrics, uncertainty intervals, SHAP results,
   or figures.
4. The manuscript is the authoritative source for the complete experimental
   design and reported numerical findings.

## Environment

The code is written for Python 3.10 or later. Package versions and the
TabICLv2 installation should be checked for compatibility in the target
environment. The dependency list contains the principal packages used by the
reference code; it is not a lockfile for the original research environment.

## Running the reference

The script can be imported to inspect the model structure and method
documentation. It does not provide a turnkey command for running the paper's
experiments. The dataset adapter and study-specific evaluation protocols are
intentionally left outside this public reference.
