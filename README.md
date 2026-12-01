# Machine Learning Classification of Variable Stars Using Gaia DR3 and ZTF Time-Series Photometry
Supervised machine learning classification of 4 variable-star classes using astronomical time-series photometry, investigating feature importance, period recovery, and cross-survey generalization.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-data-150458?logo=pandas&logoColor=white)
![Astropy](https://img.shields.io/badge/Astropy-Lomb--Scargle-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)

![Phase-folded example light curves, one per class](reports/figures/period_validation/revised_phase_folded_examples.png)

---

## Overview

Variable stars exhibit changes in brightness that provide information about stellar properties, evolution, and astronomical distances. Irregular observations and overlapping photometric characteristics complicate their automated classification. This research classifies RR Lyrae, Cepheids, eclipsing binaries, and long-period variables using Gaia DR3 photometry, evaluating the contribution of light-curve features, the importance of period recovery, and classification generalizability across Gaia and ZTF.

### Research Question

How accurately can interpretable features extracted from astronomical light curves classify variable stars, and how do photometric feature families, period recovery, and observational survey differences influence classification performance?

### Key Contributions

- Achieved 97.38% accuracy and 0.974 macro-F1 using Histogram Gradient Boosting on Gaia observations.
- Demonstrated that classification remains effective without period-derived features, achieving up to 0.94 macro-F1.
- Quantified cross-survey performance deterioration and demonstrated that period-derived features improve Gaia-to-ZTF classification by 18.38–24.05 macro-F1 percentage points.

---

## Methodology

### Data Acquisition and Processing

Gaia DR3 epoch photometry was pulled using ADQL and Astroquery for 2,000 sources, with 500 representatives per class. Quality filtering kept 85,243 photometric observations, and a minimum requirement of 20 observations per source reduced the modeling population to 1,978 stars.

Independent ZTF DR24 r-band photometry was then retrieved through the NASA/IPAC Infrared Science Archive. Positional cross-matching in one arcsecond identified 599 corresponding sources, of which 551 remained eligible after quality filtering.

### Exploratory Data Analysis

In the exploratory stage, the brightness distributions, photometric uncertainty, missing values, observational cadence, and spatial coverage was examined. Overlapping brightness and color distributions motivated the extraction of features describing temporal variability. Spatial differences in observational coverage informed the use of geographically grouped model evaluation.

### Feature Engineering

Based on the results from the previous stage, 43 candidate predictors were extracted from individual light curves. Descriptive statistics characterize brightness distributions, Lomb–Scargle periodograms estimate periodicity, and Fourier decomposition quantifies light-curve morphology. Structure functions and temporal statistics measure variability independently of the estimated period.

The primary Gaia models use 24 predictors, while cross-survey experiments use 20 shared predictors calculated through the same feature-extraction implementation.

### Period Validation

The estimated periods were compared against published Gaia reference periods using a baseline-dependent phase-drift criterion. Validation differentiates the exact, half-period, and double-period agreement to account for harmonic ambiguity. Published periods are excluded from primary classification models and used mainly for validation and diagnostic oracle experiments.


  
---

## Results

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Dummy (stratified guessing) | 0.2427 | 0.2418 |
| Logistic Regression | 0.9437 | 0.9434 |
| Random Forest (primary) | 0.9680 | 0.9678 |
| Histogram Gradient Boosting | 0.9738 | 0.9737 |

| Random Forest feature set | Macro-F1 |
|---|---:|
| Color + mean brightness only | 0.6320 |
| Brightness statistics only | 0.6279 |
| Time-domain (statistics + period + Fourier) | 0.9256 |
| Time-domain + color | 0.9496 |
| All primary feature families | 0.9678 |

![Confusion Matrix](reports/figures/gaia_classification/confusion.png)

Classification errors occur primarily between classes with overlapping photometric characteristics. Long-period variables exhibit the highest Random Forest recall at 99.80%.

Classification remains effective without period-derived predictors, achieving macro-F1 scores of 0.9304 with Random Forest and 0.9376 with Histogram Gradient Boosting.

### Locked Test Results

Random Forest evaluated on 449 held-out sources.

| Metric | Score | 95% CI |
|---|---:|---:|
| Accuracy | 0.9822 | 0.9481–0.9920 |
| Macro-F1 | 0.9797 | 0.8089–0.9895 |
| Balanced Accuracy | 0.9795 | 0.9747–0.9926 |

Results are stored in `models/locked_test/`.
 The comparatively wide 95% confidence interval for macro-F1 (0.8089–0.9895) reflects the limited number of independent spatial groups and the unequal distribution of stellar classes across those groups. The locked test set contains 449 sources distributed across 13 HEALPix cells. Of the 118 Cepheids, 116 are concentrated in a single HEALPix cell.

When this cell is omitted during spatial bootstrap resampling, Cepheid support can become extremely small. In the five lowest-performing bootstrap replicates, only one true Cepheid was represented, resulting in Cepheid precision between 0.1111 and 0.2000 despite perfect recall. Because macro-F1 incorporates both precision and recall while balanced accuracy measures mean class recall, macro-F1 is particularly sensitive to these changes in class representation.

The confidence intervals were independently reproduced from the saved test predictions using the original random seed and 1,500 accepted HEALPix-cell bootstrap replicates. An additional 124 replicates were rejected because at least one true stellar class was absent. All reproduced confidence intervals matched the original results.

The reported interval is retained because it reflects uncertainty under the adopted spatial resampling procedure, conditional on all four classes being represented.

### Cross-Survey Validation Using ZTF Photometry

Cross-survey validation was conducted using independent ZTF DR24 r-band photometric observations of a spatially matched subset of the existing Gaia DR3 cohort. Of the 1,978 Gaia modeling sources, 599 were matched to ZTF objects and 551 satisfied the photometric quality and observation-count requirements.

This evaluation assesses classification transfer between observational surveys for matched astronomical sources. ZTF provides independent photometric measurements, while the stellar population and reference classifications originate from Gaia DR3.

| Class | Matched | Eligible |
|---|---:|---:|
| RR Lyrae | 191 | 175 |
| Cepheid | 73 | 70 |
| Eclipsing Binary | 232 | 226 |
| Long-Period Variable | 103 | 80 |
| Total | 599 | 551 |

#### Period Recovery

Comparison restricted to 539 sources with searchable reference periods in both surveys.

| Class | Gaia | ZTF |
|---|---:|---:|
| RR Lyrae | 91.4% | 53.1% |
| Cepheid | 97.1% | 78.6% |
| Eclipsing Binary (half-period) | 74.3% | 56.2% |
| Long-Period Variable | 70.6% | 17.6% |

![Period recovery](reports/figures/ztf/period_recovery.png)

#### Cross-Survey Classification

| Experiment | RF Macro-F1 | HGB Macro-F1 |
|---|---:|---:|
| Gaia to Gaia | 0.9362 | 0.9330 |
| Gaia to ZTF | 0.6807 | 0.6988 |
| ZTF to ZTF | 0.8390 | 0.8534 |
| Gaia to ZTF (period-free) | 0.4969 | 0.4583 |

![Cross-survey model comparison](reports/figures/ztf/model_comparison.png)

#### Paired Macro-F1 Differences

| Comparison | RF | HGB |
|---|---:|---:|
| Cross-survey change | -0.2555 | -0.2342 |
| ZTF training improvement | +0.1582 | +0.1546 |
| Period feature contribution | +0.1838 | +0.2405 |

All paired 95% spatial bootstrap confidence intervals exclude zero.

Cross-survey classification performance declines substantially relative to the matched Gaia baseline. Training directly on ZTF recovers much of this performance. Period-derived features remain valuable during survey transfer despite reduced agreement with catalog reference periods.

Results are stored in `models/ztf/`.

---
## Limitations

- Gaia DR3 catalog classifications are reference labels rather than independently confirmed ground truth.
- The selected Gaia cohort does not represent natural variable-star class frequencies.
- The locked Gaia test partition was established retrospectively after exploratory cross-validation.
- Sparse sampling, harmonic ambiguity, and restricted period-search ranges limit physical period recovery.
- The phase-drift agreement criterion depends on the observational baseline.
- The matched ZTF cohort represents 27.9% of the Gaia modeling population, with unequal coverage across classes.
- Cross-survey differences cannot be attributed independently to cadence, passband, or measurement noise.
- ZTF provides independent photometric observations but retains Gaia reference classifications.

---

## Reproducibility

Clone the repository and install the locked environment:

```bash
git clone https://github.com/sumaitate/gaia-varstars.git
cd gaia-varstars
uv sync --locked
shasum -a 256 -c data_sha256.txt
```

On Linux, `sha256sum -c data_sha256.txt` can be used instead.

Execute the notebooks in the following order:

| Order | Notebook |
|---:|---|
| 1 | `02_gaia_fe.ipynb` |
| 2 | `03_gaia_validation.ipynb` |
| 3 | `01_gaia_eda.ipynb` |
| 4 | `04_gaia_modeling.ipynb` |
| 5 | `05_ztf.ipynb` |

Skip the final live Gaia query cell in notebook `03` and use the frozen validation data.

Gaia and ZTF feature engineering share the implementation in `gaia_variable_stars/features.py`.

To reproduce the locked Gaia evaluation:

```bash
uv run --locked python scripts/locked_evaluation.py evaluate
```

To reproduce the ZTF extension after generating the Gaia features and validation tables:

```bash
uv run --locked jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 notebooks/05_ztf_extension.ipynb
```

Reference results are preserved in:

- `reproducibility/rank_reference.csv`
- `reproducibility/ztf_reference.csv`

The Gaia pipeline has been reproduced from a fresh clone. ZTF reproduction uses frozen photometry, fixed random seeds, shared feature definitions, and repeated spatial cross-validation.

### Data Acquisition

Frozen observations are provided for computational reproduction without requiring live archive queries.

To retrieve observations from the astronomical archives:

```bash
uv run --locked python -m gaia_variable_stars.dataset
uv run --locked python -m gaia_variable_stars.ztf_dataset
```

Live archive retrieval is separate from frozen-data reproduction and may return different observations if archive contents change.

---

## Repository Structure

```text
├── README.md
├── pyproject.toml
├── uv.lock
├── data_sha256.txt
├── data/
├── gaia_variable_stars/
│   ├── __init__.py
│   ├── config.py
│   ├── dataset.py
│   ├── features.py
│   └── ztf_dataset.py
├── notebooks/
│   ├── 01_gaia_eda.ipynb
│   ├── 02_gaia_fe.ipynb
│   ├── 03_gaia_validation.ipynb
│   ├── 04_gaia_modeling.ipynb
│   └── 05_ztf_extension.ipynb
├── scripts/
│   └── locked_evaluation.py
├── splits/
│   ├── train_source_ids.csv
│   ├── validation_source_ids.csv
│   └── test_source_ids.csv
├── reproducibility/
│   ├── rank_reference.csv
│   └── ztf_reference.csv
├── models/
│   ├── locked_test/
│   └── ztf/
└── reports/figures/
```
