# Variable Star Classification and Cross-Survey Generalization with Gaia and ZTF

**Undergraduate Research · Borough of Manhattan Community College (BMCC) · [Sumaitat Ebshar](https://github.com/sumaitate)**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikit-learn&logoColor=white)
![Astropy](https://img.shields.io/badge/Astropy-Astronomy-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

This project uses machine learning to classify four types of variable stars and tests how well models trained on Gaia DR3 observations perform on observations from the Zwicky Transient Facility (ZTF). Using 1,978 stars, 85,243 cleaned Gaia observations, and two astronomical surveys, the research measures how feature selection and period estimation affect classification within and across surveys.

Variable stars help astronomers study stellar properties, evolution, and astronomical distances. Understanding which features remain useful across surveys can help improve automated classification when observations differ in frequency, precision, and wavelength.

![Representative variable star light curves](reports/figures/period_validation/revised_phase_folded_examples.png)

Light curves folded by their variability periods, showing differences in brightness patterns across stellar classes.

## Key Findings

- **Gaia Classification:** Histogram Gradient Boosting achieved 97.38% accuracy compared with a 24.27% random baseline, using spatial cross-validation to separate training and evaluation by sky region.
- **Cross-Survey Performance:** On 551 matched stars, macro-F1 decreased from approximately 0.93 to 0.68–0.70 when Gaia-trained models were evaluated on ZTF observations.
- **Period Estimation:** Removing period-derived features reduced cross-survey macro-F1 to 0.46–0.50 on the 551-star matched sample.
- **Feature Selection:** Removing five potentially observation-sensitive features improved Random Forest cross-survey macro-F1 from 0.6807 to 0.7553, although its within-Gaia performance decreased.

*Macro-F1 measures classification performance by balancing incorrect and missed predictions while giving each class equal weight. A score of 1 represents perfect classification.*

**Reproducibility:** Frozen datasets, SHA-256 checksums, locked dependencies, fixed data partitions, saved models, executed Gaia notebooks, reference results, and automated tests.

## Data

| | Gaia DR3 | ZTF DR24 |
|---|---|---|
| Initial sources | 2,000 | 599 matched sources |
| Final modeling sources | 1,978 | 551 |
| Photometric band | G | r |
| Data source | [Gaia Archive](https://gea.esac.esa.int/archive/) | [NASA/IPAC IRSA](https://irsa.ipac.caltech.edu/Missions/ztf.html) |

The initial Gaia sample contains 500 sources from each of four classes: RR Lyrae, Cepheids, eclipsing binaries, and long-period variables. Sources were selected from Gaia DR3's class-specific variability tables and required individual brightness measurements and a published period or frequency.

Quality filtering retained 85,243 of 90,126 Gaia observations. Requiring at least 20 usable observations excluded 22 RR Lyrae sources. ZTF sources were matched to Gaia within one arcsecond, with 551 meeting the requirements for cross-survey analysis.

## Methodology

- **Data processing:** Retrieved, cleaned, and cross-matched astronomical observations using ADQL and Astroquery.
- **Feature engineering:** Extracted 43 candidate features describing brightness, color, variability, periodicity, and light-curve shape. Selected 24 predictors for the main Gaia experiments and 20 shared predictors for cross-survey analysis.
- **Period estimation:** Used Lomb–Scargle periodograms to estimate variability periods and compared them with published Gaia reference periods. Catalog periods were excluded from the primary classification predictors. Period-derived features were treated as missing when their false-alarm probability exceeded 0.01.
- **Classification:** Compared Logistic Regression, Random Forest, and Histogram Gradient Boosting against a stratified dummy baseline.
- **Evaluation:** Used repeated spatial cross-validation, feature ablation, permutation importance, a locked test partition, and spatial bootstrap confidence intervals.

Models were evaluated using five repeats of five-fold stratified group cross-validation, with HEALPix sky cells (`nside=16`) as spatial groups. Stars from the same sky cell were never split between training and evaluation within a fold.

The final experiments used fixed hyperparameters and a base random seed of 42. Confidence intervals were estimated using 1,500 spatial bootstrap samples.

Feature definitions, model settings, and evaluation procedures are documented in the [Python package](gaia_variable_stars/) and [notebooks](notebooks/).

## Results

### Gaia Classification

| Model | Accuracy | Macro-F1 | 95% CI (Macro-F1) |
|---|---:|---:|---:|
| Dummy baseline | 24.27% | 0.2418 | 0.2205–0.2557 |
| Logistic Regression | 94.37% | 0.9434 | 0.9199–0.9592 |
| Random Forest | 96.80% | 0.9678 | 0.9507–0.9753 |
| Histogram Gradient Boosting | **97.38%** | **0.9737** | 0.9613–0.9803 |

Random Forest also achieved **98.22% accuracy and 0.9797 macro-F1** on a locked test partition of 449 sources. This partition was fixed after exploratory analysis, limiting its independence from earlier experiments.

[Classification Results](models/gaia_classification/) · [Locked test results](models/locked_test/)

### Feature Contribution

![Feature Ablation Results](reports/figures/gaia_classification/ablation.png)

*Classification performance across feature sets. Error bars show 95% spatial bootstrap confidence intervals.*

Using only color and mean brightness, Random Forest achieved a macro-F1 of 0.6320. Adding information about how brightness changes over time and using the full predictor set raised performance to 0.9678.

Without period-derived features, Histogram Gradient Boosting still achieved a macro-F1 of 0.9376. This shows that other variability features remain useful when reliable period estimates are unavailable.

### Cross-Survey Generalization

The cross-survey experiments use 551 matched stars, 20 shared predictors, and consistent spatial cross-validation partitions. The Gaia baseline differs from the main classification results because these experiments use a smaller sample and a different feature set.

| Experiment | Random Forest | Histogram Gradient Boosting |
|---|---:|---:|
| Gaia → Gaia | 0.9362 | 0.9330 |
| Gaia → ZTF | 0.6807 | 0.6988 |
| ZTF → ZTF | 0.8390 | 0.8534 |
| Gaia → ZTF without period features | 0.4969 | 0.4583 |
| Gaia → ZTF with reduced feature set | 0.7553 | 0.7425 |

*All scores are macro-F1. Arrows indicate the training survey → evaluation survey.*

![Cross-survey Classification Results](reports/figures/ztf/model_comparison.png)

*Classification performance within and across surveys, with 95% spatial bootstrap confidence intervals.*

- **Survey transfer reduces performance.** Gaia-trained models lose approximately 23–26 percentage points in macro-F1 when evaluated on ZTF. Training directly on ZTF recovers roughly 62–66% of that performance gap.
- **Period features are important for transfer.** Removing them reduces cross-survey macro-F1 by 18.38 percentage points for Random Forest and 24.05 percentage points for Histogram Gradient Boosting.
- **Feature selection improves Random Forest transfer.** Removing five potentially observation-sensitive features improves cross-survey macro-F1 by 7.46 percentage points (95% CI: +1.53 to +14.89), but reduces within-Gaia macro-F1 from 0.9362 to 0.8722. Histogram Gradient Boosting improves by approximately 4.4 percentage points, although its confidence interval includes zero.

The reduced feature set excludes `sf_short`, `sf_ratio`, `max_visit_slope`, `stetson_j`, and `von_neumann_eta`. These features describe variability over time and may respond differently to survey observation patterns.

The results show that features useful for classification within one survey are not necessarily the best features for transferring a model to another.

[Full Cross-Survey Results](models/ztf/) · [Paired Performance Comparisons](reports/figures/ztf/paired_performance_differences.png)

### Period Recovery

Period estimates from both surveys were compared with published Gaia reference periods for 539 matched sources whose reference periods were within both surveys' search ranges.

Gaia showed higher period agreement across all four stellar classes under the adopted validation criteria. The largest difference occurred among long-period variables, with recovery rates of 70.6% for Gaia and 17.6% for ZTF.

[Period recovery by class](reports/figures/ztf/period_recovery.png)

## Limitations

This is an undergraduate research project on class-balanced, catalog-labeled samples. The findings apply to these samples and conditions, not to all variable stars or surveys.

- **Reference Labels:** Classifications come from Gaia's class-specific variability processing, which uses Gaia photometry. Within-Gaia results therefore partly measure agreement with Gaia's existing analysis rather than independently confirmed stellar classifications.
- **Sample Selection:** The class-balanced Gaia sample does not represent natural variable star class frequencies. The ZTF-matched sample covers 27.9% of the Gaia modeling population and provides independent photometry, not independent labels.
- **Test Independence:** The locked test partition was fixed after exploratory analysis, limiting its independence from earlier research decisions.
- **Feature Selection:** The reduced feature set was evaluated on the matched sample. Its transfer improvement has not been independently validated on another stellar population.
- **Period Recovery:** Sparse observations, harmonic ambiguity, and restricted search ranges can limit period estimation.
- **Survey Differences:** Observation cadence, wavelength coverage, and measurement precision may affect transfer performance. These experiments do not isolate their individual effects.

The cross-survey findings are limited to the 551 matched stars, Gaia G-band and ZTF r-band observations, and the four studied stellar classes.

## Reproducibility

### Environment Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). Clone the repository and run the following commands from its root directory:

```bash
uv sync --locked
shasum -a 256 -c data_sha256.txt
uv run --locked jupyter lab
```

On Linux, use `sha256sum -c data_sha256.txt` to verify the frozen datasets.

### Reproducing the Results

Run the notebooks in the following dependency order:

| Notebook | Purpose |
|---|---|
| `02_gaia_fe.ipynb` | Extract stellar features and estimate periods. |
| `03_gaia_validation.ipynb` | Validate period estimates against catalog reference periods. |
| `01_gaia_eda.ipynb` | Examine data quality, sample properties, and observation patterns. |
| `04_gaia_modeling.ipynb` | Reproduce classification, feature ablation, and statistical evaluation. |
| `05_ztf_extension.ipynb` | Reproduce cross-survey experiments and period recovery analysis. |

When reproducing from frozen data, skip the final live Gaia query cell in notebook 03. The required metadata is already included.

Reproduce the locked test evaluation and run the automated tests:

```bash
uv run --locked python scripts/locked_evaluation.py evaluate
uv run --locked pytest
```

Compare regenerated results with `reproducibility/rank_reference.csv` and `reproducibility/ztf_reference.csv`. Executed Gaia notebooks are available in `reproducibility/executed/`.

Live archive retrieval is separate from frozen-data reproduction. The acquisition procedures are documented in `gaia_variable_stars/dataset.py` and `gaia_variable_stars/ztf_dataset.py`.

## Repository Structure

```text
gaia-varstars/
├── data/
│   ├── raw/                    # Original Gaia and ZTF observations
│   ├── interim/                # Cleaned and labeled datasets
│   └── processed/              # Extracted features and validation tables
├── gaia_variable_stars/
│   ├── __init__.py
│   ├── config.py               # Project configuration
│   ├── dataset.py              # Gaia acquisition and processing
│   ├── features.py             # Light-curve feature extraction
│   ├── style.py                # Plotting configuration
│   └── ztf_dataset.py          # ZTF acquisition and processing
├── notebooks/
│   ├── 01_gaia_eda.ipynb
│   ├── 02_gaia_fe.ipynb
│   ├── 03_gaia_validation.ipynb
│   ├── 04_gaia_modeling.ipynb
│   └── 05_ztf_extension.ipynb
├── models/
│   ├── gaia_classification/    # Gaia classification results
│   ├── locked_test/            # Locked evaluation and saved model
│   ├── ztf/                    # Cross-survey results
│   ├── cv.csv                  # Cross-validation metrics
│   ├── model.joblib             # Trained Random Forest model
│   ├── pred.csv                # Out-of-fold predictions
│   └── rank.csv                # Summary performance metrics
├── reports/
│   └── figures/                # Research figures and diagnostic plots
├── reproducibility/
│   ├── executed/               # Executed Gaia notebooks
│   ├── rank_reference.csv      # Reference Gaia results
│   └── ztf_reference.csv       # Reference ZTF results
├── scripts/
│   └── locked_evaluation.py    # Locked test evaluation
├── splits/                     # Fixed train, validation, and test IDs
├── tests/
│   ├── test_features.py
│   └── test_ztf_dataset.py
├── archive/
│   └── exploratory/           # Earlier experiments
├── data_sha256.txt              # Frozen dataset checksums
├── pyproject.toml               # Project and dependency configuration
├── uv.lock                      # Locked dependency versions
├── CITATION.cff                 # Software citation metadata
├── LICENSE                      # Software license
└── README.md
```

## Citation and License

Software citation information is available in [CITATION.cff](CITATION.cff). The research software is released under the [MIT License](LICENSE).

Observational data remain subject to the original providers' terms and acknowledgment requirements: [Gaia DR3](https://gea.esac.esa.int/archive/documentation/GDR3/Miscellaneous/sec_credit_and_citation_instructions/) and [ZTF DR24](https://irsa.ipac.caltech.edu/Missions/ztf.html).
