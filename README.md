# PM2.5 Label-Noise Robustness

Code for the paper **"Noise Robustness of Machine Learning, Deep Learning,
and Hybrid Models for Multi-Site Air Quality Prediction: An Empirical
Evaluation"**.

The study evaluates twelve models from three families (gradient boosting,
deep learning, hybrid ensembles) on all 12 stations of the Beijing
Multi-Site dataset under controlled label noise. The noise protocol covers
Gaussian noise at five levels under three independent seeds, five
sensor-fault noise types, joint feature and label noise, forecast horizons
up to 24 hours, and an external validation on the Seoul network. All results in the paper were produced by
this code under fixed random seeds.

Each numbered `.py` file holds the complete code of one Kaggle notebook. The
index below gives the section of the paper for each notebook.

## Notebook index

Multi-part experiments split the 12 stations across sessions. Each part is
independent and resumable. Results are checkpointed during the run, and a
rerun continues from the checkpoint.

| # | Notebook(s) | Experiment | Paper anchor | Additional required inputs |
|:--|:--|:--|:--|:--|
| 01 | `01_main_gb_ensembles_part1..4.py`, `_merge.py` | Main Gaussian grid, 5 gradient boosting and ensemble models, 2,340 runs | Sec. 4.1–4.5 | Merge reads the 4 part CSVs |
| 02 | `02_main_dl_part1..4.py` | Main Gaussian grid, sequence deep learning, 2,340 runs (GPU) | Sec. 4.1–4.5 | None |
| 03 | `03_modern_dl_patchtst.py`, `03_modern_dl_dlinear.py` | PatchTST and DLinear, 936 runs (GPU) | Sec. 4.1–4.2 | The DLinear notebook reads the PatchTST output for the merge |
| 04 | `04_results_merge_statistics.py` | Master merge (6,624 rows, 16 models) with Friedman, Wilcoxon with Holm correction, rank-biserial, Cliff's delta, Kendall's W, Nemenyi, and NSI | Sec. 4.1–4.6 | Outputs of 01 (merge), 02 (4 parts), 03 (merge), 15 |
| 05 | `05_noise_types_part1..8.py`, `_merge.py` | Five sensor fault types, 4,680 runs | Sec. 4.7 | Merge reads the 8 part CSVs |
| 06 | `06_meta_learner_coefficients.py`, `_folds.py` | Ridge meta-learner coefficient logging, 756 fits | Sec. 4.8 | None |
| 07 | `07_component_ablation_part1..6.py`, `_merge.py` | Ensemble component ablation, 8 configurations, 2,016 fits | Sec. 4.8 | Merge reads the 6 part CSVs |
| 08 | `08_feature_ablation_part1..2.py`, `_merge.py` | Feature category ablation, 9 configurations, 6,804 fits | Sec. 4.11 | Merge reads the 2 part CSVs |
| 09 | `09_horizons_part1..2.py` | Horizons +3/6/12/24 h with a persistence baseline, 1,440 fits | Sec. 4.12 | None |
| 10 | `10_external_seoul_part1..2.py`, `10_external_seoul_dl.py`, `10_external_beijing_control_part1..2.py`, `10_external_statistics.py` | Seoul external validation with 5 gradient boosting and ensemble models (1,260 runs) and 3 deep learning models (756 runs, GPU), and matched 90-feature Beijing control (1,260 runs) | Sec. 4.13 | Beijing control part 2 reads the part 1 output, statistics reads the 2 Seoul part CSVs, the Seoul deep learning CSV, and the Beijing control master |
| 11 | `11_pipeline_audit_part1..5.py` | Feature-causality proof and full-series against fold-internal preprocessing, 2,520 fits | Sec. 4.14 | Part 5 merges parts 1–4 |
| 12 | `12_tuning_sensitivity.py`, `_extension.py` | Optuna tuning (20 TPE trials, 3 stations) and 4-configuration sensitivity, 1,440 runs across both notebooks | Sec. 4.14 | Extension reads the results CSV and params JSON of the first notebook, with a hardcoded fallback included |
| 13 | `13_compute_efficiency.py` | Training time, inference latency, memory, model size, 60 fits | Sec. 5.4 | None |
| 14 | `14_shap_importance.py` | Exact tree-SHAP on 12 stations, clean against 30% noise, 72 fits | Sec. 5.2 | None |
| 15 | `15_dl_feature_representation.py` | Four deep architectures on the engineered 100-feature input, 1,008 runs (GPU) | Sec. 5.1 | None |
| 16 | `16_manuscript_figures.py` | Reproduces all manuscript figures (PDF and PNG, 300 dpi, methodology diagram at 600 dpi) | Figs. 1–11 | Outputs of 04 |
| 17 | `17_joint_noise_part1..2.py`, `_merge.py` | Joint feature and label noise, Gaussian at 10% and 30%, 5 gradient boosting and ensemble models, 1,080 fits | Sec. 4.9 | Merge reads the 2 part CSVs and the output of 04 |
| 18 | `18_dl_noise_types_bilstm.py`, `_mlp_tabular.py`, `_dlinear.py`, `_merge.py` | Heteroscedastic and drift noise on BiLSTM, tabular MLP, and DLinear, 1,404 fits (GPU) | Sec. 4.10 | Merge reads the 3 model CSVs and the outputs of 04 and 05 |

## Environment

The notebooks target the Kaggle environment, with paths under
`/kaggle/input` and `/kaggle/working`. To run elsewhere, change the
`DATA_DIR` and `OUTPUT_DIR` constants at the top of each file.

Notebooks 02, 03, and 15, `10_external_seoul_dl.py`, and the three model
notebooks of 18 need a GPU (developed on a single NVIDIA Tesla T4). Notebook
15, `10_external_seoul_dl.py`, and the model notebooks of 18 refuse to start
without one by design. Everything else runs on a standard CPU instance.

`10_external_seoul_part1..2.py` and `17_joint_noise_part1..2.py` check for
xgboost 3.2.0 before any model trains and stop on any other version.

Families are self-contained. Each rebuilds the full preprocessing pipeline
from the raw data, so families can run in any order with four exceptions.
Notebook 04 needs the finished outputs of 01, 02, 03, and 15, notebook 16
needs the outputs of 04, the merge of 17 needs the output of 04, and the
merge of 18 needs the outputs of 04 and 05. Within a family, run the parts first and the
merge last. Every notebook fits inside a single Kaggle session and resumes
from its checkpoint if interrupted.

## Data

The exact Kaggle mirror paths used at runtime appear in the `DATA_DIR`
constant of each notebook. Required packages are numpy, pandas, scipy,
scikit-learn, statsmodels, xgboost, lightgbm, catboost, optuna, torch,
psutil, matplotlib, and seaborn.

| Dataset | Used by | Source |
|:--|:--|:--|
| Beijing Multi-Site Air-Quality Data (12 stations, hourly, 2013–2017) | All except the Seoul notebooks | https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data |
| Seoul air quality (25 district stations, hourly, 2017–2019) | `10_external_seoul_*` | https://data.seoul.go.kr |

## Protocol

The following holds identically across all experiments and is fixed in the
code.

- **Seeds:** Base seed 42. Noise seeds are 42, 123, and 456, and the seed of
  a single fit is `noise_seed + fold + int(noise_level * 100)`. Clean
  configurations run once, since repeated seeds would produce identical
  fits.
- **Validation:** 3-fold blocked time-series cross-validation
  (`TimeSeriesSplit`, expanding window, chronological order).
- **Noise:** Enters training labels only. Test labels are never modified.
  Notebook 17 is the one exception on the feature side. It adds the label
  noise values to the PM2.5 series on the training rows and further draws
  with the same standard deviation on the test rows. The 16 PM2.5-derived
  features are rebuilt from the noisy series, and the test targets stay
  clean.
- **Targets:** Training targets are clipped to the 1st–99th percentile
  computed within each training fold. Evaluation targets stay raw.
- **Feature causality:** Every target-derived feature uses values at t−1
  only. Two leakage guards run before training in every experiment notebook and
  verify that the current target cannot be reconstructed from feature
  combinations (lag1 + diff1, and PM_ratio × PM10).
- **Imputation:** KNN (k = 5, distance-weighted) fitted per station, with
  the target column excluded from the imputer input.
- **Seoul cleaning:** Every negative reading and every reading with an
  instrument status other than 0 is set to missing before imputation. The
  denominators of the two gas ratios have a lower limit of 0.001 ppm.

## Built-in verification

The code checks itself at runtime. Every experiment notebook checks the expected
feature count (100, or 90 in the external validation notebooks) and runs the
two leakage guards before any model trains.
The merge and statistics notebooks check the exact expected row counts and
the expected stations before they write their outputs. All of them except
the merges of 01 and 05 also check for duplicate result keys. A failed check stops the run instead of producing silent wrong
output.

## Outputs

Each notebook writes its per-run results CSV, named after the notebook, plus
summary tables prefixed with the same number, for example
`04_effect_sizes.csv`, `11_all_rmse_nl30.csv`, and
`13_compute_efficiency_summary.csv`. Notebook 16 writes every figure as PDF
and PNG, at 300 dpi for the result figures and 600 dpi for the methodology
diagram. File `figN` is Fig. N+1 of the paper, and `fig_methodology` is
Fig. 1.
