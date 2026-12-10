<div align="center">

# Diabetes Hospital Readmission Classification

**Predicting whether a diabetic patient's hospital encounter is followed by readmission within 30 days, using the Diabetes 130-US Hospitals dataset and a class-weighted Decision Tree.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge)
![LaTeX](https://img.shields.io/badge/LaTeX-008080?style=for-the-badge&logo=latex&logoColor=white)
![Task](https://img.shields.io/badge/Task-Binary%20Classification-6f42c1?style=for-the-badge)

[Report (PDF)](report/DATA211_Diabetes_Report.pdf) · [Notebook](notebook/diabetes_readmission_classification.ipynb) · [Dataset](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008)

</div>

---

## Course Context

Final data-analysis project for **DATA 211: Introduction to Data Science** (Term 261) at King Fahd University of Petroleum and Minerals (KFUPM), taught by Prof. Dr. Usman Qamar. The project applies the four required stages to a real healthcare dataset: data cleaning, exploratory data analysis, feature engineering, and classification.

## Team

| Name | Student ID | GitHub |
| --- | --- | --- |
| Adib Alqurashi | 202565030 | [@adib-alqurashi](https://github.com/adib-alqurashi) |
| Fares Al Hazza | 202441380 | [@mvpfares](https://github.com/mvpfares) |

## Overview

| | |
| --- | --- |
| **Problem** | Predict at discharge whether an encounter is followed by readmission within 30 days. |
| **Data** | Diabetes 130-US Hospitals for Years 1999-2008, UCI Machine Learning Repository, dataset 296 (CC BY 4.0). |
| **Target** | Binary: `readmitted = <30` becomes 1; `>30` and `NO` become 0. |
| **Hypothesis** | Encounters with more inpatient visits in the preceding year have a higher 30-day readmission rate. |
| **Model** | Decision Tree with balanced class weights; `max_depth` chosen by patient-grouped 5-fold cross-validation. |
| **Evaluation** | Accuracy, precision, recall, F1, ROC-AUC, confusion matrix and ROC curve on held-out patients, compared with a majority-class baseline. |

This is a predictive study of one historical dataset. It is not a causal medical study, and the model must not be used for clinical decisions.

```mermaid
flowchart LR
    A["Raw data<br/>101,766 rows x 50 columns"] --> B["Data cleaning"]
    B --> C["Exploratory analysis<br/>and hypothesis test"]
    C --> D["Feature engineering<br/>derived features, encoding, scaling"]
    D --> E["Grouped 80/20 split<br/>by patient"]
    E --> F["Decision Tree<br/>depth by grouped CV"]
    F --> G["Evaluation<br/>metrics, confusion matrix, ROC"]
```

## Dataset

The data come from the [UCI Machine Learning Repository, dataset 296](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008). The CSV is **not** stored in this repository; the notebook downloads it on its first run.

| Item | Value |
| --- | --- |
| Encounters | 101,766 |
| Original columns | 50 |
| Unique patients | 71,518 |
| Rows of patients with more than one encounter | 47,021 |
| Exact duplicate rows | 0 |
| Negative / positive cases | 90,409 / 11,357 (11.16% positive) |

<div align="center">
<img src="figures/target_distribution.png" alt="Target distribution" width="440">
<br><em>The classes are strongly imbalanced.</em>
</div>

## Approach

### 1. Data cleaning

- `?` is read as missing. The literal `None` in the lab-result columns means "test not performed" and is kept as a category.
- `weight` is dropped (96.86% missing). `medical_specialty` (49.08%) and `payer_code` (39.56%) are kept with an explicit `Missing` category.
- Numerical gaps get the training-set median; all imputation is fitted on training data only.
- Admission and discharge ID codes are treated as categorical. The constant columns `examide` and `citoglipton` are dropped.
- Repeated patients are kept as separate visits; outliers are counted with the IQR rule but not removed, because high visit counts are plausible.

### 2. Exploratory data analysis

<div align="center">
<img src="figures/numeric_distributions.png" alt="Numerical features by target class" width="900">
<br><em>Numerical features by target class (densities).</em>
</div>

<br>

<div align="center">
<img src="figures/categorical_target_rates.png" alt="Readmission rate by age, A1C result and diabetes medication" width="900">
<br><em>30-day readmission rate by age group, A1C result and diabetes medication.</em>
</div>

<br>

<div align="center">
<img src="figures/correlation_heatmap.png" alt="Correlation matrix" width="520">
<br><em>Correlation matrix of the numerical features and the target.</em>
</div>

### 3. Hypothesis test

The observed readmission rate rises with the number of previous inpatient visits: 8.44% for 0 visits (n = 67,630), 12.92% for 1, 17.43% for 2, up to 31.40% for 5 (Spearman ρ = 0.138). The hypothesis is supported **as an association**; the groups are not randomised, so this is not a causal effect.

<div align="center">
<img src="figures/hypothesis_inpatient.png" alt="Readmission rate by previous inpatient visits" width="560">
</div>

### 4. Feature engineering

| Derived feature | Definition | Correlation with target |
| --- | --- | :-: |
| `total_prior_visits` | outpatient + emergency + inpatient visits | 0.126 |
| `n_active_meds` | number of diabetes medications not equal to `No` | 0.003 |
| `n_med_changes` | number of medications dosed `Up` or `Down` | 0.035 |

The target, the original `readmitted` column, both identifiers and `weight` are excluded. Numerical features are median-imputed and standardised; categorical features get a `Missing` category and one-hot encoding. Everything is fitted inside a scikit-learn `Pipeline` on the training data.

### 5. Leakage-safe split and model selection

`GroupShuffleSplit` on `patient_nbr` (seed 211) gives 81,516 training and 20,250 test encounters with **0 shared patients**. `max_depth` is chosen by 5-fold `GroupKFold` on the training set only:

| `max_depth` | 3 | 5 | **8** | 10 | 12 |
| --- | :-: | :-: | :-: | :-: | :-: |
| Mean CV F1 | 0.249 | 0.260 | **0.267** | 0.261 | 0.253 |
| Mean CV ROC-AUC | 0.638 | 0.651 | **0.652** | 0.641 | 0.629 |

<div align="center">
<img src="figures/cv_depth.png" alt="Cross-validated scores against depth" width="520">
</div>

## Results

Held-out test patients, evaluated once:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | :-: | :-: | :-: | :-: | :-: |
| Majority-class baseline | 0.888 | 0.000 | 0.000 | 0.000 | 0.500 |
| **Decision Tree (depth 8)** | 0.660 | 0.179 | 0.573 | 0.273 | 0.668 |

| | Predicted 0 | Predicted 1 |
| --- | :-: | :-: |
| **Actual 0** | 12,065 | 5,924 |
| **Actual 1** | 966 | 1,295 |

The baseline is more accurate only because it never predicts a readmission. The tree finds 57% of early readmissions, at the cost of many false alarms.

<div align="center">
<img src="figures/model_evaluation.png" alt="Confusion matrix and ROC curve" width="860">
<br><em>Confusion matrix and ROC curve on the test set.</em>
</div>

<br>

<div align="center">
<img src="figures/feature_importance.png" alt="Feature importance" width="560">
<br><em>Feature importance, with one-hot columns summed back to their original feature.</em>
</div>

`number_inpatient` and `discharge_disposition_id` carry about three quarters of the importance, which agrees with the hypothesis test.

## Limitations

- Historical US hospital data (1999-2008); results may not transfer to current care.
- Imbalanced target and incomplete fields.
- One model on one patient-level split, with no temporal or external validation.
- Associations only; nothing here shows that a factor causes readmission.

## Repository Structure

```text
diabetes-readmission-classification/
├── notebook/
│   └── diabetes_readmission_classification.ipynb   Full analysis, run top to bottom
├── figures/                                        Figures written by the notebook
├── results.json                                    Every number used in the report
├── report/
│   ├── DATA211_Diabetes_Report.pdf                 Compiled report
│   ├── DATA211_Diabetes_Report.tex                 LaTeX source
│   ├── numbers.tex                                 Generated from results.json
│   ├── make_numbers.py                             results.json -> numbers.tex
│   └── figures/                                    Grayscale figures used in the PDF
├── requirements.txt
└── README.md
```

## Reproducing the Results

1. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Run the notebook from top to bottom (seed 211). It downloads `diabetic_data.csv` into `notebook/data/`, writes the figures to `figures/` and the numbers to `results.json`:

   ```bash
   jupyter nbconvert --to notebook --execute --inplace notebook/diabetes_readmission_classification.ipynb
   ```

   If the download fails (for example no internet, or an SSL certificate error with Python from python.org on macOS), download the dataset from the [UCI page](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008), unzip it and put `diabetic_data.csv` in `notebook/data/`. The notebook then reads the local file. It runs on Windows, macOS, Linux and Google Colab.

3. Rebuild the report (needs a LaTeX distribution with `latexmk`, or [Tectonic](https://tectonic-typesetting.github.io)):

   ```bash
   python report/make_numbers.py results.json report/numbers.tex
   cd report && latexmk -pdf DATA211_Diabetes_Report.tex
   ```

## References

1. Clore, J., Cios, K., DeShazo, J., & Strack, B. (2014). *Diabetes 130-US Hospitals for Years 1999-2008*. UCI Machine Learning Repository. https://doi.org/10.24432/C5230J
2. Strack, B. et al. (2014). Impact of HbA1c measurement on hospital readmission rates: analysis of 70,000 clinical database patient records. *BioMed Research International*, 781670.
3. Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.

