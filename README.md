<div align="center">

# Diabetes Hospital Readmission Classification

**Predicting whether a diabetes hospital encounter is followed by readmission within 30 days, using the Diabetes 130-US Hospitals dataset and a Decision Tree classifier.**

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=for-the-badge&logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-11557c?style=for-the-badge)
![Task](https://img.shields.io/badge/Task-Binary%20Classification-6f42c1?style=for-the-badge)

</div>

---

## Course Context

This repository holds my final data-analysis project for **DATA 211: Introduction to Data Science** (Term 261) at King Fahd University of Petroleum and Minerals (KFUPM). I apply four required stages to a real healthcare dataset: data cleaning, exploratory data analysis, feature engineering, and classification modelling.

## Team

| Role | Name |
| --- | --- |
| Member 1 | Adib Alqurashi |
| Member 2 | ____________________ |

## Overview

| | |
| --- | --- |
| **Problem** | Predict whether an encounter is followed by readmission within 30 days. |
| **Data** | Diabetes 130-US Hospitals for Years 1999-2008, UCI Machine Learning Repository, dataset 296. |
| **Target** | Binary: the original value `<30` becomes 1, and `>30` or `NO` becomes 0. |
| **Model** | Decision Tree classifier. |
| **Evaluation** | Accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and ROC curve. |

This is a prediction task on one dataset. It is not a causal medical study, and the result should not be used as a medical decision rule.

```mermaid
flowchart LR
    A["Raw data<br/>101,766 rows x 50 columns"] --> B["Data cleaning"]
    B --> C["Exploratory<br/>data analysis"]
    C --> D["Feature engineering<br/>encode and scale"]
    D --> E["Grouped 80/20 split<br/>by patient"]
    E --> F["Decision Tree"]
    F --> G["Evaluation<br/>metrics, confusion matrix, ROC"]
```

## Dataset

The data come from the [UCI Machine Learning Repository, dataset 296](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008). The downloaded archive contains `diabetic_data.csv` and `IDS_mapping.csv`. The data file is **not** included in this repository; see [Reproducing the Results](#reproducing-the-results).

| Item | Value |
| --- | --- |
| Encounters | 101,766 |
| Original columns | 50 |
| Unique patients | 71,518 |
| Rows belonging to patients with more than one encounter | 47,021 |
| Exact duplicate rows | 0 |
| Negative cases (target 0) | 90,409 |
| Positive cases (target 1) | 11,357 |

<div align="center">
<img src="assets/target-distribution.png" alt="Target distribution" width="460">
<br><em>The target classes are imbalanced.</em>
</div>

## Approach

### 1. Data cleaning

- The symbol `?` is converted to a missing value.
- Identifier columns `encounter_id` and `patient_nbr` are used only to check duplicates and repeated patients, and are excluded from modelling.
- The `weight` column is removed because 96.86% of its values are missing.
- Missing categorical values are imputed with the most frequent category, and missing numerical values with the median, inside the modelling pipeline.
- No row is removed because of a missing feature.

### 2. Exploratory data analysis

My notebook produces the target distribution, numerical distributions by target class, target rates for selected categorical variables (`age`, `A1Cresult`, `diabetesMed`), a correlation matrix, and IQR outlier counts. Outliers are inspected but not deleted, because they may represent genuine hospital encounters.

<div align="center">
<img src="assets/numeric-distributions.png" alt="Numerical distributions by target class" width="900">
<br><em>Numerical features by target class (0 and 1).</em>
</div>

<br>

<div align="center">
<img src="assets/categorical-target-rates.png" alt="Mean target by age, A1Cresult and diabetesMed" width="900">
<br><em>Mean target value for age group, A1C result, and diabetes medication.</em>
</div>

<br>

<div align="center">
<img src="assets/correlation-matrix.png" alt="Correlation matrix of numerical features and the target" width="520">
<br><em>Correlation matrix of the numerical features and the target.</em>
</div>

### 3. Feature engineering

- The target, the original `readmitted` column, the identifiers, and `weight` are excluded from the features.
- Categorical variables are one-hot encoded.
- Numerical variables are median-imputed and standardized.
- All preprocessing is fitted on the training data only, through a scikit-learn pipeline.

### 4. Leakage-safe split and model

A grouped 80/20 split by `patient_nbr` is used with random seed 211, so no patient appears in both sets.

| Set | Rows |
| --- | --- |
| Training | 81,516 |
| Test | 20,250 |
| Shared patients | 0 |

The classifier is a `DecisionTreeClassifier` with `max_depth=8`, `class_weight='balanced'`, and `random_state=211`. I chose a tree because its decision rules are easy to explain. I use class weights because the target is imbalanced, and I do not rely on accuracy alone for the same reason. I do not use cross-validation; I evaluate on the held-out test set.

## Results

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
| --- | :-: | :-: | :-: | :-: | :-: |
| Decision Tree | 0.603 | 0.165 | 0.628 | 0.261 | 0.663 |

Confusion matrix on the test set:

| | Predicted 0 | Predicted 1 |
| --- | :-: | :-: |
| **Actual 0** | 10,787 | 7,202 |
| **Actual 1** | 840 | 1,421 |

<div align="center">
<img src="assets/model-evaluation.png" alt="Confusion matrix and ROC curve" width="860">
<br><em>Confusion matrix and ROC curve of the Decision Tree on the test set.</em>
</div>

## Limitations

- The data are historical (1999-2008) and come from a specific hospital system and period.
- Some columns contain missing values.
- The target classes are imbalanced.
- The dataset contains repeated encounters for some patients.
- The result is a prediction result for this dataset. It does not prove that any factor causes readmission.

## Repository Structure

```text
diabetes-readmission-classification/
├── notebook/
│   └── diabetes_readmission_classification.ipynb
├── report/
│   └── DATA211_Diabetes_Report.pdf
├── assets/                 Figures used in this README
├── requirements.txt
└── README.md
```

## Reproducing the Results

1. Download the dataset from the [UCI page](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) and place `diabetic_data.csv` in the `notebook/` folder.
2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Open the notebook and run all cells from top to bottom:

   ```bash
   jupyter notebook notebook/diabetes_readmission_classification.ipynb
   ```

The notebook uses the fixed seed 211. It writes its figures to a `figures/` folder and the exact values used by the report to `results.json`.

## References

UCI Machine Learning Repository. *Diabetes 130-US Hospitals for Years 1999-2008*, dataset 296. https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008

## Author

**Adib Alqurashi**

[![GitHub](https://img.shields.io/badge/GitHub-adib--alqurashi-181717?style=flat-square&logo=github)](https://github.com/adib-alqurashi)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Adib%20Alqurashi-0A66C2?style=flat-square&logo=linkedin)](https://www.linkedin.com/in/adib-alqurashi-347527444/)
