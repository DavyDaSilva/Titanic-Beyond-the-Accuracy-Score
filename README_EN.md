![Titanic ocean liner illustrated against a dark Atlantic sky](generated_image_1798155017_0.png)

### TITANIC — Beyond the Accuracy Score

**An end-to-end Python case study in exploratory analysis, classification, and honest model evaluation.**

> A model classified 80.4% of held-out passengers correctly—but identified only 1 of 24 male survivors. The most useful finding was not the headline score. It was what that score concealed.

**Python · pandas · NumPy · scikit-learn · Matplotlib**

### Project at a glance

| Dataset | Prediction task | Selected model | Held-out evaluation |
|---|---|---|---|
| 891 passenger records | Survived / did not survive | Random forest | 179 passengers |

This is a reproducible educational project using a real, publicly accessible Titanic passenger dataset. It investigates observed survival patterns, compares three models, and examines where the selected model fails.

**This is binary classification, not time-to-event survival analysis.** No real-world emergency decision system is claimed.

#### Navigate this case study

- [Questions](#questions)
- [Data and provenance](#data-and-provenance)
- [Visual findings](#visual-findings)
- [Methodology](#methodology)
- [Results](#results)
- [Model interpretation](#model-interpretation)
- [Run the project](#run-the-project)
- [Files and outputs](#files-and-outputs)
- [Limitations](#limitations)
- [References and acknowledgments](#references-and-acknowledgments)

### Questions

1. How does observed survival vary by recorded sex, passenger class, age, and recorded family size?
2. Can passenger characteristics distinguish survivors from non-survivors better than a majority-class baseline?
3. Does overall predictive performance conceal important differences between passenger groups?

The portfolio emphasis is on clear reasoning, reproducibility, data-leakage prevention, and communication—not leaderboard optimization.

### Data and provenance

**Input:** `titanic.csv`, a local CSV snapshot containing **891 rows and 15 columns**.

- [Public CSV source: Seaborn Titanic](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv)
- [Original competition context and variable documentation: Kaggle](https://www.kaggle.com/competitions/titanic/data)

The supplied input was retrieved from the public Seaborn CSV during this project. It is a flat dataset, not a live SQL database. The script prefers the supplied local copy; it downloads from the documented source only when that copy is absent.

This dataset is a passenger subset, not a census of everyone aboard. Its transformed schema is different from the original Kaggle files. This project does not mix Seaborn, Kaggle test records, or other Titanic datasets.

#### Core data dictionary

| Column | Meaning | Treatment |
|---|---|---|
| `survived` | Outcome: 0 = did not survive; 1 = survived | Target only |
| `pclass` | Ticket class: 1, 2, or 3 | Categorical input |
| `sex` | Recorded sex | Categorical input |
| `age` | Age in years | Numerical input; median imputation |
| `sibsp` | Recorded siblings/spouses aboard | Numerical input |
| `parch` | Recorded parents/children aboard | Numerical input |
| `fare` | Recorded fare | Transformed with `log1p` |
| `embarked` | Embarkation code: C, Q, or S | Categorical input; mode imputation |

Additional source columns are retained in the input snapshot but are not automatically admitted to the feature set.

#### Data-quality decisions

| Observation | Decision |
|---|---|
| 177 missing ages: 19.9% | Keep records, impute inside training folds, add missing-age indicator |
| 688 missing decks: 77.2% | Exclude deck from this baseline |
| 2 missing embarkation values: 0.2% | Mode imputation inside training folds |
| 107 duplicate-looking rows | Retain: this schema lacks passenger identifiers, so identical attributes do not prove duplicate people |
| `alive` is a textual encoding of the outcome | Exclude through an explicit feature allowlist |

Validation checks confirm a complete binary target, valid passenger classes, nonnegative recorded ages/fares/family counts, complete family counts, and expected recorded-sex values. These checks do not establish the historical accuracy of every record.

### Visual findings

![Four charts showing observed survival by sex, class, recorded family size, and age, with passenger counts](01_survival_patterns.png)

**Three descriptive takeaways**

1. **Recorded sex:** 233/314 female passengers survived, compared with 109/577 male passengers—74.2% versus 18.9%.
2. **Passenger class:** Observed survival was 63.0% in first class, 47.3% in second class, and 24.2% in third class.
3. **Recorded family size:** Passengers with recorded family sizes of 2–4 had a 57.9% survival rate, compared with 30.4% for passengers alone and 16.1% for groups of 5+.

Family size means `sibsp + parch + 1`. It is not a complete reconstruction of travel parties.

The age chart excludes 177 unknown ages. Age bands are analyst-defined; the 60+ group contains only 26 records.

**Interpretation boundary:** These are observed associations. They do not isolate causal effects of sex, class, age, or family size.

### Methodology

#### Features

The nine model inputs are `pclass`, `sex`, `age`, `sibsp`, `parch`, `embarked`, `family_size`, `age_missing`, and `log_fare`.

- Family size combines recorded relatives plus the passenger.
- The missing-age indicator records whether age was originally absent.
- `log_fare = log1p(fare)` compresses the long right tail while retaining zero fares.
- All engineered features use each record's own attributes; they do not learn statistics from held-out passengers.

The model never receives `survived` or `alive` as an input. Redundant columns such as `class` and `embark_town` are also excluded. The selected features describe pre-disaster passenger attributes conceptually; the reconstructed dataset does not prove when every recorded value became available.

#### Preprocessing

A scikit-learn `ColumnTransformer` is placed inside each model's `Pipeline`:

- Numerical features: median imputation, then standard scaling.
- Categorical features: most-frequent imputation, then one-hot encoding with unknown-category handling.

Preprocessing is fitted separately inside each cross-validation training fold. Scaling is retained in a shared pipeline for consistency; the random forest does not require it.

#### Validation design

1. Split the labeled data into 712 training and 179 held-out records, stratified by outcome, with seed `42`.
2. Compare a majority baseline, logistic regression, and random forest using five-fold stratified cross-validation on training data only.
3. Select the model with the highest mean cross-validation ROC-AUC.
4. Fit that model on all 712 training records.
5. Evaluate once using a fixed classification threshold of `0.5`.
6. Diagnose held-out errors and feature reliance without using those findings to retune this model.
7. Generate full-sample descriptive charts after the model is locked.

The random forest uses 300 trees, maximum depth 6, and minimum leaf size 3. Logistic regression uses a maximum of 2,000 iterations. These are fixed example settings, not the outcome of an exhaustive tuning search.

### Results

![Training-only cross-validation comparison of three models, showing mean ROC-AUC and accuracy with fold standard deviations](02_model_comparison.png)

#### Training-only cross-validation

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 61.7% | 0.0% | 0.0% | 0.000 | 0.500 |
| Logistic regression | 78.8% | 74.6% | 68.5% | 0.713 | 0.857 |
| **Random forest** | **82.0%** | **82.7%** | 67.4% | **0.741** | **0.871** |

The random forest was selected by mean ROC-AUC. Logistic regression had slightly higher recall. Baseline precision is reported as zero by convention because it predicts no survivors.

Cross-validation fold standard deviations are descriptive variability measures, not confidence intervals or proof of a statistically significant ranking.

#### Selected model: held-out performance

| Metric | Value |
|---|---:|
| Accuracy | 80.4% |
| Precision | 85.4% |
| Survivor recall | 59.4% |
| F1 | 0.701 |
| ROC-AUC | 0.844 |
| Brier score | 0.140 |

**144 of 179 predictions were correct.** However, 28 actual survivors were classified as non-survivors. Brier score measures probability prediction error; it does not alone establish calibration.

![Held-out confusion matrix, ROC curve, and survivor recall by recorded sex](03_model_diagnostics.png)

#### The limitation the headline score misses

| Group | Held-out passengers | Actual survivors | Survivors identified | Recall |
|---|---:|---:|---:|---:|
| Female | 61 | 45 | 40 | 88.9% |
| Male | 118 | 24 | 1 | 4.2% |

The model predicts the majority outcome for most male passengers and therefore misses almost all male survivors at the fixed threshold. Relatively high subgroup accuracy does not contradict very low survivor recall: many passengers in that group did not survive.

This is an error-analysis finding, not a causal explanation or a complete fairness assessment. Subgroup samples are small. Do not tune thresholds on these same held-out outcomes and continue treating the resulting score as untouched test performance.

### Model interpretation

![Permutation importance showing the mean held-out ROC-AUC decrease after feature shuffling](04_feature_importance.png)

Permutation importance evaluates how much ROC-AUC falls when one input feature is shuffled. The fitted model relies most strongly on recorded sex, followed by passenger class.

The figure uses 20 shuffles per feature. Error bars show repeat standard deviations, not confidence intervals. Correlated variables—including `family_size`, `sibsp`, and `parch`—can share importance. Negative values near zero do not imply protective causal effects.

### Run the project

#### 1. Prepare the source and files

Save the complete Python source supplied with this project as `titanic_project.py`. Keep it beside `titanic.csv` in your project folder. The source is the expandable Python cell beginning **TITANIC: BEYOND THE ACCURACY SCORE**, not the earlier exploratory cells.

The source was executed in this project. A downloadable `.py` attachment is not included: copy that supplied source into your editor. The README, input CSV, derived CSV tables, and images are provided as files.

#### 2. Install the analysis dependencies

Run in a virtual environment using a Python version compatible with these pinned packages:

```bash
python -m pip install numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2 matplotlib==3.9.2
```

These versions document the executed environment, not a guarantee across every operating system. No GPU or Kaggle authentication is required for the documented public CSV source.

#### 3. Run the analysis

Open a terminal in the project folder:

```bash
python titanic_project.py
```

The script validates data, compares models, evaluates the selected model, prints results, and saves the four charts and ten derived CSV tables below. Existing output files with the same names are overwritten. It does not regenerate the artistic cover, save a deployment model, or make a Kaggle submission.

If the local input is absent, internet access is needed. The remotely hosted source can change; retain the supplied local CSV to reproduce this snapshot.

#### 4. Publish the case study

Place this `README.md`, the copied Python source, the dataset (subject to its applicable terms), and the five image files together at the repository root. The image references are relative, so keep their exact filenames. The analytical CSV tables may also be committed so readers can inspect the results without rerunning the code.

### Files and outputs

#### Project files

| File | Purpose |
|---|---|
| `README.md` | This case study |
| `titanic_project.py` | Python source to save from the supplied code cell |
| `titanic.csv` | Public dataset snapshot: 891 rows, 15 columns |
| `generated_image_1798155017_0.png` | AI-generated cover illustration |

#### Reproducible analytical images

| File | Contents |
|---|---|
| `01_survival_patterns.png` | Four descriptive comparisons with sample sizes |
| `02_model_comparison.png` | Training-only cross-validation results |
| `03_model_diagnostics.png` | Held-out confusion matrix, ROC curve, subgroup recall |
| `04_feature_importance.png` | Held-out permutation importance |

#### Ten derived CSV tables

| File | Contents |
|---|---|
| `data_quality.csv` | Missing counts and fractions |
| `cv_results.csv` | Cross-validation means and fold standard deviations |
| `test_metrics.csv` | Selected model's held-out metrics |
| `test_predictions.csv` | Held-out predictions, probabilities, outcome, and subgroup fields |
| `subgroup_metrics.csv` | Group sizes, survivor counts, accuracy, and recall |
| `permutation_importance.csv` | Mean ROC-AUC decreases and shuffle standard deviations |
| `survival_by_sex.csv` | Counts, survivors, and observed survival rates |
| `survival_by_pclass.csv` | Counts, survivors, and observed survival rates |
| `survival_by_family_group.csv` | Counts, survivors, and observed survival rates |
| `survival_by_age_group.csv` | Counts, survivors, and observed survival rates for known ages |

`source_row_index` in the prediction output refers to a zero-based row position in this CSV snapshot. It is not a historical passenger identifier. Survival summary CSVs use `count`, `sum`, and `mean` for group size, number of survivors, and survival rate, respectively.

### Limitations

- The sample does not include everyone aboard.
- Missing ages and deck records may reflect non-random recording processes.
- Family size is an incomplete proxy for travel relationships.
- Passengers may have dependent outcomes. This schema lacks names and tickets for constructing reliable travel groups; no group-aware validation is claimed.
- One random holdout split cannot capture all evaluation uncertainty.
- There is no calibrated-probability guarantee, formal causal analysis, or exhaustive hyperparameter search.
- The chosen model has substantial subgroup recall differences.
- Test-set interpretation must not be used for iterative tuning while claiming an untouched final test.
- This is historical educational analysis, not a system for real-world survival decisions.

### Rebuild it from zero

1. Load the data and explain the target and eight core source fields.
2. Reproduce the missing-value audit; explain why duplicate-looking records stay.
3. Create the stratified split before model selection.
4. Explore training data and state a question for each plot.
5. Recreate the nine engineered/selected inputs.
6. Build preprocessing inside pipelines.
7. Run the majority baseline before more complex models.
8. Compare models with training-only cross-validation.
9. Evaluate the selected model and explain every confusion-matrix cell.
10. Inspect subgroup recall and write limitations before writing the headline.

### References and acknowledgments

- [Seaborn Titanic CSV](https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv): the actual data source used here.
- [Kaggle Titanic documentation](https://www.kaggle.com/competitions/titanic/data): original competition context and variable definitions.
- [agconti/kaggle-titanic](https://github.com/agconti/kaggle-titanic/): reference for presenting a readable end-to-end Titanic tutorial with data exploration, modeling, and evaluation.
- [jebish/titanic-ml](https://github.com/jebish/titanic-ml): reference for separating loading, preprocessing, training, and evaluation responsibilities.

The reference repositories were reviewed for organization and workflow ideas; their code was not copied into this implementation, and their performance claims are not used as this project's results. These references are examples, not a universal ranking of the best Titanic projects.

**Visual integrity:** The cover is an AI-generated artistic illustration, not an archival photograph. All four analytical images were generated with Python from the supplied dataset and this project's model outputs. No simulated chart values are presented as real observations.

**Learning transparency:** This worked example was prepared with AI assistance as a reference implementation for independent rebuilding. Do not present it as independent research you conducted without understanding and reproducing the work.

**Terms:** Source data and third-party materials retain their applicable terms. This README does not grant a new license over them.
