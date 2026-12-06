# MLOps Final Project
This repo contains the final project of machine learning operations.

## Model Comparison and Promotion

### Models

- Champion: Logistic Regression
- Challenger: Random Forest Classifier
  - Number of estimators: 100
  - Maximum depth: 10
- Random state: 42
- Prediction window: 14 days

Both models use the same preprocessing pipeline and
historical training dataset.

### Promotion Rule

The challenger is selected for promotion only when its
ROC-AUC exceeds the champion's ROC-AUC by at least 0.01.

A paired Brier difference with a 95% confidence interval
is reported as additional statistical evidence.

The paired Brier comparison does not independently
determine the promotion decision.

### Statistical Comparison

Both models are evaluated on identical validation records.

The paired Brier difference is calculated as the
challenger's squared probability error minus the
champion's squared probability error.

A vehicle-clustered standard error is used to account
for repeated observations from the same vehicle.

- Negative difference: Challenger performs better.
- Positive difference: Champion performs better.
- Confidence interval containing zero: Inconclusive.

### Validation Results

| Metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.852178 | 0.855528 |
| ROC-AUC | 0.564447 | 0.696719 |
| Precision | 0.000000 | 0.636364 |
| Recall | 0.000000 | 0.039886 |
| F1 Score | 0.000000 | 0.075067 |
| Average Precision | 0.193966 | 0.303956 |
| Brier Score | 0.127481 | 0.116988 |

### Promotion Results

- Required ROC-AUC improvement: 0.01
- Actual ROC-AUC improvement: 0.132272
- Paired Brier difference: -0.010493
- 95% confidence interval: [-0.018699, -0.002286]
- Promotion decision: PROMOTE
- Selected model: Random Forest

The challenger satisfies the predefined promotion rule.
The paired Brier confidence interval is entirely below
zero, providing additional statistical evidence of
improved probability predictions.

### Final Held-Out Test Results

The selected Random Forest model was evaluated on the
held-out test dataset after model selection.

| Metric | Value |
|---|---:|
| Sample Count | 2206 |
| Accuracy | 0.926564 |
| ROC-AUC | 0.781097 |
| Precision | 0.535714 |
| Recall | 0.091463 |
| F1 Score | 0.156250 |
| Average Precision | 0.269397 |
| Brier Score | 0.066970 |
| True Negatives | 2029 |
| False Positives | 13 |
| False Negatives | 149 |
| True Positives | 15 |

### Limitations

- The dataset contains imbalanced target classes.
- High accuracy does not necessarily indicate good
  detection of unplanned repairs.
- Recall remains low at the classification threshold
  of 0.5.
- The vehicle-clustered confidence interval assumes
  approximately independent vehicle clusters.
- The final test dataset is not used for model
  selection or hyperparameter tuning.

### MLflow Tracking

Experiment name: MLOps_final_project

Tracked information includes:

- Dataset version hash
- Classifier hyperparameters
- Training and validation sample counts
- Evaluation metrics
- Trained model artifacts
- Confusion matrix artifacts
- Champion and challenger run IDs
- Paired Brier comparison results
- Promotion decision
- Final held-out evaluation results

### Execution

Train and track the challenger:

    python -m src.experiment_tracking

Compare the champion and challenger:

    python -m src.model_comparison

Evaluate the selected model on the held-out test set:

    python -m src.final_evaluation

Run automated tests:

    python -m pytest tests/ -q

**Author:** Ajaykumar Rejith <br>
**Course Name:** Machine Learning Operations (MLops)<br>
**Course ID:** ITS - 581<br>
**Course Instructor:** Dr. Tae-Hoon Kim
