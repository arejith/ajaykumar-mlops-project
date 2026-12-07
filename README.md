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

## Model Registration and Serving

### Model Registry

MLflow Model Registry is used to manage model versions
and the champion alias.

Registered model: fleet_predictive_maintainance

- Baseline: Logistic Regression, version 2
- Champion: Random Forest, version 3

Duplicate registration is prevented using the training
run ID. Existing registered versions are reused.

Rollback and roll-forward were demonstrated by changing
the champion alias and exporting the selected model.

### Model Serving

FastAPI serves the exported champion model using the
same fitted preprocessing pipeline used during training.

Endpoints:

- GET /health: Service status and loaded model version.
- POST /predict: Predict unplanned repair probability
  within the next 14 days.

The prediction endpoint requires an X-API-Key header.
API keys are stored in environment variables using a
local .env file, which is excluded from Git.

Pydantic validates required fields, numerical types,
categorical values and nullable sensor measurements.
Unexpected fields, including driver identifiers and
names, are rejected.

### Execution

Register and export the initial champion:

    python -m src.model_registry

Configure API_KEY in a local .env file.

Start the API:

    python -m uvicorn serve.app:app --host 127.0.0.1 --port 8000

API documentation:

    http://127.0.0.1:8000/docs

Verify serving using actual fleet validation data:

    python -m scripts.verify_serving

### Batch vs API Timing Comparison

The benchmark follows the Week 9 lab approach using
time.perf_counter() and FastAPI TestClient.

The same 100 validation records were used for all
three inference methods.

| Method | Average time per record |
|---|---:|
| Batch inference | 0.1083 ms |
| Individual inference | 10.0152 ms |
| API inference | 12.6565 ms |

- Batch total time: 10.8258 ms
- Number of records: 100
- API-to-batch timing ratio: 116.91x

Batch inference is faster because preprocessing and
prediction overhead are shared across multiple records.

API inference introduces additional validation,
authentication and request-processing overhead.

The benchmark measures local in-process API latency,
not network latency or concurrent traffic capacity.

Run the benchmark:

    python -m scripts.benchmark_serving

### Verification and Testing

Offline prediction probability: 0.0389517186958367

API prediction probability: 0.0389517186958367

Absolute difference: 0.0

Authentication, input validation and prediction
equivalence checks passed using actual validation data.

Automated tests:

- Model registry: 10 passed
- Model serving: 26 passed

    python -m pytest tests/test_model_registry.py -v
    python -m pytest tests/test_serving.py -v

**Author:** Ajaykumar Rejith <br>
**Course Name:** Machine Learning Operations (MLops)<br>
**Course ID:** ITS - 581<br>
**Course Instructor:** Dr. Tae-Hoon Kim
