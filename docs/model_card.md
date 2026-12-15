# Model Card — Fleet Predictive Maintenance

## 1. Model Information

| Attribute | Description |
|---|---|
| Model name | Fleet Predictive Maintenance |
| Task | Binary classification |
| Prediction target | Unplanned repair within the next 14 days |
| Baseline | Logistic Regression |
| Challenger | Random Forest |
| Framework | Scikit-learn |
| Classification threshold | 0.5 |
| Experiment tracking | MLflow |
| Dataset versioning | DVC |

In the historical deployment experiment, Logistic Regression remained the registered champion because the Random Forest candidate did not achieve the minimum required ROC-AUC improvement of 0.02.

| Validation metric | Logistic Regression | Random Forest |
|---|---:|---:|
| ROC-AUC | 0.681009 | 0.695064 |
| Brier score | 0.121522 | 0.116879 |
| Precision | 0.473684 | 0.789474 |
| Recall | 0.025788 | 0.042980 |
| F1-score | 0.048913 | 0.081522 |

The historical Logistic Regression champion achieved a held-out test ROC-AUC of 0.803256 and recall of 0.030675.

## 2. Intended Use

The model is intended to assist fleet maintenance teams in identifying vehicles that may require preventive maintenance or further inspection.

Predictions should support maintenance scheduling and resource allocation. The model must not be used as the sole basis for safety-critical decisions, driver performance evaluation, employment decisions or determining whether a vehicle is safe to operate.

## 3. Training Data

The project uses a synthetic fleet dataset representing approximately 200 delivery vehicles.

- Historical period: January–June 2025.
- Production batches: July–December 2025.
- Data sources: vehicle information, daily telemetry and repair records.
- Historical training samples: 15,029.
- Validation samples: 2,374.
- Held-out test samples: 2,200.

Known data-quality issues include duplicate records, missing values, inconsistent formats and out-of-range numerical measurements.

The preprocessing pipeline performs validation, cleaning, imputation, numerical scaling and categorical encoding. Temporal splitting and prediction-window separation are used to reduce information leakage.

## 4. Model Limitations

The dataset is synthetic; therefore, predictive performance cannot be assumed to generalize to real-world fleets.

Although the model demonstrates useful ranking performance through ROC-AUC, its recall at the configured classification threshold is low. Consequently, many vehicles that subsequently require repairs may not be identified as positive predictions.

The model does not diagnose specific mechanical faults, establish causality or guarantee that a vehicle will remain operational.

## 5. Privacy and PII Handling

Driver names are treated as personally identifiable information, even though the dataset is synthetic.

The prediction feature schema excludes driver names and other unnecessary personal identifiers. API credentials are managed using environment variables rather than hardcoded into the repository.

Raw data, generated artifacts and experiment metadata must be handled carefully to prevent unintended exposure of personal or sensitive information.

## 6. Bias and Fairness

Predictive performance may vary across vehicle types, manufacturers, vehicle ages, depots and operating conditions.

Underrepresented vehicle categories may receive less reliable predictions. Differences in maintenance practices or operating environments may also influence predicted risk.

Aggregate evaluation metrics do not establish fairness across these groups. Comprehensive subgroup fairness evaluation has not been established and remains a limitation.

## 7. Threat Model

| Threat | Implemented mitigation | Remaining limitation |
|---|---|---|
| Invalid API inputs | Schema, type and numerical validation | Valid-looking malicious inputs remain possible |
| Corrupted datasets | DVC versioning and integrity checks | Checksums do not establish data trustworthiness |
| Data poisoning | Batch validation and candidate evaluation | Subtle poisoning may evade detection |
| Unauthorized API access | API-key authentication | No individual user-level authorization |
| API-key leakage | Environment variables and Git exclusions | Key rotation remains necessary |
| Model artifact tampering | SHA-256 verification before serving | Metadata must also originate from a trusted source |
| Model theft or extraction | Authenticated prediction endpoints | Repeated authorized queries may enable extraction |
| Unqualified model promotion | Predefined champion–challenger policy | Evaluation may not capture future operating conditions |
| Deployment failure | Regression testing and immutable image releases | Deployment and registry state can temporarily differ |
| Dependency vulnerabilities | Version-pinned dependencies | Ongoing vulnerability assessment is required |

## 8. Monitoring and Retraining

The system monitors incoming production batches for data-quality issues and distribution changes.

Monitoring rules determine whether to continue using the current champion, wait for more information, correct invalid data or retrain a candidate model.

Candidate models are compared against the champion using the predefined promotion criteria documented in `docs/promotion_rules.md`. Drift detection alone does not guarantee model promotion.

MLflow records model performance, dataset identifiers and promotion decisions to support traceability and reproducibility.