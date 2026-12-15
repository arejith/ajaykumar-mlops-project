### July 2025 — Schema Validation and Corrective Patch

The initial July production batch failed schema validation because the telemetry dataset contained an unexpected column, `firmware_version`.

The batch was rejected, and the operational decision was `FIX_DATA`. A corrective patch (`patches/patch_2025_07.py`) was implemented to remove the unsupported column from the incoming telemetry file without modifying the original instructor-provided dataset.

The corrected batch was automatically identified through its changed SHA-256 batch hash and processed again.

| Parameter | Result |
|---|---|
| Production window | July 2025 |
| Initial validation | FAILED |
| Initial decision | FIX_DATA |
| Corrective action | Remove `firmware_version` |
| Final validation | PASSED |
| Maximum PSI | 6.128353 |
| Alert decision | `ok` |
| Operational decision | WAIT |
| Retrained | No |
| Promoted | No |
| Champion version | 1 |
| Prefect execution | Completed |

Although the maximum PSI indicated significant distribution drift, retraining was not triggered because the configured consecutive-window requirement had not yet been satisfied.

Missing values in optional telemetry columns were reported as warnings and handled according to the existing data validation and preprocessing policies.

- Patch: [patch_2025_07.py](patches/patch_2025_07.py)

### August 2025 — Drift Detection and Conditional Retraining

The August 2025 production batch was successfully processed by the Prefect production workflow. The previously accepted July batch was automatically skipped because its batch hash remained unchanged.

The maximum PSI for August was 5.771150. Since significant drift was observed across consecutive monitoring windows, the configured action threshold was satisfied, triggering automatic candidate retraining.

#### Production Monitoring Results

| Parameter | Result |
|---|---|
| Production window | August 2025 |
| Data validation | PASSED |
| Maximum PSI | 5.771150 |
| Alert decision | ACT: retrain candidate |
| Operational decision | RETRAIN |
| Training samples | 27,953 |
| Evaluation samples | 2,233 |
| Candidate retrained | Yes |
| Candidate promoted | No |
| Champion version | 1 |
| Deployment | NOT_REQUIRED |
| Prediction generation | Withheld |
| Prefect execution | Completed |

#### Champion–Challenger Comparison

| Metric | Champion | Challenger |
|---|---:|---:|
| ROC-AUC | 0.796559 | 0.797991 |
| Brier score | 0.086632 | 0.080682 |

| Promotion metric | Result |
|---|---:|
| Required ROC-AUC gain | 0.020000 |
| Observed ROC-AUC gain | 0.001432 |
| Paired Brier difference | -0.005950 |
| 95% CI — lower bound | -0.011555 |
| 95% CI — upper bound | -0.000345 |
| Promotion decision | **KEEP CHAMPION** |

Although the challenger achieved a lower Brier score, with the paired confidence interval entirely below zero, its ROC-AUC improvement of approximately 0.001432 was insufficient to satisfy the predefined minimum promotion threshold of 0.02.

Consequently, Logistic Regression Version 1 was retained as the champion, and deployment was not required.

Production predictions were withheld because the monitoring workflow detected persistent significant drift.

This demonstrates that the system distinguishes between retraining and promotion decisions. Significant drift triggers candidate retraining, but replacing the existing champion requires the candidate to satisfy the predefined promotion policy.

Patch: **Not Required**


### September 2025 — Data Correction, Retraining and Model Promotion

The initial September production batch failed validation because 636 telemetry records contained dates outside the expected September 2025 period.

A corrective patch (`patches/patch_2025_09.py`) was implemented to exclude out-of-period records from the incoming telemetry dataset while preserving the original instructor-provided files.

The corrected batch was identified through its changed batch hash and successfully reprocessed. Previously accepted July and August batches were automatically skipped.

#### Production Monitoring Results

| Parameter | Result |
|---|---|
| Production window | September 2025 |
| Initial validation | FAILED |
| Initial decision | FIX_DATA |
| Out-of-period records | 636 |
| Final validation | PASSED |
| Maximum PSI | 4.069515 |
| Alert decision | ACT: retrain candidate |
| Operational decision | RETRAIN |
| Training samples | 32,153 |
| Evaluation samples | 2,330 |
| Candidate retrained | Yes |
| Candidate promoted | Yes |
| Previous champion | Version 1 |
| New champion | Version 2 |
| Promotion decision | PROMOTE |
| Automatic deployment | SKIPPED — Disabled |
| Prediction generation | Withheld |
| Prefect execution | Completed |

Persistent significant drift triggered candidate retraining using the cumulative accepted dataset through September 2025.

The retrained candidate satisfied the configured promotion policy and was registered as Version 2, replacing Version 1 as the champion.

Automatic external deployment was disabled during the local production simulation. Prediction generation was withheld because the monitoring alert indicated persistent significant drift.

This demonstrates successful data correction, automatic batch reprocessing, cumulative dataset versioning, conditional retraining and model promotion.

### October 2025 — Schema Evolution, Date Normalization and Drift Monitoring

The initial October production batch failed validation due to two upstream data format changes.

The first issue involved a change in the engine temperature measurement unit from Celsius to Fahrenheit. The expected column, `max_engine_temp_c`, was replaced by `max_engine_temp_f`. A corrective patch was implemented to convert the temperature values to Celsius and restore the expected column name.

Following this correction, the batch failed temporal validation because the dates were provided in DD/MM/YYYY format rather than the expected YYYY-MM-DD format. Incorrect date interpretation resulted in 1,371 records being identified as outside the expected production period.

A second corrective patch was implemented to explicitly parse the dates using DD/MM/YYYY and normalize them to ISO format, avoiding unnecessary removal of valid telemetry records.

#### Corrective Patches

| Issue | Corrective action | Patch |
|---|---|---|
| Temperature unit change | Fahrenheit-to-Celsius conversion and column rename | `patch_2025_10.py` |
| Date format change | DD/MM/YYYY to YYYY-MM-DD normalization | `patch_2025_10_2.py` |

#### Production Monitoring Results

| Parameter | Result |
|---|---|
| Production window | October 2025 |
| Initial validation | FAILED |
| Initial decision | FIX_DATA |
| Corrective patches | 2 |
| Final validation | PASSED |
| Maximum PSI | 0.647856 |
| Alert decision | `ok` |
| Operational decision | WAIT |
| Candidate retrained | No |
| Candidate promoted | No |
| Champion version | 2 |
| New retraining dataset snapshot | Not required |
| Prediction generation | Successful |
| Prefect task execution | Completed |

Following the successful application of both corrective patches, the October batch passed validation and proceeded to drift monitoring.

The maximum PSI decreased from 4.069515 in September to 0.647856 in October. October was monitored against the newly promoted champion, Version 2.

Although distribution drift remained present, the consecutive-window requirement for persistent drift was not satisfied. Therefore, the operational decision was WAIT, and no candidate retraining or model promotion was performed.

The existing champion was retained, and production predictions were successfully generated.

This experiment demonstrates the system's ability to handle upstream schema evolution, measurement unit changes and inconsistent date formats without weakening validation rules or modifying the model's expected feature schema.

### November 2025 — Persistent Drift Detection and Champion Retention

The November production batch successfully passed data validation without requiring corrective patches.

The maximum PSI increased from 0.647856 in October to 1.599572 in November. Persistent significant drift satisfied the configured consecutive-window requirement, triggering automatic candidate retraining using the cumulative accepted dataset through November 2025.

#### Production Monitoring Results

| Parameter | Result |
|---|---|
| Production window | November 2025 |
| Data validation | PASSED |
| Corrective patches | Not required |
| Maximum PSI | 1.599572 |
| Alert decision | ACT: retrain candidate |
| Operational decision | RETRAIN |
| Training samples | 40,846 |
| Evaluation samples | 2,091 |
| Candidate retrained | Yes |
| Candidate promoted | No |
| Previous champion | Version 2 |
| Current champion | Version 2 |
| Promotion decision | KEEP CHAMPION |
| Deployment | NOT_REQUIRED |
| Prediction generation | Withheld |
| Prefect execution | Completed |

The production workflow automatically generated a new versioned training and evaluation dataset using DVC.

Although persistent significant drift triggered candidate retraining, the candidate did not satisfy the configured promotion policy. Consequently, Version 2 was retained as the champion, and deployment was not required.

Production predictions were withheld due to the significant persistent drift alert.

This demonstrates that the system independently evaluates data drift and model promotion. Retraining does not necessarily result in model replacement, thereby preventing the deployment of candidates that fail to satisfy the predefined acceptance criteria.

Patch: **Not Required**


### November 2025 — Persistent Drift Detection and Champion Retention

The November production batch successfully passed data validation without requiring corrective patches.

The maximum PSI increased from 0.647856 in October to 1.599572 in November. Persistent significant drift satisfied the configured consecutive-window requirement, triggering automatic candidate retraining using the cumulative accepted dataset through November 2025.

#### Production Monitoring Results

| Parameter | Result |
|---|---|
| Production window | November 2025 |
| Data validation | PASSED |
| Corrective patches | Not required |
| Maximum PSI | 1.599572 |
| Alert decision | ACT: retrain candidate |
| Operational decision | RETRAIN |
| Training samples | 40,846 |
| Evaluation samples | 2,091 |
| Candidate retrained | Yes |
| Candidate promoted | No |
| Previous champion | Version 2 |
| Current champion | Version 2 |
| Promotion decision | KEEP CHAMPION |
| Deployment | NOT_REQUIRED |
| Prediction generation | Withheld |
| Prefect execution | Completed |

The production workflow automatically generated a new versioned training and evaluation dataset using DVC.

Although persistent significant drift triggered candidate retraining, the candidate did not satisfy the configured promotion policy. Consequently, Version 2 was retained as the champion, and deployment was not required.

Production predictions were withheld due to the significant persistent drift alert.

This demonstrates that the system independently evaluates data drift and model promotion. Retraining does not necessarily result in model replacement, thereby preventing the deployment of candidates that fail to satisfy the predefined acceptance criteria.

### December 2025 — Final Production Window and Champion Retention

The December production batch successfully passed data validation and proceeded to drift monitoring.

The maximum PSI increased from 1.599572 in November to 2.418807 in December. Persistent significant drift triggered automatic candidate retraining using the cumulative accepted dataset through December 2025.

#### Production Monitoring Results

| Parameter | Result |
|---|---|
| Production window | December 2025 |
| Data validation | PASSED |
| Maximum PSI | 2.418807 |
| Alert decision | ACT: retrain candidate |
| Operational decision | RETRAIN |
| Training samples | 44,879 |
| Evaluation samples | 2,444 |
| Candidate retrained | Yes |
| Candidate promoted | No |
| Previous champion | Version 2 |
| Final champion | Version 2 |
| Promotion decision | KEEP CHAMPION |
| Deployment | NOT_REQUIRED |
| Prediction generation | Withheld |
| Prefect execution | Completed |

A new DVC snapshot was automatically created containing the prepared training and evaluation datasets.

Despite persistent significant drift, the retrained candidate did not satisfy the configured promotion policy. Consequently, Version 2 was retained as the final champion, and deployment was not required.

Production predictions were withheld due to the persistent significant drift alert.

The successful completion of December concludes the six-month production simulation, demonstrating automated batch discovery, data validation, corrective patching, cumulative dataset versioning, drift monitoring, conditional retraining and controlled model promotion.

**Evidence:**
screenshots: patches/screenshots

