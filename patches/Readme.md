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


**Evidence:**
screenshots: patches/screenshots

