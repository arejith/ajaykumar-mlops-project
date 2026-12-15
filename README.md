# Fleet Predictive Maintenance — MLOps Final Project

**Author:** Ajaykumar Rejith  <br>
**Course:** Machine Learning Operations (ITS 581), Purdue University Northwest  <br>
**Instructor:** Dr. Tae-Hoon Kim <br>

## Results and Supporting Documentation

- **Production Results:** [View Results](patches/Readme.md)
- **Result Screenshots:** [View Evidence (PDF)](patches/screenshots/result_screenshots.pdf)
- **Model Card:** [View Model Card](docs/model_card.md)
- **Promotion Rules:** [View Promotion Rules](docs/promotion_rules.md)
- **Numerical Validation Rules:** [View Validation Rules](docs/numerical_validation.md)



## Continuous Integration (CI)

GitHub Actions is used to automatically validate the
codebase and execute the automated test suite.

### CI Execution Evidence

| CI Run | Status | Evidence |
|---|---|---|
| Failed CI Run | ❌ Failed | [View Failed Run](https://github.com/arejith/ajaykumar-mlops-project/actions/runs/49391089741) |
| Passed CI Run | ✅ Passed | [View Successful Run](https://github.com/arejith/ajaykumar-mlops-project/actions/runs/49391463629) |

These runs demonstrate the CI pipeline's ability to detect
failures and verify subsequent successful execution.


## 1. Overview

This project implements an end-to-end MLOps system to predict whether a fleet vehicle will require an unplanned repair within the next 14 days. Its focus is reproducibility, data quality, reliable model selection, serving, monitoring and maintenance of the model lifecycle rather than predictive accuracy alone.

The core system runs locally using Python 3.11, Pandas, NumPy, scikit-learn, DVC, MLflow, Prefect, FastAPI, Pydantic and Pytest. GitHub Actions provides continuous integration. Docker provides the local container-serving extra. External deployment is disabled for the required local workflow.

## 2. Architecture

```mermaid
flowchart TD
    A[Historical CSVs] --> B[DVC integrity and validation]
    B --> C[Features and temporal splits]
    C --> D[Train baseline and challenger]
    D --> E[MLflow comparison and promotion gate]
    E --> F[Final held-out evaluation]
    F --> G[Register or retain champion]
    G --> H[Export fitted pipeline and metadata]
    H --> I[Local FastAPI and Docker]
    J[Monthly batches] --> K[Discovery, ingestion and validation]
    K -->|Invalid| L[Reject and investigate]
    K -->|Accepted| M[Version production dataset]
    M --> N[Drift monitoring and alert rules]
    N -->|Retrain with available labels| D
    N -->|Wait or retain| I
```

Training and serving reuse the fitted preprocessing pipeline. A retrained candidate is not automatically promoted unless the written comparison rule is satisfied.

## 3. Repository structure

```text
.
├── .dvc/                         # DVC configuration
├── .github/workflows/ci.yml       # CI workflow
├── configs/config.yaml           # Central configuration
├── data/
│   ├── incoming/                 # Incoming data batch needs to be stored in here 
│   └── history.dvc               # Historical dataset pointer
├── docs/
│   ├── model_card.md
│   ├── numerical_validation.md
│   └── promotion_rules.md
├── models/                       # Generated local artifacts
│   ├── serving/
│   │   ├── model.joblib
│   │   ├── VERSION
│   │   └── metadata.json
│   └── versions/
├── scripts/
│   ├── benchmark_serving.py
│   ├── set_environment.sh
│   ├── verify_reproducibility.py
│   └── verify_serving.py
├── serve/
│   ├── __init__.py
│   ├── app.py
│   └── dashboard.html
├── src/
│   ├── __init__.py
│   ├── core/
│   │   ├── config.py
│   │   ├── file_utils.py
│   │   └── get_data_hash.py
│   ├── data_ingestion/
│   │   ├── accepted_dataset.py
│   │   ├── batch_discovery.py
│   │   ├── batch_manifest.py
│   │   ├── batch_processing.py
│   │   └── ingestion.py
│   ├── data_preparation/
│   │   ├── dataset.py
│   │   ├── feature_engineering.py
│   │   └── preprocessing.py
│   ├── data_validation/
│   │   └── checks.py
│   ├── evaluation/
│   │   ├── compare.py
│   │   ├── evaluate.py
│   │   ├── final_evaluation.py
│   │   └── model_comparison.py
│   ├── observability/
│   │   ├── alerts.py
│   │   ├── drift.py
│   │   └── monitoring.py
│   ├── registry/
│   │   ├── model_io.py
│   │   ├── model_registry.py
│   │   ├── production_versioning.py
│   │   └── promotion.py
│   ├── release/
│   │   ├── deployment.py
│   │   └── reproducibility.py
│   ├── training/
│   │   ├── experiment_tracking.py
│   │   ├── retrain.py
│   │   └── train.py
│   └── workflows/
│       ├── orchestration.py
│       ├── pipeline.py
│       ├── prefect_pipeline.py
│       ├── production_pipeline.py
│       └── serve_pipeline.py
├── tests/
│   ├── core/
│   ├── data_ingestion/
│   ├── data_preparation/
│   ├── data_validation/
│   ├── evaluation/
│   ├── observability/
│   ├── registry/
│   ├── release/
│   ├── serving/
│   ├── training/
│   └── workflows/
├── Dockerfile
├── .dockerignore
├── .dvcignore
├── .gitignore
├── .python-version
├── requirements-serving.txt
├── requirements.txt
└── README.md
```

Package initialization files are omitted for brevity. Local runtime outputs include `mlflow.db`, `mlartifacts/`, `artifacts/`, `.dvc/cache/`, `.dvc/tmp/`, `.dvc/config.local`, `.venv/`, `.env` and Python caches. Do not commit secrets or machine-specific configuration. Local restructuring utilities, if present, are not required to run the system.

## 4. Reproduce from a fresh clone

Run the following from a Linux or WSL Bash terminal. Git and Python 3.11 are required; Docker is required only for the container extra. Use the submitted `final` tag for grading.

```bash
git clone https://github.com/arejith/ajaykumar-mlops-project.git
cd ajaykumar-mlops-project
# If the submission tag has been created:
# git checkout final
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data/history data/incoming
```

### 4.1 Dataset setup

The instructor provides a synthetic dataset representing approximately 200 vehicles, consisting of vehicle information (vehicles.csv), daily telemetry and repair records. The historical dataset covers January–June 2025, while monthly production data covers July–December 2025.

The actual datasets are not committed to Git. Instead, historical data is versioned using DVC, with the corresponding pointer file (data/history.dvc) committed to the repository.

During initial setup, historical data is restored to data/history/ using an existing DVC remote or reconstructed from the original instructor-provided files if remote storage is unavailable.

All new production telemetry and repair files are placed directly in data/incoming/. No separate batches directory is required.

The scheduled monthly Prefect workflow automatically checks the incoming directory, discovers new files, validates and versions the data, performs drift monitoring and triggers retraining when the configured conditions are satisfied.

The original instructor-provided datasets remain unchanged throughout the process.

Choose **one** of the following options.

#### Option A — Existing accessible DVC remote

```bash
dvc remote list
# If necessary, configure the existing remote for your machine:
dvc remote modify --local fleet-storage url ~/mlops/dvc-storage/fleet-maintenance
or
dvc remote add --local -d fleet-storage ~/mlops/dvc-storage/fleet-maintenance/

dvc pull data/history.dvc
dvc status data/history.dvc
python -m src.core.get_data_hash
```

Replace the example path with the actual storage directory. `dvc pull` requires the remote to contain the dataset objects corresponding to the committed pointer.

#### Option B — No original DVC remote available

A `.dvc` pointer contains metadata and a content hash, not the CSV contents. The instructor does not need access to the author's storage location if the exact source CSV files are available from the course repository.

```bash
# Replace with the actual path to the instructor's project/data directory.
COURSE_DATA=/path/to/course/project/data
mkdir -p data/history data/batches data/incoming
cp -a "$COURSE_DATA/history/." data/history/
cat data/history.dvc
dvc status data/history.dvc
python -m src.core.get_data_hash
```

The historical files must match the committed pointer. For the documented latest historical experiment the expected hash is `a0f38db89485cb053cba1abd66548ab8.dir`. The pointer at the submitted commit is the authoritative expected version. If integrity verification fails, obtain the correct source dataset; do not overwrite the pointer to hide the mismatch.

Create a local DVC cache from the verified working data and a new local remote (no cloud account needed):

```bash
# Only after the previous integrity check succeeds:
dvc commit data/history.dvc
git diff --exit-code -- data/history.dvc
mkdir -p "$HOME/mlops-dvc-storage/fleet-maintenance"
# If fleet-storage already exists in dvc remote list:
dvc remote modify --local fleet-storage url "$HOME/mlops-dvc-storage/fleet-maintenance"
# Otherwise, use this command instead of remote modify:
# dvc remote add --local -d fleet-storage "$HOME/mlops-dvc-storage/fleet-maintenance"
dvc push -r fleet-storage data/history.dvc
```

This populates a remote owned by the person reproducing the project. It is also useful if the production versioning workflow expects a configured DVC remote. The local override is not shared through Git. If neither the original source files nor a cache/remote with the matching objects is available, the pointer alone cannot reconstruct the dataset.

#### Dataset rollback

After backing up any uncommitted data changes, identify an earlier committed pointer:

```bash
git log --oneline -- data/history.dvc
# In a disposable clone, replace REV with an actual earlier commit:
git restore --source=REV -- data/history.dvc
dvc pull -r fleet-storage data/history.dvc
python -m src.core.get_data_hash
# Restore the current committed pointer when finished:
git restore --source=HEAD -- data/history.dvc
dvc pull -r fleet-storage data/history.dvc
```

An older version can only be restored if its objects remain in DVC cache/storage. The example is a procedure, not a claim that every historical version has been tested.

### 4.2 Environment configuration

Create a local `.env` with your own generated key, for example:

```bash
umask 077
python - <<'PY'
from pathlib import Path
import secrets
p = Path('.env')
if not p.exists():
    p.write_text('API_KEY=' + secrets.token_urlsafe(32) + '\nAUTO_DEPLOY_ENABLED=false\n')
PY
```

Do not overwrite an existing secret file. No GHCR credentials, Render URL or deploy hook are required for local execution.

### 4.3 Verify imports and run tests

```bash
python -c 'from src.core.config import PROJECT_ROOT; print(PROJECT_ROOT)'
python -m compileall -q src serve scripts tests
AUTO_DEPLOY_ENABLED=false python -m pytest -q
```

`PROJECT_ROOT` must resolve to the repository root, not `src/`. After reorganizing the project into nested packages, run the complete suite again to verify all imports and path calculations. The previously reported suite passed 1,081 tests before the restructuring; the post-reorganization result must be verified separately.

### 4.4 Initial training and orchestration

In terminal 1, from the repository root with the virtual environment active:

```bash
prefect server start
```

In terminal 2:

```bash
source .venv/bin/activate
export PREFECT_API_URL=http://127.0.0.1:4200/api
export AUTO_DEPLOY_ENABLED=false
curl --fail http://127.0.0.1:4200/api/health
python -m src.workflows.prefect_pipeline --initial-training
```

The pipeline initializes MLflow, trains a baseline if necessary, trains a challenger, applies the promotion rule, evaluates the selected model and exports the champion. Use a fresh independent SQLite database and artifact directory for a clean initial experiment. Existing registry state can change selection results.

A direct local alternative without Prefect is:

```bash
python - <<'PY'
from src.workflows.orchestration import initial_training_pipeline
print('Selected champion:', initial_training_pipeline())
PY
```

Expected files:

```text
models/serving/model.joblib
models/serving/VERSION
models/serving/metadata.json
```

### 4.5 MLflow

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open <http://127.0.0.1:5000>. Use the tracking URI in `configs/config.yaml` if different. Tracked information includes training parameters, dataset hash, metrics, confusion matrices, model artifacts, paired comparisons, selected run IDs and promotion decisions.

### Production Batch Processing and Scheduled Execution

The repository tracks dataset versions through DVC pointers rather than committing the actual datasets to Git. Therefore, the required local data directories must be created during the initial environment setup.

```bash
mkdir -p data/history data/incoming
```

The historical dataset must be restored using DVC or reconstructed from the original instructor-provided files as described in the dataset preparation section.

#### Incoming Production Data

New monthly telemetry and repair files must be placed in the `data/incoming/` directory.

For example:

```bash
cp "$COURSE_DATA/batches/telemetry_2025-07.csv" data/incoming/
cp "$COURSE_DATA/batches/repairs_2025-07.csv" data/incoming/
```

The original source files should remain unchanged.

#### Scheduled Production Workflow

The Prefect production workflow is configured for monthly execution. At each scheduled execution, the workflow checks the incoming directory for new production batches.

Start the scheduled production pipeline:

```bash
python -m src.workflows.prefect_pipeline --schedule
```


The production workflow handles:

1. Incoming batch discovery.
2. Batch manifest verification.
3. Data ingestion and validation.
4. Accepted dataset construction.
5. Production dataset versioning using DVC.
6. Data drift detection.
7. Alert evaluation.
8. Conditional model retraining.
9. Champion–challenger comparison and promotion.
10. Batch prediction generation.

Retraining is conditional and is not performed solely because a new batch arrives. Model promotion occurs only when the candidate satisfies the predefined promotion policy.

The Prefect server and the process responsible for executing the scheduled workflow must remain operational for scheduled execution.

#### Manual Execution

For testing, debugging or demonstration purposes, the production workflow can also be triggered manually:

```bash
python -m src.workflows.prefect_pipeline
```

Manual execution allows the monthly production lifecycle to be demonstrated without waiting for the scheduled execution date.


## Data Correction Patches

If a monthly production batch fails validation with a
`FIX_DATA` decision, apply the corresponding corrective patch.

All patches must be executed from the project root.

### July 2025 — Unexpected Firmware Column

Remove the unexpected `firmware_version` column.

```bash
python patches/patch_2025_07.py
```

### September 2025 — Records Outside the Batch Period

Remove records belonging to the previous monthly batch
and archive the excluded records.

```bash
python patches/patch_2025_09.py
```

### October 2025 — Incorrect Temperature Unit

Convert engine temperature from Fahrenheit to Celsius
and rename the column to `max_engine_temp_c`.

```bash
python patches/patch_2025_10.py
```

### October 2025 — Incorrect Date Format

Normalize the date format from DD/MM/YYYY to YYYY-MM-DD
to prevent incorrect interpretation of the batch period.

```bash
python patches/patch_2025_10_2.py
```

### Reprocessing Corrected Batches

After applying a patch, the running Prefect scheduler
automatically discovers the modified batch and attempts
reprocessing during its next scheduled execution.

Alternatively, stop the scheduler and manually trigger
the production pipeline:

```bash
python -m src.workflows.prefect_pipeline
```

Apply patches between active production runs to avoid
concurrent modification of incoming files.

The original course datasets remain unchanged.
Patches modify only the files in `data/incoming/`.

Verify that the corrected batch is accepted before
introducing the next monthly batch.

For detailed results, refer to the
[Production Results](patches/Readme.md) and
[Result Screenshots](patches/screenshots/result_screenshots.pdf).


#### Sequential Production Simulation

To reproduce the July–December 2025 production simulation, place each monthly telemetry and repair pair in the incoming directory in chronological order and trigger the production workflow.

Preserve the same MLflow tracking database, model registry, DVC storage, accepted dataset and monitoring history throughout the simulation.

Resetting these components between batches would prevent the system from accurately reproducing cumulative monitoring, consecutive drift alerts and model promotion decisions.

#### Runtime Storage

The incoming datasets, generated production datasets, monitoring records and trained model artifacts are maintained locally during execution. Dataset versions are identified using DVC hashes, while experiment results and model versions are tracked through MLflow.

The repository does not require access to the original developer's personal DVC storage, provided the original course datasets are available and local DVC storage is configured.

## 5. Ingestion, validation and preprocessing

The ingestion system discovers input batches, retries failed reads, records failures and maintains batch manifests. Validation handles inconsistent schemas, missing values, duplicates and numerical ranges. Invalid mandatory fields may result in rejection; optional invalid sensor readings may be converted to missing values under the configured rules. See [numerical validation](docs/numerical_validation.md).

The target is an unplanned repair within the following 14 days. Incomplete future observation windows must not be interpreted as confirmed negatives. Chronological splitting and prediction-window separation reduce leakage. Features use vehicle metadata and telemetry rather than driver names, vehicle identifiers or dates as predictor inputs. Numerical preprocessing uses median imputation and scaling; categorical preprocessing uses one-hot encoding. The fitted training pipeline is reused for inference.

## 6. Model comparison and promotion

The initial baseline is Logistic Regression and the challenger is Random Forest (100 estimators, maximum depth 10). Random state: 42. Prediction horizon: 14 days. Classification threshold: 0.5 in the reported experiments.

Both models are evaluated on identical validation records within each experiment. The paired Brier difference is the challenger squared probability error minus the champion squared probability error. Vehicle-clustered standard errors account for repeated observations from a vehicle. Negative differences favor the challenger; a confidence interval containing zero is inconclusive. The minimum AUC gain is the promotion criterion; the paired Brier result is additional evidence as documented in the original rule. Consult the final [promotion rules](docs/promotion_rules.md) and `configs/config.yaml` for the operative policy.

The original experiment used an AUC gain threshold of 0.01; the later independent experiment used 0.02. These are separate policy configurations and must not be conflated. The commit history must establish whether the rules were fixed before the October and November batches were examined.

## 7. Results and decisions

### 7.1 Original historical experiment

| Validation metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.852178 | 0.855528 |
| ROC-AUC | 0.564447 | 0.696719 |
| Precision | 0.000000 | 0.636364 |
| Recall | 0.000000 | 0.039886 |
| F1 | 0.000000 | 0.075067 |
| Average precision | 0.193966 | 0.303956 |
| Brier score | 0.127481 | 0.116988 |

AUC gain: 0.132272; required gain: 0.01. Paired Brier difference: -0.010493; 95% CI: [-0.018699, -0.002286]. Decision: **PROMOTE Random Forest**. Original registry: Logistic Regression V2, Random Forest V3. These are historical registry versions, not global identifiers.

Original run IDs: baseline `c2c79e0bab1743f687dfef3f356cfdc8`, challenger `aab8f4b8f5804e5381453f000230bffe`. Verify their association with the archived comparison and add the corresponding evidence links before submission.

### 7.2 Latest independent historical experiment

### Updated Historical Model Comparison

Following improvements to data validation, numerical range checks, missing-value handling and duplicate removal, the initial training pipeline was executed in a fresh environment with an independent MLflow tracking database and model registry.

As part of a simulated discussion with a Subject Matter Expert (SME), the minimum required ROC-AUC improvement for model promotion was revised from 0.01 to 0.02. This change represents a more conservative business requirement, ensuring that the operational cost and potential risks associated with replacing an existing production model are justified by a meaningful improvement in predictive performance.

Both Logistic Regression and Random Forest were trained using the same versioned historical dataset and evaluated on identical validation records.

- Training samples: 15,029
- Validation samples: 2,374
- Test samples: 2,200
- Random state: 42
- Prediction window: 14 days
- Classification threshold: 0.5

| Validation metric | Logistic Regression | Random Forest |
|---|---:|---:|
| Accuracy | 0.852570 | 0.857624 |
| ROC-AUC | 0.681009 | 0.695064 |
| Precision | 0.473684 | 0.789474 |
| Recall | 0.025788 | 0.042980 |
| F1 Score | 0.048913 | 0.081522 |
| Average Precision | 0.274145 | 0.304551 |
| Brier Score | 0.121522 | 0.116879 |

#### Promotion Results

- Revised minimum ROC-AUC improvement: 0.020000
- Actual ROC-AUC improvement: 0.014055
- Paired Brier difference: -0.004643
- 95% confidence interval: [-0.009725, 0.000440]
- Promotion decision: **KEEP CHAMPION**
- Selected model: Logistic Regression, Version 1

Although the Random Forest challenger demonstrated improvements across all reported validation metrics, it did not satisfy the revised promotion threshold. The paired Brier confidence interval also contained zero, providing inconclusive statistical evidence of improved probability predictions.

The paired Brier comparison is reported as additional statistical evidence and does not independently determine the promotion decision.

Consequently, Logistic Regression was retained as the champion, and no automatic deployment was triggered.

This experiment demonstrates how changing business requirements can be incorporated into the MLOps system through configurable promotion policies without modifying the underlying training or deployment architecture.



### 7.3 Production monitoring and monthly decisions

Population Stability Index (PSI) is used to monitor changes in feature distributions. Warning and action thresholds and the required number of consecutive windows are defined in `configs/config.yaml`. Drift is not proof of predictive degradation; label availability and temporal separation must be considered before retraining.

```bash
python - <<'PY'
import yaml
from pathlib import Path
c = yaml.safe_load(Path('configs/config.yaml').read_text())
print('Monitoring:', c['monitoring'])
print('Promotion:', c['promotion'])
PY
```

The earlier production simulation reported six accepted batches, four retraining decisions and one promotion. The following is a provisional summary of that simulation, not a new execution result. Fill the drift values, rules and evidence from the actual saved monitoring and MLflow records before submission.

| Batch | Operational decision | Promotion result | Drift / evidence |
|---|---|---|---|
| July 2025 | WAIT | Not applicable | TODO |
| August 2025 | RETRAIN | KEEP CHAMPION | TODO |
| September 2025 | RETRAIN | PROMOTE | TODO |
| October 2025 | WAIT | Not applicable | TODO |
| November 2025 | RETRAIN | KEEP CHAMPION | TODO |
| December 2025 | RETRAIN | KEEP CHAMPION | TODO |

**Evidence still required:** exact PSI values, alert thresholds, label-availability decisions, run IDs, candidate/champion metrics and the precommitted rule commit. Link these to actual repository evidence or local run exports. Verify the provisional month-by-month entries against the simulation records.

## 8. Model registry and serving

Registered model: `fleet_predictive_maintainance`. MLflow manages versions and the `champion` alias. Duplicate registration is prevented by checking the training run ID. The exported metadata carries the selected champion's dataset hash, model version, run ID, training Git commit (if available), threshold, export time and artifact SHA-256. The serving application checks artifact integrity before loading.

Start the local API after training:

```bash
python -m uvicorn serve.app:app --host 127.0.0.1 --port 8000
```

| Endpoint | Purpose |
|---|---|
| `GET /` | Prediction dashboard |
| `GET /health` | Service health and loaded model version |
| `GET /model-info` | Authenticated model metadata |
| `POST /predict` | Authenticated repair-risk prediction |
| `GET /docs` | Interactive API schema |

Use <http://127.0.0.1:8000/docs> or the dashboard at <http://127.0.0.1:8000/>. Protected endpoints require `X-API-Key`. Pydantic validates required fields, types, numerical ranges, categorical values and nullable sensor measurements. Unexpected fields, including driver identifiers, are rejected.

Verify local serving from the repository root:

```bash
python -m scripts.verify_serving
python -m scripts.benchmark_serving
```

The original verification reported identical offline and API probabilities of 0.0389517186958367 (absolute difference 0.0). This was a historical test, not a new test of the reorganized code.

### Batch versus API timing

The original local benchmark used `time.perf_counter()` and FastAPI TestClient on the same 100 validation records.

| Method | Mean time per record |
|---|---:|
| Batch inference | 0.1083 ms |
| Individual inference | 10.0152 ms |
| API inference | 12.6565 ms |

Batch total: 10.8258 ms. API-to-batch ratio: 116.91x. Batch inference amortizes preprocessing and prediction overhead. API inference adds request validation, authentication and response processing. These are in-process timings, not network latency, throughput or concurrent-load measurements. See `scripts/benchmark_serving.py`; preserve the original benchmark output as evidence and rerun if required.

### Model registry rollback

In an isolated local registry, select an existing version and export it:

```bash
python - <<'PY'
from src.registry.model_registry import get_champion, set_champion, export_champion
print('Current champion:', get_champion().version)
version = input('Existing registered version to restore: ').strip()
set_champion(version)
export_champion()
print('Selected version:', get_champion().version)
PY
```

Restart the local serving process and verify `/model-info`. Restore the original champion afterward. Registry version numbers differ by environment. This is distinct from DVC dataset rollback and Docker release rollback.

## 9. Course extra — Local Docker container

The selected course extra is the **local container image**. It requires a working Dockerfile, a run command and a successful request to the running container. No cloud account is required.

After the champion has been exported:

```bash
docker build -t fleet-maintenance-api:local .
docker run --rm --name fleet-maintenance-local \
  -p 127.0.0.1:8001:8000 --env-file .env \
  fleet-maintenance-api:local
```

In another terminal:

```bash
curl --fail http://127.0.0.1:8001/health
```

Use <http://127.0.0.1:8001/docs> to send an authenticated `/predict` request using valid fleet telemetry and the local API key. Record the response as evidence. The image includes the fitted champion, serving metadata and lightweight inference dependencies, and runs the API as a non-root user. Do not expose the service publicly or pass cloud credentials into the local serving container.

Historical container optimization measurements:

| Metric | Original | Optimized | Reduction |
|---|---:|---:|---:|
| Local image size | 1.7 GB | 705 MB | 58.5% |
| Image content size | 374 MB | 160 MB | 57.2% |
| Observed runtime memory | 257.2 MiB | 137 MiB | 46.7% |

The images produced identical probabilities for the verification input. Memory measurements are observations, not a general performance guarantee. Preserve Docker inspection/statistics and prediction output as evidence.

## 10. Tests and continuous integration

[GitHub Actions workflow](.github/workflows/ci.yml) runs regression tests on pushes and pull requests. Tests cover data ingestion, validation, DVC integrity, preprocessing, model training and comparison, registry, serving, drift, production orchestration and deployment.

```bash
AUTO_DEPLOY_ENABLED=false python -m pytest -q
python -m pytest tests/registry/test_model_registry.py tests/serving/test_serving.py -v
python -m pytest tests/release/test_deployment.py -v
python -m scripts.verify_reproducibility
```

Previously reported local regression result: **1,081 passed** (before package reorganization).

Required CI evidence:

- Red run: TODO — insert the actual failed workflow URL and a short explanation of the fix.
- Green run: TODO — insert the actual passing workflow URL.
- Final fresh-clone test: TODO — record the submitted commit, commands and observed result after restructuring.

See the [repository Actions page](https://github.com/arejith/ajaykumar-mlops-project/actions) to locate the individual runs.


## 11. Model card, privacy and limitations

See [Model Card and Threat Model](docs/model_card.md), [Numerical Validation](docs/numerical_validation.md) and [Promotion Rules](docs/promotion_rules.md).

The dataset is synthetic; generalization to real fleets is unverified. Class imbalance leads to low recall at threshold 0.5, so high accuracy and ROC-AUC do not guarantee that vehicles requiring repairs will be detected. Predictions should support inspections and maintenance scheduling, not replace safety-critical judgment. Delayed labels and distribution shifts may reduce reliability. Aggregate metrics do not establish subgroup fairness. Driver names are treated as PII and excluded from the feature schema. API keys are stored outside Git. Only trusted serialized models should be loaded; checksums verify integrity, not authenticity or resistance to poisoning.

## 13. Contributors and AI assistance

**Ajaykumar Rejith — My part:** TODO — confirm the specific files and responsibilities implemented personally and, if working in a pair, what was learned from the other contributor.

**Other contributor (if applicable):** TODO — each partner provides their own contribution paragraph and AI disclosure; remove this entry if submitting individually.

**AI assistance — Ajaykumar Rejith (review before submission):** ChatGPT assisted with implementation planning, code and test development, debugging, repository organization and documentation. Generated suggestions were reviewed through local execution and testing. 

## 14. Submission verification

Before submission, resolve every TODO, attach evidence for numerical results and both CI runs, verify the precommitted promotion and alert rules, confirm the local Docker request, review the model card and run the full system from a fresh clone without access to the author's DVC storage. The course requires a public repository URL and the `final` tag. Check whether the freeze tag already exists before creating one:

```bash
git status --short
git tag -l final
# Only if the tag does not exist and submission timing permits:
# git tag final
# git push origin final
```

Do not move an existing submission tag without instructor approval. The graded project must run locally with external deployment disabled.
