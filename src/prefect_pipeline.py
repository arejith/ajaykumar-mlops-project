import logging

from prefect import flow, task

from src.orchestration import (
    initial_training_pipeline,
    run_production_pipeline
)


# ==========================================
# INITIAL TRAINING TASK
# ==========================================

@task(name="Initial training")
def initial_training_task() -> str:

    return initial_training_pipeline()


# ==========================================
# PRODUCTION PROCESSING TASK
# ==========================================

@task(name="Process production batches")
def production_task() -> list[dict]:

    return run_production_pipeline()


# ==========================================
# INITIAL TRAINING FLOW
# ==========================================

@flow(
    name="Fleet initial training",
    log_prints=True
)
def initial_training_flow() -> str:

    return initial_training_task()


# ==========================================
# PRODUCTION FLOW
# ==========================================

@flow(
    name="Fleet production pipeline",
    log_prints=True
)
def production_flow() -> list[dict]:

    results = production_task()

    for result in results:

        print(result)

    return results


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    production_flow()