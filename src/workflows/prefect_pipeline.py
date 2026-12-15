import logging
import argparse

from prefect import flow, task, get_run_logger

from src.workflows.orchestration import (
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

    logger = get_run_logger()

    results = run_production_pipeline()

    for result in results:

        logger.info(result)

    rejected_batches = [

        result

        for result in results

        if result["action"] == "FIX_DATA"
    ]

    if rejected_batches:

        reasons = [

            f"{result['month_id']}: {result['reason']}"

            for result in rejected_batches
        ]

        raise ValueError(
            "Data validation failed: "
            + "; ".join(reasons)
        )

    return results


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

    return production_task()



# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":

    logging.basicConfig(level=logging.ERROR)

    parser = argparse.ArgumentParser(
        description="Fleet maintenance MLOps pipeline"
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--initial-training",
        action="store_true",
        help="Execute initial historical training"
    )

    group.add_argument(
        "--schedule",
        action="store_true",
        help="Start scheduled production processing"
    )

    args = parser.parse_args()

    if args.initial_training:

        initial_training_flow()

    elif args.schedule:

        production_flow.serve(
            name="fleet-production-scheduler",
            cron="* * * * *",
            limit=1
        )

    else:

        production_flow() 