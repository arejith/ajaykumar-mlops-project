import logging

from src.workflows.prefect_pipeline import production_flow


if __name__ == "__main__":

    logging.basicConfig(level=logging.INFO)

    production_flow.serve(
        name="weekly-fleet-production",
        cron="0 9 * * 1"
    )