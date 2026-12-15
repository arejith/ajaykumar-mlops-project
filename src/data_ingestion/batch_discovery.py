import logging
import re

from pathlib import Path

from src.data_ingestion.ingestion import DATA_DIR


logger = logging.getLogger(__name__)

INCOMING_DIR = DATA_DIR / "incoming"

BATCH_PATTERN = re.compile(
    r"(telemetry|repairs)_([0-9]{4}-(?:0[1-9]|1[0-2]))\.csv"
)


def discover_batches(
    incoming_dir: Path = INCOMING_DIR
) -> list[str]:

    incoming_dir = Path(incoming_dir)

    incoming_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    batches = {}

    # STEP 1: Discover incoming files

    for file_path in incoming_dir.iterdir():

        if not file_path.is_file():
            continue

        match = BATCH_PATTERN.fullmatch(
            file_path.name
        )

        if match is None:
            continue

        dataset_type, month_id = match.groups()

        if month_id not in batches:

            batches[month_id] = set()

        batches[month_id].add(dataset_type)

    # STEP 2: Identify complete batches

    complete_batches = []

    for month_id, datasets in sorted(batches.items()):

        required_datasets = {
            "telemetry",
            "repairs"
        }

        missing_datasets = (
            required_datasets - datasets
        )

        if missing_datasets:

            logger.warning(
                f"Incomplete batch: {month_id} | "
                f"Missing: {sorted(missing_datasets)}"
            )

            continue

        complete_batches.append(month_id)

    # STEP 3: Log discovery results

    logger.info(
        f"Batch discovery completed | "
        f"Complete batches: {len(complete_batches)}"
    )

    return complete_batches


# ==========================================
# MANUAL VERIFICATION
# ==========================================

if __name__ == "__main__":

    from tempfile import TemporaryDirectory

    logging.basicConfig(level=logging.INFO)

    with TemporaryDirectory() as directory:

        incoming = Path(directory)

        # TEST 1: Empty directory

        assert discover_batches(incoming) == []

        print("PASS: Empty directory")

        # TEST 2: Incomplete batch

        (incoming / "telemetry_2025-07.csv").touch()

        assert discover_batches(incoming) == []

        print("PASS: Incomplete batch ignored")

        # TEST 3: Complete batch

        (incoming / "repairs_2025-07.csv").touch()

        assert discover_batches(incoming) == [
            "2025-07"
        ]

        print("PASS: Complete batch discovered")

        # TEST 4: Multiple batches

        (incoming / "telemetry_2025-08.csv").touch()
        (incoming / "repairs_2025-08.csv").touch()

        assert discover_batches(incoming) == [
            "2025-07",
            "2025-08"
        ]

        print("PASS: Multiple batches discovered")

        # TEST 5: Cross-year discovery

        (incoming / "telemetry_2026-01.csv").touch()
        (incoming / "repairs_2026-01.csv").touch()

        assert discover_batches(incoming) == [
            "2025-07",
            "2025-08",
            "2026-01"
        ]

        print("PASS: Cross-year discovery")

        # TEST 6: Invalid filenames

        (incoming / "random.csv").touch()
        (incoming / "telemetry_2025-13.csv").touch()
        (incoming / "repairs_2025-13.csv").touch()

        assert discover_batches(incoming) == [
            "2025-07",
            "2025-08",
            "2026-01"
        ]

        print("PASS: Invalid filenames ignored")

        print("\nAll batch discovery checks passed.")