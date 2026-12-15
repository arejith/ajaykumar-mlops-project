
from pathlib import Path
import pandas as pd
import hashlib

path = Path("data/incoming/telemetry_2025-07.csv")

if not path.is_file():
    raise FileNotFoundError(path)

old_hash = hashlib.sha256(path.read_bytes()).hexdigest()

df = pd.read_csv(path)

if "firmware_version" in df.columns:

    df = df.drop(columns=["firmware_version"])

    temporary_path = path.with_suffix(".tmp")
    df.to_csv(temporary_path, index=False)
    temporary_path.replace(path)

    new_hash = hashlib.sha256(path.read_bytes()).hexdigest()

    print("Patch applied successfully")
    print("Removed column: firmware_version")
    print(f"Records retained: {len(df)}")
    print(f"Original hash: {old_hash}")
    print(f"Corrected hash: {new_hash}")

else:
    print("Patch already applied. No changes required.")
