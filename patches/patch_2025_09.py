from pathlib import Path
import hashlib
import os
from tempfile import NamedTemporaryFile

import pandas as pd


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_atomic(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', newline='',
                                dir=path.parent, delete=False) as handle:
            temp = Path(handle.name)
            df.to_csv(handle, index=False)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main():
    root = Path(__file__).resolve().parents[1]
    path = root / 'data/incoming/telemetry_2025-09.csv'
    if not path.is_file():
        raise FileNotFoundError(path)

    original_hash = sha256(path)
    # Read values as strings so unrelated fields are not numerically rounded.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if 'date' not in df.columns:
        raise ValueError('Missing required date column')

    dates = pd.to_datetime(df['date'], errors='coerce', format='mixed')
    if dates.isna().any():
        raise ValueError(f'{dates.isna().sum()} invalid dates; review separately')

    valid = dates.dt.to_period('M') == pd.Period('2025-09', freq='M')
    excluded = df.loc[~valid].copy()
    retained = df.loc[valid].copy()
    if excluded.empty:
        print('Patch already applied or no out-of-period records found.')
        return
    if retained.empty:
        raise ValueError('No September records remain; refusing to replace file')

    print('Out-of-period records by month:')
    print(dates.loc[~valid].dt.to_period('M').value_counts().sort_index())
    archive = root / 'data/patch_archive/2025-09' / original_hash / 'excluded_telemetry.csv'
    write_atomic(excluded, archive)
    write_atomic(retained, path)

    print('September patch applied successfully')
    print(f'Original records: {len(df)}')
    print(f'Excluded records: {len(excluded)}')
    print(f'Retained records: {len(retained)}')
    print(f'Excluded records archived: {archive}')
    print(f'Original telemetry SHA-256: {original_hash}')
    print(f'Corrected telemetry SHA-256: {sha256(path)}')


if __name__ == '__main__':
    main()
