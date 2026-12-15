from pathlib import Path
import hashlib
import os
import tempfile

import pandas as pd


def main():
    path = Path('data/incoming/telemetry_2025-10.csv')
    original_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    raw = df['date'].str.strip()

    # Explicit formats avoid ambiguous month-first interpretation.
    dates = pd.to_datetime(raw, format='%d/%m/%Y', errors='coerce')
    iso = pd.to_datetime(raw, format='%Y-%m-%d', errors='coerce')
    dates = dates.fillna(iso)

    print('Total records:', len(df))
    print('Unparseable dates:', int(dates.isna().sum()))
    print('Monthly distribution:')
    print(dates.dt.to_period('M').value_counts().sort_index())

    invalid = dates.isna() | (dates.dt.to_period('M') != pd.Period('2025-10', freq='M'))
    if invalid.any():
        print('Unexpected dates:', raw[invalid].value_counts().to_string())
        raise ValueError('Unexpected dates remain; no files modified.')

    normalized = dates.dt.strftime('%Y-%m-%d')
    changed = int((df['date'] != normalized).sum())
    if not changed:
        print('Patch already applied. No changes required.')
        return
    df['date'] = normalized
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='', dir=path.parent, delete=False) as f:
            tmp = Path(f.name)
            df.to_csv(f, index=False)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    print('Dates normalized:', changed)
    print('Records retained:', len(df))
    print('Records removed: 0')
    print('Original SHA-256:', original_hash)
    print('Corrected SHA-256:', hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
