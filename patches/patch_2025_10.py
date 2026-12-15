from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

path = Path('data/incoming/telemetry_2025-10.csv')
source = 'max_engine_temp_f'
target = 'max_engine_temp_c'

if not path.is_file():
    raise FileNotFoundError(path)

old_hash = hashlib.sha256(path.read_bytes()).hexdigest()
df = pd.read_csv(path, dtype=str, keep_default_na=False)

if source in df.columns and target in df.columns:
    raise ValueError('Both Fahrenheit and Celsius columns exist; manual review required')
if source not in df.columns:
    if target in df.columns:
        print('Patch already applied. No changes required.')
        raise SystemExit(0)
    raise ValueError(f'Missing expected column: {source}')

raw = df[source].str.strip()
values = pd.to_numeric(raw, errors='coerce')
missing = raw.str.lower().isin(['', 'na', 'n/a', 'nan', 'null', 'none'])
invalid = ~missing & (values.isna() | ~np.isfinite(values))
if invalid.any():
    raise ValueError(f'Unexpected temperature values: {raw[invalid].unique().tolist()}')

celsius = (values.mask(missing) - 32) * 5 / 9
df[source] = celsius.map(lambda x: '' if pd.isna(x) else f'{x:.10f}'.rstrip('0').rstrip('.'))
df = df.rename(columns={source: target})
temporary = path.with_suffix('.tmp')
try:
    df.to_csv(temporary, index=False)
    temporary.replace(path)
finally:
    temporary.unlink(missing_ok=True)

print('October patch applied successfully')
print(f'Converted and renamed: {source} -> {target}')
print(f'Records retained: {len(df)}')
print(f'Temperatures converted: {celsius.notna().sum()}')
print(f'Missing temperatures preserved: {celsius.isna().sum()}')
print(f'Original hash: {old_hash}')
print(f'Corrected hash: {hashlib.sha256(path.read_bytes()).hexdigest()}')
