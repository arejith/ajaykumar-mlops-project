import logging
import numpy as np
import pandas as pd

from scipy import stats

from src.data_validation.checks import check_dataframe

from src.data_preparation.feature_engineering import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES
)

logger = logging.getLogger(__name__)


def psi(ref, cur, bins: int = 10) -> float:

    if bins < 2:
        raise ValueError("At least two bins required")

    ref = pd.Series(ref).dropna().to_numpy(dtype=float)
    cur = pd.Series(cur).dropna().to_numpy(dtype=float)

    if len(ref) == 0 or len(cur) == 0:
        raise ValueError("Empty numerical distribution")

    if not np.isfinite(ref).all() or not np.isfinite(cur).all():
        raise ValueError("Non-finite numerical values")

    # Reference quantile boundaries
    edges = np.unique(
        np.quantile(
            ref,
            np.linspace(0, 1, bins + 1)
        )
    )

    # Handle constant reference distributions
    if len(edges) == 1:

        value = edges[0]

        edges = np.array([
            -np.inf,
            value,
            np.nextafter(value, np.inf),
            np.inf
        ])

    else:

        edges[0] = -np.inf
        edges[-1] = np.inf

    # Reference and current proportions
    r = np.histogram(ref, edges)[0] / len(ref)
    c = np.histogram(cur, edges)[0] / len(cur)

    # Prevent division by zero
    r = np.clip(r, 1e-4, None)
    c = np.clip(c, 1e-4, None)

    return float(
        np.sum((c - r) * np.log(c / r))
    )


def drift_report(
    ref: pd.DataFrame,
    cur: pd.DataFrame,
    numeric=NUMERICAL_FEATURES,
    categorical=CATEGORICAL_FEATURES
) -> pd.DataFrame:

    check_dataframe(ref)
    check_dataframe(cur)

    if ref.empty or cur.empty:
        raise ValueError("Empty monitoring dataset")

    required = set(numeric) | set(categorical)

    for name, df in [
        ("reference", ref),
        ("current", cur)
    ]:

        missing = required - set(df.columns)

        if missing:
            raise ValueError(
                f"Missing {name} columns: {missing}"
            )

    rows = []

    # Numerical features
    for col in numeric:

        r = ref[col].dropna()
        c = cur[col].dropna()

        psi_score = psi(r, c)

        ks = stats.ks_2samp(r, c)

        rows.append((
            col,
            "numeric",
            psi_score,
            ks.statistic,
            ks.pvalue,
            ref[col].isna().mean(),
            cur[col].isna().mean()
        ))

    # Categorical features
    for col in categorical:

        counts = pd.concat(
            [
                ref[col].value_counts(),
                cur[col].value_counts()
            ],
            axis=1
        ).fillna(0)

        if (counts.sum(axis=0) == 0).any():
            raise ValueError(
                f"Empty categorical distribution: {col}"
            )

        p_value = stats.chi2_contingency(
            counts.values
        )[1]

        rows.append((
            col,
            "categorical",
            None,
            None,
            p_value,
            ref[col].isna().mean(),
            cur[col].isna().mean()
        ))

    report = pd.DataFrame(
        rows,
        columns=[
            "feature",
            "type",
            "psi",
            "ks_stat",
            "p_value",
            "ref_missing_rate",
            "cur_missing_rate"
        ]
    )

    report["missing_rate_change"] = (
        report["cur_missing_rate"]
        - report["ref_missing_rate"]
    )

    logger.info(
        f"Drift report completed | "
        f"Features: {len(report)}"
    )

    return report

if __name__ == "__main__":

    from src.data_preparation.dataset import prepare_dataset

    logging.basicConfig(level=logging.INFO)

    train_df, _, _ = prepare_dataset()

    ref = train_df.copy()
    cur = train_df.copy()

    # Test 1: Identical distributions
    print("\n========== NO DRIFT ==========")

    report = drift_report(ref, cur)

    print(report.round(4).to_string(index=False))

    assert np.allclose(
        report["psi"].dropna(),
        0.0
    )

    # Test 2: Simulated numerical drift
    cur["max_engine_temp_c"] += 20

    print("\n========== SIMULATED DRIFT ==========")

    report = drift_report(ref, cur)

    print(report.round(4).to_string(index=False))

    temperature_psi = report.loc[
        report["feature"] == "max_engine_temp_c",
        "psi"
    ].iloc[0]

    assert temperature_psi > 0

    print("\nAll drift checks passed.")