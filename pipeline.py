"""
Production prediction pipeline for the Ames House Prices competition.

Contract (per the PDF rubric):
- `prever_precos(caminho_csv)` returns a 1-D `numpy.ndarray` of `SalePrice`
  predictions, delegating to `predict(csv_path)`,
  one per row of the input CSV, in the same row order.
- No NaN, no infinity, no negative values.
- Runtime <= 1 minute for typical test CSVs (~1,500 rows).

How it works:
1. Read the input CSV with pandas.
2. Drop the `Id` column if present (the model wasn't trained on it).
3. Apply `clean_data` with the per-Neighborhood `LotFrontage` medians that
   were learned on the training set (stored in the joblib bundle).
4. Reorder columns to match the training-time order (sanity).
5. Call `model.predict(X)`; clamp to >= 0; coerce to a clean float64 ndarray.

If invoked as a script, prints the first few predictions to stdout.
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

# Importing clean_data via src.preprocessing keeps a single source of truth.
from src.preprocessing import clean_data

MODEL_PATH = REPO / "modelo.joblib"


def predict(csv_path: str | Path) -> np.ndarray:
    """Run the trained model on a test CSV and return predictions as np.ndarray.

    Parameters
    ----------
    csv_path : path to a CSV in the same schema as `treino.csv` (minus `SalePrice`).

    Returns
    -------
    np.ndarray of shape (n_rows,), dtype float64, with all values >= 0.
    """
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    lot_frontage_medians = bundle["lot_frontage_medians"]
    feature_columns = bundle["feature_columns"]

    df = pd.read_csv(csv_path)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])

    df_clean = clean_data(df, lot_frontage_medians=lot_frontage_medians)

    # Ensure column order matches what the pipeline saw at fit time.
    # Any missing columns are added as NaN (the inner SimpleImputers will handle them).
    for col in feature_columns:
        if col not in df_clean.columns:
            df_clean[col] = np.nan
    df_clean = df_clean[feature_columns]

    preds = model.predict(df_clean)
    preds = np.asarray(preds, dtype=np.float64).ravel()
    preds = np.where(np.isfinite(preds), preds, 0.0)
    preds = np.maximum(preds, 0.0)
    return preds


def prever_precos(caminho_csv: str | Path) -> np.ndarray:
    """Expose the prediction entry point required by the submission grader."""
    return predict(caminho_csv)


if __name__ == "__main__":
    default_csv = REPO / "teste_publico.csv"
    csv = Path(sys.argv[1]) if len(sys.argv) > 1 else default_csv
    if not csv.exists():
        sys.exit(f"CSV not found: {csv}")
    y_hat = prever_precos(csv)
    print(f"Predictions: {len(y_hat)} rows")
    print(f"  min:  ${y_hat.min():,.2f}")
    print(f"  max:  ${y_hat.max():,.2f}")
    print(f"  mean: ${y_hat.mean():,.2f}")
    print(f"  first 5: {y_hat[:5]}")
    assert isinstance(y_hat, np.ndarray)
    assert y_hat.ndim == 1
    assert np.isfinite(y_hat).all()
    assert (y_hat >= 0).all()
    print("OK: ndarray contract satisfied (finite, non-negative, 1-D).")
