"""
Reproducibility script for repo_submissao.

Trains the production GradientBoostingRegressor (Phase 3 tuned hyperparameters)
on the full training set and saves it to `modelo.joblib`, exactly the file that
`pipeline.py` consumes.

The grader does not need to run this — `modelo.joblib` is shipped pre-trained
in the repo. This script exists so the grader can verify reproducibility, or
re-train if the joblib file is ever lost or library versions drift.

Usage:
    python train_final_model.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor

from src.preprocessing import clean_data, build_v3_pipeline

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

# Tuned hyperparameters from Phase 3 RandomizedSearchCV.
# Reproduced verbatim from phase3_tuned_params.json in the development repo.
TUNED_GBR_PARAMS = {
    "learning_rate":     0.04091220574443785,
    "max_depth":         3,
    "max_features":      0.5233328316068078,
    "min_samples_leaf":  16,
    "min_samples_split": 16,
    "n_estimators":      489,
    "subsample":         0.6362425738131283,
    "random_state":      RANDOM_STATE,
}


def main():
    print("Phase 3 tuned GBR parameters:")
    for k, v in TUNED_GBR_PARAMS.items():
        print(f"  {k:20s} = {v}")

    train = pd.read_csv(REPO / "treino.csv")
    y = train["SalePrice"].astype(float)
    X_raw = train.drop(columns=["SalePrice", "Id"])

    # Compute LotFrontage medians on the FULL training set (saved & reused).
    lot_frontage_medians = X_raw.groupby("Neighborhood")["LotFrontage"].median()
    X = clean_data(X_raw, lot_frontage_medians=lot_frontage_medians)

    gbr = GradientBoostingRegressor(**TUNED_GBR_PARAMS)
    model = TransformedTargetRegressor(
        regressor=build_v3_pipeline(gbr),
        func=np.log1p, inverse_func=np.expm1,
    )

    print(f"\nFitting on full training set ({len(X)} rows, {X.shape[1]} cols) ...")
    model.fit(X, y)
    print("OK.")

    # In-sample sanity check (NOT a generalization metric — just confirms the fit worked).
    in_sample_pred = np.maximum(model.predict(X), 0)
    in_sample_rmsle = float(np.sqrt(np.mean(
        (np.log1p(in_sample_pred) - np.log1p(y)) ** 2
    )))
    in_sample_mae = float(np.mean(np.abs(in_sample_pred - y)))
    print(f"In-sample RMSLE: {in_sample_rmsle:.5f}  (sanity only; CV RMSLE is 0.11962)")
    print(f"In-sample MAE:   ${in_sample_mae:,.0f}  (CV MAE is $14,509)")

    bundle = {
        "model": model,
        "lot_frontage_medians": lot_frontage_medians,
        "feature_columns": X.columns.tolist(),
        "training_metrics": {
            "cv_rmsle_mean": 0.11962,
            "cv_rmsle_std":  0.01070,
            "cv_mae_mean":   14509.0,
            "cv_r2_mean":    0.8966,
            "in_sample_rmsle": in_sample_rmsle,
            "in_sample_mae":   in_sample_mae,
        },
        "tuned_params": TUNED_GBR_PARAMS,
        "metadata": {
            "model_type": "GradientBoostingRegressor (Phase 3 tuned)",
            "pipeline": "OrdinalQualityMapper -> FeatureEngineer -> NeighborhoodTierBinner "
                         "-> ColumnTransformer -> GBR",
            "target_transform": "log1p / expm1 via TransformedTargetRegressor",
        },
    }
    out = REPO / "modelo.joblib"
    joblib.dump(bundle, out)
    print(f"\nSaved final model bundle to: {out}")
    print(f"Size: {out.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
