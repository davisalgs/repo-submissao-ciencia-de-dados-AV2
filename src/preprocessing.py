"""
Single source of truth for cleaning, feature engineering and encoding logic.

Phase 0 wires only `clean_data` and `build_basic_preprocessor` into the baseline
harness. The remaining custom transformers (OrdinalQualityMapper,
FeatureEngineer, KFoldTargetEncoder, ...) are defined here so Phase 1+ agents
can plug them in without rewriting infrastructure.

Design principles:
- All transformers are fit on TRAIN ONLY. Statistics learned at fit() time are
  applied verbatim at transform() time (no leakage).
- Transformers return DataFrames (preserving column names) so they compose with
  ColumnTransformer or chain together.
- Nothing here references SalePrice except KFoldTargetEncoder, which receives y
  explicitly in fit().
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ---------------------------------------------------------------------------
# Constants: ordinal value maps (Phase 1 agent B will consume these)
# ---------------------------------------------------------------------------

QUALITY_MAP = {"None": 0, "Po": 1, "Fa": 2, "TA": 3, "Gd": 4, "Ex": 5}

# Columns that follow the Po..Ex quality scale (None = absent).
QUALITY_COLUMNS = [
    "ExterQual", "ExterCond",
    "BsmtQual", "BsmtCond",
    "HeatingQC",
    "KitchenQual",
    "FireplaceQu",
    "GarageQual", "GarageCond",
    "PoolQC",
]

# Other natural ordinals from the data dictionary.
OTHER_ORDINAL_MAPS = {
    "BsmtExposure":  {"None": 0, "No": 1, "Mn": 2, "Av": 3, "Gd": 4},
    "BsmtFinType1":  {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "BsmtFinType2":  {"None": 0, "Unf": 1, "LwQ": 2, "Rec": 3, "BLQ": 4, "ALQ": 5, "GLQ": 6},
    "GarageFinish":  {"None": 0, "Unf": 1, "RFn": 2, "Fin": 3},
    "Functional":    {"Sal": 0, "Sev": 1, "Maj2": 2, "Maj1": 3, "Mod": 4, "Min2": 5, "Min1": 6, "Typ": 7},
    "PavedDrive":    {"N": 0, "P": 1, "Y": 2},
    "LotShape":      {"IR3": 0, "IR2": 1, "IR1": 2, "Reg": 3},
    "LandSlope":     {"Sev": 0, "Mod": 1, "Gtl": 2},
    "CentralAir":    {"N": 0, "Y": 1},
}


# ---------------------------------------------------------------------------
# Cleaning function (verbatim semantics from notebook 03)
# ---------------------------------------------------------------------------

def clean_data(df: pd.DataFrame, lot_frontage_medians: pd.Series | None = None) -> pd.DataFrame:
    """Replace NA-as-meaning-absent with explicit sentinels.

    `lot_frontage_medians` MUST be supplied (precomputed on training data only)
    when applying to a validation/test set, to avoid leakage.
    """
    df = df.copy()

    cols_none_str = [
        "PoolQC", "MiscFeature", "Alley", "Fence",
        "FireplaceQu",
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
    ]
    for col in cols_none_str:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    if "MasVnrType" in df.columns and "MasVnrArea" in df.columns:
        mask_no_veneer = df["MasVnrType"].isna() & (df["MasVnrArea"].fillna(0) == 0)
        mask_missing_type = df["MasVnrType"].isna() & (df["MasVnrArea"].fillna(0) > 0)
        df.loc[mask_no_veneer, "MasVnrType"] = "None"
        if mask_missing_type.any():
            mode_candidates = df.loc[
                df["MasVnrType"].notna() & (df["MasVnrType"] != "None"), "MasVnrType"
            ].mode()
            mode_type = mode_candidates.iloc[0] if not mode_candidates.empty else "BrkFace"
            df.loc[mask_missing_type, "MasVnrType"] = mode_type

    cols_zero = [
        "GarageArea", "GarageCars",
        "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
        "BsmtFullBath", "BsmtHalfBath", "MasVnrArea",
    ]
    for col in cols_zero:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    if "GarageYrBlt" in df.columns and "GarageType" in df.columns and "YearBuilt" in df.columns:
        has_garage = df["GarageType"] != "None"
        missing_year = df["GarageYrBlt"].isna()
        df.loc[has_garage & missing_year, "GarageYrBlt"] = df.loc[has_garage & missing_year, "YearBuilt"]
        df["GarageYrBlt"] = df["GarageYrBlt"].fillna(0)

    if "LotFrontage" in df.columns and "Neighborhood" in df.columns:
        if lot_frontage_medians is None:
            lot_frontage_medians = df.groupby("Neighborhood")["LotFrontage"].median()
        df["LotFrontage"] = df["LotFrontage"].fillna(df["Neighborhood"].map(lot_frontage_medians))
        df["LotFrontage"] = df["LotFrontage"].fillna(lot_frontage_medians.median())

    if "Electrical" in df.columns:
        mode_electrical = df["Electrical"].mode()
        df["Electrical"] = df["Electrical"].fillna(mode_electrical.iloc[0] if not mode_electrical.empty else "SBrkr")

    return df


# ---------------------------------------------------------------------------
# Custom transformers (skeletons-ready; tested via Phase 1 CV harness)
# ---------------------------------------------------------------------------

class NeighborhoodMedianImputer(BaseEstimator, TransformerMixin):
    """LotFrontage imputation by Neighborhood median, fit on train only."""

    def __init__(self, group_col: str = "Neighborhood", target_col: str = "LotFrontage"):
        self.group_col = group_col
        self.target_col = target_col

    def fit(self, X: pd.DataFrame, y=None):
        self.medians_ = X.groupby(self.group_col)[self.target_col].median()
        self.global_median_ = float(self.medians_.median())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        mapped = X[self.group_col].map(self.medians_)
        X[self.target_col] = X[self.target_col].fillna(mapped).fillna(self.global_median_)
        return X


class OrdinalQualityMapper(BaseEstimator, TransformerMixin):
    """Map quality strings (Po..Ex) and other natural ordinals to integers.

    Unknown categories become NaN (so downstream imputer can handle them).
    """

    def __init__(self, quality_columns=None, other_maps=None):
        # Store params verbatim for sklearn clone() compatibility.
        self.quality_columns = quality_columns
        self.other_maps = other_maps

    def _quality_cols(self):
        return QUALITY_COLUMNS if self.quality_columns is None else self.quality_columns

    def _other_maps(self):
        return OTHER_ORDINAL_MAPS if self.other_maps is None else self.other_maps

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self._quality_cols():
            if col in X.columns:
                X[col] = X[col].map(QUALITY_MAP).astype("float64")
        for col, mapping in self._other_maps().items():
            if col in X.columns:
                X[col] = X[col].map(mapping).astype("float64")
        return X


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds derived features known to help on the Ames dataset.

    Flags via the `add_*` constructor switches so Phase 1 agent C can ablate.
    """

    def __init__(
        self,
        add_total_sf: bool = True,
        add_total_bath: bool = True,
        add_ages: bool = True,
        add_porch: bool = True,
        add_has_flags: bool = True,
    ):
        self.add_total_sf = add_total_sf
        self.add_total_bath = add_total_bath
        self.add_ages = add_ages
        self.add_porch = add_porch
        self.add_has_flags = add_has_flags

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if self.add_total_sf and {"TotalBsmtSF", "1stFlrSF", "2ndFlrSF"}.issubset(X.columns):
            X["TotalSF"] = X["TotalBsmtSF"] + X["1stFlrSF"] + X["2ndFlrSF"]
        if self.add_total_bath and {"FullBath", "HalfBath", "BsmtFullBath", "BsmtHalfBath"}.issubset(X.columns):
            X["TotalBath"] = X["FullBath"] + 0.5 * X["HalfBath"] + X["BsmtFullBath"] + 0.5 * X["BsmtHalfBath"]
        if self.add_ages and {"YrSold", "YearBuilt", "YearRemodAdd"}.issubset(X.columns):
            X["HouseAge"] = X["YrSold"] - X["YearBuilt"]
            X["RemodAge"] = X["YrSold"] - X["YearRemodAdd"]
            X["IsRemodeled"] = (X["YearBuilt"] != X["YearRemodAdd"]).astype(int)
        if self.add_porch:
            porch_cols = [c for c in ["WoodDeckSF", "OpenPorchSF", "EnclosedPorch", "3SsnPorch", "ScreenPorch"] if c in X.columns]
            if porch_cols:
                X["TotalPorchSF"] = X[porch_cols].sum(axis=1)
        if self.add_has_flags:
            if "PoolArea" in X.columns:      X["HasPool"]     = (X["PoolArea"] > 0).astype(int)
            if "GarageArea" in X.columns:    X["HasGarage"]   = (X["GarageArea"] > 0).astype(int)
            if "TotalBsmtSF" in X.columns:   X["HasBsmt"]     = (X["TotalBsmtSF"] > 0).astype(int)
            if "Fireplaces" in X.columns:    X["HasFireplace"] = (X["Fireplaces"] > 0).astype(int)
            if "2ndFlrSF" in X.columns:      X["Has2ndFloor"] = (X["2ndFlrSF"] > 0).astype(int)
        return X


class MSSubClassToString(BaseEstimator, TransformerMixin):
    """MSSubClass holds dwelling-type codes; treat as categorical, not numeric."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        if "MSSubClass" in X.columns:
            X["MSSubClass"] = X["MSSubClass"].astype(str)
        return X


class NeighborhoodTierBinner(BaseEstimator, TransformerMixin):
    """Group Neighborhoods into ordinal price tiers fit on training data only.

    Rationale: Ames has 25 Neighborhoods; many have <30 rows. A direct OHE
    explodes the feature space; target encoding helps but smooths heavily.
    A tier feature (low/mid/high/lux) captures the dominant price signal in
    a compact ordinal column that complements OHE-Neighborhood (kept too).

    fit():       computes mean(log1p(SalePrice)) per Neighborhood on training
                 data, then qcut into `n_tiers` bins.
    transform(): adds 'NeighborhoodTier' int column; unseen neighborhoods get
                 the median tier (safe default).
    """

    def __init__(self, group_col: str = "Neighborhood", n_tiers: int = 5,
                 new_col: str = "NeighborhoodTier"):
        self.group_col = group_col
        self.n_tiers = n_tiers
        self.new_col = new_col

    def fit(self, X: pd.DataFrame, y=None):
        if y is None:
            raise ValueError("NeighborhoodTierBinner requires y at fit time.")
        # NOTE: qcut is rank-based, so the scale of y doesn't matter (any
        # monotonic transform yields identical tier assignments). We use y
        # as-received (may already be log-transformed by TransformedTargetRegressor).
        y = pd.Series(y).reset_index(drop=True)
        groups = X[self.group_col].reset_index(drop=True)
        mean_price = pd.DataFrame({"g": groups, "y": y}).groupby("g")["y"].mean()
        try:
            tiers = pd.qcut(mean_price, q=self.n_tiers, labels=False, duplicates="drop")
        except ValueError:
            tiers = pd.cut(mean_price, bins=self.n_tiers, labels=False)
        self.tier_map_ = tiers.astype("int64").to_dict()
        self.default_tier_ = int(np.median(list(self.tier_map_.values())))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X[self.new_col] = (
            X[self.group_col].map(self.tier_map_).fillna(self.default_tier_).astype("int64")
        )
        return X


class KFoldTargetEncoder(BaseEstimator, TransformerMixin):
    """Out-of-fold target encoding to prevent leakage at fit time.

    fit_transform(X, y): returns OOF-encoded training data.
    transform(X):        uses full-train means (computed in fit).
    """

    def __init__(self, columns, n_splits: int = 5, smoothing: float = 10.0, random_state: int = 42):
        # NOTE: must store params exactly as received for sklearn clone() to work.
        self.columns = columns
        self.n_splits = n_splits
        self.smoothing = smoothing
        self.random_state = random_state

    def _cols(self):
        return list(self.columns)

    def _smoothed_mean(self, group_sum, group_count, prior):
        return (group_sum + self.smoothing * prior) / (group_count + self.smoothing)

    def fit(self, X: pd.DataFrame, y=None):
        if y is None:
            raise ValueError("KFoldTargetEncoder requires y at fit time.")
        y = pd.Series(y).reset_index(drop=True)
        self.prior_ = float(y.mean())
        self.mappings_ = {}
        for col in self._cols():
            if col in X.columns:
                grouped = pd.DataFrame({"x": X[col].reset_index(drop=True), "y": y}).groupby("x")["y"]
                self.mappings_[col] = self._smoothed_mean(grouped.sum(), grouped.count(), self.prior_)
        return self

    def fit_transform(self, X: pd.DataFrame, y=None, **fit_params):
        if y is None:
            raise ValueError("KFoldTargetEncoder requires y at fit_transform time.")
        X = X.copy().reset_index(drop=True)
        y = pd.Series(y).reset_index(drop=True)
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for col in self._cols():
            if col not in X.columns:
                continue
            oof = pd.Series(index=X.index, dtype="float64")
            for tr_idx, val_idx in kf.split(X):
                tr_x = X.loc[tr_idx, col]
                tr_y = y.loc[tr_idx]
                grouped = pd.DataFrame({"x": tr_x.reset_index(drop=True), "y": tr_y.reset_index(drop=True)}).groupby("x")["y"]
                prior = float(tr_y.mean())
                fold_map = self._smoothed_mean(grouped.sum(), grouped.count(), prior)
                oof.loc[val_idx] = X.loc[val_idx, col].map(fold_map).fillna(prior).values
            X[col + "_te"] = oof
        # Also fit the full-train mapping for use at transform() time.
        self.fit(X, y)
        return X

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, mapping in self.mappings_.items():
            X[col + "_te"] = X[col].map(mapping).fillna(self.prior_)
        return X


# ---------------------------------------------------------------------------
# Preprocessor builder (Phase 0 baseline: median impute + scale, mode + OHE)
# ---------------------------------------------------------------------------

def build_basic_preprocessor(numeric_features, categorical_features) -> ColumnTransformer:
    """Reproduces the ColumnTransformer used by notebook 03 (explicit column lists)."""
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])


def build_selector_preprocessor() -> ColumnTransformer:
    """Selector-based variant: auto-detects num/cat by dtype at fit time.

    Use when upstream transformers may change column dtypes (e.g. the
    OrdinalQualityMapper converts string quality columns to floats).
    """
    from sklearn.compose import make_column_selector
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("enc", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([
        ("num", num, make_column_selector(dtype_include=np.number)),
        ("cat", cat, make_column_selector(dtype_exclude=np.number)),
    ])


def build_v2_pipeline(estimator) -> Pipeline:
    """Phase 1 winner stack: OrdinalQualityMapper -> FeatureEngineer -> preprocessor -> estimator.

    Empirically beats Phase 0 baseline by ~0.005 RMSLE on Gradient Boosting
    (0.13055 -> 0.12567). Use as the canonical model wrapper from Phase 2+.

    The caller is responsible for wrapping the returned Pipeline with
    TransformedTargetRegressor(log1p / expm1) if log-target training is desired.
    """
    return Pipeline([
        ("ordinal", OrdinalQualityMapper()),
        ("fe", FeatureEngineer()),
        ("preprocessor", build_selector_preprocessor()),
        ("model", estimator),
    ])


def build_v3_pipeline(estimator) -> Pipeline:
    """Phase 2 winner stack: v2 + NeighborhoodTierBinner.

    Empirically beats Phase 1 baseline by ~0.003 RMSLE on Gradient Boosting
    (0.12567 -> 0.12267). Tier binner alone outperformed target-encoding
    Neighborhood (and TE-on-top-of-Tier was strictly worse due to feature
    redundancy + OOF estimation noise).

    Canonical wrapper for Phase 3 (XGBoost/LightGBM tuning) and Phase 4 (DNN).
    """
    return Pipeline([
        ("ordinal", OrdinalQualityMapper()),
        ("fe", FeatureEngineer()),
        ("tier", NeighborhoodTierBinner(n_tiers=5)),
        ("preprocessor", build_selector_preprocessor()),
        ("model", estimator),
    ])
