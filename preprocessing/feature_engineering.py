"""
Feature engineering pipeline for KDD Cup 99 data.

Steps:
  1. Drop constant / near-constant columns (no information).
  2. One-hot encode the three categorical features:
       protocol_type  (tcp / udp / icmp)
       service        (http, ftp, smtp, …)
       flag           (SF, S0, REJ, …)
  3. Standard-scale all numeric features (mean=0, std=1).
  4. Save encoder + scaler to disk so predict.py uses identical transforms.

Why Standard Scaling?
  Isolation Forest partitions the feature space by random cuts. Features on
  very different scales can dominate the splits. Scaling puts every feature
  on equal footing and makes SHAP values more interpretable.
"""
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from utils.logger import get_logger

log = get_logger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")

# The three categorical columns in KDD Cup 99
CAT_COLS = ["protocol_type", "service", "flag"]

# Columns we always drop (label is the target, not a feature)
DROP_COLS = ["label"]


def build_preprocessor(df: pd.DataFrame):
    """
    Fit a ColumnTransformer on the provided DataFrame.

    The transformer:
      * One-hot encodes categorical columns (drop='first' avoids dummy trap).
      * Standard-scales all numeric columns.

    Args:
        df: Raw DataFrame (must include feature columns, NOT 'label').

    Returns:
        fitted ColumnTransformer
    """
    # Identify numeric columns (everything that isn't categorical or dropped)
    num_cols = [
        c for c in df.columns
        if c not in CAT_COLS and c not in DROP_COLS
    ]

    log.info("Numeric features  : %d", len(num_cols))
    log.info("Categorical features: %s", CAT_COLS)

    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore", drop="first", sparse_output=False
    )
    numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, CAT_COLS),
        ],
        remainder="drop",  # silently drop any unexpected columns
    )
    return preprocessor, num_cols


def fit_and_transform(df: pd.DataFrame):
    """
    Fit the preprocessor on df and return the transformed array + feature names.

    Args:
        df: DataFrame including feature columns (label already removed or kept — handled here).

    Returns:
        X_transformed : np.ndarray, shape (n_samples, n_features)
        feature_names : list[str]
        preprocessor  : fitted ColumnTransformer (also saved to disk)
    """
    os.makedirs(MODEL_DIR, exist_ok=True)

    # Remove the label column if present
    df_features = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # Build and fit preprocessor
    preprocessor, num_cols = build_preprocessor(df_features)
    preprocessor.fit(df_features)

    X_transformed = preprocessor.transform(df_features)

    # Recover feature names after one-hot encoding
    cat_feature_names = (
        preprocessor.named_transformers_["cat"]
        .get_feature_names_out(CAT_COLS)
        .tolist()
    )
    feature_names = num_cols + cat_feature_names

    log.info("Total features after encoding: %d", len(feature_names))
    log.info("Transformed shape: %s", X_transformed.shape)

    # Persist preprocessor for inference
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    log.info("Preprocessor saved to %s", PREPROCESSOR_PATH)

    return X_transformed, feature_names, preprocessor


def transform_only(df: pd.DataFrame):
    """
    Apply a previously fitted preprocessor to new data (inference time).

    Args:
        df: Raw DataFrame (may or may not contain 'label' column).

    Returns:
        X_transformed : np.ndarray
        feature_names : list[str]
    """
    if not os.path.exists(PREPROCESSOR_PATH):
        raise FileNotFoundError(
            f"Preprocessor not found at {PREPROCESSOR_PATH}. "
            "Run train.py first."
        )

    preprocessor = joblib.load(PREPROCESSOR_PATH)
    df_features = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    X_transformed = preprocessor.transform(df_features)

    cat_feature_names = (
        preprocessor.named_transformers_["cat"]
        .get_feature_names_out(CAT_COLS)
        .tolist()
    )
    num_cols = [
        c for c in df_features.columns if c not in CAT_COLS
    ]
    feature_names = num_cols + cat_feature_names

    return X_transformed, feature_names


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values:
      * Numeric columns → median (robust to outliers / skew).
      * Categorical columns → mode (most frequent value).

    Args:
        df: Raw DataFrame.

    Returns:
        DataFrame with no missing values.
    """
    before = df.isnull().sum().sum()
    if before == 0:
        log.info("No missing values detected.")
        return df

    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include="object").columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    after = df.isnull().sum().sum()
    log.info("Missing values: %d → %d (filled)", before, after)
    return df


if __name__ == "__main__":
    from preprocessing.data_loader import load_raw_data, split_normal_attack

    df = load_raw_data()
    df = handle_missing(df)
    normal, _ = split_normal_attack(df)

    X, names, prep = fit_and_transform(normal)
    print(f"Feature count: {len(names)}")
    print(f"X shape      : {X.shape}")
    print("First 5 feature names:", names[:5])
