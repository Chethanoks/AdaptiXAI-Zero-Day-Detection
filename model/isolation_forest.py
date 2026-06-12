"""
Isolation Forest — Primary Anomaly Detection Model.

Why Isolation Forest for Zero-Day Detection?
  * Trained ONLY on normal data — no attack labels needed.
  * Works by isolating data points: anomalies are isolated in fewer random
    splits than normal points because they are "rare and different."
  * Produces an anomaly score between -1 and 1:
      score < threshold  → Anomaly (potential zero-day attack)
      score ≥ threshold  → Normal traffic

Key Parameters:
  n_estimators   : Number of isolation trees (more = more stable scores).
  contamination  : Expected fraction of outliers in training data.
                   We set 'auto' since we train on clean normal data;
                   the model learns its own threshold.
  max_samples    : Subsampling per tree — 'auto' uses min(256, n_samples).
  random_state   : For reproducibility.
"""
import os
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from utils.logger import get_logger

log = get_logger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")
IF_MODEL_PATH = os.path.join(MODEL_DIR, "isolation_forest.pkl")
THRESHOLD_PATH = os.path.join(MODEL_DIR, "if_threshold.txt")


def train_isolation_forest(
    X_train: np.ndarray,
    n_estimators: int = 200,
    contamination: float = 0.05,
    random_state: int = 42,
) -> IsolationForest:
    """
    Fit an Isolation Forest on NORMAL training data only.

    Args:
        X_train       : Feature matrix of NORMAL records.
        n_estimators  : Number of isolation trees.
        contamination : Proportion assumed to be outliers (affects decision_function threshold).
        random_state  : Seed for reproducibility.

    Returns:
        Fitted IsolationForest model.
    """
    log.info(
        "Training Isolation Forest — n_estimators=%d, contamination=%.2f",
        n_estimators,
        contamination,
    )

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        max_samples="auto",
        random_state=random_state,
        n_jobs=-1,      # use all CPU cores
        verbose=0,
    )
    model.fit(X_train)
    log.info("Isolation Forest training complete.")

    # Persist model
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(model, IF_MODEL_PATH)
    log.info("Model saved to %s", IF_MODEL_PATH)

    # Save the threshold used for classification
    # offset_ is the internal threshold on score_samples(); negating gives
    # the decision_function boundary: scores > 0 = normal, < 0 = anomaly
    threshold = float(model.offset_)
    with open(THRESHOLD_PATH, "w") as f:
        f.write(str(threshold))
    log.info("Decision threshold saved: %.6f", threshold)

    return model


def load_isolation_forest() -> IsolationForest:
    """
    Load a previously trained Isolation Forest from disk.

    Returns:
        Fitted IsolationForest model.

    Raises:
        FileNotFoundError if model has not been trained yet.
    """
    if not os.path.exists(IF_MODEL_PATH):
        raise FileNotFoundError(
            f"No trained model found at {IF_MODEL_PATH}. Run train.py first."
        )
    model = joblib.load(IF_MODEL_PATH)
    log.info("Loaded Isolation Forest from %s", IF_MODEL_PATH)
    return model


def predict(model: IsolationForest, X: np.ndarray) -> dict:
    """
    Run anomaly detection on feature matrix X.

    Returns a dict with:
      labels        : np.ndarray of 'Normal' / 'Anomaly' strings
      raw_scores    : np.ndarray, sklearn's decision function scores
                      (higher = more normal, lower = more anomalous)
      anomaly_scores: np.ndarray, mapped to [0, 1] where 1 = very anomalous
      sklearn_labels: np.ndarray of +1 (normal) / -1 (anomaly) from sklearn
    """
    # sklearn predict: +1 = normal, -1 = anomaly
    sklearn_labels = model.predict(X)

    # decision_function: lower score = more anomalous
    raw_scores = model.decision_function(X)

    # Map to intuitive anomaly score [0, 1]: high = suspicious
    # We invert and min-max normalise the decision scores
    inverted = -raw_scores
    min_s, max_s = inverted.min(), inverted.max()
    if max_s - min_s > 0:
        anomaly_scores = (inverted - min_s) / (max_s - min_s)
    else:
        anomaly_scores = inverted

    labels = np.where(sklearn_labels == -1, "Anomaly", "Normal")

    n_anomaly = (sklearn_labels == -1).sum()
    n_normal = (sklearn_labels == 1).sum()
    log.info("Prediction complete — Normal: %d | Anomaly: %d", n_normal, n_anomaly)

    return {
        "labels": labels,
        "raw_scores": raw_scores,
        "anomaly_scores": anomaly_scores,
        "sklearn_labels": sklearn_labels,
    }


if __name__ == "__main__":
    # Quick smoke test
    from preprocessing.data_loader import load_raw_data, split_normal_attack
    from preprocessing.feature_engineering import fit_and_transform, handle_missing

    df = load_raw_data()
    df = handle_missing(df)
    normal, attack = split_normal_attack(df)

    X_train, names, _ = fit_and_transform(normal.sample(5000, random_state=42))
    model = train_isolation_forest(X_train)

    # Test on a mix
    from preprocessing.feature_engineering import transform_only

    sample = attack.sample(100, random_state=1)
    X_test, _ = transform_only(sample)
    result = predict(model, X_test)
    print(result["labels"][:10])
    print("Anomaly scores:", result["anomaly_scores"][:5].round(3))
