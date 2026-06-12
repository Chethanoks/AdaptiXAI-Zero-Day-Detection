"""
Autoencoder — Optional Bonus Anomaly Detection Model.

Concept:
  An autoencoder is a neural network trained to COMPRESS and then
  RECONSTRUCT its input. When trained only on normal data:
    * Normal inputs → low reconstruction error (model knows the pattern)
    * Attack inputs → high reconstruction error (model has never seen this)

  Reconstruction error > threshold  →  Anomaly (potential zero-day attack)

This implementation uses only NumPy/sklearn (no PyTorch or TensorFlow)
so there are zero extra installation requirements.

Architecture:
  Input → [64] → [32] → [16] → [32] → [64] → Output
  (Encoder compresses, Decoder reconstructs)
"""
import os
import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor

from utils.logger import get_logger

log = get_logger(__name__)

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model")
AE_MODEL_PATH = os.path.join(MODEL_DIR, "autoencoder.pkl")
AE_THRESHOLD_PATH = os.path.join(MODEL_DIR, "ae_threshold.txt")


def train_autoencoder(
    X_train: np.ndarray,
    hidden_layer_sizes: tuple = (64, 32, 16, 32, 64),
    epochs: int = 100,
    random_state: int = 42,
) -> MLPRegressor:
    """
    Train a symmetric autoencoder using sklearn's MLPRegressor.

    Input = Output (the network learns to reproduce its input).
    Error signal = MSE between input and reconstruction.

    Args:
        X_train            : Feature matrix of NORMAL records.
        hidden_layer_sizes : Layer sizes for encoder + decoder.
        epochs             : Maximum training iterations.
        random_state       : Seed for reproducibility.

    Returns:
        Fitted MLPRegressor acting as autoencoder.
    """
    log.info(
        "Training Autoencoder — layers=%s, max_iter=%d",
        hidden_layer_sizes,
        epochs,
    )

    ae = MLPRegressor(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        solver="adam",
        max_iter=epochs,
        random_state=random_state,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
        verbose=False,
    )

    # Target = input (self-supervised reconstruction)
    ae.fit(X_train, X_train)
    log.info("Autoencoder training complete. Loss: %.6f", ae.loss_)

    # Compute reconstruction error on training data → set threshold
    X_reconstructed = ae.predict(X_train)
    mse_errors = np.mean((X_train - X_reconstructed) ** 2, axis=1)

    # Threshold = mean + 2 standard deviations of reconstruction error
    # Points beyond this are considered anomalies
    threshold = float(np.mean(mse_errors) + 2 * np.std(mse_errors))
    log.info("Reconstruction error threshold set to %.6f", threshold)

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(ae, AE_MODEL_PATH)
    with open(AE_THRESHOLD_PATH, "w") as f:
        f.write(str(threshold))
    log.info("Autoencoder saved to %s", AE_MODEL_PATH)

    return ae, threshold


def load_autoencoder():
    """Load trained autoencoder and its threshold from disk."""
    if not os.path.exists(AE_MODEL_PATH):
        raise FileNotFoundError(
            f"Autoencoder not found at {AE_MODEL_PATH}. Run train.py first."
        )
    ae = joblib.load(AE_MODEL_PATH)
    with open(AE_THRESHOLD_PATH) as f:
        threshold = float(f.read().strip())
    log.info("Loaded autoencoder. Threshold: %.6f", threshold)
    return ae, threshold


def predict_autoencoder(ae: MLPRegressor, X: np.ndarray, threshold: float) -> dict:
    """
    Predict anomalies using reconstruction error.

    Args:
        ae        : Fitted autoencoder model.
        X         : Feature matrix.
        threshold : Error above which a sample is flagged as anomaly.

    Returns:
        dict with labels, mse_errors, anomaly_scores.
    """
    X_reconstructed = ae.predict(X)
    mse_errors = np.mean((X - X_reconstructed) ** 2, axis=1)

    # Anomaly score in [0, 1]
    max_err = max(mse_errors.max(), threshold)
    anomaly_scores = np.clip(mse_errors / max_err, 0, 1)

    labels = np.where(mse_errors > threshold, "Anomaly", "Normal")
    sklearn_labels = np.where(mse_errors > threshold, -1, 1)

    n_anomaly = (labels == "Anomaly").sum()
    log.info("Autoencoder prediction — Anomaly: %d / %d", n_anomaly, len(labels))

    return {
        "labels": labels,
        "mse_errors": mse_errors,
        "anomaly_scores": anomaly_scores,
        "sklearn_labels": sklearn_labels,
        "threshold": threshold,
    }
