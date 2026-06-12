"""
utils/metrics.py — Evaluation Metrics for Anomaly Detection

Since we train without labels, we evaluate using:
  * Confusion matrix (when true labels are available)
  * Precision, Recall, F1 for anomaly class
  * ROC-AUC score
  * Detection rate at different thresholds

These metrics are used in the training report and Flask dashboard.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_auc_score,
    roc_curve,
)
import os

from utils.logger import get_logger

log = get_logger(__name__)

PLOT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "app", "static", "plots"
)
os.makedirs(PLOT_DIR, exist_ok=True)


def evaluate(y_true_binary: np.ndarray, y_pred_labels: np.ndarray,
             anomaly_scores: np.ndarray) -> dict:
    """
    Compute evaluation metrics.

    Args:
        y_true_binary : Ground truth — 1 for anomaly, 0 for normal.
        y_pred_labels : Model predictions — 'Anomaly' or 'Normal' strings.
        anomaly_scores: Continuous anomaly score [0, 1].

    Returns:
        dict with precision, recall, f1, auc, confusion_matrix.
    """
    # Convert string labels to binary
    y_pred_binary = (y_pred_labels == "Anomaly").astype(int)

    cm = confusion_matrix(y_true_binary, y_pred_binary)
    # labels=[0,1] ensures both classes appear even if one is absent in predictions
    report = classification_report(
        y_true_binary, y_pred_binary,
        labels=[0, 1],
        target_names=["Normal", "Anomaly"],
        output_dict=True,
        zero_division=0,
    )

    try:
        auc = roc_auc_score(y_true_binary, anomaly_scores)
    except ValueError:
        auc = None

    metrics = {
        "confusion_matrix": cm.tolist(),
        "precision": report["Anomaly"]["precision"],
        "recall": report["Anomaly"]["recall"],
        "f1": report["Anomaly"]["f1-score"],
        "accuracy": report["accuracy"],
        "auc": auc,
    }

    log.info(
        "Metrics — Precision: %.3f | Recall: %.3f | F1: %.3f | AUC: %s",
        metrics["precision"], metrics["recall"], metrics["f1"],
        f"{auc:.3f}" if auc else "N/A"
    )
    return metrics


def plot_roc_curve(y_true: np.ndarray, anomaly_scores: np.ndarray,
                   filename: str = "roc_curve.png") -> str:
    """
    Plot and save ROC curve.

    Returns path to saved image.
    """
    try:
        fpr, tpr, _ = roc_curve(y_true, anomaly_scores)
        auc = roc_auc_score(y_true, anomaly_scores)
    except ValueError as e:
        log.warning("Could not plot ROC curve: %s", e)
        return None

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="#1a4fd6", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    ax.fill_between(fpr, tpr, alpha=0.08, color="#1a4fd6")
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve — Isolation Forest Zero-Day Detector", fontsize=13)
    ax.legend(fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, filename)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    log.info("ROC curve saved → %s", path)
    return path


def plot_score_histogram(anomaly_scores: np.ndarray, labels: np.ndarray,
                          filename: str = "score_histogram.png") -> str:
    """
    Histogram of anomaly scores, colour-coded by true label.
    Helps visualise how well the model separates normal from anomalous.
    """
    fig, ax = plt.subplots(figsize=(8, 4))

    is_anomaly = labels == "Anomaly"
    ax.hist(anomaly_scores[~is_anomaly], bins=40, alpha=0.6,
            color="#22c55e", label="Normal", edgecolor="white", linewidth=0.4)
    ax.hist(anomaly_scores[is_anomaly], bins=40, alpha=0.6,
            color="#ef4444", label="Anomaly", edgecolor="white", linewidth=0.4)

    ax.set_xlabel("Anomaly Score", fontsize=11)
    ax.set_ylabel("Count", fontsize=11)
    ax.set_title("Anomaly Score Distribution — Normal vs Attack Traffic", fontsize=13)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, filename)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    log.info("Score histogram saved → %s", path)
    return path
