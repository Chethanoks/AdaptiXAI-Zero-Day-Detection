"""
utils/threshold_tuner.py — Anomaly Score Threshold Tuner

The Isolation Forest's contamination parameter sets a fixed threshold at
training time. In practice, you may want to tune this threshold on a
small labelled validation set to maximise F1 or minimise false positives.

This utility:
  1. Sweeps thresholds from 0 to 1 on the anomaly score.
  2. Computes Precision / Recall / F1 at each threshold.
  3. Picks the threshold that maximises F1 (or a custom metric).
  4. Plots the Precision-Recall-F1 vs threshold curve.

Usage:
  python utils/threshold_tuner.py
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

from utils.logger import get_logger

log = get_logger(__name__)

PLOT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "app", "static", "plots"
)
os.makedirs(PLOT_DIR, exist_ok=True)


def tune_threshold(
    y_true: np.ndarray,
    anomaly_scores: np.ndarray,
    metric: str = "f1",
    thresholds: np.ndarray = None,
) -> dict:
    """
    Find the optimal decision threshold by sweeping over anomaly scores.

    Args:
        y_true         : Binary ground truth (1 = anomaly, 0 = normal).
        anomaly_scores : Continuous scores in [0, 1].
        metric         : Optimisation target — 'f1', 'precision', 'recall'.
        thresholds     : Array of thresholds to evaluate. Defaults to 100 steps.

    Returns:
        dict with best_threshold, best_score, and per-threshold arrays.
    """
    if thresholds is None:
        thresholds = np.linspace(0, 1, 100)

    precisions, recalls, f1s = [], [], []

    for t in thresholds:
        y_pred = (anomaly_scores >= t).astype(int)
        tp = ((y_pred == 1) & (y_true == 1)).sum()
        fp = ((y_pred == 1) & (y_true == 0)).sum()
        fn = ((y_pred == 0) & (y_true == 1)).sum()

        prec = tp / (tp + fp + 1e-9)
        rec  = tp / (tp + fn + 1e-9)
        f1   = 2 * prec * rec / (prec + rec + 1e-9)

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)

    precisions = np.array(precisions)
    recalls    = np.array(recalls)
    f1s        = np.array(f1s)

    target = {"f1": f1s, "precision": precisions, "recall": recalls}[metric]
    best_idx = int(np.argmax(target))
    best_threshold = float(thresholds[best_idx])
    best_score = float(target[best_idx])

    log.info(
        "Best threshold (max %s=%.4f) → threshold=%.4f",
        metric, best_score, best_threshold
    )

    return {
        "best_threshold": best_threshold,
        "best_score": best_score,
        "metric": metric,
        "thresholds": thresholds,
        "precisions": precisions,
        "recalls": recalls,
        "f1s": f1s,
    }


def plot_threshold_curve(tuning_result: dict,
                          filename: str = "threshold_curve.png") -> str:
    """
    Plot Precision / Recall / F1 vs threshold and save to disk.

    Returns path to saved image.
    """
    t  = tuning_result["thresholds"]
    p  = tuning_result["precisions"]
    r  = tuning_result["recalls"]
    f1 = tuning_result["f1s"]
    bt = tuning_result["best_threshold"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(t, p,  label="Precision", color="#1a4fd6", lw=2)
    ax.plot(t, r,  label="Recall",    color="#22c55e", lw=2)
    ax.plot(t, f1, label="F1 Score",  color="#ef4444", lw=2)
    ax.axvline(bt, color="gray", linestyle="--", lw=1.2,
               label=f"Best threshold ({bt:.3f})")

    ax.set_xlabel("Anomaly Score Threshold", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_title("Precision / Recall / F1 vs Decision Threshold", fontsize=13)
    ax.legend(fontsize=10)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.05)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, filename)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    log.info("Threshold curve saved → %s", path)
    return path


if __name__ == "__main__":
    # Demo: simulate scores and run tuner
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, size=500)
    # Simulate scores that are higher for true anomalies
    scores = np.where(y_true == 1,
                      rng.beta(5, 2, size=500),
                      rng.beta(2, 5, size=500))

    result = tune_threshold(y_true, scores, metric="f1")
    plot_threshold_curve(result)

    print(f"Best threshold : {result['best_threshold']:.4f}")
    print(f"Best F1        : {result['best_score']:.4f}")
    print("Curve saved to app/static/plots/threshold_curve.png")
