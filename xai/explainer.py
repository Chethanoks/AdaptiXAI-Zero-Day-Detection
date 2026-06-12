"""
Explainable AI (XAI) Module — SHAP-based Explanations.

Why SHAP?
  SHAP (SHapley Additive exPlanations) is grounded in cooperative game theory.
  It assigns each feature a "Shapley value" representing its CONTRIBUTION to
  the model's output for a specific prediction.

  Advantages:
    * Model-agnostic (works with Isolation Forest, Autoencoder, or any sklearn model).
    * Locally consistent — each explanation is specific to one prediction.
    * Human-readable — tells you WHICH feature pushed the score UP or DOWN.

How it works here:
  1. We wrap the Isolation Forest's decision_function as a callable.
  2. SHAP's KernelExplainer estimates Shapley values by sampling feature coalitions.
  3. We generate:
       - Summary plot  : overall feature importance across all test samples.
       - Bar chart     : mean absolute SHAP values per feature.
       - Waterfall plot: single-prediction breakdown (why THIS sample is anomalous).
       - Human-readable text explanation.
"""
import os
import re
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend — must be set before pyplot import
import matplotlib.pyplot as plt
import shap

from utils.logger import get_logger

log = get_logger(__name__)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Directory for saving generated plots
PLOT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "app", "static", "plots"
)
os.makedirs(PLOT_DIR, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
# Explainer setup
# ─────────────────────────────────────────────────────────────────────────────

def build_explainer(model, X_background: np.ndarray, feature_names: list):
    """
    Build a SHAP KernelExplainer around the Isolation Forest.

    We use KernelExplainer because it is model-agnostic, making it compatible
    with both Isolation Forest and Autoencoder without extra wrappers.

    Args:
        model          : Fitted sklearn model with a predict / decision_function.
        X_background   : A small background dataset (subset of training data).
                         100–200 samples is typically sufficient.
        feature_names  : List of feature names (for axis labels).

    Returns:
        shap.KernelExplainer instance.
    """
    log.info("Building SHAP KernelExplainer with background size=%d", len(X_background))

    def model_predict(X):
        """
        Wraps decision_function: lower raw score = more anomalous.
        We negate so higher SHAP value = more anomalous (intuitive direction).
        """
        return -model.decision_function(X)

    # Summarise background into 50 representative samples to speed up computation
    background = shap.kmeans(X_background, 50)

    explainer = shap.KernelExplainer(model_predict, background)
    log.info("SHAP explainer ready.")
    return explainer


# ─────────────────────────────────────────────────────────────────────────────
# SHAP value computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_shap_values(explainer, X: np.ndarray, n_samples: int = 100):
    """
    Compute SHAP values for up to n_samples rows of X.

    Args:
        explainer : SHAP KernelExplainer.
        X         : Feature matrix.
        n_samples : Cap computation to this many samples (SHAP is slow for large N).

    Returns:
        shap_values : np.ndarray, shape (n_samples, n_features)
        X_sample    : np.ndarray, the rows that were explained
    """
    sample_size = min(n_samples, len(X))
    X_sample = X[:sample_size]

    log.info("Computing SHAP values for %d samples …", sample_size)
    shap_values = explainer.shap_values(X_sample, silent=True)
    log.info("SHAP computation complete. Shape: %s", np.array(shap_values).shape)

    return np.array(shap_values), X_sample


# ─────────────────────────────────────────────────────────────────────────────
# Plot generation
# ─────────────────────────────────────────────────────────────────────────────

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.family": "DejaVu Sans",
    "font.size": 11,
}


def generate_summary_plot(shap_values, X_sample, feature_names: list,
                           filename: str = "shap_summary.png") -> str:
    """
    SHAP summary (beeswarm) plot — shows distribution of SHAP values per feature.
    High positive SHAP value = feature pushed prediction toward 'Anomaly'.

    Returns:
        Full path to saved image.
    """
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 7))
        shap.summary_plot(
            shap_values,
            X_sample,
            feature_names=feature_names,
            show=False,
            max_display=15,
            plot_type="dot",
            color_bar_label="Feature value (normalised)",
        )
        plt.title("SHAP Feature Impact — Zero-Day Detection", fontsize=14, pad=12)
        plt.tight_layout()
        path = os.path.join(PLOT_DIR, filename)
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close()

    log.info("Summary plot saved → %s", path)
    return path


def generate_bar_plot(shap_values, feature_names: list,
                      filename: str = "shap_bar.png") -> str:
    """
    Mean absolute SHAP bar chart — clean feature importance ranking.

    Returns:
        Full path to saved image.
    """
    mean_abs = np.abs(shap_values).mean(axis=0)
    indices = np.argsort(mean_abs)[::-1][:15]   # top 15

    top_names = [feature_names[i] for i in indices]
    top_vals = mean_abs[indices]

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 6))
        colors = ["#E24B4A" if v > top_vals.mean() else "#378ADD" for v in top_vals]
        bars = ax.barh(top_names[::-1], top_vals[::-1], color=colors[::-1], edgecolor="none")

        # Value annotations
        for bar, val in zip(bars, top_vals[::-1]):
            ax.text(
                val + 0.002, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="left", fontsize=9,
            )

        ax.set_xlabel("Mean |SHAP value|  (contribution to anomaly score)", fontsize=11)
        ax.set_title("Top Features Driving Anomaly Detection", fontsize=14, pad=10)
        ax.axvline(top_vals.mean(), color="gray", linestyle="--", linewidth=0.8,
                   label="Mean importance")
        ax.legend(fontsize=9)
        plt.tight_layout()
        path = os.path.join(PLOT_DIR, filename)
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close()

    log.info("Bar plot saved → %s", path)
    return path


def generate_waterfall_plot(explainer, X_single: np.ndarray, feature_names: list,
                             filename: str = "shap_waterfall.png") -> str:
    """
    Waterfall plot for ONE prediction — shows how each feature pushed the
    anomaly score up or down from the baseline.

    Args:
        X_single : 1D or 2D array of a single sample, shape (n_features,) or (1, n_features).

    Returns:
        Full path to saved image.
    """
    if X_single.ndim == 1:
        X_single = X_single.reshape(1, -1)

    sv = explainer.shap_values(X_single, silent=True)
    sv = np.array(sv).flatten()

    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(10, 6))

        # Manual waterfall construction (avoids version compatibility issues)
        sorted_idx = np.argsort(np.abs(sv))[::-1][:12]
        names = [feature_names[i] for i in sorted_idx]
        vals = sv[sorted_idx]

        colors = ["#E24B4A" if v > 0 else "#378ADD" for v in vals]
        ax.barh(names[::-1], vals[::-1], color=colors[::-1], edgecolor="none")
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP value  (+ve = more anomalous, -ve = more normal)", fontsize=10)
        ax.set_title("Single-Prediction Explanation — Why Is This an Anomaly?",
                     fontsize=13, pad=10)
        plt.tight_layout()
        path = os.path.join(PLOT_DIR, filename)
        plt.savefig(path, dpi=120, bbox_inches="tight")
        plt.close()

    log.info("Waterfall plot saved → %s", path)
    return path


# ─────────────────────────────────────────────────────────────────────────────
# Human-readable explanation
# ─────────────────────────────────────────────────────────────────────────────

# Maps technical KDD feature names to human-friendly descriptions
FEATURE_DESCRIPTIONS = {
    "duration":               "Connection duration",
    "src_bytes":              "Bytes sent from source",
    "dst_bytes":              "Bytes sent from destination",
    "wrong_fragment":         "Malformed IP fragments",
    "urgent":                 "Urgent TCP packets",
    "hot":                    "Number of 'hot' indicators",
    "num_failed_logins":      "Failed login attempts",
    "num_compromised":        "Compromised conditions detected",
    "root_shell":             "Root shell obtained",
    "num_root":               "Root-level operations",
    "num_file_creations":     "Files created by connection",
    "count":                  "Connections to same host (last 2s)",
    "srv_count":              "Connections to same service (last 2s)",
    "serror_rate":            "SYN error rate",
    "rerror_rate":            "REJ error rate",
    "same_srv_rate":          "Same-service connection rate",
    "diff_srv_rate":          "Different-service connection rate",
    "dst_host_count":         "Connections to destination host",
    "dst_host_srv_count":     "Connections to same service on dest host",
    "dst_host_serror_rate":   "SYN error rate at destination host",
    "dst_host_rerror_rate":   "REJ error rate at destination host",
    "logged_in":              "Login status",
    "land":                   "Source = destination (loopback attack)",
    "protocol_type":          "Protocol type",
    "service":                "Network service",
    "flag":                   "Connection status flag",
}


def _friendly_name(raw: str) -> str:
    """Return a human-friendly version of a feature name."""
    # Handle one-hot encoded names like 'protocol_type_tcp'
    base = raw.split("_x0_")[0] if "_x0_" in raw else raw
    for key, desc in FEATURE_DESCRIPTIONS.items():
        if base.startswith(key):
            suffix = base[len(key):]
            return f"{desc}{' (' + suffix.strip('_') + ')' if suffix else ''}"
    return raw.replace("_", " ").title()


def generate_text_explanation(
    shap_values_single: np.ndarray,
    feature_names: list,
    anomaly_score: float,
    label: str,
    top_n: int = 5,
) -> dict:
    """
    Convert SHAP values into a human-readable explanation.

    Args:
        shap_values_single : 1D array of SHAP values for ONE sample.
        feature_names      : List of feature names.
        anomaly_score      : Normalised anomaly score [0, 1].
        label              : 'Normal' or 'Anomaly'.
        top_n              : Number of top contributing features to list.

    Returns:
        dict with 'verdict', 'score', 'reason_list', 'full_text'.
    """
    sv = np.array(shap_values_single).flatten()

    # Top features with POSITIVE SHAP = pushed toward anomaly
    # Top features with NEGATIVE SHAP = pushed toward normal
    sorted_idx = np.argsort(sv)[::-1]  # highest SHAP first

    pushing_anomaly = [
        (feature_names[i], sv[i]) for i in sorted_idx if sv[i] > 0
    ][:top_n]

    pushing_normal = [
        (feature_names[i], sv[i]) for i in sorted_idx if sv[i] < 0
    ][-top_n:]

    # Build human-readable reason list
    reasons = []
    for name, val in pushing_anomaly:
        friendly = _friendly_name(name)
        strength = "strongly" if abs(val) > 0.05 else "slightly"
        reasons.append(f"{friendly} {strength} indicates anomalous behavior")

    if label == "Normal" and not reasons:
        reasons = ["All features within expected normal range"]

    score_pct = round(anomaly_score * 100, 1)

    if label == "Anomaly":
        verdict = f"⚠️ ANOMALY DETECTED — Anomaly Score: {score_pct}%"
        risk_level = "HIGH" if score_pct > 70 else "MEDIUM"
    else:
        verdict = f"✅ NORMAL TRAFFIC — Anomaly Score: {score_pct}%"
        risk_level = "LOW"

    return {
        "verdict": verdict,
        "label": label,
        "score": anomaly_score,
        "score_pct": score_pct,
        "risk_level": risk_level,
        "reason_list": reasons,
        "pushing_anomaly": pushing_anomaly,
        "pushing_normal": pushing_normal,
    }
