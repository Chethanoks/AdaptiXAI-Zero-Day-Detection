"""
LIME Explainer Module — Local Interpretable Model-Agnostic Explanations

Why LIME alongside SHAP?
  SHAP uses global Shapley values — mathematically exact but slow.
  LIME uses local linear approximation — fast, intuitive, different perspective.
  Having BOTH makes your project stand out:
    * They agree  → explanation is rock-solid
    * They differ → shows nuance, great talking point in viva

How LIME works here:
  1. Takes one prediction (the anomalous record)
  2. Creates 1000 slightly perturbed versions of it
  3. Fits a simple linear model on those perturbations
  4. The linear model coefficients = feature importance for THAT record
"""
import os
import warnings
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

from utils.logger import get_logger
log = get_logger(__name__)

PLOT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "app", "static", "plots"
)
os.makedirs(PLOT_DIR, exist_ok=True)


def build_lime_explainer(X_train: np.ndarray, feature_names: list):
    """
    Build a LIME TabularExplainer fitted on training data.

    Args:
        X_train      : Normal training feature matrix (background distribution)
        feature_names: List of feature names

    Returns:
        lime.lime_tabular.LimeTabularExplainer
    """
    try:
        import lime.lime_tabular
    except ImportError:
        log.error("LIME not installed. Run: pip install lime")
        return None

    log.info("Building LIME TabularExplainer …")
    explainer = lime.lime_tabular.LimeTabularExplainer(
        training_data  = X_train,
        feature_names  = feature_names,
        class_names    = ["Normal", "Anomaly"],
        mode           = "classification",
        discretize_continuous = True,
        random_state   = 42,
    )
    log.info("LIME explainer ready.")
    return explainer


def explain_with_lime(lime_explainer, model, X_single: np.ndarray,
                       feature_names: list, num_features: int = 10,
                       filename: str = "lime_explanation.png") -> dict:
    """
    Generate LIME explanation for a single sample.

    Args:
        lime_explainer: Fitted LimeTabularExplainer
        model         : Isolation Forest model
        X_single      : 1D array — single record to explain
        feature_names : List of feature names
        num_features  : Number of top features to show
        filename      : Output plot filename

    Returns:
        dict with feature weights, plot path, and text summary
    """
    if lime_explainer is None:
        return {"error": "LIME not available"}

    if X_single.ndim == 2:
        X_single = X_single.flatten()

    # Wrap model.decision_function as a classification probability
    def predict_proba(X):
        scores = model.decision_function(X)
        # Convert to [normal_prob, anomaly_prob]
        # Lower decision score = more anomalous
        anomaly_prob = 1 / (1 + np.exp(5 * scores))   # sigmoid inversion
        normal_prob  = 1 - anomaly_prob
        return np.column_stack([normal_prob, anomaly_prob])

    log.info("Running LIME explanation (1000 perturbations) …")
    exp = lime_explainer.explain_instance(
        data_row       = X_single,
        predict_fn     = predict_proba,
        num_features   = num_features,
        num_samples    = 1000,
        labels         = (1,),    # explain the "Anomaly" class
    )

    # Extract feature weights for Anomaly class (label=1)
    weights = exp.as_list(label=1)

    # ── Generate LIME bar chart ──────────────────────────────────────────
    feat_labels = [w[0][:30] for w in weights]   # truncate long names
    feat_values = [w[1] for w in weights]
    colors = ["#EF4444" if v > 0 else "#3B82F6" for v in feat_values]

    fig, ax = plt.subplots(figsize=(10, 6))
    y_pos = range(len(feat_labels))
    ax.barh(list(y_pos), feat_values, color=colors, edgecolor="none", height=0.6)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(feat_labels, fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("LIME Weight  (+ve = pushes toward Anomaly, -ve = pushes toward Normal)")
    ax.set_title("LIME Local Explanation — Why Is This Record Anomalous?", fontsize=13, fontweight="bold")

    red_p  = plt.Rectangle((0,0),1,1, fc="#EF4444")
    blue_p = plt.Rectangle((0,0),1,1, fc="#3B82F6")
    ax.legend([red_p, blue_p], ["Anomaly indicator", "Normal indicator"], fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, filename)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    log.info("LIME plot saved → %s", path)

    # ── Human-readable reasons ───────────────────────────────────────────
    reasons = []
    for label, weight in weights:
        if weight > 0:
            strength = "strongly" if weight > 0.1 else "slightly"
            reasons.append(f"{label[:40]} {strength} indicates anomaly (LIME weight: {weight:.3f})")

    return {
        "weights"    : weights,
        "plot_file"  : filename,
        "reasons"    : reasons[:5],
        "top_feature": weights[0][0] if weights else "N/A",
        "top_weight" : weights[0][1] if weights else 0,
    }


def generate_shap_lime_comparison(shap_values: np.ndarray,
                                   lime_weights: list,
                                   feature_names: list,
                                   filename: str = "shap_lime_comparison.png") -> str:
    """
    Side-by-side comparison of SHAP and LIME feature importance.
    This is the KEY differentiator — no reference paper shows both together.

    Args:
        shap_values  : 1D SHAP values for one sample
        lime_weights : LIME weight list from explain_with_lime()
        feature_names: All feature names

    Returns:
        Path to saved comparison plot
    """
    # Get top 10 SHAP features
    sv = np.abs(np.array(shap_values).flatten())
    top_shap_idx = np.argsort(sv)[::-1][:10]
    shap_feats   = [feature_names[i][:20] for i in top_shap_idx]
    shap_vals    = sv[top_shap_idx]

    # Get top 10 LIME features (absolute weights)
    lime_sorted  = sorted(lime_weights, key=lambda x: abs(x[1]), reverse=True)[:10]
    lime_feats   = [l[0][:20] for l in lime_sorted]
    lime_vals    = [abs(l[1]) for l in lime_sorted]

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("white")

    # SHAP side
    ax1 = axes[0]
    shap_colors = ["#EF4444" if v > np.mean(shap_vals) else "#3B82F6" for v in shap_vals]
    ax1.barh(shap_feats[::-1], shap_vals[::-1], color=shap_colors[::-1], edgecolor="none", height=0.6)
    ax1.set_title("SHAP Feature Importance\n(Shapley Values — Game Theory)", fontsize=11, fontweight="bold", color="#1A4FD6")
    ax1.set_xlabel("Mean |SHAP Value|")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.axvline(np.mean(shap_vals), color="gray", linestyle="--", lw=0.8)

    # LIME side
    ax2 = axes[1]
    lime_colors = ["#EF4444" if v > np.mean(lime_vals) else "#F59E0B" for v in lime_vals]
    ax2.barh(lime_feats[::-1], lime_vals[::-1], color=lime_colors[::-1], edgecolor="none", height=0.6)
    ax2.set_title("LIME Feature Importance\n(Local Linear Approximation)", fontsize=11, fontweight="bold", color="#D97706")
    ax2.set_xlabel("|LIME Weight|")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.axvline(np.mean(lime_vals), color="gray", linestyle="--", lw=0.8)

    plt.suptitle("SHAP vs LIME — Dual XAI Comparison for Zero-Day Anomaly Explanation",
                 fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()

    path = os.path.join(PLOT_DIR, filename)
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    log.info("SHAP vs LIME comparison saved → %s", path)
    return path
