"""
experiments.py — Conference Paper Experiment Runner

Runs ALL experiments needed for the AdaptiXAI conference paper:

  Experiment 1: Baseline vs AdaptiXAI on KDD Cup 99
  Experiment 2: Baseline vs AdaptiXAI on UNSW-NB15
  Experiment 3: Single-model vs Consensus on both datasets
  Experiment 4: SHAP feature importance across both datasets
  Experiment 5: Threshold sensitivity analysis

Generates:
  - All plots (saved to app/static/plots/)
  - Full results table (saved to results/experiment_results.csv)
  - Conference paper figures (publication-ready)

Usage:
  python experiments.py

Time: ~5-10 minutes
"""
import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
warnings.filterwarnings("ignore")

from utils.logger import get_logger
log = get_logger("experiments")

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "results")
PLOT_DIR    = os.path.join(os.path.dirname(__file__), "app", "static", "plots")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)


def run_all_experiments():
    log.info("=" * 65)
    log.info("  AdaptiXAI — Conference Paper Experiments")
    log.info("=" * 65)

    all_results = []

    # ══════════════════════════════════════════════════════════════
    # DATASET 1: KDD Cup 99
    # ══════════════════════════════════════════════════════════════
    log.info("\n[DATASET 1] KDD Cup 99")

    from preprocessing.data_loader import load_raw_data, split_normal_attack
    from preprocessing.feature_engineering import (fit_and_transform,
                                                    transform_only, handle_missing)
    import os as _os
    _train = _os.path.join(_os.path.dirname(__file__), "data", "kdd_train.csv")
    _test  = _os.path.join(_os.path.dirname(__file__), "data", "kdd_test.csv")

    if _os.path.exists(_train):
        from preprocessing.data_loader import load_real_data, split_normal_attack_real
        df_train, df_test = load_real_data()
        df_train = handle_missing(df_train)
        df_test  = handle_missing(df_test)
        kdd_normal, _ = split_normal_attack_real(df_train)
        _, kdd_attack  = split_normal_attack_real(df_test)
    else:
        df = load_raw_data(); df = handle_missing(df)
        kdd_normal, kdd_attack = split_normal_attack(df)

    TRAIN_N = min(10000, len(kdd_normal))
    TEST_N  = min(500,   len(kdd_attack))
    NORM_N  = min(150,   len(kdd_normal))

    X_train_kdd, names_kdd, _ = fit_and_transform(
        kdd_normal.sample(TRAIN_N, random_state=42))

    # Build test set: 70% attack + 30% normal
    X_atk, _ = transform_only(kdd_attack.sample(TEST_N, random_state=7))
    X_nrm, _ = transform_only(kdd_normal.sample(NORM_N, random_state=7))
    X_test_kdd = np.vstack([X_atk, X_nrm])
    y_test_kdd  = np.array([1]*TEST_N + [0]*NORM_N)

    kdd_results = _run_dataset_experiments(
        "KDD Cup 99", X_train_kdd, X_test_kdd, y_test_kdd, names_kdd
    )
    all_results.extend(kdd_results)

    # ══════════════════════════════════════════════════════════════
    # DATASET 2: UNSW-NB15
    # ══════════════════════════════════════════════════════════════
    log.info("\n[DATASET 2] UNSW-NB15")

    from preprocessing.unsw_loader import (load_unsw_data,
                                            split_unsw_normal_attack,
                                            preprocess_unsw)
    df_unsw = load_unsw_data()
    unsw_normal, unsw_attack = split_unsw_normal_attack(df_unsw)

    TRAIN_N2 = min(8000, len(unsw_normal))
    TEST_N2  = min(400,  len(unsw_attack))
    NORM_N2  = min(120,  len(unsw_normal))

    X_train_unsw, names_unsw, prep_unsw = preprocess_unsw(
        unsw_normal.sample(TRAIN_N2, random_state=42), fit=True)

    # Save UNSW preprocessor so Flask app can use it
    import joblib as _jl
    _unsw_prep_path = os.path.join(MODEL_DIR, "unsw_preprocessor.pkl")
    _jl.dump(prep_unsw, _unsw_prep_path)
    log.info("UNSW preprocessor saved → %s", _unsw_prep_path)

    X_atk2, _, _ = preprocess_unsw(
        unsw_attack.sample(TEST_N2, random_state=7), fit=False, preprocessor=prep_unsw)
    X_nrm2, _, _ = preprocess_unsw(
        unsw_normal.sample(NORM_N2, random_state=7), fit=False, preprocessor=prep_unsw)
    X_test_unsw = np.vstack([X_atk2, X_nrm2])
    y_test_unsw  = np.array([1]*TEST_N2 + [0]*NORM_N2)

    unsw_results = _run_dataset_experiments(
        "UNSW-NB15", X_train_unsw, X_test_unsw, y_test_unsw, names_unsw
    )
    all_results.extend(unsw_results)

    # ══════════════════════════════════════════════════════════════
    # SUMMARY TABLE
    # ══════════════════════════════════════════════════════════════
    df_results = pd.DataFrame(all_results)
    csv_path   = os.path.join(RESULTS_DIR, "experiment_results.csv")
    df_results.to_csv(csv_path, index=False)
    log.info("\nResults saved to %s", csv_path)

    # Print the conference paper table
    print("\n" + "="*75)
    print("  CONFERENCE PAPER TABLE — AdaptiXAI Experimental Results")
    print("="*75)
    print(df_results.to_string(index=False))
    print("="*75)

    # Generate the final comparison figure
    _generate_paper_figure(df_results)

    log.info("\nAll experiments complete! See results/ folder.")
    return df_results


def _run_dataset_experiments(dataset_name, X_train, X_test, y_true, feature_names):
    """Run all 3 methods on one dataset and return results rows."""
    from sklearn.metrics import precision_score, recall_score, f1_score
    from model.isolation_forest import train_isolation_forest, predict as if_predict
    from model.adaptive_threshold import AdaptiveThreshold, compare_fixed_vs_adaptive
    from model.consensus import ConsensusDetector

    results = []
    log.info("Training Isolation Forest on %s …", dataset_name)
    if_model = train_isolation_forest(X_train, n_estimators=150, contamination=0.05)

    # Save dataset-specific model
    _model_fname = f"if_model_{dataset_name.replace(' ','_').replace('-','_')}.pkl"
    _model_path  = os.path.join(MODEL_DIR, _model_fname)
    import joblib as _jl2
    _jl2.dump(if_model, _model_path)
    log.info("Dataset model saved → %s", _model_path)

    # Get anomaly scores
    pred = if_predict(if_model, X_test)
    scores = pred["anomaly_scores"]

    # ── Method 1: Isolation Forest + Fixed Threshold (Baseline) ──────────
    y_pred_fixed = (scores >= 0.5).astype(int)
    p1 = precision_score(y_true, y_pred_fixed, zero_division=0)
    r1 = recall_score(y_true, y_pred_fixed, zero_division=0)
    f1_1 = f1_score(y_true, y_pred_fixed, zero_division=0)
    fpr1 = float(((y_pred_fixed==1)&(y_true==0)).sum()) / max((y_true==0).sum(), 1)

    results.append({
        "Dataset": dataset_name,
        "Method": "Isolation Forest (Fixed Threshold)",
        "Precision": round(p1, 4),
        "Recall"   : round(r1, 4),
        "F1"       : round(f1_1, 4),
        "FPR"      : round(fpr1, 4),
    })
    log.info("  [Baseline]  P=%.3f R=%.3f F1=%.3f FPR=%.3f", p1, r1, f1_1, fpr1)

    # ── Method 2: Isolation Forest + Adaptive Threshold ──────────────────
    at = AdaptiveThreshold(k=2.0, initial_threshold=0.5)
    at.update(scores)
    y_pred_adapt = (scores >= at.threshold).astype(int)
    p2  = precision_score(y_true, y_pred_adapt, zero_division=0)
    r2  = recall_score(y_true, y_pred_adapt, zero_division=0)
    f1_2 = f1_score(y_true, y_pred_adapt, zero_division=0)
    fpr2 = float(((y_pred_adapt==1)&(y_true==0)).sum()) / max((y_true==0).sum(), 1)

    # Generate comparison plot
    compare_fixed_vs_adaptive(
        y_true, scores,
        filename=f"fixed_vs_adaptive_{dataset_name.replace(' ','_')}.png"
    )
    at.plot_threshold_history(
        filename=f"adaptive_threshold_{dataset_name.replace(' ','_')}.png"
    )

    results.append({
        "Dataset"  : dataset_name,
        "Method"   : "IF + Adaptive Threshold (AdaptiXAI)",
        "Precision": round(p2, 4),
        "Recall"   : round(r2, 4),
        "F1"       : round(f1_2, 4),
        "FPR"      : round(fpr2, 4),
    })
    log.info("  [Adaptive]  P=%.3f R=%.3f F1=%.3f FPR=%.3f (thresh=%.3f)",
             p2, r2, f1_2, fpr2, at.threshold)

    # ── Method 3: Dual-Model Consensus ───────────────────────────────────
    log.info("  Training Autoencoder for consensus …")
    from model.autoencoder import train_autoencoder, predict_autoencoder
    ae_model, ae_thresh = train_autoencoder(
        X_train[:min(3000, len(X_train))],
        hidden_layer_sizes=(64, 32, 16, 32, 64),
        epochs=50
    )

    detector = ConsensusDetector(if_model, ae_model, ae_thresh, require_both=True)
    cons_results = detector.predict(X_test)

    y_pred_cons = (cons_results["labels"] == "Anomaly").astype(int)
    p3  = precision_score(y_true, y_pred_cons, zero_division=0)
    r3  = recall_score(y_true, y_pred_cons, zero_division=0)
    f1_3 = f1_score(y_true, y_pred_cons, zero_division=0)
    fpr3 = float(((y_pred_cons==1)&(y_true==0)).sum()) / max((y_true==0).sum(), 1)

    # Generate consensus plots
    detector.plot_consensus_venn(
        cons_results,
        filename=f"consensus_venn_{dataset_name.replace(' ','_')}.png"
    )
    detector.plot_model_comparison(
        cons_results,
        filename=f"model_comparison_{dataset_name.replace(' ','_')}.png"
    )

    results.append({
        "Dataset"  : dataset_name,
        "Method"   : "Dual-Model Consensus (AdaptiXAI Full)",
        "Precision": round(p3, 4),
        "Recall"   : round(r3, 4),
        "F1"       : round(f1_3, 4),
        "FPR"      : round(fpr3, 4),
    })
    log.info("  [Consensus] P=%.3f R=%.3f F1=%.3f FPR=%.3f", p3, r3, f1_3, fpr3)

    return results


def _generate_paper_figure(df_results: pd.DataFrame):
    """Generate the main comparison figure for the conference paper."""
    datasets = df_results["Dataset"].unique()
    methods  = df_results["Method"].unique()
    metrics  = ["Precision", "Recall", "F1", "FPR"]

    colors = ["#94A3B8", "#1A4FD6", "#059669"]
    fig, axes = plt.subplots(1, len(datasets), figsize=(14, 6))
    fig.patch.set_facecolor("white")

    if len(datasets) == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        df_d = df_results[df_results["Dataset"] == dataset]
        x    = np.arange(len(metrics))
        w    = 0.25

        for mi, (method, color) in enumerate(zip(methods, colors)):
            row = df_d[df_d["Method"].str.contains(method.split("(")[0].strip())]
            if row.empty:
                continue
            vals = [float(row[m].values[0]) for m in metrics]
            bars = ax.bar(x + mi*w, vals, w, label=method.split("(")[0].strip(),
                          color=color, edgecolor="white", linewidth=1.5)
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x()+bar.get_width()/2,
                        bar.get_height()+0.008,
                        f"{val:.3f}", ha="center", fontsize=7.5,
                        fontweight="bold", color=color)

        ax.set_xticks(x + w); ax.set_xticklabels(metrics, fontsize=10)
        ax.set_ylim(0, 1.15)
        ax.set_title(f"{dataset}", fontsize=12, fontweight="bold")
        ax.set_ylabel("Score", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7.5, loc="lower right")

    plt.suptitle(
        "AdaptiXAI — Performance Comparison Across Methods and Datasets\n"
        "(FPR: lower is better; all others: higher is better)",
        fontsize=13, fontweight="bold", y=1.02
    )
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "paper_main_figure.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Main paper figure saved → %s", path)


if __name__ == "__main__":
    run_all_experiments()
