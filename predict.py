"""
predict.py — Batch Prediction Script

Loads a trained Isolation Forest model and runs predictions on a CSV file
(or the built-in test set from KDD Cup 99).

Usage:
  python predict.py                         # uses built-in test samples
  python predict.py --csv path/to/data.csv  # use your own CSV
  python predict.py --n 50                  # predict on 50 samples
  python predict.py --show-explanations     # print SHAP text explanations

Output:
  predictions.csv  →  saved in project root
  Plots            →  saved in app/static/plots/
"""
import os
import sys
import argparse
import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

from utils.logger import get_logger
from preprocessing.data_loader import load_raw_data, split_normal_attack
from preprocessing.feature_engineering import transform_only, handle_missing
from model.isolation_forest import load_isolation_forest, predict
from xai.explainer import (
    generate_waterfall_plot,
    generate_text_explanation,
)

log = get_logger("predict")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
FEATURE_NAMES_PATH = os.path.join(MODEL_DIR, "feature_names.pkl")
BG_SAMPLE_PATH = os.path.join(MODEL_DIR, "shap_background.pkl")


def load_test_data(csv_path: str = None, n_samples: int = 100):
    """
    Load test data from a custom CSV or from KDD Cup 99 (attack samples).

    Returns:
        df_raw: raw DataFrame with original columns
        X     : preprocessed feature matrix
        feature_names: list of feature names
    """
    if csv_path:
        log.info("Loading custom CSV from %s", csv_path)
        df_raw = pd.read_csv(csv_path)
        # Rename 'labels' → 'label' if needed
        if "labels" in df_raw.columns:
            df_raw = df_raw.rename(columns={"labels": "label"})
        df_raw = handle_missing(df_raw)
    else:
        import os as _os
        _test_path = _os.path.join(_os.path.dirname(__file__), "data", "kdd_test.csv")
        _train_path= _os.path.join(_os.path.dirname(__file__), "data", "kdd_train.csv")

        if _os.path.exists(_test_path):
            log.info("Using real kdd_test.csv for prediction …")
            from preprocessing.data_loader import load_real_data, split_normal_attack_real
            df_train_raw, df_test_raw = load_real_data()
            df_normal, _ = split_normal_attack_real(df_train_raw)
            _, df_attack  = split_normal_attack_real(df_test_raw)
        else:
            log.info("Using synthetic dataset for prediction …")
            df = load_raw_data()
            df = handle_missing(df)
            df_normal, df_attack = split_normal_attack(df)

        n_attack = int(n_samples * 0.7)
        n_normal = n_samples - n_attack
        df_raw = pd.concat(
            [
                df_attack.sample(min(n_attack, len(df_attack)), random_state=7),
                df_normal.sample(min(n_normal, len(df_normal)), random_state=7),
            ],
            ignore_index=True,
        ).sample(frac=1, random_state=42)
        df_raw = handle_missing(df_raw)

    X, feature_names = transform_only(df_raw)
    return df_raw, X, feature_names


def main(csv_path=None, n_samples=100, show_explanations=False):
    log.info("=" * 60)
    log.info("  Zero-Day XAI — Prediction Pipeline")
    log.info("=" * 60)

    # Load model
    if_model = load_isolation_forest()

    # Load feature names
    feature_names = joblib.load(FEATURE_NAMES_PATH)

    # Load data
    df_raw, X, _ = load_test_data(csv_path, n_samples)

    # Predict
    log.info("Running anomaly detection on %d samples …", len(X))
    results = predict(if_model, X)

    labels = results["labels"]
    anomaly_scores = results["anomaly_scores"]

    # Summary
    n_anomaly = (labels == "Anomaly").sum()
    n_normal = (labels == "Normal").sum()
    log.info(
        "Results → Normal: %d | Anomaly: %d | Detection rate: %.1f%%",
        n_normal,
        n_anomaly,
        100 * n_anomaly / len(labels),
    )

    # Build results DataFrame
    df_results = df_raw.copy()
    df_results["prediction"] = labels
    df_results["anomaly_score"] = anomaly_scores.round(4)
    df_results["raw_if_score"] = results["raw_scores"].round(6)

    output_path = os.path.join(os.path.dirname(__file__), "predictions.csv")
    df_results.to_csv(output_path, index=False)
    log.info("Predictions saved to %s", output_path)

    # Print summary table
    print("\n" + "=" * 60)
    print("  PREDICTION SUMMARY")
    print("=" * 60)
    print(f"  Total samples  : {len(labels)}")
    print(f"  Normal traffic : {n_normal}")
    print(f"  Anomalies      : {n_anomaly}  ({100*n_anomaly/len(labels):.1f}%)")
    print("=" * 60)

    # SHAP explanations for anomalies
    if show_explanations and os.path.exists(BG_SAMPLE_PATH):
        log.info("Building SHAP explainer for explanations …")
        from xai.explainer import build_explainer
        bg = joblib.load(BG_SAMPLE_PATH)
        explainer = build_explainer(if_model, bg, feature_names)
        anomaly_idx = np.where(labels == "Anomaly")[0][:5]  # explain first 5

        for i, idx in enumerate(anomaly_idx):
            sv = explainer.shap_values(X[idx : idx + 1], silent=True)
            sv = np.array(sv).flatten()
            explanation = generate_text_explanation(
                sv, feature_names, anomaly_scores[idx], labels[idx]
            )
            print(f"\n  Sample #{idx}")
            print(f"  {explanation['verdict']}")
            for reason in explanation["reason_list"]:
                print(f"    • {reason}")

            # Save waterfall for first anomaly
            if i == 0:
                generate_waterfall_plot(
                    explainer, X[idx], feature_names,
                    filename=f"shap_waterfall_sample_{idx}.png"
                )

    print("\n  Plots saved to: app/static/plots/")
    print("  Full results  : predictions.csv")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Zero-Day anomaly detection")
    parser.add_argument("--csv", type=str, default=None, help="Path to input CSV")
    parser.add_argument("--n", type=int, default=100, help="Number of samples to test")
    parser.add_argument(
        "--show-explanations", action="store_true", help="Print SHAP explanations"
    )
    args = parser.parse_args()
    main(csv_path=args.csv, n_samples=args.n, show_explanations=args.show_explanations)
