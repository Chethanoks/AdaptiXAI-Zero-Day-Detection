"""
train.py — Full Training Pipeline

Run this script first. It will:
  1. Download the KDD Cup 99 dataset (auto, via sklearn)
  2. Clean and preprocess the data
  3. Train Isolation Forest on NORMAL records only
  4. Optionally train the Autoencoder
  5. Pre-compute SHAP values and save plots for the dashboard

Usage:
  python train.py              # train Isolation Forest only
  python train.py --autoencoder # also train Autoencoder
"""
import os
import sys
import argparse
import joblib
import numpy as np

# Add project root to path so all imports resolve correctly
sys.path.insert(0, os.path.dirname(__file__))

from utils.logger import get_logger
from preprocessing.data_loader import load_raw_data, split_normal_attack
from preprocessing.feature_engineering import fit_and_transform, handle_missing
from model.isolation_forest import train_isolation_forest
from xai.explainer import (
    build_explainer,
    compute_shap_values,
    generate_summary_plot,
    generate_bar_plot,
)

log = get_logger("train")

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
FEATURE_NAMES_PATH = os.path.join(MODEL_DIR, "feature_names.pkl")
BG_SAMPLE_PATH = os.path.join(MODEL_DIR, "shap_background.pkl")


def main(train_autoencoder: bool = False):
    log.info("=" * 60)
    log.info("  Zero-Day XAI — Training Pipeline")
    log.info("=" * 60)

    # ── Step 1: Load data ──────────────────────────────────────────
    log.info("[1/6] Loading dataset …")

    # Try real KDD files first, fall back to synthetic
    import os as _os
    _train_path = _os.path.join(_os.path.dirname(__file__), "data", "kdd_train.csv")
    _test_path  = _os.path.join(_os.path.dirname(__file__), "data", "kdd_test.csv")

    if _os.path.exists(_train_path) and _os.path.exists(_test_path):
        log.info("Real KDD Cup 99 files detected — using kdd_train.csv + kdd_test.csv")
        from preprocessing.data_loader import load_real_data, split_normal_attack_real
        df_train_raw, df_test_raw = load_real_data()
        df_train_raw = handle_missing(df_train_raw)
        df_test_raw  = handle_missing(df_test_raw)
        df_normal, _  = split_normal_attack_real(df_train_raw)
        _, df_attack  = split_normal_attack_real(df_test_raw)
    else:
        log.info("Real KDD files not found — using synthetic dataset")
        df = load_raw_data()
        df = handle_missing(df)
        df_normal, df_attack = split_normal_attack(df)

    # ── Step 2: Handle missing values ── (already done above) ──────
    log.info("[2/6] Missing values handled.")

    # ── Step 3: Split normal / attack ── (already done above) ──────
    log.info("[3/6] Normal: %d records | Attack: %d records",
             len(df_normal), len(df_attack))

    # Subsample normal data for faster training
    TRAIN_LIMIT = 20_000
    if len(df_normal) > TRAIN_LIMIT:
        df_normal_sample = df_normal.sample(TRAIN_LIMIT, random_state=42)
        log.info("Subsampled normal data to %d records for training.", TRAIN_LIMIT)
    else:
        df_normal_sample = df_normal

    # ── Step 4: Feature engineering ───────────────────────────────
    log.info("[4/6] Fitting preprocessor and transforming normal data …")
    X_train, feature_names, _ = fit_and_transform(df_normal_sample)
    log.info("Training feature matrix shape: %s", X_train.shape)

    # Save feature names for use in Flask app
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(feature_names, FEATURE_NAMES_PATH)
    log.info("Feature names saved to %s", FEATURE_NAMES_PATH)

    # ── Step 5: Train Isolation Forest ────────────────────────────
    log.info("[5/6] Training Isolation Forest …")
    if_model = train_isolation_forest(
        X_train,
        n_estimators=200,
        contamination=0.05,
        random_state=42,
    )

    # ── Step 6: Build SHAP explainer + pre-compute plots ──────────
    log.info("[6/6] Building SHAP explainer and generating plots …")

    # Background = small random sample of training data
    bg_size = min(300, len(X_train))
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(len(X_train), size=bg_size, replace=False)
    X_background = X_train[bg_idx]

    explainer = build_explainer(if_model, X_background, feature_names)

    # Pre-compute SHAP on a mixed test set (normal + attack)
    from preprocessing.feature_engineering import transform_only

    n_test = min(200, len(df_attack))
    df_test = df_attack.sample(n_test, random_state=99)
    X_test, _ = transform_only(df_test)

    shap_vals, X_explained = compute_shap_values(explainer, X_test, n_samples=80)

    generate_summary_plot(shap_vals, X_explained, feature_names)
    generate_bar_plot(shap_vals, feature_names)

    # Save background sample for Flask app to rebuild explainer at runtime
    # (KernelExplainer wraps a closure; only the background can be persisted)
    joblib.dump(X_background, BG_SAMPLE_PATH)
    log.info("SHAP background sample saved to %s (%d rows)", BG_SAMPLE_PATH, len(X_background))

    # ── Optional: Autoencoder ────────────────────────────────────
    if train_autoencoder:
        log.info("[BONUS] Training Autoencoder …")
        from model.autoencoder import train_autoencoder as train_ae

        ae_sample = min(10_000, len(X_train))
        X_ae = X_train[:ae_sample]
        train_ae(X_ae, hidden_layer_sizes=(64, 32, 16, 32, 64), epochs=100)
        log.info("Autoencoder training complete.")

    log.info("=" * 60)
    log.info("  Training complete! Run: python predict.py")
    log.info("  Or start Flask app: python app/app.py")
    log.info("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Zero-Day XAI models")
    parser.add_argument(
        "--autoencoder",
        action="store_true",
        help="Also train the bonus Autoencoder model",
    )
    args = parser.parse_args()
    main(train_autoencoder=args.autoencoder)
