"""
main.py — Single Entry Point for the Full Pipeline

Runs training → prediction → explanation in one command.
Useful for demonstrations and automated evaluation.

Usage:
  python main.py                  # full pipeline with defaults
  python main.py --skip-train     # skip training (use existing model)
  python main.py --autoencoder    # also train autoencoder
  python main.py --samples 200    # test on 200 samples
"""
import sys
import os
import argparse

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(__file__))

from utils.logger import get_logger

log = get_logger("main")


def main():
    parser = argparse.ArgumentParser(
        description="Zero-Day XAI — Full Pipeline Runner"
    )
    parser.add_argument(
        "--skip-train", action="store_true",
        help="Skip training and use existing saved model"
    )
    parser.add_argument(
        "--autoencoder", action="store_true",
        help="Also train the bonus Autoencoder model"
    )
    parser.add_argument(
        "--samples", type=int, default=100,
        help="Number of test samples for prediction (default: 100)"
    )
    parser.add_argument(
        "--no-ui", action="store_true",
        help="Skip launching the Flask UI"
    )
    args = parser.parse_args()

    log.info("=" * 65)
    log.info("  Zero-Day XAI — Explainable Zero-Day Attack Detection")
    log.info("  B.Tech Final Year Project | AI/ML")
    log.info("=" * 65)

    # ── Step 1: Training ───────────────────────────────────────────
    if not args.skip_train:
        log.info("\n[PHASE 1] MODEL TRAINING")
        from train import main as train_main
        train_main(train_autoencoder=args.autoencoder)
    else:
        log.info("[PHASE 1] Skipped (--skip-train flag set)")

    # ── Step 2: Prediction + Explanation ──────────────────────────
    log.info("\n[PHASE 2] ANOMALY DETECTION + EXPLANATION")
    from predict import main as predict_main
    predict_main(n_samples=args.samples, show_explanations=True)

    # ── Step 3: Launch UI ─────────────────────────────────────────
    if not args.no_ui:
        log.info("\n[PHASE 3] LAUNCHING FLASK DASHBOARD")
        log.info("Open your browser at: http://127.0.0.1:5000")
        log.info("Press Ctrl+C to stop the server.")
        # Import here so models are already trained before app loads
        from app.app import app, load_models
        load_models()
        app.run(debug=False, host="0.0.0.0", port=5000)
    else:
        log.info("[PHASE 3] Skipped (--no-ui flag set)")
        log.info("\nDone! Start the UI manually: python app/app.py")


if __name__ == "__main__":
    main()
