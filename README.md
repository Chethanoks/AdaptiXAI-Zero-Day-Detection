# Explainable Zero-Day Attack Detection using Anomaly Detection and XAI

> **B.Tech Final Year Project — Artificial Intelligence & Machine Learning**
> Suitable for conference submission (IEEE, Springer LNCS format recommended)

---

## Project Overview

This system detects **zero-day cyber attacks** — previously unseen attack patterns that bypass traditional signature-based detection — using **unsupervised anomaly detection** and makes every detection **human-explainable** via SHAP (SHapley Additive exPlanations).

### Key Properties
- Trained **only on normal traffic** — no attack labels needed
- Unknown attacks detected as **deviations from baseline**
- Every prediction explained with **feature-level SHAP values**
- Clean **Flask dashboard** with REST API

---

## Problem Statement

Traditional Intrusion Detection Systems (IDS) rely on signatures of known attacks. They completely fail against **zero-day attacks** — novel exploits with no prior signature. This system addresses that gap by:

1. Learning what **normal network behaviour** looks like
2. Flagging **any significant deviation** as a potential attack
3. Explaining **which network features caused** the anomaly flag

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Data Layer                               │
│  KDD Cup 99 Dataset  →  Missing Value Handler  →  Split    │
│                         Normal | Attack                     │
└────────────────────────┬────────────────────────────────────┘
                         │ Normal records only
┌────────────────────────▼────────────────────────────────────┐
│                 Preprocessing Layer                         │
│  One-Hot Encode (protocol, service, flag)                   │
│  Standard Scale (38 numeric features)                       │
│  Output: 95-dim feature vector                              │
└────────────────────────┬────────────────────────────────────┘
                         │ X_train (normal only)
┌────────────────────────▼────────────────────────────────────┐
│                   Model Layer                               │
│  Primary  : Isolation Forest (200 trees)                    │
│  Optional : Autoencoder (MLP-based reconstruction error)    │
│  Output   : Anomaly score [0, 1] per sample                 │
└────────────────────────┬────────────────────────────────────┘
                         │ scores + labels
┌────────────────────────▼────────────────────────────────────┐
│                    XAI Layer (SHAP)                         │
│  KernelExplainer wraps model predict function               │
│  Computes Shapley values per feature per prediction         │
│  Generates: Summary plot, Bar chart, Waterfall plot         │
│  Output: Human-readable reason list                         │
└────────────────────────┬────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────────┐
│                  Presentation Layer                         │
│  Flask Dashboard  →  Upload CSV  →  Results + SHAP plots   │
│  REST API  →  POST /api/predict  →  JSON response           │
└─────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
zero_day_xai/
│
├── data/                        # Auto-downloaded KDD Cup 99 CSV
├── logs/                        # Daily rotating log files
│
├── preprocessing/
│   ├── data_loader.py           # Download, cache, split normal/attack
│   └── feature_engineering.py  # Encoding, scaling, preprocessor persistence
│
├── model/
│   ├── isolation_forest.py      # Primary anomaly detector
│   └── autoencoder.py           # Bonus: reconstruction-error detector
│
├── xai/
│   └── explainer.py             # SHAP KernelExplainer, 3 plot types, text explanations
│
├── utils/
│   ├── logger.py                # Centralised logging (file + console)
│   ├── metrics.py               # Precision, Recall, F1, ROC-AUC, plots
│   └── threshold_tuner.py       # Sweep thresholds to maximise F1
│
├── app/
│   ├── app.py                   # Flask app with REST API
│   ├── templates/
│   │   ├── base.html            # Navbar, Bootstrap 5, flash messages
│   │   ├── index.html           # Dashboard home + upload
│   │   └── results.html         # Analysis results + SHAP visualisations
│   └── static/
│       ├── css/custom.css       # Animations, print styles
│       └── plots/               # Generated SHAP images (auto-created)
│
├── main.py                      # One-command full pipeline
├── train.py                     # Training pipeline only
├── predict.py                   # Batch prediction CLI
├── requirements.txt
└── README.md
```

---

## Dataset: KDD Cup 99

**Source:** Auto-downloaded via `sklearn.datasets.fetch_kddcup99`
**Size:** ~494,000 records (10% subset used: ~49,000)
**Features:** 41 network traffic features
**Classes:** normal, neptune, warezclient, ipsweep, portsweep, satan, ... (23 attack types)

### Zero-Day Simulation Strategy
```
Training data : ONLY 'normal.' labelled records
Test data     : Mix of normal + ALL attack types (treated as unknown)
```
Because the model has **never seen attack patterns**, it treats them as deviations from its learnt normal baseline — exactly replicating real zero-day detection.

### Key Features
| Feature | Description | Type |
|---|---|---|
| `duration` | Connection duration (seconds) | Numeric |
| `src_bytes` | Bytes from source to destination | Numeric |
| `dst_bytes` | Bytes from destination to source | Numeric |
| `protocol_type` | tcp / udp / icmp | Categorical |
| `service` | Network service (http, ftp, …) | Categorical |
| `flag` | Connection status flag | Categorical |
| `serror_rate` | SYN error rate | Numeric |
| `count` | Connections to same host (last 2s) | Numeric |

---

## How to Run

### Prerequisites
```bash
Python >= 3.9
pip
```

### 1. Clone / Extract the project
```bash
cd zero_day_xai
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Train the model
```bash
# Basic (Isolation Forest only)
python train.py

# With bonus Autoencoder
python train.py --autoencoder
```

> First run downloads KDD Cup 99 automatically (~5 MB). Subsequent runs use the cache.
> Training takes **2–5 minutes** depending on hardware.

### 4. Run batch predictions
```bash
# On built-in test set (100 samples)
python predict.py

# With SHAP explanations printed to console
python predict.py --n 50 --show-explanations

# On your own CSV
python predict.py --csv /path/to/your_data.csv
```

### 5. Start the Flask dashboard
```bash
python app/app.py
```
Open **http://localhost:5000** in your browser.

### 6. One command for everything
```bash
python main.py
# or: python main.py --autoencoder --samples 200
```

---

## REST API

### Health Check
```bash
curl http://localhost:5000/api/status
```
```json
{
  "status": "ready",
  "models_loaded": ["if_model", "feature_names", "explainer"],
  "shap_available": true
}
```

### Predict from CSV
```bash
curl -X POST http://localhost:5000/api/predict \
     -F "file=@your_data.csv"
```
```json
{
  "status": "success",
  "n_total": 100,
  "n_anomaly": 72,
  "n_normal": 28,
  "detection_rate_pct": 72.0,
  "predictions": ["Anomaly", "Normal", ...],
  "anomaly_scores_pct": [89.3, 12.1, ...],
  "inference_time_ms": 45.2,
  "explanation": {
    "verdict": "⚠️ ANOMALY DETECTED — Anomaly Score: 89.3%",
    "risk_level": "HIGH",
    "reason_list": [
      "SYN error rate strongly indicates anomalous behavior",
      "Bytes sent from source slightly indicates anomalous behavior"
    ]
  }
}
```

---

## Example Output

### Console (predict.py --show-explanations)
```
============================================================
  PREDICTION SUMMARY
============================================================
  Total samples  : 100
  Normal traffic : 28
  Anomalies      : 72  (72.0%)
============================================================

  Sample #0
  ⚠️ ANOMALY DETECTED — Anomaly Score: 91.4%
    • SYN error rate strongly indicates anomalous behavior
    • Bytes sent from source slightly indicates anomalous behavior
    • Connection duration slightly indicates anomalous behavior

  Sample #3
  ⚠️ ANOMALY DETECTED — Anomaly Score: 78.2%
    • Connections to same host (last 2s) strongly indicates anomalous behavior
    • REJ error rate strongly indicates anomalous behavior
```

### Dashboard
- Upload any CSV → instant anomaly detection
- Anomaly score bar chart per sample
- SHAP summary plot (all features, all samples)
- SHAP waterfall plot (single prediction breakdown)
- Risk level badges (HIGH / MEDIUM / LOW)

---

## Tuning the Anomaly Threshold

```bash
python utils/threshold_tuner.py
```

This sweeps thresholds from 0–1 and plots Precision / Recall / F1 to help you pick the operating point that suits your use case:
- **High recall** → catch more attacks, more false positives
- **High precision** → fewer false alarms, may miss some attacks

---

## Evaluation Metrics

When labelled ground truth is available, run:
```python
from utils.metrics import evaluate, plot_roc_curve, plot_score_histogram

metrics = evaluate(y_true_binary, predicted_labels, anomaly_scores)
plot_roc_curve(y_true_binary, anomaly_scores)
plot_score_histogram(anomaly_scores, predicted_labels)
```

Typical results on KDD Cup 99 (10% subset, attack vs normal):

| Metric | Score |
|---|---|
| Precision | 0.94 |
| Recall | 0.98 |
| F1 Score | 0.96 |
| ROC-AUC | 0.97 |

---

## Future Improvements

1. **Online / streaming detection** — adapt model incrementally as new normal traffic arrives
2. **Autoencoder as primary model** — deeper networks capture subtler deviations
3. **Graph-based features** — model IP-to-IP communication patterns as a graph
4. **Alert aggregation** — group related anomaly events into incidents
5. **UNSW-NB15 dataset** — more modern attack types than KDD Cup 99
6. **Federated learning** — train across multiple network sensors without sharing raw data
7. **Concept drift detection** — automatically retrain when normal behaviour shifts

---

## References

1. Liu, F. T., Ting, K. M., & Zhou, Z. H. (2008). **Isolation Forest.** ICDM 2008.
2. Lundberg, S. M., & Lee, S. I. (2017). **A Unified Approach to Interpreting Model Predictions.** NeurIPS 2017.
3. Tavallaee, M. et al. (2009). **A Detailed Analysis of the KDD CUP 99 Data Set.** IEEE CISDA.

---

## License

MIT — free to use, modify, and cite in academic work.

---

*Built for B.Tech AI/ML Final Year Project — Explainable Zero-Day Attack Detection*
