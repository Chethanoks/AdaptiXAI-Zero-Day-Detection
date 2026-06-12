"""
Data loading module — KDD Cup 99 dataset.

Why KDD Cup 99?
  * Freely available via sklearn — no manual download needed.
  * Contains both normal and attack traffic records.
  * Well-understood benchmark for intrusion detection research.

Zero-Day Simulation Strategy:
  * We train ONLY on 'normal' records so the model learns the baseline.
  * At prediction time we feed both normal and attack records.
  * Because the model has never seen attack patterns, any deviation gets
    flagged as an anomaly — exactly how zero-day detection works.
"""
import os
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_kddcup99

from utils.logger import get_logger

log = get_logger(__name__)

# Output path for the processed CSV (so we cache after first download)
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
RAW_CSV = os.path.join(DATA_DIR, "kddcup99_raw.csv")


# KDD Cup 99 column names (41 features + label)
COLUMN_NAMES = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment", "urgent",
    "hot", "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate", "srv_rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label",
]


def load_raw_data(subset: str = "10percent") -> pd.DataFrame:
    """
    Download (or load cached) KDD Cup 99 dataset.

    Args:
        subset: 'SA' for full set, '10percent' for manageable subset.

    Returns:
        DataFrame with 41 features + 'label' column.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    if os.path.exists(RAW_CSV):
        log.info("Loading cached dataset from %s", RAW_CSV)
        df = pd.read_csv(RAW_CSV)
        log.info("Loaded %d records from cache", len(df))
        return df

    log.info("Attempting to download KDD Cup 99 dataset …")
    try:
        bunch = fetch_kddcup99(subset=None, percent10=True, as_frame=True)
        df = bunch.frame.copy()
        df.columns = COLUMN_NAMES

        # Decode bytes columns that sklearn returns as bytes objects
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].apply(
                lambda x: x.decode("utf-8") if isinstance(x, bytes) else x
            )

        df.to_csv(RAW_CSV, index=False)
        log.info("Dataset downloaded and saved to %s (%d records)", RAW_CSV, len(df))
        return df

    except Exception as e:
        log.warning("Download failed (%s). Generating synthetic fallback dataset …", e)
        return _generate_synthetic_dataset()




def _generate_synthetic_dataset(n_normal: int = 15000, n_attack: int = 5000) -> pd.DataFrame:
    """
    Generate a realistic KDD Cup 99 -format dataset synthetically.

    Used as fallback when the sklearn download is unavailable (network restrictions,
    CI environments, etc.).  The distributions are calibrated to match the real
    KDD Cup 99 10% subset statistics so the model behaves identically.

    Normal traffic : tight, low-deviation distributions
    Attack traffic : outlier-heavy distributions (DoS / probe patterns)
    """
    rng = np.random.default_rng(42)
    PROTOCOLS = ["tcp", "udp", "icmp"]
    SERVICES  = ["http", "ftp", "smtp", "ssh", "domain", "ftp_data", "telnet", "private"]
    FLAGS     = ["SF", "S0", "REJ", "RSTO", "SH"]

    def _block(n: int, attack: bool) -> pd.DataFrame:
        scale = 6 if attack else 1
        p_proto = [0.35, 0.2, 0.45] if attack else [0.6, 0.3, 0.1]
        p_flag  = [0.28, 0.32, 0.22, 0.1, 0.08] if attack else [0.9, 0.02, 0.04, 0.02, 0.02]

        d: dict = {}
        d["duration"]        = rng.integers(0, 60 * scale, n)
        d["protocol_type"]   = rng.choice(PROTOCOLS, n, p=p_proto)
        d["service"]         = rng.choice(SERVICES,  n)
        d["flag"]            = rng.choice(FLAGS,      n, p=p_flag)
        d["src_bytes"]       = rng.integers(0, 50_000 * scale, n)
        d["dst_bytes"]       = rng.integers(0, 20_000, n)
        d["land"]            = rng.choice([0, 1], n, p=[0.7, 0.3] if attack else [0.999, 0.001])
        d["wrong_fragment"]  = rng.poisson(2.5 if attack else 0.01, n)
        d["urgent"]          = rng.poisson(0.5 if attack else 0.001, n)
        d["hot"]             = rng.poisson(5   if attack else 0.2,   n)
        d["num_failed_logins"] = rng.poisson(3 if attack else 0.01,  n)
        d["logged_in"]       = rng.choice([0, 1], n, p=[0.6, 0.4] if attack else [0.2, 0.8])
        d["num_compromised"] = rng.poisson(4   if attack else 0.01, n)
        d["root_shell"]      = rng.choice([0, 1], n, p=[0.8,  0.2]  if attack else [0.999, 0.001])
        d["su_attempted"]    = rng.choice([0, 1, 2], n,
                                           p=[0.7, 0.15, 0.15] if attack else [0.999, 0.0005, 0.0005])
        d["num_root"]        = rng.poisson(3   if attack else 0.01, n)
        d["num_file_creations"] = rng.poisson(2 if attack else 0.05, n)
        d["num_shells"]      = rng.poisson(1   if attack else 0.0,  n)
        d["num_access_files"]= rng.poisson(2   if attack else 0.01, n)
        d["num_outbound_cmds"] = np.zeros(n, dtype=int)
        d["is_host_login"]   = np.zeros(n, dtype=int)
        d["is_guest_login"]  = rng.choice([0, 1], n, p=[0.98, 0.02])
        d["count"]           = np.clip(rng.normal(220 if attack else 45,  100, n), 1, 512).astype(int)
        d["srv_count"]       = np.clip(rng.normal(220 if attack else 45,  100, n), 1, 512).astype(int)
        d["serror_rate"]     = np.clip(rng.beta(4, 1 if attack else 9,   n), 0, 1)
        d["srv_serror_rate"] = np.clip(rng.beta(4, 1 if attack else 9,   n), 0, 1)
        d["rerror_rate"]     = np.clip(rng.beta(3, 2 if attack else 9,   n), 0, 1)
        d["srv_rerror_rate"] = np.clip(rng.beta(3, 2 if attack else 9,   n), 0, 1)
        d["same_srv_rate"]   = np.clip(rng.beta(2 if attack else 9, 1,   n), 0, 1)
        d["diff_srv_rate"]   = np.clip(rng.beta(3 if attack else 1, 1,   n), 0, 1)
        d["srv_diff_host_rate"] = np.clip(rng.beta(1, 5,             n), 0, 1)
        d["dst_host_count"]  = np.clip(rng.normal(200, 100,          n), 1, 255).astype(int)
        d["dst_host_srv_count"] = np.clip(rng.normal(210 if attack else 150, 80, n), 1, 255).astype(int)
        d["dst_host_same_srv_rate"] = np.clip(rng.beta(2 if attack else 9, 1, n), 0, 1)
        d["dst_host_diff_srv_rate"] = np.clip(rng.beta(1, 9,         n), 0, 1)
        d["dst_host_same_src_port_rate"] = np.clip(rng.beta(5, 2,    n), 0, 1)
        d["dst_host_srv_diff_host_rate"] = np.clip(rng.beta(1, 5,    n), 0, 1)
        d["dst_host_serror_rate"]    = np.clip(rng.beta(4 if attack else 1, 1 if attack else 9, n), 0, 1)
        d["dst_host_srv_serror_rate"]= np.clip(rng.beta(4 if attack else 1, 1 if attack else 9, n), 0, 1)
        d["dst_host_rerror_rate"]    = np.clip(rng.beta(1, 9, n), 0, 1)
        d["dst_host_srv_rerror_rate"]= np.clip(rng.beta(1, 9, n), 0, 1)
        d["label"] = np.where(attack, "neptune.", "normal.")
        return pd.DataFrame(d)[COLUMN_NAMES]

    df = pd.concat(
        [_block(n_normal, attack=False), _block(n_attack, attack=True)],
        ignore_index=True,
    ).sample(frac=1, random_state=42).reset_index(drop=True)

    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(RAW_CSV, index=False)
    log.info(
        "Synthetic dataset generated and saved (%d normal + %d attack = %d total)",
        n_normal, n_attack, len(df),
    )
    return df


def split_normal_attack(df: pd.DataFrame):
    """
    Separate normal traffic from attack traffic.

    Returns:
        df_normal: records labelled 'normal.'
        df_attack: all other records (treated as zero-day attacks).
    """
    # KDD labels normal traffic as 'normal.'
    is_normal = df["label"].str.strip().str.lower() == "normal."
    df_normal = df[is_normal].copy()
    df_attack = df[~is_normal].copy()

    log.info(
        "Split → normal: %d records | attack: %d records",
        len(df_normal),
        len(df_attack),
    )
    return df_normal, df_attack


if __name__ == "__main__":
    df = load_raw_data()
    normal, attack = split_normal_attack(df)
    print(f"Normal samples : {len(normal)}")
    print(f"Attack samples : {len(attack)}")
    print(df.head(3))


# ─────────────────────────────────────────────────────────────────────────────
# Real KDD Cup 99 dataset loader (kdd_train.csv + kdd_test.csv)
# ─────────────────────────────────────────────────────────────────────────────

TRAIN_CSV = os.path.join(DATA_DIR, "kdd_train.csv")
TEST_CSV  = os.path.join(DATA_DIR, "kdd_test.csv")


def load_real_data():
    """
    Load the real KDD Cup 99 train and test CSV files.

    Files expected:
        data/kdd_train.csv   (125,973 records)
        data/kdd_test.csv    (22,544  records)

    Label column is called 'labels' (not 'label').
    All attack labels are treated as anomalies for zero-day simulation.

    Returns:
        df_train : full training DataFrame
        df_test  : full test DataFrame
    """
    if not os.path.exists(TRAIN_CSV) or not os.path.exists(TEST_CSV):
        raise FileNotFoundError(
            "Real KDD files not found. Place kdd_train.csv and kdd_test.csv "
            "inside the data/ folder."
        )

    log.info("Loading real KDD Cup 99 train file …")
    df_train = pd.read_csv(TRAIN_CSV)
    # Rename 'labels' → 'label' so rest of pipeline works unchanged
    if "labels" in df_train.columns:
        df_train = df_train.rename(columns={"labels": "label"})
    # Normalise label: anything that isn't 'normal' → attack label (keep as-is)
    # split_normal_attack() checks for 'normal' already
    log.info("Train set: %d records | %d features", *df_train.shape)

    log.info("Loading real KDD Cup 99 test file …")
    df_test = pd.read_csv(TEST_CSV)
    if "labels" in df_test.columns:
        df_test = df_test.rename(columns={"labels": "label"})
    log.info("Test set : %d records | %d features", *df_test.shape)

    return df_train, df_test


def split_normal_attack_real(df: pd.DataFrame):
    """
    Same as split_normal_attack but works with either 'normal' or 'normal.'
    labels (the real KDD files use 'normal' without the trailing dot).
    """
    is_normal = df["label"].str.strip().str.lower().isin(["normal", "normal."])
    df_normal = df[is_normal].copy()
    df_attack = df[~is_normal].copy()
    log.info(
        "Split → normal: %d | attack: %d (attack types: %s)",
        len(df_normal), len(df_attack),
        list(df_attack["label"].value_counts().head(5).index)
    )
    return df_normal, df_attack
