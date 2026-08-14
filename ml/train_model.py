"""
Trains a supervised XGBoost fraud classifier.

Real data: Kaggle "Credit Card Fraud Detection" dataset
(https://www.kaggle.com/mlg-ulb/creditcardfraud). Download creditcard.csv
and place it at data/creditcard.csv -- columns: Time, V1..V28 (PCA-
anonymized), Amount, Class.

Fallback: if that file isn't present, a synthetic dataset is generated with
INTERPRETABLE business features (amount, geo_distance_km, txn_count_1h,
...) instead of anonymized PCA columns, so hand-written demo transactions
in sample_data.py actually drive the model's score. ml/model.py adapts to
whichever schema was used at training time automatically (it reads the
saved feature_columns.json rather than hardcoding either schema).
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import config  # noqa: E402

#can skip this fn it is for fall back
def _night_skewed_hours():
    p = np.array([3 if h < 6 else 1 for h in range(24)], dtype=float)
    return p / p.sum()


def _generate_synthetic_dataset(n_rows: int = 50_000, fraud_rate: float = 0.03,
                                 seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_fraud = max(1, int(n_rows * fraud_rate))
    n_normal = n_rows - n_fraud

    def make_block(n, fraud: bool):
        if fraud:
            amount = np.abs(rng.normal(loc=1800, scale=1600, size=n))
            geo_distance_km = np.abs(rng.normal(loc=5500, scale=3500, size=n))
            txn_count_1h = rng.poisson(lam=5.5, size=n)
            account_age_days = rng.integers(1, 4000, size=n)
            amount_to_avg_ratio = np.abs(rng.normal(loc=6.0, scale=3.0, size=n))
            hour_of_day = rng.choice(range(24), size=n, p=_night_skewed_hours())
            is_card_present = rng.choice([0, 1], size=n, p=[0.85, 0.15])
            merchant_risk_score = np.clip(rng.normal(loc=0.6, scale=0.25, size=n), 0, 1)
            device_is_new = rng.choice([0, 1], size=n, p=[0.3, 0.7])
            time_since_last_txn_min = np.abs(rng.normal(loc=4, scale=6, size=n))
        else:
            amount = np.abs(rng.normal(loc=95, scale=140, size=n))
            geo_distance_km = np.abs(rng.normal(loc=15, scale=40, size=n))
            txn_count_1h = rng.poisson(lam=0.4, size=n)
            account_age_days = rng.integers(30, 6000, size=n)
            amount_to_avg_ratio = np.abs(rng.normal(loc=1.0, scale=0.6, size=n))
            hour_of_day = rng.integers(0, 24, size=n)
            is_card_present = rng.choice([0, 1], size=n, p=[0.35, 0.65])
            merchant_risk_score = np.clip(rng.normal(loc=0.15, scale=0.15, size=n), 0, 1)
            device_is_new = rng.choice([0, 1], size=n, p=[0.9, 0.1])
            time_since_last_txn_min = np.abs(rng.normal(loc=240, scale=300, size=n))
        return dict(
            amount=amount, geo_distance_km=geo_distance_km, txn_count_1h=txn_count_1h,
            account_age_days=account_age_days, amount_to_avg_ratio=amount_to_avg_ratio,
            hour_of_day=hour_of_day, is_card_present=is_card_present,
            merchant_risk_score=merchant_risk_score, device_is_new=device_is_new,
            time_since_last_txn_min=time_since_last_txn_min,
        )

    df_fraud = pd.DataFrame(make_block(n_fraud, fraud=True))
    df_fraud["Class"] = 1
    df_normal = pd.DataFrame(make_block(n_normal, fraud=False))
    df_normal["Class"] = 0
    df = pd.concat([df_fraud, df_normal], ignore_index=True)
    return df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def load_dataset() -> tuple[pd.DataFrame, bool]:
    if os.path.exists(config.KAGGLE_CSV_PATH):
        return pd.read_csv(config.KAGGLE_CSV_PATH), True
    print(
        f"[train_model] '{config.KAGGLE_CSV_PATH}' not found.\n"
        "  -> Download from https://www.kaggle.com/mlg-ulb/creditcardfraud "
        "and place creditcard.csv in data/ for real results.\n"
        "  -> Falling back to a synthetic dataset with interpretable "
        "business features for now."
    )
    return _generate_synthetic_dataset(), False


def build_demo_cases(df: pd.DataFrame, feature_cols: list, model: XGBClassifier,
                      scaler: StandardScaler, is_real_data: bool) -> list:
    """
    Builds the 3 demo transactions used by main.py / report/generate_report.py.

    - Synthetic data: the hand-written, interpretable transactions in
      sample_data.py work as-is (their field names match the synthetic
      feature schema), so just return those.
    - Real Kaggle data: hand-written V1..V28 values would be meaningless
      (they're PCA-anonymized, not business fields we can reason about), so
      instead sample 3 REAL rows straight out of the dataset:
        - a normal, low-amount transaction (clear-cut "low risk")
        - a normal transaction the model itself is least confident about
          (closest predicted probability to 0.5 -- a genuine "borderline"
          case, not a fabricated one)
        - an actual Class==1 (confirmed fraud) row ("high risk", real label)
    """
    if not is_real_data:
        from sample_data import TEST_TRANSACTIONS
        return TEST_TRANSACTIONS

    class0 = df[df["Class"] == 0].reset_index(drop=True)
    class1 = df[df["Class"] == 1].reset_index(drop=True)

    low_row = class0.sort_values("Amount").iloc[len(class0) // 4]

    X_class0_scaled = scaler.transform(class0[feature_cols])
    proba_class0 = model.predict_proba(X_class0_scaled)[:, 1]
    medium_idx = int(np.argmin(np.abs(proba_class0 - 0.5)))
    medium_row = class0.iloc[medium_idx]

    high_row = class1.sort_values("Amount", ascending=False).iloc[0]

    def row_to_txn(row, tid: str) -> dict:
        txn = {col: float(row[col]) for col in feature_cols}
        txn["transaction_id"] = tid
        return txn

    return [
        row_to_txn(low_row, "TXN-KAGGLE-LOW"),
        row_to_txn(medium_row, "TXN-KAGGLE-MED"),
        row_to_txn(high_row, "TXN-KAGGLE-HIGH"),
    ]


def train():
    df, is_real_data = load_dataset()
    feature_cols = [c for c in df.columns if c != "Class"]
    X, y = df[feature_cols], df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    n_pos = max(1, int(y_train.sum()))
    n_neg = len(y_train) - n_pos
    model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9, eval_metric="aucpr",
        scale_pos_weight=n_neg / n_pos, random_state=42, n_jobs=-1,
    )
    model.fit(X_train_scaled, y_train)

    proba = model.predict_proba(X_test_scaled)[:, 1]
    preds = (proba >= 0.5).astype(int)

    print("\n=== Evaluation (held-out 20%) ===")
    print(f"Data source: {'Kaggle creditcard.csv' if is_real_data else 'synthetic fallback'}")
    print(f"ROC-AUC:            {roc_auc_score(y_test, proba):.4f}")
    print(f"Avg Precision (PR): {average_precision_score(y_test, proba):.4f}")
    print(classification_report(y_test, preds, digits=4))

    os.makedirs(config.MODEL_DIR, exist_ok=True)
    model.save_model(config.MODEL_PATH)
    joblib.dump(scaler, config.SCALER_PATH)
    with open(config.FEATURES_PATH, "w") as f:
        json.dump(feature_cols, f)

    demo_cases = build_demo_cases(df, feature_cols, model, scaler, is_real_data)
    with open(config.DEMO_CASES_PATH, "w") as f:
        json.dump(demo_cases, f, indent=2)
    print(f"Saved model -> {config.MODEL_PATH}")
    print(f"Saved demo cases ({'real Kaggle rows' if is_real_data else 'synthetic'}) -> {config.DEMO_CASES_PATH}")


if __name__ == "__main__":
    train()
