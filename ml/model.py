"""
Loads the trained XGBoost fraud model and scores a transaction, producing
the structured risk dict that is the common input to all three workflows.
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import config  # noqa: E402


class FraudScorer:
    def __init__(self):
        if not (os.path.exists(config.MODEL_PATH) and os.path.exists(config.SCALER_PATH)):
            raise FileNotFoundError("No trained model found. Run `python ml/train_model.py` first.")
        self.model = XGBClassifier()
        self.model.load_model(config.MODEL_PATH)
        self.scaler = joblib.load(config.SCALER_PATH)
        with open(config.FEATURES_PATH) as f:
            self.feature_cols = json.load(f)

    def score(self, transaction: dict) -> dict:
        row = {col: transaction.get(col, 0.0) for col in self.feature_cols}
        X = pd.DataFrame([row])[self.feature_cols]
        X_scaled = self.scaler.transform(X)

        proba = float(self.model.predict_proba(X_scaled)[0, 1])
        risk_band = "high" if proba >= 0.7 else "medium" if proba >= 0.3 else "low"

        importances = self.model.feature_importances_
        top_idx = np.argsort(importances)[::-1][:5]
        top_features = {
            self.feature_cols[i]: round(float(row[self.feature_cols[i]]), 3) for i in top_idx
        }

        anomaly_flags = []
        amount = transaction.get("amount", transaction.get("Amount", 0))
        if amount and amount > 2000:
            anomaly_flags.append("unusual_amount")
        if transaction.get("geo_distance_km", 0) > 500:
            anomaly_flags.append("geo_mismatch")
        if transaction.get("txn_count_1h", 0) >= 5:
            anomaly_flags.append("high_velocity")
        if transaction.get("device_is_new", 0) == 1:
            anomaly_flags.append("new_device")
        if transaction.get("merchant_risk_score", 0) >= 0.5:
            anomaly_flags.append("high_risk_merchant")
        if not anomaly_flags and proba >= 0.5:
            anomaly_flags.append("model_detected_pattern")

        return {
            "transaction_id": transaction.get("transaction_id", "UNKNOWN"),
            "amount": amount,
            "risk_score": round(proba, 8),
            "risk_band": risk_band,
            "anomaly_flags": anomaly_flags,
            "top_features": top_features,
            "raw_context": {k: v for k, v in transaction.items() if k not in self.feature_cols},
        }


if __name__ == "__main__":
    from sample_data import get_test_transactions
    scorer = FraudScorer()
    for txn in get_test_transactions():
        print(json.dumps(scorer.score(txn), indent=2))
