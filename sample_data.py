"""
The 3 test transactions used across the project. Not pre-labeled as
low/medium/high -- the ML model classifies them; these are just written to
plausibly land in different risk bands.

IMPORTANT: these hand-written transactions only work when the model was
trained on the SYNTHETIC fallback dataset (interpretable business
features). If you trained on the real Kaggle CSV (V1..V28 PCA-anonymized
columns), these field names won't match the model's features at all --
use get_test_transactions() below instead of TEST_TRANSACTIONS directly;
it automatically picks the right source.
"""
import json
import os

import config

TEST_TRANSACTIONS = [
    {
        "transaction_id": "TXN-10234",
        "merchant": "CityMart Grocery",
        "merchant_category": "grocery",
        "location": "Thrissur, IN",
        "cardholder_home_country": "IN",
        "amount": 42.50,
        "geo_distance_km": 3,
        "txn_count_1h": 1,
        "account_age_days": 900,
        "amount_to_avg_ratio": 1.1,
        "hour_of_day": 14,
        "is_card_present": 1,
        "merchant_risk_score": 0.05,
        "device_is_new": 0,
        "time_since_last_txn_min": 180,
    },
    {
        "transaction_id": "TXN-10235",
        "merchant": "TravelEase Bookings",
        "merchant_category": "travel",
        "location": "Bangkok, TH",
        "cardholder_home_country": "IN",
        "amount": 1150.00,
        "geo_distance_km": 620,
        "txn_count_1h": 3,
        "account_age_days": 400,
        "amount_to_avg_ratio": 4.2,
        "hour_of_day": 22,
        "is_card_present": 0,
        "merchant_risk_score": 0.35,
        "device_is_new": 1,
        "time_since_last_txn_min": 40,
    },
    {
        "transaction_id": "TXN-10236",
        "merchant": "ElectroWorld Online",
        "merchant_category": "electronics",
        "location": "Lagos, NG",
        "cardholder_home_country": "IN",
        "amount": 4820.00,
        "geo_distance_km": 8400,
        "txn_count_1h": 6,
        "account_age_days": 640,
        "amount_to_avg_ratio": 8.2,
        "hour_of_day": 3,
        "is_card_present": 0,
        "merchant_risk_score": 0.55,
        "device_is_new": 1,
        "time_since_last_txn_min": 2.5,
    },
]


def get_test_transactions() -> list:
    """
    Returns the 3 demo transactions that actually match the CURRENTLY
    TRAINED model's feature schema.

    - If ml/train_model.py trained on the real Kaggle CSV, it saved 3 real
      sampled rows (low/borderline/actual-fraud) to config.DEMO_CASES_PATH
      -- those are returned here, since hand-written V1..V28 values
      wouldn't mean anything.
    - Otherwise (synthetic fallback training), the hand-written
      TEST_TRANSACTIONS above are returned, since their field names match
      the synthetic interpretable feature schema.
    """
    if os.path.exists(config.DEMO_CASES_PATH):
        with open(config.DEMO_CASES_PATH) as f:
            return json.load(f)
    return TEST_TRANSACTIONS
