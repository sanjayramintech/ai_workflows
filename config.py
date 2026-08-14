"""
Central configuration for the fraud AI workflows project.
"""
import os

# --- Qwen (local, via Ollama) ---
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
QWEN_MODEL = os.environ.get("QWEN_MODEL", "qwen2.5:7b")

# --- Cost model ---
# Notional $/1K tokens, applied to real token counts so the three workflows
# can be compared on a $ basis as if billed like a hosted API.
COST_PER_1K_TOKENS = 0.025

# --- Paths ---
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
KAGGLE_CSV_PATH = os.path.join(DATA_DIR, "creditcard.csv")
MODEL_DIR = os.path.join(PROJECT_ROOT, "ml", "artifacts")
MODEL_PATH = os.path.join(MODEL_DIR, "fraud_xgb_model.json")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
FEATURES_PATH = os.path.join(MODEL_DIR, "feature_columns.json")
DEMO_CASES_PATH = os.path.join(MODEL_DIR, "demo_cases.json")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

# --- Reliability ---
MAX_RETRIES = 2
# Simulated transient per-call failure rate, used only in dry-run mode so
# the "status" column can meaningfully show retries/failures even without
# a live model to occasionally misbehave.
SIMULATED_CALL_FAILURE_RATE = 0.04
