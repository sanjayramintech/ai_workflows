"""
End-to-end pipeline:
  1. Train (or load) the supervised XGBoost fraud model.
  2. Score 3 test transactions -> 3 ML risk outputs.
  3. Run all 3 x 3 = 9 combinations of (input, workflow), single pass each.
  4. Print each combination's result as it runs.
  5. Write a one-page markdown cost/latency/reliability comparison.

Usage:
  python main.py            # dry-run (mocked Qwen responses)
  python main.py --live     # calls real local Qwen via Ollama
  python main.py --train-only
"""
import argparse
import os

import config
from ml.train_model import train as train_model
from report.generate_report import main as run_report


def ensure_model_trained():
    model_ready = os.path.exists(config.MODEL_PATH)
    demo_cases_ready = os.path.exists(config.DEMO_CASES_PATH)
    if not (model_ready and demo_cases_ready):
        if model_ready and not demo_cases_ready:
            print("Model exists but demo cases are missing (older run, before this "
                  "fix) -- retraining to regenerate them...\n")
        else:
            print("No trained model found -- training now...\n")
        train_model()
    else:
        print(f"Using existing trained model at {config.MODEL_PATH}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true",
                         help="Use real local Qwen via Ollama instead of mocked dry-run responses.")
    parser.add_argument("--train-only", action="store_true",
                         help="Only (re)train the ML model, then exit.")
    args = parser.parse_args()

    if args.train_only:
        train_model()
        return

    ensure_model_trained()
    run_report(dry_run=not args.live)


if __name__ == "__main__":
    main()
