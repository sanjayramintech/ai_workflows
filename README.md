# Fraud AI Workflows: Prompt Chaining vs Routing vs Orchestrator-Worker

An ML fraud-scoring stage feeds the **same structured risk output** into
three LLM agentic-workflow patterns, run locally via **Qwen + Ollama**.
3 test transactions x 3 workflows = 9 single-pass runs, printed live to the
terminal, followed by a one-page cost/latency/reliability comparison.

## 1. Setup

```bash
pip install -r requirements.txt
```

### ML data
Download the real dataset from Kaggle:
**https://www.kaggle.com/mlg-ulb/creditcardfraud**
and place `creditcard.csv` in `data/creditcard.csv`.

Without it, `ml/train_model.py` automatically falls back to a synthetic
dataset with interpretable business features (amount, geo_distance_km,
txn_count_1h, ...) so the project still runs end-to-end. This is
deliberate: Kaggle's `V1..V28` columns are PCA-anonymized and can't be
meaningfully hand-crafted for the 3 demo transactions in `sample_data.py`
— so if you do swap in the real CSV, retrain (`python main.py --train-only`)
and note the 3 demo transactions will no longer map onto the model's real
features (you'd need real rows from the CSV instead for a live demo).

### Qwen via Ollama (for `--live` mode)
```bash
ollama pull qwen2.5:7b
ollama serve
```
Default mode (no `--live`) uses deterministic **mocked** Qwen responses —
useful for testing the workflow logic without Ollama running, but note the
mocked decisions are randomized and won't track actual case risk. Use
`--live` for decisions that genuinely reason about the input.

## 2. Run

```bash
python main.py          # dry-run, mocked Qwen responses
python main.py --live   # real local Qwen via Ollama
python main.py --train-only   # just (re)train the ML model
```

Output:
- Console: for each of the 3 inputs — the transaction, the ML risk output,
  then all 3 workflows' results (including which workers the
  Orchestrator-Worker pattern actually selected for that case).
- `output/comparison_report.md`: the 9-row comparison table, per-workflow
  averages, a decision-agreement check (do all 3 workflows agree on the
  same input?), and a written trade-off summary.

### Troubleshooting `--live`
"Could not reach Ollama" — run `ollama serve` in a separate terminal and
confirm `ollama pull qwen2.5:7b` finished. The script checks connectivity
up front and fails fast with this message rather than hanging.

## 3. Project layout

```
config.py                    Central settings (model, cost/token)
sample_data.py                The 3 test transactions
ml/
  train_model.py             Trains XGBoost (Kaggle CSV or synthetic fallback)
  model.py                   FraudScorer: transaction -> risk JSON
workflows/
  common.py                  QwenClient (Ollama wrapper), cost/latency/retry tracking
  prompt_chaining.py         3 sequential calls: summarize -> assess -> recommend
  routing.py                 2 calls: confirm risk band -> specialist prompt
  orchestrator_worker.py     Orchestrator dynamically picks 1-4 workers -> aggregator
report/
  generate_report.py         Runs the 9 combinations, writes the markdown report
main.py                      CLI entry point
data/                        Put creditcard.csv here (optional)
output/                      comparison_report.md lands here
```

## 4. How each workflow differs internally

**Prompt Chaining** — fixed 3-call sequence every time, regardless of risk
band: summarize context -> assess fraud type -> recommend action, each
step feeding the next.

**Routing** — 2 calls: first confirms/refines the risk band (low/medium/
high), then hands off to ONE specialist prompt written for that band.
Cheapest by design; the band-confirmation call is a single point of
failure.

**Orchestrator-Worker** — the orchestrator call picks which of 4 candidate
workers (`geo_velocity_worker`, `merchant_risk_worker`,
`device_session_worker`, `amount_pattern_worker`) are actually relevant to
THIS case, based on its anomaly flags — so a clean case might only spawn 2
workers while a heavily-flagged case spawns all 4. Selected workers run
concurrently; an aggregator combines their findings. Highest cost, most
auditable, and the only pattern whose own cost scales with case
complexity.

## 5. Notes on the metrics

- **Cost**: $0.025/1K tokens (prompt + completion), applied to real token
  counts from Ollama. Local inference is technically free — this is a
  notional rate so the three patterns compare as if billed like a hosted
  API.
- **Latency**: real wall-clock time per call, summed per workflow run.
  Orchestrator-Worker's workers run concurrently (thread pool), so its
  total isn't simply the sum of all worker latencies.
- **Reliability**: shown per-run as success/failure + retry count, not a
  simulated statistic — this project runs each (input, workflow) pair once,
  not repeated trials, so "reliability" here is about architecture (call
  count = failure surface) rather than a measured success rate.
