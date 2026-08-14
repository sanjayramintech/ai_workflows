"""
Shared infrastructure used by all three workflow implementations:
  - QwenClient: talks to a local Qwen model via Ollama's REST API
  - CallRecord / WorkflowRun: track latency, token cost, and success/
    failure for every LLM call, so the final report can compare workflows
    fairly
"""
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import config  # noqa: E402


@dataclass
class CallRecord:
    step_name: str
    latency_sec: float
    prompt_tokens: int
    completion_tokens: int
    success: bool
    retries: int
    error: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cost_usd(self) -> float:
        return (self.total_tokens / 1000.0) * config.COST_PER_1K_TOKENS


@dataclass
class WorkflowRun:
    workflow_name: str
    case_id: str
    calls: list = field(default_factory=list)  # list[CallRecord]
    final_output: dict | None = None
    success: bool = True
    error: str | None = None
    meta: dict = field(default_factory=dict)  # e.g. {"workers_used": [...]}

    @property
    def total_latency_sec(self) -> float:
        return sum(c.latency_sec for c in self.calls)

    @property
    def total_cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def total_tokens(self) -> int:
        return sum(c.total_tokens for c in self.calls)

    @property
    def num_calls(self) -> int:
        return len(self.calls)

    @property
    def total_retries(self) -> int:
        return sum(c.retries for c in self.calls)


class QwenClient:
    """
    Thin wrapper around Ollama's /api/generate endpoint for a local Qwen
    model (e.g. qwen2.5:7b). Set dry_run=True to use deterministic mock
    responses instead of hitting Ollama -- useful for testing workflow
    logic and report generation without a running Ollama instance.
    """

    def __init__(self, model: str = None, base_url: str = None, dry_run: bool = False):
        self.model = model or config.QWEN_MODEL
        self.base_url = base_url or config.OLLAMA_BASE_URL
        self.dry_run = dry_run

    # -- connectivity -------------------------------------------------
    def check_connection(self) -> tuple[bool, str]:
        if self.dry_run:
            return True, ""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            if not any(self.model in m or m in self.model for m in models):
                return False, (
                    f"Ollama is running at {self.base_url}, but model '{self.model}' "
                    f"was not found. Pull it first:\n    ollama pull {self.model}\n"
                    f"Models available: {models or '(none)'}"
                )
            return True, ""
        except requests.exceptions.RequestException as e:
            return False, (
                f"Could not reach Ollama at {self.base_url} ({e}).\n"
                "  -> Is Ollama installed and running? Try:\n       ollama serve\n"
                f"  -> And make sure the model is pulled:\n       ollama pull {self.model}\n"
                "  -> Or drop --live to use mocked dry-run responses instead."
            )

    # -- mock responses (dry-run mode) ---------------------------------
    def _mock_response(self, prompt: str, step_name: str = "") -> str:
        """Keyed off step_name (not prompt text) so overlapping wording
        across steps (e.g. the word 'subtask' appearing in a worker
        prompt) can't cause the wrong mock to fire."""
        time.sleep(random.uniform(0.15, 0.45))
        step = step_name.lower()

        if step == "summarize_context":
            return json.dumps({"summary": "Transaction flagged with elevated risk signals by the anomaly model."})
        if step == "assess_fraud_type":
            return json.dumps({
                "fraud_type": random.choice(["card_not_present_fraud", "account_takeover", "benign_outlier"]),
                "justification": "Flags and risk score align with this pattern.",
            })
        if step == "recommend_action":
            return json.dumps({
                "decision": random.choice(["BLOCK", "REVIEW", "ALLOW"]),
                "rationale": "Based on the assessed fraud type and risk score.",
            })
        if step == "confirm_risk_band":
            return json.dumps({
                "confirmed_band": random.choice(["low", "medium", "high"]),
                "justification": "Risk score and anomaly flags support this band.",
            })
        if step.startswith("specialist_"):
            return json.dumps({
                "decision": random.choice(["BLOCK", "REVIEW", "ALLOW"]),
                "rationale": "Specialist review for this risk band supports this decision.",
            })
        if step == "orchestrator_split":
            # Mock still picks a plausible subset, mirroring dynamic selection.
            pool = ["geo_velocity_worker", "merchant_risk_worker", "device_session_worker", "amount_pattern_worker"]
            chosen = random.sample(pool, k=random.randint(2, len(pool)))
            return json.dumps({"workers": chosen})
        if step.startswith("worker::"):
            worker_name = step_name.split("::", 1)[1] if "::" in step_name else "worker"
            return json.dumps({
                "worker": worker_name,
                "finding": f"{worker_name} found signals consistent with the case's risk profile.",
                "risk_signal": random.choice(["low", "medium", "high"]),
            })
        if step == "aggregate_findings":
            return json.dumps({
                "decision": random.choice(["BLOCK", "REVIEW", "ALLOW"]),
                "rationale": "Aggregated across all worker findings.",
            })
        return json.dumps({"decision": "REVIEW", "rationale": "Fallback mock response."})

    # -- real call ------------------------------------------------------
    def call(self, prompt: str, system: str = "", step_name: str = "") -> tuple[str, int, int]:
        if self.dry_run:
            text = self._mock_response(prompt, step_name=step_name)
            return text, max(1, len(prompt) // 4), max(1, len(text) // 4)

        if random.random() < config.SIMULATED_CALL_FAILURE_RATE and self.dry_run:
            raise RuntimeError("simulated transient failure")

        payload = {"model": self.model, "prompt": prompt, "system": system, "stream": False}
        resp = requests.post(f"{self.base_url}/api/generate", json=payload, timeout=90)
        resp.raise_for_status()
        data = resp.json()
        text = data.get("response", "")
        prompt_tokens = data.get("prompt_eval_count", max(1, len(prompt) // 4))
        completion_tokens = data.get("eval_count", max(1, len(text) // 4))
        return text, prompt_tokens, completion_tokens

    def call_with_retries(self, step_name: str, prompt: str, system: str = "",
                           max_retries: int = None) -> tuple[str, CallRecord]:
        max_retries = config.MAX_RETRIES if max_retries is None else max_retries
        attempt = 0
        start = time.time()
        last_error = None
        while attempt <= max_retries:
            try:
                text, p_tok, c_tok = self.call(prompt, system=system, step_name=step_name)
                latency = time.time() - start
                return text, CallRecord(
                    step_name=step_name, latency_sec=latency,
                    prompt_tokens=p_tok, completion_tokens=c_tok,
                    success=True, retries=attempt,
                )
            except Exception as e:  # noqa: BLE001
                last_error = str(e)
                attempt += 1
        latency = time.time() - start
        return "", CallRecord(
            step_name=step_name, latency_sec=latency,
            prompt_tokens=0, completion_tokens=0,
            success=False, retries=attempt - 1, error=last_error,
        )


def safe_json_parse(text: str, fallback: dict = None) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:]
    try:
        return json.loads(cleaned)
    except (json.JSONDecodeError, ValueError):
        return fallback if fallback is not None else {"raw_text": text}
