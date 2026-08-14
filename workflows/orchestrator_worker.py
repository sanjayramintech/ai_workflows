"""
Orchestrator-Worker: an orchestrator call DYNAMICALLY selects which
workers are relevant to THIS case (not a fixed list every time) from a
candidate pool, based on the case's anomaly flags. Selected workers run
concurrently; an aggregator combines their findings into a final decision.

This means the number and identity of workers actually used varies case by
case -- a clean low-risk case might only need 1-2 workers, while a case
with several anomaly flags might trigger all 4. The workers actually used
are printed to the terminal for each run.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed

from workflows.common import QwenClient, WorkflowRun, safe_json_parse

SYSTEM_PROMPT = (
    "You are a fraud analysis assistant. Always respond with a single, "
    "valid JSON object and no extra commentary."
)

# Candidate worker pool -- the orchestrator picks a SUBSET of these per case.
WORKER_POOL = {
    "geo_velocity_worker": "Check geographic distance and transaction velocity signals for anomalies.",
    "merchant_risk_worker": "Check the merchant's historical fraud risk profile.",
    "device_session_worker": "Check device fingerprint and session signals for anomalies.",
    "amount_pattern_worker": "Check whether the transaction amount is unusual for this cardholder.",
}

DEFAULT_WORKERS = ["geo_velocity_worker", "merchant_risk_worker"]  # fallback if orchestrator output is unusable


def _run_worker(worker_name: str, risk_output: dict, client: QwenClient):
    task_desc = WORKER_POOL[worker_name]
    prompt = (
        f"As a fraud-review worker ('{worker_name}'), perform this check: {task_desc}\n\n"
        f"ML output: {risk_output}\n\n"
        'Respond as JSON: {"worker": "...", "finding": "...", "risk_signal": "low|medium|high"}'
    )
    text, record = client.call_with_retries(f"worker::{worker_name}", prompt, SYSTEM_PROMPT)
    parsed = None
    if record.success:
        parsed = safe_json_parse(
            text, fallback={"worker": worker_name, "finding": text, "risk_signal": "medium"}
        )
        parsed.setdefault("worker", worker_name)
    return worker_name, parsed, record


def run(risk_output: dict, client: QwenClient) -> WorkflowRun:
    case_id = risk_output.get("transaction_id", "UNKNOWN")
    wf = WorkflowRun(workflow_name="orchestrator_worker", case_id=case_id)

    # --- Step 1: orchestrator dynamically selects relevant workers ------
    orchestrator_prompt = (
        "Given this fraud case, select which of the following workers are "
        "actually relevant to investigate, based on the anomaly flags present. "
        "Only pick workers that matter for THIS case -- don't pick all of them "
        "by default, and don't pick fewer than 1.\n\n"
        f"Available workers:\n"
        + "\n".join(f"- {name}: {desc}" for name, desc in WORKER_POOL.items())
        + f"\n\nML output: {risk_output}\n\n"
        'Respond as JSON: {"workers": ["worker_name", ...]}'
    )
    text_o, rec_o = client.call_with_retries("orchestrator_split", orchestrator_prompt, SYSTEM_PROMPT)
    wf.calls.append(rec_o)
    if not rec_o.success:
        wf.success, wf.error = False, f"orchestrator step failed: {rec_o.error}"
        return wf
    orchestrator_out = safe_json_parse(text_o, fallback={"workers": DEFAULT_WORKERS})
    selected = [w for w in orchestrator_out.get("workers", []) if w in WORKER_POOL]
    if not selected:
        selected = DEFAULT_WORKERS

    wf.meta["workers_used"] = selected
    print(f"    [orchestrator selected workers]: {selected}")

    # --- Step 2: selected workers run concurrently -----------------------
    worker_findings = []
    any_worker_failed = False
    with ThreadPoolExecutor(max_workers=max(1, len(selected))) as pool:
        futures = [pool.submit(_run_worker, w, risk_output, client) for w in selected]
        for fut in as_completed(futures):
            worker_name, parsed, record = fut.result()
            wf.calls.append(record)
            if record.success:
                worker_findings.append(parsed)
            else:
                any_worker_failed = True

    if not worker_findings:
        wf.success, wf.error = False, "all selected workers failed"
        return wf

    # --- Step 3: aggregator combines findings -----------------------------
    aggregator_prompt = (
        "Aggregate these independent worker findings into one final decision "
        "(BLOCK, REVIEW, or ALLOW) with a short rationale.\n\n"
        f"Worker findings: {worker_findings}\n"
        f"Overall ML risk score: {risk_output.get('risk_score')}\n\n"
        'Respond as JSON: {"decision": "...", "rationale": "..."}'
    )
    text_a, rec_a = client.call_with_retries("aggregate_findings", aggregator_prompt, SYSTEM_PROMPT)
    wf.calls.append(rec_a)
    if not rec_a.success:
        wf.success, wf.error = False, f"aggregator step failed: {rec_a.error}"
        return wf
    aggregate_out = safe_json_parse(text_a, fallback={"decision": "REVIEW", "rationale": text_a})

    wf.final_output = {
        "workers_used": selected,
        "worker_findings": worker_findings,
        "partial_failure": any_worker_failed,
        "decision": aggregate_out.get("decision"),
        "rationale": aggregate_out.get("rationale"),
    }
    return wf
