"""
Routing: 2 LLM calls.
  Call 1: confirm/refine the ML model's risk band (low/medium/high)
  Call 2: hand off to a specialist prompt chosen by that confirmed band

Cheapest of the three by design, but Call 1 is a single point of failure --
if it misjudges the band, the wrong specialist prompt runs.
"""
from workflows.common import QwenClient, WorkflowRun, safe_json_parse

SYSTEM_PROMPT = (
    "You are a fraud analysis assistant. Always respond with a single, "
    "valid JSON object and no extra commentary."
)

SPECIALIST_PROMPTS = {
    "low": (
        "As a low-risk reviewer, quickly confirm whether this transaction is "
        "likely benign, with minimal additional checks."
    ),
    "medium": (
        "As a medium-risk reviewer, weigh the specific anomaly flags carefully "
        "before deciding -- don't default to either extreme without justification."
    ),
    "high": (
        "As a high-risk reviewer, assume high stakes. Justify your decision "
        "rigorously and prefer BLOCK or REVIEW over ALLOW unless evidence "
        "clearly supports allowing the transaction."
    ),
}


def run(risk_output: dict, client: QwenClient) -> WorkflowRun:
    case_id = risk_output.get("transaction_id", "UNKNOWN")
    wf = WorkflowRun(workflow_name="routing", case_id=case_id)

    prompt_1 = (
        "Given this ML risk assessment, confirm the risk category (low, medium, "
        "or high) and briefly justify it. You may disagree with the model's band "
        "if the evidence suggests otherwise.\n\n"
        f"ML output: {risk_output}\n\n"
        'Respond as JSON: {"confirmed_band": "low|medium|high", "justification": "..."}'
    )
    text_1, rec_1 = client.call_with_retries("confirm_risk_band", prompt_1, SYSTEM_PROMPT)
    wf.calls.append(rec_1)
    if not rec_1.success:
        wf.success, wf.error = False, f"routing step failed: {rec_1.error}"
        return wf
    step1 = safe_json_parse(text_1, fallback={"confirmed_band": risk_output.get("risk_band", "medium"),
                                               "justification": text_1})
    band = step1.get("confirmed_band", "medium")
    if band not in SPECIALIST_PROMPTS:
        band = "medium"

    prompt_2 = (
        f"{SPECIALIST_PROMPTS[band]}\n\n"
        f"ML output: {risk_output}\n\n"
        'Respond as JSON: {"decision": "BLOCK|REVIEW|ALLOW", "rationale": "..."}'
    )
    text_2, rec_2 = client.call_with_retries(f"specialist_{band}", prompt_2, SYSTEM_PROMPT)
    wf.calls.append(rec_2)
    if not rec_2.success:
        wf.success, wf.error = False, f"specialist step failed: {rec_2.error}"
        return wf
    step2 = safe_json_parse(text_2, fallback={"decision": "REVIEW", "rationale": text_2})

    wf.final_output = {
        "confirmed_band": band,
        "band_justification": step1.get("justification"),
        "decision": step2.get("decision"),
        "rationale": step2.get("rationale"),
    }
    return wf
