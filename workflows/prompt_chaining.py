"""
Prompt Chaining: 3 sequential LLM calls, each depending on the last.
Fixed shape regardless of risk band -- content adapts, structure doesn't.

    ML output -> [1] summarize context
              -> [2] assess likely fraud type (given summary)
              -> [3] recommend action (given assessment)
"""
from workflows.common import QwenClient, WorkflowRun, safe_json_parse

SYSTEM_PROMPT = (
    "You are a fraud analysis assistant. Always respond with a single, "
    "valid JSON object and no extra commentary."
)


def run(risk_output: dict, client: QwenClient) -> WorkflowRun:
    case_id = risk_output.get("transaction_id", "UNKNOWN")
    wf = WorkflowRun(workflow_name="prompt_chaining", case_id=case_id)

    prompt_1 = (
        "Given this fraud-model output, write a concise 1-2 sentence risk summary.\n\n"
        f"ML output: {risk_output}\n\n"
        'Respond as JSON: {"summary": "..."}'
    )
    text_1, rec_1 = client.call_with_retries("summarize_context", prompt_1, SYSTEM_PROMPT)
    wf.calls.append(rec_1)
    if not rec_1.success:
        wf.success, wf.error = False, f"step 1 failed: {rec_1.error}"
        return wf
    step1 = safe_json_parse(text_1, fallback={"summary": text_1})

    prompt_2 = (
        "Given this risk summary, identify the most likely fraud type and briefly justify it.\n\n"
        f"Risk summary: {step1.get('summary')}\n"
        f"Anomaly flags: {risk_output.get('anomaly_flags')}\n\n"
        'Respond as JSON: {"fraud_type": "...", "justification": "..."}'
    )
    text_2, rec_2 = client.call_with_retries("assess_fraud_type", prompt_2, SYSTEM_PROMPT)
    wf.calls.append(rec_2)
    if not rec_2.success:
        wf.success, wf.error = False, f"step 2 failed: {rec_2.error}"
        return wf
    step2 = safe_json_parse(text_2, fallback={"fraud_type": "unknown", "justification": text_2})

    prompt_3 = (
        "Given this fraud type assessment, recommend one action: BLOCK, REVIEW, or ALLOW, "
        "with a one-sentence rationale.\n\n"
        f"Fraud type: {step2.get('fraud_type')}\n"
        f"Justification: {step2.get('justification')}\n"
        f"Risk score: {risk_output.get('risk_score')}\n\n"
        'Respond as JSON: {"decision": "...", "rationale": "..."}'
    )
    text_3, rec_3 = client.call_with_retries("recommend_action", prompt_3, SYSTEM_PROMPT)
    wf.calls.append(rec_3)
    if not rec_3.success:
        wf.success, wf.error = False, f"step 3 failed: {rec_3.error}"
        return wf
    step3 = safe_json_parse(text_3, fallback={"decision": "REVIEW", "rationale": text_3})

    wf.final_output = {
        "summary": step1.get("summary"),
        "fraud_type": step2.get("fraud_type"),
        "decision": step3.get("decision"),
        "rationale": step3.get("rationale"),
    }
    return wf
