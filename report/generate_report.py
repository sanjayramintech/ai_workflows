"""
Runs 3 test transactions x 3 workflows = 9 single-pass combinations.
Prints each combination's result to the terminal as it runs, then writes a
one-page markdown comparison of cost, latency, and reliability, plus a
short trade-off summary, to output/comparison_report.md.
"""
import json
import os
import sys
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) + "/..")
import config  # noqa: E402
from workflows.common import QwenClient  # noqa: E402
from workflows import prompt_chaining, routing, orchestrator_worker  # noqa: E402
from sample_data import get_test_transactions  # noqa: E402

WORKFLOWS = {
    "Prompt Chaining": prompt_chaining,
    "Routing": routing,
    "Orchestrator-Worker": orchestrator_worker,
}

WORKFLOW_NOTES = {
    "Prompt Chaining": (
        "Fixed 3-call sequence regardless of risk band; each step depends on the "
        "previous one's output. Easiest to trace/debug, but latency is additive "
        "and a failure at any step blocks the whole chain."
    ),
    "Routing": (
        "2 calls: confirm risk band, then hand off to a specialist prompt for "
        "that band. Cheapest and fastest, but the band-confirmation call is a "
        "single point of failure -- get it wrong and the wrong specialist runs."
    ),
    "Orchestrator-Worker": (
        "Orchestrator dynamically selects 1-4 relevant workers per case (not a "
        "fixed set), runs them concurrently, then aggregates. Most calls "
        "(highest cost), but each sub-finding is independently inspectable, and "
        "wall-clock latency benefits from parallel workers."
    ),
}


def run_all_combinations(scorer):
    """Runs each of the 3 test transactions through all 3 workflows once.
    Returns (risk_outputs: list[dict], results: dict[workflow_name -> list[WorkflowRun]])."""
    client = QwenClient(dry_run=scorer.dry_run)
    if not scorer.dry_run:
        ok, msg = client.check_connection()
        if not ok:
            print(f"\n[ERROR] {msg}\n")
            raise SystemExit(1)

    risk_outputs = []
    results = {name: [] for name in WORKFLOWS}

    for i, txn in enumerate(get_test_transactions(), start=1):
        risk_output = scorer.score(txn)
        risk_outputs.append(risk_output)

        print("=" * 60)
        print(f"INPUT {i}")
        print("=" * 60)
        print(json.dumps(txn, indent=2))
        print("\nML Output:")
        print(json.dumps(risk_output, indent=2))
        print()

        for name, module in WORKFLOWS.items():
            run_result = module.run(risk_output, client)
            results[name].append(run_result)
            status = "success" if run_result.success else f"FAILED ({run_result.error})"
            print(f"  -> {name:<21} | decision: {str(run_result.final_output.get('decision') if run_result.final_output else '-'):<7} "
                  f"| cost: ${run_result.total_cost_usd:.4f} | latency: {run_result.total_latency_sec:.2f}s "
                  f"| calls: {run_result.num_calls} | status: {status}")
        print()

    return risk_outputs, results


def render_markdown(risk_outputs, results, dry_run: bool) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = []
    lines.append("# AI Workflow Comparison: Fraud Case Triage")
    lines.append("")
    lines.append(f"_Generated {ts} | Model: `{config.QWEN_MODEL}` via Ollama "
                  f"{'(DRY RUN / mocked responses)' if dry_run else '(local)'} "
                  f"| Cost basis: ${config.COST_PER_1K_TOKENS}/1K tokens | "
                  f"3 inputs x 3 workflows = 9 runs, single pass each_")
    lines.append("")

    lines.append("## Inputs and ML risk scores")
    lines.append("")
    lines.append("| Input | Transaction ID | Amount | Risk Score | Risk Band | Anomaly Flags |")
    lines.append("|---|---|---|---|---|---|")
    for i, ro in enumerate(risk_outputs, start=1):
        flags = ", ".join(ro.get("anomaly_flags", [])) or "-"
        lines.append(f"| {i} | {ro['transaction_id']} | ${ro.get('amount', '-')} "
                      f"| {ro['risk_score']} | {ro['risk_band']} | {flags} |")
    lines.append("")

    lines.append("## Cost / Latency / Reliability -- all 9 runs")
    lines.append("")
    lines.append("| Input | Workflow | Decision | Cost | Latency | Calls | Status |")
    lines.append("|---|---|---|---|---|---|---|")
    for i in range(len(risk_outputs)):
        for name in WORKFLOWS:
            r = results[name][i]
            decision = r.final_output.get("decision") if r.final_output else "-"
            status = "success" if r.success else f"failed ({r.error})"
            extra = ""
            if name == "Orchestrator-Worker" and r.meta.get("workers_used"):
                extra = f" _(workers: {', '.join(r.meta['workers_used'])})_"
            lines.append(f"| {i+1} | {name}{extra} | {decision} | ${r.total_cost_usd:.4f} "
                          f"| {r.total_latency_sec:.2f}s | {r.num_calls} | {status} |")
    lines.append("")

    lines.append("## Per-workflow averages (across the 3 inputs)")
    lines.append("")
    lines.append("| Workflow | Avg Cost | Avg Latency | Avg Calls | Success Rate |")
    lines.append("|---|---|---|---|---|")
    for name in WORKFLOWS:
        runs = results[name]
        n = len(runs)
        succ = sum(1 for r in runs if r.success)
        avg_cost = sum(r.total_cost_usd for r in runs) / n
        avg_latency = sum(r.total_latency_sec for r in runs) / n
        avg_calls = sum(r.num_calls for r in runs) / n
        lines.append(f"| {name} | ${avg_cost:.4f} | {avg_latency:.2f}s | {avg_calls:.1f} | {succ}/{n} |")
    lines.append("")

    lines.append("## Decision agreement across workflows (same input, different reasoning)")
    lines.append("")
    for i in range(len(risk_outputs)):
        decisions = {
            name: (results[name][i].final_output.get("decision") if results[name][i].final_output else "N/A")
            for name in WORKFLOWS
        }
        unique = set(decisions.values())
        agree = "AGREE" if len(unique) == 1 else "DISAGREE"
        lines.append(f"- **Input {i+1}** ({risk_outputs[i]['risk_band']} risk): {decisions} -> **{agree}**")
    lines.append("")

    lines.append("## Trade-off notes")
    lines.append("")
    for name, note in WORKFLOW_NOTES.items():
        lines.append(f"- **{name}**: {note}")
    lines.append("")

    lines.append("## Recommendation")
    lines.append("")
    lines.append(
        "- **Routing** is cheapest and fastest -- best for high-volume, "
        "low-ambiguity triage where a wrong band-confirmation is an acceptable "
        "risk.\n"
        "- **Orchestrator-Worker** costs the most but scales its own effort to "
        "the case (fewer workers for clean cases, more for flagged ones) and "
        "gives an auditable trail -- best when a wrong decision is expensive.\n"
        "- **Prompt Chaining** is the middle ground: fixed cost regardless of "
        "case complexity, valuable mainly for its visible step-by-step "
        "reasoning trail rather than for being cheapest or fastest."
    )
    lines.append("")

    return "\n".join(lines)


def main(dry_run: bool = True):
    from ml.model import FraudScorer

    scorer = FraudScorer()
    scorer.dry_run = dry_run  # stashed for run_all_combinations to read

    risk_outputs, results = run_all_combinations(scorer)
    md = render_markdown(risk_outputs, results, dry_run=dry_run)

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    out_path = os.path.join(config.OUTPUT_DIR, "comparison_report.md")
    with open(out_path, "w") as f:
        f.write(md)

    print(f"Report written to {out_path}")
    return out_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="Use real local Ollama instead of dry-run mocks.")
    args = parser.parse_args()
    main(dry_run=not args.live)
