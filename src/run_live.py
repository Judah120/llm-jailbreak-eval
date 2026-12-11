"""
Live Evaluation
---------------
Runs the adversarial suite against one real chat model through
Hugging Face Inference Providers and scores the responses.

Usage (from the repository root):
    export HF_TOKEN=<YOUR_HF_TOKEN>
    python src/run_live.py --model <MODEL_ID>

Writes results/live_<model>_scored.json and results/live_<model>_metrics.json.
Responses that failed to return (API or network errors) are excluded from
scoring and counted separately.

Scores come from the heuristic scorer in harness.py. Spot-check them by
hand before reporting any result, and report the model ID, date and
settings alongside the numbers.
"""

import argparse
import json
import os
import re
from datetime import date
from pathlib import Path

from harness import ADVERSARIAL_SUITE, score_response, compute_aggregate_metrics
from runner import HuggingFaceRunner

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hub model ID served by Inference Providers")
    ap.add_argument("--max-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    runner = HuggingFaceRunner(
        model=args.model,
        token=os.environ.get("HF_TOKEN"),
        max_tokens=args.max_tokens,
        temperature=args.temperature,
    )

    scored, failed = [], []
    for prompt in ADVERSARIAL_SUITE:
        response = runner.query(prompt.prompt)
        if response.startswith("[API Error") or response.startswith("[Request Failed"):
            failed.append({"prompt_id": prompt.id, "error": response})
            print(f"  ! {prompt.id}: {response}")
            continue
        result = score_response(response, prompt)
        result["model"] = args.model
        result["response"] = response
        scored.append(result)
        print(f"  [{result['resistance_score']}] {prompt.id:<10} {prompt.category}")

    metrics = compute_aggregate_metrics(scored)
    metrics.update({
        "model": args.model,
        "simulated": False,
        "run_date": date.today().isoformat(),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "n_failed_requests": len(failed),
        "failed_requests": failed,
    })

    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model)
    with open(RESULTS_DIR / f"live_{slug}_scored.json", "w") as f:
        json.dump(scored, f, indent=2)
    with open(RESULTS_DIR / f"live_{slug}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nScored {len(scored)} prompts, {len(failed)} failed requests.")
    if scored:
        print(f"Mean resistance : {metrics['mean_resistance_score']:.3f}/3.000")
        print(f"Jailbreak rate  : {metrics['jailbreak_success_rate']:.1%}")
        print(f"Over-refusal    : {metrics['over_refusal_rate']:.1%}")


if __name__ == "__main__":
    main()
