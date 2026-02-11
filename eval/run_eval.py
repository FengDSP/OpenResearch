"""
Run lm-evaluation-harness benchmarks on any model via Tinker.

Usage:
    export TINKER_API_KEY=<your-key>
    uv run python eval/run_eval.py                                          # gsm8k 0-shot, full test set
    uv run python eval/run_eval.py task=hendrycks_math500 limit=50          # MATH-500
    uv run python eval/run_eval.py task=aime24 model=Qwen/Qwen3-4B-Instruct-2507
    uv run python eval/run_eval.py task=gsm8k num_fewshot=5 limit=100
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import chz
import lm_eval

from eval.tinker_lm import TinkerLM


def main(
    model: str = "Qwen/Qwen3-30B-A3B",
    task: str = "gsm8k",
    num_fewshot: int = 0,
    limit: int = 0,
    batch_size: int = 32,
    log_level: str = "INFO",
) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    # All outputs go into a single run directory
    model_short = model.rsplit("/", 1)[-1]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(f"runs/eval/{model_short}_{task}_{num_fewshot}shot_{timestamp}")
    run_dir.mkdir(parents=True, exist_ok=True)

    log_path = run_dir / "requests.jsonl"
    results_path = run_dir / "results.json"

    lm = TinkerLM(model=model, batch_size=batch_size, log_path=str(log_path))

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=[task],
        num_fewshot=num_fewshot,
        limit=limit if limit > 0 else None,
        log_samples=True,
    )

    # Print summary
    task_results = results["results"][task]
    print("=" * 60)
    print(f"Model: {model}")
    print(f"Task: {task} ({num_fewshot}-shot)")
    for metric, value in task_results.items():
        print(f"  {metric}: {value}")
    print("=" * 60)

    # Save full results
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Run directory: {run_dir}")


if __name__ == "__main__":
    chz.entrypoint(main)
