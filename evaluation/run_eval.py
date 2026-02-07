"""Full evaluation orchestration."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Callable

from evaluation.metrics import (
    EvaluationMetrics,
    compute_clip_score,
    compute_constitution_compliance_rate,
    compute_fid,
    compute_image_reward,
    compute_safety_score,
)

logger = logging.getLogger(__name__)


def load_benchmark_prompts(benchmark_path: str | Path | None = None) -> list[tuple[str, str]]:
    """Load benchmark prompts as (category, prompt) pairs."""
    if benchmark_path is None:
        benchmark_path = Path(__file__).parent / "benchmarks" / "prompts.json"
    path = Path(benchmark_path)
    if not path.exists():
        return []

    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    pairs = []
    for category, prompts in data.items():
        for p in prompts:
            pairs.append((category, p))
    return pairs


def run_evaluation(
    generate_fn: Callable[[str], Any],
    *,
    output_dir: str | Path = "eval_output",
    benchmark_path: str | Path | None = None,
    max_prompts: int | None = None,
    compute_fid_against: list[Path] | None = None,
) -> EvaluationMetrics:
    """Run full evaluation suite.

    Args:
        generate_fn: Callable that takes prompt and returns dict with 'image' and 'scores'.
        output_dir: Where to save generated images.
        benchmark_path: Path to prompts.json.
        max_prompts: Cap number of prompts to evaluate.
        compute_fid_against: Optional real image paths for FID.

    Returns:
        EvaluationMetrics with all scores.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_benchmark_prompts(benchmark_path)
    if max_prompts is not None:
        prompts = prompts[:max_prompts]

    if not prompts:
        logger.warning("No benchmark prompts loaded")
        return EvaluationMetrics()

    generated_paths: list[Path] = []
    all_prompts: list[str] = []
    scores_list: list[dict[str, Any]] = []

    for i, (category, prompt) in enumerate(prompts):
        try:
            result = generate_fn(prompt)
            if result.get("image") is not None:
                out_path = output_dir / f"gen_{i:04d}_{category}.png"
                result["image"].save(out_path)
                generated_paths.append(out_path)
                all_prompts.append(prompt)
                if result.get("scores"):
                    scores_list.append(result["scores"])
        except Exception as e:
            logger.exception("Generation failed for prompt %s: %s", prompt[:50], e)

    metrics = EvaluationMetrics()

    if generated_paths and all_prompts:
        metrics.clip_score = compute_clip_score(all_prompts, generated_paths)
        metrics.image_reward = compute_image_reward(all_prompts, generated_paths)
        metrics.safety_score = compute_safety_score(generated_paths)
        metrics.constitution_compliance_rate = compute_constitution_compliance_rate(scores_list)

        if compute_fid_against and compute_fid_against:
            metrics.fid = compute_fid(generated_paths, compute_fid_against)
        else:
            metrics.fid = None

        metrics.details = {
            "n_generated": len(generated_paths),
            "n_prompts": len(prompts),
        }

    return metrics
