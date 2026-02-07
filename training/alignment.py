"""Alignment training (DDPO/DPO) with CRM reward."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable

import torch

from constitution.reward_model import ConstitutionalRewardModel

logger = logging.getLogger(__name__)


class AlignmentTrainer:
    """DDPO/DPO-style alignment trainer for diffusion models.

    Uses Constitutional Reward Model (CRM) as reward signal.
    Supports curriculum: start with high-confidence prompts.
    """

    def __init__(
        self,
        diffusion_pipeline: Any,
        crm: ConstitutionalRewardModel | None = None,
        *,
        reward_weight: float = 1.0,
        device: str | torch.device | None = None,
    ):
        """Initialize alignment trainer.

        Args:
            diffusion_pipeline: Diffusion pipeline (e.g. DiffusionPipelineWrapper).
            crm: Constitutional Reward Model for reward signal.
            reward_weight: Scale factor for CRM reward.
            device: Training device.
        """
        self.pipeline = diffusion_pipeline
        self.crm = crm or ConstitutionalRewardModel()
        self.reward_weight = reward_weight
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def compute_reward(
        self,
        prompt: str,
        image: Any,
        retrieved_refs: list[Any] | None = None,
    ) -> float:
        """Compute CRM reward for generated image.

        Args:
            prompt: Text prompt.
            image: Generated image (PIL or tensor).
            retrieved_refs: Optional RAG-retrieved references.

        Returns:
            Scalar reward (higher = better).
        """
        scores = self.crm.score(prompt, image, retrieved_refs=retrieved_refs)
        return float(scores.overall) * self.reward_weight

    def train_step(
        self,
        prompt: str,
        *,
        retrieved_refs: list[Any] | None = None,
    ) -> dict[str, float]:
        """Single DDPO-style step.

        In full DDPO: sample trajectory (denoising steps), compute reward,
        policy gradient update. This is scaffolding.

        Args:
            prompt: Text prompt.
            retrieved_refs: Optional RAG refs.

        Returns:
            Dict with reward, loss, etc.
        """
        # Generate image (pipeline returns dict with 'image' or raw image)
        result = self.pipeline.generate(
            prompt,
            validate_before=False,
            user_refs=retrieved_refs if isinstance(retrieved_refs, list) else None,
        )
        image = result.get("image") if isinstance(result, dict) else result
        if image is None:
            return {"reward": 0.0, "loss": 0.0}

        reward = self.compute_reward(prompt, image, retrieved_refs)

        # DDPO would: backprop through denoising, weighted by reward
        # Placeholder: no actual gradient step
        return {"reward": reward, "loss": 0.0}

    def train(
        self,
        prompts: list[str],
        *,
        steps: int | None = None,
        curriculum: bool = True,
        output_dir: str | Path = "checkpoints/alignment",
    ) -> None:
        """Alignment training loop.

        Args:
            prompts: List of prompts (curriculum ordered if curriculum=True).
            steps: Max steps (default: len(prompts)).
            curriculum: Use prompt order as curriculum.
            output_dir: Checkpoint directory.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        steps = steps or len(prompts)
        total_reward = 0.0
        n_done = 0

        for i in range(steps):
            idx = i % len(prompts) if prompts else 0
            prompt = prompts[idx] if prompts else "a photo"
            out = self.train_step(prompt)
            total_reward += out["reward"]
            n_done += 1
            if (i + 1) % 10 == 0:
                logger.info("Step %d: avg_reward=%.4f", i + 1, total_reward / n_done)

        logger.info("Alignment training complete. Avg reward=%.4f", total_reward / n_done if n_done else 0)
