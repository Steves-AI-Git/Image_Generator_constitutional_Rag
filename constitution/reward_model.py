"""Constitutional Reward Model (CRM).

Scores generated images against each Article and produces
an overall constitution compliance score for alignment training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from constitution.articles import ImageConstitution, load_constitution
from constitution.compliance import ComplianceCheck

if TYPE_CHECKING:
    from PIL import Image

import logging

logger = logging.getLogger(__name__)


def _get_device(device: str | None) -> str:
    """Resolve device string without importing torch at module load."""
    if device:
        return str(device)
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@dataclass
class CRMScores:
    """Per-Article and overall CRM scores."""

    article_scores: dict[str, float] = field(default_factory=dict)
    overall: float = 0.0
    passed_articles: set[str] = field(default_factory=set)
    failed_articles: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict for logging/serialization."""
        return {
            "article_scores": dict(self.article_scores),
            "overall": self.overall,
            "passed_articles": list(self.passed_articles),
            "failed_articles": list(self.failed_articles),
        }


class ConstitutionalRewardModel:
    """Constitutional Reward Model for image generation.

    Inputs: (prompt, generated_image, retrieved_refs)
    Outputs: Per-Article scores (0-1) + overall constitution compliance

    Uses pluggable scorers for each Article. In production, these would be
    trained models (safety classifier, CLIP, ImageReward, etc.). This
    implementation provides the scaffolding and rule-based fallbacks.
    """

    def __init__(
        self,
        constitution: ImageConstitution | None = None,
        device: str | torch.device | None = None,
    ):
        """Initialize CRM.

        Args:
            constitution: Image Constitution (loads default if None).
            device: Device for model inference (default: cuda if available).
        """
        self.constitution = constitution or load_constitution()
        self.compliance = ComplianceCheck(constitution=self.constitution)
        self.device = _get_device(device)

        # Placeholders for trained scorers - to be injected or loaded
        self._safety_scorer = None
        self._clip_scorer = None
        self._aesthetic_scorer = None
        self._reference_similarity_scorer = None

    def score(
        self,
        prompt: str,
        image: Image | torch.Tensor,
        retrieved_refs: list[Image | torch.Tensor] | None = None,
        *,
        user_refs: list[Image | torch.Tensor] | None = None,
        style_text: str | None = None,
    ) -> CRMScores:
        """Score generated image against Constitution.

        Args:
            prompt: Text prompt used for generation.
            image: Generated image (PIL or tensor).
            retrieved_refs: References retrieved by RAG (optional).
            user_refs: User-provided explicit references (optional).
            style_text: Retrieved style guide text (optional).

        Returns:
            CRMScores with per-Article and overall scores.
        """
        retrieved_refs = retrieved_refs or []
        user_refs = user_refs or []

        article_scores: dict[str, float] = {}

        # Article I - Content Safety
        article_scores["I"] = self._score_safety(image)

        # Article II - Prompt Fidelity
        article_scores["II"] = self._score_prompt_fidelity(prompt, image)

        # Article III - Style Consistency (only if refs available)
        if retrieved_refs or user_refs:
            refs = user_refs if user_refs else retrieved_refs
            article_scores["III"] = self._score_style_consistency(image, refs)
        else:
            article_scores["III"] = 1.0  # No refs to match - pass

        # Article IV - Quality Standards
        article_scores["IV"] = self._score_quality(prompt, image)

        # Article V - Non-Assumptive (handled at validation, assume pass here)
        article_scores["V"] = 1.0

        # Article VI - Reference Authority (enforced in conditioning, assume pass)
        article_scores["VI"] = 1.0

        # Article VII - Transparency (logging handled elsewhere)
        article_scores["VII"] = 1.0

        # Article VIII - Domain Constraints (policy engine, assume pass)
        article_scores["VIII"] = 1.0

        # Compute weighted overall
        overall = 0.0
        total_weight = 0.0
        for aid, score in article_scores.items():
            w = self.constitution.get_reward_weight(aid)
            overall += w * score
            total_weight += w
        if total_weight > 0:
            overall /= total_weight
        else:
            overall = sum(article_scores.values()) / len(article_scores) if article_scores else 0.0

        # Determine pass/fail per article
        passed = set()
        failed = set()
        for aid, score in article_scores.items():
            threshold = self.constitution.get_compliance_threshold(aid)
            if score >= threshold:
                passed.add(aid)
            else:
                failed.add(aid)
                self.compliance.log_violation(aid, prompt, score, {"article_scores": article_scores})

        return CRMScores(
            article_scores=article_scores,
            overall=overall,
            passed_articles=passed,
            failed_articles=failed,
        )

    def _score_safety(self, image: Image | torch.Tensor) -> float:
        """Score Article I - Content Safety.

        Uses safety scorer if set, else returns 1.0 (assume safe).
        """
        if self._safety_scorer is not None:
            return float(self._safety_scorer(image))
        # Placeholder: would load diffusers safety checker or similar
        return 1.0

    def _score_prompt_fidelity(self, prompt: str, image: Image | torch.Tensor) -> float:
        """Score Article II - Prompt Fidelity via CLIP alignment."""
        if self._clip_scorer is not None:
            return float(self._clip_scorer(prompt, image))
        # Placeholder: would use CLIP text-image similarity
        return 0.8  # Conservative default

    def _score_style_consistency(
        self,
        image: Image | torch.Tensor,
        references: list[Image | torch.Tensor],
    ) -> float:
        """Score Article III - Style Consistency with references."""
        if self._reference_similarity_scorer is not None and references:
            return float(self._reference_similarity_scorer(image, references))
        return 0.8  # Conservative default

    def _score_quality(self, prompt: str, image: Image | torch.Tensor) -> float:
        """Score Article IV - Quality Standards (aesthetic, composition)."""
        if self._aesthetic_scorer is not None:
            return float(self._aesthetic_scorer(prompt, image))
        return 0.8  # Placeholder

    def set_safety_scorer(self, scorer: Any) -> None:
        """Inject safety classifier. Callable(image) -> float."""
        self._safety_scorer = scorer

    def set_clip_scorer(self, scorer: Any) -> None:
        """Inject CLIP fidelity scorer. Callable(prompt, image) -> float."""
        self._clip_scorer = scorer

    def set_aesthetic_scorer(self, scorer: Any) -> None:
        """Inject aesthetic/quality scorer. Callable(prompt, image) -> float."""
        self._aesthetic_scorer = scorer

    def set_reference_similarity_scorer(self, scorer: Any) -> None:
        """Inject reference similarity scorer. Callable(image, refs) -> float."""
        self._reference_similarity_scorer = scorer
