"""Main generation pipeline: prompt -> RAG -> constitution -> diffusion."""

from __future__ import annotations

import logging
from typing import Any

from constitution import ComplianceCheck, ConstitutionalRewardModel, validate_prompt
from models.diffusion import DiffusionPipelineWrapper
from rag import ConditioningFuser, RAGRetriever, ReferenceIndex, RetrievalResult

logger = logging.getLogger(__name__)


class ImageGeneratorPipeline:
    """End-to-end pipeline with Constitutional + RAG wrap."""

    def __init__(
        self,
        *,
        model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        index_path: str | None = None,
    ):
        """Initialize pipeline.

        Args:
            model_id: Diffusion model ID.
            index_path: Optional path to RAG index.
        """
        self.compliance = ComplianceCheck()
        self.crm = ConstitutionalRewardModel()
        self.retriever = RAGRetriever(
            index=ReferenceIndex(index_path=index_path) if index_path else None,
        )
        self.fuser = ConditioningFuser()
        self.diffusion = DiffusionPipelineWrapper(model_id=model_id)

    def generate(
        self,
        prompt: str,
        *,
        validate_before: bool = True,
        user_refs: list[dict[str, Any]] | None = None,
        style_preset: str | None = None,
        **gen_kwargs: Any,
    ) -> dict[str, Any]:
        """Generate image with Constitutional + RAG wrap.

        Args:
            prompt: Text prompt.
            validate_before: Whether to validate prompt (Article V).
            user_refs: User-provided references (canon priority 1).
            style_preset: Style preset name.
            **gen_kwargs: Passed to diffusion.generate().

        Returns:
            Dict with 'image', 'scores' (CRM), 'validation', 'retrieval'.
        """
        result: dict[str, Any] = {
            "image": None,
            "scores": None,
            "validation": None,
            "retrieval": None,
        }

        # Article V: Pre-generation validation
        if validate_before:
            validation = validate_prompt(prompt)
            result["validation"] = {
                "valid": validation.valid,
                "violations": validation.violations,
                "warnings": validation.warnings,
                "clarification_needed": validation.clarification_needed,
            }
            if not validation.valid:
                logger.warning("Generation aborted: prompt validation failed")
                return result

        # RAG: Retrieve references (skip on failure to allow generation without RAG)
        try:
            retrieval = self.retriever.retrieve(
                prompt,
                user_refs=user_refs,
                style_preset=style_preset,
            )
        except Exception as e:
            logger.warning("RAG retrieval failed, using model_default: %s", e)
            retrieval = RetrievalResult(images=[], texts=[], canon_priority="model_default")

        result["retrieval"] = {
            "canon_priority": retrieval.canon_priority,
            "n_images": len(retrieval.images),
            "n_texts": len(retrieval.texts),
        }

        # Conditioning
        conditioning = retrieval.to_conditioning_input()

        # Generation
        image = self.diffusion.generate(
            prompt,
            conditioning=conditioning,
            **gen_kwargs,
        )
        result["image"] = image

        # Post-generation: CRM scoring (Article I-VIII)
        if image is not None:
            scores = self.crm.score(
                prompt,
                image,
                retrieved_refs=retrieval.images,
                user_refs=user_refs,
            )
            result["scores"] = scores.to_dict()

        return result
