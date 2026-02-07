"""Conditioning fusion for RAG-retrieved references."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class ConditioningInput:
    """Input for conditioning fusion."""

    image_refs: list[dict[str, Any]] = field(default_factory=list)
    text_refs: list[dict[str, Any]] = field(default_factory=list)
    canon_priority: str = "model_default"

    def has_references(self) -> bool:
        """True if any references are present."""
        return bool(self.image_refs or self.text_refs)


@dataclass
class ConditioningOutput:
    """Output of conditioning fusion for diffusion model."""

    prompt_embeds: torch.Tensor | None = None
    pooled_prompt_embeds: torch.Tensor | None = None
    image_embeds: list[torch.Tensor] = field(default_factory=list)
    adapter_states: dict[str, Any] = field(default_factory=dict)


class ConditioningFuser:
    """Fuses RAG-retrieved references into diffusion model conditioning.

    Supports:
    - Text embedding concatenation/averaging with style text
    - Image embedding injection (IP-Adapter style)
    - Canon priority weighting
    """

    def __init__(self, device: str | torch.device | None = None):
        """Initialize fuser.

        Args:
            device: Device for tensor operations.
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def fuse(
        self,
        base_prompt_embeds: torch.Tensor,
        conditioning: ConditioningInput,
        *,
        pooled_embeds: torch.Tensor | None = None,
        weight_refs: float = 0.7,
    ) -> ConditioningOutput:
        """Fuse base prompt embeds with RAG references.

        Args:
            base_prompt_embeds: Base text embeddings from prompt (seq, dim).
            conditioning: RAG conditioning input.
            pooled_embeds: Optional pooled embeddings for SDXL.
            weight_refs: Weight for reference influence (0-1).

        Returns:
            ConditioningOutput with fused embeddings.
        """
        if not conditioning.has_references():
            return ConditioningOutput(
                prompt_embeds=base_prompt_embeds,
                pooled_prompt_embeds=pooled_embeds,
                adapter_states={"rag_applied": False},
            )

        # For text refs: could concatenate style text embeds or average
        # For image refs: would use IP-Adapter injection
        # This is scaffolding - actual fusion depends on model (SDXL vs SD 1.5)
        output = ConditioningOutput(
            prompt_embeds=base_prompt_embeds,
            pooled_prompt_embeds=pooled_embeds,
            adapter_states={
                "rag_applied": True,
                "canon_priority": conditioning.canon_priority,
                "n_image_refs": len(conditioning.image_refs),
                "n_text_refs": len(conditioning.text_refs),
                "weight_refs": weight_refs,
            },
        )

        return output

    def prepare_image_refs_for_ip_adapter(
        self,
        image_refs: list[dict[str, Any]],
        image_processor,
        feature_extractor,
    ) -> list[torch.Tensor]:
        """Prepare image references for IP-Adapter injection.

        Args:
            image_refs: List of ref dicts with 'path' or 'tensor'.
            image_processor: Diffusers image processor.
            feature_extractor: IP-Adapter image encoder.

        Returns:
            List of image feature tensors.
        """
        from PIL import Image

        features = []
        for ref in image_refs:
            if "tensor" in ref:
                img = ref["tensor"]
            elif "path" in ref:
                img = Image.open(ref["path"]).convert("RGB")
            else:
                continue
            # Process through IP-Adapter pipeline
            # Placeholder - actual impl loads image, runs through encoder
            if hasattr(img, "size"):
                # PIL Image
                proc = image_processor(images=img, return_tensors="pt")
                proc = {k: v.to(self.device) for k, v in proc.items()}
                with torch.no_grad():
                    feat = feature_extractor(**proc)
                features.append(feat)
        return features
