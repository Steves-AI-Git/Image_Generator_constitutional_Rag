"""Diffusion model wrapper for image generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from rag.conditioning import ConditioningInput, ConditioningOutput


class DiffusionPipelineWrapper:
    """Wrapper around HuggingFace Diffusers pipeline.

    Supports SDXL, SD 1.5, and optional LoRA/IP-Adapter loading.
    """

    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        *,
        device: str | torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """Initialize pipeline.

        Args:
            model_id: HuggingFace model ID or local path.
            device: Device for inference.
            dtype: Torch dtype (float16 for GPU, float32 for CPU).
        """
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.dtype = dtype or (torch.float16 if self.device == "cuda" else torch.float32)
        self._pipeline = None

    def _get_pipeline(self):
        """Lazy-load diffusion pipeline."""
        if self._pipeline is None:
            from diffusers import StableDiffusionXLPipeline
            self._pipeline = StableDiffusionXLPipeline.from_pretrained(
                self.model_id,
                torch_dtype=self.dtype,
                use_safetensors=True,
            )
            self._pipeline.to(self.device)
            self._pipeline.set_progress_bar_config(disable=True)
        return self._pipeline

    def load_lora(self, lora_path: str | Path, weight: float = 0.8) -> None:
        """Load LoRA adapter."""
        pipe = self._get_pipeline()
        pipe.load_lora_weights(str(lora_path), adapter_name="lora")
        pipe.set_adapters(["lora"], adapter_weights=[weight])

    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str = "",
        num_inference_steps: int = 50,
        guidance_scale: float = 7.5,
        width: int = 1024,
        height: int = 1024,
        conditioning: ConditioningInput | None = None,
        generator: torch.Generator | None = None,
    ) -> Any:
        """Generate image from prompt.

        Args:
            prompt: Text prompt.
            negative_prompt: Negative prompt.
            num_inference_steps: Diffusion steps.
            guidance_scale: CFG scale.
            width: Output width.
            height: Output height.
            conditioning: Optional RAG conditioning (fused if provided).
            generator: Optional RNG for reproducibility.

        Returns:
            PIL Image or list of Images.
        """
        pipe = self._get_pipeline()

        # If conditioning has refs, fuse (simplified - full fusion in ConditioningFuser)
        if conditioning and conditioning.has_references():
            # For now, append style text from refs to prompt if any
            style_texts = [
                r.get("text", "")[:200]
                for r in conditioning.text_refs
                if r.get("text")
            ]
            if style_texts:
                prompt = f"{prompt}. Style reference: {' '.join(style_texts)}"

        out = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt or None,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            width=width,
            height=height,
            generator=generator,
        )

        return out.images[0] if out.images else None
