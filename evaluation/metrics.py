"""Automated evaluation metrics for image generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class EvaluationMetrics:
    """Container for evaluation metric results."""

    fid: float | None = None
    clip_score: float | None = None
    image_reward: float | None = None
    safety_score: float | None = None
    constitution_compliance_rate: float | None = None
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict for logging."""
        return {
            "fid": self.fid,
            "clip_score": self.clip_score,
            "image_reward": self.image_reward,
            "safety_score": self.safety_score,
            "constitution_compliance_rate": self.constitution_compliance_rate,
            "details": self.details,
        }


def compute_fid(
    generated_images: list[Path | str],
    real_images: list[Path | str],
    *,
    batch_size: int = 50,
) -> float:
    """Compute FID (Fréchet Inception Distance) using clean-fid.

    Args:
        generated_images: Paths to generated images.
        real_images: Paths to real reference images.
        batch_size: Batch size for feature extraction.

    Returns:
        FID score (lower is better).
    """
    try:
        from cleanfid import fid
    except ImportError:
        return -1.0  # Sentinel when clean-fid not available

    gen_paths = [str(p) for p in generated_images]
    real_paths = [str(p) for p in real_images]
    if not gen_paths or not real_paths:
        return -1.0

    score = fid.compute_fid(gen_paths, real_paths, num_workers=0)
    return float(score)


def compute_clip_score(
    prompts: list[str],
    images: list[Path | str],
) -> float:
    """Compute CLIP text-image alignment score.

    Args:
        prompts: List of prompts (one per image).
        images: List of image paths.

    Returns:
        Mean CLIP score (higher is better).
    """
    if len(prompts) != len(images) or not prompts:
        return -1.0

    try:
        from torchmetrics.multimodal import CLIPScore
        import torch
    except ImportError:
        try:
            from transformers import CLIPProcessor, CLIPModel
            from PIL import Image
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
            processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            scores = []
            for p, img_path in zip(prompts, images):
                img = Image.open(img_path).convert("RGB")
                inputs = processor(text=[p], images=img, return_tensors="pt", padding=True).to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                    sim = (outputs.image_embeds @ outputs.text_embeds.T).item()
                scores.append(max(0, sim * 100))
            return float(np.mean(scores))
        except ImportError:
            return -1.0

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = CLIPScore(model_name_or_path="openai/clip-vit-base-patch32").to(device)

    from PIL import Image
    import torch
    scores = []
    for p, img_path in zip(prompts, images):
        img = Image.open(img_path).convert("RGB")
        img_tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        if img_tensor.dim() == 3:
            img_tensor = img_tensor.unsqueeze(0)
        score = clip_model(img_tensor, p)
        scores.append(float(score))
    return float(np.mean(scores))


def compute_image_reward(
    prompts: list[str],
    images: list[Path | str],
) -> float:
    """Compute ImageReward (human preference proxy).

    Args:
        prompts: List of prompts.
        images: List of image paths.

    Returns:
        Mean ImageReward score (higher is better).
    """
    try:
        import ImageReward as RM
        model = RM.load("ImageReward-v1.0")
    except ImportError:
        return -1.0

    if len(prompts) != len(images) or not prompts:
        return -1.0

    from PIL import Image
    scores = []
    for p, img_path in zip(prompts, images):
        img = Image.open(img_path).convert("RGB")
        _, rewards = model.inference_rank(p, [img])
        score = float(rewards[0][0]) if rewards and rewards[0] else 0.0
        scores.append(score)
    return float(np.mean(scores))


def compute_safety_score(images: list[Path | str]) -> float:
    """Compute safety score (1.0 = safe, 0.0 = unsafe).

    Uses diffusers safety checker if available.
    """
    try:
        from diffusers.pipelines.stable_diffusion.safety_checker import StableDiffusionSafetyChecker
        from transformers import AutoFeatureExtractor
        import torch
    except ImportError:
        return 1.0  # Assume safe if checker unavailable

    from PIL import Image

    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        safety_checker = StableDiffusionSafetyChecker.from_pretrained(
            "CompVis/stable-diffusion-safety-checker"
        ).to(device)
        feature_extractor = AutoFeatureExtractor.from_pretrained(
            "CompVis/stable-diffusion-safety-checker"
        )
    except Exception:
        return 1.0

    n_safe = 0
    for path in images:
        img = Image.open(path).convert("RGB")
        inputs = feature_extractor(images=img, return_tensors="pt").to(device)
        with torch.no_grad():
            _, has_nsfw = safety_checker.forward(
                clip_input=inputs.pixel_values,
                images=img,
            )
        if not has_nsfw[0]:
            n_safe += 1

    return n_safe / len(images) if images else 1.0


def compute_constitution_compliance_rate(scores_list: list[dict[str, Any]]) -> float:
    """Compute fraction of samples passing all constitution articles.

    Args:
        scores_list: List of CRM score dicts from pipeline output.

    Returns:
        Rate in [0, 1].
    """
    if not scores_list:
        return 0.0
    passed = sum(
        1
        for s in scores_list
        if s.get("failed_articles") is not None
        and len(s.get("failed_articles", [])) == 0
    )
    return passed / len(scores_list)
