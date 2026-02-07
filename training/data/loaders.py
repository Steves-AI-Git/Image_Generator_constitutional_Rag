"""Dataset loaders for training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import torch
from torch.utils.data import Dataset


class ImageCaptionDataset(Dataset):
    """Dataset of (image, caption) pairs for pretraining/finetuning."""

    def __init__(
        self,
        image_paths: list[str | Path],
        captions: list[str],
    ):
        """Initialize dataset.

        Args:
            image_paths: Paths to images.
            captions: Captions (one per image).
        """
        if len(image_paths) != len(captions):
            raise ValueError("image_paths and captions must have same length")
        self.image_paths = [Path(p) for p in image_paths]
        self.captions = captions

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from PIL import Image
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return {"image": img, "caption": self.captions[idx]}


class PreferenceDataset(Dataset):
    """Dataset of (prompt, preferred_image, rejected_image) for DPO."""

    def __init__(
        self,
        prompts: list[str],
        preferred_paths: list[str | Path],
        rejected_paths: list[str | Path],
    ):
        """Initialize preference dataset."""
        n = len(prompts)
        if len(preferred_paths) != n or len(rejected_paths) != n:
            raise ValueError("All lists must have same length")
        self.prompts = prompts
        self.preferred_paths = [Path(p) for p in preferred_paths]
        self.rejected_paths = [Path(p) for p in rejected_paths]

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from PIL import Image
        return {
            "prompt": self.prompts[idx],
            "preferred": Image.open(self.preferred_paths[idx]).convert("RGB"),
            "rejected": Image.open(self.rejected_paths[idx]).convert("RGB"),
        }


class ConstitutionLabelDataset(Dataset):
    """Dataset of (prompt, image, per-article labels) for CRM training."""

    def __init__(
        self,
        prompts: list[str],
        image_paths: list[str | Path],
        labels: list[dict[str, float]],
    ):
        """Initialize CRM label dataset.

        Args:
            prompts: Prompts.
            image_paths: Generated image paths.
            labels: Per-article scores (e.g. {"I": 1.0, "II": 0.8, ...}).
        """
        n = len(prompts)
        if len(image_paths) != n or len(labels) != n:
            raise ValueError("All lists must have same length")
        self.prompts = prompts
        self.image_paths = [Path(p) for p in image_paths]
        self.labels = labels

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from PIL import Image
        return {
            "prompt": self.prompts[idx],
            "image": Image.open(self.image_paths[idx]).convert("RGB"),
            "labels": self.labels[idx],
        }
