"""RAG retriever for reference-guided image generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rag.index import ReferenceIndex


@dataclass
class RetrievalResult:
    """Result of RAG retrieval."""

    images: list[dict[str, Any]] = field(default_factory=list)
    texts: list[dict[str, Any]] = field(default_factory=list)
    query_embedding: Any = None
    canon_priority: str = "retrieved_high_confidence"

    def has_references(self) -> bool:
        """True if any references were retrieved."""
        return bool(self.images or self.texts)

    def to_conditioning_input(self) -> "ConditioningInput":
        """Convert to ConditioningInput for fusion."""
        from rag.conditioning import ConditioningInput
        return ConditioningInput(
            image_refs=self.images,
            text_refs=self.texts,
            canon_priority=self.canon_priority,
        )


class RAGRetriever:
    """Retrieves reference images and text for prompt conditioning.

    Canon Priority Order (mirroring S.C.O.R.P.I.U.S.):
    1. User-provided explicit references
    2. Retrieved high-confidence exemplars
    3. Style/profile presets
    4. Model defaults
    """

    def __init__(
        self,
        index: ReferenceIndex | None = None,
        config_path: str | Path | None = None,
    ):
        """Initialize retriever.

        Args:
            index: ReferenceIndex instance (creates default if None).
            config_path: Path to rag.yaml (uses default if None).
        """
        self.index = index or ReferenceIndex()
        self.config = self._load_config(config_path)
        self.top_k_images = self.config.get("retrieval", {}).get("top_k_images", 4)
        self.top_k_text = self.config.get("retrieval", {}).get("top_k_text", 2)
        self.min_similarity = self.config.get("retrieval", {}).get("min_similarity", 0.0)

    def _load_config(self, config_path: str | Path | None) -> dict:
        """Load RAG config from YAML."""
        if config_path is None:
            config_path = Path(__file__).resolve().parent.parent / "config" / "rag.yaml"
        path = Path(config_path)
        if not path.exists():
            return {}
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}

    def retrieve(
        self,
        prompt: str,
        *,
        user_refs: list[dict[str, Any]] | None = None,
        style_preset: str | None = None,
        top_k_images: int | None = None,
        top_k_text: int | None = None,
    ) -> RetrievalResult:
        """Retrieve references for a prompt.

        Args:
            prompt: User text prompt.
            user_refs: User-provided explicit references (canon priority 1).
            style_preset: Optional style preset name (canon priority 3).
            top_k_images: Override config top_k for images.
            top_k_text: Override config top_k for text.

        Returns:
            RetrievalResult with images and texts.
        """
        # Canon priority 1: User-provided explicit references
        if user_refs:
            return RetrievalResult(
                images=user_refs,
                texts=[],
                canon_priority="user_provided",
            )

        # Canon priority 3: Style preset (would lookup from preset store)
        if style_preset:
            preset_refs = self._get_style_preset(style_preset)
            if preset_refs:
                return RetrievalResult(
                    images=preset_refs.get("images", []),
                    texts=preset_refs.get("texts", []),
                    canon_priority="style_preset",
                )

        # Canon priority 2: Retrieved high-confidence exemplars
        # Skip embedding model load when index is empty
        if self.index.ntotal == 0:
            return RetrievalResult(canon_priority="model_default")

        k_img = top_k_images if top_k_images is not None else self.top_k_images
        k_txt = top_k_text if top_k_text is not None else self.top_k_text

        query_emb = self.index.embed_text(prompt)
        if query_emb.ndim > 1:
            query_emb = query_emb[0]

        scores_all, meta_all = self.index.search(query_emb, top_k=k_img + k_txt)
        if len(meta_all) == 0:
            return RetrievalResult(
                query_embedding=query_emb,
                canon_priority="model_default",
            )

        images = []
        texts = []
        for m in meta_all:
            if float(m.get("score", 0)) < self.min_similarity:
                continue
            if m.get("type") == "image":
                if len(images) < k_img:
                    images.append(m)
            elif m.get("type") == "text":
                if len(texts) < k_txt:
                    texts.append(m)
            else:
                if len(images) < k_img:
                    images.append(m)

        return RetrievalResult(
            images=images[:k_img],
            texts=texts[:k_txt],
            query_embedding=query_emb,
            canon_priority="retrieved_high_confidence",
        )

    def _get_style_preset(self, preset_name: str) -> dict | None:
        """Look up style preset. Override for custom preset store."""
        # Placeholder - would load from config or DB
        return None
