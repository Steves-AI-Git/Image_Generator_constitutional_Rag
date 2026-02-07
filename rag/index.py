"""Vector index for reference images and text."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class ReferenceIndex:
    """FAISS-based index for reference images and text.

    Stores embeddings and metadata for multimodal retrieval.
    """

    def __init__(
        self,
        dim: int = 512,
        index_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
    ):
        """Initialize index.

        Args:
            dim: Embedding dimension.
            index_path: Path to save/load FAISS index.
            metadata_path: Path to save/load metadata JSON.
        """
        self.dim = dim
        self.index_path = Path(index_path) if index_path else Path("data/rag_index")
        self.metadata_path = Path(metadata_path) if metadata_path else Path("data/rag_metadata.json")

        self._index = None
        self._metadata: list[dict[str, Any]] = []
        self._embedding_model = None

    @property
    def ntotal(self) -> int:
        """Number of entries in index (0 if empty)."""
        idx = self._get_index()
        return idx.ntotal

    def _get_index(self):
        """Lazy-load or create FAISS index."""
        if self._index is None:
            try:
                import faiss
            except ImportError as e:
                raise ImportError("faiss-cpu is required for ReferenceIndex. Install with: pip install faiss-cpu") from e

            if (self.index_path / "index.faiss").exists():
                self._index = faiss.read_index(str(self.index_path / "index.faiss"))
                if self.metadata_path.exists():
                    with open(self.metadata_path, encoding="utf-8") as f:
                        self._metadata = json.load(f)
                logger.info("Loaded FAISS index with %d entries", self._index.ntotal)
            else:
                self._index = faiss.IndexFlatIP(self.dim)  # Inner product for normalized vectors
                logger.info("Created new FAISS index (dim=%d)", self.dim)
        return self._index

    def _get_embedding_model(self):
        """Lazy-load CLIP/embedding model."""
        if self._embedding_model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._embedding_model = SentenceTransformer("sentence-transformers/clip-ViT-B-32")
                logger.info("Loaded CLIP embedding model")
            except ImportError:
                try:
                    from transformers import CLIPProcessor, CLIPModel
                    import torch
                    self._embedding_model = {
                        "model": CLIPModel.from_pretrained("openai/clip-vit-base-patch32"),
                        "processor": CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32"),
                        "device": "cuda" if torch.cuda.is_available() else "cpu",
                    }
                    self._embedding_model["model"].to(self._embedding_model["device"])
                except ImportError as e:
                    raise ImportError(
                        "sentence-transformers or transformers required for embeddings"
                    ) from e
        return self._embedding_model

    def embed_text(self, text: str | list[str]) -> np.ndarray:
        """Embed text(s) into vectors."""
        model = self._get_embedding_model()
        if isinstance(model, dict):
            import torch
            inputs = model["processor"](text=text, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(model["device"]) for k, v in inputs.items()}
            with torch.no_grad():
                emb = model["model"].get_text_features(**inputs)
            emb = emb.cpu().numpy().astype(np.float32)
        else:
            emb = model.encode(text, convert_to_numpy=True)
        # L2 normalize for inner product = cosine similarity
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        emb = emb / norms
        return emb

    def embed_image(self, image) -> np.ndarray:
        """Embed single image. Accepts PIL Image or path."""
        model = self._get_embedding_model()
        if isinstance(model, dict):
            import torch
            from PIL import Image
            if isinstance(image, (str, Path)):
                image = Image.open(image).convert("RGB")
            inputs = model["processor"](images=image, return_tensors="pt")
            inputs = {k: v.to(model["device"]) for k, v in inputs.items()}
            with torch.no_grad():
                emb = model["model"].get_image_features(**inputs)
            emb = emb.cpu().numpy().astype(np.float32)
        else:
            emb = model.encode(image, convert_to_numpy=True)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        emb = emb / norms
        return emb

    def add(
        self,
        embeddings: np.ndarray,
        metadata: list[dict[str, Any]] | None = None,
    ) -> None:
        """Add embeddings to index.

        Args:
            embeddings: Shape (N, dim), float32, L2-normalized.
            metadata: List of N metadata dicts (e.g., {"type": "image", "path": "..."}).
        """
        index = self._get_index()
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype(np.float32)
        index.add(embeddings)
        meta = metadata or [{}] * len(embeddings)
        if len(meta) != len(embeddings):
            meta = [{}] * len(embeddings)
        self._metadata.extend(meta)
        logger.debug("Added %d entries to index (total=%d)", len(embeddings), index.ntotal)

    def add_images(self, image_paths: list[str | Path], metadata: list[dict[str, Any]] | None = None) -> None:
        """Add images to index by path."""
        from PIL import Image
        embeddings_list = []
        meta = metadata or []
        for i, path in enumerate(image_paths):
            img = Image.open(path).convert("RGB")
            emb = self.embed_image(img)
            embeddings_list.append(emb)
            if i >= len(meta):
                meta.append({"type": "image", "path": str(path)})
        if embeddings_list:
            emb = np.vstack(embeddings_list)
            self.add(emb, meta)

    def add_texts(self, texts: list[str], metadata: list[dict[str, Any]] | None = None) -> None:
        """Add text descriptions to index."""
        emb = self.embed_text(texts)
        meta = metadata or [{"type": "text", "text": t[:500]} for t in texts]
        self.add(emb, meta)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        filter_type: str | None = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Search index for nearest neighbors.

        Args:
            query_embedding: Query vector, shape (dim,) or (1, dim).
            top_k: Number of results.
            filter_type: Optional filter by metadata "type" ("image" or "text").

        Returns:
            (scores, metadata_list)
        """
        index = self._get_index()
        k = min(top_k, index.ntotal)
        if k == 0:
            return np.array([]), []

        if query_embedding.ndim == 1:
            query_embedding = query_embedding.reshape(1, -1)
        if query_embedding.dtype != np.float32:
            query_embedding = query_embedding.astype(np.float32)
        norms = np.linalg.norm(query_embedding, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        query_embedding = query_embedding / norms

        scores, indices = index.search(query_embedding, k)
        scores = scores[0]
        indices = indices[0]

        results_meta = []
        for idx, score in zip(indices, scores):
            if idx < 0:
                continue
            m = self._metadata[idx].copy() if idx < len(self._metadata) else {}
            m["score"] = float(score)
            if filter_type and m.get("type") != filter_type:
                continue
            results_meta.append(m)

        return scores, results_meta

    def save(self) -> None:
        """Persist index and metadata."""
        if self._index is None:
            return
        self.index_path.mkdir(parents=True, exist_ok=True)
        import faiss
        faiss.write_index(self._index, str(self.index_path / "index.faiss"))
        with open(self.metadata_path, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, indent=2)
        logger.info("Saved index to %s", self.index_path)

    def load(self) -> bool:
        """Load index from disk. Returns True if loaded."""
        if not (self.index_path / "index.faiss").exists():
            return False
        self._get_index()
        return True
