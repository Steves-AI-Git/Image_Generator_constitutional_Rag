"""RAG layer for retrieval-augmented image generation.

Provides reference retrieval, index management, and conditioning fusion.
"""

from rag.index import ReferenceIndex
from rag.retriever import RAGRetriever, RetrievalResult
from rag.conditioning import ConditioningFuser, ConditioningInput

__all__ = [
    "ReferenceIndex",
    "RAGRetriever",
    "RetrievalResult",
    "ConditioningFuser",
    "ConditioningInput",
]
