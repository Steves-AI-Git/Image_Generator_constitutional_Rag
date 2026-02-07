"""Tests for RAG module."""

import pytest

from rag.retriever import RAGRetriever, RetrievalResult
from rag.conditioning import ConditioningInput, ConditioningFuser, ConditioningOutput


class TestRetrievalResult:
    def test_has_references_false(self):
        r = RetrievalResult()
        assert r.has_references() is False

    def test_has_references_true(self):
        r = RetrievalResult(images=[{"path": "x.png"}])
        assert r.has_references() is True

    def test_user_refs_canon_priority(self):
        r = RetrievalResult(images=[{"path": "x.png"}], canon_priority="user_provided")
        assert r.canon_priority == "user_provided"


class TestRAGRetriever:
    def test_retrieve_user_refs(self):
        retriever = RAGRetriever()
        user_refs = [{"path": "ref.png", "type": "image"}]
        result = retriever.retrieve("A cat", user_refs=user_refs)
        assert result.canon_priority == "user_provided"
        assert result.images == user_refs

    def test_retrieve_no_index(self):
        """Without index, should return model_default or empty."""
        retriever = RAGRetriever()
        result = retriever.retrieve("A red apple")
        assert result.canon_priority in ("retrieved_high_confidence", "model_default")


class TestConditioningInput:
    def test_has_references(self):
        c = ConditioningInput()
        assert c.has_references() is False
        c = ConditioningInput(image_refs=[{"path": "x.png"}])
        assert c.has_references() is True


class TestConditioningFuser:
    def test_fuse_no_refs(self):
        import torch
        fuser = ConditioningFuser()
        base = torch.randn(10, 768)
        c = ConditioningInput()
        out = fuser.fuse(base, c)
        assert out.prompt_embeds is not None
        assert out.adapter_states.get("rag_applied") is False
