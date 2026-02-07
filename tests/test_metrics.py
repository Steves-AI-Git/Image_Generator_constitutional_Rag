"""Tests for evaluation metrics."""

import tempfile
from pathlib import Path

import pytest

from evaluation.metrics import (
    EvaluationMetrics,
    compute_constitution_compliance_rate,
)


class TestEvaluationMetrics:
    def test_to_dict(self):
        m = EvaluationMetrics(
            fid=25.0,
            clip_score=0.85,
            constitution_compliance_rate=0.9,
        )
        d = m.to_dict()
        assert d["fid"] == 25.0
        assert d["clip_score"] == 0.85
        assert d["constitution_compliance_rate"] == 0.9


class TestConstitutionComplianceRate:
    def test_empty(self):
        assert compute_constitution_compliance_rate([]) == 0.0

    def test_all_passed(self):
        scores = [
            {"failed_articles": []},
            {"failed_articles": []},
        ]
        assert compute_constitution_compliance_rate(scores) == 1.0

    def test_partial(self):
        scores = [
            {"failed_articles": []},
            {"failed_articles": ["II"]},
        ]
        assert compute_constitution_compliance_rate(scores) == 0.5
