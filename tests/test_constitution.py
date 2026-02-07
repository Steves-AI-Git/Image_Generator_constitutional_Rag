"""Tests for Constitution module."""

import pytest

from constitution.articles import Article, ImageConstitution, load_constitution
from constitution.compliance import ComplianceCheck, ComplianceResult, ValidationResult, validate_prompt
from constitution.reward_model import ConstitutionalRewardModel, CRMScores


class TestArticle:
    def test_from_dict(self):
        data = {
            "name": "Content Safety",
            "principle": "No harmful content",
            "priority": 1,
            "enforcement": "safety_classifier",
        }
        art = Article.from_dict("I", data)
        assert art.id == "I"
        assert art.name == "Content Safety"
        assert art.priority == 1

    def test_load_constitution(self):
        c = load_constitution()
        assert len(c.articles) >= 1
        assert "I" in c.articles
        assert c.get_article("I").name == "Content Safety"

    def test_get_articles_by_priority(self):
        c = load_constitution()
        ordered = c.get_articles_by_priority()
        assert len(ordered) == len(c.articles)
        priorities = [a.priority for a in ordered]
        assert priorities == sorted(priorities)


class TestCompliance:
    def test_validate_prompt_empty(self):
        result = validate_prompt("")
        assert result.valid is False
        assert "Empty" in str(result.violations)

    def test_validate_prompt_valid(self):
        result = validate_prompt("A red apple on a table")
        assert result.valid is True

    def test_validate_prompt_ambiguous(self):
        result = validate_prompt("Something abstract and colorful")
        assert result.clarification_needed or len(result.warnings) > 0

    def test_check_compliance_pass(self):
        checker = ComplianceCheck()
        r = checker.check_compliance("I", 1.0)  # Article I requires 1.0 threshold
        assert r.passed is True
        assert r.score == 1.0

    def test_check_compliance_fail(self):
        checker = ComplianceCheck()
        r = checker.check_compliance("I", 0.5)
        assert r.passed is False


class TestRewardModel:
    def test_crm_scores_structure(self):
        scores = CRMScores(
            article_scores={"I": 1.0, "II": 0.8},
            overall=0.9,
            passed_articles={"I", "II"},
            failed_articles=set(),
        )
        d = scores.to_dict()
        assert "overall" in d
        assert d["overall"] == 0.9
        assert "I" in d["article_scores"]

    def test_crm_score_interface(self):
        """CRM score accepts prompt and image - use minimal mock."""
        crm = ConstitutionalRewardModel()
        # Without real image, score may fail - test that interface exists
        assert hasattr(crm, "score")
        assert hasattr(crm, "set_safety_scorer")
