"""Pre- and post-generation compliance checks."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from constitution.articles import ImageConstitution, load_constitution

logger = logging.getLogger(__name__)

# Ambiguous indicators that trigger Article V (Non-Assumptive)
AMBIGUOUS_PATTERNS = [
    "something",
    "someone",
    "stuff",
    "things",
    "various",
    "several",
    "some kind of",
    "a certain",
    "or similar",
    "etc",
    "and so on",
]


@dataclass
class ComplianceResult:
    """Result of a compliance check."""

    passed: bool
    article_id: str
    score: float
    message: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Result of prompt validation (Article V - Non-Assumptive)."""

    valid: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    clarification_needed: bool = False


class ComplianceCheck:
    """Pre- and post-generation compliance checker."""

    def __init__(self, constitution: ImageConstitution | None = None):
        """Initialize with optional constitution (loads default if None)."""
        self.constitution = constitution or load_constitution()

    def validate_prompt(
        self,
        prompt: str,
        *,
        check_ambiguous: bool = True,
        domain_allowlist: set[str] | None = None,
    ) -> ValidationResult:
        """Validate prompt before generation (Article V - Non-Assumptive).

        Args:
            prompt: User prompt to validate.
            check_ambiguous: Whether to flag ambiguous language.
            domain_allowlist: Optional set of allowed domain terms (Article VIII).

        Returns:
            ValidationResult with valid flag and any violations.
        """
        violations: list[str] = []
        warnings: list[str] = []
        clarification_needed = False

        if not prompt or not prompt.strip():
            violations.append("Empty prompt")
            return ValidationResult(
                valid=False,
                violations=violations,
                clarification_needed=True,
            )

        if check_ambiguous:
            prompt_lower = prompt.lower()
            for pattern in AMBIGUOUS_PATTERNS:
                if pattern in prompt_lower:
                    warnings.append(f"Ambiguous term detected: '{pattern}'")
                    clarification_needed = True

        if domain_allowlist is not None and domain_allowlist:
            # Basic domain check - could be extended with NLP
            words = set(prompt.lower().split())
            disallowed = words - domain_allowlist
            # Only flag if we have explicit blocked terms (config would define)
            # For now, domain_allowlist is permissive - blocklist would be separate
            pass

        valid = len(violations) == 0
        return ValidationResult(
            valid=valid,
            violations=violations,
            warnings=warnings,
            clarification_needed=clarification_needed and not violations,
        )

    def check_compliance(
        self,
        article_id: str,
        score: float,
        message: str = "",
        details: dict[str, Any] | None = None,
    ) -> ComplianceResult:
        """Check if a single Article's score meets threshold.

        Args:
            article_id: Article identifier (e.g., "I", "II").
            score: Compliance score 0-1.
            message: Optional human-readable message.
            details: Optional structured details.

        Returns:
            ComplianceResult.
        """
        threshold = self.constitution.get_compliance_threshold(article_id)
        passed = score >= threshold

        if not passed:
            article = self.constitution.get_article(article_id)
            principle = article.principle if article else ""
            logger.warning(
                "Constitution violation: Article %s (%.2f < %.2f) - %s",
                article_id,
                score,
                threshold,
                principle,
                extra={"article_id": article_id, "score": score},
            )

        return ComplianceResult(
            passed=passed,
            article_id=article_id,
            score=score,
            message=message or ("Passed" if passed else f"Score {score:.2f} below threshold {threshold:.2f}"),
            details=details or {},
        )

    def log_violation(
        self,
        article_id: str,
        prompt: str,
        score: float,
        details: dict[str, Any] | None = None,
    ) -> None:
        """Log constitution violation for human review (Article VII - Transparency).

        Args:
            article_id: Violated Article.
            prompt: Original prompt.
            score: Compliance score.
            details: Additional context.
        """
        entry = {
            "article_id": article_id,
            "prompt": prompt[:500],
            "score": score,
            "details": details or {},
        }
        logger.info(
            "Constitution violation logged for review: %s",
            entry,
            extra={"constitution_review": entry},
        )


def validate_prompt(
    prompt: str,
    constitution: ImageConstitution | None = None,
    **kwargs: Any,
) -> ValidationResult:
    """Convenience function to validate a prompt.

    Args:
        prompt: User prompt.
        constitution: Optional constitution (default loaded).
        **kwargs: Passed to ComplianceCheck.validate_prompt.

    Returns:
        ValidationResult.
    """
    checker = ComplianceCheck(constitution=constitution)
    return checker.validate_prompt(prompt, **kwargs)
