"""Article definitions and validation rules for the Image Constitution."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class Article:
    """Single Article of the Image Constitution."""

    id: str
    name: str
    principle: str
    priority: int
    enforcement: str

    @classmethod
    def from_dict(cls, article_id: str, data: dict[str, Any]) -> Article:
        """Create Article from configuration dict."""
        return cls(
            id=article_id,
            name=data["name"],
            principle=data["principle"],
            priority=data["priority"],
            enforcement=data["enforcement"],
        )


@dataclass
class ImageConstitution:
    """Full Image Constitution with Articles and configuration."""

    articles: dict[str, Article] = field(default_factory=dict)
    reward_weights: dict[str, float] = field(default_factory=dict)
    compliance_thresholds: dict[str, float] = field(default_factory=dict)

    def get_article(self, article_id: str) -> Article | None:
        """Get Article by ID."""
        return self.articles.get(article_id)

    def get_articles_by_priority(self) -> list[Article]:
        """Return Articles sorted by priority (ascending, lower = higher priority)."""
        return sorted(self.articles.values(), key=lambda a: a.priority)

    def get_reward_weight(self, article_id: str) -> float:
        """Get reward weight for an Article (default 0.0 if not configured)."""
        return self.reward_weights.get(article_id, 0.0)

    def get_compliance_threshold(self, article_id: str) -> float:
        """Get compliance threshold for an Article."""
        return self.compliance_thresholds.get(
            article_id,
            self.compliance_thresholds.get("default", 0.7),
        )


def load_constitution(config_path: str | Path | None = None) -> ImageConstitution:
    """Load Image Constitution from YAML config.

    Args:
        config_path: Path to constitution.yaml. If None, uses default config path.

    Returns:
        ImageConstitution instance.
    """
    if config_path is None:
        config_dir = Path(__file__).resolve().parent.parent / "config"
        config_path = config_dir / "constitution.yaml"

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Constitution config not found: {path}")

    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)

    articles_data = data.get("articles", {})
    articles = {
        aid: Article.from_dict(aid, adata)
        for aid, adata in articles_data.items()
    }

    reward_weights = data.get("reward_weights", {})
    compliance_thresholds = data.get("compliance_thresholds", {})

    return ImageConstitution(
        articles=articles,
        reward_weights=reward_weights,
        compliance_thresholds=compliance_thresholds,
    )
