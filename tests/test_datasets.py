"""Tests for dataset loaders."""

import pytest

from training.data import load_local_dataset, load_dataset_from_config, get_recommended_stack


class TestLocalDataset:
    def test_load_synthetic(self):
        from pathlib import Path
        path = Path(__file__).parent.parent / "data" / "synthetic"
        if path.exists():
            ds = load_local_dataset(path, format="pipeline")
            assert len(ds) >= 1
            item = ds[0]
            assert "image" in item
            assert "caption" in item


class TestConfig:
    def test_get_recommended_stack(self):
        stacks = get_recommended_stack("base_training")
        assert isinstance(stacks, list)
