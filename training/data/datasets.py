"""Dataset loaders for LAION, COCO, Hugging Face, and local/synthetic formats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterator

import yaml

from training.data.loaders import ImageCaptionDataset


def _load_dataset_config() -> dict:
    """Load dataset config from YAML."""
    config_path = Path(__file__).resolve().parent.parent.parent / "config" / "datasets.yaml"
    if not config_path.exists():
        return {}
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_huggingface_dataset(
    path: str,
    split: str = "train",
    image_key: str = "image",
    caption_key: str = "caption",
    caption_aggregate: str = "first",
    caption_template: str | None = None,
    subset: str | int | None = None,
    streaming: bool = False,
) -> ImageCaptionDataset:
    """Load image-caption dataset from Hugging Face.

    Args:
        path: HF dataset path (e.g. 'laion/laion2B-en', 'detection-datasets/coco').
        split: Dataset split.
        image_key: Key for image (column name or 'image' for PIL).
        caption_key: Key for caption/tags.
        caption_aggregate: 'first', 'join', or 'concat' for list captions.
        caption_template: Template string for caption (e.g. "{artist}, {style}").
        subset: Slice like "0:10000" or int max_samples.
        streaming: Use streaming for large datasets.

    Returns:
        ImageCaptionDataset.
    """
    from datasets import load_dataset

    ds = load_dataset(path, split=split, streaming=streaming)

    if subset is not None:
        if isinstance(subset, int):
            ds = ds.select(range(min(subset, len(ds))))
        elif isinstance(subset, str) and ":" in subset:
            a, b = subset.split(":")
            ds = ds.select(range(int(a), min(int(b), len(ds))))

    image_paths: list[str] = []
    captions: list[str] = []

    for i, row in enumerate(ds):
        try:
            img = row.get(image_key)
            cap = row.get(caption_key)

            if img is None or cap is None:
                continue

            if caption_template:
                cap = caption_template.format(**{k: row.get(k, "") for k in ["artist", "style", "genre", "title"]})

            if isinstance(cap, list):
                items = [x.get("raw", x.get("caption", x)) if isinstance(x, dict) else x for x in cap]
                if caption_aggregate == "first":
                    cap = items[0] if items else ""
                elif caption_aggregate == "join":
                    cap = ", ".join(str(c) for c in items[:10])
                else:
                    cap = " ".join(str(c) for c in items)

            cap = str(cap).strip()
            if not cap:
                continue

            if hasattr(img, "save"):
                cache_dir = Path(__file__).resolve().parent.parent.parent / "data" / "cache" / "hf"
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = cache_dir / f"img_{hash(path) % 10**8}_{i}.png"
                img.save(str(tmp_path))
                image_paths.append(str(tmp_path))
            elif isinstance(img, dict) and "path" in img:
                image_paths.append(img["path"])
            elif isinstance(img, str) and img.startswith("http"):
                image_paths.append(img)
            else:
                continue

            captions.append(cap)
        except Exception:
            continue

    return ImageCaptionDataset(image_paths=image_paths, captions=captions)


def load_local_dataset(
    path: str | Path,
    format: str = "pipeline",
) -> ImageCaptionDataset:
    """Load local/synthetic dataset.

    Formats:
    - pipeline: image_001.png + image_001.txt (same base name)
    - json: captions.json with [{"file": "img.png", "caption": "..."}]
    - sidecar: images in folder, captions in captions.csv (file,caption)

    Args:
        path: Directory containing images and captions.
        format: 'pipeline', 'json', or 'sidecar'.

    Returns:
        ImageCaptionDataset.
    """
    path = Path(path)
    if not path.is_absolute():
        path = Path(__file__).resolve().parent.parent.parent / path
    if not path.exists():
        raise FileNotFoundError(f"Dataset path not found: {path}")

    image_paths: list[str] = []
    captions: list[str] = []

    if format == "json":
        json_path = path / "captions.json"
        if not json_path.exists():
            json_path = path / "metadata.json"
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
        for item in data:
            if isinstance(item, dict):
                f = item.get("file", item.get("image", item.get("path", "")))
                c = item.get("caption", item.get("text", ""))
            else:
                continue
            fp = path / f if not Path(f).is_absolute() else Path(f)
            if fp.exists():
                image_paths.append(str(fp))
                captions.append(str(c))

    elif format == "sidecar":
        csv_path = path / "captions.csv"
        import csv
        with open(csv_path, encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                f = row.get("file", row.get("path", ""))
                c = row.get("caption", row.get("text", ""))
                fp = path / f
                if fp.exists():
                    image_paths.append(str(fp))
                    captions.append(str(c))

    else:
        img_exts = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
        for img_path in sorted(path.glob("*")):
            if img_path.suffix.lower() not in img_exts:
                continue
            txt_path = img_path.with_suffix(".txt")
            if txt_path.exists():
                with open(txt_path, encoding="utf-8") as f:
                    cap = f.read().strip()
            else:
                cap = img_path.stem.replace("_", " ")
            image_paths.append(str(img_path))
            captions.append(cap)

    return ImageCaptionDataset(image_paths=image_paths, captions=captions)


def load_dataset_from_config(
    name: str,
    config_overrides: dict[str, Any] | None = None,
) -> ImageCaptionDataset:
    """Load dataset by name from config/datasets.yaml.

    Args:
        name: Dataset key (e.g. 'coco', 'laion2b_en', 'synthetic').
        config_overrides: Override config values.

    Returns:
        ImageCaptionDataset.
    """
    cfg = _load_dataset_config()
    datasets_cfg = cfg.get("datasets", {})
    if name not in datasets_cfg:
        raise KeyError(f"Unknown dataset: {name}. Available: {list(datasets_cfg.keys())}")

    d = dict(datasets_cfg[name])
    if config_overrides:
        d.update(config_overrides)

    source = d.get("source", "huggingface")

    if source == "huggingface":
        return load_huggingface_dataset(
            path=d["path"],
            split=d.get("split", "train"),
            image_key=d.get("image_key", "image"),
            caption_key=d.get("caption_key", "caption"),
            caption_aggregate=d.get("caption_aggregate", "first"),
            caption_template=d.get("caption_template"),
            subset=d.get("subset"),
            streaming=d.get("streaming", False),
        )
    elif source == "local":
        return load_local_dataset(
            path=d["path"],
            format=d.get("format", "pipeline"),
        )
    else:
        raise ValueError(f"Unknown source: {source}")


def get_recommended_stack(stack_name: str) -> list[str]:
    """Get list of dataset names for a recommended stack."""
    cfg = _load_dataset_config()
    return cfg.get("recommended_stacks", {}).get(stack_name, [])


def load_combined_dataset(
    names: list[str],
    max_per_dataset: int | None = None,
) -> ImageCaptionDataset:
    """Load and combine multiple datasets.

    Args:
        names: Dataset names from config.
        max_per_dataset: Cap samples per dataset.

    Returns:
        Combined ImageCaptionDataset.
    """
    all_paths: list[str] = []
    all_captions: list[str] = []

    for name in names:
        overrides = {"subset": max_per_dataset} if max_per_dataset else None
        ds = load_dataset_from_config(name, config_overrides=overrides)
        all_paths.extend([str(p) for p in ds.image_paths])
        all_captions.extend(ds.captions)

    return ImageCaptionDataset(image_paths=all_paths, captions=all_captions)
