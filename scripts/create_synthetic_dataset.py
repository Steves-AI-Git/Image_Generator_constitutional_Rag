"""Create a minimal synthetic dataset for training tests."""

from __future__ import annotations

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

OUTPUT_DIR = project_root / "data" / "synthetic"
CAPTIONS = [
    "a red square on white background",
    "a blue circle",
    "a green rectangle",
    "a yellow triangle shape",
    "a purple gradient",
]


def main() -> None:
    from PIL import Image, ImageDraw

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for i, caption in enumerate(CAPTIONS):
        img = Image.new("RGB", (64, 64), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        colors = [(255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 255, 0), (128, 0, 128)]
        c = colors[i % len(colors)]
        draw.rectangle([10, 10, 54, 54], fill=c, outline=(0, 0, 0))
        img_path = OUTPUT_DIR / f"sample_{i:03d}.png"
        txt_path = OUTPUT_DIR / f"sample_{i:03d}.txt"
        img.save(img_path)
        txt_path.write_text(caption, encoding="utf-8")

    print(f"Created {len(CAPTIONS)} samples in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
