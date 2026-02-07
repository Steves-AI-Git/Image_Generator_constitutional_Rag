"""Run a single generation to capture the actual error."""

from __future__ import annotations

import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def main() -> int:
    print("Testing pipeline with prompt: 'man and woman dancing'")
    print("-" * 50)

    try:
        from pipeline import ImageGeneratorPipeline
        print("1. Pipeline import OK")
    except Exception as e:
        print(f"FAIL on import: {e}")
        import traceback
        traceback.print_exc()
        return 1

    try:
        pipeline = ImageGeneratorPipeline(model_id="stabilityai/stable-diffusion-xl-base-1.0")
        print("2. Pipeline init OK")
    except Exception as e:
        print(f"FAIL on init: {e}")
        import traceback
        traceback.print_exc()
        return 1

    try:
        result = pipeline.generate("man and woman dancing", validate_before=True)
        print("3. Generate OK")
        if result.get("image"):
            result["image"].save("test_output.png")
            print("   Saved test_output.png")
        else:
            print("   No image returned")
        print("Validation:", result.get("validation"))
        print("Retrieval:", result.get("retrieval"))
        print("Scores:", result.get("scores"))
    except Exception as e:
        print(f"FAIL on generate: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
