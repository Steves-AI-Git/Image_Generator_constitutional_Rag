"""Run training and testing. Use --skip-heavy to skip diffusion model steps (when low RAM/CPU)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-heavy", action="store_true", help="Skip training and eval (diffusion model load)")
    args = parser.parse_args()

    # 1. Unit tests (no diffusion)
    print("=" * 50)
    print("1. Running unit tests...")
    print("=" * 50)
    import subprocess
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-v", "--tb=short"], cwd=project_root)
    if r.returncode != 0:
        return r.returncode

    if args.skip_heavy:
        print("\nSkipping training and evaluation (--skip-heavy).")
        return 0

    # 2. Create synthetic dataset
    print("\n" + "=" * 50)
    print("2. Creating synthetic dataset...")
    print("=" * 50)
    subprocess.run([sys.executable, "scripts/create_synthetic_dataset.py"], cwd=project_root, check=True)

    # 3. Training
    print("\n" + "=" * 50)
    print("3. Running training...")
    print("=" * 50)
    r = subprocess.run([
        sys.executable, "scripts/run_training.py",
        "--dataset", "synthetic",
        "--steps", "2",
        "--output-dir", "checkpoints",
    ], cwd=project_root)
    if r.returncode != 0:
        print("Training failed (may need more RAM or GPU). Use --skip-heavy to run tests only.")
        return r.returncode

    # 4. Evaluation
    print("\n" + "=" * 50)
    print("4. Running evaluation...")
    print("=" * 50)
    r = subprocess.run([
        sys.executable, "scripts/run_ci_eval.py",
        "--max-prompts", "2",
        "--output-dir", "eval_output",
    ], cwd=project_root)
    return r.returncode


if __name__ == "__main__":
    sys.exit(main())
