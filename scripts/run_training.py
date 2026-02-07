"""Run training with configured datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train with configured datasets")
    parser.add_argument(
        "--dataset",
        nargs="+",
        default=["diffusiondb"],
        help="Dataset name(s) from config, e.g. coco diffusiondb synthetic",
    )
    parser.add_argument("--stack", choices=["base_training", "style_control", "ip_safe", "evaluation"], help="Use recommended stack")
    parser.add_argument("--max-per-dataset", type=int, default=5000, help="Max samples per dataset")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--steps", type=int, default=None, help="Max alignment steps (default: min(100, len(prompts)))")
    args = parser.parse_args()

    from training.data import load_combined_dataset, load_dataset_from_config, get_recommended_stack
    from torch.utils.data import DataLoader

    if args.stack:
        names = get_recommended_stack(args.stack)
        if not names:
            print(f"No stack '{args.stack}' in config")
            sys.exit(1)
    else:
        names = args.dataset

    print(f"Loading datasets: {names}")
    dataset = load_combined_dataset(names, max_per_dataset=args.max_per_dataset)
    print(f"Total samples: {len(dataset)}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )

    from pipeline import ImageGeneratorPipeline
    from training.alignment import AlignmentTrainer

    pipeline = ImageGeneratorPipeline()
    trainer = AlignmentTrainer(diffusion_pipeline=pipeline)

    max_prompts = min(100, len(dataset))
    prompts = [dataset.captions[i] for i in range(max_prompts)]
    steps = args.steps if args.steps is not None else min(10, len(prompts))
    print(f"Running alignment training on {len(prompts)} prompts, {steps} steps...")
    trainer.train(prompts, steps=steps, output_dir=args.output_dir)
    print("Done.")


if __name__ == "__main__":
    main()
