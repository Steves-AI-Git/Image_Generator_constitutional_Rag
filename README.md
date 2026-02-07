# Image Generator AI — Constitutional + RAG Wrap System

Image generator with principle-based governing (Image Constitution) and retrieval-augmented conditioning (RAG), following the S.C.O.R.P.I.U.S. pattern.

## Architecture

- **Constitutional Layer**: Articles I–VIII govern safety, fidelity, style, quality, and transparency.
- **RAG Layer**: Retrieves reference images and text for conditioning.
- **Generation Layer**: Diffusion model (SDXL/Flux) with optional LoRA.
- **Evaluation Loop**: CRM scoring and alignment training (DDPO/DPO).

## Installation

```bash
pip install -r requirements.txt
```

## GUI

Launch the web interface with prompt input and image display:

```bash
python scripts/run_gui.py
```

With a public share link:

```bash
python scripts/run_gui.py --share
```

Use `--port` to specify a different port (default: 7860).

## Quick Start

```python
from pipeline import ImageGeneratorPipeline

pipeline = ImageGeneratorPipeline(model_id="stabilityai/stable-diffusion-xl-base-1.0")
result = pipeline.generate("A red apple on a wooden table", validate_before=True)
print(result["scores"])
result["image"].save("output.png")
```

## Project Structure

```
ai-dev/
├── constitution/       # Articles, compliance, CRM
├── rag/                # Index, retriever, conditioning
├── models/             # Diffusion pipeline, adapters
├── training/           # CRM training, alignment (DDPO/DPO)
├── evaluation/         # Metrics, benchmarks, human eval
├── gui/                # Gradio web interface
├── config/             # YAML configs
├── scripts/            # CI eval, GUI launcher
└── tests/              # Unit tests
```

## Evaluation

```bash
python scripts/run_ci_eval.py --max-prompts 10
```

## Training and Testing

```bash
# Unit tests only (no model load)
python scripts/run_all.py --skip-heavy

# Full run (training + eval; requires ~8GB+ RAM or GPU)
python scripts/create_synthetic_dataset.py
python scripts/run_training.py --dataset synthetic --steps 2
python scripts/run_ci_eval.py --max-prompts 2
```

## Datasets (Training)

Configured in `config/datasets.yaml`. Supported sources:

| Dataset | Source | Use Case |
|---------|--------|----------|
| LAION-400M/2B | Hugging Face | Base training |
| COCO | Hugging Face | Clean captions, evaluation |
| Conceptual Captions | Hugging Face | Curated |
| DiffusionDB | Hugging Face | Synthetic prompts |
| WikiArt | Hugging Face | Style control |
| Danbooru | Hugging Face | Anime (filter NSFW) |
| Synthetic | Local | `data/synthetic/` — `image.png` + `image.txt` or `captions.json` |

Recommended stacks: `base_training`, `style_control`, `ip_safe`, `evaluation`.

```bash
python scripts/run_training.py --dataset coco diffusiondb --max-per-dataset 5000
python scripts/run_training.py --stack base_training
```

## Configuration

- `config/constitution.yaml` — Article definitions, reward weights, thresholds
- `config/rag.yaml` — Embedding model, retrieval params, index paths
- `config/datasets.yaml` — Dataset sources and recommended stacks

## License

Proprietary — Scorpious Production Studios
