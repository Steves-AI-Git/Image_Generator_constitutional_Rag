# Synthetic / Custom Dataset

Place image-caption pairs here for training. Supported formats:

## Format 1: Pipeline (image + sidecar .txt)

```
image_001.png
image_001.txt   # Contains caption: "cinematic portrait of a cyberpunk engineer, neon lighting"
image_002.png
image_002.txt
```

## Format 2: captions.json

```json
[
  {"file": "img123.png", "caption": "dark fantasy castle under a blood moon"},
  {"file": "img124.png", "caption": "a red apple on a wooden table"}
]
```

## Format 3: captions.csv

```csv
file,caption
img123.png,"dark fantasy castle under a blood moon"
img124.png,"a red apple on a wooden table"
```

Use in training: `python scripts/run_training.py --dataset synthetic`
